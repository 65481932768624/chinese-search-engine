# -*- coding: utf-8 -*-
"""文本处理层：归一化、分词、停用词、同义词扩展。

设计要点（答辩可讲）：
1. 索引侧用 cut_for_search（细粒度、提高召回），查询侧用 cut（粗粒度、提高精度），
   这是 Lucene/ES 里 index analyzer 与 search analyzer 分离的经典做法。
2. 停用词在索引与查询两侧都过滤，保证 postings 与 query 空间一致。
3. 同义词组在启动时注册进 jieba 词典，避免被切碎，同时用于查询扩展。
"""
import re
import unicodedata

import jieba

# ---------------------------------------------------------------- 停用词
STOPWORDS = set("""
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 自己
这 那 这个 那个 这些 那些 之 也 在 有 我 你 他 她 它 被 把 让 给 对 从 到
向 于 为 以 因为 所以 但是 但 如果 虽然 然后 并且 而且 还 又 再 很 更 最
太 非常 一些 什么 怎么 如何 为什么 哪个 哪些 可以 能够 应该 需要 进行 通过
根据 由于 其中 以及 等 等等 吗 呢 吧 啊 呀 哦 嗯 上 下 中 内 外 前 后 时
时候 现在 已经 正在 将要 曾 曾经 不 没 无 非 未 别 勿 其 该 各 每 某 些
个 只 种 类 项 次 回 遍 趟 场 份 张 条 支 件 台 辆 架 座 间 所 位 名 号 第
一 二 三 四 五 六 七 八 九 十 百 千 万 亿 也 都 就 才 只 更 越 再 又 却 竟
则 即 乃 若 如 似 像 比 跟 同 和 与 及 或 抑 且 并 亦 皆 均 各 凡 诸 所有
的 地 得 之 乎 者 也 矣 焉 哉 兮 请 我们 大家 您 你们 她们 它们 本人 自己
""".split())

# 单字白名单：中文里单字也可能是有效检索词
SINGLE_KEEP = set("癌 肾 肝 肺 心 脑 血 骨 胃 肠 眼 耳 鼻 牙 毒 药 病 菌 苗 疫 税 股 债 房 车 船 桥 塔 坝 风 光 水 火 土 石 木 铁 铜 金 银 油 煤 气 电 网 云 数 智 芯 光")

# ---------------------------------------------------------------- 同义词
# 用于查询扩展：同组内任一命中即把整组词加入检索（低权重）
SYNONYM_GROUPS = [
    ["信息检索", "检索系统", "搜索引擎", "搜索系统"],
    ["倒排索引", "倒排表", "inverted index"],
    ["机器学习", "ml", "machine learning"],
    ["深度学习", "神经网络", "neural network"],
    ["自然语言处理", "nlp"],
    ["排序", "rank", "ranking", "打分"],
    ["分词", "切词", "tokenize"],
    ["推荐系统", "推荐算法"],
    ["爬虫", "网络爬虫", "spider", "crawler"],
    ["分布式", "集群", "cluster"],
    ["缓存", "cache", "缓存层"],
    ["数据库", "db", "database"],
    ["延迟", "时延", "latency"],
    ["吞吐", "qps", "throughput"],
    ["准确率", "precision", "精确率"],
    ["召回率", "recall", "召回"],
    ["人工智能", "ai"],
    ["云计算", "云原生", "cloud"],
    ["容器", "docker", "k8s", "kubernetes"],
    ["微服务", "microservice"],
    ["区块链", "blockchain"],
    ["量子计算", "quantum"],
    ["自动驾驶", "无人驾驶"],
    ["芯片", "半导体", "chip"],
    ["碳中和", "碳达峰", "碳排放"],
    ["光伏", "太阳能", "solar"],
    ["储能", "电池", "battery"],
    ["5g", "第五代移动通信"],
    ["医学影像", "影像诊断"],
    ["肿瘤", "癌症", "cancer"],
    ["糖尿病", "血糖"],
    ["高血压", "血压"],
    ["疫苗", "接种"],
    ["宏观经济", "经济增长", "gdp"],
    ["通货膨胀", "cpi", "物价"],
    ["利率", "利息", "lpr"],
    ["股市", "股票", "a股", "证券"],
    ["基金", "公募", "私募"],
    ["房地产", "楼市", "房价"],
    ["供应链", "供应链管理"],
    ["物流", "仓储", "配送"],
    ["电商", "电子商务", "网购"],
    ["直播带货", "直播电商"],
    ["短视频", "抖音", "快手"],
    ["游戏引擎", "unity", "unreal", "虚幻引擎"],
    ["电影", "影片", "影视"],
    ["足球", "足球赛", "世界杯"],
    ["篮球", "nba", "cba"],
    ["马拉松", "长跑"],
    ["奥运", "奥运会", "奥林匹克"],
    ["高考", "高考改革"],
    ["考研", "研究生考试"],
    ["留学", "出国留学"],
    ["菜谱", "做法", "烹饪"],
    ["咖啡", "手冲", "意式浓缩"],
    ["茶叶", "绿茶", "红茶", "乌龙茶"],
    ["气候", "气候变化"],
    ["地震", "地震预警"],
    ["台风", "飓风"],
    ["航天", "航天器", "火箭", "卫星"],
    ["空间站", "载人航天"],
    ["月球", "探月"],
    ["火星", "火星探测"],
]

# 组内词 -> 该组全部词
_SYN_MAP = {}
for _g in SYNONYM_GROUPS:
    for _w in _g:
        _SYN_MAP.setdefault(_w.lower(), set()).update(x.lower() for x in _g)

# ---------------------------------------------------------------- 正则
RE_URL = re.compile(r"https?://\S+")
RE_TAG = re.compile(r"<[^>]{1,200}>")
RE_CTRL = re.compile(r"[\x00-\x1f\x7f]")
RE_NONWORD = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
RE_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """统一大小写、全半角、去 HTML 标签/URL/控制字符。"""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = RE_CTRL.sub(" ", s)
    s = RE_TAG.sub(" ", s)
    s = RE_URL.sub(" ", s)
    return s.lower()


def clean(text: str) -> str:
    """归一化后把标点压成单空格，保留可读性（用于展示与摘要）。"""
    s = normalize(text)
    s = RE_NONWORD.sub(" ", s)
    return RE_WS.sub(" ", s).strip()


_jieba_ready = False


def _ensure_dict():
    """把同义词与领域词注册进 jieba，避免被切碎。"""
    global _jieba_ready
    if _jieba_ready:
        return
    for g in SYNONYM_GROUPS:
        for w in g:
            if len(w) >= 2:
                jieba.add_word(w, freq=20000)
    _jieba_ready = True


def tokenize_for_index(text: str) -> list:
    """索引侧：细粒度切分，最大化召回。返回 token 列表（含重复，用于算 tf 与位置）。"""
    _ensure_dict()
    s = clean(text)
    if not s:
        return []
    out = []
    for t in jieba.cut_for_search(s):
        t = t.strip()
        if not t or t in STOPWORDS:
            continue
        if len(t) == 1 and t not in SINGLE_KEEP and not t.isascii():
            continue
        out.append(t)
    return out


def tokenize_for_query(text: str) -> list:
    """查询侧：粗粒度切分，减少噪声扩展。"""
    _ensure_dict()
    s = clean(text)
    if not s:
        return []
    out = []
    for t in jieba.cut(s):
        t = t.strip()
        if not t or t in STOPWORDS:
            continue
        if len(t) == 1 and t not in SINGLE_KEEP and not t.isascii():
            continue
        out.append(t)
    return out


def expand_synonyms(tokens, weight_map=None):
    """返回 [(token, weight)]，原词权重 1.0，同义词 0.45。"""
    res = []
    seen = set()
    for t in tokens:
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        res.append((t, 1.0))
        for syn in _SYN_MAP.get(key, ()):  # 同义扩展
            if syn in seen or syn in STOPWORDS:
                continue
            seen.add(syn)
            res.append((syn, 0.45))
    return res


def synonyms_of(word: str):
    return sorted(_SYN_MAP.get(word.lower(), set()))


# ---------------------------------------------------------------- 编辑距离
def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 99
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def suggest(word: str, vocab, max_dist=1, limit=3):
    """拼写纠错：只在长度相近的词里比，控制成本。"""
    word = word.lower()
    if word in vocab:
        return []
    cands = []
    for v in vocab:
        if abs(len(v) - len(word)) > max_dist:
            continue
        d = edit_distance(word, v)
        if d <= max_dist:
            cands.append((d, -len(v), v))
    cands.sort()
    return [c[2] for c in cands[:limit]]


def edit_matrix(a: str, b: str):
    """返回编辑距离的完整 DP 矩阵，用于前端可视化。

    matrix[i][j] = a[:i] 与 b[:j] 的编辑距离。
    回溯路径给出具体操作（替换/插入/删除），这是讲解 Levenshtein 最直观的方式。
    """
    la, lb = len(a), len(b)
    m = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        m[i][0] = i
    for j in range(lb + 1):
        m[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            m[i][j] = min(m[i - 1][j] + 1,      # 删除
                          m[i][j - 1] + 1,      # 插入
                          m[i - 1][j - 1] + cost)  # 替换/匹配
    # 回溯出操作序列
    ops = []
    i, j = la, lb
    while i > 0 or j > 0:
        if i > 0 and j > 0 and m[i][j] == m[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            ops.append({"op": "match" if a[i - 1] == b[j - 1] else "replace",
                        "from": a[i - 1], "to": b[j - 1]})
            i, j = i - 1, j - 1
        elif i > 0 and m[i][j] == m[i - 1][j] + 1:
            ops.append({"op": "delete", "from": a[i - 1], "to": ""})
            i -= 1
        else:
            ops.append({"op": "insert", "from": "", "to": b[j - 1]})
            j -= 1
    ops.reverse()
    return {"a": a, "b": b, "matrix": m, "distance": m[la][lb], "ops": ops}


def suggest_trace(word: str, vocab, max_dist=1, limit=5):
    """带过程的纠错：记录扫了多少词、跳过多少、命中多少。

    界面要展示「编辑距离是怎么搜的」，所以必须能报出中间统计。
    """
    word = word.lower()
    total = len(vocab)
    skipped_len = 0
    compared = 0
    hits = []
    for v in vocab:
        if abs(len(v) - len(word)) > max_dist:
            skipped_len += 1
            continue
        compared += 1
        d = edit_distance(word, v)
        if d <= max_dist:
            hits.append({"term": v, "dist": d, "df": None})
    hits.sort(key=lambda x: (x["dist"], -len(x["term"]), x["term"]))
    return {
        "query": word,
        "in_vocab": word in vocab,
        "total_vocab": total,
        "skipped_by_length": skipped_len,
        "compared": compared,
        "hits": hits[:limit],
        "hit_count": len(hits),
    }
