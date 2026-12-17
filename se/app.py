# -*- coding: utf-8 -*-
"""服务层：Flask API + 静态前端。

启动：python -m se.app  （默认 http://127.0.0.1:8000）
首次启动会自动建索引并落盘到 data/index.pkl，之后直接加载。
"""
import json
import os
import time
import threading
from collections import Counter

from flask import Flask, jsonify, request, send_from_directory

from . import eval as E
from . import search as S
from . import text as T
from .corpus import build as build_corpus, load_jsonl, save_jsonl
from .index import Doc, InvertedIndex

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
WEB = os.path.join(ROOT, "web")
CORPUS = os.path.join(DATA, "corpus.jsonl")
IDX_PKL = os.path.join(DATA, "index.pkl")

app = Flask(__name__, static_folder=None)

INDEX = None
STATS = {}
TESTSET = None
START_TS = time.time()


def ensure_index():
    global INDEX, STATS
    if INDEX is not None:
        return INDEX
    os.makedirs(DATA, exist_ok=True)
    if not os.path.exists(CORPUS):
        save_jsonl(build_corpus(), CORPUS)
    if os.path.exists(IDX_PKL) and os.path.getmtime(IDX_PKL) > os.path.getmtime(CORPUS):
        INDEX = InvertedIndex.load(IDX_PKL)
    else:
        t0 = time.time()
        INDEX = InvertedIndex()
        for d in load_jsonl(CORPUS):
            INDEX.add(Doc(**d))
        INDEX.finalize()
        INDEX.save(IDX_PKL)
        STATS["build_seconds"] = round(time.time() - t0, 3)
    STATS.update(INDEX.stats())
    STATS["index_size_kb"] = round(os.path.getsize(IDX_PKL) / 1024, 1) if os.path.exists(IDX_PKL) else 0
    STATS["corpus_size_kb"] = round(os.path.getsize(CORPUS) / 1024, 1)
    return INDEX


def get_testset():
    global TESTSET
    if TESTSET is None:
        TESTSET = E.build_testset(ensure_index())
    return TESTSET


# ---------------------------------------------------------------- API
@app.get("/api/stats")
def api_stats():
    idx = ensure_index()
    cats = Counter(d.category for d in idx.docs.values())
    gens = Counter(getattr(d, "genre", "") or "未分类" for d in idx.docs.values())
    return jsonify({
        **STATS,
        "categories": [{"name": k, "count": v} for k, v in cats.most_common()],
        "genres": [{"name": k, "count": v} for k, v in gens.most_common()],
        "uptime_s": round(time.time() - START_TS, 1),
    })


@app.get("/api/related")
def api_related():
    """相关搜索推荐：基于文档共现。"""
    from .related import get_suggester, diversify
    idx = ensure_index()
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"query": "", "items": []})
    toks = T.tokenize_for_query(q)
    rs = get_suggester(idx)
    items = diversify(rs.related(toks, 10), idx, toks)[:8]
    return jsonify({"query": q, "items": [{"term": t, "score": sc} for t, sc in items],
                    "stats": rs.stats()})


def _tokenize_lenient(text, vocab):
    """纠错专用分词：保留未登录片段。"""
    s = T.clean(text)
    out, i = [], 0
    maxlen = max((len(v) for v in vocab), default=1)
    while i < len(s):
        if s[i].isascii() and s[i].isalnum():
            j = i
            while j < len(s) and s[j].isascii() and s[j].isalnum():
                j += 1
            out.append(s[i:j]); i = j; continue
        matched = ""
        for L in range(min(maxlen, len(s) - i), 1, -1):
            cand = s[i:i + L]
            if cand in vocab:
                matched = cand; break
        if matched:
            out.append(matched); i += len(matched)
        else:
            j = i + 1
            while j < len(s):
                if any(s[j:j + L] in vocab for L in range(2, min(maxlen, len(s) - j) + 1)):
                    break
                j += 1
            out.append(s[i:j]); i = j
    return [t for t in out if len(t) >= 2]


@app.get("/api/correct")
def api_correct():
    """拼写纠错追踪：返回编辑距离矩阵与扫描统计，供界面可视化。"""
    idx = ensure_index()
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"query": "", "tokens": []})
    # 纠错用宽松分词：未登录词必须保留，否则「高血亚」切不出词就没得纠。
    # 普通检索丢弃未知单字是对的（噪声大），但纠错场景恰恰需要这些未知片段。
    toks = _tokenize_lenient(q, idx.vocab)
    out = []
    for t in toks:
        tr = T.suggest_trace(t, idx.vocab, max_dist=1, limit=5)
        if tr["hits"]:
            # 给第一个候选附上编辑距离矩阵
            tr["matrix"] = T.edit_matrix(t, tr["hits"][0]["term"])
            for h in tr["hits"]:
                h["df"] = idx.df(h["term"])
        out.append(tr)
    return jsonify({"query": q, "tokens": out})


@app.get("/api/concepts")
def api_concepts():
    """概念空间最近邻：展示 LSA 的语义能力。"""
    from .semantic import LSAIndex, nearest_concepts
    idx = ensure_index()
    lsa = getattr(idx, "_lsa", None)
    if lsa is None:
        lsa = LSAIndex().build(idx, k=400)
        idx._lsa = lsa
    t = (request.args.get("t") or "").strip()
    if not t:
        return jsonify({"term": "", "items": [], "stats": lsa.stats()})
    items = [{"term": w, "sim": s} for w, s in nearest_concepts(lsa, idx, t, 12)]
    return jsonify({"term": t, "items": items, "stats": lsa.stats()})


@app.get("/api/search")
def api_search():
    idx = ensure_index()
    q = (request.args.get("q") or "").strip()
    topk = min(50, max(1, int(request.args.get("k", 10))))
    mode = request.args.get("mode", "bm25f")
    if mode not in ("bm25", "bm25f", "tfidf", "hybrid", "rrf", "lsa", "sem+"):
        mode = "bm25f"
    cat = request.args.get("cat") or None
    genre = request.args.get("genre") or None
    alpha = float(request.args.get("alpha", 0.6))

    t0 = time.perf_counter()
    res = S.search(idx, q, topk=topk, mode=mode, category=cat,
                   genre=genre, alpha=alpha)
    took = (time.perf_counter() - t0) * 1000

    res["took_ms"] = round(took, 2)
    res["mode"] = mode
    res["category"] = cat
    res["genre"] = genre
    res["query"] = q

    # 相关搜索推荐：用结果文档的高频词反推
    if res["hits"]:
        cnt = Counter()
        for h in res["hits"][:5]:
            for t in T.tokenize_for_query(h["title"]):
                cnt[t] += 1
        res["related"] = [w for w, _ in cnt.most_common(6)]
    else:
        res["related"] = []
    return jsonify(res)


@app.get("/api/doc/<int:doc_id>")
def api_doc(doc_id):
    idx = ensure_index()
    d = idx.docs.get(doc_id)
    if not d:
        return jsonify({"error": "not found"}), 404
    return jsonify({
        **d.to_dict(),
        "len_title": idx.len_title.get(doc_id),
        "len_body": idx.len_body.get(doc_id),
    })


@app.get("/api/term/<path:term>")
def api_term(term):
    """倒排表查看器：直接暴露索引结构，答辩现场演示用。"""
    idx = ensure_index()
    plist = idx.postings.get(term.lower(), [])
    return jsonify({
        "term": term,
        "df": len(plist),
        "idf": round(idx.idf(term.lower()), 4),
        "postings": [
            {"doc_id": p.doc_id, "tf_title": p.tf_title, "tf_body": p.tf_body,
             "positions": p.positions[:12], "n_positions": len(p.positions),
             "title": idx.docs[p.doc_id].title}
            for p in plist[:50]
        ],
        "truncated": len(plist) > 50,
    })


@app.get("/api/eval")
def api_eval():
    idx = ensure_index()
    ts = get_testset()
    mode = request.args.get("mode", "bm25f")
    agg, rows = E.evaluate(idx, ts, mode=mode)
    return jsonify({"aggregate": agg, "per_query": rows, "n_queries": len(ts)})


_ABL_CACHE = {}
_ABL_LOCK = threading.Lock()


@app.get("/api/ablation")
def api_ablation():
    """消融 + 扫描。结果缓存，且用锁串行化。

    为什么需要锁：lsa_k_sweep 会临时替换 index._lsa 来遍历不同 k，
    如果此时另一个请求正在用 _lsa 做检索，会读到中间状态的模型 ——
    表现为「概念邻居相似度全乱」。缓存同时也避免每次刷新重跑 2.3s 的 SVD。
    """
    idx = ensure_index()
    if "v" in _ABL_CACHE:
        return jsonify(_ABL_CACHE["v"])
    with _ABL_LOCK:
        if "v" not in _ABL_CACHE:
            ts = get_testset()
            _ABL_CACHE["v"] = {
                "rows": E.ablation(idx, ts),
                "sweep": E.alpha_sweep(idx, ts),
                "lsa_sweep": E.lsa_k_sweep(idx, ts),
            }
    return jsonify(_ABL_CACHE["v"])


@app.get("/api/suggest")
def api_suggest():
    idx = ensure_index()
    q = (request.args.get("q") or "").strip()
    if not q:
        return jsonify({"suggestions": []})
    toks = T.tokenize_for_query(q)
    out = []
    for t in toks:
        if idx.df(t) == 0 and len(t) >= 2:
            out.extend(T.suggest(t, idx.vocab, max_dist=1, limit=3))
    return jsonify({"suggestions": list(dict.fromkeys(out))[:6]})


_CAT_CACHE = {}


@app.get("/api/catalog")
def api_catalog():
    """语料库总览：类目、每个类目的高频词项、全部文档清单。

    前端"能搜什么"页面的数据源。词项按 df（出现在多少篇标题里）排序，
    只取标题词 —— 标题最能代表文档主题，正文词噪声大。
    """
    idx = ensure_index()
    if "v" in _CAT_CACHE:
        return jsonify(_CAT_CACHE["v"])
    # 语料是用句式模板合成的，模板骨架词（"本文""给出""视角""入门"）
    # 会污染关键词统计。它们不是领域内容词，展示时必须剔除，
    # 否则"计算机领域关键词"会退化成"分析 方法 实践 指南"这种废话。
    TEMPLATE_WORDS = set("""
    本文 本报告 我们 给出 讨论 方向 实验 近期 对比 关注 重点 影响 分析 常见
    实践 方法 基于 视角 重要 入门 指南 未来 问题 关系 变化 趋势 结论 设置
    可复现 显著 改善 表明 结果 提出 方案 研究 梳理 覆盖 环节 落地 成本
    三种 典型 做法 其中 稳定性 更好 量化 调参 建议 围绕 展开 回顾
    基本原理 适用 边界 一起 明显 一组 对照 说明 实际 改进 针对 出发 结合
    一套 分阶段 相关 话题 热度 上升 两条 技术 路线 差异 误解 等同于
    评估 匹配 否则 虚高 人工 标注 规则 生成 判定 只是 提及 真正 主题
    包含 避免 高频 占满 窗口 其他 查询 出现 种类 而非 总 次数 上述
    如下 以下 例如 比如 等等 可能 需要 应该 可以 进行 通过 由于
    """.split())

    def is_content(t):
        """是否为可展示的内容词：非模板词、非单字碎片。"""
        if t in TEMPLATE_WORDS:
            return False
        if len(t) < 2:
            return False
        return True

    def is_clean_token(t):
        """更严格的过滤：用于"词表全貌"展示。

        cut_for_search 会把"受青训影响"切成"受青训"，这种跨词边界碎片
        在真实系统里也会出现（细粒度分词的代价），展示时必须过滤：
        - 必须 >=2 字
        - 非模板词
        - 首字不能是常见虚词/介词残留
        """
        if not is_content(t):
            return False
        if t[0] in "受被把给让对向从到于以为的了着过和与及或而但":
            return False
        return True

    cats = {}
    for d in idx.docs.values():
        cats.setdefault(d.category, []).append(d)

    # ---- 判据一：模板词 vs 内容词 ----
    # 语料由句式模板合成，模板骨架词（"本文""给出""报告"）在 8 个领域里
    # 出现频率几乎相同；真正的领域内容词（"光伏""高血压"）只集中在少数领域。
    # 因此用"词在多少个领域出现过"作为判据：出现在 >=7 个领域的视为模板词。
    # 这比手工维护停用词表更可靠，也更有理论依据。
    term_cat = {}
    for cat, docs in cats.items():
        for d in docs:
            for t in set(idx.title_terms.get(d.doc_id, ())) | set(
                    T.tokenize_for_index(d.body)):
                term_cat.setdefault(t, set()).add(cat)

    n_cats = len(cats)
    def is_template(t):
        return len(term_cat.get(t, ())) >= max(6, n_cats - 1)

    # ---- 判据二：细粒度分词碎片 ----
    # cut_for_search 会切出"受青训""率有"这类跨词边界碎片。
    # 判据：粗粒度 cut() 切不出这个词，就说明它不是独立成词的词，
    # 只是细粒度分词为了召回而产出的片段，展示时应过滤。
    # 复用 semantic 里按 index 缓存的粗粒度词表（全文本 634 篇用 jieba 跑一遍约几秒，
    # 每次请求重算会导致「能搜什么」页首次打开非常慢）
    from .semantic import _coarse_vocab
    coarse_vocab = _coarse_vocab(idx)

    def is_real_word(t):
        return t in coarse_vocab and len(t) >= 2 and not is_template(t)

    def drop_redundant(items):
        """去掉被更长词项包含的短词项。

        jieba 会把"数据库"同时切出"数据""据库"，把"房地产"切出"房地""地产"。
        展示时只保留最长的那个 —— 判据是：短词是长词的子串，且长词的 df
        不小于短词（说明长词同样常见，短词纯属切分冗余）。
        """
        terms = sorted(items, key=lambda x: -len(x["term"]))
        keep = []
        for it in terms:
            redundant = any(
                it["term"] in k["term"] and k["df"] >= it["df"] for k in keep)
            if not redundant:
                keep.append(it)
        return sorted(keep, key=lambda x: -x["df"])

    out = []
    for cat, docs in sorted(cats.items(), key=lambda x: -len(x[1])):
        # 统计该领域内每个词出现在多少篇文档的标题里
        term_df = Counter()
        for d in docs:
            for t in idx.title_terms.get(d.doc_id, ()):
                term_df[t] += 1
        # 只要在该领域 >=15% 文档标题里出现的词，才算"领域关键词"
        thresh = max(2, int(len(docs) * 0.15))
        keywords = [
            {"term": t, "df": c, "idf": round(idx.idf(t), 3)}
            for t, c in term_df.most_common(80)
            if c >= thresh and is_content(t)
        ]
        keywords = drop_redundant(keywords)
        out.append({
            "name": cat,
            "count": len(docs),
            "keywords": keywords[:18],
            "docs": [
                {"doc_id": d.doc_id, "title": d.title, "date": d.date,
                 "source": d.source, "len_body": idx.len_body.get(d.doc_id, 0)}
                for d in sorted(docs, key=lambda x: x.doc_id)
            ],
        })

    # 全库词项规模（用于展示"词表有多大"）
    vocab_by_df = sorted(
        ((t, idx.df(t)) for t in idx.vocab), key=lambda x: -x[1])
    payload = {
        "total_docs": idx.n_docs,
        "total_terms": len(idx.vocab),
        "total_postings": sum(len(v) for v in idx.postings.values()),
        "categories": out,
        "top_terms": [
            {"term": t, "df": c, "idf": round(idx.idf(t), 3)}
            for t, c in vocab_by_df
            if is_real_word(t)
        ][:120],
        # df 分布直方图：展示语料的长尾特性（少数词高频、大量词低频），
        # 比列"最稀有词"更有信息量 —— 后者必然是分词碎片。
        "df_histogram": _df_histogram(idx),
    }
    _CAT_CACHE["v"] = payload
    return jsonify(payload)


def _df_histogram(idx):
    """按 df 分桶统计词项数量，画长尾曲线用。"""
    buckets = [(1, 1), (2, 4), (5, 9), (10, 24), (25, 49),
               (50, 99), (100, 199), (200, 399), (400, 10 ** 9)]
    counts = []
    for lo, hi in buckets:
        n = sum(1 for t in idx.vocab if lo <= idx.df(t) <= hi)
        label = "%d" % lo if lo == hi else ("%d+" % lo if hi > 10 ** 8 else "%d-%d" % (lo, hi))
        counts.append({"range": label, "count": n})
    return counts


# ---------------------------------------------------------------- 静态
@app.get("/")
def root():
    return send_from_directory(WEB, "index.html")


@app.get("/<path:path>")
def static_files(path):
    return send_from_directory(WEB, path)


def main():
    ensure_index()
    get_testset()
    print("docs=%d terms=%d postings=%d" %
          (STATS["docs"], STATS["terms"], STATS["postings"]))
    # 三个后台预热线程互不阻塞：消融（多次 SVD，最慢）、相关搜索（5000 词共现）、目录。
    threading.Thread(target=_warm_ablation, daemon=True).start()
    threading.Thread(target=_warm_related, daemon=True).start()
    threading.Thread(target=_warm_catalog, daemon=True).start()
    app.run(host="127.0.0.1", port=8000, debug=False)


def _warm_ablation():
    """后台预热消融缓存。

    为什么需要：lsa_k_sweep 要跑 9 次 SVD，首次请求要 8.8 秒，
    页面等不及会显示空白。启动时后台先算好，用户点「评测」时秒开。
    """
    try:
        idx = ensure_index()
        ts = get_testset()
        _ABL_CACHE["v"] = {
            "rows": E.ablation(idx, ts),
            "sweep": E.alpha_sweep(idx, ts),
            "lsa_sweep": E.lsa_k_sweep(idx, ts),
        }
    except Exception as e:
        print("warm ablation failed:", e)


def _warm_related():
    try:
        from .related import get_suggester
        get_suggester(ensure_index())
    except Exception as e:
        print("warm related failed:", e)


def _warm_catalog():
    try:
        with app.test_request_context("/api/catalog"):
            api_catalog()
    except Exception as e:
        print("warm catalog failed:", e)


if __name__ == "__main__":
    main()
