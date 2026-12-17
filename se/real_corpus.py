# -*- coding: utf-8 -*-
"""真实语料：抓取中文维基百科条目摘要，生成带真实 URL 的语料。

为什么要换真实语料
------------------
之前的语料是模板合成的，URL 只能是 `example.local` 占位，
结果页里的链接点开是 404 —— 检索系统没法验证「搜出来的东西是真的」。
本脚本通过 zh.wikipedia.org 的 MediaWiki API 拉取条目摘要（exintro），
每条文档保留原始标题与页面 ID，URL 用 `https://zh.wikipedia.org/?curid=<pageid>`：

- 永久链接，不依赖标题转码；
- 点开就是可读的真实页面；
- 数据来源与许可清晰（CC BY-SA 4.0，需署名）。

用法
----
    python -m se.real_corpus            # 抓取并写入 data/corpus.jsonl
    python -m se.real_corpus --check    # 只看各领域能匹配到多少条目

注意事项
--------
- 每个领域给定一组候选标题（人工挑选），API 会对不存在的标题返回 missing，
  对重定向自动跟随（redirects=1）。抓不到时允许缺几个，不影响整体。
- 请求按 20 条标题一批；带重试与退避，避免触发限流。
- 正文截断到 MAX_BODY 字符，控制静态站点的 JSON 体积。
"""
import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://zh.wikipedia.org/w/api.php"
UA = ("MiniSearchCoursework/1.0 "
      "(https://github.com/65481932768624/chinese-search-engine; coursework)")
MAX_BODY = 1200
BATCH = 20
SLEEP = 0.35

# 每个领域的候选条目（标题按中文维基百科的常见写法）。
# 没有出现的标题会在请求结果里被标成 missing，直接跳过。
TITLES = {
    "计算机": [
        "倒排索引", "搜索引擎", "信息检索", "BM25", "TF-IDF", "向量空间模型",
        "隐含语义分析", "中文分词", "分词", "Lucene", "Elasticsearch", "数据库索引",
        "倒排文件", "跳表", "布隆过滤器", "一致性哈希", "哈希表", "缓存",
        "缓存替换算法", "分布式计算", "MapReduce", "Apache Hadoop", "Redis", "Python",
        "正则表达式", "自然语言处理", "文本挖掘", "数据压缩", "无损数据压缩", "信息论",
        "熵编码", "霍夫曼编码", "算术编码", "排序算法", "二分查找", "红黑树", "B树",
        "B+树", "哈希函数", "CAP定理", "负载均衡", "反向代理", "内容分发网络",
        "分布式哈希表", "键值存储", "全文检索", "检索增强生成", "词项频率", "编辑距离",
        "莱文斯坦距离", "同义词", "停用词", "词干提取", "倒排表", "搜索引擎优化",
        "网页排名", "PageRank", "信息抽取", "自动摘要", "文本分类", "聚类分析",
        "余弦相似度", "协同过滤", "AC自动机", "后缀树", "前缀树",
    ],
    "医疗健康": [
        "高血压", "糖尿病", "肿瘤", "癌症", "疫苗", "心血管疾病", "免疫疗法",
        "靶向治疗", "医学影像", "基因检测", "慢性病", "脑卒中", "冠状动脉疾病",
        "血糖", "血压", "抗生素", "随机对照试验", "临床试验", "流行病学", "公共卫生",
        "营养学", "肥胖", "吸烟", "癌症筛查", "放射治疗", "化学治疗", "手术",
        "麻醉", "病理学", "血液学", "内分泌学", "神经学", "传染病", "新型冠状病毒肺炎",
        "流感", "艾滋病", "疟疾", "结核病", "乙肝", "抑郁症", "焦虑症", "精神分裂症",
        "自闭症", "阿尔茨海默病", "帕金森氏病", "癫痫", "哮喘", "慢性阻塞性肺病",
        "肾功能衰竭", "透析", "器官移植", "输血", "免疫系统", "抗生素耐药性",
        "健康检查", "医疗保险", "医保", "药品", "处方药", "中医学", "针灸",
    ],
    "经济金融": [
        "利率", "通货膨胀", "国内生产总值", "货币政策", "股票市场", "投资基金",
        "债券", "汇率", "房地产市场", "供应链", "财政赤字", "贷款市场报价利率",
        "流动性", "估值", "经济增长", "中央银行", "商业银行", "证券交易所",
        "共同基金", "信用评级", "金融衍生工具", "期权", "期货", "外汇", "国际收支",
        "贸易逆差", "关税", "基尼系数", "经济周期", "经济衰退", "失业率",
        "消费者物价指数", "生产者物价指数", "货币供应量", "量化宽松", "财政政策",
        "税收", "增值税", "企业所得税", "个人所得税", "证券投资基金", "私募基金",
        "风险投资", "首次公开募股", "创业板", "科创板", "纳斯达克", "纽约证券交易所",
        "上海证券交易所", "深圳证券交易所", "香港交易所", "人民币", "美元", "数字人民币",
        "比特币", "区块链", "金融科技", "普惠金融", "绿色金融", "资产证券化",
        "信用风险", "市场风险", "操作风险", "巴塞尔协议", "保险公司", "养老金",
        "社保基金", "主权财富基金",
    ],
    "人工智能": [
        "人工智能", "深度学习", "神经网络", "机器学习", "Transformer (机器学习模型)",
        "注意力机制", "大语言模型", "微调", "强化学习", "知识蒸馏", "多模态学习",
        "预训练", "卷积神经网络", "循环神经网络", "长短期记忆", "生成对抗网络",
        "自然语言处理", "计算机视觉", "语音识别", "梯度下降", "反向传播", "过拟合",
        "迁移学习", "词嵌入", "扩散模型", "监督学习", "无监督学习", "自监督学习",
        "半监督学习", "聚类分析", "支持向量机", "决策树", "随机森林", "梯度提升树",
        "K-近邻算法", "朴素贝叶斯分类器", "逻辑回归", "线性回归", "优化算法",
        "随机梯度下降", "损失函数", "交叉熵", "Softmax函数", "自编码器",
        "变分自编码器", "注意力", "自注意力机制", "位置编码", "词元", "提示工程",
        "检索增强生成", "思维链", "模型幻觉", "人工智能对齐", "人工智能安全",
        "具身智能", "自动驾驶", "图像识别", "目标检测", "图像分割", "文本生成",
        "机器翻译", "情感分析", "推荐系统", "AlphaGo", "OpenAI", "ChatGPT", "DeepSeek",
    ],
    "体育": [
        "足球", "篮球", "马拉松", "奥林匹克运动会", "世界杯", "三分球", "青训",
        "足球联赛", "英超", "西甲", "中超", "德甲", "意甲", "法甲", "亚足联冠军联赛",
        "国际足联", "国际奥委会", "羽毛球", "乒乓球", "网球", "游泳", "田径", "体操",
        "排球", "拳击", "一级方程式赛车", "电子竞技", "运动损伤", "康复医学", "兴奋剂",
        "足球场", "越位", "点球", "任意球", "角球", "罚球", "篮板", "助攻", "抢断",
        "盖帽", "投篮", "运球", "足球战术", "防守反击", "控球率", "净胜球",
        "欧洲足球锦标赛", "奥运会", "残奥会", "世界田径锦标赛", "世界游泳锦标赛",
        "温布尔登网球锦标赛", "NBA", "CBA", "中国男子篮球职业联赛",
        "中国足球协会超级联赛", "中国国家足球队", "梅西", "克里斯蒂亚诺·罗纳尔多",
        "姚明", "刘翔", "林丹", "马龙", "孙杨", "全红婵", "足球运动员", "守门员",
    ],
    "教育": [
        "高考", "考研", "在线教育", "翻转课堂", "慕课", "素质教育", "义务教育", "学区",
        "教师", "课程", "布鲁姆分类学", "间隔重复", "形成性评价", "高等教育", "双一流",
        "成人教育", "职业教育", "幼儿教育", "特殊教育", "家庭教育", "教育心理学",
        "学习理论", "建构主义 (学习理论)", "行为主义", "认知负荷", "元认知",
        "学习风格", "考试", "科举", "初中", "高中", "大学", "学士", "硕士", "博士",
        "研究生", "学位", "学分", "学费", "奖学金", "助学金", "留学生",
        "国际学生评估项目", "学生", "学制", "课程思政", "基础教育", "双减政策",
        "教育公平", "教育技术", "远程教育", "多媒体学习", "微课", "项目式学习",
        "合作学习", "课堂管理", "教育评价", "教师专业发展", "教材", "课程标准",
        "语文", "数学", "英语", "物理", "化学", "生物", "历史", "地理", "政治",
    ],
    "环境能源": [
        "碳中和", "碳达峰", "光伏", "储能", "新能源汽车", "锂离子电池", "电池回收",
        "风电", "电网", "可再生能源", "全球变暖", "碳交易", "碳排放", "绿色能源",
        "太阳能", "核能", "水能", "氢能", "生物质能", "气候变化", "温室气体",
        "二氧化碳", "化石燃料", "煤炭", "石油", "天然气", "能源效率", "节能",
        "碳足迹", "碳捕集与封存", "巴黎协定", "京都议定书", "联合国气候变化框架公约",
        "政府间气候变化专门委员会", "可持续发展", "循环经济", "垃圾焚烧", "垃圾分类",
        "污水处理", "生态保护", "湿地", "森林", "植树造林", "空气污染", "雾霾",
        "PM2.5", "水污染", "土壤污染", "环境监测", "环境影响评价", "绿色建筑",
        "智能电网", "分布式发电", "微电网", "充电桩", "换电", "燃料电池", "氢燃料电池",
        "电动汽车", "混合动力汽车", "生物柴油", "乙醇燃料",
    ],
    "生活消费": [
        "咖啡", "茶叶", "绿茶", "红茶", "直播带货", "电子商务", "消费", "消费者行为",
        "冷链", "团购", "会员", "品牌", "零售", "新零售", "外卖", "民宿", "旅游",
        "咖啡豆", "拿铁咖啡", "美式咖啡", "卡布奇诺", "速溶咖啡", "咖啡馆", "手冲咖啡",
        "茶", "乌龙茶", "普洱", "白茶", "黄茶", "黑茶", "花茶", "奶茶", "咖啡因",
        "茶多酚", "咖啡机", "优惠券", "促销", "购物中心", "超市", "便利店", "电商平台",
        "短视频", "社交媒体", "粉丝经济", "网红经济", "口碑营销", "个性化推荐",
        "价格歧视", "锚定效应", "消费心理学", "信用卡", "分期付款", "移动支付",
        "支付宝", "微信支付", "快递", "物流", "生鲜电商", "社区团购", "消费升级",
        "二手交易", "共享经济", "共享单车", "网约车", "在线旅游",
    ],
    "法律合规": [
        "合同法", "民法典", "知识产权", "侵权责任", "劳动法", "公司法", "个人信息保护法",
        "反垄断法", "消费者权益保护法", "诉讼时效", "举证责任", "仲裁", "竞业限制",
        "股权转让", "电子签名", "合规", "尽职调查", "数据安全法", "网络安全法",
        "刑事诉讼法", "民事诉讼法", "行政诉讼法", "刑法", "宪法", "著作权法", "专利法",
        "商标法", "反不正当竞争法", "劳动合同法", "社会保险法", "未成年人保护法",
        "妇女权益保障法", "环境保护法", "证券法", "商业银行法", "保险法", "信托法",
        "破产法", "税收征收管理法", "行政处罚法", "行政许可法", "行政复议法",
        "国家赔偿法", "律师法", "公证法", "人民调解法", "婚姻法", "继承法", "物权法",
        "担保法", "票据法", "海商法", "国际法", "国际私法",
    ],
    "制造业": [
        "精益生产", "设备综合效率", "预测性维护", "数控机床", "工业机器人", "数字孪生",
        "可编程逻辑控制器", "制造执行系统", "SCADA", "柔性制造", "六西格玛", "质量控制",
        "供应链管理", "模具", "传感器", "生产线", "良品率", "工业4.0", "智能制造",
        "计算机集成制造", "企业资源计划", "物料需求计划", "看板", "准时制生产",
        "全面质量管理", "统计过程控制", "工业工程", "自动化", "敏捷制造", "增材制造",
        "3D打印", "工业设计", "机械加工", "车床", "铣床", "冲压", "铸造", "锻造",
        "焊接", "热处理", "表面处理", "装配线", "数控系统", "PLC", "伺服电机", "变频器",
        "工业互联网", "物联网", "机器视觉", "可靠性工程", "故障诊断", "振动分析",
        "轴承", "库存管理", "仓库管理系统", "物流自动化", "AGV", "制造业",
        "中国制造2025", "工业增加值", "产能利用率",
    ],
    "城市规划": [
        "城市规划", "容积率", "城市更新", "职住平衡", "步行城市", "绿地", "地下管网",
        "交通拥堵", "智慧城市", "历史街区", "控制性详细规划", "土地利用", "地理信息系统",
        "遥感", "建筑信息模型", "城市交通", "公共交通", "轨道交通", "地铁", "快速公交",
        "城市设计", "城市总体规划", "城市规划区", "基础设施", "市政工程", "城市防洪",
        "海绵城市", "城市热岛效应", "城市蔓延", "郊区化", "城镇化", "城市化", "人口密度",
        "建成区", "建筑密度", "绿地率", "天际线", "城市肌理", "旧城改造", "棚户区改造",
        "保障性住房", "社区规划", "公共服务设施", "15分钟生活圈", "邻里单位",
        "新城市主义", "田园城市", "卫星城市", "都市圈", "城市群", "京津冀城市群",
        "长三角城市群", "粤港澳大湾区", "雄安新区", "城市管理", "智慧交通", "交通规划",
        "道路网密度", "路网结构", "慢行交通",
    ],
    "农业食品": [
        "农业", "土壤肥力", "病虫害", "灌溉", "育种", "农药残留", "冷链物流", "有机农业",
        "轮作", "温室", "收割", "饲料", "食品安全", "测土配方施肥", "无人机植保",
        "滴灌", "土壤传感器", "卫星遥感", "基因编辑", "转基因作物", "杂交水稻", "袁隆平",
        "作物", "水稻", "小麦", "玉米", "大豆", "马铃薯", "蔬菜", "水果", "畜牧业",
        "渔业", "水产养殖", "家禽", "养猪业", "饲料转化率", "粮食安全", "粮食产量",
        "农业机械化", "收割机", "拖拉机", "农药", "化肥", "氮肥", "磷肥", "钾肥",
        "复合肥", "有机肥", "土壤", "土壤污染", "水土流失", "盐碱地", "旱作农业",
        "节水农业", "设施农业", "食物里程", "食品加工", "食品添加剂", "食品标签",
        "食品安全法", "膳食指南", "营养", "农产品", "农业合作社", "家庭农场", "乡村振兴",
        "智慧农业", "农业无人机", "遥感监测", "农作物病害", "蝗灾", "蝗虫", "草地贪夜蛾",
    ],
}


# 每线程复用一个 HTTPS 长连接。之前的实现每次请求都 urlopen（新建连接），
# 本机到 zh.wikipedia.org 的连接建立很慢，632 个标题要十几分钟；
# 复用连接后每个请求只有传输时间，快一个数量级。
_TLS = threading.local()


def _conn():
    c = getattr(_TLS, "conn", None)
    if c is None:
        c = http.client.HTTPSConnection("zh.wikipedia.org", timeout=30)
        _TLS.conn = c
    return c


def _request(params):
    qs = urllib.parse.urlencode(params)
    path = "/w/api.php?" + qs
    last = None
    for attempt in range(4):
        try:
            c = _conn()
            c.request("GET", path, headers={"User-Agent": UA, "Connection": "keep-alive"})
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise RuntimeError("HTTP %d" % r.status)
            data = json.loads(body.decode("utf-8"))
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except Exception as e:  # noqa: BLE001 —— 网络错误统一重试
            last = e
            try:
                _conn().close()
            except Exception:
                pass
            _TLS.conn = None
            time.sleep(1.5 * (attempt + 1))
    raise last


def _query(params):
    """统一补上公共参数。"""
    p = {
        "action": "query", "format": "json", "formatversion": "2",
        "variant": "zh-cn", "converttitles": "1",
    }
    p.update(params)
    return _request(p)


def _clean_text(text, limit=MAX_BODY):
    s = " ".join((text or "").split())
    if len(s) > limit:
        s = s[:limit].rstrip() + "…"
    return s


def _is_disambig(title, extract):
    """消歧义页没有检索价值，跳过。"""
    if len(extract) < 30:
        return True
    head = extract[:80]
    return ("可以指" in head) or ("可能指" in head) or ("消歧义" in title)


def _fetch_one(title):
    """抓单个条目，返回 page dict 或 None。

    为什么不用 exintro：用导语时 632 篇里「碳中和」只出现 1 篇（它自己），
    长尾词太稀疏，相关搜索全空。改成抓完整正文并截前 1200 字
    （API 的 exchars 上限是 1200）。整篇提取一次只能拿一个标题
    （exlimit 会被强制为 1），所以逐条并发请求。
    """
    data = _query({
        "prop": "extracts|revisions", "explaintext": "1", "exchars": "1200",
        "rvprop": "timestamp", "titles": title, "redirects": "1",
    })
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None
    p = pages[0]
    if p.get("missing") or p.get("invalid") or not p.get("pageid"):
        return None
    return p


def _cache_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "wiki_cache.jsonl")


def _load_cache():
    """每条抓取结果都追加进 cache 文件，重跑时跳过 —— 网络时不时超时，
    没有断点续传的话跑一半失败就得从头再来（真的踩过）。"""
    cache = {}
    path = _cache_path()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    o = json.loads(line)
                    cache[o["title"]] = o["page"]
                except Exception:
                    pass
    return cache


def fetch_docs(per_category=None, verbose=True, workers=3):
    """抓取所有领域，返回 doc dict 列表（doc_id 连续编号）。"""
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    seen_title = set()
    for cat, titles in TITLES.items():
        for t in dict.fromkeys(titles):
            if t in seen_title:
                continue
            seen_title.add(t)
            jobs.append((cat, t))

    cache = _load_cache()
    todo = [ct for ct in jobs if ct[1] not in cache]
    if verbose:
        print("需要请求 %d 个条目（已有缓存 %d），%d 线程并发..." %
              (len(todo), len(cache), workers), flush=True)
    done = [0]
    lock = threading.Lock()
    cpath = _cache_path()
    failed = [0]

    def _job(ct):
        title = ct[1]
        p = cache.get(title)
        if p is None:
            try:
                p = _fetch_one(title)
            except Exception:
                p = None
            if p is None:
                with lock:
                    failed[0] += 1
                return ct[0], None
            with lock:
                with open(cpath, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"title": title, "page": p}, ensure_ascii=False) + "\n")
                cache[title] = p
        with lock:
            done[0] += 1
            if verbose and done[0] % 50 == 0:
                print("  ... %d/%d" % (done[0], len(todo)), flush=True)
        return ct[0], p

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_job, todo))
    if verbose:
        print("本轮失败 %d 个（重跑会自动重试）" % failed[0])
    results = [(ct[0], cache.get(ct[1])) for ct in jobs]

    docs, seen = [], set()
    per_cat = {}
    for cat, p in results:
        if p is None:
            continue
        pid = p.get("pageid")
        extract = _clean_text(p.get("extract", ""))
        if not pid or pid in seen or _is_disambig(p.get("title", ""), extract):
            continue
        seen.add(pid)
        rev = (p.get("revisions") or [{}])[0].get("timestamp", "")
        title = p.get("title", "")
        # 维基 API 的 variant=zh-cn 会把摘要转成简体，但页面标题仍是原文
        # （「高血壓」「藥品」），导致标题与传统词都搜不到简体查询。
        # 用 zhconv 统一成简体。
        try:
            import zhconv
            title = zhconv.convert(title, "zh-cn")
            extract = zhconv.convert(extract, "zh-cn")
        except Exception:
            pass
        if per_category and per_cat.get(cat, 0) >= per_category:
            continue
        docs.append({
            "doc_id": len(docs) + 1,
            "title": title,
            "body": extract,
            "url": "https://zh.wikipedia.org/?curid=%d" % pid,
            "category": cat,
            "source": "中文维基百科",
            "genre": "百科",
            "date": rev[:10] if rev else "",
        })
        per_cat[cat] = per_cat.get(cat, 0) + 1
    if verbose:
        for cat in TITLES:
            print("%-6s %3d 条" % (cat, per_cat.get(cat, 0)))
    return docs


def save(docs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="输出路径，默认 data/corpus.jsonl")
    ap.add_argument("--per-category", type=int, default=None)
    ap.add_argument("--check", action="store_true", help="只抓取，不写文件")
    args = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(here, "data", "corpus.jsonl")

    docs = fetch_docs(per_category=args.per_category)
    print("total:", len(docs))
    if args.check:
        return
    save(docs, out)
    print("written:", out, "%.0f KB" % (os.path.getsize(out) / 1024))


if __name__ == "__main__":
    if hasattr(sys.stdout, "buffer"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
