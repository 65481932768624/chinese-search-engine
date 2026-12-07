# -*- coding: utf-8 -*-
"""语料层：按文档体裁生成中文语料。

v1 的问题：所有文档共用 8 个句式模板，只是替换领域词。结果每篇都像
「XXX 的 YYY 在近期研究中受到关注」，一眼看出是模板拼装。

v2 的做法：先分体裁，再按体裁组织内容。
- 技术博客 / 教程：有步骤、有踩坑、有代码感
- 新闻资讯：有时间、有事件、有引述
- 行业报告：有数据、有结论、有趋势判断
- 学术论文：有方法、有实验、有局限
- 问答社区：有提问、有回答、有补充

不同体裁的句式、人称、信息密度都不同，混在一起才像真实语料。
同时保留真实检索语料的核心特征：
- 长尾分布：少数文档长、多数短
- 同义词混用
- 错别字与重复句噪声
- 标题长度差异大
"""
import json
import os
import random

# ---------------------------------------------------------------- 领域知识
DOMAINS = {
    "计算机": {
        "core": ["倒排索引", "分词", "BM25", "TF-IDF", "向量空间模型", "短语查询",
                 "位置索引", "查询扩展", "相关性排序", "召回率", "精确率", "倒排表",
                 "词项", "文档频率", "缓存", "分布式索引", "语义检索", "拼写纠错"],
        "tech": ["Python", "Lucene", "Elasticsearch", "Redis", "倒排文件", "跳表",
                 "压缩编码", "分片", "副本", "归并"],
        "metric": ["查询延迟", "索引体积", "内存占用", "吞吐量", "命中率", "召回效果"],
        "metric_time": ["查询延迟", "响应时间", "索引构建耗时", "首屏时间"],
        "action": ["实现", "优化", "重构", "压测", "调优", "迁移", "对比", "验证"],
        "scene": ["搜索框", "后台服务", "离线索引", "线上集群", "日志分析"],
    },
    "医疗健康": {
        "core": ["高血压", "糖尿病", "肿瘤", "疫苗", "血糖", "血压", "慢性病",
                 "心血管", "免疫治疗", "靶向治疗", "影像诊断", "基因检测",
                 "早期筛查", "并发症", "随访", "临床试验"],
        "tech": ["CT", "核磁共振", "血液检测", "基因测序", "病理切片", "动态监测"],
        "metric": ["患者预后", "治疗有效率", "复发率", "并发症发生率", "生活质量",
                   "生存期", "住院天数"],
        "metric_time": ["平均住院天数", "随访间隔", "确诊周期"],
        "action": ["随访", "筛查", "干预", "评估", "统计", "观察", "对比"],
        "scene": ["门诊", "病房", "社区筛查", "体检中心", "随访档案"],
    },
    "经济金融": {
        "core": ["利率", "通货膨胀", "GDP", "货币政策", "股市", "基金", "债券",
                 "汇率", "房地产", "供应链", "财政赤字", "LPR", "流动性",
                 "估值", "消费复苏", "经济增长"],
        "tech": ["央行", "商业银行", "交易所", "公募基金", "评级机构", "监管"],
        "metric": ["资产定价", "风险敞口", "资金成本", "市场波动", "收益率",
                   "杠杆率", "信用利差"],
        "metric_time": ["回款周期", "结算周期", "账期"],
        "action": ["测算", "复盘", "预测", "跟踪", "评估", "对冲"],
        "scene": ["一级市场", "二级市场", "银行间市场", "债券市场", "外汇市场"],
    },
    "人工智能": {
        "core": ["深度学习", "神经网络", "Transformer", "大模型", "强化学习",
                 "微调", "知识蒸馏", "多模态", "注意力机制", "预训练",
                 "对齐", "推理加速", "量化", "提示工程", "RAG"],
        "tech": ["PyTorch", "GPU", "显存", "分布式训练", "LoRA", "混合精度",
                 "推理引擎", "向量数据库"],
        "metric": ["模型精度", "推理延迟", "显存占用", "泛化能力", "幻觉率",
                   "训练成本", "上下文长度"],
        "metric_time": ["推理延迟", "训练耗时", "首 token 延迟", "收敛时间"],
        "action": ["训练", "微调", "评测", "蒸馏", "压缩", "对齐", "部署"],
        "scene": ["训练集群", "推理服务", "离线批处理", "边缘设备", "对话系统"],
    },
    "体育": {
        "core": ["足球", "篮球", "马拉松", "奥运会", "世界杯", "联赛", "青训",
                 "战术", "体能", "伤病", "转会", "季后赛", "三分球", "越位",
                 "主场", "点球"],
        "tech": ["视频回放", "数据分析", "运动手环", "GPS 背心", "康复设备"],
        "metric": ["胜率", "控球率", "跑动距离", "投篮命中率", "净胜球", "排名"],
        "metric_time": ["恢复周期", "备战周期"],
        "action": ["复盘", "轮换", "备战", "签约", "调整", "训练"],
        "scene": ["主场", "客场", "训练基地", "更衣室", "青训营"],
    },
    "教育": {
        "core": ["高考", "考研", "课程标准", "双减", "在线教育", "教学法",
                 "作业设计", "评价体系", "学科素养", "翻转课堂", "混合式教学",
                 "题库", "招生", "教学设计"],
        "tech": ["在线平台", "智能批改", "学习分析", "慕课", "题库系统"],
        "metric": ["学习效果", "课堂参与度", "教学效率", "学生负担", "成绩分布",
                   "完课率"],
        "metric_time": ["批改耗时", "备课时间", "答疑响应时间"],
        "action": ["设计", "实施", "评价", "改革", "调研", "试点"],
        "scene": ["课堂", "教研组", "线上平台", "家长会", "校本课程"],
    },
    "环境能源": {
        "core": ["碳中和", "碳达峰", "光伏", "风电", "储能", "碳排放", "新能源汽车",
                 "氢能", "电网", "气候变化", "碳交易", "能耗", "电池回收",
                 "新能源", "消纳"],
        "tech": ["锂电池", "电解槽", "逆变器", "智能电表", "碳捕集", "虚拟电厂"],
        "metric": ["碳排放强度", "能源结构", "发电成本", "消纳能力", "减排潜力",
                   "度电成本", "转换效率"],
        "metric_time": ["并网周期", "建设周期"],
        "action": ["测算", "评估", "规划", "改造", "监测", "预测"],
        "scene": ["发电侧", "用电侧", "碳市场", "工业园区", "城市电网"],
    },
    "生活消费": {
        "core": ["咖啡", "茶叶", "菜谱", "健身", "旅游", "露营", "家电", "电商",
                 "直播带货", "短视频", "消费券", "预制菜", "宠物", "母婴",
                 "露营装备", "手冲"],
        "tech": ["小程序", "社区团购", "冷链物流", "私域流量", "会员体系"],
        "metric": ["口感", "性价比", "复购率", "用户体验", "口碑", "客单价",
                   "转化率"],
        "metric_time": ["配送时长", "出餐时间", "等待时间"],
        "action": ["测评", "对比", "试吃", "选购", "复购", "种草"],
        "scene": ["线下门店", "直播间", "社区团购", "电商详情页", "会员群"],
    },
}

# ---------------------------------------------------------------- 体裁模板
# 每个体裁有：标题模板、开头、主体句式、结尾。句式之间不共享，
# 保证不同体裁读起来风格明显不同。

GENRES = {
    "技术博客": {
        "weight": 3,
        "titles": [
            "{t1}踩坑记录：{metric_t}从 {ms} 降到 {ms2}",
            "我们如何把{t1}的{metric}优化 {x}",
            "聊聊{t1}：{tech}选型与{metric}实测",
            "重写{t1}之后，{metric}变化有点意外",
            "{t1}调优笔记：{tech} 与 {tech2} 的取舍",
        ],
        "open": [
            "上周把{t1}的实现在{scene}上跑了一遍，结果不太符合预期。",
            "先说结论：{t1}的{metric}受{tech}影响很大，换掉之后差别明显。",
            "这篇记录一下{t1}的优化过程，避免下次再走弯路。",
            "团队最近在做{t1}，我在{scene}这边负责{action}。",
        ],
        "body": [
            "最开始用的是{tech}，{metric_t}大概在 {ms} 左右，但{core2}一多就撑不住了。",
            "翻了下{t1}的实现，发现瓶颈在{tech}这一层，不是我们一开始猜的{core2}。",
            "换成{tech2}之后{metric}降下来了，代价是{core2}的处理逻辑要重写一遍。",
            "中间试过{core2}的方案，理论上更优雅，实际{metric}反而更差，放弃了。",
            "有个细节容易忽略：{core2}的{action}顺序会影响最终{metric}。",
            "压测的时候用{num1} 条数据，{metric_t}稳定在 {ms}，比预期好一些。",
            "顺手把{core2}也改了，虽然跟{t1}关系不大，但省了不少{metric}。",
            "需要注意的是，{tech}在{scene}里的表现和本地测试差别挺大。",
            "如果数据量再翻一倍，{core2}这块估计还得再拆一层。",
            "踩过的坑：{core2}和{core2b}同时改，出问题很难定位。",
        ],
        "close": [
            "目前{metric_t}是 {ms}，还没到理想值，后面继续看{core2}这块。",
            "结论是{tech}在{scene}场景下够用，但{core2}要单独处理。",
            "有类似需求的可以参考下，欢迎交流{core2}的做法。",
            "下一步打算把{core2}也接进来，看看{metric}还能不能压。",
        ],
    },
    "新闻资讯": {
        "weight": 2,
        "titles": [
            "{org}发布{core1}新进展，{metric}受关注",
            "{core1}领域迎来变化：{org}披露最新{metric}",
            "关于{core1}，{org}给出新说法",
            "{core1}热度上升，{scene}成焦点",
        ],
        "open": [
            "据{org}消息，{core1}相关方案近日在{scene}落地，{metric}成为讨论重点。",
            "本周{core1}话题持续升温，多方在{scene}给出了不同判断。",
            "{org}在近期一次说明中提到，{core1}的推进节奏会参考{metric}的变化。",
        ],
        "body": [
            "有从业者表示，{core1}的实际效果还要看{metric}能否稳定。",
            "从公开信息看，{core2}与{core1}的关联比外界想象更紧密。",
            "{org}相关人士称，{core2}的处理方式仍在调整，暂无明确时间表。",
            "业内人士分析，{core1}短期内对{metric}的影响有限，中长期值得观察。",
            "值得注意的是，{scene}对{core2}的接受度存在明显差异。",
            "此前有观点认为{core2}会很快普及，目前看推进比预期慢。",
            "多方反馈显示，{metric}是当前{core1}落地的主要制约因素。",
        ],
        "close": [
            "后续进展仍需观察{metric}的数据变化。",
            "相关方案能否推广，取决于{core2}的配套是否跟上。",
            "截至发稿，{org}尚未就{core2}给出进一步说明。",
        ],
    },
    "行业报告": {
        "weight": 2,
        "titles": [
            "{year}年{core1}行业报告：{metric}与趋势",
            "{core1}市场观察：{metric}拆解",
            "{core1}年度盘点：{num1} 项关键指标",
        ],
        "open": [
            "本报告基于{num1} 家样本企业的调研数据，梳理{core1}在{scene}的现状。",
            "报告期内，{core1}整体{metric}较上一年度出现结构性变化。",
            "以下从{core1}、{core2}、{metric}三个维度展开分析。",
        ],
        "body": [
            "从结构看，{core1}占比提升至 {pct}，主要来自{scene}的增量。",
            "{core2}的集中度进一步提高，头部企业{metric}明显优于中位数。",
            "分区域看，{scene}的{core1}渗透率高于平均水平，{core2}仍有空间。",
            "成本端，{tech}价格下行对{metric}形成支撑。",
            "需求端，{core2}的增速快于{core1}，但基数较小。",
            "风险方面，{core2}的波动可能传导至{metric}，需要持续跟踪。",
            "与上期相比，{core1}的{metric}改善幅度约 {pct}。",
            "样本中约 {pct} 的企业已开始布局{core2}，但多数仍在验证阶段。",
        ],
        "close": [
            "综合判断，{core1}中期仍有增长空间，{metric}是关键观察指标。",
            "建议关注{core2}的边际变化，以及{tech}带来的成本重构。",
            "本报告数据截至{year}年末，后续将按季度更新。",
        ],
    },
    "学术论文": {
        "weight": 2,
        "titles": [
            "基于{tech}的{core1}方法研究",
            "{core1}中的{core2}问题：一个{tech}视角",
            "面向{scene}的{core1}优化",
            "{core1}与{core2}的联合建模",
        ],
        "open": [
            "摘要：针对{scene}中{core1}的{metric}问题，本文提出一种基于{tech}的方法。",
            "现有{core1}研究多集中于{core2}，对{metric}的讨论相对不足。",
            "本文关注{core1}在{scene}场景下的{metric}表现，尝试给出可复现的结论。",
        ],
        "body": [
            "我们构建了包含 {num1} 条样本的数据集，覆盖{core2}的主要形态。",
            "方法上，先用{tech}做初步处理，再对{core2}进行联合优化。",
            "对比基线包括{core2}的常规做法与{tech2}方案，评价指标为{metric}。",
            "实验结果显示，所提方法在{metric}上较基线提升约 {pct}。",
            "消融实验表明，{core2}模块贡献了主要增益，去掉后{metric}下降明显。",
            "在{scene}的真实数据上，方法的{metric}同样优于对比方案。",
            "需要指出，{tech}对超参较敏感，{metric}在不同设置下波动较大。",
            "进一步分析发现，{core2}的分布偏移是误差的主要来源。",
        ],
        "close": [
            "局限在于样本规模有限，{core2}的覆盖仍不充分。",
            "后续工作将引入{tech2}，进一步验证在{scene}的适用性。",
            "本文方法在{metric}上的优势需要更大规模实验确认。",
        ],
    },
    "问答社区": {
        "weight": 1,
        "titles": [
            "{core1}的{metric}怎么提升？",
            "求问：{core1}和{core2}到底有什么区别",
            "{core1}入门，{tech}该怎么选",
            "为什么我的{core1}{metric}一直上不去",
        ],
        "open": [
            "如题，最近在做{core1}，{metric}卡住了，想请教下思路。",
            "看了不少{core1}的资料，还是没搞懂{core2}这块，求指点。",
            "背景：{scene}场景，数据量大概 {num1}，{metric}要求比较高。",
        ],
        "body": [
            "先说我的理解：{core1}本质上是{core2}的一种处理方式，不确定对不对。",
            "试过{tech}，{metric}有改善但不多，是不是方向错了？",
            "楼上说的有道理，补充一点：{core2}和{core1}其实不是一回事。",
            "我之前也遇到过，最后发现是{core2}没处理干净，{metric}才上不去。",
            "建议先看{metric}的分布，再决定要不要上{tech}。",
            "实测{tech2}比{tech}快不少，但{core2}的精度会掉。",
            "如果只是{scene}这种规模，{tech}应该够了，不用上{core2}那套。",
        ],
        "close": [
            "感谢各位，我先按{core2}的思路试试，有结果再来更新。",
            "总结一下：{core1}的{metric}主要看{core2}，{tech}是次要因素。",
            "已解决，确实是{core2}的问题，{metric}恢复正常了。",
        ],
    },
}

ORGS = ["某研究院", "行业协会", "头部厂商", "第三方机构", "技术社区", "多家媒体"]
# 来源名与体裁分开：同一体裁可以来自不同渠道
SOURCES = {
    "技术博客": ["团队博客", "个人专栏", "技术周刊", "工程笔记"],
    "新闻资讯": ["综合媒体", "行业快讯", "地方媒体", "财经频道"],
    "行业报告": ["研究机构", "咨询公司", "券商研报", "行业协会"],
    "学术论文": ["期刊论文", "会议论文", "预印本", "学位论文"],
    "问答社区": ["技术问答", "经验分享", "讨论帖", "求助帖"],
}


def _fill(tpl, ctx, rng):
    """填充模板占位符，缺的键随机补。"""
    def get(key):
        if key in ctx:
            return ctx[key]
        if key == "org":
            return rng.choice(ORGS)
        if key == "num1":
            return str(rng.choice([120, 300, 500, 800, 1200, 2000, 5000, 12000]))
        if key == "num2":
            return str(rng.choice([12, 18, 25, 30, 35, 40, 45, 55, 60, 70, 85]))
        if key == "pct":
            return str(rng.choice([12, 18, 25, 30, 35, 40, 45, 55, 60, 70, 85])) + "%"
        if key == "ms":
            return str(rng.choice([8, 12, 15, 20, 25, 30, 45, 60, 80, 120])) + "ms"
        if key == "x":
            return str(rng.choice([1.5, 2, 2.5, 3, 4, 5, 8, 10])) + " 倍"
        if key == "year":
            return str(rng.choice([2022, 2023, 2024, 2025]))
        return key

    import re
    def rep(m):
        return get(m.group(1))
    return re.sub(r"\{(\w+)\}", rep, tpl)


def _mk_doc(doc_id, domain, genre_name, rng):
    d = DOMAINS[domain]
    g = GENRES[genre_name]

    def pick(pool, k=1):
        return rng.sample(pool, min(k, len(pool)))

    core1 = pick(d["core"])[0]
    core2 = pick(d["core"])[0]
    while core2 == core1:
        core2 = pick(d["core"])[0]
    core2b = pick(d["core"])[0]
    tech = pick(d["tech"])[0]
    tech2 = pick(d["tech"])[0]
    while tech2 == tech:
        tech2 = pick(d["tech"])[0]
    metric = pick(d["metric"])[0]
    metric_t = pick(d.get("metric_time") or d["metric"])[0]
    act = pick(d["action"])[0]
    scene = pick(d["scene"])[0]

    ctx = {
        "core1": core1, "core2": core2, "core2b": core2b,
        "tech": tech, "tech2": tech2, "metric": metric, "metric_t": metric_t,
        "action": act, "scene": scene,
        "t1": core1, "t2": core2, "t3": tech,
        "org": rng.choice(ORGS),
        "num1": str(rng.choice([120, 300, 500, 800, 1200, 2000, 5000, 12000])),
        "num2": str(rng.choice([12, 18, 25, 30, 35, 40, 45, 55, 60, 70, 85])),
        "pct": str(rng.choice([12, 18, 25, 30, 35, 40, 45, 55, 60, 70, 85])) + "%",
        "ms": str(rng.choice([8, 12, 15, 20, 25, 30, 45, 60, 80, 120])) + "ms",
        "ms2": str(rng.choice([3, 5, 8, 10, 12, 15, 20])) + "ms",
        "x": str(rng.choice([1.5, 2, 2.5, 3, 4, 5, 8, 10])) + " 倍",
        "year": str(rng.choice([2022, 2023, 2024, 2025])),
    }

    title = _fill(rng.choice(g["titles"]), ctx, rng)

    # 同一篇文档内不允许重复使用同一句式 —— 否则会出现
    # "翻了下缓存的实现…" 连出现两次这种一眼假的重复。
    # 做法：对候选池洗牌后顺序取用，用尽则允许重复。
    def draw(pool, n, used):
        avail = [t for t in pool if t not in used]
        if not avail:
            used.clear()
            avail = list(pool)
        rng.shuffle(avail)
        picked = avail[:n]
        used.update(picked)
        return picked

    used = set()
    opens = draw(g["open"], 1, used)
    bodies = draw(g["body"], rng.randint(2, 5), used)
    closes = draw(g["close"], 1, used)

    parts = [_fill(t, ctx, rng) for t in opens]
    parts += [_fill(t, ctx, rng) for t in bodies]
    parts += [_fill(t, ctx, rng) for t in closes]
    body = "".join(parts)

    # 噪声：错别字 / 重复句，模拟真实语料脏数据
    if rng.random() < 0.08 and len(core1) >= 3:
        # 模拟手误：相邻两字互换，比生造字更真实
        i = rng.randint(0, len(core1) - 2)
        typo = core1[:i] + core1[i + 1] + core1[i] + core1[i + 2:]
        body = body.replace(core1, typo, 1)
    if rng.random() < 0.05:
        s = body.split("。")
        if len(s) > 2:
            body += s[1] + "。"

    y = rng.choice([2022, 2023, 2024, 2025])
    return {
        "doc_id": doc_id,
        "title": title,
        "body": body,
        "url": "https://example.local/%s/%04d" % (domain, doc_id),
        "category": domain,
        "source": rng.choice(SOURCES[genre_name]),
        "genre": genre_name,
        "date": "%04d-%02d-%02d" % (y, rng.randint(1, 12), rng.randint(1, 28)),
    }


def build(n_per_cat=90, seed=20251205):
    """每个领域 n_per_cat 篇，体裁按权重分布。"""
    rng = random.Random(seed)
    genres, weights = [], []
    for name, g in GENRES.items():
        genres.append(name)
        weights.append(g["weight"])

    docs = []
    did = 1
    for domain in DOMAINS:
        for _ in range(n_per_cat):
            genre = rng.choices(genres, weights=weights, k=1)[0]
            docs.append(_mk_doc(did, domain, genre, rng))
            did += 1
    return docs


def save_jsonl(docs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(here, "data", "corpus.jsonl")
    docs = build()
    save_jsonl(docs, out)
    print("docs:", len(docs), "->", out)
    lens = [len(d["title"]) + len(d["body"]) for d in docs]
    print("chars avg %d, min %d, max %d" % (sum(lens) // len(lens), min(lens), max(lens)))
    from collections import Counter
    print("genres:", dict(Counter(d["genre"] for d in docs)))
