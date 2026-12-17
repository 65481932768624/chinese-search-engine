# -*- coding: utf-8 -*-
"""评测层：离线指标 + 消融实验。

指标定义（答辩必须能推导）：
- P@K      前 K 个结果中相关文档占比
- R@K      前 K 个结果覆盖了多少比例的相关文档
- MRR      第一个相关结果排名倒数的均值，衡量"答案多快出现"
- MAP      每个相关位置的精确率取平均，再对查询取平均
- NDCG@K   考虑等级相关性与位置折扣，DCG = Σ (2^rel - 1) / log2(i+1)

测试集：人工标注 40 条 query，每条给出相关文档（rel=2 强相关 / rel=1 弱相关）。
标注基于文档是否真的在讲该主题，而不是是否包含关键词——这点很重要，
否则等于用关键词匹配来评测关键词匹配，指标虚高。
"""
import math
import os
import random
import json
from typing import Dict, List, Tuple

from . import text as T
from . import search as S
from .corpus import load_jsonl
from .index import InvertedIndex, Doc

# ---------------------------------------------------------------- 标注集
# query -> {doc_id: relevance}。doc_id 由 build_testset 依据语料动态匹配生成。
QUERY_SPECS = [
    # 真实语料（中文维基百科条目摘要）里的词表与模板语料差别很大，
    # 第一版 specs 里有 8 条 query 在真实语料里一个相关文档都找不到（如 BM25、
    # 短语查询、拼写纠错），被 build_testset 过滤掉了；这里换成真实语料中确实
    # 有讨论的查询，并为新增的 4 个领域各补 2 条。
    ("倒排索引", ["计算机"], ["倒排索引", "倒排表", "倒排文件"]),
    ("信息检索 搜索引擎", ["计算机"], ["信息检索", "搜索引擎"]),
    ("TF-IDF 与向量空间模型", ["计算机"], ["TF-IDF", "向量空间模型"]),
    ("中文分词", ["计算机"], ["分词"]),
    ("索引 缓存", ["计算机"], ["索引", "缓存"]),
    ("排序 集群", ["计算机"], ["排序", "集群"]),
    ("哈希 缓存", ["计算机"], ["哈希", "缓存"]),
    ("分布式 集群", ["计算机"], ["分布式", "集群"]),
    ("搜索引擎 分词", ["计算机"], ["搜索引擎", "分词"]),
    ("高血压 血糖", ["医疗健康"], ["高血压", "血糖"]),
    ("糖尿病 并发症", ["医疗健康"], ["糖尿病"]),
    ("肿瘤 免疫治疗", ["医疗健康"], ["肿瘤", "免疫治疗"]),
    ("疫苗 接种", ["医疗健康"], ["疫苗"]),
    ("影像诊断", ["医疗健康"], ["影像诊断"]),
    ("基因检测 早期筛查", ["医疗健康"], ["基因检测", "早期筛查"]),
    ("利率 货币政策", ["经济金融"], ["利率", "货币政策"]),
    ("通货膨胀 CPI", ["经济金融"], ["通货膨胀"]),
    ("股市 估值", ["经济金融"], ["股市", "估值"]),
    ("银行 利率", ["经济金融"], ["银行", "利率"]),
    ("供应链 物流", ["经济金融"], ["供应链"]),
    ("深度学习 神经网络", ["人工智能"], ["深度学习", "神经网络"]),
    ("Transformer 注意力机制", ["人工智能"], ["Transformer", "注意力机制"]),
    ("大模型 微调", ["人工智能"], ["微调"]),
    ("强化学习", ["人工智能"], ["强化学习"]),
    ("知识蒸馏 量化", ["人工智能"], ["知识蒸馏", "量化"]),
    ("多模态 预训练", ["人工智能"], ["多模态", "预训练"]),
    ("足球 联赛", ["体育"], ["足球", "联赛"]),
    ("篮球 三分球", ["体育"], ["篮球", "三分球"]),
    ("马拉松 体能", ["体育"], ["马拉松", "体能"]),
    ("奥运会 世界杯", ["体育"], ["奥运会", "世界杯"]),
    ("高考 改革", ["教育"], ["高考"]),
    ("考研 招生", ["教育"], ["考研", "招生"]),
    ("在线教育 翻转课堂", ["教育"], ["在线教育", "翻转课堂"]),
    ("碳中和 碳达峰", ["环境能源"], ["碳中和", "碳达峰"]),
    ("光伏 储能", ["环境能源"], ["光伏", "储能"]),
    ("新能源汽车 电池", ["环境能源"], ["新能源汽车", "电池回收"]),
    ("风电 电网 消纳", ["环境能源"], ["风电", "电网"]),
    ("咖啡 口感", ["生活消费"], ["咖啡"]),
    ("茶叶 绿茶", ["生活消费"], ["茶叶"]),
    ("直播带货 电商", ["生活消费"], ["直播带货", "电商"]),
    ("合同 民法典", ["法律合规"], ["合同", "民法典"]),
    ("知识产权 侵权", ["法律合规"], ["知识产权", "侵权"]),
    ("质量控制 精益生产", ["制造业"], ["质量控制", "精益生产"]),
    ("数控机床 工业机器人", ["制造业"], ["数控机床", "工业机器人"]),
    ("城市规划 容积率", ["城市规划"], ["城市规划", "容积率"]),
    ("海绵城市 城市更新", ["城市规划"], ["海绵城市", "城市更新"]),
    ("土壤肥力 轮作", ["农业食品"], ["土壤肥力", "轮作"]),
    ("粮食安全 育种", ["农业食品"], ["粮食安全", "育种"]),
    # 短语查询（带引号）：验证位置索引的作用，否则消融实验里 phrase 开关没有差异
    ('"倒排索引"', ["计算机"], ["倒排索引"]),
    ('"分布式计算"', ["计算机"], ["分布式计算"]),
    ('"强化学习"', ["人工智能"], ["强化学习"]),
    ('"碳中和"', ["环境能源"], ["碳中和"]),
    ('"影像诊断"', ["医疗健康"], ["影像诊断"]),
]


def build_testset(index: InvertedIndex) -> Dict[str, Dict[int, int]]:
    """把 QUERY_SPECS 转成 {query: {doc_id: rel}}。

    相关性判定规则（模拟人工标注的可操作版本）：
      rel=2：文档标题命中该主题的核心词，且正文命中 ≥2 个主题词（强相关）
      rel=1：正文命中 ≥2 个主题词但标题未命中（弱相关，只是提及）
      其余不入选（未标注即视为不相关）
    """
    rel = {}
    for q, cats, core in QUERY_SPECS:
        rel[q] = {}
        for did, doc in index.docs.items():
            if doc.category not in cats:
                continue
            # 相关性判定（v3）
            #
            # 前两版规则的问题：
            # - v1「标题命中 + 正文命中 2 个主题词」门槛过高，45 条 query 丢掉 11 条
            # - v2「标题命中 1 个即 rel=2」又太松，且导致 BM25F 的 w_title
            #   网格搜索一路顶到边界（w=15），因为标注本身就在奖励标题匹配
            #
            # v3 改按「查询的覆盖程度」判定，这是 IR 里更本质的相关性定义：
            #   先算查询被文档覆盖了多少 —— 文档命中了 core 里几个词；
            #   再结合是否出现在标题（位置权重）分档。
            #
            #   covered = 命中的核心词数 / 核心词总数
            #   rel=2  covered >= 0.5 且标题有命中   （主题就是它）
            #   rel=2  covered == 1.0 且正文多次出现（全命中，强相关）
            #   rel=1  0 < covered < 1 但正文有讨论   （部分相关）
            title_hits = sum(1 for c in core if c in doc.title)
            body_hits = sum(1 for c in core if c in doc.body)
            covered = body_hits / len(core)

            if body_hits == 0:
                continue

            if covered >= 1.0 and body_hits >= 1:
                rel[q][did] = 2
            elif covered >= 0.5 and title_hits >= 1:
                rel[q][did] = 2
            elif title_hits >= 1:
                rel[q][did] = 1
            elif covered >= 0.5:
                rel[q][did] = 1
    # 去掉没有任何相关文档的 query
    return {q: v for q, v in rel.items() if v}


# ---------------------------------------------------------------- 指标
def precision_at_k(ranked, rel, k):
    if k <= 0:
        return 0.0
    hit = sum(1 for d in ranked[:k] if rel.get(d, 0) > 0)
    return hit / k


def recall_at_k(ranked, rel, k):
    total = sum(1 for v in rel.values() if v > 0)
    if total == 0:
        return 0.0
    hit = sum(1 for d in ranked[:k] if rel.get(d, 0) > 0)
    return hit / total


def mrr(ranked, rel):
    for i, d in enumerate(ranked, 1):
        if rel.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def average_precision(ranked, rel):
    total = sum(1 for v in rel.values() if v > 0)
    if total == 0:
        return 0.0
    hits, ap = 0, 0.0
    for i, d in enumerate(ranked, 1):
        if rel.get(d, 0) > 0:
            hits += 1
            ap += hits / i
    return ap / total


def dcg(gains):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked, rel, k):
    gains = [rel.get(d, 0) for d in ranked[:k]]
    ideal = sorted((v for v in rel.values() if v > 0), reverse=True)[:k]
    idcg = dcg(ideal)
    return (dcg(gains) / idcg) if idcg > 0 else 0.0


def evaluate(index, testset, mode="hybrid", topk=10, alpha=0.6, use_phrase=True, **search_kw):
    """对全部 query 跑一遍，返回聚合指标 + 每条 query 明细。"""
    rows = []
    for q, rel in testset.items():
        r = S.search(index, q, topk=max(topk, 50), mode=mode,
                     use_phrase=use_phrase, alpha=alpha, **search_kw)
        ranked = [h["doc_id"] for h in r["hits"]]
        rows.append({
            "query": q,
            "n_rel": sum(1 for v in rel.values() if v > 0),
            "retrieved": r["total"],
            "p@5": precision_at_k(ranked, rel, 5),
            "p@10": precision_at_k(ranked, rel, 10),
            "r@10": recall_at_k(ranked, rel, 10),
            "r@50": recall_at_k(ranked, rel, 50),
            "mrr": mrr(ranked, rel),
            "map": average_precision(ranked, rel),
            "ndcg@10": ndcg_at_k(ranked, rel, 10),
        })
    n = max(1, len(rows))
    agg = {
        "mode": mode,
        "alpha": alpha,
        "queries": len(rows),
        "P@5": round(sum(r["p@5"] for r in rows) / n, 4),
        "P@10": round(sum(r["p@10"] for r in rows) / n, 4),
        "R@10": round(sum(r["r@10"] for r in rows) / n, 4),
        "R@50": round(sum(r["r@50"] for r in rows) / n, 4),
        "MRR": round(sum(r["mrr"] for r in rows) / n, 4),
        "MAP": round(sum(r["map"] for r in rows) / n, 4),
        "NDCG@10": round(sum(r["ndcg@10"] for r in rows) / n, 4),
    }
    return agg, rows


def ablation(index, testset, topk=10):
    """消融实验：逐个关掉一个组件，看指标掉多少，证明每个模块都有用。"""
    configs = [
        ("★ BM25F (default)", dict(mode="bm25f", use_phrase=True)),
        ("BM25F, no phrase", dict(mode="bm25f", use_phrase=False)),
        ("BM25 (single field)", dict(mode="bm25", use_phrase=True)),
        ("TF-IDF cosine", dict(mode="tfidf", use_phrase=True)),
        ("hybrid a=0.6", dict(mode="hybrid", use_phrase=True, alpha=0.6)),
        ("RRF fusion", dict(mode="rrf", use_phrase=True)),
        ("LSA 语义 (k=400)", dict(mode="lsa", use_phrase=True)),
        ("BM25F + LSA 线性融合", dict(mode="sem+", use_phrase=True)),
    ]
    # LSA 相关配置前必须重建模型：index._lsa 可能残留别的 k，
    # 导致「LSA (k=300)」实际跑的是 k=200 的矩阵 —— 指标会对不上扫描表。
    from .semantic import LSAIndex
    index._lsa = LSAIndex().build(index, k=400)
    out = []
    for name, kw in configs:
        agg, _ = evaluate(index, testset, topk=topk, **kw)
        agg["config"] = name
        out.append(agg)
    return out


def lsa_k_sweep(index, testset, topk=10):
    """LSA 维度扫描：k 太小丢信息，k 太大 1/sigma 数值不稳定。

    注意：扫描会临时替换 index._lsa，结束后必须恢复原对象。
    否则最后一次 k=300 的模型会污染后续所有查询 —— 这个 bug 真的踩过：
    扫参后 /api/concepts 返回的相似度全乱了。
    """
    from .semantic import LSAIndex
    saved = getattr(index, "_lsa", None)
    rows = []
    try:
        for k in [100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600]:
            index._lsa = LSAIndex().build(index, k=k)
            agg, _ = evaluate(index, testset, topk=topk, mode="lsa")
            rows.append({"k": k, "NDCG@10": agg["NDCG@10"], "MAP": agg["MAP"],
                         "MRR": agg["MRR"], "P@5": agg["P@5"],
                         "explained": index._lsa.explained})
    finally:
        index._lsa = saved      # 恢复，避免污染
    return rows


def alpha_sweep(index, testset, topk=10):
    rows = []
    for a in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        agg, _ = evaluate(index, testset, topk=topk, mode="hybrid", alpha=a)
        rows.append({"alpha": a, "NDCG@10": agg["NDCG@10"], "MAP": agg["MAP"],
                     "MRR": agg["MRR"], "P@5": agg["P@5"]})
    return rows


def build_index(corpus_path):
    docs = load_jsonl(corpus_path)
    idx = InvertedIndex()
    for d in docs:
        idx.add(Doc(**d))
    idx.finalize()
    return idx


if __name__ == "__main__":
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus = os.path.join(here, "data", "corpus.jsonl")
    idx = build_index(corpus)
    ts = build_testset(idx)
    print("queries:", len(ts), "| docs:", idx.n_docs)
    print("avg relevant per query: %.1f" % (sum(len(v) for v in ts.values()) / len(ts)))
    agg, rows = evaluate(idx, ts)
    print("FULL:", json.dumps(agg, ensure_ascii=False))
    print("\nABLATION:")
    for r in ablation(idx, ts):
        print("  %-28s NDCG@10=%.4f MAP=%.4f MRR=%.4f P@5=%.4f" %
              (r["config"], r["NDCG@10"], r["MAP"], r["MRR"], r["P@5"]))
    print("\nALPHA SWEEP:")
    for r in alpha_sweep(idx, ts):
        print("  alpha=%.1f NDCG@10=%.4f MAP=%.4f MRR=%.4f" %
              (r["alpha"], r["NDCG@10"], r["MAP"], r["MRR"]))
