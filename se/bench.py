# -*- coding: utf-8 -*-
"""性能基准：延迟分布 + 吞吐，供报告与答辩使用。

用法：python -m se.bench
"""
import io
import os
import statistics
import sys
import time

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from . import eval as E
from . import search as S

QUERIES = [
    "倒排索引", "BM25 排序", "TF-IDF", "中文分词", "短语查询",
    "高血压 血糖", "糖尿病", "碳中和 光伏", "深度学习", "大模型 微调",
    "咖啡 口感", "足球 联赛", "高考 改革", "利率 货币政策", "影像诊断",
]


def bench_index_build(corpus):
    t0 = time.perf_counter()
    idx = E.build_index(corpus)
    return idx, time.perf_counter() - t0


def bench_query(idx, mode, repeat=30):
    # 预热：第一次调用会触发 doc_norms 等惰性缓存与 CPU 分支预测，
    # 不预热会让先测的模式背上冷启动成本，得出错误结论。
    for q in QUERIES:
        S.search(idx, q, topk=10, mode=mode)

    lat = []
    for _ in range(repeat):
        for q in QUERIES:
            t0 = time.perf_counter()
            S.search(idx, q, topk=10, mode=mode)
            lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()

    def pct(p):
        return lat[min(len(lat) - 1, int(len(lat) * p))]

    return {
        "mode": mode,
        "n": len(lat),
        "p50": round(statistics.median(lat), 2),
        "p95": round(pct(0.95), 2),
        "p99": round(pct(0.99), 2),
        "mean": round(statistics.mean(lat), 2),
        "qps": round(1000 / statistics.mean(lat), 1),
    }


def bench_analyze_only(idx, repeat=30):
    from . import text as T
    lat = []
    for _ in range(repeat):
        for q in QUERIES:
            t0 = time.perf_counter()
            toks = T.tokenize_for_query(q)
            T.expand_synonyms(toks)
            lat.append((time.perf_counter() - t0) * 1000)
    return {
        "stage": "分词+同义扩展",
        "mean": round(statistics.mean(lat), 3),
        "p95": round(sorted(lat)[int(len(lat) * 0.95)], 3),
    }


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus = os.path.join(here, "data", "corpus.jsonl")

    idx, build_s = bench_index_build(corpus)
    st = idx.stats()
    print("=" * 62)
    print("索引构建")
    print("=" * 62)
    print("  文档数        : %d" % st["docs"])
    print("  词项数        : %d" % st["terms"])
    print("  postings 总数 : %d" % st["postings"])
    print("  平均文档长度  : %.1f tokens" % st["avgdl"])
    print("  构建耗时      : %.2f s  (%.0f docs/s)" % (build_s, st["docs"] / build_s))
    # 序列化一次以测量真实体积（不依赖是否已存在 index.pkl）
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "_bench_index.pkl")
    idx.save(tmp)
    print("  索引体积      : %.1f KB" % (os.path.getsize(tmp) / 1024))
    try:
        os.remove(tmp)
    except OSError:
        pass

    print()
    print("=" * 62)
    print("查询延迟（%d 条 query × 30 轮）" % len(QUERIES))
    print("=" * 62)
    print("  %-12s %8s %8s %8s %8s %8s" % ("模式", "p50(ms)", "p95(ms)", "p99(ms)", "mean", "QPS"))
    # 每种模式跑两轮取第二轮，彻底排除预热与顺序偏差
    modes = ["bm25", "bm25f", "tfidf", "hybrid", "rrf"]
    results = {}
    for _ in range(2):
        for mode in modes:
            results[mode] = bench_query(idx, mode)
    for mode in modes:
        r = results[mode]
        print("  %-12s %8.2f %8.2f %8.2f %8.2f %8.1f" %
              (r["mode"], r["p50"], r["p95"], r["p99"], r["mean"], r["qps"]))

    print()
    a = bench_analyze_only(idx)
    print("  分词+同义扩展 mean=%.3fms p95=%.3fms（占端到端延迟的一小部分）" %
          (a["mean"], a["p95"]))


if __name__ == "__main__":
    main()
