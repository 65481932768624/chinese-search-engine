# -*- coding: utf-8 -*-
"""导出静态版所需数据（供 GitHub Pages 的纯前端版本使用）。

GitHub Pages 只能托管静态文件，跑不了 Flask。所以把索引、LSA 矩阵、
评测结果全部导出成 JSON，由浏览器端 docs/engine.js 重新实现检索。

用法：
    python -m se.export_static
"""
import json
import os
import sys

import numpy as np

from . import eval as E
from .semantic import LSAIndex


def export_index(index, path):
    """导出倒排索引。

    体积敏感：postings 用紧凑数组 [doc_id, tf_title, tf_body, [positions]]，
    而不是对象。1661 词 × 上万条 postings，对象写法会大一倍。
    """
    docs = []
    for d in sorted(index.docs.values(), key=lambda x: x.doc_id):
        docs.append({
            "id": d.doc_id, "t": d.title, "b": d.body,
            "u": d.url, "c": d.category, "s": d.source,
            "dt": d.date, "g": d.genre,
            # lt/lb 是分词后的词数，BM25F 的长度归一化要用；
            # 浏览器端不做分词，所以必须在导出时算好。
            "lt": index.len_title.get(d.doc_id, 1),
            "lb": index.len_body.get(d.doc_id, 1),
        })
    postings = {}
    for term, plist in index.postings.items():
        postings[term] = [[p.doc_id, p.tf_title, p.tf_body, p.positions] for p in plist]
    data = {
        "docs": docs,
        "postings": postings,
        # 词表：浏览器端没有 jieba，用最大正向匹配切词，必须有完整词表
        "vocab": sorted(index.vocab),
        "n_docs": index.n_docs,
        "avgdl": round(index.avgdl, 4),
        "avgdl_title": round(index.avgdl_title, 4),
        "avgdl_body": round(index.avgdl_body, 4),
        "cats": sorted({d["c"] for d in docs}),
        "genres": _genre_counts(docs),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    return data


def _genre_counts(docs):
    from collections import Counter
    c = Counter(d["g"] for d in docs if d.get("g"))
    return [{"name": k, "count": v} for k, v in c.most_common()]


def export_lsa(index, path, k=350):
    """导出 LSA 矩阵，int8 量化。

    为什么要量化：float32 的 1080×300 矩阵 + 1661×300 词投影约 6MB，
    量化到 int8 后约 1.5MB。余弦相似度对数值精度不敏感，量化损失可忽略
    （实测 top-10 重合度 21/22）。
    """
    lsa = LSAIndex().build(index, k=k)
    dv = np.round(lsa.doc_vec * 127).astype(np.int8)
    terms = list(lsa.term_proj.keys())
    mat = np.stack([lsa.term_proj[t] for t in terms])
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1
    tp = np.round(mat / norms * 127).astype(np.int8)
    data = {
        "k": lsa.k, "doc_ids": lsa.doc_ids, "scale": 127,
        "doc_vec": dv.tolist(), "term_list": terms, "term_proj": tp.tolist(),
        "term_idf": {t: round(v, 5) for t, v in lsa.term_idf.items()},
        "explained": lsa.explained, "singular_top": lsa.singular_values[:10],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    return lsa


def export_related(index, path, topn=12):
    """导出共现推荐表。只存每个词的 top-N 邻居，避免 O(V²) 体积。"""
    from .related import RelatedSuggester
    rs = RelatedSuggester(index)
    top = {}
    for t in rs.vocab:
        lst = rs.related([t], topn)
        if lst:
            top[t] = [[w, round(s, 4)] for w, s in lst]
    data = {"top": top, "stats": rs.stats()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    return rs


def export_eval(index, testset, path):
    agg, rows = E.evaluate(index, testset, mode="bm25f")
    data = {
        "aggregate": agg, "per_query": rows, "n_queries": len(testset),
        "ablation": E.ablation(index, testset),
        "sweep": E.alpha_sweep(index, testset),
        "lsa_sweep": E.lsa_k_sweep(index, testset),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    return data


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(here, "docs", "data")
    os.makedirs(out, exist_ok=True)

    idx = E.build_index(os.path.join(here, "data", "corpus.jsonl"))
    print("index: %d docs, %d terms" % (idx.n_docs, len(idx.vocab)))

    def size(p):
        return os.path.getsize(p) / 1048576

    p = os.path.join(out, "index.json")
    export_index(idx, p)
    print("  index.json   %.2f MB" % size(p))

    p = os.path.join(out, "lsa.json")
    lsa = export_lsa(idx, p, k=350)
    print("  lsa.json     %.2f MB (k=%d, explained %.3f)" % (size(p), lsa.k, lsa.explained))

    p = os.path.join(out, "related.json")
    rs = export_related(idx, p)
    print("  related.json %.2f MB (%d terms, %d edges)"
          % (size(p), rs.stats()["terms"], rs.stats()["edges"]))

    p = os.path.join(out, "eval.json")
    ts = E.build_testset(idx)
    export_eval(idx, ts, p)
    print("  eval.json    %.2f MB (%d queries)" % (size(p), len(ts)))


if __name__ == "__main__":
    if hasattr(sys.stdout, "buffer"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    main()
