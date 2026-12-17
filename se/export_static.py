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
from .semantic import LSAIndex, _coarse_vocab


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


def export_lsa(index, path, k=400, min_df=5):
    """导出 LSA 矩阵，int8 量化 + base64 编码。

    真实语料有 1.7 万词表，词投影矩阵有 17171×550，即使量化成 int8 也有
    9 MB+，转成 JSON 数字数组还要膨胀到 3 倍。两个压缩手段：
    1. 只导出 df>=min_df 的词（本语料约 5 千个）——概念邻居演示用不到生僻词；
    2. int8 字节直接 base64，浏览器用 atob 解码成 Int8Array。
    这样 lsa.json 从数十 MB 降到 2 MB 左右。
    """
    import base64

    lsa = LSAIndex().build(index, k=k)
    dv = np.clip(np.round(lsa.doc_vec * 127), -127, 127).astype(np.int8)

    terms = [t for t in lsa.term_proj if index.df(t) >= min_df]
    terms.sort(key=lambda t: (-index.df(t), t))
    coarse = _coarse_vocab(index)
    if terms:
        mat = np.stack([lsa.term_proj[t] for t in terms])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1
        tp = np.clip(np.round(mat / norms * 127), -127, 127).astype(np.int8)
    else:
        tp = np.zeros((0, k), dtype=np.int8)

    data = {
        "k": lsa.k, "doc_ids": lsa.doc_ids, "scale": 127,
        "doc_vec_b64": base64.b64encode(dv.tobytes()).decode("ascii"),
        "term_list": terms,
        "term_proj_b64": base64.b64encode(tp.tobytes()).decode("ascii"),
        "term_idf": {t: round(lsa.term_idf.get(t, 0), 5) for t in terms},
        # 1 = 粗粒度 jieba.cut 能独立切出的词；0 = cut_for_search 才有的子词
        # （如「半导」之于「半导体」），前端概念邻居展示时跳过。
        "term_coarse": [1 if t in coarse else 0 for t in terms],
        "explained": lsa.explained, "singular_top": lsa.singular_values[:10],
        "pruned": {"min_df": min_df, "terms": len(terms), "vocab": len(lsa.term_proj)},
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
    lsa = export_lsa(idx, p, k=400)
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
