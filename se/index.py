# -*- coding: utf-8 -*-
"""索引层：倒排索引（含位置）、BM25、BM25F、向量空间 TF-IDF。

为什么实现三种打分（答辩加分点）：
- TF-IDF 余弦：向量空间模型，可解释性好，能直观讲"文档向量与查询向量的夹角"。
- BM25：引入 tf 饱和（k1）与文档长度归一化（b），工业界基线。
- BM25F：把 BM25 从"单字段"推广到"多字段"，标题与正文各自归一化后再加权求和，
  这是 Lucene/ES 里字段加权（title^2）的理论正解，比"标题词重复 N 次"的
  土办法更合理——重复法会污染文档长度统计，导致长文档惩罚失真。

倒排结构：term -> [Posting(doc_id, tf_title, tf_body, positions)]
位置为绝对位置，供短语查询；生产环境应做 delta + varint 编码。
"""
import math
import pickle
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

from . import text as T


@dataclass
class Doc:
    doc_id: int
    title: str
    body: str
    url: str = ""
    category: str = ""
    source: str = ""
    date: str = ""
    genre: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Posting:
    doc_id: int
    tf_title: int
    tf_body: int
    positions: List[int] = field(default_factory=list)

    @property
    def tf(self):
        """总词频，供 TF-IDF 使用。"""
        return self.tf_title + self.tf_body


class InvertedIndex:
    def __init__(self):
        self.docs: Dict[int, Doc] = {}
        self.postings: Dict[str, List[Posting]] = defaultdict(list)
        self.doc_len: Dict[int, int] = {}          # 总长度
        self.len_title: Dict[int, int] = {}
        self.len_body: Dict[int, int] = {}
        self.title_terms: Dict[int, set] = {}
        self._vocab = set()
        self.avgdl = 0.0
        self.avgdl_title = 0.0
        self.avgdl_body = 0.0
        # 预计算缓存（惰性）：tfidf 的文档范数与 idf 值，避免每次查询全量重算
        self._doc_norm = None
        self._idf_cache = {}
        self._idf_tfidf_cache = {}

    # ------------------------------------------------------------ 构建
    def add(self, doc: Doc):
        if doc.doc_id in self.docs:
            return
        title_toks = T.tokenize_for_index(doc.title)
        body_toks = T.tokenize_for_index(doc.body)

        # 位置：标题在前，正文紧接其后，统一坐标系，短语可跨字段（实际不会命中）
        pos_map = defaultdict(list)
        for i, t in enumerate(title_toks):
            pos_map[t].append(i)
        off = len(title_toks)
        for i, t in enumerate(body_toks):
            pos_map[t].append(off + i)

        tf_title = defaultdict(int)
        for t in title_toks:
            tf_title[t] += 1
        tf_body = defaultdict(int)
        for t in body_toks:
            tf_body[t] += 1

        for term, plist in pos_map.items():
            self.postings[term].append(
                Posting(doc.doc_id, tf_title.get(term, 0), tf_body.get(term, 0), plist))

        self.docs[doc.doc_id] = doc
        self.doc_len[doc.doc_id] = len(title_toks) + len(body_toks)
        self.len_title[doc.doc_id] = len(title_toks)
        self.len_body[doc.doc_id] = len(body_toks)
        self.title_terms[doc.doc_id] = set(title_toks)
        self._vocab.update(pos_map.keys())

    def finalize(self):
        n = max(1, len(self.docs))
        self.avgdl = sum(self.doc_len.values()) / n
        self.avgdl_title = max(1e-6, sum(self.len_title.values()) / n)
        self.avgdl_body = max(1e-6, sum(self.len_body.values()) / n)
        for term in self.postings:
            self.postings[term].sort(key=lambda p: p.doc_id)
        self._vocab = set(self.postings.keys())
        self._doc_norm = None
        self._idf_cache = {}
        self._idf_tfidf_cache = {}

    # ------------------------------------------------------------ 统计量
    @property
    def vocab(self):
        return self._vocab

    @property
    def n_docs(self):
        return len(self.docs)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def idf(self, term: str) -> float:
        v = self._idf_cache.get(term)
        if v is None:
            df = self.df(term)
            v = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            self._idf_cache[term] = v
        return v

    def idf_tfidf(self, term: str) -> float:
        v = self._idf_tfidf_cache.get(term)
        if v is None:
            df = self.df(term)
            v = 0.0 if df == 0 else math.log((1 + self.n_docs) / (1 + df)) + 1.0
            self._idf_tfidf_cache[term] = v
        return v

    def doc_norms(self):
        """文档 tf-idf 范数，惰性预计算一次。"""
        if self._doc_norm is not None:
            return self._doc_norm
        norms = defaultdict(float)
        for term, plist in self.postings.items():
            w_idf = self.idf_tfidf(term)
            if w_idf <= 0:
                continue
            for p in plist:
                norms[p.doc_id] += (p.tf * w_idf) ** 2
        for d in norms:
            norms[d] = math.sqrt(norms[d]) or 1.0
        self._doc_norm = norms
        return norms

    # ------------------------------------------------------------ 打分
    def bm25(self, query_terms, k1=1.5, b=0.75, topk=None):
        scores = defaultdict(float)
        avgdl = self.avgdl or 1.0
        for term, qw in query_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for p in plist:
                dl = self.doc_len.get(p.doc_id, 0) or 1
                tf = p.tf
                denom = tf + k1 * (1 - b + b * dl / avgdl)
                if denom <= 0:
                    continue
                scores[p.doc_id] += qw * idf * (tf * (k1 + 1) / denom)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:topk] if topk else ranked

    def bm25f(self, query_terms, k1=1.5, b=0.75, w_title=3.0, w_body=1.0, topk=None):
        """BM25F：字段内先做长度归一化的 tf，加权求和后再饱和。

        tf_f = Σ_f w_f * tf_{t,f} / (1 - b + b * len_f / avgdl_f)
        score = idf * tf_f * (k1 + 1) / (k1 + tf_f)
        """
        scores = defaultdict(float)
        at, ab = self.avgdl_title or 1.0, self.avgdl_body or 1.0
        for term, qw in query_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf(term)
            for p in plist:
                lt = self.len_title.get(p.doc_id, 0)
                lb = self.len_body.get(p.doc_id, 0)
                tf_f = 0.0
                if p.tf_title:
                    tf_f += w_title * p.tf_title / (1 - b + b * lt / at)
                if p.tf_body:
                    tf_f += w_body * p.tf_body / (1 - b + b * lb / ab)
                if tf_f <= 0:
                    continue
                scores[p.doc_id] += qw * idf * (tf_f * (k1 + 1) / (k1 + tf_f))
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:topk] if topk else ranked

    def tfidf(self, query_terms, topk=None):
        """向量空间余弦相似度。"""
        doc_norm = self.doc_norms()

        q_norm = math.sqrt(sum((qw * self.idf_tfidf(t)) ** 2 for t, qw in query_terms)) or 1.0

        dot = defaultdict(float)
        for term, qw in query_terms:
            plist = self.postings.get(term)
            if not plist:
                continue
            w_idf = self.idf_tfidf(term)
            if w_idf <= 0:
                continue
            qv = qw * w_idf
            for p in plist:
                dot[p.doc_id] += qv * p.tf * w_idf

        scores = {d: v / (doc_norm[d] * q_norm) for d, v in dot.items()}
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:topk] if topk else ranked

    # ------------------------------------------------------------ 短语
    def has_phrase(self, doc_id: int, terms: List[str]) -> bool:
        """位置相邻校验（标准 positional index 做法）。"""
        if not terms:
            return False
        pos_sets = []
        for t in terms:
            found = None
            for p in self.postings.get(t, ()):
                if p.doc_id == doc_id:
                    found = set(p.positions)
                    break
            if not found:
                return False
            pos_sets.append(found)
        for start in pos_sets[0]:
            if all((start + i) in pos_sets[i] for i in range(1, len(pos_sets))):
                return True
        return False

    # ------------------------------------------------------------ 存取
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "docs": self.docs,
                "postings": dict(self.postings),
                "doc_len": self.doc_len,
                "len_title": self.len_title,
                "len_body": self.len_body,
                "title_terms": self.title_terms,
                "avgdl": self.avgdl,
                "avgdl_title": self.avgdl_title,
                "avgdl_body": self.avgdl_body,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str):
        with open(path, "rb") as f:
            d = pickle.load(f)
        idx = cls()
        idx.docs = d["docs"]
        idx.postings = defaultdict(list, d["postings"])
        idx.doc_len = d["doc_len"]
        idx.len_title = d.get("len_title", {})
        idx.len_body = d.get("len_body", {})
        idx.title_terms = d["title_terms"]
        idx.avgdl = d["avgdl"]
        idx.avgdl_title = d.get("avgdl_title", 1.0)
        idx.avgdl_body = d.get("avgdl_body", 1.0)
        idx._vocab = set(idx.postings.keys())
        return idx

    def stats(self):
        postings_total = sum(len(v) for v in self.postings.values())
        return {
            "docs": self.n_docs,
            "terms": len(self.postings),
            "postings": postings_total,
            "avgdl": round(self.avgdl, 2),
            "avgdl_title": round(self.avgdl_title, 2),
            "avgdl_body": round(self.avgdl_body, 2),
            "avg_postings_per_term": round(postings_total / max(1, len(self.postings)), 2),
        }
