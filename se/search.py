# -*- coding: utf-8 -*-
"""检索层：查询理解 + 召回 + 排序 + 摘要高亮。

流水线（答辩主线）：
  原始 query
    -> 归一化 / 分词（search analyzer）
    -> 引号短语识别 -> 位置索引精确匹配
    -> 同义词扩展（低权重）
    -> 拼写纠错（未召回时兜底）
    -> 召回：倒排求并集
    -> 排序：BM25 / TF-IDF / 混合（加权融合 + 标题命中加成 + 类目聚合去重）
    -> 摘要：取命中密度最高的窗口 + 关键词高亮
"""
import math
import re
from dataclasses import dataclass, field
from typing import List, Tuple

from . import text as T
from .index import InvertedIndex

RE_QUOTED = re.compile(r'"([^"]{1,60})"|“([^”]{1,60})”')


@dataclass
class QueryPlan:
    raw: str
    terms: List[Tuple[str, float]] = field(default_factory=list)   # (term, weight)
    phrases: List[List[str]] = field(default_factory=list)
    corrected: str = ""
    suggestions: List[str] = field(default_factory=list)
    expand_map: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "raw": self.raw,
            "terms": [{"term": t, "weight": w} for t, w in self.terms],
            "phrases": [" ".join(p) for p in self.phrases],
            "corrected": self.corrected,
            "suggestions": self.suggestions,
            "expand_map": self.expand_map,
        }


@dataclass
class Hit:
    doc_id: int
    score: float
    doc: object
    snippet: str = ""
    matched_terms: List[str] = field(default_factory=list)
    title_hit: bool = False

    def to_dict(self):
        d = self.doc
        return {
            "doc_id": self.doc_id,
            "score": round(self.score, 6),
            "title": d.title,
            "url": d.url,
            "category": d.category,
            "genre": getattr(d, "genre", ""),
            "source": d.source,
            "date": d.date,
            "snippet": self.snippet,
            "matched_terms": self.matched_terms,
            "title_hit": self.title_hit,
        }


def parse_phrases(q: str):
    """抽出引号短语，返回 (短语列表, 去掉引号后的查询串)。"""
    phrases = []
    for m in RE_QUOTED.finditer(q):
        p = (m.group(1) or m.group(2) or "").strip()
        if p:
            phrases.append(p)
    stripped = RE_QUOTED.sub(" ", q)
    return phrases, stripped


def analyze(query: str, index: InvertedIndex) -> QueryPlan:
    raw = query.strip()
    plan = QueryPlan(raw=raw)
    if not raw:
        return plan

    phrase_strs, rest = parse_phrases(raw)
    for ps in phrase_strs:
        toks = T.tokenize_for_query(ps)
        if toks:
            plan.phrases.append(toks)

    toks = T.tokenize_for_query(rest)
    if not toks and not plan.phrases:
        return plan

    # 纯短语查询（如 "倒排索引"）：把短语自身的词作为检索词，否则 recall 为空
    if not toks and plan.phrases:
        for ph in plan.phrases:
            toks.extend(ph)

    # 未登录词兜底：给 1 字编辑距离内的候选，避免用户打错就 0 结果
    oov = [t for t in toks if index.df(t) == 0 and len(t) >= 2]
    fixed_toks = []
    for t in toks:
        if t in oov:
            cands = T.suggest(t, index.vocab, max_dist=1, limit=2)
            if cands:
                plan.suggestions.extend(c for c in cands if c not in plan.suggestions)
                fixed_toks.append(cands[0])
                plan.expand_map[t] = cands[0]
                continue
        fixed_toks.append(t)

    expanded = T.expand_synonyms(fixed_toks)
    # 只保留索引里存在的词，减少无效遍历
    plan.terms = [(t, w) for t, w in expanded if index.df(t) > 0]
    # 同义扩展记录（前端展示"已扩展"提示）
    for t, w in plan.terms:
        if w < 1.0:
            base = next((k for k in fixed_toks if t in T.synonyms_of(k) or t == k), "")
            plan.expand_map.setdefault(t, base)
    if plan.expand_map:
        plan.corrected = " ".join(fixed_toks)
    return plan


def _snippet(doc, terms, max_len=120):
    """命中密度最高的窗口作为摘要，关键词包 <em>。"""
    body = doc.body or ""
    low = body
    best_pos, best_score = 0, -1
    if terms:
        # 以每个命中词的所有出现位置为候选窗口，选命中词"种类"最多的窗口。
        # 用种类数而非总次数，避免一个高频词占满窗口、其他查询词不出现。
        cand_starts = set()
        for t in terms:
            i = 0
            while True:
                p = low.find(t, i)
                if p < 0:
                    break
                cand_starts.add(max(0, p - max_len // 3))
                i = p + 1
        for start in cand_starts:
            seg = low[start:start + max_len]
            kinds = sum(1 for x in terms if x in seg)
            total = sum(seg.count(x) for x in terms)
            sc = kinds * 10 + total
            if sc > best_score:
                best_score, best_pos = sc, start
    seg = low[best_pos:best_pos + max_len]
    if best_pos > 0:
        seg = "…" + seg
    if best_pos + max_len < len(low):
        seg = seg + "…"
    return highlight(seg, terms)


def highlight(seg: str, terms) -> str:
    """非重叠高亮：长词优先占位，短词不得落在已占位区间内。

    直接 replace 会出现 <em>高<em>血压</em></em> 这种嵌套，因此用掩码标记已占用字符。
    """
    if not seg:
        return seg
    # 先合并包含关系：长词已含短词时（如"倒排索引"含"索引"），只保留长词，
    # 避免同一段文字被切成两块独立高亮。
    uniq = sorted({x for x in terms if x}, key=len, reverse=True)
    keep = []
    for t in uniq:
        if not any(t in k for k in keep):
            keep.append(t)

    n = len(seg)
    mask = [False] * n
    spans = []
    for t in keep:
        start = 0
        while True:
            p = seg.find(t, start)
            if p < 0:
                break
            e = p + len(t)
            if not any(mask[p:e]):
                for i in range(p, e):
                    mask[i] = True
                spans.append((p, e))
            start = p + 1
    if not spans:
        return seg
    spans.sort()
    out = []
    cursor = 0
    for p, e in spans:
        out.append(seg[cursor:p])
        out.append("<em>%s</em>" % seg[p:e])
        cursor = e
    out.append(seg[cursor:])
    return "".join(out)


def _title_hit(doc, terms):
    title = doc.title or ""
    return any(t in title for t in terms)


def _rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion：只用名次，不用分数尺度，天然免疫归一化问题。

    score(d) = Σ 1 / (k + rank_i(d))，k 取 60 是 Cormack 等人的经验值。
    """
    agg = {}
    for ranked in rank_lists:
        for rank, did in enumerate(ranked, 1):
            agg[did] = agg.get(did, 0.0) + 1.0 / (k + rank)
    return agg


def search(index: InvertedIndex, query: str, topk=10, mode="hybrid",
           category=None, genre=None, use_phrase=True, alpha=0.6,
           w_title=3.0, b=0.7, k1=1.0) -> dict:
    """mode: bm25 | bm25f | tfidf | hybrid（分数融合）| rrf（名次融合）。

    w_title / b / k1 仅对 bm25f 生效。当前默认值是在 634 篇维基全文中网格搜索得到的
    （w=1.5~4 并列，取 3.0；b=0.7；k1=1.0）。旧语料上它们是 6.0 / 0.9 / 3.0，
    换语料后必须重调 —— 详见 README。
    """
    plan = analyze(query, index)
    if not plan.terms and not plan.phrases:
        return {"plan": plan.to_dict(), "total": 0, "hits": [], "took_terms": 0}

    term_list = plan.terms

    # 召回：所有词条的 doc 并集；同时统计每个候选命中了几个查询词（覆盖度）
    cand = set()
    cover = {}
    for t, _ in term_list:
        for p in index.postings.get(t, ()):
            cand.add(p.doc_id)
            cover[p.doc_id] = cover.get(p.doc_id, 0) + 1
    # 短语约束：必须同时满足位置相邻
    if use_phrase and plan.phrases:
        for ph in plan.phrases:
            keep = {d for d in cand if index.has_phrase(d, ph)}
            if keep:
                cand &= keep

    if category:
        cand = {d for d in cand if index.docs[d].category == category}
    if genre:
        cand = {d for d in cand if getattr(index.docs[d], "genre", "") == genre}

    if not cand:
        return {"plan": plan.to_dict(), "total": 0, "hits": [], "took_terms": len(term_list)}

    # 只算当前模式需要的打分函数，避免无谓开销
    bm = dict(index.bm25(term_list, k1=k1, b=b, topk=None)) if mode in ("bm25", "hybrid", "rrf") else {}
    bmf = dict(index.bm25f(term_list, k1=k1, b=b, w_title=w_title, topk=None)) if mode == "bm25f" else {}
    tf = dict(index.tfidf(term_list, topk=None)) if mode in ("tfidf", "hybrid", "rrf") else {}

    bm_rank = [d for d, _ in sorted(bm.items(), key=lambda x: (-x[1], x[0])) if d in cand]
    tf_rank = [d for d, _ in sorted(tf.items(), key=lambda x: (-x[1], x[0])) if d in cand]

    # 归一化到 [0,1]，否则两个尺度不可比
    def norm(d):
        if not d:
            return {}
        mx = max(d.values()) or 1.0
        return {k: v / mx for k, v in d.items()}

    bmn, tfn = norm(bm), norm(tf)

    if mode in ("lsa", "sem"):
        # LSA 语义检索：查询投影到概念空间后与文档向量做余弦
        from .semantic import LSAIndex
        lsa = getattr(index, "_lsa", None)
        if lsa is None:
            lsa = LSAIndex().build(index, k=400)
            index._lsa = lsa
        # 关键：LSA 是语义召回，不能受 cand 限制。
        # cand 只含"命中查询词"的文档，若用它过滤，LSA 就退化成了关键词匹配，
        # 完全丧失"词不同但语义相近"的能力 —— 这正是 LSA 存在的意义。
        # 但仍需尊重类目/体裁筛选，那两个是用户显式约束。
        ranked = lsa.search(term_list, topk=None)
        scored = [(d, sc) for d, sc in ranked
                  if (not category or index.docs[d].category == category)
                  and (not genre or getattr(index.docs[d], "genre", "") == genre)]
        scored.sort(key=lambda x: (-x[1], x[0]))
        hits = []
        for d, sc in scored[:topk]:
            doc = index.docs[d]
            matched = [t for t, _ in term_list
                       if any(p.doc_id == d for p in index.postings.get(t, ()))]
            hits.append(Hit(d, sc, doc, _snippet(doc, matched), matched,
                            _title_hit(doc, matched)))
        return {"plan": plan.to_dict(), "total": len(scored),
                "hits": [h.to_dict() for h in hits],
                "took_terms": len(term_list)}
    elif mode == "sem+":
        # BM25F 与 LSA 线性融合（分数各自归一化后加权）
        from .semantic import LSAIndex
        lsa = getattr(index, "_lsa", None)
        if lsa is None:
            lsa = LSAIndex().build(index, k=400)
            index._lsa = lsa
        bmf = dict(index.bm25f(term_list, k1=k1, b=b, w_title=w_title, topk=None))
        ls = dict(lsa.search(term_list, topk=None))
        mb = max(bmf.values()) if bmf else 1.0
        ml = max(ls.values()) if ls else 1.0
        def ok(d):
            return ((not category or index.docs[d].category == category)
                    and (not genre or getattr(index.docs[d], "genre", "") == genre))
        agg = {}
        for d, v in bmf.items():
            if d in cand and ok(d):
                agg[d] = agg.get(d, 0.0) + 0.5 * (v / mb)
        for d, v in ls.items():
            if ok(d):
                agg[d] = agg.get(d, 0.0) + 0.5 * (v / ml)
        scored = sorted(agg.items(), key=lambda x: (-x[1], x[0]))
        hits = []
        for d, sc in scored[:topk]:
            doc = index.docs[d]
            matched = [t for t, _ in term_list
                       if any(p.doc_id == d for p in index.postings.get(t, ()))]
            hits.append(Hit(d, sc, doc, _snippet(doc, matched), matched,
                            _title_hit(doc, matched)))
        return {"plan": plan.to_dict(), "total": len(scored),
                "hits": [h.to_dict() for h in hits],
                "took_terms": len(term_list)}
    elif mode == "rrf":
        fused = _rrf([bm_rank, tf_rank])
        scored = [(d, s) for d, s in fused.items() if d in cand]
        scored.sort(key=lambda x: (-x[1], x[0]))
        hits = []
        for d, s in scored[:topk]:
            doc = index.docs[d]
            matched = [t for t, _ in term_list if any(p.doc_id == d for p in index.postings.get(t, ()))]
            hits.append(Hit(d, s, doc, _snippet(doc, matched), matched, _title_hit(doc, matched)))
        return {
            "plan": plan.to_dict(),
            "total": len(scored),
            "hits": [h.to_dict() for h in hits],
            "took_terms": len(term_list),
        }

    scored = []
    for d in cand:
        if mode == "bm25":
            s = bm.get(d, 0.0)
        elif mode == "bm25f":
            s = bmf.get(d, 0.0)
        elif mode == "tfidf":
            s = tf.get(d, 0.0)
        else:
            s = alpha * bmn.get(d, 0.0) + (1 - alpha) * tfn.get(d, 0.0)
        # 覆盖加成：多词查询时，命中词数越多越相关。cover 已在召回阶段
        # 一遍扫描算好，避免对每个候选再遍历一次 postings（O(n²)）。
        if s > 0 and len(term_list) > 1 and mode in ("bm25", "tfidf", "hybrid", "rrf"):
            s *= (0.85 + 0.15 * cover.get(d, 0) / len(term_list))
        scored.append((d, s))

    scored.sort(key=lambda x: (-x[1], x[0]))
    hits = []
    for d, s in scored[:topk]:
        doc = index.docs[d]
        matched = [t for t, _ in term_list if any(p.doc_id == d for p in index.postings.get(t, ()))]
        hits.append(Hit(d, s, doc, _snippet(doc, matched), matched,
                        _title_hit(doc, matched)))

    return {
        "plan": plan.to_dict(),
        "total": len(scored),
        "hits": [h.to_dict() for h in hits],
        "took_terms": len(term_list),
    }
