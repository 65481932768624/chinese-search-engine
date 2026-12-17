# -*- coding: utf-8 -*-
"""相关搜索推荐：基于词项共现挖掘「搜了 A 的人可能也想搜 B」。

## 为什么用文档共现而不是查询日志

真实搜索引擎靠**查询日志**做相关推荐（用户搜完 A 又搜 B 就记一次转移）。
本项目没有日志，只有语料，所以退一步用**文档共现**：
两个词在同一篇文档里反复同时出现，说明它们属于同一话题。

这是「弱信号」——共现不等于用户意图。但方向是对的，而且能在没有日志的
情况下给出可用结果。生产环境应把日志共现（强信号）与文档共现（弱信号）
加权融合，权重从日志数据里学。

## 打分：为什么要除以 df

朴素的共现计数会偏向高频词：「的」「是」和任何词都共现。
所以用类似 PMI 的归一化：

    score(a, b) = cooc(a,b) / sqrt(df(a) * df(b))

- 分母压制高频词：df 大的词被惩罚
- 几何平均使量纲对齐：不会因为 a 很常见就整体拉高

这比纯 PMI 稳（PMI 在低 df 时数值爆炸），也是 Lucene 系
`LLR`/`chi-square` 的简化版。

## 一个必须处理的问题

推荐结果里会混进**同义/近义词**（「倒排索引」→「倒排表」）。
这本身没错，但用户更想看的是「换个角度」的推荐，而不是同一个词的变体。
所以默认把与原词有编辑距离 ≤1 或同义词表内的词降权，让推荐更多样。
"""
import math
from collections import defaultdict
from typing import Dict, List, Tuple


# 词性白名单：只有名词性的词才适合做「相关搜索」推荐
# 为什么需要：一条 fact 句「控球率与胜率并非线性相关」里，
# 「并非」(连词)、「线性」(形容词性) 与「足球」共现度完全相同（总是同现），
# 纯共现打分无法区分。用词性筛掉虚词是最直接的办法。
_TOPIC_POS = ("n", "nr", "ns", "nt", "nz", "vn", "eng", "l", "i", "j")

def _is_topic_word(term: str) -> bool:
    """判断词项是否适合做话题词推荐。

    试过严格的词性白名单（要求整词都是名词性），失败：
    jieba 把「倒排索引」标成 v+nr、「碳中和」标成 n+f+c，正常术语被误杀。

    改为**只排除明确的功能词**：
    - 单字虚词（的了在是为对与和）
    - 整词是连词/介词/副词/助词（并非、而且、因为、所以）
    其余一律保留 —— 宁可留下几个弱词，也不要漏掉术语。
    """
    if not term:
        return False
    if len(term) == 1:
        return term not in "的了在是为对与和及或也就而把被从向于以之其这那哪个们"
    try:
        import jieba.posseg as pseg
        pairs = list(pseg.cut(term))
        if not pairs:
            return True
        # 注意：jieba.posseg 返回的是 pair 对象，要用 .flag / .word，
        # 不能当元组下标取 —— 用 pairs[0][1] 会抛 TypeError，
        # 被 except 吞掉后函数永远返回 True，过滤等于没生效。
        if len(pairs) == 1:
            flag = pairs[0].flag
            if flag in ("c", "p", "d", "u", "y", "e", "o", "r", "xc"):
                return False
        else:
            # 多段切分：若某段是功能词，说明整词是跨边界拼出来的碎片
            # 例：「性相」= 性(n) + 相(v)，但「性相」本身不是词
            # 判据：任一段是虚词/助词，或整词切分后每段都太短
            if any(p.flag in ("c", "p", "d", "u", "y", "e", "o", "r", "xc")
                   for p in pairs):
                return False
            if all(len(p.word) == 1 for p in pairs) and len(term) >= 2:
                return False
        return True
    except Exception:
        return True


def _cooc_matrix(index, terms: List[str]) -> Dict[str, Dict[str, int]]:
    """构造 terms 内部的共现计数。

    只在给定词集合内统计，避免全词表 O(V²) 的开销。
    """
    # 词 -> 文档集合
    docs_of: Dict[str, set] = {}
    for t in terms:
        docs_of[t] = {p.doc_id for p in index.postings.get(t, ())}

    cooc: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i, a in enumerate(terms):
        da = docs_of[a]
        if not da:
            continue
        for b in terms[i + 1:]:
            inter = len(da & docs_of[b])
            if inter:
                cooc[a][b] = inter
                cooc[b][a] = inter
    return cooc


class RelatedSuggester:
    """相关搜索推荐器。构建时预计算全词表的共现，查询时直接查表。"""

    # max_terms 1200 → 3000：真实语料词表 1.7 万，按 df 排序后第 1200 名的 df
    # 已经到 7，像「高血压」(df=4) 这种很合理的查询词被截掉，推荐结果全空。
    # 3000 能覆盖 df>=4 的词，构建约 1.3s（有缓存）。
    def __init__(self, index, min_cooc: int = 2, max_terms: int = 3000):
        self.index = index
        # 复用 semantic.py 的碎片判据，否则推荐里会混进「在度」「排倒」这类伪词
        from .semantic import _is_noise
        # 只对 df 适中的词建共现：极高频词（停用词残留）和极低频词（噪声）都没意义
        vocab = [t for t in index.vocab
                 if min_cooc <= index.df(t) <= index.n_docs * 0.5
                 and not _is_noise(t, index)
                 and _is_topic_word(t)]
        vocab.sort(key=lambda t: -index.df(t))
        vocab = vocab[:max_terms]
        self.vocab = vocab
        self.cooc = _cooc_matrix(index, vocab)
        # 预存 df 的平方根倒数，避免重复计算
        self._inv = {t: 1.0 / math.sqrt(max(1, index.df(t))) for t in vocab}

    def related(self, query_terms: List[str], topn: int = 8,
                exclude: set | None = None) -> List[Tuple[str, float]]:
        """给定查询词，返回相关词及分数。"""
        exclude = set(exclude or ())
        acc: Dict[str, float] = defaultdict(float)
        for q in query_terms:
            for other, c in self.cooc.get(q, {}).items():
                if other in exclude:
                    continue
                # score = cooc / sqrt(df_a * df_b)
                acc[other] += c * self._inv.get(q, 0.0) * self._inv.get(other, 0.0)
        # 多词查询时按词数归一，避免长 query 分数虚高
        n = max(1, len(query_terms))
        scored = [(t, round(v / n, 4)) for t, v in acc.items()]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:topn]

    def stats(self):
        edges = sum(len(v) for v in self.cooc.values()) // 2
        return {"terms": len(self.vocab), "edges": edges}


def diversify(terms: List[Tuple[str, float]], index,
              original: List[str], penalty: float = 0.35) -> List[Tuple[str, float]]:
    """降低「同义变体」的权重，让推荐更多样。

    判据：与原查询词有编辑距离 <=1，或互为同义词。
    """
    from . import text as T
    orig = set(original)
    out = []
    for t, s in terms:
        is_variant = False
        if t in orig:
            is_variant = True
        else:
            for o in original:
                if abs(len(t) - len(o)) <= 1 and T.edit_distance(t, o) <= 1:
                    is_variant = True
                    break
                if t in T.synonyms_of(o) or o in T.synonyms_of(t):
                    is_variant = True
                    break
        out.append((t, round(s * penalty, 4) if is_variant else s))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


# 全局缓存：共现矩阵构建要 0.2s，不必每次请求重算
_SUG: dict = {}


def get_suggester(index):
    """按索引对象缓存 suggester。"""
    key = id(index)
    if key not in _SUG:
        _SUG.clear()
        _SUG[key] = RelatedSuggester(index)
    return _SUG[key]
