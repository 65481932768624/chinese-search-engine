# -*- coding: utf-8 -*-
"""语义检索层：LSA（Latent Semantic Analysis）潜在语义分析。

## 为什么用 LSA 而不是 BERT

先说清选择理由，因为「语义检索」这个词很容易被当成「上预训练模型」：

1. **没有可用的预训练模型环境**。本机没有 torch / transformers，也没有下载
   BERT 权重（约 400MB）。硬要上就得先拉依赖，而且中文 BERT 需要额外
   的 tokenizer 与词典，与现有 jieba 分词体系是两套东西，接入成本高。
2. **LSA 的数学完全可解释**。核心就一步：对 TF-IDF 矩阵做截断 SVD，
   把文档从「词空间」投影到「概念空间」。答辩时能逐行讲清为什么降维
   会产生语义相似性（同现词在低维空间被拉近）。
3. **可在浏览器端复现**。静态版要把检索搬到 JS，LSA 只需存下
   「文档向量矩阵 + 词到维度的投影」，几百 KB；BERT 则要几 MB 权重
   加一套推理实现，静态版做不动。

这是一个**工程取舍**，不是能力上限。真实生产环境该用 BERT 类模型，
但在这个项目约束下 LSA 是性价比最高的选择，而且能给出完整的数学推导。

## 数学

给定 TF-IDF 矩阵 A（m 词 × n 文档），做截断 SVD：

    A ≈ U_k · Σ_k · V_k^T

- V_k（n × k）：文档在 k 维概念空间的坐标（每列是一个概念）
- U_k · Σ_k（m × k）：词在概念空间的坐标

查询 q 投影到同一空间：

    q_vec = q_tfidf^T · U_k · Σ_k^(-1)     （伪文档法）

然后用余弦相似度检索。

## 一个必须说清的陷阱

**LSA 不保证比 BM25 好**。它擅长处理「词不同但意思相近」的情况
（同义词、上下位词），但在「精确词匹配」上通常不如 BM25。
所以在 search.py 里用 RRF 融合两者，而不是直接替换。
"""
import math
import pickle
from typing import Dict, List, Tuple

import numpy as np

from . import text as T


class LSAIndex:
    """潜在语义索引。

    存储内容刻意做小：
    - doc_vec:  n_docs × k 的文档概念向量（float32）
    - term_proj: 词 -> 在概念空间的坐标（只存索引里出现过的词）
    """

    def __init__(self, k: int = 100):
        self.k = k
        self.doc_ids: List[int] = []
        self.doc_vec: np.ndarray | None = None      # n × k，已 L2 归一化
        self.term_proj: Dict[str, np.ndarray] = {}  # term -> k 维投影
        self.term_idf: Dict[str, float] = {}
        self.singular_values: List[float] = []
        self.explained: float = 0.0                 # 前 k 个奇异值占总能量的比例

    # ---------------------------------------------------------------- 构建
    def build(self, index, k: int = 100):
        """从倒排索引构建。index 为 se.index.InvertedIndex。"""
        self.k = k
        terms = sorted(index.vocab)
        self.doc_ids = sorted(index.docs.keys())
        m, n = len(terms), len(self.doc_ids)

        # 词 -> 行号；文档 -> 列号
        t2i = {t: i for i, t in enumerate(terms)}
        d2j = {d: j for j, d in enumerate(self.doc_ids)}

        # 稀疏构建 TF-IDF 矩阵（numpy 稠密即可：979 × 720 ≈ 2.8MB float32）
        A = np.zeros((m, n), dtype=np.float32)
        idf = np.zeros(m, dtype=np.float32)
        for t, i in t2i.items():
            idf[i] = index.idf_tfidf(t)
            self.term_idf[t] = float(idf[i])
            for p in index.postings[t]:
                tf = p.tf_title + p.tf_body
                if tf:
                    A[i, d2j[p.doc_id]] = 1.0 + math.log(tf)

        # 按列（文档）做 L2 归一化，消除文档长度影响
        norms = np.linalg.norm(A, axis=0)
        norms[norms == 0] = 1.0
        A = A / norms
        A = A * idf[:, None]

        # 截断 SVD
        kk = min(k, min(A.shape))
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        U, S, Vt = U[:, :kk], S[:kk], Vt[:kk, :]

        # 解释方差：前 k 个奇异值占总能量的比例（能量 = 奇异值平方和）
        all_sv = np.linalg.svd(A, compute_uv=False)
        e_kept = float((S ** 2).sum())
        e_total = float((all_sv ** 2).sum())
        self.explained = round(e_kept / max(1e-9, e_total), 4)
        self.singular_values = [round(float(x), 4) for x in S]

        # 文档向量：V^T 的转置（n × k），L2 归一化便于余弦
        dv = Vt.T.astype(np.float32)
        dn = np.linalg.norm(dv, axis=1, keepdims=True)
        dn[dn == 0] = 1.0
        self.doc_vec = dv / dn

        # 词投影：U · Σ^(-1)，用于把查询映射进概念空间
        Sinv = np.zeros_like(S)
        nz = S > 1e-9
        Sinv[nz] = 1.0 / S[nz]
        proj = (U * Sinv[None, :]).astype(np.float32)   # m × k
        self.term_proj = {t: proj[i] for t, i in t2i.items()}
        return self

    # ---------------------------------------------------------------- 查询
    def query_vec(self, terms: List[Tuple[str, float]]) -> np.ndarray | None:
        """把查询词列表映射到概念空间。terms: [(term, weight)]"""
        acc = None
        for term, w in terms:
            p = self.term_proj.get(term)
            if p is None:
                continue
            idf = self.term_idf.get(term, 0.0)
            v = p * (w * idf)
            acc = v if acc is None else acc + v
        if acc is None:
            return None
        n = np.linalg.norm(acc)
        return acc / n if n > 0 else None

    def search(self, terms, topk=10):
        """返回 [(doc_id, score)]，按分数降序。"""
        qv = self.query_vec(terms)
        if qv is None or self.doc_vec is None:
            return []
        sims = self.doc_vec @ qv
        if topk is None or topk >= len(sims):
            idx = np.argsort(-sims)
        else:
            idx = np.argpartition(-sims, topk)[:topk]
            idx = idx[np.argsort(-sims[idx])]
        out = []
        for j in idx:
            s = float(sims[j])
            if s <= 0:
                continue
            out.append((self.doc_ids[j], round(s, 6)))
        return out

    # ---------------------------------------------------------------- 持久化
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({
                "k": self.k, "doc_ids": self.doc_ids, "doc_vec": self.doc_vec,
                "term_proj": self.term_proj, "term_idf": self.term_idf,
                "singular_values": self.singular_values, "explained": self.explained,
            }, f, protocol=4)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        o = cls(k=d["k"])
        o.doc_ids = d["doc_ids"]
        o.doc_vec = d["doc_vec"]
        o.term_proj = d["term_proj"]
        o.term_idf = d["term_idf"]
        o.singular_values = d["singular_values"]
        o.explained = d["explained"]
        return o

    def stats(self):
        return {
            "k": self.k,
            "docs": len(self.doc_ids),
            "terms": len(self.term_proj),
            "explained": self.explained,
            "singular_top": self.singular_values[:8],
        }


# ------------------------------------------------------------------ 演示
# 高频虚词/介词：由这些字组成的"词"几乎一定是跨词边界拼出来的碎片
# 例如「侧里」「对度」「在度」「为本」—— 都是「…侧 / 里…」这种切法产生的
_FUNC_CHARS = set("的了在是为对与和及或也都就而把被从向于以之其这那哪个们上中下里外度")

def _coarse_vocab(index):
    """粗粒度 cut 能切出来的词集合（缓存到 index 上）。

    索引词表来自 cut_for_search（细粒度），会包含「半导」「导体」这种
    从「半导体」切出来的子词。粗粒度 cut 切不出的词，多半只是召回用的
    子词碎片，展示概念邻居 / 相关推荐时应该排除。
    """
    v = getattr(index, "_coarse_vocab", None)
    if v is None:
        from . import text as T
        v = set()
        for d in index.docs.values():
            v.update(T.tokenize_for_query(d.title))
            v.update(T.tokenize_for_query(d.body))
        index._coarse_vocab = v
    return v


def _is_noise(term: str, index) -> bool:
    """判断词项是不是分词碎片或无语义噪声。

    试过三种判据，前两种都失败，过程值得记录：

    1. 「粗粒度 cut 切不出」—— 失败。jieba 的 HMM 会把「排倒」「本该」
       也当成词输出，判据无效。
    2. 「跨词边界拼接」—— 失败。真词「倒排」在语料里 100% 也是跨边界
       出现（它总在「倒排索引」「倒排表」里），判据无效。
    3. 「文档频率低」—— 部分有效但边界模糊。碎片 df 通常 1-5，
       但真词「编码」df 也只有 4，单靠 df 分不开。

    最终组合：数字/单字直接排除；df < 3 排除；粗粒度 cut 切不出排除；
    虚词字占比过高排除。
    """
    import re
    if not term or len(term) < 2:
        return True
    if re.search(r"[0-9]", term):
        return True
    if index.df(term) < 3:
        return True
    # 细粒度分词才会产生的子词（如「半导」之于「半导体」）不是词
    if term not in _coarse_vocab(index):
        return True
    # 虚词字判据：碎片是「整词都由虚词字构成」或「虚词字占了大部分」
    # 不能简单用 any() —— 会误伤真词「碳中和」（含「中」「和」）、「有效性」
    # 判据改为：虚词字占比 >= 2/3，或长度 2 且全是虚词字
    n_func = sum(1 for c in term if c in _FUNC_CHARS)
    if len(term) == 2:
        # 2 字词：只要含一个虚词字就判碎片。
        # 代价是误伤少数真词（如「中和」），但 2 字真词在语料里通常有更长形式
        # （「碳中和」），推荐/邻居里出现短形式意义不大，宁可漏掉。
        return n_func >= 1
    if len(term) >= 3 and n_func / len(term) >= 0.67:
        return True
    return False


def nearest_concepts(lsa: LSAIndex, index, term: str, topn: int = 8,
                     filter_noise: bool = True):
    """给一个词，找出概念空间里最相近的其他词。

    这是 LSA 最有说服力的演示：找出来的往往是「字面完全不同但语义相关」的词。
    """
    p = lsa.term_proj.get(term)
    if p is None:
        return []
    pn = p / (np.linalg.norm(p) + 1e-9)
    scored = []
    for t, v in lsa.term_proj.items():
        if t == term:
            continue
        if filter_noise and _is_noise(t, index):
            continue
        vn = v / (np.linalg.norm(v) + 1e-9)
        scored.append((t, float(pn @ vn)))
    scored.sort(key=lambda x: -x[1])
    return [(t, round(s, 4)) for t, s in scored[:topn]]
