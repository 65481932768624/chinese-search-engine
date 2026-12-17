/* ============================================================
 * MiniSearch 浏览器端检索引擎
 *
 * 把 Python 版的核心逻辑移植到 JS，使 GitHub Pages 这类纯静态托管
 * 也能跑真正的倒排索引检索（而不是假装有后端）。
 *
 * 移植要点：
 * - 分词：浏览器没有 jieba，用「最大正向匹配 + 词表」复现。词表来自
 *   Python 端的索引词表，因此切分结果与索引侧高度一致。
 * - 打分：BM25F / BM25 / TF-IDF / RRF，公式与 Python 端逐行对应。
 * - 短语：位置列表相邻校验，与 index.py 的 has_phrase 同算法。
 * ============================================================ */
(function (global) {
  'use strict';

  const S = {
    docs: [],
    postings: null,
    vocab: null,
    vocabMaxLen: 1,
    syn: {},
    stop: new Set(),
    single: new Set(),
    avgdl: 1,
    avgdlTitle: 1,
    avgdlBody: 1,
    n: 0,
    _idf: new Map(),
    _docNorm: null,
    ready: false,
  };

  /* ---------------- 载入 ---------------- */
  S.load = function (data) {
    S.docs = data.docs;
    S.postings = data.postings;
    S.vocab = new Set(data.vocab);
    S.vocabMaxLen = data.vocab.reduce((m, w) => Math.max(m, w.length), 1);
    S.syn = data.syn || {};
    S.stop = new Set(data.stop || []);
    S.single = new Set(data.single || []);
    S.avgdl = data.avgdl || 1;
    S.avgdlTitle = data.avgdl_title || 1;
    S.avgdlBody = data.avgdl_body || 1;
    S.n = data.n || data.docs.length;
    S._idf.clear();
    S._docNorm = null;
    S.ready = true;
    return S;
  };

  /* ---------------- 归一化 ---------------- */
  const RE_TAG = /<[^>]{1,200}>/g;
  const RE_URL = /https?:\/\/\S+/g;
  const RE_NONWORD = /[^\w\u4e00-\u9fff]+/gu;
  const RE_WS = /\s+/g;

  function normalize(text) {
    if (!text) return '';
    let s = text.normalize('NFKC').toLowerCase();
    s = s.replace(RE_TAG, ' ').replace(RE_URL, ' ');
    return s;
  }
  function clean(text) {
    return normalize(text).replace(RE_NONWORD, ' ').replace(RE_WS, ' ').trim();
  }

  /* ---------------- 分词：最大正向匹配 ---------------- */
  // jieba 用词典 + HMM 动态规划；这里用最大正向匹配近似。
  // 对「已登录词」结果一致；对未登录词会切成单字，与 jieba 有差异，
  // 但索引侧同样只有这些词，所以召回不受影响。
  function tokenize(text) {
    const s = clean(text);
    if (!s) return [];
    const out = [];
    let i = 0;
    while (i < s.length) {
      // 空格切分
      if (s[i] === ' ') { i++; continue; }
      // ASCII 单词/数字整体取
      const ch = s[i];
      if (/[a-z0-9]/.test(ch)) {
        let j = i;
        while (j < s.length && /[a-z0-9._-]/.test(s[j])) j++;
        const w = s.slice(i, j);
        if (!S.stop.has(w)) out.push(w);
        i = j;
        continue;
      }
      // 中文：从最长开始试
      let matched = '';
      const maxLen = Math.min(S.vocabMaxLen, s.length - i);
      for (let L = maxLen; L >= 2; L--) {
        const cand = s.slice(i, i + L);
        if (S.vocab.has(cand)) { matched = cand; break; }
      }
      if (matched) {
        if (!S.stop.has(matched)) out.push(matched);
        i += matched.length;
      } else {
        // 单字：只保留白名单里的
        if (S.single.has(ch) && !S.stop.has(ch)) out.push(ch);
        i += 1;
      }
    }
    return out;
  }

  /* ---------------- 同义扩展 ---------------- */
  function expand(tokens) {
    const res = [];
    const seen = new Set();
    for (const t of tokens) {
      const k = t.toLowerCase();
      if (seen.has(k)) continue;
      seen.add(k);
      res.push([t, 1.0]);
      for (const syn of (S.syn[k] || [])) {
        if (seen.has(syn) || S.stop.has(syn)) continue;
        if (!S.postings[syn]) continue;
        seen.add(syn);
        res.push([syn, 0.45]);
      }
    }
    return res;
  }

  /* ---------------- 统计量 ---------------- */
  function df(t) { const p = S.postings[t]; return p ? p.length : 0; }

  function idf(t) {
    let v = S._idf.get(t);
    if (v === undefined) {
      const d = df(t);
      v = Math.log(1 + (S.n - d + 0.5) / (d + 0.5));
      S._idf.set(t, v);
    }
    return v;
  }
  function idfTfidf(t) {
    const d = df(t);
    if (d === 0) return 0;
    return Math.log((1 + S.n) / (1 + d)) + 1;
  }

  function docNorms() {
    if (S._docNorm) return S._docNorm;
    const norm = new Float64Array(S.docs.length + 1);
    for (const term in S.postings) {
      const w = idfTfidf(term);
      if (w <= 0) continue;
      for (const p of S.postings[term]) {
        const tf = p[1] + p[2];
        norm[p[0]] += (tf * w) * (tf * w);
      }
    }
    for (let i = 0; i < norm.length; i++) norm[i] = Math.sqrt(norm[i]) || 1;
    S._docNorm = norm;
    return norm;
  }

  /* ---------------- 打分 ---------------- */
  function bm25(terms, k1, b) {
    const sc = new Map();
    for (const [term, qw] of terms) {
      const pl = S.postings[term];
      if (!pl) continue;
      const w = idf(term);
      for (const p of pl) {
        const dl = (S.docs[p[0] - 1].lt + S.docs[p[0] - 1].lb) || 1;
        const tf = p[1] + p[2];
        const denom = tf + k1 * (1 - b + b * dl / S.avgdl);
        if (denom <= 0) continue;
        sc.set(p[0], (sc.get(p[0]) || 0) + qw * w * (tf * (k1 + 1) / denom));
      }
    }
    return sc;
  }

  // BM25F：字段内先归一化再加权，与 index.py 的 bm25f 同公式
  function bm25f(terms, k1, b, wTitle, wBody) {
    const sc = new Map();
    for (const [term, qw] of terms) {
      const pl = S.postings[term];
      if (!pl) continue;
      const w = idf(term);
      for (const p of pl) {
        const doc = S.docs[p[0] - 1];
        let tfF = 0;
        if (p[1]) tfF += wTitle * p[1] / (1 - b + b * doc.lt / S.avgdlTitle);
        if (p[2]) tfF += wBody * p[2] / (1 - b + b * doc.lb / S.avgdlBody);
        if (tfF <= 0) continue;
        sc.set(p[0], (sc.get(p[0]) || 0) + qw * w * (tfF * (k1 + 1) / (k1 + tfF)));
      }
    }
    return sc;
  }

  function tfidf(terms) {
    const dot = new Map();
    let qnorm = 0;
    for (const [term, qw] of terms) {
      const w = idfTfidf(term);
      if (w <= 0) continue;
      qnorm += (qw * w) * (qw * w);
      const pl = S.postings[term];
      if (!pl) continue;
      for (const p of pl) {
        const tf = p[1] + p[2];
        dot.set(p[0], (dot.get(p[0]) || 0) + qw * w * tf * w);
      }
    }
    qnorm = Math.sqrt(qnorm) || 1;
    const norms = docNorms();
    const sc = new Map();
    for (const [d, v] of dot) sc.set(d, v / (norms[d] * qnorm));
    return sc;
  }

  function rrf(lists, k) {
    const agg = new Map();
    for (const ranked of lists) {
      for (let i = 0; i < ranked.length; i++) {
        agg.set(ranked[i], (agg.get(ranked[i]) || 0) + 1 / (k + i + 1));
      }
    }
    return agg;
  }

  /* ---------------- 短语 ---------------- */
  function hasPhrase(docId, terms) {
    if (!terms.length) return false;
    if (terms.length === 1) {
      const pl = S.postings[terms[0]];
      return !!(pl && pl.some(p => p[0] === docId));
    }
    const sets = [];
    for (const t of terms) {
      const pl = S.postings[t];
      if (!pl) return false;
      const hit = pl.find(p => p[0] === docId);
      if (!hit) return false;
      sets.push(new Set(hit[3]));
    }
    for (const start of sets[0]) {
      let ok = true;
      for (let i = 1; i < sets.length; i++) {
        if (!sets[i].has(start + i)) { ok = false; break; }
      }
      if (ok) return true;
    }
    return false;
  }

  /* ---------------- 摘要 + 高亮 ---------------- */
  function highlight(seg, terms) {
    if (!seg) return seg;
    // 合并包含关系：长词含短词时只留长词
    const uniq = [...new Set(terms.filter(Boolean))].sort((a, b) => b.length - a.length);
    const keep = [];
    for (const t of uniq) {
      if (!keep.some(k => k.includes(t))) keep.push(t);
    }
    const mask = new Uint8Array(seg.length);
    const spans = [];
    for (const t of keep) {
      let from = 0;
      for (;;) {
        const p = seg.indexOf(t, from);
        if (p < 0) break;
        const e = p + t.length;
        let free = true;
        for (let i = p; i < e; i++) if (mask[i]) { free = false; break; }
        if (free) {
          for (let i = p; i < e; i++) mask[i] = 1;
          spans.push([p, e]);
        }
        from = p + 1;
      }
    }
    if (!spans.length) return seg;
    spans.sort((a, b) => a[0] - b[0]);
    let out = '', cur = 0;
    for (const [p, e] of spans) {
      out += seg.slice(cur, p) + '<em>' + seg.slice(p, e) + '</em>';
      cur = e;
    }
    return out + seg.slice(cur);
  }

  function snippet(body, terms, maxLen) {
    maxLen = maxLen || 120;
    const low = body || '';
    let bestPos = 0, bestScore = -1;
    if (terms.length) {
      const starts = new Set();
      for (const t of terms) {
        let from = 0;
        for (;;) {
          const p = low.indexOf(t, from);
          if (p < 0) break;
          starts.add(Math.max(0, p - Math.floor(maxLen / 3)));
          from = p + 1;
        }
      }
      for (const st of starts) {
        const seg = low.slice(st, st + maxLen);
        let kinds = 0, total = 0;
        for (const t of terms) {
          if (seg.includes(t)) kinds++;
          let from = 0;
          for (;;) {
            const p = seg.indexOf(t, from);
            if (p < 0) break;
            total++; from = p + 1;
          }
        }
        const sc = kinds * 10 + total;
        if (sc > bestScore) { bestScore = sc; bestPos = st; }
      }
    }
    let seg = low.slice(bestPos, bestPos + maxLen);
    if (bestPos > 0) seg = '…' + seg;
    if (bestPos + maxLen < low.length) seg += '…';
    return highlight(seg, terms);
  }

  /* ---------------- 主检索 ---------------- */
  // 参数与 Python 端 search() 对齐
  const DEFAULT = { k1: 1.0, b: 0.7, wTitle: 3.0, wBody: 1.0 };

  S.search = function (query, opt) {
    opt = opt || {};
    const topk = opt.topk || 10;
    const mode = opt.mode || 'bm25f';
    const category = opt.category || null;
    const genre = opt.genre || null;
    const usePhrase = opt.usePhrase !== false;
    const alpha = opt.alpha === undefined ? 0.6 : opt.alpha;
    const P = Object.assign({}, DEFAULT, opt.params || {});

    const t0 = performance.now();
    const raw = (query || '').trim();
    const plan = { raw, terms: [], phrases: [], suggestions: [] };
    if (!raw) return { plan, total: 0, hits: [], took_ms: 0 };

    // 抽短语
    const phrases = [];
    const phRe = /"([^"]{1,60})"|“([^”]{1,60})”/g;
    let m;
    while ((m = phRe.exec(raw))) {
      const p = (m[1] || m[2] || '').trim();
      if (p) phrases.push(tokenize(p));
    }
    const rest = raw.replace(phRe, ' ');
    let toks = tokenize(rest);
    if (!toks.length && phrases.length) toks = phrases.flat();

    for (const ph of phrases) if (ph.length) plan.phrases.push(ph.join(' '));

    // 拼写纠错候选（未登录词）
    for (const t of toks) {
      if (df(t) === 0 && t.length >= 2) {
        for (const cand of suggest(t)) {
          if (!plan.suggestions.includes(cand)) plan.suggestions.push(cand);
        }
      }
    }

    const terms = expand(toks).filter(([t]) => df(t) > 0);
    plan.terms = terms.map(([t, w]) => ({ term: t, weight: w }));
    if (!terms.length && !phrases.length) {
      return { plan, total: 0, hits: [], took_ms: performance.now() - t0 };
    }

    // 召回 + 覆盖度
    const cand = new Set();
    const cover = new Map();
    for (const [t] of terms) {
      const pl = S.postings[t];
      if (!pl) continue;
      for (const p of pl) {
        cand.add(p[0]);
        cover.set(p[0], (cover.get(p[0]) || 0) + 1);
      }
    }
    // 短语约束
    if (usePhrase && phrases.length) {
      for (const ph of phrases) {
        const keep = new Set();
        for (const d of cand) if (hasPhrase(d, ph)) keep.add(d);
        if (keep.size) {
          for (const d of [...cand]) if (!keep.has(d)) cand.delete(d);
        }
      }
    }
    if (category) {
      for (const d of [...cand]) {
        if (S.docs[d - 1].c !== category) cand.delete(d);
      }
    }
    if (genre) {
      for (const d of [...cand]) {
        if ((S.docs[d - 1].g || '') !== genre) cand.delete(d);
      }
    }
    if (!cand.size) {
      return { plan, total: 0, hits: [], took_ms: performance.now() - t0 };
    }

    // 打分
    let scored = [];
    if (mode === 'lsa' || mode === 'sem') {
      // LSA 语义召回：不受 cand（词项召回集）限制，否则退化成关键词匹配
      const ranked = lsaSearch(terms, null);
      scored = ranked.filter(([d]) => {
        const doc = S.docs[d - 1];
        if (category && doc.c !== category) return false;
        if (genre && (doc.g || '') !== genre) return false;
        return true;
      });
    } else if (mode === 'sem+') {
      // BM25F 与 LSA 线性融合，分数各自归一化
      const bmf = bm25f(terms, P.k1, P.b, P.wTitle, P.wBody);
      const ls = new Map(lsaSearch(terms, null));
      const mb = Math.max(...bmf.values(), 1e-9);
      const ml = Math.max(...ls.values(), 1e-9);
      const agg = new Map();
      for (const [d, v] of bmf) {
        const doc = S.docs[d - 1];
        if (category && doc.c !== category) continue;
        if (genre && (doc.g || '') !== genre) continue;
        agg.set(d, (agg.get(d) || 0) + 0.5 * (v / mb));
      }
      for (const [d, v] of ls) {
        const doc = S.docs[d - 1];
        if (category && doc.c !== category) continue;
        if (genre && (doc.g || '') !== genre) continue;
        agg.set(d, (agg.get(d) || 0) + 0.5 * (v / ml));
      }
      scored = [...agg.entries()];
    } else if (mode === 'rrf') {
      const bm = bm25(terms, P.k1, P.b);
      const tf = tfidf(terms);
      const bmRank = [...bm.entries()].filter(([d]) => cand.has(d))
        .sort((a, b) => b[1] - a[1]).map(x => x[0]);
      const tfRank = [...tf.entries()].filter(([d]) => cand.has(d))
        .sort((a, b) => b[1] - a[1]).map(x => x[0]);
      const fused = rrf([bmRank, tfRank], 60);
      scored = [...fused.entries()].filter(([d]) => cand.has(d));
    } else {
      let base;
      if (mode === 'bm25') base = bm25(terms, P.k1, P.b);
      else if (mode === 'bm25f') base = bm25f(terms, P.k1, P.b, P.wTitle, P.wBody);
      else if (mode === 'tfidf') base = tfidf(terms);
      else {
        const bm = bm25(terms, P.k1, P.b);
        const tf = tfidf(terms);
        const mxB = Math.max(...bm.values(), 1e-9);
        const mxT = Math.max(...tf.values(), 1e-9);
        base = new Map();
        for (const [d, v] of bm) base.set(d, alpha * v / mxB);
        for (const [d, v] of tf) base.set(d, (base.get(d) || 0) + (1 - alpha) * v / mxT);
      }
      // 关键：必须用 cand 过滤。打分函数会返回所有含该词的文档，
      // 而 cand 已经过短语位置校验与类目筛选 —— 不过滤等于两者都失效。
      scored = [...base.entries()].filter(([d]) => cand.has(d));
      // 覆盖度加成（与 Python 端一致）
      if (terms.length > 1 && mode !== 'bm25f') {
        scored = scored.map(([d, s]) =>
          [d, s > 0 ? s * (0.85 + 0.15 * (cover.get(d) || 0) / terms.length) : s]);
      }
    }

    scored.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const termStrs = terms.map(x => x[0]);
    const hits = scored.slice(0, topk).map(([d, s]) => {
      const doc = S.docs[d - 1];
      const matched = termStrs.filter(t =>
        (S.postings[t] || []).some(p => p[0] === d));
      return {
        doc_id: d,
        score: Math.round(s * 1e6) / 1e6,
        title: doc.t,
        url: doc.u,
        category: doc.c,
        source: doc.s,
        date: doc.d,
        genre: doc.g || '',
        snippet: snippet(doc.b, matched),
        matched_terms: matched,
        title_hit: matched.some(t => doc.t.includes(t)),
      };
    });

    return {
      plan, total: scored.length, hits,
      took_ms: Math.round((performance.now() - t0) * 100) / 100,
      mode, category,
    };
  };

  /* ---------------- 编辑距离纠错 ---------------- */
  function editDistance(a, b) {
    if (a === b) return 0;
    if (Math.abs(a.length - b.length) > 2) return 99;
    let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      for (let j = 1; j <= b.length; j++) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost);
      }
      prev = cur;
    }
    return prev[b.length];
  }

  function suggest(word, maxDist) {
    maxDist = maxDist || 1;
    const w = word.toLowerCase();
    if (S.vocab.has(w)) return [];
    const out = [];
    for (const v of S.vocab) {
      if (Math.abs(v.length - w.length) > maxDist) continue;
      if (editDistance(w, v) <= maxDist) out.push(v);
    }
    return out.slice(0, 3);
  }

  S.stats = function () {
    let postings = 0;
    for (const t in S.postings) postings += S.postings[t].length;
    const cats = {}, gens = {};
    for (const d of S.docs) {
      cats[d.c] = (cats[d.c] || 0) + 1;
      const g = d.g || '未分类';
      gens[g] = (gens[g] || 0) + 1;
    }
    return {
      docs: S.docs.length,
      terms: Object.keys(S.postings).length,
      postings,
      avgdl: S.avgdl,
      categories: Object.entries(cats).map(([name, count]) => ({ name, count })),
      genres: Object.entries(gens).map(([name, count]) => ({ name, count }))
        .sort((a, b) => b.count - a.count),
    };
  };


  /* ============================================================
   * 以下为静态版补充接口：语料库目录、倒排表查看、评测数据
   * 评测指标由 Python 端预计算并导出（eval.json），因为浏览器端
   * 重算 45 条 query 的 NDCG 意义不大且会拖慢首屏。
   * ============================================================ */

  // 模板词判定：出现在 >=7 个领域的词视为句式模板骨架
  let _termCat = null;
  function termCats() {
    if (_termCat) return _termCat;
    _termCat = new Map();
    for (const d of S.docs) {
      for (const t of tokenize(d.t + ' ' + d.b)) {
        if (!_termCat.has(t)) _termCat.set(t, new Set());
        _termCat.get(t).add(d.c);
      }
    }
    return _termCat;
  }
  function isTemplate(t) {
    const cats = termCats().get(t);
    return cats ? cats.size >= 7 : false;
  }
  // 子串冗余消除：短词是长词子串且长词 df 不低时丢弃短词
  function dropRedundant(items) {
    const sorted = items.slice().sort((a, b) => b.term.length - a.term.length);
    const keep = [];
    for (const it of sorted) {
      if (keep.some(k => k.term.includes(it.term) && k.df >= it.df)) continue;
      keep.push(it);
    }
    return keep.sort((a, b) => b.df - a.df);
  }

  S.catalog = function () {
    const byCat = {};
    for (const d of S.docs) (byCat[d.c] = byCat[d.c] || []).push(d);

    const cats = Object.entries(byCat)
      .sort((a, b) => b[1].length - a[1].length)
      .map(([name, docs]) => {
        const termDf = new Map();
        for (const d of docs) {
          for (const t of new Set(tokenize(d.t))) {
            termDf.set(t, (termDf.get(t) || 0) + 1);
          }
        }
        const thresh = Math.max(2, Math.floor(docs.length * 0.15));
        let kws = [...termDf.entries()]
          .filter(([t, c]) => c >= thresh && t.length >= 2 && !isTemplate(t))
          .map(([t, c]) => ({ term: t, df: c, idf: Math.round(idf(t) * 1000) / 1000 }))
          .sort((a, b) => b.df - a.df);
        kws = dropRedundant(kws).slice(0, 18);
        return {
          name, count: docs.length, keywords: kws,
          docs: docs.sort((a, b) => a.id - b.id).map(d => ({
            doc_id: d.id, title: d.t, date: d.d, source: d.s, len_body: d.lb,
          })),
        };
      });

    const vocabDf = Object.keys(S.postings).map(t => [t, df(t)])
      .sort((a, b) => b[1] - a[1]);
    const buckets = [[1, 1], [2, 4], [5, 9], [10, 24], [25, 49],
                     [50, 99], [100, 199], [200, 399], [400, Infinity]];
    const hist = buckets.map(([lo, hi]) => ({
      range: lo === hi ? String(lo) : (hi === Infinity ? lo + '+' : lo + '-' + hi),
      count: vocabDf.filter(([, c]) => c >= lo && c <= hi).length,
    }));

    return {
      total_docs: S.docs.length,
      total_terms: Object.keys(S.postings).length,
      total_postings: vocabDf.reduce((a, [, c]) => a + c, 0),
      categories: cats,
      top_terms: vocabDf.filter(([t, c]) => !isTemplate(t) && t.length >= 2 && c >= 10)
        .slice(0, 120)
        .map(([t, c]) => ({ term: t, df: c, idf: Math.round(idf(t) * 1000) / 1000 })),
      df_histogram: hist,
    };
  };

  S.term = function (term) {
    const t = (term || '').toLowerCase();
    const pl = S.postings[t] || [];
    return {
      term,
      df: pl.length,
      idf: Math.round(idf(t) * 1000) / 1000,
      postings: pl.slice(0, 50).map(p => ({
        doc_id: p[0], tf_title: p[1], tf_body: p[2],
        positions: p[3].slice(0, 12), n_positions: p[3].length,
        title: S.docs[p[0] - 1].t,
      })),
      truncated: pl.length > 50,
    };
  };

  S.doc = function (id) {
    const d = S.docs[id - 1];
    if (!d) return { error: 'not found' };
    return { doc_id: d.id, title: d.t, body: d.b, url: d.u,
             category: d.c, source: d.s, date: d.d, genre: d.g || '',
             len_title: d.lt, len_body: d.lb };
  };

  // 评测数据从 eval.json 注入（见 index.html 的 boot）
  S._eval = null;
  S.setEval = function (e) { S._eval = e; };
  S.evalAgg = function () {
    if (!S._eval) return { aggregate: {}, per_query: [], n_queries: 0 };
    return { aggregate: S._eval.aggregate, per_query: S._eval.per_query,
             n_queries: S._eval.n_queries };
  };
  S.ablation = function () {
    if (!S._eval) return { rows: [], sweep: [], lsa_sweep: [] };
    return { rows: S._eval.ablation, sweep: S._eval.sweep,
             lsa_sweep: S._eval.lsa_sweep || [] };
  };

  S.suggest = function (q) {
    const toks = tokenize(q || '');
    const out = [];
    for (const t of toks) {
      if (df(t) === 0 && t.length >= 2) {
        for (const c of suggest(t)) if (!out.includes(c)) out.push(c);
      }
    }
    return out.slice(0, 6);
  };


  /* ============================================================
   * LSA 语义检索（浏览器端）
   *
   * 与 Python 端 se/semantic.py 对应：文档向量与词投影都是 Python 端
   * 用 numpy SVD 算好后导出的，这里只做余弦检索。
   * 浏览器不做 SVD —— 720×979 矩阵的 SVD 要几秒，会卡住首屏。
   * ============================================================ */
  let LSA = null;

  function b64ToInt8(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Int8Array(bytes.buffer);
  }
  function unpackRows(int8, rows, k) {
    const out = new Array(rows);
    for (let i = 0; i < rows; i++) out[i] = int8.subarray(i * k, (i + 1) * k);
    return out;
  }

  S.loadLSA = function (data) {
    const scale = data.scale || 127;
    const k = data.k;
    // 新版导出用 base64 压缩（真实语料词表 1.7 万，JSON 数组太大）；
    // 旧版字段 doc_vec/term_proj 仍兼容。
    let docVec = data.doc_vec, termProj = data.term_proj;
    if (data.doc_vec_b64) docVec = unpackRows(b64ToInt8(data.doc_vec_b64), data.doc_ids.length, k);
    if (data.term_proj_b64) termProj = unpackRows(b64ToInt8(data.term_proj_b64), data.term_list.length, k);
    LSA = {
      k: k,
      docIds: data.doc_ids,
      docVec: docVec,                // n × k，int8
      termList: data.term_list,
      termProj: termProj,            // m × k，int8
      termIdx: new Map(data.term_list.map((t, i) => [t, i])),
      termIdf: data.term_idf,
      termCoarse: data.term_coarse || null,
      scale,
      explained: data.explained,
    };
    // 预先算好每行的模长，避免每次查询重复求范数
    LSA.docNorm = new Float32Array(LSA.docVec.length);
    for (let i = 0; i < LSA.docVec.length; i++) {
      let s = 0;
      const row = LSA.docVec[i];
      for (let j = 0; j < row.length; j++) s += row[j] * row[j];
      LSA.docNorm[i] = Math.sqrt(s) || 1;
    }
    return LSA;
  };

  S.hasLSA = () => !!LSA;

  // 把查询词映射到概念空间
  function lsaQueryVec(terms) {
    if (!LSA) return null;
    const acc = new Float32Array(LSA.k);
    let hit = false;
    for (const [term, w] of terms) {
      const i = LSA.termIdx.get(term);
      if (i === undefined) continue;
      const row = LSA.termProj[i];
      const idf = LSA.termIdf[term] || 0;
      const wt = w * idf;
      for (let j = 0; j < LSA.k; j++) acc[j] += row[j] * wt;
      hit = true;
    }
    if (!hit) return null;
    let n = 0;
    for (let j = 0; j < LSA.k; j++) n += acc[j] * acc[j];
    n = Math.sqrt(n);
    if (n <= 0) return null;
    for (let j = 0; j < LSA.k; j++) acc[j] /= n;
    return acc;
  }

  function lsaSearch(terms, topk) {
    const qv = lsaQueryVec(terms);
    if (!qv) return [];
    const sims = new Float32Array(LSA.docVec.length);
    for (let i = 0; i < LSA.docVec.length; i++) {
      const row = LSA.docVec[i];
      let dot = 0;
      for (let j = 0; j < LSA.k; j++) dot += row[j] * qv[j];
      sims[i] = dot / LSA.docNorm[i];
    }
    const idx = [];
    for (let i = 0; i < sims.length; i++) if (sims[i] > 0) idx.push(i);
    idx.sort((a, b) => sims[b] - sims[a]);
    const take = topk == null ? idx.length : Math.min(topk, idx.length);
    return idx.slice(0, take).map(i => [LSA.docIds[i], sims[i]]);
  }

  // 碎片过滤：与 Python 端 se/semantic.py 的 _is_noise 保持一致
  const FUNC_CHARS = new Set('的了在是为对与和及或也都就而把被从向于以之其这那哪个们上中下里外度'.split(''));
  function isNoise(t) {
    if (!t || t.length < 2) return true;
    if (/[0-9]/.test(t)) return true;
    if (df(t) < 3) return true;
    for (const c of t) if (FUNC_CHARS.has(c)) return true;
    return false;
  }

  // 概念空间最近邻 —— 展示 LSA 语义能力最直观的方式
  S.concepts = function (term, topn) {
    topn = topn || 10;
    if (!LSA) return [];
    const i = LSA.termIdx.get(term);
    if (i === undefined) return [];
    const a = LSA.termProj[i];
    let an = 0;
    for (let j = 0; j < LSA.k; j++) an += a[j] * a[j];
    an = Math.sqrt(an) || 1;
    const scored = [];
    for (let r = 0; r < LSA.termProj.length; r++) {
      if (r === i) continue;
      const cand = LSA.termList[r];
      if (isNoise(cand)) continue;
      if (LSA.termCoarse && LSA.termCoarse[r] === 0) continue;
      const b = LSA.termProj[r];
      let dot = 0, bn = 0;
      for (let j = 0; j < LSA.k; j++) { dot += a[j] * b[j]; bn += b[j] * b[j]; }
      bn = Math.sqrt(bn) || 1;
      scored.push([cand, dot / (an * bn)]);
    }
    scored.sort((x, y) => y[1] - x[1]);
    return scored.slice(0, topn).map(([t, s]) => ({ term: t, sim: Math.round(s * 1000) / 1000 }));
  };

  S.lsaStats = function () {
    return LSA ? { k: LSA.k, docs: LSA.docIds.length,
                   terms: LSA.termList.length, explained: LSA.explained } : null;
  };


  /* ============================================================
   * 相关搜索推荐（基于文档共现）
   * 与 Python 端 se/related.py 对应，数据由 export_static.py 导出。
   * ============================================================ */
  let REL = null;

  S.loadRelated = function (data) {
    REL = { top: data.top, stats: data.stats };
    return REL;
  };
  S.relatedStats = () => (REL ? REL.stats : { terms: 0, edges: 0 });

  // 功能词黑名单：与 Python 端 se/related.py 的 _is_topic_word 对应。
  // 浏览器端没有词性标注，用显式列表近似（覆盖语料里实际出现的高频虚词）。
  const FUNC_WORDS = new Set([
    '并非','而且','因为','所以','但是','如果','虽然','不过','以及','或者','于是',
    '达到','进行','通过','关于','对于','由于','根据','按照','除了','包括','属于',
    '可以','能够','需要','应该','已经','正在','曾经','将要','必须','可能','一定',
  ]);

  function isTopicWord(t) {
    if (!t) return false;
    if (t.length === 1) return !'的了在是为对与和及或也就而把被从向于以之其这那哪个们'.includes(t);
    if (FUNC_WORDS.has(t)) return false;
    return true;
  }

  S.related = function (query, topn) {
    topn = topn || 8;
    if (!REL) return [];
    const terms = tokenize(query);
    if (!terms.length) return [];
    const acc = new Map();
    for (const q of terms) {
      const lst = REL.top[q];
      if (!lst) continue;
      for (const [w, sc] of lst) {
        if (terms.includes(w)) continue;
        if (!isTopicWord(w)) continue;
        acc.set(w, (acc.get(w) || 0) + sc);
      }
    }
    const n = Math.max(1, terms.length);
    let out = [...acc.entries()].map(([w, v]) => [w, v / n]);
    // 降权同义变体，让推荐更多样
    out = out.map(([w, v]) => {
      let variant = false;
      for (const q of terms) {
        if (Math.abs(w.length - q.length) <= 1 && editDistance(w, q) <= 1) variant = true;
        const syn = S.syn[q] || [];
        if (syn.includes(w)) variant = true;
      }
      return [w, variant ? v * 0.35 : v];
    });
    out.sort((a, b) => b[1] - a[1]);
    return out.slice(0, topn).map(([term, score]) => ({
      term, score: Math.round(score * 10000) / 10000,
    }));
  };

  /* ============================================================
   * 拼写纠错追踪（编辑距离可视化）
   * ============================================================ */
  function editMatrix(a, b) {
    const la = a.length, lb = b.length;
    const m = [];
    for (let i = 0; i <= la; i++) {
      m.push(new Array(lb + 1).fill(0));
      m[i][0] = i;
    }
    for (let j = 0; j <= lb; j++) m[0][j] = j;
    for (let i = 1; i <= la; i++) {
      for (let j = 1; j <= lb; j++) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        m[i][j] = Math.min(m[i - 1][j] + 1, m[i][j - 1] + 1, m[i - 1][j - 1] + cost);
      }
    }
    const ops = [];
    let i = la, j = lb;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && m[i][j] === m[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
        ops.push({ op: a[i - 1] === b[j - 1] ? 'match' : 'replace', from: a[i - 1], to: b[j - 1] });
        i--; j--;
      } else if (i > 0 && m[i][j] === m[i - 1][j] + 1) {
        ops.push({ op: 'delete', from: a[i - 1], to: '' }); i--;
      } else {
        ops.push({ op: 'insert', from: '', to: b[j - 1] }); j--;
      }
    }
    ops.reverse();
    return { a, b, matrix: m, distance: m[la][lb], ops };
  }

  /* 纠错专用分词：未登录词必须保留下来，否则「高血亚」切不出词就没得纠。
     普通检索丢弃未知单字是对的（噪声大），但纠错场景恰恰需要这些未知片段。 */
  function tokenizeLenient(text) {
    const s = clean(text);
    const out = [];
    let i = 0;
    while (i < s.length) {
      const ch = s[i];
      if (/[a-z0-9]/.test(ch)) {
        let j = i;
        while (j < s.length && /[a-z0-9]/.test(s[j])) j++;
        out.push(s.slice(i, j));
        i = j;
        continue;
      }
      let matched = '';
      const maxLen = Math.min(S.vocabMaxLen, s.length - i);
      for (let L = maxLen; L >= 2; L--) {
        const cand = s.slice(i, i + L);
        if (S.vocab.has(cand)) { matched = cand; break; }
      }
      if (matched) { out.push(matched); i += matched.length; }
      else {
        // 未知片段：连续收集到下一个能匹配的位置，整体保留
        let j = i + 1;
        while (j < s.length) {
          let hit = false;
          for (let L = Math.min(S.vocabMaxLen, s.length - j); L >= 2; L--) {
            if (S.vocab.has(s.slice(j, j + L))) { hit = true; break; }
          }
          if (hit) break;
          j++;
        }
        out.push(s.slice(i, j));
        i = j;
      }
    }
    return out.filter(t => t.length >= 2);
  }

  S.correct = function (query) {
    const toks = tokenizeLenient(query);
    const out = [];
    for (const t of toks) {
      const hits = [];
      let skipped = 0, compared = 0;
      for (const v of S.vocab) {
        if (Math.abs(v.length - t.length) > 1) { skipped++; continue; }
        compared++;
        const d = editDistance(t, v);
        if (d <= 1) hits.push({ term: v, dist: d, df: df(v) });
      }
      hits.sort((x, y) => x.dist - y.dist || y.term.length - x.term.length);
      const item = {
        query: t, in_vocab: S.vocab.has(t), total_vocab: S.vocab.size,
        skipped_by_length: skipped, compared, hits: hits.slice(0, 5),
        hit_count: hits.length,
      };
      if (hits.length) item.matrix = editMatrix(t, hits[0].term);
      out.push(item);
    }
    return { query, tokens: out };
  };

  global.MiniSearch = S;
})(window);
