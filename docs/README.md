# 在线演示（GitHub Pages 静态版）

**https://65481932768624.github.io/chinese-search-engine/**

本目录是纯静态版本。为了让线上演示**真的在检索**而不是假装有后端，
检索引擎被完整移植到了浏览器 JS：

| 文件 | 作用 |
|---|---|
| `index.html` | 与 Flask 版同一套 UI，数据源换成浏览器引擎 |
| `engine.js` | 检索引擎 JS 移植：分词、BM25F、位置索引短语查询、摘要高亮 |
| `data/index.json` | 预导出的倒排索引（720 文档 / 420 词项 / 37,232 postings，1.0 MB） |
| `data/eval.json` | Python 端预计算的评测指标（浏览器重算 45 条 query 的 NDCG 意义不大） |

## 与 Python 版的一致性

用 16 条 query（含短语、多词、跨领域）对拍，`total` 与 top-10 `doc_id` 顺序**全部一致**。

## 本地预览

```bash
# 在仓库根目录
python -m http.server 8080
# 打开 http://127.0.0.1:8080/docs/
```

不能直接双击 `index.html` —— 浏览器对 `file://` 的 `fetch` 有跨域限制，
会读不到 `data/*.json`。

## 移植时踩的坑

**短语查询曾静默失效**：JS 版 `"位置索引"` 返回 80 条，Python 版是 42 条。

原因：打分函数返回所有含该词的文档，而候选集 `cand` 已经过位置校验与类目筛选，
`scored = [...base.entries()]` 忘了用 `cand` 过滤 —— 短语过滤白做了。

这类 bug 不报错、结果看起来也合理，只有**对拍**才能发现。
