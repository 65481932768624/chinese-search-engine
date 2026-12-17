# 在线演示（GitHub Pages 静态版）

**https://65481932768624.github.io/chinese-search-engine/**

本目录是纯静态版本。检索引擎完整移植到了浏览器 JS：

| 文件 | 作用 |
|---|---|
| `index.html` | 与 Flask 版同一套 UI，数据源换成浏览器引擎；支持 `?q=` 深链 |
| `engine.js` | 检索引擎 JS 移植：分词、BM25F、位置索引短语查询、摘要高亮、LSA、相关搜索、纠错 |
| `data/index.json` | 预导出的倒排索引（634 文档 / 34,576 词项 / 147,254 postings，5.11 MB） |
| `data/lsa.json` | LSA 矩阵（k=400，int8 + base64，词表裁剪到 df≥5，3.21 MB） |
| `data/related.json` | 相关搜索共现表（5000 词，1.12 MB） |
| `data/eval.json` | Python 端预计算的评测指标（53 条 query，0.01 MB） |

语料是 634 篇中文维基百科条目（正文前 1200 字），每条结果带真实链接
`https://zh.wikipedia.org/?curid=<pageid>`。许可：CC BY-SA 4.0。

## 本地预览

```bash
# 在仓库根目录
python -m http.server 8080
# 打开 http://127.0.0.1:8080/docs/
```

不能直接双击 `index.html` —— 浏览器对 `file://` 的 `fetch` 有跨域限制。

## 与 Python 版的一致性

JS 端分词器用「词典最大正向匹配」近似 jieba，BM25F 默认超参同 Python（k1=1.0, b=0.7,
w_title=3.0）。对拍时 top-10 结果高度一致，差异主要来自分词切分不同与 LSA 的 int8 量化。

## 移植时踩的坑

**短语查询曾静默失效**：JS 版 `"位置索引"` 返回 80 条，Python 版是 42 条。
原因：打分函数返回所有含该词的文档，而候选集 `cand` 已经过位置校验与类目筛选，
`scored = [...base.entries()]` 忘了用 `cand` 过滤 —— 短语过滤白做了。

这类 bug 不报错、结果看起来也合理，只有**对拍**才能发现。
