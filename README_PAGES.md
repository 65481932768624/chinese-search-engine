# 在线演示

静态版本在 docs/，可直接托管在 GitHub Pages。

浏览器端实现了完整的倒排索引检索：分词、BM25F 打分、位置索引短语查询、LSA 语义、
相关搜索与拼写纠错，全部在 JS 里跑，无需后端。索引数据在 `docs/data/index.json`（5.11 MB）。
语料为 634 篇中文维基百科条目（正文前 1200 字，CC BY-SA 4.0），结果标题带真实链接。

本地预览：
```
python -m http.server 8080
# 打开 http://127.0.0.1:8080/docs/
```

注意：不能直接双击打开 index.html —— 浏览器对 file:// 的 fetch 有限制。
