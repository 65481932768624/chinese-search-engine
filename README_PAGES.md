# 在线演示

本目录（docs/）是纯静态版本，可直接托管在 GitHub Pages。

浏览器端实现了完整的倒排索引检索：分词、BM25F 打分、位置索引短语查询，
全部在 JS 里跑，无需后端。索引数据在 data/index.json（1.0 MB）。

本地预览：
```
python -m http.server 8080
# 打开 http://127.0.0.1:8080/docs/
```

注意：不能直接双击打开 index.html —— 浏览器对 file:// 的 fetch 有限制。
