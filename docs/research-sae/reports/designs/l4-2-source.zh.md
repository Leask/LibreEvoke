# L4.2a：跨文章異級證據供應，先做資格篩選

2026-12-30 UTC，純 CPU ≤180 秒、0 GPU 秒，不是新訓練或評估。
[L4.1b](../l4-1b-overtake.zh.md) 顯示即使整體未判超越減少，位置臂仍敗；
[NG-70](../ng0001-ng0099/ng0070-supervision-provenance-review.zh.md)
重視來源，[L1.196](../l1-196-colex.zh.md) 共現方向不穩，
[L2.71](../l2-71-guard.zh.md) 背景不是人評，
[L3.0](../l3-0-order-capacity.zh.md) 單純文件先驗可滿足很多人評。
先確認是否有不同文章本身的人評對手，不能再靠位置代理或未判猜測。

[QUEST §3.3.3](https://aclanthology.org/2023.acl-long.784.pdf)
人評 0–3 和片段標記限書籍、電影；發表時篩去部分候選。
僅取[作者 TRAIN](https://huggingface.co/datasets/cmalaviya/quest/tree/fc7ca40ba290bf9a9bd346d95f988795054acdfe)
Apache-2.0 版本 train.jsonl；3,462,682 bytes，Git blob
de6b48df46a65d72aa10997d0841d4b296f38e84，另比官方 GCS ETag。
[格式](https://github.com/google-research/language/blob/master/language/quest/README.md)
以 metadata.relevance_ratings 判定，不能只看 docs。不要讀完整版文章庫、
增補、混合過濾前資料、其他分折，或任何以前的封存檔。只返回結構及計數。
倉庫未找到 QUEST 使用痕跡；同是 Wikipedia，不能排除既往文本重合，
不作獨立複驗。沒有資料或衍生品發布許可的推論。

保守計數下限：同題、不同標題、一篇所有票 >=2、另一篇所有票 <=1，
另報高分端存在非空片段的數量。人評片段可能是否定反證，存在不等於
可用。以標準化查詢或任何相同標題連通成組，後續若取得全文還需近重複
和曝光審核。若有片段的異級題所在組少於 32，不能調通契約；不足 144
訓練與 96 開發組則不按原規格開訓。只查供應，不用聚合結果作訓練成績。
