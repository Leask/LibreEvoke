# L4.8 新來源審查：有相反方向的詞級人工證據嗎？

2026-12-30 UTC。在 [j04](l4-7-rival-types.zh.md) 後只做新來源供應統計，
不再分析 ArgKP、不訓練、不改 L4 曝光邊界。CPU ≤180 秒。取
[作者發行的標註](https://github.com/SahilJ97/Explainable-Stance-Detection/tree/aa69b1f5db38d3ac15d104223ee089ddbd3c6773/data/VAST_word_importance)
的 processed_annotated_train.csv，只在記憶體讀固定 Git blob，
不執行發布者程式、不留原文，留 MIT 說明和彙總。MIT 檔案不作為重發 NYT
原文或訓練模型的授權判定。明確不取一般 CSV、test 或 dev。
[原 VAST §3.1](https://aclanthology.org/2020.emnlp-main.717.pdf)
的部分 neutral 是自動配對，不作負例。
[詞級標註 §3.1–3.2](https://aclanthology.org/2021.emnlp-main.450.pdf)
只對選中的非中立樣本收人工詞重要度，且有修標；不把未註詞視為已判低。
舊公開研究及腳本按 VAST、ARC stance、argument reasoning comprehension、
作者路徑檢索未命中。不能證明教師未見過或資料無語意重疊。

[NG 的意圖切換](ng-teacher-geometry-supervision-reset.zh.md) 不允許
人工加否定就推斷反轉。[L1.84](../l1-84-opposite.zh.md) 的條件方向、
[L2.57](../l2-57-token.zh.md) 的詞內方向分歧及
[L3.21](../l3-21-support.zh.md) 的支持和相關之別均仍有效。
僅對「明確尋找支持或反對該議題的論述」才可能用立場作條件。
一般主題查詢不可將反方當負例。這不是判斷 ArgKP 未判對的真值。

先計明確相同的規範化議題、有非空詞權欄且相異文件同時覆蓋兩個方向者，
再要求兩邊各至少兩篇（每個查詢至少兩個對手與兩篇原勝場候選）。
以規範化議題或文件相同、詞集合 Jaccard ≥.8 合併關聯族，重複和
標籤衝突不得增加供應。先驗必要條件為合格族 ≥48（每族最多算兩個
意圖，才可能有 64/32 個 fit/內部開發問題）。本檢查給樂觀上界，
不把未解析對齊的詞權當可用證據。未過不放寬到同義議題、單篇或隨機對手。
通過也需重核原文使用權、證據對齊、議題相關性、獨立人評與盲審。
