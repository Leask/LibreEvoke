# NG-0088：全背景評估完成，排序收益仍有成本缺口

歸檔日期：2026-12-24。這是對已完成續跑的收據核對，不是新的評估或訓練。原 controller 因資源准入停止；`continuation-v1` 於 2026-09-20 12:43:53 UTC 完成全部 23 個 phase，原退出收據保留不變。

## 主要結果

按[凍結協議](ng0088-execution.zh.md)，固定背景為 290,609 篇文件及 2,048 個已曝光 validation queries。下表比較完整 BM25+SAE hybrid；DF-work 為每題命中詞項與 atom 的 posting list 長度總和，以 Base 平均值為 1。它不是實際掃過的 posting 數、磁盤佔用或查詢延遲。

| 設定 | nDCG@10 | Recall@100 | 平均 combined DF-work / Base | Semantic postings / Base |
|---|---:|---:|---:|---:|
| Base full | 0.661001 | 0.869423 | 1.00x | 1.00x |
| NG87 A full | 0.675328 | 0.871303 | 7.55x | 5.62x |
| NG87 A Q96/D768 | 0.674483 | 0.871978 | 4.67x | 2.58x |
| NG87 A Q64/D384 | 0.670125 | 0.870309 | 2.57x | 1.30x |
| NG87 B full | 0.668394 | 0.876174 | 2.30x | 2.54x |

A full 對 Base 的 nDCG@10 差為 **+0.014327**，描述性配對 95% 區間為 [+0.006759, +0.022226]。Recall@100 差為 +0.001880，區間跨零；不能說召回也有明確提升。FEVER、FiQA 的 nDCG 改善，HotpotQA、NQ 下降。這支持 NG87 A 的部分排序收益從候選集轉移到這組完整背景，並非獨立泛化驗證。

A Q64/D384 把 semantic postings 壓到 Base 的 1.30x，但 DF-work 仍是 2.57x。這說明控制每份文件的 posting 數量，還不能解決高 DF 的查詢成本。同期 matched-context dense 為 0.751470、TRAIN 校準的 dense+BM25 為 0.747715，兩者在該 nDCG@10 表面上仍高於最佳 hybrid；正常輸入 dense 對照尚未完成。

## 結論與保留證據

保留 NG87 A 的品質參考與 B 的稀疏性參考。NG88 收據支持另外凍結有界 R/P 預算訓練的設計，不代表已執行，亦不構成發布、換模型或索引重建的依據。獨立來源驗證、原生成本與產品驗收均未完成。沒有 optimizer update，也未接觸 locked test。

| 既有封存 `NG-0088/full-background-v1` 內的證據 | SHA-256 |
|---|---|
| `controller-exit.json`（原始准入停止） | `5f099408634720eeede2b40389c93a68bb205a80433045be4908dafaa4949717` |
| `continuation-v1-exit.json` | `7201b20e20a278f499f7b22f95105fd3a86e794fb8bf5b15908b6e5cbd6bebd6` |
| `review/complete.json` | `d4724a8ae5001d52bb908f1a288f63560798d5e4bc2b076ab160ac87a5824ed6` |
| `review/results.json` | `2841b3d0b122a5e90fb7deda22de31d3daf28a8b0f58402c9816859d9eadf6b6` |

封存 review 的 9 個 manifest 項目已逐項核對 SHA。大型排名、編碼矩陣及模型仍留在外部封存；本次未重新雜湊整個 campaign 或重算指標。
