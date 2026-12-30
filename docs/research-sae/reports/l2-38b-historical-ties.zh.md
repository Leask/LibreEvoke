# L2.38 後續：哪些歷史題數不能直接引用

[實例與複算](l2-38a-wordorder.zh.md) · [精確判平](../../../scripts/l2_wordorder_ties.py) · [舊指標](../../../scripts/l2_metrics.py)

**保留舊收據，暫不引用下列報告的 nDCG 勝負或改變題數作決策。** 這是 L2.0–36 的靜態審查，不是重算了 17 份歷史資料，也不表示每項計數都錯。在同分折扣的求和順序有差異時，兩個完全相同期望增益向量可能相差機器精度。舊 delta 對差值直接判正負會把尾差算成勝負。

- [L2.5a，行 20](l2-5a-cut.zh.md)
- [L2.6a，行 19](l2-6a-token.zh.md)
- [L2.6b，行 15](l2-6b-project.zh.md)
- [L2.6d，行 16](l2-6d-half.zh.md)
- [L2.7b，行 16](l2-7b-assignment.zh.md)
- [L2.9a，行 15](l2-9a-prior.zh.md)
- [L2.11c，行 17](l2-11c-transfer.zh.md)
- [L2.12a，行 20](l2-12a-breadth.zh.md)
- [L2.15a，行 20](l2-15a-wins.zh.md)
- [L2.22a，行 15](l2-22a-evidence.zh.md)
- [L2.27a，行 9](l2-27a-layout.zh.md)
- [L2.29a，行 20](l2-29a-dissent.zh.md)
- [L2.30a，行 29](l2-30a-tokenflux.zh.md)
- [L2.32a，行 26](l2-32a-winner.zh.md)
- [L2.34a，行 30](l2-34a-keyrank.zh.md)
- [L2.35a，行 28](l2-35a-depth.zh.md)
- [L2.36a，行 5](l2-36a-crossings.zh.md)

## 影響範圍

未找到直接以共用 better/worse 欄位決定晉級的程式。以 [L2.0/1](../../../scripts/l2_metrics.py)、[L2.12](../../../scripts/l2_breadth.py)、[L2.36](../../../scripts/l2_crossings.py) 為例，主要檢查均值、區間、覆蓋及成本，不是計數。這輪不改原判，也不保證所有未重播數值完全無尾差。

- [L2.5b](../../../scripts/l2_reach.py) 的有利與有害換位判斷使用 1e-12 容差，並非直接比較原始浮點數。
- [L2.27](../../../scripts/l2_layout.py) 的變動題數須重核，額外重播則看平均絕對 nDCG 差和已知 E@100 的變動率。
- [L2.2e](../../../scripts/l2_local.py) 另驗算嚴格交換的效用。嚴格評級對、已知 E 覆蓋及 MSE 與同分折扣的誤差來源不同，不能一概作廢。

後續對單模型比較，先按精確的分級增益和完整同分組求出前十各位置的期望增益；相同直接判平，不同但差值小於等於 1e-12 的另列。跨折或多模型的比較需在聚合層處理抵銷，不加總個別勝場。以 L2.39 為例，二元已知正例直接按同分組覆蓋的折扣和計算，保留均值與配對區間，不用浮點非零題數代替成效。
