# L4.2b：同議題、同立場、不同論述的顯式偏好，先驗供應

2026-12-30 UTC。先鎖供應和分組。Rio CPU ≤180 秒，0 GPU 秒。
[QUEST](../l4-2-source.zh.md) 缺低票，[WikiQA](../l4-1b-overtake.zh.md)
缺跨篇偏好。這裡不再抽取句子，不把單一議題拆成獨立抽樣單位。
[NG70](../ng0001-ng0099/ng0070-supervision-provenance-review.zh.md)
要求追溯標籤。[L1.84](../l1-84-opposite.zh.md) 跨題條件教師失敗，
[L1.126](../l1-126-cycles.zh.md) 已消去兩邊截距，
[L2.71](../l2-71-guard.zh.md) 未判不代表負例，
[L3.0](../l3-0-order-capacity.zh.md) 文件先驗會過度解釋勝負。
只以人評兩側確實反轉的矩形量供應，不重訓矩形 KL 或換權重。

[Bar-Haim 等，ACL 2020 §3–4](https://aclanthology.org/2020.acl-main.371/)
及[2021 任務 §3](https://aclanthology.org/2021.argmining-1.16/)。
將專家 key point 作 query，眾包 argument 作獨立文件。人評匹配票
至少 60% 為 1、至多 15% 為 0，中間缺項不補。不同於原有分組配對，
檢索必須覆蓋官方 TRAIN **全部**論述，不按立場或議題過濾。這不是
外部文章大庫，也不是宣稱直接改善長文。檢索文本只用 key_point 與
argument，不拼題號、立場、議題或 quality。語境可能缺失，保留不利結果。

IBM Debater ArgKP v1，© IBM 2020。取[共用任務保留分支說明](https://raw.githubusercontent.com/Revinace/KPA_2021_shared_task/2f5e2d5ad5a387fe731da2f00b423ce1d845c5d2/kpm_data/readme.txt)
明列的 [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/) 而非外層程式
Apache；只內部計算，保留原說明與三份 *_train.csv 原檔、版本和 Git
blob，記 SHA256；不發布資料、權重或逐條結果。不取 dev/test 或混合版。
NG/L1/L2/L3 文件及程式未搜到 ArgKP、KPA 2021、IBM-Arg 或 ArgQ-Rank；
不保證底座、教師或別名未曾曝光。只作新開發診斷。

固定輸入按 ID 字典序。24 個議題各合併正反兩方，規範化議題、查詢與
文件、跨角色詞集合 Jaccard ≥.8 相連者整組；不丟重複文件。檢查 ID、
同題同立場、重複或矛盾標籤及相同文字對比。按 canonical topic
SHA256('L42b:' + root) 排序，每三組的第三組為未見開發，其餘為 fit。
不依標籤選組；留全部查詢，包括無正例者（nDCG、召回記零另報）。
若超過 256 題，或相同規範化文本對同題標籤衝突，不進訓練。
計同題明確正負、兩個同立場論點對兩篇文章有相反偏好的查詢對、
矩形數和連通組數，不把組合數當獨立樣本量。

至少 32 題 fit 才可調通。若有 ≥12 fit、≥6 開發連通組，兩邊各
≥64/32 有明確正負題、≥8/4 組有反轉，才考慮小型機制診斷；
理由是此處的單位為整個議題，每題面對多篇明確競爭文件，與
要求獨立文章且有片段的 QUEST 方案不同。不接受此面板單獨擴訓。
不足或不可驗就停。契約、全庫與學生須另鎖。
