# L4.10 Perspectrum：對同一主張，按要求的方向找論據

2026-12-30 UTC。j06 [ARCT](l4-9-direction.zh.md) 未通過。
此處延用該歷史審查、資源與准入底線，改查另一人評來源。CPU j07
硬限 150 秒。本文先於讀取訓練資料。無模型訓練或重跑舊機制。

[Chen et al., NAACL 2019, §3](https://aclanthology.org/N19-1053.pdf)
有人判每個論述相對主張的方向，和「一般相關」不同。用
[原始格式](https://github.com/CogComp/perspectrum/tree/b42c27b85f20f2a35c0a0895698fa242ccf160ab/data/dataset)
的 [tasksource TRAIN 轉檔](https://huggingface.co/datasets/tasksource/perspectrum/tree/721184de6ed05314fba04c6b706863fff4a5b647)，
核 SHA、標籤計數、ID、原始 cluster、投票欄和 provenance。轉檔每群只留第一句，
沿用原切分並排除跨切分同主張，不執行第三方程式，只取單獨 TRAIN，
不下載混合原始池。保留 CC BY-SA 4.0 說明、原作者和轉檔紀錄。僅內部研究，
不重發資料或權重。過去研究與程式未找到 Perspectrum 使用；不是底座未見證明。

全庫為 TRAIN 每個唯一 perspective 文本，不拼主題、標籤或來源。
對 claim、論述跨角色正規化相同或詞集合 Jaccard ≥.8 者、原始同 cluster
的 ID 取連通分量。同一 claim 對同文多標籤衝突排除整題。每側至少兩篇
文本不同、原群 ID 集不交且彼此 Jaccard <.8，至少兩側都有源投票記錄。
每族按 claim ID 雜湊固定第一題，族按根雜湊排列，最多 80 族。
不足 48 不訓練；48–79 取前 48（32/16）；80 以上取前 80（48/32）。
每族三問，不超過 240 題。先 fit 後內部開發，不用開發族作教師選擇。
不叫領域獨立複驗，近義主張漏連、來源偏置仍可能存在。

只問明確支持、明確反駁和兩方均要。標籤只約束當前主張有人工方向的文件；
兩方題為兩側聯集（不是另有人評的一般搜尋），其他文件一律未知。
論述是最小人評單位，不假裝有詞級理由。若通過另鎖重現、教師與學生閘門。
