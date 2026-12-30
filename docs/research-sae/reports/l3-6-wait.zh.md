# L3.6d：每段主管需要獨立的退出證據

2026-12-29 UTC。[預鎖](designs/l3-6-wait.md) · [收據](l3-6-wait.json)
· [單次入口](../../../scripts/l3_stage_wait.py) · [測試](../../../tests/test_l3_stage_wait.py)

**狀態：Ann 本機合成程序通過，沒有啟動 Rio 新作業。** 此處只解決
[文件重播](l3-6-runner.zh.md)到 [WeMM 試跑](l3-5-pilot.zh.md)
之間的證據銜接。不改凍結包、不批量派工、不批准檢索或全庫 Dense 編碼。

## 兩個獨立問題

- 主管要先匯入核收器，稍後才建立工作程序環境。在隔離的 17 檔目錄中，
  刪去父套件會實際報 `No module named 'l3_lex_cache'`。加入 f3001、
  tf3001 後能到達故意缺參數的拒收點；24 檔包搭配 f3001、d8803，則
  到達故意缺鎖的拒收點。五份套件逐一比對共 185 個檔案位置，不是
  185 個獨立模組。第一次演練模擬 HOME 少了 Working/LibEvoke 兩層，
  原主管正確拒絕錯誤目錄；沒有放寬路徑限制。
- 工作程序的 done、主管記錄的工作程序 exit，均不能證明主管本身正常退出。
  新父程序直接啟動主管，不經 shell，等待實際 PID，將 run、supervisor、
  returncode、exit_sha256 排序緊湊編碼，加一個 LF，以排他建立及檔案和
  目錄 fsync 保存。即使非零退出或缺少 exit 也留下失敗證據。顯式等到
  主管退出仍不等於驗收：還要讀回收據、程式包、日誌、資料及外部雜湊。
  父程序中斷後不可事後補造 wait，不覆蓋舊名。

## 實際准入順序

先獨立核對 te3301 終態和已驗前綴。每次另以新的 run 名稱、重新核對空閒
CPU、記憶體、GPU、模型版本、ClearML 和兩把鎖。父程序用 L1 的
`L1-venv/bin/python -I -B -u`，腳本放兩個凍結包以外，後接
`HELPER_SHA RUN CPU`，再接下表。固定的腳本 SHA-256 為
`06acc2724d81f408c87867f34f5b645c3198350605adab08d26c943f66758318`。
所有授權摘要來自獨立核收，不得掃描目錄自選。除 audit 外，收據、
exit、wait、launch、投影的雜湊均以實際檔案位元組為準。

| 狀態 | 另外傳給外部父程序的欄位，依序 | 傳給主管的尾參數 |
| --- | --- | --- |
| tx36NN | TE_RECEIPT TE_EXIT | 原兩欄 |
| ty36NN | TE_RECEIPT TE_EXIT TX_RUN TX_RECEIPT TX_EXIT PROJECTION TX_WAIT | 前六欄 |
| tg35NN | TY_RUN TY_RECEIPT TY_EXIT TX_WAIT TY_WAIT AUDIT | 無 |
| th35NN | TG_RUN TG_RECEIPT TG_EXIT TG_WAIT TG_LAUNCH | 前三欄 |

- tg 透過已定位的 ty 包重驗兩個 wait、時序、投影、上游和零漂移。
  AUDIT 為 `sha(encode(report))`，不含 LF；不接受 review_drift。
  th 另核對已批准的 tg 啟動、退出、wait、映射和空閒 GPU。
- 父程序只持鎖做檢查及排他記錄 launch，釋鎖後才啟動原主管。主管本身仍
  必須非阻塞取得兩鎖，並傳遞給工作程序。沒有重試、串接或放寬資源限制。
  原主管的離線追蹤前提仍有效，若 ClearML 可用，停止並先處理追蹤接入。
- Rio 唯讀版號紀錄顯示 venv 是 Transformers 5.3.0，專用 text-v1/pkg
  是 5.11.0；僅憑紀錄不能核准模型。實際載入仍須逐項匹配
  [版本與向量檢查](../../../scripts/l3_dense_teacher.py)。

## 證據範圍

首次測試抓到外層 fstat 誤傳檔案物件，改用 fileno，再讓合成舊程序
透過同一 inode 看到測試鎖。六項測試通過。tx、ty、tg 使用實際父程序等待、
原主管函式和真實工作子程序；路徑、親和性、硬體和來源以測試替身隔離。
兩側消費者分別接收合成的 3,329 個位置及 16,500 筆映射。刻意注入漂移的 ty
可以正常退出，但不能進入 tg。另驗證錯誤的 PID、空終態、失敗退出、
舊證據與鎖衝突。th 僅測准入及命令構造，沒有啟動 GPU 或推導模型。
