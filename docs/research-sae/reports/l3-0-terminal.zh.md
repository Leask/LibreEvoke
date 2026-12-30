# L3.0：L2.88 續算與評分的退出驗收

這是 [12 月 29 日交接](l3-0-progress-20261229.zh.md) 04:39:14 一節的執行說明，
只適用於該次 Rio 開機、tmux server 12004 和兩個保留窗格；不是新作業。
[驗收器](../../../scripts/l3_reference_terminal.py)不寫入結果、不產生排名，也不改已鎖的封裝。

## 為何需要獨立證據

[收據寫入](../../../scripts/l2_fiqa_run.py)完成後，[續算](../../../scripts/l2_dense_resume.py)
尚有同步步驟。[等待者](../../../scripts/l2_reference_wait.py)可在 PID 消失後自動評分，
不驗證父程序的退出碼。即使兩份 done 及雜湊都在，亦不能排除尾端失敗。
這是失敗模式，不是已觀察到的失敗。

## 接續順序

1. 仍在執行就等待。不可清除、重生或改名原窗格。先分別人工確認
   d8803、d8804 的終態和各自日誌末行的收據 SHA256，不以結果目錄自證。
2. 在 Rio 同一帳號、單 CPU、CUDA_VISIBLE_DEVICES=-1、單執行緒數值庫、
   離線環境及原 CPU 監督限制下，用 L1-venv 及下列已核文件呼叫
   `l3_reference_terminal.verify(root, capture, score)`。root 是真實帳號目錄下
   `Working/LibEvoke/L2` 的絕對 Path，不是快取 HOME；後兩者是已確認的兩個摘要。
   保存傳回的退出時間、日誌雜湊、累計時間上界、峰值及分片鏈。任何矛盾均停止採信。
3. 通過後另以相同兩個摘要呼叫 [槽位覆核](../../../scripts/l3_reference_slots.py)
   的 verify，重建映射，逐項比對 531 × 296,876 = 157,641,156 個內積。
   接著核對七套系統、21 組差值、[g3001](l3-0-graded.zh.md)、j3002 和既有四項補充。
   這些 FIT 題只作診斷；退出成功不代表數值正確、通過驗收或可拿來選模。

## 有界證據

- 05:11:43 UTC，兩個 pidfd 均未退出。同一 boot、100 Hz，%1 的 PID 12006
  與 %3 的 PID 14943 須依序退出，狀態 0、無信號、原 PID 不再存在，無停止旗標。
  以非阻塞方式同時取得等待者與 GPU0 的原檔案鎖，檢查完再核終態。
- 核對程式封裝、inventory、父收據、日誌摘要、所有資料檔（含評分的三份輸出）、
  d8801 原始日誌、兩段共 40 個計時點、68,608 和 204,800 的分片側錄前綴。
  峰值是有記錄的峰值，不外推至舊程序中斷之前未觀測的尾段。
- 時間上界為 `9900 + ceil(CLOCK_BOOTTIME_觀測秒 - 645.62)`，須小於 64,800 秒。
  在兩程序均退出後取樣，包含啟動、評分及退出後等待。依本次鐘差約須在
  2026-12-29 14:37 UTC 前觀測，以實際單調時鐘為準；應在結束後儘早核實。
  太晚只表示此方法無法證明上限，不是已超時，更不是重編理由。

## 驗證記錄

05:15:58 UTC 這一輪於 Rio 僅呼叫終態檢查，得到預期的
`Missing or unsuccessful exit: d8803`，原程序仍在，未呼叫完整驗收。
[七項測試](../../../tests/test_l3_reference_terminal.py)涵蓋退出、拒絕提前讀取、
含啟動的時間上界、摘要、計時精度及來源、評分旁檔。不把合成測試算作現場成功。

| 文件 | SHA256 |
|---|---|
| l3_reference_terminal.py | `7097dd0afef57cfae5e6055ad2e7d8c8b8067585c9c87e3c26f3e3d90eec1570` |
| l3_reference_slots.py | `a5282e4ca74fb4dad7afe2eba9b12e72cbbbdb2bb0b22fffc4b1524f44c59701` |
| test_l3_reference_terminal.py | `9ab03a600ba17c63757f37e33369ce942fddf18ac5bbc2013dc0c7cbca51d7db` |
