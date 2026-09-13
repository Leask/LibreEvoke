# NG-0072：TRAIN 排序能力保留診斷執行紀錄

更新：2026-09-13 01:33 UTC。狀態：lambda2 CPU 診斷已實際啟動，尚未完成／獨立審核，沒有新的品質結論。

## 固定範圍

按[預先固定協議](ng0072-retention-diagnosis-plan.zh.md)，比較初始與 NG71 D192 的四種 query/document code 組合。只計算固定 pilot384 與 sentinel384 TRAIN query，完整 233,009 文件背景；沒有 optimizer 更新、模型或 teacher 推論、DEV／LOCKED_TEST 評分。NG71 的 NQ 品質門檻失敗保持不變，不自動擴大訓練或修改生產服務。

Source／測試／協議 commit：`9c35375f`。新 run `NG-0072/cross-codes-v1` 的 `inputs.json` SHA256：`8ca39510880622470e7423f389a34d5dd5b06c68b504d0c47b6a7f5ec467b794`。Mac 與 lambda2 啟動前均核對 272 項依賴、三個 source／test／protocol SHA；原 NG71 封存資料未改動。272 項引用內容共 7,255,793,277 bytes，不代表本輪新生成資料量。

## 實際執行與時間

lambda2 worker 於 01:30:34 UTC 啟動，CPU threads4、`CUDA_VISIBLE_DEVICES=''`；Spark-1 僅作跳板，沒有占用 GPU。ClearML actual-start 已記錄為 `offline-d0f0ea397a9e4d36930ee83724042394`，尚未 close／同步，不以 task ID 當完成證明。

初始 16 題 canary 通過：`801.88s` 為投影值，包含 1.5x 計算餘裕與 180 秒收尾，不是實測總耗時。126 秒 worker wall time 時已完成 160/768 題，排序 loop 88.81 秒；worker RSS 約 3.79 GiB、host available 約 108.9 GiB。此時尚未有 phase exit 或 complete receipt。

按目前吞吐估計剩餘計算約 6 分鐘，另預留 input/output SHA、ClearML 自然收尾與獨立審核／回傳。NG71 曾出現約五分鐘的自然 tracking close，不能將 loop ETA 當作全任務 ETA。下一次 agent 觸發改為 5 分鐘；計算完成後若只是健康的收尾，不殺程序或重啟。獨立的 0.5 秒資源監控和 5,400 秒階段上限不隨輪詢放寬。

Mac 準備時 available RAM 約 20.7 GiB，未達此協議的 24 GiB 下限，因此沒有在 Mac 啟動診斷 worker。遠端執行前 available RAM 約 112.8 GiB、磁碟可用約 717 GiB，CPU 低負載；同事 GPU1／2 工作保持不變。

## 驗證與收尾條件

新診斷與既有 NG71 相關測試、navigation 測試共 `168 passed`；三組主要文檔測試另為 `134 passed`，兩個集合包含重複項，不能相加成唯一測試總數。新協議三條本地連結均可解析，`git diff --check` 通過；本輪沒有產品 source 修改，也未重跑產品全套測試。

後續必须先驗證 terminal exit、owned process group 關閉、ClearML actual-start/close、完整 output inventory/SHA 和輸入保持不變，再獨立重算逐題指標、全部正例／tie ranks、margin 分解與來源 join。診斷 crossed-code 結果不代表可部署模型，也不能單憑 query-DF／稀疏矩陣大小宣稱 native latency 改善。完整產物回傳 Mac 後另記 mirror 校驗；目前只有已驗證 frozen controls，不是完成的 output mirror。
