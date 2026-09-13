# NG-0075：實際參數位移診斷狀態

2026-09-13 UTC。對應 [固定方案](ng0075-parameter-update-diagnosis-plan.zh.md)。

## 執行前檢查

- NG74 的四臂參照／uniform 對照、完整 mirror 和獨立終端 reduction 已完成；本輪不重跑 NG74，也不擴大失敗的訓練設定。
- 新實作 `scripts/ng75_update_diagnosis.py` 與 `scripts/ng75_update_math.py` 僅執行四次 disposable optimizer replay 及 TRAIN margin/Jacobian 診斷，零新科學模型訓練。產品和部署不變。
- 24 題未參訓 TRAIN sentinel，每域8題，初始 ranking/ID hash 選樣，全部 gold 保留；84個 sentinel pairs。加上實際首 batch probes，D1/U1 各102個、D97/U97 各92個。32個不同 TRAIN query、712個既有 canonical documents 的必要文本，沒有 DEV/LOCKED_TEST inference。
- CPU fixtures 驗證實際 AdamW 位移與 raw-gradient step 不相同、雙路鏈式法則、中心有限差分、tied parameter 去重、no-update、資料身份/原始檔不變、正例分母、錯誤追蹤關閉及有界 phase。最初一個測試用例嘗試覆寫 exclusive-write fixture，被正確拒絕；修正測試本身後通過。
- NG70–75 加 documentation navigation／architecture／published-model 回歸為278 passed（3.20秒）；`git diff --check` 通過。
- 四個 phase 的固定1800秒／CPU4／RSS16GiB／GPU20GiB限制不變。Mac 身份準備沒有 encoder inference；遠端實際 replay 啟動前另查 host available24GiB、disk40GiB和GPU占用。

## 當前界線

本次狀態尚是實作／CPU預演完成，**不是科學結果、不是實際 CUDA replay 已通過**。正式 manifest SHA、source commit、remote canary 和獨立 reviewer 結果在產生後補記。本地只讀身份準備沒有挑選 final D/U 表現，也沒有改寫既有凍結目錄。

若 canary 或 replay 不符預註冊界線，保存 attempt 並分析原因，不縮小分母、不調大 timeout、不自動重試同一目錄。即使本輪所有診斷完成，也不能把局部 margin 變化宣稱為全庫 Recall/nDCG 或192步最終回退的因果比例。
