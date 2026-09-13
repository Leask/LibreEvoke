# NG-0077：首個 CUDA Canary 失敗與 Batch 上下文診斷

2026-09-13 UTC。無optimizer canary在第一題的document cache value parity退出，沒有進入新loss或VJP測試，更沒有科學訓練。原失敗unit、閾值、baseline和partial outputs均保留，不原地重跑或把失敗改成通過。

## 已有證據

第一題是原training order的首題NQ，共78份文件。query的53個posting與document的23,753個posting support完全相同；query最大值誤差5.96e-8通過，document最大值誤差3.337e-6未通過預設`rtol=2e-5, atol=2e-7`。CPU逐座標檢查發現558個超界值，涉及34份文件；其中10個座標出現在本題query的support。

舊cache按全庫document ID順序每4份編碼；本次forward按TRAIN candidate pool每4份編碼。兩者皆使用動態padding，而非固定補到256 tokens。對這78份文件，27份padding未變，全部通過；51份padding改變，其中34份未通過、17份通過。這是上下文關聯，不是已證實的CUDA kernel因果。CPU使用已保存FP32 codes重算FP64 semantic分數，最大差1.381e-6、仍在原分數誤差內；它不是未完成的CUDA score／loss／VJP gate，也不能代表品質不受影響。

## 新的診斷，不是放寬准入

新`batch-context-diagnostic-v1`只使用失敗首題的固定78份文件及它們在原全庫四文件batch中的companions。來源、failed attempt完整inventory、原NG59公式、NG69編碼順序、同一模型／tokenizer／RMS及兩種group IDs在新unit凍結。沒有新query選擇、梯度、optimizer、quality ranking、sentinel、DEV或LOCKED_TEST inference。

1. 按原candidate pool上下文重算，對比保存的失敗輸出，判斷是否可重現。
2. 同一模型按原全庫四文件上下文重算，對比舊cache。仍使用完全相同support和值閾值，不刪除微小posting、不重新定義baseline。
3. 在每個上下文內，現有encoder與從原NG59逐步核對的直接forward公式要求bit-exact，排除research wrapper公式改寫；記錄全部group IDs、padding長度與逐文件超界數。
4. 前後model SHA、CPU/CUDA RNG與空gradient不變；actual-start/closed ClearML、full file hashes、exit/error與owned process group closure完整保存。

若只有恢復原batch上下文後cache parity恢復，才支持「跨上下文的數值比對不等於同上下文實作一致性」這個解釋。若仍未恢復，保留結果並檢查runtime/來源；不自動加大容差或重試。此診斷即使完成，**也不授權96-step訓練、不補發原canary通過證書**。後續需以明確的同上下文實作parity，加上未變的實際score／keep-noise／VJP gates設計新的准入，不能用一句「浮點誤差」跳過驗證。

只用一張重新確認空閒的lambda2 GPU，CPU4、GPU20GiB、tree RSS16GiB、host free24GiB、disk free40GiB、phase1800秒。預計全流程包含模型載入、父檔hash、ClearML closure和mirror約數分鐘，不將少量forward時間冒充總耗時。
