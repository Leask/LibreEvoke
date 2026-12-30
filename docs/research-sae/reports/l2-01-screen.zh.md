# L2.0/1：多語底座與離線教師的第一道檢查

**完成：32 → 256 → 2,048。只有 JP 通過教師門檻，僅准許機制試驗。** 這是已曝光 TRAIN 清單的機制診斷，不是全庫召回、蒸餾訓練或突破證據。不要用這些題充當 L2 的新驗證或獨立複驗。參見[事前規則](designs/l2-series.md)、[測量](../../../scripts/l2_screen.py)、[指標](../../../scripts/l2_metrics.py)。

## 完整前綴結論

兩站各 2,048 題，合計 64,668 個判定。ES 1,519、JP 1,581 題有嚴格偏好；全零的 3、4 題留在分母。六種分數在每次擴充時都逐值重現前綴。下表為清單內 nDCG@10。

|市場|SlideOn 原生|Q64/D384|mSlideOn 原生|Q64/D384|Qwen|空查詢|
|---|---:|---:|---:|---:|---:|---:|
|ES|.86461|.86594|.87703|.87795|.88120|.76757|
|JP|.86673|.86833|.88301|.88431|.89184|.76131|

- 緊湊多語相對英文：ES +.01201 [.00748, .01656]，JP +.01598 [.01090, .02101]。原生結果方向相同。底座差異大於再加 Qwen 的平均差，無法將差異只歸於語言。
- Qwen 對空查詢與英文底座均可靠改善；對多語底座 ES +.00325 [−.00116, .00781]、JP +.00754 [.00289, .01211]。只有 JP 三項配對 95% 下界皆為正。ES 不代表已證實無效；不可事後切片找合格子群。

|市場 / 緊湊底座|文件非零數|平均潛在訪問|p95|
|---|---:|---:|---:|
|ES SlideOn|9,724,873|341,538|459,627|
|ES mSlideOn|10,871,691|337,462|499,092|
|JP SlideOn|11,053,821|493,689|627,180|
|JP mSlideOn|11,883,231|296,219|448,305|

相同上限並不等成本。JP 多語文件非零數 +7.5%，平均訪問 −40.0%，p95 −28.5%；ES 分別 +11.8%、−1.2%、+8.6%。不據此直接更換底座。[L2.2a](designs/l2-2a-budget.md) 先以 FIT 成本配平並檢查人評衝突、同級監督和詞法混合。

最終階段 1,537.48 秒，PyTorch 峰值配置 1,869,415,424 bytes。r3/2048/receipt.json SHA256 為 935acf3b8574e936ef8c24ec8b229fad2f584cb0d6d157c63b79b7277e6bd666。已核對三階段收據、所有 npz、lock、done.end=2048 及日誌。上次的 r2 失敗收據保留。

## 已驗證的 256 題前綴

ES 和 JP 各取原 L1.244 順序前 256 個查詢，按原始 TRAIN 鍵重驗逐項等級。ES 196 題、JP 199 題具有嚴格偏好，均高於 128 題門檻；ES 有一題全零，保留並計零。兩站所有計分的前 32 題逐值重現。256 階段耗時 175 秒。以下為標註清單內的 tie-averaged nDCG@10，不含 BM25。Qwen 的空查詢保留相同商品與指令。

|市場|SlideOn 原生|Q64/D384|mSlideOn 原生|Q64/D384|Qwen|空查詢|
|---|---:|---:|---:|---:|---:|---:|
|ES|.84520|.84931|.85336|.85609|.86123|.73843|
|JP|.85391|.85590|.86750|.86550|.87700|.75541|

Qwen 對空查詢差值 ES +.12280、JP +.12159；對緊湊 mSlideOn 分別僅 +.00513（配對重抽 95% 區間 [−.00807, .01913]）與 +.01150（[−.00307, .02661]）。這個對照排除只看商品的解釋，不能證明教師有跨底座或可蒸餾優勢。兩個底座也不只差語言。

|市場 / 緊湊底座|文件非零數|每題平均潛在訪問|p95|
|---|---:|---:|---:|
|ES SlideOn|1,247,614|44,036|58,637|
|ES mSlideOn|1,378,267|42,932|64,502|
|JP SlideOn|1,433,599|63,942|82,498|
|JP mSlideOn|1,528,434|38,598|59,528|

這是同一市場樣本所有標題的語意 DF 統計，無剪枝與詞法、非毫秒。JP 平均少約 40% 但儲存增加；ES 平均稍降、尾部卻增加。不能只配平 k。不同樣本規模的絕對工作量不能直接對比。

## 可重播的執行紀錄

在原 L1 計算區的同級 L2 目錄，使用 L1-venv（PyTorch 2.9.1+cu128、Transformers 5.3.0、NumPy 2.5.5、PyArrow 22.0.0）。模型檔均離線核驗，mSlideOn 使用原 SlideOn 相同已驗證實作，不執行新下載的程式。模型載入時 Transformers 對通用 config 類別發出型別警告；核對權重載入資訊無缺漏。後續更新參數前仍須比對真實 token、分數及輸出支撐。ClearML API 未連通，只有本機收據。

- r1：合成測試誤以為第 2 名到第 1 名增加 1；修正為 1 − 1/log₂(3)，新增空查詢拒絕測試。r2 指標測試 6/6。
- r2：在第一筆 GPU 前向因未設置 cuBLAS 確定性工作區而中止，保留 results/r2/failure.json。r3 使用原 code/r2，不變更資料、判準或種子，只修正啟動環境。
- r3：results/r3/lock.json SHA256 為 980fdc3be13b654c39cf399128ccf2aa4e4936e2ea9eb813c9f3ed19bace7773。32/receipt.json 為 06598fbe0f98b65e31b3a591fc675a3edebdda03f348f7b36ca690b60376fb10；256/receipt.json 為 f89fe9f4661843a76ea6accc3765a4dc4be4b8135a27ae231ef95c0541fbe4f5，已回讀核對 256 的鎖與兩份 npz。追蹤 logs/r3.log、results/r3/2048/receipt.json、done.json 或 failure.json。不能以 tmux 離開當成功。
- pool01：[兩路池化](../../../scripts/l2_pool.py)與[合成測試](../../../tests/test_l2_pool.py)在 CPU 6/6。固定組鎖定原 token 候選與最後的非零原子，記錄 FP16 最小正值保底的次數。動態組可雙端重選。合成反傳非真實骨幹更新；實訓前審核零更新重播、不同批次的 padding、兩側梯度、低精度與換槽比例。若固定路徑大量依賴保底不可解讀成乾淨對照。

以下為同樣目錄佈局的重播範例，從 L2 根目錄起始。只可在沒有活躍作業時用未使用的 run ID 執行；不要重啟健康作業。

```bash
set -eu
L1="$(cd ../L1 && pwd)"
export PYTHONPATH="$L1/cache/exposure-deps:$L1/cache/test-deps:$L1/code:$L1/text-v1/code:$L1/rank-v12/code:$L1/select-v13/code:$L1/evidence-v14/code"
export HOME="$PWD/cache" TMPDIR="$PWD/tmp" CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
"$L1/L1-venv/bin/python" -B -u code/r2/test_l2_screen.py
"$L1/L1-venv/bin/python" -B -u code/r2/l2_screen.py "${RUN_ID:?fresh run id}"
```

## 已啟動：L2.2a 配平與教師衝突審核

b01 使用 [成本與身分規則](designs/l2-2a-budget.md)、[程式](../../../scripts/l2_budget_run.py) 和 [統計](../../../scripts/l2_budget.py)。[合成測試](../../../tests/test_l2_budget.py) 6/6。沿用上方環境，將這四個檔案與原 l2_metrics.py、l2_screen.py 放入同一個新版本目錄，執行 l2_budget_run.py 和未用過的 run ID。b01 已核對父收據與兩站各 1,536/512 的查詢和代理商品族不重疊，正在逐批重播，尚無晉級決定。

回讀 results/b01/ 下的 lock.json、codes.json、receipt.json、done.json 及 logs/b01.log。所有檔案雜湊需核對。只有 JP 全部 pilot 門檻通過才可準備下一輪真實編碼器零更新與梯度實驗，先鎖定訓練設計再啟動。不通過時先定位成本、校準或監督不足，不重抽。

## 下一步

只依 2,048 完整收據作教師分流。按同一分數對照雙基座與 blank；若未過，不從相同樣本挑子集宣稱成功。用既有 TRAIN 另立 fit/dev 身分清單，保留人評優先及舊商品族隔離。量測 grade 內可用的同分組、教師與嚴格偏好的衝突率。先決定可傳遞的教師訊號再放大訓練。

- [TRIAL](https://aclanthology.org/2025.emnlp-main.854/) 的詞組關係與 token 權重只作離線假說。對同一條件片段移除前後，比較教師對兩件近鄰商品的分差改變；等長隨機片段、置換對手與純分數蒸餾必須配對。不能把單詞顯著度或額外線上 MaxSim 當作成果。
- [Listwise cross-encoder distillation](https://arxiv.org/html/2505.19274v1) 提供對比與列表監督的參考，但其 dense 結果不等於本模型的證據。[MLM head scale](https://arxiv.org/html/2606.18811v1) 提醒先記錄激活、分差尺度與梯度，再解讀老師是否可學；不直接套用 SPLADE 的參數縮放到 SAE。
