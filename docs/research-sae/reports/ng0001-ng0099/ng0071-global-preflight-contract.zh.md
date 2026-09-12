# NG-0071：全庫 step0 見證預演契約

日期：2026-09-12。這是 [NG71](ng0071-global-boundary-ranking-plan.zh.md) 的零更新TRAIN診斷，不是四arm訓練，也不替代CUDA驗證。

前置 [NG69獨立終局審核](ng0069-final-breadth-review.zh.md) 已通過。只重用NG69完整233,009文件的共同初始模型及PPLX編碼，不以DEV選擇最好checkpoint。綁定review SHA、原始pipeline／inputs、model state、frozen dependencies、completed/exit/tracking及實際輸出SHA；啟動worker前再次逐檔核對。新attempt保留source/config/dependencies完整清單，原NG69結果與失敗嘗試不修改。

固定96 TRAIN canary由配置v2的provenance-only hash選樣取得。保留全部原pool／正例，加最多64個witness；逐query在完整背景同時產生BM25、完整hybrid和PPLX分數。稀疏雙路使用query×轉置倒排與document×dense-query累加；dense雙路使用float64 matvec及獨立einsum reduction。每個完整分數向量誤差不超過1e-12，top120獨立partition核對，每個最終候選／正例rank再以全庫count核對。tie-break沿用凍結corpus整數document ID，轉成固定寬度字串供selector使用；不改成不同的document-key排序。

PPLX在原pool的分數還必須等於凍結TRAIN targets。模型輸入採canonical corpus文本，記錄每個query/document文字SHA。這一步只重用既有embedding，未執行新的模型推論或optimizer更新；後續訓練仍必須對當前query/doc encoder重新forward。

對original pool、hybrid head、rank80–120、PPLX head、BM25 head、hash樣本各自保存：eligible／masked pair數、每個正例的監督覆蓋、teacher soft target分布、confidence總量、qrel-conditioned priority mass、跨top10／100且被遮掉的priority mass。source-mined或新witness都保持unjudged，不假造人工負例。每域80%正例有eligible比較只是執行門檻，不是改善保證；完整384題與192 batches仍需後續驗證。

正例另記來源、完整token數、256-token實際可見前綴、是否截斷。無支持span judgments時，證據可見性是unknown；「文本被截斷」不能當成「相關證據一定不可見」。此階段不自動改窗口、teacher溫度、label或loss。

使用lambda2 CPU4、treeRSS16GiB、90分鐘上限，host available大於24GiB、磁碟free大於40GiB，不占GPU。16題成本canary預測加1.5倍餘量不得超過5,100秒；控制器每0.5秒核對RSS／deadline。這是預先已有的科學資源界線，不放寬先前CPU單fixture的8GiB／600秒attempt，也不重啟舊attempt。ClearML在實際開始記錄offline／closed及未同步狀態。

```bash
python scripts/ng71_preflight.py --mode witness \
    --research-root "$RESEARCH_ROOT" --output "$NG71_NEW_P0_RUN" \
    --config docs/research-sae/reports/ng0001-ng0099/ng0071-ranking-config.json
```

`scripts/ng71_snapshot.py`是全庫診斷實作，`tests/test_ng71_snapshot.py`覆蓋完整向量、獨立tie/head/tail ranks及easy-pair掩蓋head衝突的fixture。配置仍為training disabled；P0完成也不代表step96快照、CUDA預演、四arm執行器或終局native成本驗證已完成。
