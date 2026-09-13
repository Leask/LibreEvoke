# NG-0077：上下文正確的 CUDA 准入對照

2026-09-13 UTC。[已完成的上下文診斷](ng0077-batch-context-diagnostic.zh.md)定位首個canary的跨batch cache比對前提不成立。新`context-qualified-canary-v2`是明確重設**對照上下文**的獨立嘗試，不修改原失敗單元、数值閾值、模型、loss、baseline或training pool，也不補發v1通過證明。

沿用原首輪順序每域最早4題共12個TRAIN_PILOT queries、全部原候選池和45,175個CPU anchors。原全庫按document ID每4份分组，凍結每題所需原batch IDs；companions只供無optimizer的cache一致性對照，絕不加入loss或後续科學訓練。

- 每題的query仍按原microquery1執行；cache support及`rtol=2e-5, atol=2e-7`不變。
- 文檔cache parity在原全庫四文件上下文執行；檢查全部target及companion rows的support和值，不只挑目標文件。
- 實際loss仍使用原D candidate順序／microdocument4，其forward與原NG59公式逐值bit-exact。實際pool與cache的跨上下文code差異另存診斷，不冒充通過逐座標等價gate，也不刪除或mask微小posting。
- 實際pool的hybrid分數仍對比原CPU baseline，`rtol=2e-5, atol=2e-7`不變。原lambda0 scalar／gradient bit-exact、每query keep L1不超過score error加`1e-12`、mean keep不超過mean D的`1e-3`、獨立sigmoid gradient及三域兩文件shared-VJP的原`1e-5` relative L2邊界，全部保留。
- 原[canary協議](ng0077-cuda-canary-protocol.zh.md)的人工active-penalty fixture、1/4 accumulation、model／RNG不變、零optimizer及完整closure要求沿用。沒有新的品質評估、sentinel、DEV或LOCKED_TEST inference。

重用原canary controller，只新增原context controls和新manifest協議；舊frozen v1及context diagnostic來源不變。先凍結source／tests／本協議、已封存的context proof與全部parents，再單卡執行。CPU4、RSS16GiB、GPU20GiB、host free24GiB、disk free40GiB、phase1800秒與原1740秒估時門檻不變。只有完整通過、mirror及核對後才可另凍結lambda0／lambda1各96更新的科學訓練。
