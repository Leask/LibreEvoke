# NG-0076：端點聯集與歷史軌跡執行狀態

2026-09-13 UTC。對應 [NG76 計畫](ng0076-endpoint-union-trajectory-plan.zh.md) 和 [NG75 終局](ng0075-parameter-update-diagnosis-review.zh.md)。

## 已完成：CPU 準備與端點驗證

本輪已實際完成 CPU 準備，不只是計畫。歷史 GPU trajectory replay 的 controller／observer 尚未實作或啟動；沒有新的科學模型訓練、部署、LOCKED_TEST 推論或效果認定。

固定 NG75 原本 hash 選定的 24 題 TRAIN sentinel。每題包含 initial top100、D192 top100 和全部 gold 的完整聯集，不依終局勝負篩選。準備結果：

| 項目 | 結果 |
| --- | ---: |
| TRAIN queries | 24 |
| 不重複文件 | 2,974 |
| Query-document 組合 | 3,038 |
| 全部 gold/rival pairs | 5,226 |
| 最大單題聯集 | 144 |
| 兩端 top100 和全部 gold cutoff rank | 均與原全庫結果一致 |

這個擴充針對 NG75 的觀察盲點：原固定 rivals 只涵蓋同 24 題 NG72 已知 60 個 lost comparisons 中的 1 個。這是 NG72 說明集合的覆蓋統計，不是全庫所有丟失關係的分母。NG76 的池子不是只挑這 60 個失敗比較。

端點驗證只使用已保存的 CSR／排名與固定 BM25 分數，不重新執行 encoder。兩端排名正確不代表中段聯集排名等於中段全庫排名；只在中段暫時出現的競爭者仍可能不在池內。

## 凍結與回執

- 準備來源 commit：`346c8ba6b53db6a5a65d9ac21b28fe2b5c6e2b02`。
- 準備程式：[prepare_ng76_trajectory.py](../../../../scripts/prepare_ng76_trajectory.py)。
- 耐久 artifact unit：`NG-0076/preparation-v1`；5 個檔案、3,010,295 bytes；manifest 包含 530 個 parent dependencies 和 4 個 source/payload entries。
- `inputs.json` SHA256：`28f676cb3f858094a097f74c772b7ee509c10fcdb1aa3e79a113f907f197d80d`。
- 有界程序回執：`NG-0076/preparation-v1-procedure/complete.json`，SHA256 `78e8b143024dc2aab54d69c305374bff6e65537154992581e18097491a51e94e`。
- 終端結果：exit 0、error null、owned process group closed；15.651686 秒，peak tree RSS 1,746,173,952 bytes。
- CPU 準備限制：4 threads、RSS 8 GiB、host available floor 12 GiB、disk free floor 40 GiB、900 秒。這不是放寬歷史 GPU replay 的限制。
- 所有 frozen dependencies 和 source/payload 在準備前後驗證；NG75 全部終端輸出、獨立 Mac reduction、NG72 diagnosis 的封存證據亦驗證。未刪除來源。沒有聲稱災難還原驗證或獨立第二份 NG76 備份已完成。

## 下一步啟動條件

1. 實作只讀 observer，於原 D 歷史步數 0、16、…、192 保存同版 query/document codes 和固定池分數；small-model 測試必須證明 observer 不改變 model、optimizer、RNG 和原始 updates。
2. 建立獨立的 execution manifest，凍結實作與測試。不要修改目前 `prepared.json` 中仍為 false 的 scientific-training／trajectory-replay flags。
3. 在 lambda2 新查空閒 GPU 和 host 資源後，以原始 D 配置重放兩段 96 updates。先做 step0 與首 16 步 canary，沿計畫估算完整時間及收尾；每段 1800 秒上限不變。
4. 每步匹配舊數值 trace，段末匹配原 D96／D192 model SHA 與 optimizer fingerprint；任何差異保留 attempt 並停止解釋。只有回執、封存、獨立 reduction 全部完成，才宣稱軌跡完成。

目前應繼續實作與驗證 observer，不應等待不存在的 GPU job。輪詢在這個可行動的準備階段縮短到 5 分鐘；啟動後依實測全流程剩餘時間重新調整。最後重跑 NG70–76 相關研究與三組文件測試為 **295 passed / 3.22 秒**，`git diff --check` 通過；沒有改動產品程式。
