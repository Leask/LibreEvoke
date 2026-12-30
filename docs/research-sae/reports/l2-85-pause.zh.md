# L2.85：暫停交接，等待使用者恢復

2026-12-28 19:22:16 UTC 的快照，非實驗結論。使用者準備重啟升級 Codex。L2 Goal 和本對話的監護排程均已暫停，不新增派工。Rio 已在 tmux 獨立運行本輪，完成或出錯後退出；重開客戶端不代表恢復研究。

- 前序 [L2.76 印地語轉移](l2-76-transfer.zh.md) 已完成，未通過晉級門檻。保留原判定。
- 本輪依 [L2.84 名單](l2-84-mine.zh.md)、[L2.85 事前規則](designs/l2-85-band.md) 和[啟動紀錄](l2-85-queue.zh.md)。本機研究檔案保留在工作樹，基準 HEAD 為 `9c5c5c0c87a77026dbad20a291a0323d686fefe9`，不是含本輪成果的提交。
- Rio `~/Working/LibEvoke/L2`，tmux `evoke-l2-chain85`，交接器 PID 3441609。本次快照：GPU0 僅有 w8501（PID 3445936），已驗證至 `document-00512.npz`，累計 1,024 筆。尚未取得完整教師收據，不能判定訓練或排序成績。
- [單次交接器](../../../scripts/l2_projection_chain.py) 僅允許 w8501 教師補分、w8504 五折雙臂訓練、w8505 孟加拉語 FIT 全庫回放，逐級驗證。w8502、w8503 為已廢棄的預檢版本。L2.86 未派工。

## 恢復時先唯讀核驗

1. 先看 `logs/chain85.log` 和各階段 `logs/<id>.log`，查 tmux、GPU0 與鎖。健康作業不重啟，不覆寫既有輸出。
2. 按順序核對 `results/<id>/done.json`、`receipt.json`、父收據、程式與產物 SHA256，以及交接日誌的 `Verified w8505`。若有 `failure.json`、例外或缺件，保留現場，勿重派。tmux 消失不等於成功。
3. 收據完整才按預鎖規則記錄本輪結果。FIT 結果不是獨立複驗，不開封留出集。未經使用者恢復，不執行[後續設計](designs/l2-86-separate.md)。
