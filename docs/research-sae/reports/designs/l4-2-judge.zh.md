# L4.2d：同題同立場，離線裁判是否真的讀懂論點？

2026-12-30 UTC，[編碼規則](l4-2-binding.zh.md) 後、fit 排名及教師評分前。
不新增學生。沿用 [L4.0b](l4-0-judge.zh.md) 審核過的
[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
e61197ed、BF16、最後 yes 減 no，按[原論文](https://arxiv.org/abs/2506.05176)
的任務指令格式。本任務固定「Given a key point, retrieve arguments
that express the same key point, not merely the same stance on the topic」，
只看 key point 及 argument。沒有聯網、下載或輸出原文。先過契約再執行。
限定 GPU0 一次，估 3–7 分鐘，硬限 1200 秒，含失敗記帳。

[NG70](../ng0001-ng0099/ng0070-supervision-provenance-review.zh.md)
重視人評。[L1.8](../l1-8-signals.zh.md) 有額外資訊不等於可移植，
[L2.87](../l2-87-link.zh.md) 邊界抽樣不能證明質量，
[L3.20](../l3-20-binding.zh.md) 不能漏了冒入對手。
137 題、3,741 份文件，僅 fit。每題先取所有明判高低，加和 L4.0b 相同
F 名次邊界、純兩路分歧及雜湊背景（ID 改為 fit 順序）。所有臂相同。
未判不進偏好，不把考察池當全庫。教師三個輸入是真實、空字串、**同一
議題同立場**按固定題序輪轉到下一不同論點（若無，保留原題為平手並計數）。

主比較是每題全部異級人評對（同分按 ID）真實教師減 F 的淨勝率，等題、
按議題整組重抽 10,000 次、種子 42002、95% 百分位區間，另列修對、弄錯、
未改。真實減空白及減換題亦相同。三者下界均 >0 才准作額外偏好來源。
若要教辨別反向意圖，另須真實比 F 的反轉雙勝率更高（同議題題對等權，
四項皆明判）；不以此改選主比較。若無增益停止教師，不調指令或大小。
若通過只證明有候選訊號，不能替代人評或直接模仿整個教師排序。
