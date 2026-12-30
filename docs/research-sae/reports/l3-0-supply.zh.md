# L3 資料供應預查：把可訓練、可檢索和可獨立驗收分開

[系列門檻](designs/l2-series.md) · [同庫診斷](designs/l3-0-joint.md) ·
[公開來源檔案清單](l3-0-inputs.json)

2026-12-28。這是目錄與文獻預查，不是新資料實驗。沒有下載下列訓練或
測試檔，也沒有重開任何封存資料。檔名與元資料吻合，不代表已核讀內容、
授權、模型曝光或訓練資格。

## 舊資料留下什麼

- [L1.136](l1-136-decisions.zh.md) 的商品對反轉與一般偏好可能方向不同。
  [L2.37](l2-37a-supply.zh.md) 首批 256 題只有 148 題具嚴格偏好，不能
  重抽補門檻。[L2.2d](l2-2d-dense.zh.md) 仍是清單內對照。WANDS、
  先前保留商品面板、Hindi 均保持封存。已暴露的 ESCI 不能冒充新商品族。
- [ANTIQUE](l2-64a-judgments.zh.md) 有 403,666 筆背景，但已判比較只有
  同討論串。[多問法](l2-51-supply.zh.md) 的 853 個關聯組有 755 個來自
  FEVER。擴大樣本量前須報導有效組數、最大組與來源集中度。
- [孟加拉語](l2-66a-bn.zh.md) 的 531 題只供已鎖定機制診斷；保留區不動。
  不按本輪贏家重排主對照，也不把其他語言自動當成獨立領域。

## 新來源與淘汰理由

1. [MIRACL 官方名冊](https://github.com/project-miracl/miracl) 的泰語 TRAIN
   有 2,972 題、21,293 筆判斷、共用背景 542,166 段；Telugu 則為
   3,452 題、18,608 筆判斷、518,079 段。有正負判斷不代表每題都有雙向
   標註。兩者都是百科檢索，同域跨語，不是兩份獨立跨域複驗。
   依 L2.66 相同公開版本，僅查 TRAIN 檔案 HEAD 和共用 corpus 目錄。
   [泰語](https://huggingface.co/datasets/miracl/miracl-corpus/tree/d921ec7e349ce0d28daf30b2da9da5ee698bef0d/miracl-corpus-v1.0-th)
   和 [Telugu](https://huggingface.co/datasets/miracl/miracl-corpus/tree/d921ec7e349ce0d28daf30b2da9da5ee698bef0d/miracl-corpus-v1.0-te)
   均有兩片。不能直接套用孟加拉語單檔程式。先查兩片長度與 LFS SHA，
   合併時逐 ID 查唯一性，檢查文章與近重複隔離，不抽新題補缺。
2. [T²Ranking](https://arxiv.org/pdf/2304.03679) 表 3 及資料建構章節列出
   258,042 道訓練問題，總庫 2,303,643 段。值得作為監督擴量來源；
   但抽樣時已使用交叉編碼器篩候選，平均每訓練題只有 6.25 個已判段落。
   先確認 [公開版本](https://github.com/THUIR/T2Ranking)、可取得的欄位、
   可用條件及訓練分割；不能把未判項直接判負，不能把全庫大小當監督量。
3. [TREC Product Search](https://trec-product-search.github.io/previous)
   提供 1,661,907 件英文商品的全庫對照機會，訓練評級來自 ESCI；
   [2024 NIST 評級](https://trec.nist.gov/data/product2024.html)
   與 [2025 搜尋任務](https://trec-product-search.github.io/search)
   要區分。後者評查詢改寫且有多個改寫版本的設定，不能當作同一模型的
   直接單次召回成績。真實全庫不等於獨立商品族；需先檢查 SKU、父商品、
   標題和歷史 TRAIN 重合。2023 和 2024 不能因年份不同直接算兩次複驗。
   官方測試題及 qrels 此階段都不下載。
4. [JDsearch 表列資料結構](https://arxiv.org/pdf/2305.14810) 將問題與
   商品名稱轉成匿名 term ID，主要提供互動資料。無法原樣餵給文字教師，
   點擊也不是人評；不作首輪供應。

## 下一個資料決策

優先評估泰語 TRAIN 的雙向偏好密度和文章分組，另查 T²Ranking 的可用
訓練規模，不把同語料的另一語種當新領域。商品評估優先查 TREC 英文
目錄能否隔離舊商品族，否則需要另一個獲授權的獨立目錄與盲評。
只以身份、可用條件、組數、標註品質與功效決定是否取得資料，不用模型
分數挑資料。新來源都必須先核查教師及底座訓練暴露；未找到明文記錄
不能當作未暴露證明。確認集與第二份複驗在任何選型前分開鎖定。
