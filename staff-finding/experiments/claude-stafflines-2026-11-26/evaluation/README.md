# Claude 譜線辨識評估 · 2026-11-26

Claude（Opus 5.5 Extra）對六張未經 Paco 分層的原始掃描追蹤譜線。本次用固定的六份預測 JSON，對照 DDMAL 的 August 2026 人工框。模型名稱沿用實驗當事人在 [Mothra #278 的紀錄](https://github.com/DDMAL/mothra/issues/278#issuecomment-7206445271)。

[開啟可縮放疊圖](staffline-review.html)。紫紅框是人工標註，虛線框表示沒有配對到的標註。可用 **Shade box interiors** 開關框內的底色。綠線和紅線分別是配對成功、未配對的 Claude 預測。切換 **Strict** 或 **10 px minimum spacing** 時，顏色和分數同步。勾選 **Use Claude’s visible/inferred colors** 可改看 Claude 原本的藍色（可見）與綠色（推估）線段。 分數下方列出 Hanwen 在 #278 的單頁範例，並標明輸入來源和由報告數字回推的 F1。31 頁 Paco 的合計結果可展開查看。

## 六頁分數

| 設定 | 配對成功 | 未配對預測 | 未配對人工框 | Precision | Recall | Line F1 | 逐頁平均 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 嚴格版 | 201 | 170 | 171 | 0.542 | 0.540 | 0.541 | 0.742 |
| 10 px 線距下限 | 341 | 30 | 31 | 0.919 | 0.917 | 0.918 | 0.925 |

兩種設定都計入 371 條預測、372 個人工框。合計分數先把六頁的配對數相加，再計算 precision、recall 和 F1。

| 頁面 | 人工框 | 預測線 | 嚴格版配對 | 嚴格版 F1 | 加下限配對 | 加下限 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bodleian, MS. Clarke 29 55v | 20 | 20 | 20 | 1.000 | 20 | 1.000 |
| Bodleian, MS. Clarke 29 56r | 16 | 12 | 12 | 0.857 | 12 | 0.857 |
| Fribourg, Ms. 2 108v | 47 | 48 | 46 | 0.968 | 46 | 0.968 |
| Riesencodex, Hs. 2 466r | 157 | 159 | 54 | 0.342 | 152 | 0.962 |
| Paris, Ms-608 1v | 44 | 44 | 44 | 1.000 | 44 | 1.000 |
| Paris, Ms-608 15v | 88 | 88 | 25 | 0.284 | 67 | 0.761 |

兩種設定相差的 140 個配對，都出在 466r（+98）和 15v（+42）。程式從整頁找 y 座標最接近的人工框來估線距，因此兩欄中高度相近的框會把估計線距壓到幾個像素。水平重疊規則仍會阻止跨欄配對。加入 10 px 線距下限，讓實際垂直配對容差至少有 3 px。

## 同六頁原始掃描比較

以 Hanwen 的 [heuristic 程式版本 7e84fa1](https://github.com/DDMAL/mothra/tree/7e84fa1b22f29e70452ebac2513402e8ed042e8a/staff-finding/confetti) 和偵測預設值，在同六張原圖上補跑，再用同一份標註、同一支評分程式計算兩種容差。Hanwen 的方法讀整張原圖，Claude 按指定頁面追蹤，執行紀錄也包含逐頁調參和人工檢查。

| 方法 | 預測線 | 嚴格版配對 | 嚴格版 F1 | 加下限配對 | 加下限 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude | 371 | 201 | 0.541 | 341 | 0.918 |
| Hanwen 預設值補跑 | 3054 | 139 | 0.081 | 247 | 0.144 |

| 頁面 | Claude 嚴格版 | Hanwen 補跑嚴格版 | Claude 加下限 | Hanwen 補跑加下限 |
| --- | ---: | ---: | ---: | ---: |
| Clarke 29 55v | 1.000 | 0.045 | 1.000 | 0.045 |
| Clarke 29 56r | 0.857 | 0.028 | 0.857 | 0.028 |
| Fribourg 108v | 0.968 | 0.048 | 0.968 | 0.048 |
| Riesencodex 466r | 0.342 | 0.104 | 0.962 | 0.271 |
| Ms-608 1v | 1.000 | 0.236 | 1.000 | 0.236 |
| Ms-608 15v | 0.284 | 0.103 | 0.761 | 0.325 |

補跑在片段分類和接線時預先排除幾何上不可能通過原規則的候選片段，保留判斷公式與合併順序。108v 另用原始程式完成，兩次的片段和預測 JSON 逐位元一致。兩邊分數均計入全部預測線。[加速 patch](hanwen-originals/acceleration.patch) 可套用在該 commit 的 `staff-finding/confetti`。該資料夾中的 `run_pipeline.py` 以六張原始 JPG 為輸入，使用 `--staff-args=--no-overlay` 省略第一階段診斷圖。

[補跑的預測 JSON](hanwen-originals/predictions/) · [嚴格版計分 JSON](hanwen-originals/strict.json) · [加下限計分 JSON](hanwen-originals/spacing-floor.json)

## 和 Hanwen 報告的結果比較

| 方法 | 輸入與頁數 | 嚴格版 Line F1 | 加 10 px 線距下限 |
| --- | --- | ---: | ---: |
| Claude | 6 頁原始掃描 | 0.541 | 0.918 |
| Hanwen 原始 heuristic | 31 頁 Paco 譜線圖 | 0.602 | 0.702 |
| Hanwen heuristic，bridge 30 px | 31 頁 Paco 譜線圖 | 0.673 | 0.815 |
| Hanwen heuristic，先接虛線 | 31 頁 Paco 譜線圖 | 0.693 | 0.824 |

Hanwen 另有用同一張原始掃描測 Clarke 29 55v，報告的 F1 為 **0.06**（689 條預測）。Claude 同頁兩種設定都是 **1.000**（20 條預測全數配對）。Hanwen 的該筆紀錄未詳述參數和容差設定。31 頁合計的頁面組合與輸入種類皆不同，適合作為組內參照。[Hanwen 在 #278 的報告](https://github.com/DDMAL/mothra/issues/278#issuecomment-7181072176)

## 資料與重跑

- 人工框來自 [Hugging Face August 2026 標註](https://huggingface.co/datasets/DDMAL-lab/mothra-stafflines-groundtruth/tree/main/More%20more%20more%20stafflines%20ground%20truth%20%28August%202026%29)。每頁的原始 ZIP 有 JSON 和 YOLO TXT，評分讀取 `ground truth/<頁名>.txt`。疊圖將相同的框換成原圖像素。
- 計分用 [Hanwen 原始程式，commit 7e84fa1](https://github.com/DDMAL/mothra/blob/7e84fa1b22f29e70452ebac2513402e8ed042e8a/staff-finding/confetti/eval/score_confetti.py)，Git blob `931e4f71e27acc2ebd78c7665c6aae084cb27c79`。兩次都用 `TOL=0.3`、`DEDUP=0`，`MIN_SP` 分別是 0 和 10。配對用預測點的平均 y、人工框的中心 y 和至少 30% 的水平重疊（以較短者為分母）。Line F1 衡量整條預測有無配到人工框，線條局部貼合程度可用疊圖檢查。
- [嚴格版逐頁 JSON](strict.json) · [10 px 線距下限逐頁 JSON](spacing-floor.json) · [疊圖資料](review-data.js)。疊圖只用已保存的座標與配對，六張掃描從上一層的 `input` 讀取。
- 在此資料夾用含 NumPy 的 Python 執行 `python3 build_review.py`，即可重跑並更新分數與疊圖資料。留存的 Claude 預測保存在上一層的 `output`。
