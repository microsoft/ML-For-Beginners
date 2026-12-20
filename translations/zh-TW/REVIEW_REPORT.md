# 儲存庫健康狀況檢視

檢視日期： **2026 年 12 月 9 日**. 原始基準： `7b31226f1764ee012cdfccd352ddad8de8dc23d9`。後續修正與候選版本驗證使用下文所述、個別識別的分支；這份檢視 <strong>並非</strong> 對所有教學內容完成修正後所做的單一、完整認證。

本次檢視依循 `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`，以及 `TROUBLESHOOTING.md`。Sparse checkout 未包含產生的 `translations/` 和 `translated_images/`。修正僅針對英文來源；產生的課程翻譯必須透過 Co-op Translator 重新同步。原有作者、致謝、授權資訊與學習者練習佔位內容均予以保留。

## 1. 執行摘要

**整體健康狀況：5/10，暫定.** 這是維護者的判斷，並非統計品質分數。執行、技術正確性、連結、安全性驗證與維護自動化各得 1/2：已驗證有實質改善，但這些領域都尚未完全排除問題。此分數不應解讀為核准發布。

初始執行紀錄包含 **51 個筆記本：20 個通過、22 個失敗，另有 9 個因無法使用 R 而受阻**. 42 個 Python 筆記本中，初次有 20 個成功完成；空白練習也計入這些原始統計。之後的定向重跑驗證了修復後的解答、還原的入門範本結構、實際的 Flask 預測、ONNX 推論、測驗應用程式，以及 Docsify 導覽。空白入門範本通過只能算是剖析器/執行冒煙測試，不能視為完成了該課程。

已開啟 9 個聚焦修正的 PR。GitHub 隨後回報這 9 個 PR 均已合併；這些合併是在本次工作階段的合併命令之外完成的。所有 25 個先前已開啟的 PR 均已接受帶有 head 保護的審查；其中兩項執行期審查在長時間執行完成後更新。原有的 7 個議題仍保持開啟，處置方式與擬定留言如下。

### 尚待處理的十大風險與決策

1. **評估資料洩漏:** 原始來源在訓練/測試集切分之前就對分類資料進行重抽樣。 #1069 是實質修正；與 #1070 合併進行的 Python 驗證已通過，但仍需要維護者審查。
2. **跨語言認證不完整:** 9 個 R 筆記本與 9 個 Rmd 來源未執行/或轉譯。無法根據 Python 執行結果認證 R 套件相容性與由 R 產生的 HTML。
3. **舊版強化學習 API:** #1087 的 Gymnasium 解決方案可執行，但遷移仍是既有功能 PR，尚待審查。某次隨機執行的平均獎勵為 190.17；這不能證明已解決 CartPole-v1。
4. **尚未解決的安全性待辦事項:** 基準版本含有 26 個 Dependabot 警示與 60 個程式碼掃描警示。特定環境的本機乾淨稽核無法關閉這些警示，也無法證明整個儲存庫安全無虞。
5. **產生的 R HTML:** 57 個程式碼掃描警示與產生的 R HTML/廠商內容有關。請使用受支援的 R 工具鏈重新產生並再次掃描；不要手動編輯打包的/縮小版函式庫。
6. **外部資料前置條件:** 飯店評論解決方案需要另外取得 Kaggle 資料集及衍生檔案。沒有規避任何驗證、授權或資料集下載的前置條件。
7. **ARIMA 語意:** 每小時/張量相容性已修復，但 README 的預測期/座標軸修正，在 #1072 中仍是另一項審查決策。請勿合併額外目標表格，除非 #1065.
8. **待處理的連結債務:** 29 個不重複的外部目標最初回傳 404/或 410，另有 32 個無法驗證。已替換 11 個已停用的 R 測驗端點，但未在單一最終合併版本上重新執行完整連結掃描。
9. **自動化閘道不完整:** 目前的建置工作流程並未在每個 PR 上認證所有 Python/與 R 解決方案、資料集前置條件及連結。儲存庫的自動合併功能已停用；此設定未被規避。
10. **發布來源資訊仍使用範本產物:** SLSA 輸出連線已修復，但工作流程仍會建立佔位產物。維護者必須選擇實際發布主體，或停用未使用的範本。

### 環境與涵蓋範圍

| 領域 | 測量結果 |
|---|---|
| Python | 隔離的 Python 3.11.14 環境；在可丟棄的副本中執行來源 |
| 核心測試堆疊 | NumPy 2.4.6、pandas 3.1.2、scikit-learn 1.9.1、seaborn 0.13.2、statsmodels 0.15.0 |
| 其他測試執行環境 | Flask 3.1.3、Werkzeug 3.1.9、TextBlob 0.20.1、NLTK 3.10.4、PyTorch 2.15.0、ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / 容器 | `Rscript` 無法使用；Docker 的 Linux 引擎不可用。未宣稱已建置 R 4.x 或 devcontainer |
| 測驗完整性 | 52 個英文測驗 ID、156 道題目，每題恰有一個答案鍵 |
| 連結清單 | 擷取出 1,409 個連結項目；570 個不重複的外部 URL：509 個成功、29 個 HTTP 404/410、32 個受阻/個未驗證項目；4 個確實不存在的內部目標 |
| Docsify | 已轉譯 Version 4.13.1；根目錄側邊欄有 19 個連結；regression-tools 課程導覽成功轉譯，含 15 個側邊欄連結與測驗 ID 9/10 |
| 內容審查 | 針對失敗、API、評估順序、預測語意與測驗進行定向技術審查；並非對每項文字陳述、圖表或作者署名進行詳盡的獨立驗證 |

相依性/匯入清單包含 Python 輔助程式與筆記本儲存格、Python requirements 清單、兩份 npm 清單/鎖定檔與 R 函式庫宣告。下文的數量與已棄用 API 統計較為可靠，不應假設每個已宣告的相依性都個別固定版本或經過測試。

## 2. 逐課程結果

此表區分已執行的解決方案與包含練習的入門範本。 **R 受阻** 表示 R 筆記本與對應的 Rmd 均未通過認證。 **N/A** 表示該課程沒有對應的筆記本，不代表其文字內容已獨立認證。

失效連結欄統計該課程樹中，原始快照裡回傳 404/或 410 的不重複外部目標。零不代表沒有受阻請求、軟性 404 內容、通用測驗首頁連結或缺漏的內部目標。所有 26 組經評估的英文課程 README 測驗配對都已修復，並對照下列項目中的即時標題進行檢查： #1097.

| 課程 | 執行結果 (Python/R) | 正確性問題 / 限制 | 過時 API | 失效連結，基準版本 | 處置 |
|---|---|---|---|---:|---|
| 1. 機器學習簡介 | N/A / N/A | 三個測驗概念需要更精確的措辭；未宣稱所有機器學習都在模擬大腦 | 定向文字審查未發現已確認的問題 | 0 | #1104 修改了四段英文測驗文字 |
| 2. 機器學習歷史 | N/A / N/A | 未確認定向技術缺陷；未全面重新查證歷史陳述來源 | N/A | 0 | 已修復測驗連結；後續仍需進行內容審查 |
| 3. 公平性 | N/A / N/A | 已獨立確認替代的負責任 AI 資源連結有效 | 已停用的資源目的地 | 0 | #1046 已審查；依儲存庫政策拒絕自動合併 |
| 4. 機器學習技巧 | N/A / N/A | 未確認定向缺陷；並非完整的正確性認證 | N/A | 0 | 已修復測驗連結 |
| 5. 迴歸工具 | 解決方案通過；還原後的入門範本冒煙測試也通過 / R 受阻 | 空白入門範本必須維持為練習，不可複製解決方案內容 | 沒有會阻礙 Python 解決方案的問題 | 1 | #1096 已合併；仍需驗證 R |
| 6. 迴歸資料 | Python 入門範本/解決方案通過 / R 受阻 | 未確認新的執行缺陷 | 未發現會阻礙執行的 Python API | 0 | 保留解決方案輸出與初學者練習之間的區別 |
| 7. 線性 / 多項式迴歸 | Python 通過 / R 受阻 | 建議的替代內容位於 #1057 指向對數轉換段落 | 資源連結，而非模型 API | 3 | 已張貼內嵌多項式錨點建議； #1048 涵蓋多個 R 連結/圖片 |
| 8. 邏輯迴歸 | Python 通過 / R 受阻 | 未確認新的執行缺陷 | 已移除的 pandas 文件目標需要適當對應的替代項目 | 1 | 保留模型語意；完成 R/連結驗證 |
| 9. UFO 網頁應用程式 | 解決方案通過；入門範本冒煙測試通過 / N/A | 實際預測/修正驗證/後的特徵順序測試通過；不代表正確性聲明 | 未修改的訓練筆記本仍有警告 | 0 | #1096 與 #1100 已合併 |
| 10. 分類簡介 | 解決方案通過；也使用候選修正重新執行 / R 受阻 | SMOTE 必須在切分原始資料之後執行；必須重新產生舊的平衡 CSV | 這是評估順序修正，不只是語法修正 | 2 | #1069 已審查；合併後的 Python 解決方案執行 4 次均通過 |
| 11. 第一組分類器 | 基準版本失敗；候選解決方案通過 / R 受阻 | 移除已棄用參數，同時保留明確的 OvR 意圖 | 已移除 `multi_class` | 3 | #1070 + #1069 合併執行通過；並非獨立 PR 頭端 CI |
| 12. 更多分類器 | 解決方案通過；候選版本重新執行也通過 / R 受阻 | 沿用分類資料的/評估順序問題 | 未確認其他會造成阻礙的 API 問題 | 2 | #1069；仍需驗證 R 與來源連結 |
| 13. 應用分類 | 解決方案通過；原生與瀏覽器 ONNX 推論均通過 / N/A | 同樣有資料洩漏疑慮；推論冒煙測試不等同正確性驗證 | 既有的瀏覽器 CDN 執行環境也成功載入模型 | 0 | #1069 已審查；醬油向量在 `japanese` 兩種執行環境中都產生相同結果 |
| 14. 視覺化叢集 | 基準版本失敗；修復後的完整解決方案通過 / R 受阻 | 將相關性計算限制在數值特徵 | `corr` 混合型別；seaborn `FacetGrid(size=...)` | 3 | #1098 已合併；數值/圖表不變量檢查通過 |
| 15. K-means | 基準版本失敗；修復後的完整解決方案通過 / R 受阻 | 測試者筆記本錯誤地將連續目標分類；未刻意重新設計 | 位置式 seaborn `lineplot`；文字儲存格被標記為 Python | 2 | #1098 已合併；肘部法/叢集檢查通過；測試者部分仍需建模決策 |
| 16. NLP 簡介 | N/A / N/A | 除了 Python 套件，也必須安裝 NLTK 資源 | 語料庫/資源前置條件 | 0 | 不要把安裝套件視為已安裝語料庫 |
| 17. NLP 任務 | N/A / N/A | 未針對僅含文字的範例提出執行方面的聲明 | 已停用的外部語料庫/資源目標 | 1 | 整理資源替代項目 |
| 18. 翻譯 / 情感分析 | 基準版本缺少本機文字；具備前置條件後，六個解決方案儲存格均通過 / N/A | 公版書籍 + `punkt_tab` 為必要條件；替代翻譯服務遭遇速率限制 | 已移除 `TextBlob.translate()` 於文字內容中 | 0 | #1071/#1062 已審查；相依性核准尚未私下解決 |
| 19. 飯店評論 1 | 入門範本冒煙測試通過；解決方案因前置條件而受阻 / N/A | 需要 Kaggle 資料集；完整解決方案尚未認證 | 除了資料受阻外，未對 API 作出結論 | 0 | #1096 已合併；取得合規許可的資料集後重新執行 |
| 20. 飯店評論 2 | 入門範本冒煙測試通過；三個解決方案因前置條件而受阻 / N/A | 來源/需要篩選後的飯店資料；輸出正確性未驗證 | 除了資料受阻外，未對 API 作出結論 | 0 | #1096 已合併；在合規準備資料後執行所有階段 |
| 21. 時間序列簡介 | 基準版本失敗；修復後的完整解決方案通過，耗時 46.25 秒 / N/A | 已驗證完整保留精確的 26,304 列輸入資料 | 大寫的每小時頻率 | 0 | #1101 已合併；涵蓋所有輔助程式副本 |
| 22. ARIMA | 基準版本失敗；完整相容性解決方案通過，耗時 581.67 秒 / N/A | 預測期/文字說明/座標軸問題仍是另一項待處理事項；回報的 MAPE 僅適用於該次執行 | `H` 頻率、已移除 `as_matrix` | 0 | #1101 已合併； #1072 已審查， #1065 提出修改要求 |
| 23. SVR | 基準版本失敗；解決方案通過，耗時 45.81 秒 / N/A | 工作筆記本刻意停在 `x_train, y_train = None`；這不是已完成解決方案的缺陷 | 已移除 `as_matrix`、每小時預設值 | 0 | #1101 已合併；特徵名稱警告仍存在 |
| 24. Q-learning | 基準版本失敗；兩個候選解決方案均通過 / N/A | 主要部分 78.5 秒、作業部分 156.9 秒；隨機執行時間與輸出不具決定性保證 | 已移除 `np.float`；README 縮排 | 0 | #1088 已根據最終完整執行證據審查 |
| 25. Gym | 基準版本失敗；完整候選解決方案通過，耗時 1,207.9 秒 / N/A | 訓練 100,000 個回合；評估平均獎勵 190.17/100 個回合，不代表已解決任務 | Gym 遷移至 Gymnasium；reset/step/render API | 1 | #1087 已審查；整合 #1082；尚未檢查桌面 UI |
| 26. 真實世界應用 | N/A / N/A | 未確認定向技術缺陷 | 已停用的部署/分割資源 | 2 | 已修復測驗連結；仍需整理資源 |
| 額外的除錯後記 | N/A / N/A | 未定義英文測驗配對；不要憑空建立或重用無關的評量 ID | N/A | 0 | 課程負責人必須決定此內容是受評量課程，還是不受評量的後記 |
| 補充資料：PyTorch 基礎 | 完整筆記本通過，耗時 18.6 秒 / 否/是 | 執行成功不代表完整的教學/內容認證 | 在測試的 PyTorch 中沒有阻斷性 API | 請參閱根目錄清單 | 與 26 項傳統機器學習評量分開保留 |

全部 27 個課程/課後補充 README 檔案都有作業/挑戰/審查或知識檢核標記。此結構檢查無法證明各練習的品質或完整性。根目錄導覽列出 25 個編號課程和兩篇課後補充文章，而儲存庫則描述有 26 項評量課程；請釐清此呈現方式，不要變更作者署名或憑空新增評量。

### 應用程式檢查

Flask 修復包含十項重點測試，會在暫存資料樹中使用從實際解答筆記本訓練的模型。測試涵蓋有效的/重新排序的/小數特徵、精確基數、缺少/多餘/重複/非數值/非有限/超出範圍的輸入、包含邊界值、從其他工作目錄尋找模型、缺少模型時的指引，以及非偵錯模式下直接啟動。舊的追蹤中 pickle 檔並未被取代，也未被宣稱為可攜式模型。

已套用的分類 ONNX 模型在 ONNX Runtime 1.32.0 中成功載入，並對形狀為 `thai` 的 float32 零向量測試輸入 `(1, 380)`。實際的瀏覽器應用程式也成功載入其 CDN 執行階段/模型：選取醬油後得到 `japanese`，與將特徵 327 設為 1 的原生推論結果相符。未選取項目時顯示預期的驗證訊息，且未擷取到推論錯誤。這些是載入、/輸入/輸出與 UI 冒煙測試，並非準確度或所有輸入組合的驗證。

## 3. 議題分類

已擷取全部七個開啟中的議題，並取得 `gh issue list --state open --limit 500` 及結構化欄位。以相關的原始基準來看，七個議題都有效；沒有任何議題被悄悄以過時為由關閉，也沒有僅因存在候選 PR 就標記為已修正。

以下留言都是草稿，並未張貼為議題留言。標籤是建議，不代表已套用標籤。這些公開議題留言不應包含任何弱點資訊。

| # | 標題 | 類別 | 重現 / 狀態 | 建議動作 |
|---|---|---|---|---|
| #1084 | 作業資料集連結失效 (Poetic license / Emily Dickinson) | 連結失效 / 資料前置條件 | 有效；PoetryDB 替代端點回傳 446 筆詩作紀錄，且本機情緒分析冒煙測試通過 | 連結 #1085；維護者審查，合併後再關閉/已確認 |
| #1081 | 8-強化學習/2-Gym 已過時 | 錯誤 / 相依性 | 有效的舊版 API 失敗； #1087 候選版本可完整執行 | 整併 #1087/#1082；不要自動合併遷移變更 |
| #1063 | 7-時間序列/2-ARIMA 錯誤 | 內容 / 預測正確性 | 有效的預測期/繪圖問題，與已修復的 pandas 相容性無關 | 審查 #1072；優先於 #1065；直到確認語意修正無誤前都保持開啟 |
| #1061 | 找不到 translate 函式（textblob） | 錯誤 / 已移除的 API | 使用目前版本的 TextBlob 時有效；提議的替代方案遭遇速率限制 | 整併 #1071/#1062；相依性決策仍屬內部事項 |
| #1059 | multi_class 教學中使用的項目已於 sklearn 1.5 棄用 | 錯誤 / 已移除的 API | 目前的解答失敗；明確使用 OvR 的候選版本通過 | 審查 #1070 與 #1069；優先於 #1060 |
| #1056 | 多項式迴歸範例連結已過時 | 連結失效 | 有效；提議的新頁面可解決問題，但其子章節有誤 | 套用 #1057 上的行內建議；適合作為小型文件任務，已有進行中的 PR |
| #1055 | SMOTE 在 train_test_split 會污染評估結果 | 內容 / 評估正確性 | 有效；合成樣本不可納入測試分布 | 審查 #1069，重新產生資料並審查指標；不適合作為 good-first-issue 的建模變更 |

**給 #1084:** 「感謝回報此問題。作業中的語料庫連結需要替換。我檢查了 #1085 中提議的 PoetryDB 端點：JSON 提供標題和詩句，而且儲存後的/TextBlob 情緒分析範例可以執行。請審查這項範圍明確的替換；在作業更新合併並確認之前，此議題應保持開啟。」

**給 #1081:** 「已使用目前的相依性確認。完整的 #1087 解答現在可搭配 Gymnasium 執行，包括 100,000 次訓練回合，以及在無頭環境中輸出 GIF。這只能驗證執行狀況，不能代表已解決任務或桌面呈現正常。請整併重疊的 #1082 變更，並在遷移經過審查且合併後再關閉此議題。」

**給 #1063:** 「已確認。 #1101 中的相容性修復本身並未解決 README 中預測目標與繪圖語意的問題。 #1072 處理了這些疑慮； #1065 則為三步預測期新增額外目標。請驗證預測期 1 和 3，並確保 README 與解答一致，再關閉此議題。」

**給 #1061:** 「已確認：目前的 TextBlob 已不再提供 translate(). #1071 提供另一個翻譯相依套件，而 #1062 使舊呼叫無法執行。審查期間，對即時替代服務的請求遭到速率限制，因此不能說已完整確認。請在關閉此議題前，決定一個受支援的選用服務方案。」

**給 #1059:** 「已在目前的 scikit-learn 環境中確認。套用 #1070 以及 #1069 中獨立的評估順序修正後，四個 Python 分類解答都能執行。這是合併修補程式的證據，並非各 PR 分支個別執行 CI 的結果。請審查明確使用 OneVsRestClassifier 的變更，而不要保留已過時的主要呼叫。」

**給 #1056:** 「已確認。 #1057 中提議的替代頁面確實存在，但其片段指向的是對數轉換，而非多項式範例。行內建議現已指向有效的 polynomial-regression-examples 區段。請套用這項範圍明確的修正，並讓產生的翻譯重新與英文同步。」

**給 #1055:** 「已確認。重採樣後才進行切分會損害評估分布。 #1069 將重採樣移至訓練資料；搭配 #1070 後，四個 Python 解答筆記本都能執行。請重新產生原始未平衡的清理後 CSV，不要重複使用先前已平衡的產物，並在關閉此議題前審查最終評估指標。」

## 4. Pull request 審查

原始清單使用 `gh pr list --state open --limit 200`。已依範圍、分支版本、檢查、CLA、衝突、合併狀態、產生的翻譯與時間逐一審查現有的 25 個 PR。只有在確認 PR 於檢視的分支版本仍保持開啟後才張貼審查；錯誤的多項式錨點則實際收到 GitHub 行內建議。/。審查只會在確認 PR 於檢視的分支版本仍保持開啟後張貼；錯誤的多項式錨點則實際收到 GitHub 行內建議。

下表的 CI 欄列出 GitHub 在擷取快照中回報的檢查。CLA 或 CodeQL 檢查通過不代表筆記本已執行。原始合併中繼資料顯示可合併，但仍受「需要審查」狀態阻擋；後續的清單回應有時會回傳/，這並不能證明衝突或審查門檻已消失。 `UNKNOWN`，這並不能證明衝突或審查門檻已消失。

年齡和未活動天數是截至 2026 年 12 月 9 日的 UTC 日曆日差，使用審查張貼前擷取的建立/及更新時間計算。這不是經過時數的測量，也不是自動關閉其他有效修正的理由。

<!-- PR_TABLE -->

| # | 標題 | 年齡 / 未活動天數 | CI 快照 | 風險 | 決策 / 實際審查 |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 修正 1-QLearning 中已移除的 np.float 和縮排錯誤 | 8 / 8 | 授權/CLA：成功 | 課程功能變更 | 候選版本完整通過；人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 將 2-Gym 課程從舊版 Gym 遷移至 Gymnasium | 8 / 8 | 授權/CLA：成功 | 功能遷移；學習結果具非決定性 | 候選版本完整通過；整併 #1082；人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] 修正 pandas 3 的每小時資料載入 | 8 / 8 | 授權/CLA：成功 | 相容性涵蓋不完整 | 建議關閉；已由合併的 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | 為 NLP 情緒分析作業恢復可下載的詩歌語料庫 | 13 / 13 | 授權/CLA：成功 | 小型資料資源文件變更 | 端點/已檢查本機情緒分析；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] 更新分群 README 程式碼 | 19 / 19 | 授權/CLA：成功 | 工作流程範圍混雜；筆記本無效 | 要求變更；拆分/移除已被取代的變更； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | 將 Gym 範例遷移至 Gymnasium | 31 / 18 | 授權/CLA：排隊中 | 重疊的功能遷移 | 與 #1087 整併；未執行不同的分支版本； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | 維護作業(國際化)：將翻譯與最新來源變更同步 | 33 / 32 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；授權/CLA：排隊中；CodeQL：成功 | 產生的翻譯；不在編輯範圍內 | 由翻譯維護者審查；不自動合併； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] 修正 ARIMA 預測目標與繪圖座標軸 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 預測正確性 | 建議的預測期/繪圖驗證；人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] 替換已移除的 TextBlob 翻譯 API | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 新服務/相依套件；執行階段速率限制 | 已提出建議變更；等待內部相依性決策； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] 替換已棄用的 LogisticRegression multi_class 參數 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 已移除的 API；保留 OvR 語意 | 合併後的 Python 執行通過；人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] 僅在切分訓練與測試資料後套用 SMOTE | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 評估資料洩漏 / 指標 | 合併後的 Python 執行通過；人工/審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | 修正 ARIMA 課程的輸出表格與繪圖 | 33 / 33 | 授權/CLA：成功 | 第四個目標錯誤 | 要求變更；優先考慮 #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 修正 3-Translation-Sentiment 中的 TextBlob translate 範例 | 35 / 33 | 授權/CLA：成功 | 練習仍無法執行 | 與 #1071; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | 修正： multi_class 參數棄用錯誤 | 38 / 32 | 授權/CLA：成功 | 仍保留已過時的主要呼叫 | 要求變更；優先考慮 #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | 修正失效的多項式迴歸範例連結 (#1056) | 41 / 33 | 授權/CLA：成功 | 指向錯誤的子章節 | 要求變更；已張貼行內替代建議； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | 網頁應用程式 | 57 / 33 | 授權/CLA：排隊中 | 未整合且無關的根目錄專案 | 建議關閉或另提範圍明確的提案； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | 修正空白筆記本，恢復有效的 JSON 結構 (#1010) | 62 / 33 | 授權/CLA：排隊中 | 可運作的解答取代了學習者練習 | 建議關閉；已由 #1096; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] 修正 R 解答筆記本中的圖片路徑與連結失效問題 | 63 / 33 | 授權/CLA：成功 | R 原始碼中的文件連結 | 建議重新變基；無法呈現 R； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | 將 STAT 501 多項式迴歸範例連結指向目前的頁面 | 72 / 33 | 授權/CLA：成功 | 產生的翻譯；錯誤的子章節 | 要求變更；整併英文修正； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] 替換已停用的 Microsoft Responsible AI 連結 | 72 / 26 | 授權/CLA：成功 | 簡單的資源連結變更 | 防護式自動合併遭拒；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | 修正已棄用的 pandas as_matrix 用法 | 88 / 33 | 授權/CLA：成功 | 部分/重複的輔助函式變更 | 建議關閉；已由 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] 在 README 中加入 GitHub Codespaces 快速入門與課程路徑藍圖 | 88 / 33 | 授權/cla: SUCCESS | 大幅新增設定/路線圖 | 建議拆分/需求釐清；負責人審查； [評論](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | 修正(文件)：更新 2-Regression tools notebook 中的文字格式 | 90 / 33 | 授權/cla: QUEUED | 以完整範例取代入門範本 | 建議關閉；已由下列項目取代 #1096; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | 將 as_matrix() 替換為 to_numpy() ，用於陣列 | 121 / 33 | 授權/cla: SUCCESS | 重複的共用輔助函式變更 | 建議關閉；已由下列項目取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | 將 as_matrix() 替換為 to_numpy() 以確保相容性 | 121 / 33 | 授權/cla: SUCCESS | 僅有單一區域輔助函式 | 建議關閉；已由下列項目取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### 合併操作

唯一一次合併嘗試受到保護 `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`，是在確認其範圍有限且已找到替代去處之後才進行。GitHub 拒絕了該操作，因為此儲存庫未啟用自動合併。之後沒有立即合併、改用其他合併 API、強制推送或繞過保護措施。

本次工作階段未自動合併任何主要版本遷移、工作流程變更、產生的翻譯 PR 或實質建模變更。GitHub 後來回報新開啟的修正 PR 已合併；其即時狀態列於下方，但不會將這些外部合併操作歸功於本次審查。

## 5. 安全性調查結果與限制

敏感的掃描器紀錄與適用性研究保存在私人工作階段產物中。沒有在公開 issue 中提交任何漏洞細節。面向 MSRC 的私人分流草稿 <strong>並非</strong> 已提交的安全公告，也未聲稱掃描器發現已驗證為可利用的漏洞。

基準資料有 **26 個未解決的 Dependabot 警示** (3 個重大、8 個高、13 個中、2 個低), **60 個未解決的程式碼掃描警示** (43 個高、17 個中)，且擷取的 API 回應中沒有傳回任何秘密掃描警示紀錄。不同掃描器的數量彼此重疊，不應加總成不同可利用漏洞的數量。秘密掃描回應為空，並不能證明歷史紀錄中不存在秘密。

| 嚴重性 | 範圍 | 發現事項 / 證據狀態 | 修正或後續行動 | PR |
|---|---|---|---|---|
| 重大 / 高 / 中 / 低，掃描器指派 | 相依性警示 | 基準警示共 26 個；尚未確認整個儲存庫是否受影響或已完成修復 | 重新掃描合併後的相依圖；以私人方式分流剩餘的清單專屬警示 | #1102 取代的是測驗相依圖，而非整個儲存庫的所有相依性 |
| 高 / 中，掃描器指派 | 程式碼掃描 | 基準警示共 60 個；其中 57 個與產生的 R HTML 有關/廠商內容 | 使用受支援的 R 工具鏈重新產生並重新掃描；以私人方式評估剩餘的第一方紀錄 | 不會一概駁回警示，也不會手動修補縮小版程式庫 |
| 相依性稽核發現事項，並非漏洞利用聲明 | 測驗 npm 相依圖 | 原始稽核：41 項發現；新的鎖定相依圖：未回報任何項目 | 乾淨安裝、建置、lint、重點測試與完整瀏覽器檢查皆通過 | #1102 |
| 低嚴重性強化 | 現有工作流程權杖範圍 | 鎖定/SLSA 建置未明確設定最低權限範圍 | Issue-lock 工作只允許寫入 issue；建置預設為唯讀；保留現有來源證明範圍 | #1103 |
| 低嚴重性正確性 / 完整性 | 來源證明工作流程輸出 | 雜湊步驟輸出的鍵與工作輸出消費端所用的鍵不同 | 連接輸出的 `digests` 鍵並驗證實際檔案雜湊 | #1103；實際發布項目仍需決策 |
| 強化措施；未確認遠端漏洞利用 | 本機 Flask 教學範例 | 輸入/設定/除錯行為不穩定；僅觀察到載入受信任的本機模型 | 具名且有限的/範圍檢查特徵、明確錯誤、確定性的模型路徑，以及非除錯模式啟動 | #1100 |
| 適用性未確認 | 僅供選用的驗證相依性 | 歷史公告的開放式版本範圍產生了額外標記；未確認較新版本具有惡意 | 移除新增項目，但未隱藏該公告；還原後的環境稽核回報為零；保留私人後續追蹤 | 本次審查未新增該實驗所用的任何新相依性 |
| 未驗證 | 根目錄 PDF 工具 | 透過兩種已設定及直接的登錄庫嘗試執行根目錄 npm audit，皆因「must provide string spec」而失敗 | 修復/分開重現稽核/工具鏈相依圖；不能視為結果乾淨 | 維護者後續處理 |

檢查的五個現有工作流程都已使用以 commit SHA 固定的動作參照。有限的原始碼審查未確認有 `pull_request_target` 使用不受信任事件運算式直接插入 shell 命令的情況。這不代表能全面保證未來工作流程變更或第三方動作內部實作的安全性。

最終的隔離環境 `pip-audit` 回報已知漏洞數為零 <strong>是在移除僅供選用的驗證相依性之後</strong>. 這無法證明先前的執行安全、確認產物來源、稽核所有可能的學員安裝情境，或取代 GitHub 警示分流。在進一步處理不受信任的相依性之前，請重新建立一次性驗證環境。

### 安全性審查摘要格式

以下確認的強化觀察屬於低嚴重性；這不是新近證明可利用的漏洞。僅由掃描器產生的紀錄與此原始碼層級觀察分開列出。

| # | 嚴重性 | 檔案 | 行數 | 弱點 | 信心程度 |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ 低 | `.github/workflows/lock.yml` | 10-11，已修正範圍 | 未明確設定最低權杖範圍；已修正 | 10/設定觀察 10 分 |

維護者在審查期間選擇了「修正所有問題」。上述範圍明確的修正已完成；尚未解決的掃描器適用性、R 重新產生及環境資格確認仍明確列為未完成，而非宣稱已修復的漏洞。

## 6. 已開啟的修正 PR

每項修正都使用獨立分支/主題，並保留儲存庫完整的翻譯 PR 範本及 N/A 情境。位於 `quiz-app/src/assets/translations/en.json` 下的英文測驗原始碼不是產生的根目錄翻譯。未編輯非英文測驗原始碼檔案。

以下狀態是即時快照，不是對未來狀態的承諾。完整證據與剩餘限制列於各 PR 內文；應更新報告，而不是默默將所有後續儲存庫變更視為本次審查的一部分。

<!-- FIX_PR_TABLE -->

| PR | 主題 | 即時狀態 | 驗證 |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | 還原四個有效的空白入門 notebook | 已合併 | 四項 nbformat/連結/nbconvert 冒煙測試 |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 連結 26 組英文 README 測驗配對 | 已合併 | 52 個即時標題/ID；精確的僅限內容允許清單 |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Clustering pandas/seaborn 相容性 | 已合併 | 兩份完整解答及繪圖/叢集不變條件 |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 修正英文 R 原始碼中的舊測驗連結 | 已合併 | 14 個檔案 / 22 處替換；11 個即時端點標題 |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask 預測輸入與本機設定 | 已合併 | 10 項使用實際模型的迴歸測試 |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | 時間序列輔助函式/載入器相容性 | 已合併 | 五個輔助函式、三項重點測試、三份完整解答 |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | 測驗 Vue/執行階段/建置對齊 | 已合併 | 乾淨安裝、稽核、測試/lint/建置與完整 DOM 檢查 |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | 工作流程範圍與來源證明輸出 | 已合併 | 實際的 Bash 雜湊管線與 YAML/固定版本不變條件 |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | 入門英文測驗正確性 | 已合併 | 僅四個字串；測驗完整性/lint/建置 |

關鍵成果檢查：

- 四個零位元組入門檔已轉為有效的空白格式 4 notebook。四者都通過 nbformat 與 nbconvert 冒煙測試；沒有將已完成的解答或外部資料集複製到練習中。
- 所有 52 個經評估的英文 README 測驗端點都回應 HTTP 200 **且包含預期的測驗 H1 標題**, 而非僅回傳 SPA 後援頁面。R 原始碼後續修正了 14 個檔案中的 22 處替換，並檢查全部 11 個不同的端點標題；並未聲稱執行過 R。
- 修復數值相關性、現代 seaborn 與儲存格類型問題後，兩份分群解答都能執行。已檢查 10 個非遞增的 elbow 值，以及三個叢集的完整指派。
- 所有五個時間序列載入器/輔助函式都保留了精確的每小時數值與張量不變條件，包括多個預測期。三份完整解答皆通過；既有的特徵名稱/共變異數/警告篩選限制已記錄於 #1101.
- 最終測驗正式版 DOM 檢查完成了全部 52 個英文測驗、156 次正確答案點擊、52 次錯誤答案回饋檢查、七種語系各一個測驗、路由重設、直接初始化法文語系、繼承鍵語系後援及未知路由渲染。子目錄部署也正確地以路由器/資產基底呈現法文內容。
- 之後對測驗正確性的四字串修正通過完整性測試、lint 與建置。不得將先前的 52 項測驗瀏覽器檢查誤稱為在後續文字修訂後執行。

## 7. 維護者決策與後續處理

本次審查沒有默默關閉 issue、刪除其他貢獻者的分支、變更作者身分/或授權，也沒有手動編輯產生的翻譯。剩餘項目是真正的驗證/與權責限制，而非聲稱缺少的前置條件必然是程式碼缺陷。

下一次資格確認應使用審查後修正合併的同一個修訂版本。不要將不同分支、環境、資料集與執行政策的結果相加，計算出新的全綠總結。

| 決策 / 工作 | 必要成果 |
|---|---|
| 分類建模 | 審查 #1069/#一併審查 1070，重新產生不平衡的來源 CSV，重新執行 Python 與 R，並評估保留集指標 |
| ARIMA 語意 | 審查 #在 #1101 之後審查 1072；測試預測期 1/與 3 以及圖表；取得共識後才關閉錯誤的額外目標替代方案 |
| 強化學習遷移 | 整合 #1087/#1082、檢查桌面版呈現、記錄非決定性的學習效能；另行考慮 #1088 |
| 翻譯練習 | 選擇受支援的選用服務/相依性；先進行私人相依性審查並處理速率限制，再整合 #1071/#1062 |
| R 工具鏈 | 提供 R 4.x、CRAN 套件與 R Jupyter 核心；執行九個 R notebook 並呈現全部九個 Rmd 原始碼 |
| 產生的 R HTML | 重新產生並重新掃描；將掃描器適用性證據保存在私人位置 |
| 飯店資料集 | 依其條款取得資料、產生必要的篩選檔案，再執行所有飯店評論階段 |
| 缺少的內部/資源連結 | 審查 #1048，套用 #1057 的行內修正，並整理附錄所列的其餘外部資源 |
| 評量架構 | 決定是否評量除錯；協調 25 堂編號課程加上附錄與 26 項評量的呈現方式；刻意同步本地化測驗原始碼 |
| 發布/PDF 工具 | 以實際產物取代 SLSA 範本佔位項目，或移除未使用的範本；重現根目錄 PDF 建置/稽核後再宣稱支援 |
| 合併政策 | 維持目前的禁止政策，或依儲存庫的一般政策明確啟用自動合併；絕不繞過政策 |
| 內容完整性 | 完成獨立的圖表/文字/作者/Python-R 可用性審查；結構標記掃描與執行並不能證明每項說明皆正確 |

### 建議的 CI，尚未實作或合併

提議另開一個 PR/每週資格確認工作流程，於 `pull_request` 並設定每週排程、唯讀預設權限、以 SHA 固定的動作、受限的並行執行/逾時與上傳失敗證據。該流程應執行測驗乾淨安裝/測試/lint/建置與產生的資產檢查、連結檢查、透過 nbconvert 執行已完成的 Python 解答，以及 R notebook/Rmd，並在設定好的 R 4.x 工作中執行。

將入門範本佔位內容與已完成解答分開分類。明確列出外部資料集需求，並使用許可範圍內的快取測試資料或專用資料工作；絕不可藉由略過失敗的程式碼儲存格、全域停用警告或默默改用不同資料集來製造全綠結果。不得在 fork PR 執行期間使用憑證或受限資料集。這項統合工作流程僅為提案； #1103 修改兩個既有工作流程，而非這項提議的新檢查關卡。

## 證據與相依性附錄

機器可讀證據保存在私人工作階段產物中：基準清單、全部 51 個 notebook 結果/執行時間/紀錄、擷取的連結結果、最終瀏覽器結果、候選 PR 執行結果、工作流程雜湊檢查、相依性版本/過期結果與已發布的審查 ID。原始安全性警示 JSON、私人公告備註及下載的語料資料 <strong>不會</strong> 隨本報告提交。

下方產生的區段僅呈現非敏感的執行/相依性/連結證據。刻意保留遭阻擋或失敗的檢查，不以看似成功的摘要取代。

<!-- GENERATED_EVIDENCE -->

### A. 相依性清單與版本決策

以下 Python 匯入項目在適用情況下對應至發行套件。標準函式庫與儲存庫本機模組會分開列出；僅靠詞法匯入清單無法找出所有可能的動態載入相依性。已安裝版本描述隔離的審查環境，並非已提交、普遍適用的鎖定檔。

機器可讀的 [相依性清單](../../REVIEW_DEPENDENCIES.json) 包含各來源匯入項目的/R 套件對應、兩個 npm 鎖定檔中的所有項目 (不含登錄庫憑證的/URL)、直接清單、requirements 及隔離驗證環境。鎖定檔的 SHA-256 值可將清單與受檢查的檔案相互綁定。

| 匯入的根套件 | 發行套件 / 已安裝版本 | 來源檔案 |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python 標準函式庫 | 1 |
| `collections` | Python 標準函式庫 | 5 |
| `common` | 儲存庫本機模組 | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python 標準函式庫 | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python 標準函式庫 | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python 標準函式庫 | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python 標準函式庫 | 2 |
| `random` | Python 標準函式庫 | 8 |
| `rlboard` | 儲存庫本機模組 | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python 標準函式庫 | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python 標準函式庫 | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python 標準函式庫 | 4 |
| `zipfile` | Python 標準函式庫 | 4 |

範圍內找到的唯一受版本控制 Python requirements 檔案是 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`，且都未固定版本。其他課程仰賴指示中的/匯入項目，而非完整的共用鎖定檔。

**R 直接套件清單:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`。未使用 R，因此未確認版本/是否過時；這些中繼套件安裝的相依套件未在此個別固定版本。

| npm manifest | 直接相依套件 | 宣告的範圍 |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

已盤點根目錄與測驗的鎖定檔。根目錄的 PDF manifest 宣告 docsify-to-pdf 0.0.5；登錄資料也回報 0.0.5 為最新版本，但這並不能證明其遞移相依性樹或 PDF 執行安全。其稽核失敗問題仍未解決。

| npm outdated 回報的測驗相依套件 | 目前版本 | 欲安裝版本 | 登錄資料中的最新版本 |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/未採用 compiler 3.6 RC 與 Vue I18n 12 alpha。Router 5 與 ESLint 10 是其他主要版本候選項，並未悄然升級，也未宣稱已透過 Router 4 / 與 ESLint 9 驗證。所有現有宣告的版本範圍都符合要求。唯一回報過時的已安裝 Python 套件是 mpmath 1.3.0（相較於 1.4.1）；已安裝的 SymPy 要求 `mpmath>=1.1.0,<1.4`，因此盲目升級會違反此限制。

**已棄用的/已移除介面重現:** sklearn `multi_class`；pandas 每小時頻率 `H` 與 `as_matrix`；NumPy `np.float`；混合型別 `corr`；seaborn `FacetGrid(size=...)` 與位置參數 `lineplot`；TextBlob `translate`；舊版 Gym reset/step/render 合約。檢視過的英文時間序列來源中沒有 `mean_squared_error(squared=...)` 呼叫，因此未臆測替代方案。

**瀏覽器/CDN 相依套件:** 執行期間觀察到 Docsify 4.13.1。cuisine HTML 引用了 ONNX Runtime Web 1.9.0。實際的瀏覽器應用程式載入了該執行階段/模型，拒絕空選取，並對醬油回傳 japanese，與原生 ONNX 推論結果相符。這些冒煙測試無法證明所有組合、準確度、CDN 完整性或未來瀏覽器版本的支援情況。

### B. 原始筆記本執行紀錄

這些是原始基準結果，並非個別修正後重新計算的總數。執行時間是各筆記本程序的測量值，不能相加視為總實際時間。

| 筆記本 | 基準結果 | 秒 |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | 失敗 | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | 受阻－無法使用 R | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | 通過 | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | 通過 | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | 受阻－無法使用 R | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | 通過 | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | 通過 | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | 受阻－無法使用 R | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | 通過 | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | 通過 | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | 受阻－無法使用 R | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | 通過 | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | 失敗 | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | 通過 | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | 通過 | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | 受阻－無法使用 R | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | 通過 | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | 通過 | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | 受阻－無法使用 R | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | 失敗 | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | 通過 | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | 受阻－無法使用 R | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | 通過 | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | 通過 | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | 通過 | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | 通過 | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | 受阻－無法使用 R | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | 失敗 | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | 通過 | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | 受阻－無法使用 R | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | 失敗 | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | 失敗 | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | 失敗 | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | 失敗 | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | 失敗 | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | 失敗 | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | 失敗 | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | 失敗 | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | 失敗 | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | 失敗 | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | 通過 | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | 失敗 | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | 通過 | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | 失敗 | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | 失敗 | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | 失敗 | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | 失敗 | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | 失敗 | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | 失敗 | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | 失敗 | 41.7 |
| `PyTorch_Fundamentals.ipynb` | 通過 | 18.6 |

另有九個 Rmd 來源檔也已盤點，但未進行轉譯。原始錯誤、警告與執行副本仍為私人資料。有些原始筆記本會在內部抑制警告，因此警告擷取並不完整。Windows/Jupyter 事件迴圈通知與非致命模型警告並未被重新標記為已成功修正棄用問題。

### C. 回傳 404 的外部目標/基準時為 410

HTTP 狀態只是某一時點的快照，不能證明連結永久停用。URL 以程式碼形式顯示，避免本證據附錄將已知無效的目的地呈現為建議的學習連結。11 個已停用的 R 測驗目標已在 #1099 中替換；其餘基準目標仍待整理/並重新驗證。

| 狀態 | 原始目標 |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

四個缺失的內部參照包括兩個回歸測試 R 筆記本圖片路徑 (`../images/slope.png`, `../images/calculation.png`) 以及 janitor URL 上缺少的 `https://` （位於 R 筆記本和 Rmd 中）。 #1048 涵蓋這些路徑以及先前課程中相關的路徑；並未將其視為已合併。

### D. 可重現的指令類別與限制

保留的工作階段指令碼記錄了確切的引數和暫存副本的準備方式。以下是指令類別，並非宣稱每個可選的呼叫方式都已通過。

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

上述測驗指令在新的圖譜上皆已通過；正式環境資產測試也通過兩次。文件所述的 `/ml-test/` 基底路徑建置和瀏覽器路由也已通過。舊的凍結 PR-1089 代理測試架構並非 Vite 的通用測試，也沒有聲稱它已在新應用程式上通過。

候選項目分類/強化執行使用了暫存副本。為避免變更共用的驗證環境，安裝指令已排除；混合安裝/匯入儲存格則保留了原有匯入。訓練迴圈沒有縮短。最初因跳過匯入而造成的 Gym 失敗，以及短預算的 Q-learning 逾時，都是測試架構的/預算問題；最終完整執行結果另行記錄，並未略去。

情緒分析解答後來在準備好本機的公有領域 Project Gutenberg 第 1342 號書籍並安裝 NLTK `punkt_tab` 資源後通過全部六個儲存格。該本機測試資料未提交，且不同於成功的外部翻譯服務請求；後者受到速率限制。

根目錄的 npm audit 未通過；R 渲染/核心執行、容器建置、完整的飯店評論解答，以及修正後一次統一重跑所有內容，仍未完成。這些缺漏表示不能一概宣稱所有項目皆已通過，或所有安全問題都已修復。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->