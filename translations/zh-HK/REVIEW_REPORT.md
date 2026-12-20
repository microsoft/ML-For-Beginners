# 儲存庫健康狀況檢視

檢視日期： **2026年12月9日**. 原始基準： `7b31226f1764ee012cdfccd352ddad8de8dc23d9`。其後的修正及候選版本驗證，均使用下文逐一識別的分支；本次 <strong>並非</strong> 對所有教學內容完成修正後的一次性完整認證。

本次檢視遵循 `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`，以及 `TROUBLESHOOTING.md`。Sparse checkout 排除了已生成的 `translations/` 及 `translated_images/`。修正只針對英文原始內容；已生成的課程譯文必須透過 Co-op Translator 重新同步。現有作者、鳴謝、授權條款及學員練習佔位內容均予以保留。

## 1. 執行摘要

**整體健康狀況：5/10，暫定.** 這是維護者的判斷，並非統計質素評分。執行、技術準確性、連結、安全驗證及維護自動化各項評分為 1/2：已驗證有實質改善，但沒有任何一項完全通過。此評分不可視為批准發佈。

初始執行紀錄包括 **51 個 notebook：20 個通過、22 個失敗，另有 9 個因無法使用 R 而受阻**. 42 個 Python notebook 中，20 個最初成功完成；空白練習亦計入這些原始數字。其後的定向重跑驗證了已修復的解答、已還原的入門範本結構、實際的 Flask 預測、ONNX 推論、測驗應用程式及 Docsify 導覽。空白入門範本通過只代表剖析器/執行冒煙測試，並不代表完成了該課程。

已開立 9 個針對性修正 PR。GitHub 其後顯示 9 個 PR 全部已合併；這些合併是在本次工作階段的合併指令以外完成。所有 25 個原有開啟中的 PR 均已進行附帶 head 防護的審查；其中兩項執行審查在長時間執行完成後更新。以下列出 7 個原有 issue 的處理決定及草擬留言；它們仍然開啟。

### 十大未解風險及待決事項

1. **評估資料洩漏:** 在原始來源中，分類資料在訓練/測試集劃分之前已重新抽樣。 #1069 是實質修正；與 #1070 一併進行的 Python 驗證已通過，但仍需維護者審查。
2. **跨語言資格驗證未完成:** 九個 R notebook 及九個 Rmd 來源尚未執行/或轉換成 HTML。無法根據 Python 執行結果認證 R 套件相容性及由 R 產生的 HTML。
3. **舊版強化學習 API:** #1087 的 Gymnasium 解決方案可執行，但遷移仍是現有待審查的功能 PR。一次隨機執行的平均 reward 為 190.17；這並不能證明 CartPole-v1 已解決。
4. **尚未解決的安全待辦項目:** 基準版本包含 26 個 Dependabot 警示及 60 個程式碼掃描警示。對部分環境進行的本機乾淨審核，不能消除這些警示，也不能證明整個儲存庫安全。
5. **已生成的 R HTML:** 57 個程式碼掃描警示涉及已生成的 R HTML/廠商內容。請使用受支援的 R 工具鏈重新生成並再次掃描；不要手動修改隨附的/縮小過的程式庫。
6. **外部資料前置條件:** 酒店評論解答需要另行取得的 Kaggle 資料集及衍生檔案。沒有繞過驗證、授權或資料集下載前置條件。
7. **ARIMA 語義:** 每小時/張量相容性已修復，但 README 中的預測範圍/軸向修正仍是 #1072 的另一項審查決定。請勿合併額外目標表格，除非 #1065.
8. **仍待處理的連結:** 最初有 29 個不重複的外部目標回傳 404/或 410，另有 32 個無法驗證。11 個已退役的 R 測驗端點已替換，但尚未在單一最終合併版本上重新執行完整連結掃描。
9. **自動化閘門未完善:** 現時的建置工作流程未能在每個 PR 上驗證所有 Python/及 R 解答、資料集前置條件和連結。儲存庫的自動合併功能已停用；本次沒有繞過該設定。
10. **發佈來源驗證仍使用範本產物:** SLSA 輸出連接已修復，但工作流程仍會建立佔位產物。維護者必須選擇真實的發佈主體，或停用未使用的範本。

### 環境及覆蓋範圍

| 範疇 | 測量結果 |
|---|---|
| Python | 獨立的 Python 3.11.14 環境；在一次性副本中執行來源 |
| 已測試的核心技術堆疊 | NumPy 2.4.6、pandas 3.1.2、scikit-learn 1.9.1、seaborn 0.13.2、statsmodels 0.15.0 |
| 其他已測試執行環境 | Flask 3.1.3、Werkzeug 3.1.9、TextBlob 0.20.1、NLTK 3.10.4、PyTorch 2.15.0、ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / 容器 | `Rscript` 無法使用；Docker 的 Linux 引擎不可用。沒有聲稱已建置 R 4.x 或 devcontainer |
| 測驗完整性 | 52 個英文測驗 ID、156 條問題，每條問題恰有一個答案鍵 |
| 連結清單 | 擷取到 1,409 個連結出現位置；570 個不重複外部 URL：509 個成功、29 個 HTTP 404/或 410；32 個遭封鎖/而無法驗證；另有四個確實缺失的內部目標 |
| Docsify | 已轉換 Docsify 4.13.1；根目錄側邊欄有 19 個連結；回歸工具課程導覽已轉換，側邊欄有 15 個連結及測驗 ID 9/10 |
| 內容審查 | 針對失敗項目、API、評估次序、預測語義及測驗進行技術審查；並非對所有文字陳述、圖表或作者歸屬作全面獨立驗證 |

相依項目/匯入清單包括 Python 輔助工具及 notebook 儲存格、Python requirements 清單、兩個 npm 清單/及 lockfile，還有 R 程式庫宣告。以下的數量及已棄用 API 資料，比起假設每個已宣告相依項目均有獨立固定版本或經測試，更可靠。

## 2. 逐課結果

此表區分已執行的解決方案與包含練習的入門範本。 **R 受阻** 代表 R notebook 及相應的 Rmd 均未通過資格驗證。 **N/A** 代表該課程沒有相應的 notebook，並不表示其文字內容已獨立認證。

損壞連結欄統計該課程樹狀目錄中，在原始快照內回傳 404/或 410 的不重複外部目標。零不代表沒有遭封鎖的請求、軟性 404 內容、通用測驗首頁連結或缺失的內部目標。所有 26 組經評估的英文課程 README 測驗配對均已修復，並已對照以下位置的即時標題檢查 #1097.

| 課程 | 執行 (Python/R) | 準確性問題 / 限制 | 過時 API | 損壞連結，基準版本 | 處理措施 |
|---|---|---|---|---:|---|
| 1. 機器學習簡介 | N/A / N/A | 三個測驗概念需要更精確的措辭；沒有聲稱所有機器學習都在模仿大腦 | 針對性文字審查未發現已確認問題 | 0 | #1104 修改了四條英文測驗字串 |
| 2. 機器學習歷史 | N/A / N/A | 未發現針對性的技術缺陷；歷史陳述未逐一全面查證來源 | N/A | 0 | 測驗連結已修復；內容審查仍待跟進 |
| 3. 公平性 | N/A / N/A | 負責任 AI 資源的替換項目已獨立確認解決 | 已退役資源的目的地 | 0 | #1046 已審查；儲存庫政策拒絕自動合併 |
| 4. 機器學習技術 | N/A / N/A | 未發現針對性缺陷；並非全面準確性認證 | N/A | 0 | 測驗連結已修復 |
| 5. 回歸工具 | 解決方案通過；還原後的入門範本冒煙測試亦通過 / R 受阻 | 空白入門範本必須維持為練習，不可複製成解決方案 | 沒有會阻礙 Python 解決方案的問題 | 1 | #1096 已合併；仍需驗證 R |
| 6. 回歸資料 | Python 入門範本/解決方案通過 / R 受阻 | 未發現新的執行缺陷 | 未發現會阻礙進行的 Python API 問題 | 0 | 保留解決方案輸出與初學者練習之間的區別 |
| 7. 線性 / 多項式回歸 | Python 通過 / R 受阻 | 提出的替換項目在 #1057 指向對數轉換章節 | 屬於資源連結，而非模型 API | 3 | 已張貼行內多項式錨點建議； #1048 涵蓋多個 R 連結/圖片 |
| 8. 邏輯回歸 | Python 通過 / R 受阻 | 未發現新的執行缺陷 | 已移除的 pandas 文件目標需要以正確配對的替代項目取代 | 1 | 保留模型語義；完成 R/連結驗證 |
| 9. UFO 網頁應用程式 | 解決方案通過；入門範本冒煙測試亦通過 / N/A | 實際預測/驗證後特徵次序測試通過/設定修正；沒有準確性聲稱 | 未更改的訓練 notebook 仍有警告 | 0 | #1096 及 #1100 已合併 |
| 10. 分類簡介 | 解決方案通過；亦使用候選修正重新執行 / R 受阻 | SMOTE 必須在原始資料切分後執行；舊的平衡 CSV 必須重新生成 | 修正的是評估次序，而不只是語法 | 2 | #1069 已審查；合併執行的四次 Python 解決方案均通過 |
| 11. 首批分類器 | 基準版本失敗；候選解決方案通過 / R 受阻 | 移除已棄用的參數，同時保留明確的 OvR 意圖 | 已移除 `multi_class` | 3 | #1070 + #1069 合併執行通過；並非獨立的 PR head CI |
| 12. 更多分類器 | 解決方案通過；候選版本重新執行亦通過 / R 受阻 | 承接分類資料的/評估次序問題 | 未確認有獨立的阻礙性 API 問題 | 2 | #1069；R 及來源連結仍需驗證 |
| 13. 分類應用 | 解決方案通過；原生及瀏覽器 ONNX 推論均通過 / N/A | 同樣涉及資料洩漏疑慮；推論冒煙測試並非準確性驗證 | 現有瀏覽器 CDN 執行環境亦成功載入模型 | 0 | #1069 已審查；醬油向量在 `japanese` 兩個執行環境中均產生結果 |
| 14. 繪製分群圖 | 基準版本失敗；修復後的完整解決方案通過 / R 受阻 | 將相關性分析限制於數值特徵 | `corr` 混合類型；seaborn `FacetGrid(size=...)` | 3 | #1098 已合併；數值/繪圖不變條件已通過 |
| 15. K-means | 基準版本失敗；修復後的完整解決方案通過 / R 受阻 | 測試者 notebook 錯誤地將連續目標分類；刻意沒有重新設計 | seaborn 的位置式 `lineplot`；文字儲存格被標記為 Python | 2 | #1098 已合併；elbow/分群檢查已通過；測試者 notebook 仍待建模決定 |
| 16. NLP 簡介 | N/A / N/A | 除了 Python 套件外，亦必須安裝 NLTK 資源 | 語料庫/資源前置條件 | 0 | 不要把安裝套件視為已安裝語料庫 |
| 17. NLP 任務 | N/A / N/A | 沒有針對只含文字範例的內容作執行方面的聲稱 | 已退役的外部語料庫/資源目標 | 1 | 整理資源替換項目 |
| 18. 翻譯 / 情感分析 | 基準版本缺少本機文字；其後在具備前置條件的情況下，六個解決方案儲存格全部通過 / N/A | 公有領域書籍及 `punkt_tab` 均為必要項目；替代翻譯服務回傳速率限制 | 已移除 `TextBlob.translate()` 於文字內容中 | 0 | #1071/#1062 已審查；相依項目審批仍需私下解決 |
| 19. 酒店評論 1 | 入門範本冒煙測試通過；解決方案因前置條件而受阻 / N/A | 需要 Kaggle 資料集；完整解決方案未通過資格驗證 | 除資料阻礙外，對 API 沒有結論 | 0 | #1096 已合併；取得獲准使用的資料集後重新執行 |
| 20. 酒店評論 2 | 入門範本冒煙測試通過；三個解決方案因前置條件而受阻 / N/A | 來源/需要篩選後的酒店資料；輸出準確性未驗證 | 除資料阻礙外，對 API 沒有結論 | 0 | #1096 已合併；獲准準備資料後執行所有階段 |
| 21. 時間序列簡介 | 基準版本失敗；修復後的完整解決方案通過，耗時 46.25 秒 / N/A | 已驗證完全保留 26,304 列輸入資料 | 大寫形式的每小時頻率 | 0 | #1101 已合併；所有輔助程式副本均已涵蓋 |
| 22. ARIMA | 基準版本失敗；完整相容性解決方案通過，耗時 581.67 秒 / N/A | 預測範圍/文字內容/軸向問題仍是另一項待處理事項；所報 MAPE 僅適用於該次執行 | `H` 頻率；已移除 `as_matrix` | 0 | #1101 已合併； #1072 已審查， #1065 要求修改 |
| 23. SVR | 基準版本失敗；解決方案通過，耗時 45.81 秒 / N/A | 工作中的 notebook 刻意在 `x_train, y_train = None`處停止；並非已完成解決方案的缺陷 | 已移除 `as_matrix`，每小時預設值 | 0 | #1101 已合併；特徵名稱警告仍然存在 |
| 24. Q-learning | 基準版本失敗；兩個候選解決方案均通過 / N/A | 主課程 78.5 秒、作業 156.9 秒；隨機執行時間及輸出並非確定性保證 | 已移除 `np.float`；README 縮排 | 0 | #1088 已根據最終完整執行證據審查 |
| 25. Gym | 基準版本失敗；完整候選解決方案通過，耗時 1,207.9 秒 / N/A | 100,000 個訓練回合；評估平均 reward 為 190.17/100 個回合，並非聲稱已解決任務 | 由 Gym 遷移至 Gymnasium；reset/step/render API | 1 | #1087 已審查；整合 #1082；桌面 UI 未檢查 |
| 26. 真實世界應用 | N/A / N/A | 未發現針對性的技術缺陷 | 已退役的部署/分割資源 | 2 | 測驗連結已修復；資源整理仍待處理 |
| 額外除錯後記 | N/A / N/A | 沒有定義英文測驗配對；不要自行編造或重用無關的評估 ID | N/A | 0 | 課程負責人須決定這是經評估課程，還是未經評估的後記 |
| 補充資料：PyTorch 基礎 | 完整筆記本在 18.6 秒內通過 / N/A | 執行測試不等於完整的教學/內容認證 | 在已測試的 PyTorch 中沒有阻塞性 API | 請參閱根目錄清單 | 與 26 項傳統機器學習評估分開保留 |

全部 27 個課程/後記 README 檔案均有作業/挑戰/審查或知識檢查標記。這項結構檢查不能證明每項練習的質素或完整性。根目錄導覽列出 25 個編號課程和兩篇後記，而儲存庫則描述有 26 個經評估課程；請在不更改作者致謝或捏造評估的情況下，釐清這種呈現方式。

### 應用程式檢查

Flask 修正包含十項針對性測試，使用在臨時資料樹中、從實際解答筆記本訓練的模型。測試涵蓋有效、/重新排序的/小數特徵、精確基數、缺少/額外/重複/非數值/非有限/超出範圍的輸入、包含邊界值、從另一個工作目錄尋找模型、缺少模型時的提示，以及非除錯模式直接啟動。舊有受版本控制的 pickle 並未被取代，也沒有被當作可攜式模型呈現。

套用分類的 ONNX 模型在 ONNX Runtime 1.32.0 下成功載入，並就形狀為 `thai` 的 float32 零向量冒煙測試輸入，傳回 `(1, 380)`。實際瀏覽器應用程式亦載入了 CDN 執行階段/模型：選取豉油後得到 `japanese`，與設定特徵 327 的原生推論結果吻合。未選取任何項目時，顯示了預期的驗證訊息，亦沒有捕捉到推論錯誤。這些是載入、/輸入、/輸出及 UI 冒煙測試，並非準確度或所有輸入組合的驗證。

## 3. 問題分類

已使用 `gh issue list --state open --limit 500` 及結構化欄位擷取全部七個未解決問題。以相關的原始基準而言，七個問題全部有效；沒有任何問題被悄悄標記為過時而關閉，亦沒有僅因存在候選 PR 就被標記為已修正。

以下留言均為草稿，並非已張貼的問題留言。標籤只是建議，並不表示已套用標籤。這些公開問題留言不應包含任何漏洞資料。

| # | 標題 | 類別 | 重現 / 狀態 | 建議行動 |
|---|---|---|---|---|
| #1084 | 作業資料集連結失效 (詩意授權 / Emily Dickinson) | 連結失效 / 資料先決條件 | 有效；PoetryDB 替代端點傳回 446 首詩，且本機情感分析冒煙測試通過 | 連結 #1085；維護者審查，合併後再關閉/已確認 |
| #1081 | 8-強化學習/2-Gym 已過時 | 錯誤 / 依賴項 | 有效的舊版 API 故障； #1087 候選版本可完整執行 | 整合 #1087/#1082；不要自動合併遷移 |
| #1063 | 7-時間序列/2-ARIMA 錯誤 | 內容 / 預測正確性 | 有效的預測期/繪圖問題，與已修復的 pandas 相容性無關 | 審查 #1072；優先於 #1065；在確認語義修正前保持未解決 |
| #1061 | 找不到 textblob 的 translate 函式 | 錯誤 / 已移除的 API | 使用目前的 TextBlob 時有效；建議的替代方案遭遇速率限制 | 整合 #1071/#1062；依賴項決策仍屬內部事宜 |
| #1059 | multi_class 教程中使用的項目已在 sklearn 1.5 中棄用 | 錯誤 / 已移除的 API | 目前的解答失敗；明確的 OvR 候選版本通過 | 審查 #1070 與 #1069；優先於 #1060 |
| #1056 | 多項式迴歸範例連結已過時 | 連結失效 | 有效；建議的新頁面可解決問題，但其子章節不正確 | 在 #1057 套用行內建議；這是合適的小型文件工作，已有進行中的 PR |
| #1055 | SMOTE 在 train_test_split 之前會污染評估 | 內容 / 評估正確性 | 有效；合成樣本不得納入測試分佈 | 審查 #1069，重新產生資料並審查指標；不適合作為建模變更的新手友善問題 |

**給 #1084:** 的草稿：「感謝你回報此問題。作業所用的語料庫連結需要替換。我已檢查 #1085 提議的 PoetryDB 端點：JSON 提供標題和詩句，而已儲存檔案中的/TextBlob 情感分析範例亦可執行。請審查這項範圍明確的替換；在作業更新合併並確認前，請保持此問題未解決。」

**給 #1081:** 的草稿：「已按目前的依賴項確認。完整的 #1087 解答現可使用 Gymnasium 執行，包括在無頭環境中執行 100,000 個訓練回合並輸出 GIF。這只驗證可執行性，不代表任務已解決或可在桌面環境中顯示。請整合重疊的 #1082 變更，並只在遷移經審查及合併後關閉此問題。」

**給 #1063:** 的草稿：「已確認。 #1101 中的相容性修正本身並未解決 README 中的預測目標及繪圖語義問題。 #1072 處理了這些問題； #1065 則為三步預測期額外加入了一個目標。請驗證預測期為 1 和 3 的情況，並在關閉問題前確保 README 與解答內容一致。」

**給 #1061:** 的草稿：「已確認：目前的 TextBlob 不再提供 translate(). #1071 提供另一個翻譯依賴項，而 #1062 則令舊有呼叫無法執行。審查期間，線上替代方案請求遭遇速率限制，因此不能聲稱其已完全符合要求。請在關閉問題前決定採用哪種受支援的可選服務方案。」

**給 #1059:** 的草稿：「已在目前的 scikit-learn 環境中確認。套用 #1070 及 #1069 中獨立的評估次序修正後，四個 Python 分類解答均可執行。這是合併套用修補的證據，並非各 PR 分支頭提交的獨立 CI 結果。請審查明確的 OneVsRestClassifier 變更，而非保留已過時的主要呼叫。」

**給 #1056:** 的草稿：「已確認。 #1057 中建議的替代頁面確實存在，但所指章節是對數轉換，而非多項式範例。行內建議現已指向有效的 polynomial-regression-examples 章節。請套用這項針對性修正，並讓產生的翻譯從英文重新同步。」

**給 #1055:** 的草稿：「已確認。重新取樣後才分割資料會損害評估分佈。 #1069 將重新取樣移至訓練資料；套用此變更及 #1070 後，四個 Python 解答筆記本均可執行。請重新產生原始未平衡的清理後 CSV，而非重用先前已平衡的產物，並在關閉問題前審查最終留出資料的指標。」

## 4. Pull request 審查

原始清單使用了 `gh pr list --state open --limit 200`。已審查全部 25 個現有 PR 的範圍、分支頭提交、檢查、CLA、衝突、/合併狀態、產生的翻譯及存放時間。只有在確認 PR 於檢查時仍開啟且位於已檢查的分支頭提交後，才發佈審查；錯誤的多項式錨點則實際透過 GitHub 行內建議作出修正。

下表的 CI 欄列出 GitHub 在擷取快照中回報的檢查。CLA 或 CodeQL 檢查通過並不代表筆記本已執行。原始合併中繼資料顯示可合併，但仍須審查；之後的清單回應有時會顯示/，這並不表示衝突或審查要求已消失。 `UNKNOWN`。

存放時間和不活躍天數是截至 2026 年 12 月 9 日的 UTC 日曆日差，採用發佈這些審查前擷取的建立和/更新時間。它們並非以小時計算的經過時間，也不是自動關閉其他有效修正的理由。

<!-- PR_TABLE -->

| # | 標題 | 存放時間 / 不活躍天數 | CI 快照 | 風險 | 決定 / 實際審查 |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 修正 1-QLearning 中已移除的 np.float 及縮排錯誤 | 8 / 8 | 授權/CLA：成功 | 課程功能變更 | 完整候選版本通過；需人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 將 2-Gym 課程從舊版 Gym 遷移至 Gymnasium | 8 / 8 | 授權/CLA：成功 | 功能遷移；學習結果具非決定性 | 完整候選版本通過；整合 #1082；需人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] 修正 pandas 3 中的逐小時資料載入 | 8 / 8 | 授權/CLA：成功 | 相容性覆蓋不完整 | 建議關閉；已被已合併的 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | 為 NLP 情感分析作業恢復可下載的詩歌語料庫 | 13 / 13 | 授權/CLA：成功 | 小型資料資源文件變更 | 端點/已檢查本機情感分析；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] 更新分群 README 程式碼 | 19 / 19 | 授權/CLA：成功 | 工作流程範圍混雜；筆記本無效 | 要求變更；拆分/移除已被取代的變更； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | 將 Gym 範例遷移至 Gymnasium | 31 / 18 | 授權/CLA：排入佇列 | 重疊的功能遷移 | 與 #1087 整合；未執行不同的分支頭提交； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | 雜項(i18n)：同步翻譯以配合最新原始內容變更 | 33 / 32 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；授權/CLA：排入佇列；CodeQL：成功 | 產生的翻譯；不在編輯範圍內 | 由翻譯維護者審查；不可自動合併； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] 修正 ARIMA 預測目標及繪圖 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 預測正確性 | 建議的預測期/繪圖驗證；需人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] 替換已移除的 TextBlob 翻譯 API | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 新服務/依賴項；執行階段速率限制 | 已提出建議變更；依賴項的內部決策尚待處理； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] 替換已棄用的 LogisticRegression multi_class 參數 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | API 已移除；保留 OvR 語義 | 合併修補後 Python 執行通過；需人工審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] 只在分割訓練和測試資料後套用 SMOTE | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 評估資料洩漏 / 指標 | 合併修補後 Python 執行通過；需人工/R 審查； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | 修正 ARIMA 課程輸出表格及繪圖 | 33 / 33 | 授權/CLA：成功 | 錯誤的第四個目標 | 要求變更；優先採用 #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 修正 3-Translation-Sentiment 中的 TextBlob translate 範例 | 35 / 33 | 授權/CLA：成功 | 練習仍無法執行 | 與 #1071; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | 修正： multi_class 參數棄用錯誤 | 38 / 32 | 授權/CLA：成功 | 仍保留已過時的主要呼叫 | 要求變更；優先採用 #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | 修正失效的多項式迴歸範例連結 (#1056) | 41 / 33 | 授權/CLA：成功 | 連至錯誤的子章節 | 要求變更；已張貼行內替換建議； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | 授權/CLA：排入佇列 | 未整合且無關的根目錄專案 | 建議關閉或另行提出範圍明確的方案； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | 透過恢復有效的 JSON 結構修正空白筆記本 (#1010) | 62 / 33 | 授權/CLA：排入佇列 | 已完成的解答取代了學員練習 | 建議關閉；已被取代 #1096; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] 修正 R 解答筆記本中的損壞圖片路徑及連結 | 63 / 33 | 授權/CLA：成功 | R 原始檔中的文件連結 | 建議重新整理分支；無法執行 R； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | 將 STAT 501 多項式迴歸範例連結指向目前頁面 | 72 / 33 | 授權/CLA：成功 | 產生的翻譯；子章節錯誤 | 要求變更；整合英文修正； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] 替換已停止維護的 Microsoft Responsible AI 連結 | 72 / 26 | 授權/CLA：成功 | 簡單的資源連結變更 | 拒絕受條件限制的自動合併；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | 修正已棄用的 pandas as_matrix 用法 | 88 / 33 | 授權/CLA：成功 | 不完整/重複的輔助函式變更 | 建議關閉；已被取代 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] 在 README 加入 GitHub Codespaces 快速入門及課程路線圖 | 88 / 33 | 授權/CLA：成功 | 大幅增加設定內容/路線圖新增內容 | 建議拆分/需求釐清；負責人審閱； [評論](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | 修正(文件)：更新 2-Regression tools notebook 中的文字格式 | 90 / 33 | 授權/CLA：排隊中 | 以工作示例取代入門內容 | 建議關閉；已被取代 #1096; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | 將 as_matrix() 改為 to_numpy() 以支援陣列 | 121 / 33 | 授權/CLA：成功 | 重複的共用輔助函式變更 | 建議關閉；已被取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | 將 as_matrix() 改為 to_numpy() 以保持相容 | 121 / 33 | 授權/CLA：成功 | 只涉及單一本機輔助函式 | 建議關閉；已被取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### 合併操作

唯一一次合併嘗試有加上條件保護 `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`，並在確認其範圍狹窄及替代目標後才進行。GitHub 拒絕了該操作，因為此儲存庫未啟用自動合併。其後沒有立即合併、改用其他合併 API、強制推送或繞過保護措施。

本次工作階段沒有自動合併任何主要版本遷移、工作流程變更、產生的翻譯 PR 或實質建模變更。GitHub 其後回報新開啟的修正 PR 已合併；下方列出其即時狀態，但不會將這些外部合併操作歸因於本次審閱。

## 5. 安全性發現及限制

敏感的掃描器記錄及適用性研究保存在私人工作階段資料中。沒有在公開 issue 中披露任何漏洞詳情。面向 MSRC 的私人分流草稿 <strong>並非</strong> 已提交的安全公告，亦沒有聲稱掃描器發現已確認為可利用的漏洞。

基線共有 **26 個未處理的 Dependabot 警示** (3 個嚴重、8 個高、13 個中、2 個低), **60 個未處理的程式碼掃描警示** (43 個高、17 個中)，而擷取的 API 回應中沒有傳回任何秘密掃描警示記錄。不同掃描器的數量有所重疊，不應相加為可利用漏洞的獨立數量。秘密掃描回應為空，並不能證明歷史記錄中不存在秘密。

| 嚴重程度 | 範疇 | 發現 / 證據狀態 | 修正或後續行動 | PR |
|---|---|---|---|---|
| 嚴重 / 高 / 中 / 低，由掃描器指派 | 相依性警示 | 基線有 26 個警示；尚未確認整個儲存庫是否受影響及是否已全部處理 | 重新掃描已合併的相依圖；私下分流仍與個別清單檔案相關的警示 | #1102 取代的是測驗相依圖，而非整個儲存庫的所有相依項目 |
| 高 / 中，由掃描器指派 | 程式碼掃描 | 基線有 60 個警示；其中 57 個涉及產生的 R HTML/供應商內容 | 使用受支援的 R 工具鏈重新產生並重新掃描；私下評估其餘第一方記錄 | 沒有一概忽略警示或手動修補縮小版程式庫 |
| 相依性審核發現，並非聲稱存在漏洞利用 | 測驗 npm 相依圖 | 原始審核：41 個發現；新鎖定的相依圖：回報為零 | 乾淨安裝、建置、lint、指定測試及完整瀏覽器掃描均已通過 | #1102 |
| 低程度加固 | 現有工作流程權杖範圍 | 鎖定/SLSA 建置未明確設定最小權限範圍 | issue-lock 工作只限寫入 issue；建置預設權限改為唯讀；保留現有來源證明權限範圍 | #1103 |
| 低程度正確性 / 完整性 | 來源證明工作流程輸出 | 雜湊步驟輸出的鍵值與工作輸出讀取方所用的鍵值不同 | 連接輸出的 `digests` 鍵值並驗證實際檔案雜湊 | #1103；實際發佈項目仍需作出決定 |
| 加固措施，未確認存在遠端漏洞利用 | 本機 Flask 教學 | 輸入/設定/除錯行為不穩定；觀察到的只有載入受信任的本機模型 | 具名且有限/經範圍檢查的特徵、明確錯誤、確定性的模型路徑，以及非除錯模式啟動 | #1100 |
| 適用性未確認 | 僅供驗證的可選相依項目 | 歷史公告的開放式版本範圍額外觸發了一項標記；未確認較新版本有惡意行為 | 移除新增項目但未隱藏該公告；還原後的環境審核回報為零；保留私人跟進 | 本次審閱沒有加入該實驗帶來的新相依項目 |
| 未驗證 | 根目錄 PDF 工具 | 透過已設定的登錄站及直接登錄站嘗試，根目錄 npm audit 均因「must provide string spec」而失敗 | 修復/分開重現該審核/工具相依圖；結果並非乾淨 | 維護者跟進 |

所有五個已檢查的現行工作流程均已使用 commit SHA 固定 action 版本。有限度的原始碼審閱未發現 `pull_request_target` 使用不受信任事件資料插值至 shell 命令，或直接插值的情況。這並不代表對未來工作流程變更或第三方 action 內部實作提供全面保證。

最終隔離環境的 `pip-audit` 報告顯示已知漏洞為零 <strong>是在移除僅供驗證的可選相依項目之後</strong>. 這不能證明先前的執行安全、確認成品來源、審核所有可能的學員安裝方式，亦不能取代 GitHub 警示分流。進一步處理不受信任的相依項目前，請重新建立一次性驗證環境。

### 安全性審閱摘要格式

以下確認的加固觀察屬低嚴重程度；這並非新近證實可利用的漏洞。掃描器單獨產生的記錄仍與這項原始碼層面的觀察分開處理。

| # | 嚴重程度 | 檔案 | 行數 | 漏洞 | 信心程度 |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ 低 | `.github/workflows/lock.yml` | 10-11，已修正範圍 | 缺少明確的最小權杖權限範圍；已修正 | 10/10，配置觀察 |

維護者在審閱期間選擇了「修正所有問題」。以上已實施範圍明確的修正；尚未解決的掃描器適用性、R 重新產生及環境資格確認事項仍明確列為未完成，而非當作已修復的漏洞。

## 6. 已開啟的修正 PR

每項修正均使用獨立分支/主題，並保留儲存庫完整的翻譯 PR 範本及 N/A 背景資訊。位於 `quiz-app/src/assets/translations/en.json` 下的英文測驗原始檔並非產生的根目錄翻譯。非英文測驗原始檔沒有修改。

以下狀態是即時快照，並非對未來狀態的承諾。完整證據及剩餘限制載於各 PR 內文；應更新報告，而非默默將儲存庫其後的所有變更視為本次審閱的一部分。

<!-- FIX_PR_TABLE -->

| PR | 主題 | 即時狀態 | 驗證 |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | 還原四個有效的空白入門 notebook | 已合併 | 四項 nbformat/連結/nbconvert 冒煙測試 |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 連結 26 組英文 README 測驗配對 | 已合併 | 52 個即時標題/ID；精確的純內容白名單 |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Clustering pandas/seaborn 相容性 | 已合併 | 兩份完整解答及繪圖/叢集不變條件 |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 修正英文 R 原始檔中的舊測驗連結 | 已合併 | 14 個檔案 / 22 項替換；11 個即時端點標題 |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask 預測輸入及本機設定 | 已合併 | 10 項實際模型回歸測試 |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | 時間序列輔助函式/載入器相容性 | 已合併 | 五個輔助函式、三項指定測試、三份完整解答 |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | 測驗 Vue/執行階段/建置一致性 | 已合併 | 乾淨安裝、審核、測試/lint/建置及完整 DOM 掃描 |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | 工作流程權限範圍及來源證明輸出 | 已合併 | 實際 Bash 雜湊管道及 YAML/固定版本不變條件 |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | 入門英文測驗準確性 | 已合併 | 僅四段字串；測驗完整性/lint/建置 |

主要成果檢查：

- 四個零位元組入門檔已轉為有效的空白 format-4 notebook。四個檔案均通過 nbformat 及 nbconvert 冒煙測試；沒有將已完成的解答或外部資料集複製到練習中。
- 所有 52 個已評估的英文 README 測驗端點均回傳 HTTP 200 **以及預期的測驗 H1**, 而非僅回傳 SPA 後備頁面。R 原始檔後續修正了 14 個檔案中的 22 項替換，並檢查全部 11 個不同端點標題；這並不代表曾執行 R。
- 修復數值相關性、現代 seaborn 及儲存格類型問題後，兩份 clustering 解答均成功執行。已檢查 elbow 值沒有遞增，並確認完整指派至三個叢集。
- 全部五個時間序列載入器/輔助函式均保留精確的每小時數值及張量不變條件，包括多個預測期。三份完整解答均已通過；現有的特徵名稱/共變異數/警告篩選限制記錄於 #1101.
- 最終測驗正式環境 DOM 掃描完成全部 52 個英文測驗、156 次正確答案點擊、52 次錯誤答案回饋檢查、七種語言各一個測驗、路由重設、直接初始化法文語言、繼承鍵值語言後備及未知路由呈現。子目錄部署亦以正確的路由器/資源基底呈現法文內容。
- 其後對四段測驗文字準確性的修正已通過完整性測試、lint 及建置。不得錯誤聲稱先前的 52 個測驗瀏覽器掃描是在其後這些文字修改完成後執行。

## 7. 維護者決策及後續跟進

本次審閱沒有默默關閉 issue、刪除其他貢獻者的分支、改動作者身份/或授權，亦沒有手動修改產生的翻譯。剩餘事項是真正的驗證/及責任範圍限制，並非聲稱缺少的先決條件必然是程式碼缺陷。

下一次資格確認應使用已審閱修正合併後的單一修訂版本。不要將不同分支、環境、資料集及執行政策的測試結果相加，得出新的全綠總結。

| 決策 / 工作 | 所需成果 |
|---|---|
| 分類建模 | 審閱 #1069/#一併檢視 1070，重新產生類別不平衡的來源 CSV，重新執行 Python 和 R，並評估留出資料指標 |
| ARIMA 語義 | 審閱 #1072，待 #1101 後；測試預測期 1/及 3 和圖表；只有達成共識後，才關閉不正確的額外目標方案 |
| 強化學習遷移 | 整合 #1087/#1082，檢查桌面呈現方式，記錄非確定性的學習效能；可另行考慮 #1088 |
| 翻譯練習 | 在私下審閱相依項目及處理速率限制後，選擇一項受支援的可選服務/相依項目；整合 #1071/#1062 |
| R 工具鏈 | 提供 R 4.x、CRAN 套件及 R Jupyter 核心；執行九個 R notebook，並呈現全部九個 Rmd 原始檔 |
| 產生的 R HTML | 重新產生並重新掃描；私下保留掃描器適用性證據 |
| 酒店資料集 | 按其條款取得資料，產生必要的篩選檔案，然後執行所有酒店評論階段 |
| 缺少內部/資源連結 | 審閱 #1048，套用 #1057 的內嵌修正，並整理附錄列出的其餘外部資源 |
| 評估結構 | 決定是否將除錯列入評估；釐清 25 個編號課程加附錄與 26 項評估的呈現方式；有意識地同步本地化測驗原始檔 |
| 發佈/PDF 工具 | 以真實成品取代 SLSA 佔位項目，或移除未使用的範本；重現根目錄 PDF 建置/審核，然後才聲稱其受支援 |
| 合併政策 | 維持現行禁止規定，或透過儲存庫的一般政策明確啟用自動合併；絕不繞過政策 |
| 內容完整性 | 完成獨立的圖表/文字/作者/Python-R 可用性審閱；結構標記掃描及執行並不能證明每項說明均正確 |

### 建議的 CI，尚未實作或合併

建議另開 PR/每週資格確認工作流程，於 `pull_request` 及每週排程中執行，採用唯讀預設權限、以 SHA 固定版本的 action、有限並行數/逾時設定及上載失敗證據。流程應執行測驗的乾淨安裝/測試/lint/建置及產生資產檢查、連結檢查、透過 nbconvert 執行已完成的 Python 解答，以及 R notebook/在已設定的 R 4.x 工作中執行 Rmd。

將入門佔位項目與已完成解答分開分類。明確說明外部資料集要求，並使用獲准的快取測試資料或專用資料啟用工作；切勿透過跳過失敗程式碼儲存格、全域隱藏警告或默默改用其他資料集，製造全綠結果。不要在 fork PR 執行期間使用憑證及受限資料集。此整體工作流程僅屬建議； #1103 修改了兩個現有工作流程，並非這項建議的新閘門。

## 證據及相依性附錄

可機讀證據保存在私人工作階段資料中：基線清單、全部 51 項 notebook 結果/計時資料/記錄、擷取的連結結果、最終瀏覽器結果、候選 PR 執行結果、工作流程雜湊檢查、相依性版本/過時結果及已發佈的審閱 ID。原始安全性警示 JSON、私人公告備註及下載的語料庫資料 <strong>並未</strong> 與本報告一同提交。

以下產生的部分只展示非敏感的執行/相依性/連結證據。被阻擋或失敗的檢查會刻意保留，而不會改寫成看似成功的摘要。

<!-- GENERATED_EVIDENCE -->

### A. 相依性清單及版本決策

以下 Python 匯入項目在適用情況下已對應至發佈套件。標準程式庫及儲存庫本機模組會分開列出；詞法層面的匯入清單無法找出所有可能動態載入的相依項目。已安裝版本描述隔離的審閱環境，並非已提交的通用鎖定檔。

機讀的 [相依性清單](../../REVIEW_DEPENDENCIES.json) 包括各來源的匯入項目/R 套件對應，以及兩個 npm 鎖定檔中的每個項目 (不含登錄站憑證/網址)、直接相依清單、需求清單及隔離的驗證環境。鎖定檔的 SHA-256 值將該清單綁定至已檢查的檔案。

| 已匯入的根套件 | 發佈套件 / 已安裝版本 | 來源檔案 |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Python standard library | 1 |
| `collections` | Python standard library | 5 |
| `common` | repository-local module | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Python standard library | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Python standard library | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Python standard library | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Python standard library | 2 |
| `random` | Python standard library | 8 |
| `rlboard` | repository-local module | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Python standard library | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Python standard library | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Python standard library | 4 |
| `zipfile` | Python standard library | 4 |

範圍內找到的唯一受版本控制 Python requirements 檔案是 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`，而且全部都沒有指定版本。其他課程依賴指示/匯入，而非完整共用的鎖定檔。

**R 直接套件清單:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`。在沒有 R 的情況下，未有核實版本/是否過時；這些 meta-package 安裝的相依套件並未在此逐一指定版本。

| npm manifest | 直接相依項目 | 宣告的版本範圍 |
|---|---|---|
| `package.json` (開發相依項目) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (相依項目) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (相依項目) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (相依項目) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (開發相依項目) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (開發相依項目) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (開發相依項目) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (開發相依項目) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (開發相依項目) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (開發相依項目) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (開發相依項目) | `vue-eslint-parser` | `^10.0.0` |

已盤點根目錄及 quiz 鎖定檔。根目錄的 PDF manifest 宣告 docsify-to-pdf 0.0.5；registry 亦回報 0.0.5 為最新版本，但這並不能證明其遞移相依項目圖譜或 PDF 執行安全。其 audit 失敗問題仍未解決。

| npm outdated 回報的 Quiz 相依項目 | 目前版本 | 預期版本 | Registry 最新版本 |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/未有採用 compiler 3.6 RC 和 Vue I18n 12 alpha。Router 5 和 ESLint 10 是其他主要版本候選項目，並未在未經說明下升級，也沒有聲稱已透過 Router 4 / 和 ESLint 9 驗證。所有現有的已宣告版本範圍都符合要求。唯一被回報為過時的已安裝 Python 套件是 mpmath 1.3.0（相較於 1.4.1）；已安裝的 SymPy 要求 `mpmath>=1.1.0,<1.4`，因此盲目升級會違反該限制。

**已棄用/已重現的介面移除問題:** sklearn `multi_class`；pandas 每小時 `H` 及 `as_matrix`；NumPy `np.float`；混合類型 `corr`；seaborn `FacetGrid(size=...)` 及位置索引 `lineplot`；TextBlob `translate`；舊版 Gym reset/step/render 合約。檢查過的英文時間序列來源中沒有 `mean_squared_error(squared=...)` 呼叫，因此沒有作出臆測式替代。

**瀏覽器/CDN 相依項目:** 執行時觀察到 Docsify 4.13.1。cuisine HTML 引用 ONNX Runtime Web 1.9.0。實際瀏覽器應用程式載入了該 runtime/模型、拒絕空白選擇，並回傳 japanese，與原生 ONNX 推論結果相符。這些煙霧測試不能證明所有組合、準確度、CDN 完整性或對未來瀏覽器版本的支援。

### B. 原始 Notebook 執行記錄

這些是原始基線結果，並非獨立修正後重新整理的總數。執行時間是每個 Notebook 程序的測量值，不能相加為總牆鐘時間。

| Notebook | 基線結果 | 秒 |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | 失敗 | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | 受阻－未提供 R | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | 通過 | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | 通過 | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | 受阻－未提供 R | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | 通過 | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | 通過 | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | 受阻－未提供 R | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | 通過 | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | 通過 | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | 受阻－未提供 R | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | 通過 | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | 失敗 | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | 通過 | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | 通過 | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | 受阻－未提供 R | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | 通過 | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | 通過 | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | 受阻－未提供 R | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | 失敗 | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | 通過 | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | 受阻－未提供 R | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | 通過 | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | 通過 | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | 通過 | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | 通過 | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | 受阻－未提供 R | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | 失敗 | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | 通過 | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | 受阻－未提供 R | - |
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

亦已盤點九個 Rmd 原始碼，但未有轉譯。原始錯誤、警告及執行副本仍屬私人資料。部分原始 Notebook 會在內部抑制警告，因此警告擷取並不完整。/Windows Jupyter 事件迴圈通知及非致命模型警告，沒有被重新標示為已成功修正棄用問題。

### C. 回傳 404 的外部目標/基線時為 410

HTTP 狀態只反映某一時點，並不能證明目標永久退役。網址以程式碼形式顯示，避免這份證據附錄把已知無效的目的地呈現為推薦學習連結。十一個已退役的 R quiz 目標已替換為 #1099；其餘基線目標仍須整理及/重新驗證。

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

四個缺失的內部參照，是兩個回歸分析 R 筆記本的圖片路徑 (`../images/slope.png`, `../images/calculation.png`) 以及缺少 `https://` 在 R 筆記本及 Rmd 中 janitor URL 上的項目。 #1048 涵蓋這些路徑及其他相關的先前課程路徑；並未將其視為已合併。

### D. 可重現的指令系列及限制

保留的工作階段指令碼記錄了確切的引數及一次性副本的準備方式。以下是指令系列，並不表示每個選用的呼叫都已成功。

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

上述測驗指令在新圖譜上通過；正式環境資產測試通過兩次。文件所述的 `/ml-test/` base-path 建置及瀏覽器路由亦已通過。舊有、凍結的 PR-1089 代理測試框架並非 Vite 的通用測試，亦未有聲稱它通過了新應用程式的測試。

候選項目分類/強化學習執行使用了一次性副本。為免修改共用驗證環境，安裝指令已排除；混合安裝/匯入儲存格保留了其匯入項目。訓練迴圈沒有縮短。最初因略過匯入而出現的 Gym 失敗，以及短預算 Q-learning 逾時，都是測試框架/預算方面的問題；最終完整執行結果另行記錄，並無隱去。

情感分析解答其後在準備好本機公開領域 Project Gutenberg 書籍 1342 並安裝 NLTK `punkt_tab` 資源後，通過全部六個儲存格。該本機測試資料未有提交，亦有別於成功的外部翻譯服務請求；該請求受到了速率限制。

根目錄 npm audit 失敗；R render/核心執行、容器建置、完整酒店評論解答，以及修正後單次統一的全內容重新執行仍未完成。這些缺口令我們不能一概宣稱全部通過，或所有安全問題均已修復。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->