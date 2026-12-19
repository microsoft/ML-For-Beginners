# 儲存庫健康狀況檢視

檢視日期： **2026年12月9日**. 原始基準： `7b31226f1764ee012cdfccd352ddad8de8dc23d9`。其後的修正及候選版本驗證，採用下文逐一識別的分支；本次檢視 <strong>並非</strong> 對所有教學內容進行的單一、完整修正後認證。

本次檢視參照了 `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`，以及 `TROUBLESHOOTING.md`。Sparse checkout 排除了已生成的 `translations/` 及 `translated_images/`。修正只針對英文原始檔；已生成的課程翻譯必須透過 Co-op Translator 重新同步。現有作者、鳴謝、授權資訊及學員練習佔位內容均獲保留。

## 1. 執行摘要

**整體健康狀況：5/10，暫定.** 這是維護人員的判斷，並非統計品質分數。執行、技術準確性、連結、安全驗證及維護自動化，各項評分為1/2：已驗證有實質改善，但上述各方面均未完全排除問題。此分數不應被視為發佈批准。

初始執行紀錄包含 **51個筆記本：20個通過、22個失敗，另有9個因無法使用R而受阻**. 42個Python筆記本中，初始有20個成功執行；原始統計亦包括空白練習。其後的針對性重新執行，驗證了已修復的解答、已還原的入門範本結構、實際的Flask預測、ONNX推論、測驗應用程式，以及Docsify導覽。空白入門範本通過，只能算是剖析器的/執行冒煙測試，並不代表完成了該課程。

已開立9個針對性修正PR。GitHub其後報告9個PR均已合併；這些合併是在本次工作階段執行合併命令以外完成的。所有25個原有的開啟中PR均已接受帶有分支頭保護的檢視；其中兩項執行時檢視在長時間執行完成後更新。原有的7個問題仍然開啟，並附有下文所述的處理決定及擬定留言。

### 尚存的十大風險及待決事項

1. **評估資料洩漏:** 原始來源在訓練/測試資料分割前，便對分類資料進行重採樣。 #1069是實質修正；它與 #1070
2. **合併後的Python驗證已通過，但仍須維護人員檢視。:** 跨語言驗證不完整/9個R筆記本及9個Rmd來源未有執行
3. **或渲染。無法透過Python執行確認R套件相容性及R生成的HTML。:** #舊版強化學習API
4. **1087的Gymnasium解答可執行，但遷移工作仍是現有的功能PR，須待檢視。一次隨機執行的平均回報為190.17；這不足以證明已解決CartPole-v1。:** 尚未解決的安全待辦事項
5. **基準包含26項Dependabot警示及60項程式碼掃描警示。在選定環境中進行的本機審核結果正常，並不能消除這些警示，也不能證明整個儲存庫安全。:** 已生成的R HTML/57項程式碼掃描警示涉及已生成的R HTML/供應商內容。請使用受支援的R工具鏈重新生成並重新掃描；切勿手動修改已打包的
6. **精簡化程式庫。:** 外部資料先決條件
7. **酒店評論解答需要另外取得的Kaggle資料集及衍生檔案。沒有繞過任何驗證、授權或資料集下載先決條件。:** ARIMA語義/小時/張量相容性已修復，但README中的預測期 #座標軸修正仍是獨立的檢視決定。請勿合併 #1065.
8. **1072:** 中額外目標的表格。/尚待處理的連結
9. **最初有29個不同的外部目標回傳404:** 410，另有32個無法驗證。11個已停用的R測驗端點已更換，但未有在單一最終合併版本上重新執行完整連結掃描。/自動化關卡不完整
10. **目前的建置工作流程並未在每個PR中驗證所有Python及:** R解答、資料集先決條件和連結。儲存庫已停用自動合併；本次並未繞過此設定。

### 發佈來源仍使用範本成品

| SLSA輸出連接已修復，但工作流程仍會建立佔位成品。維護人員必須選擇實際的發佈主體，或停用未使用的範本。 | 環境及涵蓋範圍 |
|---|---|
| 範疇 | 量度結果 |
| Python | 隔離的Python 3.11.14環境；在一次性副本中執行來源內容 |
| 已測試的核心技術堆疊 | NumPy 2.4.6、pandas 3.1.2、scikit-learn 1.9.1、seaborn 0.13.2、statsmodels 0.15.0 |
| 其他已測試的執行環境 | Flask 3.1.3、Werkzeug 3.1.9、TextBlob 0.20.1、NLTK 3.10.4、PyTorch 2.15.0、ONNX Runtime 1.32.0 / Node |
| Node 22.23.5 / npm 10.9.9 | `Rscript` R |
| 容器 | 無法使用；Docker的Linux引擎亦不可用。沒有聲稱已建置R 4.x或devcontainer |
| 測驗完整性 | 52個英文測驗ID、156條問題，每條問題剛好有一個答案鍵/連結清單/抽取了1,409個連結出現位置；570個不同的外部URL：509個成功、29個HTTP 404 |
| 410，32個受阻 | 無法驗證；4個確實缺失的內部目標/10 |
| Docsify | 已渲染4.13.1版本；根目錄側邊欄有19個連結；regression-tools課程導覽已渲染，側邊欄有15個連結及測驗ID 9 |

內容檢視/針對失敗、API、評估順序、預測語義及測驗進行技術檢視；並非對每項文字陳述、圖表或作者歸屬進行詳盡的獨立驗證/相依項目

## 匯入清單包括Python輔助工具及筆記本儲存格、Python requirements 清單、兩個npm清單

及鎖定檔，以及R程式庫宣告。下文的數量及已棄用API資料，比假設每個已宣告相依項目都已獨立固定版本或測試更可靠。 **2. 逐課程結果** 此表區分已執行的解答與包含練習的入門範本。 **R受阻/表示R筆記本及相應的Rmd均未獲驗證。** N

A/表示該課程沒有相應筆記本，並不代表其文字已獲獨立認證。 #1097.

| 損壞連結欄統計原始快照中、該課程目錄樹內回傳404 | 410的不同外部目標。數值為零並不排除請求受阻、軟404內容、指向一般測驗首頁的連結或缺失的內部目標。所有26組已評估的英文課程README測驗配對均已修復，並已對照 (上的實際標題進行檢查。/課程) | 執行 / Python | R | 準確性問題 | 限制 |
|---|---|---|---|---:|---|
| 過時API | 損壞連結，基準/處理措施 / 1. ML簡介/N | A | N | 0 | #A |
| 三個測驗概念需要更精確的措辭；沒有聲稱所有ML都在模擬大腦 | 針對性文字檢視未發現已確認的問題/1104更改了四條英文測驗字串 / 2. ML歷史/N | A | N/A | 0 | 未確認有針對性技術缺陷；歷史陳述未有逐項全面核查來源 |
| N | A/測驗連結已修復；後續仍須檢視內容 / 3. 公平性/N | A | N | 0 | #A |
| 負責任AI資源的替代連結已獨立確認可用 | 已停用的資源目的地/1046已檢視；儲存庫政策拒絕自動合併 / 4. ML技術/N | A | N/A | 0 | 未確認有針對性缺陷；並非完整的準確性認證 |
| N | A / 測驗連結已修復 | 5. 回歸工具 | 解答已通過；已還原的入門範本冒煙測試亦已通過 | 1 | #R受阻 |
| 空白入門範本必須保留為練習，不可複製解答內容 | 沒有阻礙Python解答的問題/1096已合併；仍須驗證R / 6. 回歸資料 | Python入門範本 | 解答已通過 | 0 | R受阻 |
| 未確認有新的執行缺陷 / 未發現會阻礙Python的API問題 | 保留解答輸出與初學者練習之間的區分 / 7. 線性 | 多項式回歸 #Python已通過 | R受阻 | 3 | 1057提出的替代方案指向對數轉換部分 #資源連結，並非模型API/已提出多項式錨點的行內建議； |
| 1048涵蓋數個R連結 | 及圖片 / 8. 邏輯回歸 | Python已通過 | R受阻 | 1 | 未確認有新的執行缺陷/已移除的pandas文件目標需要更恰當的替代連結 |
| 保留模型語義；完成R及 | 連結驗證 / 9. UFO網頁應用程式/解答已通過；入門範本冒煙測試亦已通過 | N/A/實際預測 | 完成驗證 | 0 | #修復後的特徵順序測試已通過 #訓練筆記本中仍有未更改的警告 |
| 1096及 | 1100已合併 / 10. 分類簡介 | 解答已通過；亦已使用候選修正重新執行 | R受阻 | 2 | #SMOTE必須在原始資料分割後執行；舊的平衡CSV必須重新生成 |
| 這是評估順序修正，並非單純修正語法 | 1069已檢視；合併後有四次Python解答執行通過 / 11. 第一批分類器 | 基準版本失敗；候選解答已通過 | R受阻 `multi_class` | 3 | #1070 + #移除已棄用的引數時，保留明確的OvR意圖 |
| 移除了 | 1069合併執行已通過；並非獨立的PR分支頭CI / 12. 更多分類器 | 解答已通過；候選版本重新執行亦已通過/R受阻 | 承接分類資料的 | 2 | #評估順序問題 |
| 未確認有獨立的阻礙性API問題 | 1069；R及來源連結仍須驗證 / 13. 應用分類/解答已通過；原生及瀏覽器ONNX推論均已通過 | N | A | 0 | #相同的資料洩漏疑慮；推論冒煙測試並非準確性驗證 `japanese` 現有的瀏覽器CDN執行環境亦已載入模型 |
| 1069已檢視；醬油向量在 | 兩個執行環境中均產生 / 14. 視覺化分群 | 基準版本失敗；修復後的完整解答已通過 | `corr` R受阻 `FacetGrid(size=...)` | 3 | #將相關性分析限制於數值特徵/混合類型；seaborn |
| 1098已合併；數值 | 圖表不變條件已通過 / 15. K-means | 基準版本失敗；修復後的完整解答已通過 | R受阻 `lineplot`測試筆記本錯誤地將連續目標分類；未有刻意重新設計 | 2 | #位置式seaborn/；文字儲存格被標示為Python |
| 1098已合併；肘部 | 集群檢查已通過；測試程式仍須作出建模決定/16. NLP簡介 / N/A | N | A/除Python套件外，亦必須安裝NLTK資源 | 0 | 語料庫 |
| 資源先決條件 | 不要將安裝套件視為安裝語料庫/17. NLP任務 / N/A | N | A/沒有針對純文字範例作出執行方面的聲稱 | 1 | 已停用的外部語料庫 |
| 資源目標 / 挑選合適的資源替代項 | 18. 翻譯 / 情緒分析/基準版本缺少本機文字；在具備先決條件後，六個解答儲存格均已通過 | N `punkt_tab` A | 需要公有領域書籍及 `TextBlob.translate()` ；替代翻譯服務回傳限流訊息 | 0 | #1071/#已移除 |
| ，文字中亦已移除 | 1062已檢視；相依項目的批准狀態仍未公開解決 / 19. 酒店評論 1/入門範本冒煙測試已通過；解答因先決條件而受阻 | N | A | 0 | #需要Kaggle資料集；完整解答未獲驗證 |
| 除資料受阻問題外，未就API作出結論 | 1096已合併；取得獲准使用的資料集後重新執行 / 20. 酒店評論 2/入門範本冒煙測試已通過；三個解答因先決條件而受阻 | N/A | 需要來源 | 0 | #篩選後的酒店資料；輸出準確性未經驗證 |
| 除資料受阻問題外，未就API作出結論 | 1096已合併；完成獲准的資料準備後，執行所有階段 / 21. 時間序列簡介/基準版本失敗；修復後的完整解答已通過，耗時46.25秒 | N | A | 0 | #已確認完全保留26,304列輸入資料 |
| 大寫的小時頻率 | 1101已合併；所有輔助程式副本均已涵蓋 / 22. ARIMA/基準版本失敗；完整相容性解答已通過，耗時581.67秒 | N/A/預測期 | `H` 文字 `as_matrix` | 0 | #座標軸問題仍須另行處理；所報MAPE因執行而異 #頻率、已移除的 #1101已合併； |
| 1072已檢視， | 1065要求作出更改 / 23. SVR/基準版本失敗；解答已通過，耗時45.81秒 | N `x_train, y_train = None`A | 工作筆記本刻意在 `as_matrix`停止；這並非已完成解答的缺陷 | 0 | #已移除 |
| ，採用每小時預設值 | 1101已合併；特徵名稱警告仍然存在 / 24. Q-learning/基準版本失敗；兩個候選解答均已通過 | N | A `np.float`主要版本耗時78.5秒，作業耗時156.9秒；隨機執行的時間及輸出並無確定性保證 | 0 | #已移除 |
| ；README縮排 | 1088已根據最終完整執行證據檢視 / 25. Gym/基準版本失敗；候選完整解答已通過，耗時1,207.9秒 | N/A | 訓練100,000回合；評估平均回報為190.17/100個回合，並非聲稱已解決任務/從Gym遷移至Gymnasium；reset | 1 | #step #render API |
| 1087已檢視；整合 | 1082；桌面介面未檢查/26. 真實應用 / N/A | N | A/未確認有針對性技術缺陷 | 2 | 已停用的部署 |
| 分割資源 | 測驗連結已修復；資源整理仍待處理/額外除錯後記 / N/A | N | A/沒有定義英文測驗配對；不要虛構或重用無關的評估ID | 0 | N |
| 補充：PyTorch 基礎 | 完整 notebook 通過，耗時 18.6 秒 / N/A | 執行成功並不等於已完整認證教學/內容 | 在已測試的 PyTorch 中沒有阻塞性 API | 請參閱根目錄清單 | 與 26 個傳統機器學習評估項目分開保留 |

全部 27 個課程/附錄 README 檔案均有作業/挑戰題/審閱或知識檢查標記。此結構檢查並不能證明各項練習的質素或完整性。根目錄導覽列出 25 個編號課程及兩個附錄，而儲存庫則描述有 26 個經評估的課程；請釐清此處的呈現方式，但不要更改作者署名或虛構評估項目。

### 應用程式檢查

Flask 修復包含十項重點測試，使用從實際解決方案 notebook 訓練的模型，並在臨時資料目錄中進行。測試涵蓋有效的/重新排序的/小數特徵、精確基數、缺少/多餘/重複/非數值/非有限/及超出範圍的輸入、包含邊界值、從其他工作目錄定位模型、缺少模型時的指引，以及非除錯模式下直接啟動。舊版已追蹤的 pickle 並未被取代，也沒有被當作可移植模型呈現。

應用於分類的 ONNX 模型已在 ONNX Runtime 1.32.0 中載入，並對形狀為 `thai` 的 float32 零向量煙霧測試輸入傳回 `(1, 380)`。實際的瀏覽器應用程式亦載入了其 CDN 執行階段/模型：選取醬油後得到 `japanese`，與設定特徵 327 的原生推論結果相符。未選取任何項目時，顯示了預期的驗證訊息，且沒有記錄到推論錯誤。這些是載入、/輸入/輸出及 UI 煙霧測試，並非準確度或所有輸入組合的驗證。

## 3. 問題分類

已透過 `gh issue list --state open --limit 500` 及結構化欄位擷取全部七個未結案問題。以相關的原始基準檢視，七個問題均有效；沒有任何問題被暗中以過時為由結案，或僅因為有候選 PR 就標記為已修復。

以下留言均為草稿，並未張貼至問題討論串。標籤是建議，並非聲稱已套用標籤。這些公開問題留言不應包含任何漏洞資訊。

| # | 標題 | 類別 | 重現 / 狀態 | 建議動作 |
|---|---|---|---|---|
| #1084 | 作業資料集連結已失效 (Poetic license / Emily Dickinson) | 連結失效 / 資料前置條件 | 有效；PoetryDB 替代端點傳回 446 首詩，且本機情緒分析煙霧測試通過 | 連結 #1085；維護者審閱，合併後結案/已確認 |
| #1081 | 8-強化學習/2-Gym 已過時 | 錯誤 / 相依性 | 舊版 API 錯誤仍存在； #1087 候選版本可完整執行 | 整合 #1087/#1082；不要自動合併遷移 |
| #1063 | 7-時間序列/2-ARIMA 錯誤 | 內容 / 預測正確性 | 有效的預測期/繪圖問題，與已修復的 pandas 相容性無關 | 審閱 #1072；優先於 #1065；在確認語意修正前保持未結案 |
| #1061 | 找不到 translate 函式：textblob | 錯誤 / 已移除的 API | 在目前的 TextBlob 中仍有效；建議的替代方案遭遇速率限制 | 整合 #1071/#1062；相依性決策仍屬內部事宜 |
| #1059 | multi_class 教學中使用的項目在 sklearn 1.5 已棄用 | 錯誤 / 已移除的 API | 目前的解決方案失敗；明確指定 OvR 的候選版本通過 | 審閱 #1070 與 #1069；優先於 #1060 |
| #1056 | 多項式回歸範例連結已過時 | 連結失效 | 有效；建議的新頁面可解決問題，但其子章節有誤 | 在 #1057 套用行內建議；適合作為小型文件工作，目前已有進行中的 PR |
| #1055 | SMOTE 在 train_test_split 污染評估結果之前 | 內容 / 評估正確性 | 有效；合成樣本不得納入測試分佈 | 審閱 #1069，重新產生資料並審閱指標；不適合作為建模改動的入門好議題 |

**給 #1084:** 的草稿：「感謝您回報此問題。作業所用的語料庫連結需要更換。我已檢查 #1085 中建議的 PoetryDB 端點：JSON 會提供標題和詩句，而儲存的/TextBlob 情緒分析範例亦可執行。請審閱這項範圍明確的替換；在作業更新合併並確認之前，請保持此問題未結案。」

**給 #1081:** 的草稿：「已根據目前的相依套件確認。完整的 #1087 解決方案目前可透過 Gymnasium 執行，包括 100,000 個訓練回合，以及在無頭環境中輸出 GIF。這只驗證了執行，不代表任務已成功解決或桌面渲染正常。請整合重疊的 #1082 改動，並只在遷移經審閱及合併後結案。」

**給 #1063:** 的草稿：「已確認。 #1101 中的相容性修復本身並未解決 README 中的預測目標和繪圖語意問題。 #1072 已處理這些疑慮； #1065 則為三步預測期加入了額外目標。請驗證預測期 1 和 3，並確保 README 與解決方案保持一致，然後才結案。」

**給 #1061:** 的草稿：「已確認：目前的 TextBlob 已不再提供 translate(). #1071 提供了獨立的翻譯相依套件，而 #1062 則令舊呼叫無法執行。審閱期間，線上替代方案請求遭遇速率限制，因此不能聲稱已完成全面驗證。請先確定受支援的可選服務方案，再結案。」

**給 #1059:** 的草稿：「已在目前的 scikit-learn 環境中確認。套用 #1070，以及 #1069 中獨立的評估順序修正後，四個 Python 分類解決方案均可執行。這是合併套用修補程式的證據，並非各 PR 分支獨立通過 CI。請審閱明確的 OneVsRestClassifier 改動，而不要保留已過時的主要呼叫。」

**給 #1056:** 的草稿：「已確認。 #1057 中建議的替代頁面確實存在，但其片段指向對數轉換，而非多項式範例。行內建議現已指向有效的 polynomial-regression-examples 章節。請套用這項針對性修正，並讓產生的翻譯從英文重新同步。」

**給 #1055:** 的草稿：「已確認。重採樣後才分割資料會損害評估分佈。 #1069 將重採樣移至訓練資料；搭配 #1070 後，四個 Python 解決方案 notebook 均可執行。請重新產生原始未平衡的清理後 CSV，而不要重用先前已平衡的產物，並在結案前審閱最終保留資料的指標。」

## 4. PR 審閱

原始清單使用了 `gh pr list --state open --limit 200`。全部 25 個現有 PR 均已就範圍、分支最新修訂、檢查、CLA、衝突、合併狀態、產生的翻譯及存在時間進行審閱。只有在確認 PR 於檢視的最新修訂仍處於開啟狀態後，才張貼審閱；錯誤的多項式錨點亦已透過 GitHub 真正張貼行內建議。/以下 CI 欄列出 GitHub 在所記錄快照中回報的檢查項目。CLA 或 CodeQL 檢查通過並不代表 notebook 已執行。原始合併中繼資料顯示可合併但仍需審閱；之後的清單回應有時會傳回

，但這並不能證明衝突或審閱要求已解除。/，這並不能證明衝突或審閱要求已解除。 `UNKNOWN`，這並不能證明衝突或審閱要求已解除。

存在時間及不活躍日數均以 UTC 日曆日計算，截止日期為 2026 年 12 月 9 日，並使用張貼這些審閱前擷取的建立及更新時間。這些並非按經過時數計算，也不代表應自動結束其他有效修正。/建立及更新時間

<!-- PR_TABLE -->

| # | 標題 | 存在時間 / 不活躍日數 | CI 快照 | 風險 | 決定 / 實際審閱 |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] 修正 1-QLearning 中已移除的 np.float 及縮排錯誤 | 8 / 8 | 授權/CLA：成功 | 課程功能改動 | 候選版本完整通過；人工審閱； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] 將 2-Gym 課程從舊版 Gym 遷移至 Gymnasium | 8 / 8 | 授權/CLA：成功 | 功能遷移；學習結果具非確定性 | 候選版本完整通過；整合 #1082；人工審閱； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] 修正 pandas 3 中每小時資料的載入問題 | 8 / 8 | 授權/CLA：成功 | 相容性測試涵蓋部分情況 | 建議結案；已由已合併的版本取代 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | 為 NLP 情緒分析作業恢復可下載的詩歌語料庫 | 13 / 13 | 授權/CLA：成功 | 小型資料資源文件改動 | 端點/已檢查本機情緒分析；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] 更新分群 README 程式碼 | 19 / 19 | 授權/CLA：成功 | 工作流程範圍不一；notebook 無效 | 要求修改；拆分/移除已被取代的改動； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | 將 Gym 範例遷移至 Gymnasium | 31 / 18 | 授權/CLA：排隊中 | 重疊的功能遷移 | 與 #1087 整合；未執行不同的分支最新版本； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | 雜項(國際化)：將翻譯與最新來源變更同步 | 33 / 32 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；授權/CLA：排隊中；CodeQL：成功 | 產生的翻譯；不在編輯範圍內 | 由翻譯維護者審閱；不自動合併； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] 修正 ARIMA 預測目標及繪圖軸 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 預測正確性 | 建議驗證預測期/及繪圖；人工審閱； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] 替換已移除的 TextBlob 翻譯 API | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 新服務/相依套件；執行階段速率限制 | 已提出修改建議；相依套件決策尚待內部處理； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] 替換已棄用的 LogisticRegression multi_class 參數 | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 已移除的 API；保留 OvR 語意 | 合併後的 Python 執行測試通過；人工審閱； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] 僅在分割訓練及測試資料後套用 SMOTE | 33 / 0 | 分析 (動作)：成功；分析 (javascript-typescript)：成功；分析 (python)：成功；CodeQL：成功；授權/CLA：成功 | 評估資料洩漏 / 指標 | 合併後的 Python 執行測試通過；人工審閱；/審閱； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | 修正 ARIMA 課程的輸出表格及繪圖 | 33 / 33 | 授權/CLA：成功 | 第四個目標有誤 | 要求修改；優先選用 #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] 修正 3-Translation-Sentiment 中的 TextBlob translate 範例 | 35 / 33 | 授權/CLA：成功 | 練習仍無法執行 | 與 #1071; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | 修正： multi_class 參數已棄用錯誤 | 38 / 32 | 授權/CLA：成功 | 仍保留過時的主要呼叫 | 要求修改；優先選用 #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | 修正失效的多項式回歸範例連結 (#1056) | 41 / 33 | 授權/CLA：成功 | 指向錯誤的子章節 | 要求修改；已張貼行內替換建議； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | 網頁應用程式 | 57 / 33 | 授權/CLA：排隊中 | 未整合且無關的根目錄專案 | 建議結案或另行提交範圍明確的提案； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | 透過恢復有效 JSON 結構修正空白 notebook (#1010) | 62 / 33 | 授權/CLA：排隊中 | 已完成的解答取代了學習者練習 | 建議結案；已由 #1096; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] 修正 R 解決方案 notebook 中失效的圖片路徑及連結 | 63 / 33 | 授權/CLA：成功 | R 原始碼中的文件連結 | 建議重新套用基礎版本；無法渲染 R； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | 將 STAT 501 多項式回歸範例連結指向目前的頁面 | 72 / 33 | 授權/CLA：成功 | 產生的翻譯；指向錯誤的子章節 | 要求修改；整合英文修正； [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] 替換已下架的 Microsoft Responsible AI 連結 | 72 / 26 | 授權/CLA：成功 | 簡單的資源連結改動 | 有條件自動合併遭拒；由維護者決定； [留言](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | 修正已棄用的 pandas as_matrix 用法 | 88 / 33 | 授權/CLA：成功 | 部分/重複的輔助函式改動 | 建議結案；已由 #1101; [留言](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] 將 GitHub Codespaces 快速入門及課程路線圖加入 README | 88 / 33 | 授權/CLA：成功 | 大幅新增設定內容/路線圖 | 建議拆分/釐清需求；負責人審閱； [評論](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | 修正(文件)：更新 2-Regression tools notebook 的文字格式 | 90 / 33 | 授權/CLA：排隊中 | 以實作範例取代入門範例 | 建議關閉；已被取代 #1096; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | 將 as_matrix() 替換為 to_numpy() 以支援陣列 | 121 / 33 | 授權/CLA：成功 | 重複的中央 helper 變更 | 建議關閉；已被取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | 將 as_matrix() 替換為 to_numpy() 以確保相容性 | 121 / 33 | 授權/CLA：成功 | 僅限單一本機 helper | 建議關閉；已被取代 #1101; [評論](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### 合併操作

唯一一次合併嘗試受限於 `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`，並在確認其範圍有限及替代目的地後才進行。GitHub 拒絕了該操作，因為此儲存庫未啟用自動合併。之後沒有立即合併、改用其他合併 API、強制推送或繞過保護措施。

本次工作階段沒有自動合併主要版本遷移、工作流程變更、產生的翻譯 PR 或實質模型變更。GitHub 其後回報新開的修正 PR 已合併；其目前狀態列於下方，但不會將這些外部合併操作歸功於本次審閱。

## 5. 安全性調查結果及限制

敏感的掃描器記錄及適用性研究保存在私人工作階段產物中。沒有在公開問題中提交漏洞詳情。面向 MSRC 的私人分流草稿 <strong>並非</strong> 已提交的安全公告，亦不表示掃描器結果已驗證為可利用的漏洞。

基準狀態共有 **26 個未處理的 Dependabot 警示** (3 個嚴重、8 個高、13 個中、2 個低), **60 個未處理的程式碼掃描警示** (43 個高、17 個中)，而擷取的 API 回應中沒有傳回秘密掃描警示記錄。不同掃描器的數目可能重疊，不應相加為可利用漏洞的獨立總數。秘密掃描回應為空，並不能證明歷史記錄中不存在秘密。

| 嚴重程度 | 範疇 | 調查結果 / 證據狀態 | 修正或後續行動 | PR |
|---|---|---|---|---|
| 嚴重 / 高 / 中 / 低，掃描器指派 | 依賴項警示 | 基準有 26 項警示；尚未確定整個儲存庫受影響的情況及是否已全部解決 | 重新掃描已合併的依賴圖；私下分流處理其餘按清單檔案而異的警示 | #1102 取代的是測驗依賴圖，並非儲存庫中的所有依賴項 |
| 高 / 中，掃描器指派 | 程式碼掃描 | 基準有 60 項警示；其中 57 項涉及產生的 R HTML/供應商內容 | 使用受支援的 R 工具鏈重新產生並再次掃描；私下評估其餘第一方記錄 | 不會一概駁回，亦不會手動修補縮小版程式庫 |
| 依賴項審核發現，並非聲稱存在可利用漏洞 | 測驗 npm 依賴圖 | 原始審核：41 項發現；新的鎖定依賴圖：回報為零 | 乾淨安裝、建置、lint、指定測試及完整瀏覽器檢查均已通過 | #1102 |
| 低，強化措施 | 現有工作流程權杖範圍 | 鎖定/SLSA 建置未明確指定最低權限範圍 | issue-lock 工作僅限寫入問題；建置預設改為唯讀；保留現有來源證明權限範圍 | #1103 |
| 低，正確性 / 完整性 | 來源證明工作流程輸出 | 雜湊步驟輸出的鍵與工作輸出的接收端所用鍵不同 | 連接輸出的 `digests` 鍵，並驗證實際檔案雜湊 | #1103；實際發佈項目的主體仍需決定 |
| 強化措施，未確定存在遠端漏洞 | 本機 Flask 教學 | 輸入/設定/除錯行為不穩定；觀察到的只有受信任的本機模型載入 | 具名且有限的/經範圍檢查的特徵、明確錯誤訊息、確定性的模型路徑，以及非除錯模式啟動 | #1100 |
| 適用性未確認 | 僅供選用的驗證依賴項 | 歷史安全公告的開放式版本範圍造成額外警示；未確認較新版本具有惡意 | 已移除新增項目，沒有抑制安全公告；還原後的環境審核回報為零；保留私人跟進事項 | 本次審閱沒有加入該實驗帶來的新依賴項 |
| 未驗證 | 根目錄 PDF 工具 | 透過已設定及直接連線的登錄檔嘗試執行 root npm audit 均失敗，錯誤為「must provide string spec」 | 修復/分別重現該審核/工具依賴圖；這並非乾淨結果 | 維護人員跟進 |

所檢查的五個現行工作流程均已使用以 commit SHA 固定的 action。透過有界限的原始碼審閱，未發現 `pull_request_target` 使用不受信任的事件運算式，或將其直接插值至 shell 指令中。這並非對未來工作流程變更或第三方 action 內部實作的全面保證。

最終隔離環境的 `pip-audit` 報告顯示已知漏洞為零 <strong>是在移除僅供選用的驗證依賴項之後</strong>. 這不能證明先前的執行安全、確認產物來源、審核所有可能的學員安裝情況，亦不能取代 GitHub 警示分流。繼續處理不受信任的依賴項前，請重新建立一次性驗證環境。

### 安全審閱摘要格式

以下已確認的強化措施觀察屬低嚴重程度；它並非新近證實可利用的漏洞。僅由掃描器產生的記錄與此源碼層面的觀察分開處理。

| # | 嚴重程度 | 檔案 | 行數 | 漏洞 | 可信度 |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ 低 | `.github/workflows/lock.yml` | 10–11，已修正權限範圍 | 未明確指定最低權杖權限範圍；已修正 | 10/對設定方面的觀察為 10 |

維護人員在審閱期間選取了「修復所有問題」。上述範圍明確的修正已實施；未解決的掃描器適用性、R 重新產生及環境資格確認事項仍明確列為待處理，而非被描述為已修復的漏洞。

## 6. 已開啟的修正 PR

每項修正均使用獨立分支/主題，並保留儲存庫完整的翻譯 PR 範本及 N/A 語境。英文測驗原始碼位於 `quiz-app/src/assets/translations/en.json` 並非產生的根目錄翻譯。

以下狀態是即時快照，並非對未來狀態的承諾。完整證據及其餘限制載於各 PR 內文；應更新報告，而非默默將所有後續儲存庫變更都視為本次審閱的一部分。

<!-- FIX_PR_TABLE -->

| PR | 主題 | 目前狀態 | 驗證 |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | 還原四個有效的空白入門 notebook | 已合併 | 四項 nbformat/連結/nbconvert 冒煙測試 |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | 為 26 組英文 README 測驗配對加入連結 | 已合併 | 52 個即時標題/ID；精確的純內容允許清單 |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Clustering pandas/seaborn 相容性 | 已合併 | 兩份完整解答及繪圖/叢集不變條件 |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | 修復英文 R 原始碼中的舊測驗連結 | 已合併 | 14 個檔案 / 22 項替換；11 個即時端點標題 |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask 預測輸入及本機設定 | 已合併 | 10 項使用實際模型的回歸測試 |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | 時間序列 helper/載入器相容性 | 已合併 | 五個 helper、三項指定測試、三份完整解答 |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | 測驗 Vue/執行階段/建置一致性 | 已合併 | 乾淨安裝、審核、測試/lint/建置及完整 DOM 檢查 |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | 工作流程權限範圍及來源證明輸出 | 已合併 | 實際 Bash 雜湊管線及 YAML/固定版本不變條件 |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | 入門英文測驗準確性 | 已合併 | 僅四處字串；測驗完整性/lint/建置 |

主要結果檢查：

- 四個零位元組入門檔已變成有效的空白 format-4 notebook。四個檔案均通過 nbformat 及 nbconvert 冒煙測試；沒有將已完成的解答或外部資料集複製到練習中。
- 所有 52 個經評估的英文 README 測驗端點均回傳 HTTP 200 **並顯示預期的測驗 H1**, 而不只是 SPA 後備頁面。R 原始碼後續修正涵蓋 14 個檔案中的 22 項替換，並檢查所有 11 個不同的端點標題；此項工作沒有聲稱已執行 R。
- 修復數值相關性、現代 seaborn 及儲存格類型問題後，兩份分群解答均已執行。已檢查 10 個非遞增的 elbow 值及完整的三叢集指派。
- 所有五個時間序列載入器/helper 均保留精確的每小時數值及張量不變條件，包括多個 horizon。三份完整解答均已通過；現有的特徵名稱/協方差/警告篩選限制已記錄於 #1101.
- 最終測驗正式版 DOM 檢查完成全部 52 個英文測驗、156 次正確答案點擊、52 次錯誤答案回饋檢查、七種語言各一個測驗、路由重設、法文語言直接初始化、繼承鍵語言回退及未知路由呈現。子目錄部署亦以正確的 router/資源基底呈現法文內容。
- 其後四處字串的測驗準確性修正通過完整性測試、lint 及建置。不得錯誤聲稱此前的 52 個測驗瀏覽器檢查是在這些後續措辭修改後執行。

## 7. 維護人員決策及後續工作

本次審閱沒有默默關閉問題、刪除其他貢獻者的分支、改動作者身份/或授權，亦沒有手動編輯產生的翻譯。其餘項目屬於實際的驗證/及負責權限限制，並不表示缺少的先決條件必然是程式碼缺陷。

下一輪資格確認應在已審閱的修正合併後，使用單一整合版本進行。不要把不同分支、環境、資料集及執行政策的結果相加，得出全項通過的新總結。

| 決策 / 工作 | 所需結果 |
|---|---|
| 分類建模 | 審閱 #1069/#一併審閱 1070，重新產生未平衡的來源 CSV，重新執行 Python 和 R，並評估保留資料指標 |
| ARIMA 語義 | 審閱 #在 #1101 後審閱 1072；測試 horizon 1/及 3 和繪圖；只有達成共識後才關閉錯誤的額外目標替代方案 |
| 強化學習遷移 | 整合 #1087/#1082，檢查桌面呈現方式，記錄非確定性的學習效能；另行考慮 #1088 |
| 翻譯練習 | 在私下審閱依賴項並處理速率限制後，選擇受支援的選用服務/依賴項；整合 #1071/#1062 |
| R 工具鏈 | 提供 R 4.x、CRAN 套件及 R Jupyter kernel；執行九個 R notebook 並呈現全部九個 Rmd 原始碼 |
| 產生的 R HTML | 重新產生並再次掃描；私下保留掃描器適用性證據 |
| 酒店資料集 | 按其條款取得資料、產生先決的篩選檔案，然後執行所有酒店評論階段 |
| 缺少內部/資源連結 | 審閱 #1048，套用 #1057 的內嵌修正，並整理附錄所列其餘外部資源 |
| 評核結構 | 決定是否評核除錯；釐清 25 個編號課程加附錄與 26 項評核呈現方式之間的差異；刻意同步本地化測驗原始碼 |
| 發佈/PDF 工具 | 以實際產物取代 SLSA 佔位主體，或移除未使用的範本；重現根目錄 PDF 建置/審核，然後才宣稱支援該功能 |
| 合併政策 | 維持現行禁止政策，或透過儲存庫的正常政策明確啟用自動合併；絕不可繞過政策 |
| 內容完整性 | 完成獨立的圖表/文字/撰寫/Python-R 可用性審閱；結構標記掃描及執行並不能證明所有說明均正確 |

### 建議的 CI，尚未實作或合併

提出獨立 PR/每週資格確認工作流程，位於 `pull_request` 並設定每週排程、唯讀預設權限、以 SHA 固定的 action、有限並行數/逾時設定及上傳失敗證據。該工作流程應執行測驗乾淨安裝/測試/lint/建置及產生的資產檢查、連結檢查、透過 nbconvert 執行已完成的 Python 解答，以及 R notebook/和已設定 R 4.x 工作的 Rmd。

將入門範本佔位內容與已完成解答分開分類。明確列出外部資料集需求，並使用獲准的快取測試資料或專用資料支援工作；絕不可藉由略過失敗程式碼儲存格、全域停用警告，或默默改用其他資料集，製造全綠結果。不得在 fork PR 執行時使用憑證及受限制資料集。此整合工作流程僅屬提案； #1103 修改兩個現有工作流程，並非此建議的新檢查關卡。

## 證據及依賴項附錄

機器可讀證據保存在私人工作階段產物中：基準盤點、全部 51 項 notebook 結果/執行時間/記錄、擷取的連結結果、最終瀏覽器結果、候選 PR 執行結果、工作流程雜湊檢查、依賴項版本/過時結果及已發布的審閱 ID。原始安全警示 JSON、私人安全公告備註及下載的語料資料 <strong>並未</strong> 隨本報告提交。

以下產生的章節只列出非敏感的執行/依賴項/及連結證據。被阻止或失敗的檢查會如實保留，不會以看似成功的摘要取代。

<!-- GENERATED_EVIDENCE -->

### A. 依賴項清單及版本決策

以下 Python 匯入項目在適用情況下均對應至發佈套件。標準程式庫及儲存庫本機模組會分開列出；詞法層面的匯入清單無法找出所有可能的動態載入依賴項。已安裝版本描述的是隔離的審閱環境，並非已提交且通用的鎖定檔。

機器可讀的 [依賴項清單](../../REVIEW_DEPENDENCIES.json) 包括各來源匯入項目/與 R 套件的對應、兩個 npm 鎖定檔中的所有項目 (不含登錄檔憑證/URL)、直接清單檔案、requirements 及隔離的驗證環境。鎖定檔 SHA-256 值會將該清單與所檢查的檔案綁定。

| 匯入的根模組 | 發佈套件 / 已安裝版本 | 來源檔案 |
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

在範圍內找到的唯一已追蹤 Python 需求檔案是 `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`，全部均未固定版本。其他課程依賴指示/匯入，而非完整的共用鎖定檔。

**R 直接套件清單:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`。版本/及過時狀態在沒有 R 的情況下未有核實；由這些集合套件安裝的相依套件在此亦沒有個別固定版本。

| npm 清單檔 | 直接相依套件 | 已宣告範圍 |
|---|---|---|
| `package.json` (開發相依套件) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (相依套件) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (相依套件) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (相依套件) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (開發相依套件) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (開發相依套件) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (開發相依套件) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (開發相依套件) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (開發相依套件) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (開發相依套件) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (開發相依套件) | `vue-eslint-parser` | `^10.0.0` |

已清點根目錄及測驗鎖定檔。根目錄的 PDF 清單檔宣告了 docsify-to-pdf 0.0.5；登記庫亦回報 0.0.5 為最新版本，但這並不能證明其傳遞相依套件圖或 PDF 執行是安全的。其稽核失敗仍未解決。

| npm outdated 回報的測驗相依套件 | 目前版本 | 所需版本 | 登記庫最新版本 |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/未採用 compiler 3.6 RC 及 Vue I18n 12 alpha。Router 5 和 ESLint 10 是其他主要版本候選項目，並未在未明確說明的情況下升級，也沒有被列作已由 Router 4 / 及 ESLint 9 驗證。所有現有的已宣告版本範圍均符合要求。唯一被回報為過時的已安裝 Python 套件是 mpmath 1.3.0（相較於 1.4.1）；已安裝的 SymPy 要求 `mpmath>=1.1.0,<1.4`，因此盲目升級會違反該限制。

**已棄用/已重現的已移除介面:** sklearn `multi_class`；pandas 每小時 `H` 及 `as_matrix`；NumPy `np.float`；混合類型 `corr`；seaborn `FacetGrid(size=...)` 及位置式 `lineplot`；TextBlob `translate`；舊版 Gym reset/step/render 合約。在檢視過的英文時間序列原始碼中沒有 `mean_squared_error(squared=...)` 呼叫，因此沒有作出臆測性的替代。

**瀏覽器/CDN 相依套件:** 執行時觀察到 Docsify 4.13.1。料理 HTML 引用 ONNX Runtime Web 1.9.0。實際的瀏覽器應用程式載入了該執行環境/模型，拒絕空白選擇，並針對醬油回傳 japanese，與原生 ONNX 推論相符。這些冒煙測試並不能證明所有組合、準確度、CDN 完整性或未來瀏覽器版本的支援情況。

### B. 原始 Notebook 執行記錄

這些是原始基準結果，並非獨立修正後重新統計的總數。執行時間為每個 Notebook 程序的測量值，不能相加視為總實際耗時。

| Notebook | 基準結果 | 秒 |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | 失敗 | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | 因無法使用 R 而受阻 | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | 通過 | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | 通過 | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | 因無法使用 R 而受阻 | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | 通過 | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | 通過 | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | 因無法使用 R 而受阻 | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | 通過 | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | 通過 | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | 因無法使用 R 而受阻 | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | 通過 | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | 失敗 | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | 通過 | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | 通過 | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | 因無法使用 R 而受阻 | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | 通過 | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | 通過 | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | 因無法使用 R 而受阻 | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | 失敗 | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | 通過 | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | 因無法使用 R 而受阻 | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | 通過 | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | 通過 | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | 通過 | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | 通過 | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | 因無法使用 R 而受阻 | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | 失敗 | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | 通過 | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | 因無法使用 R 而受阻 | - |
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

亦已清點九個 Rmd 原始碼，但沒有將其轉譯。原始錯誤、警告及已執行副本仍屬內部資料。部分原始 Notebook 會在內部抑制警告，因此警告捕捉並不全面。Windows/Jupyter 事件迴圈提示及非致命模型警告，並未被重新標示為已成功處理棄用問題。

### C. 回傳 404 的外部目標/基準時為 410

HTTP 狀態只是快照，並不能證明目標已永久停用。網址以程式碼形式顯示，避免本證據附錄將已知無效的目的地呈現為建議的學習連結。十一個已退役的 R 測驗目標已在 #1099 中取代；其餘基準目標仍需整理及/重新驗證。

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

四個遺漏的內部參照，是兩個回歸測試 R 筆記本的圖片路徑 (`../images/slope.png`, `../images/calculation.png`) 以及 janitor URL 上遺漏的內容 `https://` （位於 R 筆記本和 Rmd 中）。 #1048 涵蓋了這些路徑及相關的先前課程路徑；並未將其視為已合併。

### D. 可重現的指令系列及其限制

保留的工作階段指令碼記錄了確切的引數及可丟棄副本的準備方式。以下列出的是指令系列，並非聲稱每個可選呼叫都已通過。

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

上文的測驗指令已在新圖表上通過；正式環境的資產測試亦通過了兩次。已記錄的 `/ml-test/` 基礎路徑建置和瀏覽器路由亦已通過。舊有、凍結的 PR-1089 代理測試框架並非 Vite 的通用測試，亦未有聲稱新應用程式已通過該測試。

候選項分類/強化訓練的執行使用了可丟棄副本。為避免修改共用的驗證環境，已排除安裝指令；混合安裝的/匯入儲存格保留了其匯入項目。訓練迴圈沒有縮短。最初因略過匯入而導致的 Gym 失敗，以及 Q-learning 短時間預算逾時，都是修正過的測試框架/預算問題；最終完整執行的結果另行記錄，並未抹去。

情緒分析解答其後在準備好本機公有領域的 Project Gutenberg 書籍 1342，並安裝 NLTK `punkt_tab` 資源後，六個儲存格全部通過。該本機測試資料並未提交，亦不同於成功的外部翻譯服務請求；後者受到速率限制。

根目錄的 npm audit 失敗；R 渲染/核心的執行、容器建置、完整的酒店評論解答，以及修正後一次性統一重跑所有內容，仍未完成。這些缺漏意味著不能籠統聲稱所有項目均已通過，或所有安全問題均已修正。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->