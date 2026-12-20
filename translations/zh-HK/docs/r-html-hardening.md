# 強化產生的 R 課程 HTML

已簽入的 `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
和 `lesson_12.html` 內嵌 Bootstrap 3.3.5 和 jQuery UI 1.11.4 (第 1–2 課) 或
1.13.2 (第 4、11–12 課)。這些是本地、針對性的供應商修補程式，並非
上游程式庫升級。現有授權聲明會予以保留。

呈現任何相鄰的 `.Rmd` 檔案並 `rmarkdown::render`後，執行
以下指令（從儲存庫根目錄執行） (Node.js 18 或更新版本):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

指令會處理指令碼中列出的五個明確路徑。它會保留
換行符號、課程內容、樣式、導覽，以及內嵌的來源下載
資料。重複執行不會作出任何變更。指令會先驗證所有輸入才
寫入，並拒絕不符合預期的 Bootstrap 程式碼或缺少的/重複 UI 修補模式，
而且會以失敗狀態結束，不會在供應商套件有所變更時靜默略過。
呈現工具變更這些套件時，請先檢視新程式碼，再更新
預期雜湊或修補模式。Bootstrap SHA-256 指紋會在將 CRLF 正規化為 LF 後檢查，
因此呈現和取出版本庫時使用的換行符號都適用。

## 本地修補政策

- UI 分頁會在 <strong>標點符號</strong> 之前跳脫反斜線。舊版 UI 單選按鈕分組會
  直接比較 DOM 名稱，而不會將其插入選擇器，
  同時保留現有的表單及非表單範圍。
- Bootstrap alert、carousel、collapse、dropdown、modal 和 tab 目標會使用
  僅限選擇器的查找方式，而非可處理 HTML 的 jQuery 字串建構方式。
  分頁仍接受現有的 DOM/jQuery 目標。
- Tooltip/popover viewport 和 affix 目標會將字串視為選擇器，同時
  保留 DOM、jQuery 和預設 window 目標。Viewport 回呼仍會以原有的 context 和引數
  執行一次；字串結果亦會使用僅限選擇器的
  查找方式。
- 舊版 UI 定位會將字串 `of` 目標視為選擇器，與
  較新版的內嵌 UI 版本一致。兩個 UI 版本也都會對字串
  容器 `within` 使用僅限選擇器的查找方式，同時保留元素、window 和 document
  容器。舊版定位在 window/和 document
  容器中使用零偏移量，避免對這些物件呼叫僅適用於元素的 jQuery `offset()` 方法。
- Tooltip 標題和 popover 標題/內容只會作為 <strong>純文字</strong>, 處理，包括
  來自 DOM 屬性或回呼的值，即使提供了 `html: true` 或 `data-html="true"`
  也一樣。標記會以原樣文字顯示。Bootstrap 預設的 tooltip/popover
  範本建構方式會予以保留；自訂範本仍視為可信任程式碼。

這些是縱深防禦變更，針對七項跳脫不完整問題和三十項
Bootstrap DOM 處理高嚴重性發現，以及十二項中嚴重性的
viewport、affix 和舊版定位問題。與此密切相關的 `within`
容器處理也已加強。這些靜態頁面中沒有確認存在任何由攻擊者控制的輸入路徑。
已設有防護的現代 UI `of` 處理方式，以及
僅限片段的網址導覽均維持不變；相關的八項警示似乎是
誤報，而非移除保護程式碼的理由。通過這些檢查
並不代表 CodeQL 警示已解決；請另外重新執行 CodeQL
以確認。此指令不會忽略任何警示。

## 驗證

不依賴外部套件的 Node 測試會檢查實際內嵌 JavaScript 的語法、比較
非供應商內容與 Git `HEAD`的差異，並檢查重複執行及拒絕
不符合預期的輸入。若已安裝 Chrome 或 Edge，測試亦會在無頭 Chromium 中執行 **實際的
內嵌供應商指令碼，測試危險字串、原樣呈現的** 選擇器
單選按鈕名稱、一般目標導覽、浮動目錄、/tooltip
popover 文字政策、viewport 回呼、affix 選項、定位/目標、
容器，以及來源下載檔案名稱/資料。/測試會尋找標準的 Windows Chrome

或 Edge 安裝，亦可使用可執行檔/路徑（位於
）。如果找不到瀏覽器，測試會明確略過； `R_HTML_BROWSER`略過不代表已完成瀏覽器驗證。瀏覽器測試工具及隔離設定檔會
在
下建立，並於完成後移除。執行程式要求在 40 秒內收到 `.github\tests` 完整的瀏覽器報告，並只會終止使用其隔離設定檔的程序，因此背景瀏覽器
崩潰處理程序不會令
測試無限期等待。/這套測試不會呼叫 R、R Markdown 呈現或 CodeQL。
這套測試不會呼叫 R、R Markdown 呈現或 CodeQL。
這套測試不會呼叫 R、R Markdown 呈現或 CodeQL。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->