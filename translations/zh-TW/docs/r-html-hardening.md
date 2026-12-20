# 強化產生的 R 課程 HTML

已納入版本控制的 `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
及 `lesson_12.html` 內嵌 Bootstrap 3.3.5 和 jQuery UI 1.11.4 (課程 1–2) 或
1.13.2 (課程 4、11–12)。這些是針對特定問題的本機廠商程式碼修補，並非
上游函式庫升級。現有授權聲明均予以保留。

使用 `.Rmd` 轉譯任何相鄰的 `rmarkdown::render`檔案後，請執行
以下命令，執行位置為儲存庫根目錄 (Node.js 18 或更新版本):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

此命令會處理指令碼中明確列出的五個路徑，並保留
行尾格式、課程內容、樣式、導覽及內嵌的原始碼下載
資料。重複執行不會造成變更。它會在
寫入前驗證所有輸入，拒絕未預期的 Bootstrap 程式碼或缺少/重複的 UI 修補模式，
並以失敗狀態結束，而非默默略過已變更的廠商程式碼套件。
當轉譯工具變更這些套件時，請先檢視新程式碼，再更新
預期的雜湊值或修補模式。Bootstrap SHA-256 指紋會在
將 CRLF 正規化為 LF 後檢查，因此轉譯和檢出時的行尾格式皆可使用。

## 本機修補政策

- UI 分頁會 <strong>先於</strong> 標點符號跳脫反斜線。舊版 UI 的單選按鈕分組
  會直接比較 DOM 名稱，而非將名稱插入選取器，
  並保留現有的表單內及無表單範圍。
- Bootstrap 的 alert、carousel、collapse、dropdown、modal 和 tab 目標
  使用僅限選取器的查詢，而非可處理 HTML 的 jQuery 字串建構方式。
  分頁仍接受現有的 DOM/jQuery 目標。
- Tooltip/popover 的 viewport 和 affix 目標會將字串視為選取器，同時
  保留 DOM、jQuery 和預設 window 目標。Viewport 回呼仍會以
  原始上下文和引數執行一次；字串結果也使用僅限選取器的
  查詢。
- 舊版 UI 定位會將字串 `of` 目標視為選取器，與
  套件中較新的 UI 版本一致。兩個 UI 版本也都會對
  字串 `within` 容器使用僅限選取器的查詢，同時保留 element、window 和 document
  容器。舊版定位對 window/document
  容器使用零偏移量，避免對這些物件呼叫僅適用於元素的 jQuery `offset()` 方法。
- Tooltip 標題及 popover 標題/內容 <strong>僅為文字</strong>, 包括
  來自 DOM 屬性或回呼的值，即使提供了 `html: true` 或 `data-html="true"`
  也是如此。標記會以字面文字顯示。Bootstrap 預設的 tooltip/popover
  範本建構方式維持不變；自訂範本仍視為受信任的程式碼。

這些是縱深防禦變更，針對七項跳脫不完整和三十項
Bootstrap DOM 處理的高嚴重性發現，以及十二項中嚴重性的
viewport、affix 和舊版定位發現。關聯密切的 `within`
容器處理也已強化。在這些靜態頁面中，尚未
確認有攻擊者可控制的輸入路徑。已有防護的現代 UI `of` 處理和
僅含片段識別碼的位置導覽維持不變；其八項警示看似
誤報，並非移除防護程式碼的理由。通過這些檢查
不代表 CodeQL 警示已解決；請重新執行 CodeQL 以
另行確認。此命令不會忽略任何警示。

## 驗證

不需額外相依套件的 Node 測試會檢查實際行內 JavaScript 的語法，將
非廠商程式碼內容與 Git `HEAD`比較，並檢查重複執行及拒絕
未預期輸入的行為。若已安裝 Chrome 或 Edge，測試也會在無頭 Chromium 中執行 **實際
內嵌的廠商指令碼** ，測試危險字串、按字面處理的
選取器/單選按鈕名稱、一般目標導覽、浮動目錄、
tooltip/popover 文字政策、viewport 回呼、affix 選項、定位
目標/容器，以及原始碼下載的檔案名稱/資料。

測試會尋找標準 Windows Chrome/Edge 安裝，或使用
中指定的執行檔 `R_HTML_BROWSER`路徑。若均未找到，瀏覽器測試會明確標示為跳過；
跳過不等於完成瀏覽器驗證。瀏覽器測試程式和隔離的設定檔會
在 `.github\tests` 下建立，並於測試後移除。執行器要求
在 40 秒內取得完整的瀏覽器報告，且只會終止使用
其隔離設定檔的程序，因此背景瀏覽器/當機處理程序不會讓
測試無限期等待。此測試套件不會執行 R、R Markdown 轉譯或 CodeQL
作業。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->