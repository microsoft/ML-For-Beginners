# 為產生的 R 課程 HTML 加固

已納入版本控制的 `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
及 `lesson_12.html` 內嵌 Bootstrap 3.3.5 和 jQuery UI 1.11.4 (課程 1–2) 或
1.13.2 (課程 4、11–12)。這些是本地的針對性供應商程式庫修補，而非
上游程式庫升級。現有的授權聲明予以保留。

在完成任何相應 `.Rmd` 檔案的 `rmarkdown::render`後，執行
從儲存庫根目錄執行以下命令 (Node.js 18 或更新版本):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

此命令會處理指令碼中列出的五個明確路徑。它會保留
換行符號、課程內容、樣式、導覽，以及內嵌的來源下載
內容。重複執行不會造成任何變更。此命令會在寫入前驗證所有輸入，並會拒絕意料之外的 Bootstrap 程式碼或缺少
重複的 UI 修補模式，/而且如供應商套件有所變更，
便會以失敗狀態結束，而不會在沒有提示的情況下略過變更。
當轉譯工具變更這些套件時，請在更新預期雜湊或修補模式前檢視新程式碼。
Bootstrap SHA-256 指紋會在將 CRLF 正規化為 LF 後進行檢查，
因此轉譯及檢出時的換行符號均可正常運作。

## 本地修補政策

- UI 分頁會跳脫反斜線 <strong>再處理</strong> 標點符號。舊版 UI 的 radio 分組
  會逐字比較 DOM 名稱，而不會將其插入選擇器中，
  同時保留現有表單及非表單範圍。
- Bootstrap 的 alert、carousel、collapse、dropdown、modal 和 tab 目標均使用
  只作選擇器查找的方式，而非可處理 HTML 的 jQuery 字串建構方式。
  分頁仍接受現有的 DOM/jQuery 目標。
- Tooltip/popover 的視口及 affix 目標會將字串視為選擇器，同時
  保留 DOM、jQuery 及預設 window 目標。視口回呼仍會以原有的內容及參數
  執行一次；字串結果亦會使用只作選擇器的
  查找方式。
- 舊版 UI 定位會將字串 `of` 目標視為選擇器，與
  較新的內嵌 UI 版本一致。兩個 UI 版本亦會對字串
  容器 `within` 使用只作選擇器的查找方式，同時保留元素、window 及 document
  容器。舊版定位對 window/及 document
  容器使用零偏移量，避免對這些物件呼叫只適用於元素的 jQuery `offset()` 方法。
- Tooltip 標題及 popover 標題/內容均為 **純文字，**, 包括來自
  DOM 屬性或回呼的值，即使有提供 `html: true` 或 `data-html="true"`
  亦然。標記語法會原樣顯示。Bootstrap 預設的 tooltip/及 popover
  範本建構方式予以保留；自訂範本仍視為受信任程式碼。

這些都是縱深防禦措施，針對七項跳脫不完整及三十項 Bootstrap DOM 處理相關的高嚴重性
發現，以及十二項與視口、affix 及舊版定位相關的中嚴重性
發現。亦會加固密切相關的 `within`
容器處理方式。尚未確認這些靜態頁面中存在任何由攻擊者控制的輸入路徑。已受保護的現代 UI
處理方式及 `of` 僅限片段的網址導覽均保持不變；其八項警示
似乎屬於誤報，並非移除保護程式碼的理由。通過這些檢查
並不代表 CodeQL 警示已解決；請另行重新執行 CodeQL
以確認此事。此命令不會忽略任何警示。
此命令不會忽略任何警示。

## 驗證

不依賴外部套件的 Node 測試會檢查實際內嵌 JavaScript 的語法，並與 Git 比較
非供應商內容 `HEAD`，亦會檢查重複執行及拒絕
意料之外的輸入。若已安裝 Chrome 或 Edge，測試亦會在無頭 Chromium 中執行 **實際的
內嵌供應商指令碼** ：危險字串、原樣呈現的
選擇器/radio 名稱、一般目標導覽、浮動目錄、
tooltip/及 popover 的文字政策、視口回呼、affix 選項、定位
目標、/容器，以及來源下載檔案名稱的/內容。

測試會尋找標準的 Windows Chrome/及 Edge 安裝，亦可使用可執行檔
路徑 `R_HTML_BROWSER`。若找不到任何瀏覽器，便會明確略過瀏覽器測試；
略過不代表已完成瀏覽器驗證。瀏覽器測試工具及隔離設定檔會
在以下位置建立， `.github\tests` 之後再移除。測試執行程式要求瀏覽器在 40 秒內完成並回報，並且只會終止使用
其隔離設定檔的程序，因此背景瀏覽器
當機處理程序不會令測試無限期等待。/當機處理程序不會令測試無限期等待。
此測試套件不會執行 R、R Markdown 轉譯或 CodeQL。
此測試套件不會執行 R、R Markdown 轉譯或 CodeQL。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->