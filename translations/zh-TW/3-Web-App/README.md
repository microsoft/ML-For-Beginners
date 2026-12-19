# 建立可使用機器學習模型的 Web 應用程式

在本課程的這個單元中，你將認識一個實務機器學習主題：如何將 Scikit-learn 模型儲存為檔案，以便在 Web 應用程式中用來進行預測。模型儲存後，你將學習如何在以 Flask 建置的 Web 應用程式中使用它。首先，你會使用一些關於不明飛行物目擊事件的資料來建立模型! 接著，你將建置一個 Web 應用程式，讓你輸入秒數、緯度和經度，以預測是哪個國家通報目擊了不明飛行物。

![不明飛行物停車場](../../../translated_images/zh-TW/ufo.9e787f5161da9d4d.webp)

照片來源： <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> 於 <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## 課程

1. [建置 Web 應用程式](1-Web-App/README.md)

## 致謝

〈建置 Web 應用程式〉由 [Jen Looper](https://twitter.com/jenlooper).

♥️ 測驗由 Rohan Raj 撰寫。

資料集包含通報至國家不明飛行物報告中心的目擊事件 (NUFORC)。最初發布於 [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (封存副本)，而此儲存庫將其收錄為 [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Web 應用程式的架構部分參考了 [Abhinav Sagar 的作品](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->