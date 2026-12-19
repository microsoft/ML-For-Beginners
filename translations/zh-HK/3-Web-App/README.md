# 使用你的機器學習模型建立網頁應用程式

本課程單元會介紹一個應用機器學習主題：如何將 Scikit-learn 模型儲存為檔案，以便在網頁應用程式中用來作出預測。儲存模型後，你會學習如何在以 Flask 建置的網頁應用程式中使用它。首先，你會使用一些有關 UFO 目擊事件的資料建立模型! 接着，你會建立一個網頁應用程式，讓你輸入秒數、緯度和經度，以預測哪個國家通報了 UFO 目擊事件。

![UFO 停泊處](../../../translated_images/zh-HK/ufo.9e787f5161da9d4d.webp)

相片由 <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> 刊載於 <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## 課程

1. [建立網頁應用程式](1-Web-App/README.md)

## 鳴謝

「建立網頁應用程式」由 ❤️ 撰寫，作者為 [Jen Looper](https://twitter.com/jenlooper).

❤️ 測驗由 Rohan Raj 撰寫。

資料集包含向美國國家 UFO 報告中心通報的 UFO 目擊事件 (NUFORC)。該資料集最初發佈於 [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (（存檔副本）)，而此儲存庫將其收錄為 [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

網頁應用程式的架構部分參考了 [Abhinav Sagar 的作品](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->