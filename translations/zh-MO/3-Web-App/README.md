# 建立網絡應用程式以使用你的機器學習模型

在本課程的這個部分，你將會接觸一個應用機器學習主題：如何將 Scikit-learn 模型儲存為檔案，以便在網絡應用程式中用來進行預測。模型儲存後，你將學習如何在使用 Flask 建立的網絡應用程式中使用它。首先，你會使用一些有關不明飛行物目擊事件的資料來建立模型! 然後，你會建立一個網絡應用程式，讓你輸入秒數、緯度和經度，以預測哪個國家曾報告目擊不明飛行物。

![不明飛行物停泊處](../../../translated_images/zh-MO/ufo.9e787f5161da9d4d.webp)

照片由 <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> 於 <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash 提供</a>

## 課程

1. [建立網絡應用程式](1-Web-App/README.md)

## 鳴謝

「建立網絡應用程式」由以下人士滿懷熱誠地撰寫： [Jen Looper](https://twitter.com/jenlooper).

♥️ 測驗由 Rohan Raj 撰寫。

資料集包含向國家不明飛行物報告中心報告的不明飛行物目擊事件 (NUFORC)。該資料最初發佈於 [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (存檔副本)，而此儲存庫將其收錄為 [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

網絡應用程式的架構部分參考了 [Abhinav Sagar 的作品](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->