# 機器學習的聚類模型

聚類是一項機器學習任務，目的是找出彼此相似的物件，並將它們分組成稱為「群集」的組別。聚類與其他機器學習方法不同之處，在於整個過程會自動進行；事實上，可以說它正好與監督式學習相反。

## 地區主題：尼日利亞聽眾的音樂品味聚類模型 🎧

尼日利亞聽眾的音樂品味各有不同。使用從 Spotify 擷取的數據 (受 [本文](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))啟發，讓我們看看尼日利亞流行的音樂。這個資料集包含各種歌曲的「舞蹈性」分數、「原聲性」、響度、「語音性」、人氣和能量等數據。從這些數據中找出規律會很有意思!

![一部黑膠唱盤](../../../translated_images/zh-HK/turntable.f2b86b13c53302dc.webp)

> 相片由 <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> 拍攝，刊載於 <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
在這系列課程中，你會探索使用聚類技術分析數據的新方法。當資料集沒有標籤時，聚類特別有用。如果資料集有標籤，那麼你在之前課程中學過的分類技術可能會更有用。不過，若你想將未標記的數據分組，聚類就是找出規律的絕佳方法。

> 有一些實用的低程式碼工具可以助你學習如何使用聚類模型。不妨試試 [使用 Azure ML 完成這項任務](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## 課程

1. [聚類簡介](1-Visualize/README.md)
2. [K-Means 聚類](2-K-Means/README.md)

## 鳴謝

這些課程由 [Jen Looper](https://www.twitter.com/jenlooper) 撰寫，並由 [Rishit Dagli](https://twitter.com/rishit_dagli) 和 [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

「 [Nigerian Songs」](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) 資料集取自 Kaggle，數據是從 Spotify 擷取的。

有助於編寫本課程的實用 K-Means 範例包括這個 [鳶尾花資料探索](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)、這個 [入門筆記本](https://www.kaggle.com/prashant111/k-means-clustering-with-python)，以及 Kaggle 用戶 ankandash 提供的一個假想 NGO 範例（現已無法取得）。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->