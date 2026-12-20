# 適用於機器學習的分群模型

分群是一種機器學習任務，旨在找出彼此相似的物件，並將它們分成稱為群集的組別。分群與其他機器學習方法的不同之處，在於分群會自動進行；事實上，可以說它與監督式學習恰恰相反。

## 區域主題：尼日利亞受眾的音樂品味分群模型 🎧

尼日利亞的受眾多元，音樂品味亦各有不同。使用從 Spotify 擷取的資料 (靈感來自 [本文](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))，讓我們看看在尼日利亞流行的音樂。此資料集包含各種歌曲的 'danceability' 分數、'acousticness'、loudness、'speechiness'、popularity 和 energy 等資料。探索這些資料中的模式將會很有趣!

![一部唱盤](../../../translated_images/zh-MO/turntable.f2b86b13c53302dc.webp)

> 照片由 <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> 刊於 <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
在這系列課程中，你將學習運用分群技術分析資料的新方法。當你的資料集沒有標籤時，分群尤其有用。如果資料集有標籤，那麼你在之前課程中學過的分類技術或許更有用。不過，若你想將未標記的資料分組，分群是探索模式的絕佳方法。

> 有一些實用的低程式碼工具，可以幫助你學習如何使用分群模型。試試 [Azure ML 來完成這項任務](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## 課程

1. [分群簡介](1-Visualize/README.md)
2. [K-Means 分群](2-K-Means/README.md)

## 鳴謝

這些課程由 [Jen Looper](https://www.twitter.com/jenlooper) 撰寫，並由 [Rishit Dagli](https://twitter.com/rishit_dagli) 和 [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

這個 [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) 資料集取自 Kaggle，資料是從 Spotify 擷取而來。

有助於編寫本課程的實用 K-Means 範例包括這個 [鳶尾花探索](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)、這本 [入門筆記本](https://www.kaggle.com/prashant111/k-means-clustering-with-python)，以及 Kaggle 使用者 ankandash 提供的一個假設性 NGO 範例；該範例現已無法使用。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->