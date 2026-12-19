# 適用於機器學習的分群模型

分群是一種機器學習任務，目的是找出彼此相似的物件，並將它們分成稱為「群集」的群組。分群與其他機器學習方法的不同之處，在於它會自動進行；事實上，可以說它正好與監督式學習相反。

## 地區主題：奈及利亞聽眾的音樂品味分群模型 🎧

奈及利亞的聽眾多元，音樂品味也各不相同。使用從 Spotify 擷取的資料 (靈感來自 [這篇文章](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))，讓我們來看看奈及利亞流行的音樂。此資料集包含各種歌曲的「舞蹈性」分數、「原聲性」、響度、「語音性」、人氣和能量等資料。從這些資料中發掘模式，將會很有意思!

![黑膠唱盤](../../../translated_images/zh-TW/turntable.f2b86b13c53302dc.webp)

> 照片提供： <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> ，刊載於 <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
在這系列課程中，你將探索運用分群技術分析資料的新方法。當資料集沒有標籤時，分群特別有用。如果資料集有標籤，那麼你在先前課程中學過的分類技術可能更實用。不過，若你想將未標記的資料分組，分群就是發掘模式的絕佳方法。

> 有一些實用的低程式碼工具可以協助你學習如何使用分群模型。不妨試試 [使用 Azure ML 執行這項任務](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## 課程

1. [分群簡介](1-Visualize/README.md)
2. [K-Means 分群](2-K-Means/README.md)

## 致謝

這些課程由 [Jen Looper](https://www.twitter.com/jenlooper) 撰寫，並由以下人員協助審閱： [Rishit Dagli](https://twitter.com/rishit_dagli) 和 [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

這份 [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) 資料集取自 Kaggle，內容是從 Spotify 擷取而來。

協助製作本課程的實用 K-Means 範例包括這份 [鳶尾花資料探索](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)、這份 [入門筆記本](https://www.kaggle.com/prashant111/k-means-clustering-with-python)，以及 Kaggle 使用者 ankandash 提供、目前已無法取得的假想非政府組織範例。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->