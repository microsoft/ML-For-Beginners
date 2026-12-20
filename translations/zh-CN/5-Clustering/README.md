# 用于机器学习的聚类模型

聚类是一项机器学习任务，旨在寻找彼此相似的对象，并将它们分组成称为“簇”的群组。聚类与其他机器学习方法的不同之处在于，它是自动进行的；事实上，可以说它与监督学习恰恰相反。

## 地区专题：面向尼日利亚听众音乐品味的聚类模型 🎧

尼日利亚的听众群体多元，音乐品味也各不相同。使用从 Spotify 抓取的数据 (灵感来自 [这篇文章](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))，让我们来看看尼日利亚流行的一些音乐。此数据集包含各种歌曲的数据，例如“舞蹈性”评分、“原声度”、响度、“语音性”、流行度和能量。探索这些数据中的模式将会很有意思!

![一台唱机](../../../translated_images/zh-CN/turntable.f2b86b13c53302dc.webp)

> 照片由 <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> 发布于 <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
在本系列课程中，你将了解如何使用聚类技术分析数据的新方法。当数据集缺少标签时，聚类尤其有用。如果数据集确实带有标签，那么上一课中学到的分类技术可能更有用。但如果你想要对未标记的数据进行分组，聚类便是发现模式的绝佳方法。

> 有一些实用的低代码工具可以帮助你学习如何使用聚类模型。不妨尝试使用 [Azure ML 来完成这项任务](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## 课程

1. [聚类简介](1-Visualize/README.md)
2. [K-Means 聚类](2-K-Means/README.md)

## 鸣谢

这些课程由🎶撰写， [Jen Looper](https://www.twitter.com/jenlooper) 并由以下人员提供了有益的审阅： [Rishit Dagli](https://twitter.com/rishit_dagli) 和 [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

该 [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) 数据集来自 Kaggle，数据由 Spotify 抓取而来。

有助于编写本课的实用 K-Means 示例包括这个 [鸢尾花数据探索](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)、这个 [入门笔记本](https://www.kaggle.com/prashant111/k-means-clustering-with-python)，以及 Kaggle 用户 ankandash 编写的一个假想 NGO 示例（现已无法获取）。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免责声明**：
本文件由 AI 翻译服务 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻译完成。尽管我们力求准确，但请注意，自动翻译可能包含错误或不准确之处。原始语言版文件应视为权威来源。对于重要信息，建议使用专业人工翻译。我们对因使用本翻译而产生的任何误解或误释不承担责任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->