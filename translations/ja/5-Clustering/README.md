# 機械学習のためのクラスタリングモデル

クラスタリングは、互いに似ているオブジェクトを見つけ、それらをクラスターと呼ばれるグループにまとめる機械学習のタスクです。クラスタリングが機械学習のほかの手法と異なる点は、処理が自動で行われることです。実際、教師あり学習とは正反対と言ってもよいでしょう。

## 地域別トピック：ナイジェリアの人々の音楽の好みに関するクラスタリングモデル 🎧

Spotifyからスクレイピングしたデータを使って (着想を得たのは [この記事](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421))、ナイジェリアで人気のある音楽を見てみましょう。このデータセットには、さまざまな曲の「ダンサビリティ」スコア、「アコースティックネス」、ラウドネス、「スピーチネス」、人気度、エネルギーに関するデータが含まれています。このデータからどのようなパターンが見つかるか、楽しみです!

![ターンテーブル](../../../translated_images/ja/turntable.f2b86b13c53302dc.webp)

> 写真提供： <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> （掲載先： <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
この一連のレッスンでは、クラスタリング手法を使ってデータを分析する新しい方法を学びます。クラスタリングは、データセットにラベルがない場合に特に役立ちます。ラベルがある場合は、これまでのレッスンで学んだ分類などの手法のほうが適しているかもしれません。しかし、ラベルのないデータをグループ化したい場合、クラスタリングはパターンを見つけるための優れた方法です。

> クラスタリングモデルの扱いを学ぶのに役立つ、便利なローコードツールがあります。このタスクでは、 [Azure MLを試してみましょう](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## レッスン

1. [クラスタリング入門](1-Visualize/README.md)
2. [K-Meansクラスタリング](2-K-Means/README.md)

## クレジット

このレッスンを🎶を添えて執筆したのは [Jen Looper](https://www.twitter.com/jenlooper) レビューに協力してくれたのは [Rishit Dagli](https://twitter.com/rishit_dagli) と [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

この [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) データセットは、SpotifyからスクレイピングされたデータとしてKaggleから入手しました。

このレッスンの作成に役立ったK-Meansの参考例として、こちらの [irisの探索](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering)、こちらの [入門ノートブック](https://www.kaggle.com/prashant111/k-means-clustering-with-python)、およびKaggleユーザーankandashによる、現在は利用できない架空のNGOの例があります。

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->