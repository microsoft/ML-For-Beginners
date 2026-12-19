# MLモデルを使うWebアプリを作る

このカリキュラムでは、応用機械学習のトピックとして、Scikit-learnのモデルをファイルとして保存し、Webアプリケーション内で予測に使う方法を学びます。モデルを保存した後は、Flaskで構築したWebアプリでモデルを使う方法を学びます。まず、UFOの目撃情報に関するデータを使ってモデルを作成します! 次に、秒数、緯度、経度を入力すると、どの国からUFOの目撃報告があったかを予測するWebアプリを構築します。

![UFOの駐車場](../../../translated_images/ja/ufo.9e787f5161da9d4d.webp)

写真提供： <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> （掲載先： <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## レッスン

1. [Webアプリを作る](1-Web-App/README.md)

## クレジット

「Webアプリを作る」は、♥️を込めて執筆されました。執筆者： [Jen Looper](https://twitter.com/jenlooper).

♥️ クイズはRohan Rajが作成しました。

データセットには、全米UFO報告センターに報告されたUFO目撃情報が含まれています (NUFORC)）。これはもともと [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (のアーカイブ版で)、このリポジトリには次のファイルとして含まれています： [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

Webアプリのアーキテクチャは、次の方の取り組みを一部参考にしています： [Abhinav Sagarの取り組み](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->