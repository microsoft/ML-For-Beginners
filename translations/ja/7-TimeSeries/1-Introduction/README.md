# 時系列予測の概要

![スケッチノートで見る時系列の概要](../../../../translated_images/ja/ml-timeseries.fb98d25f1013fc0c.webp)

> スケッチノート作成： [Tomomi Imura](https://www.twitter.com/girlie_mac)

このレッスンと次のレッスンでは、MLサイエンティストの知識の中でも、ほかのトピックほど知られていない一方で興味深く価値のある分野である、時系列予測について少し学びます。時系列予測は、いわば「水晶玉」のようなものです。価格などの変数の過去の推移に基づいて、将来の値を予測できます。

[![時系列予測の概要](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 上の画像をクリックして、時系列予測についての動画をご覧ください

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/41)

これは、価格設定、在庫、サプライチェーンの問題に直接応用できるため、ビジネスに実質的な価値をもたらす、有用で興味深い分野です。将来の推移をより適切に予測するための洞察を得る目的で、ディープラーニングの手法も使われ始めていますが、時系列予測は今も古典的なML手法から多くの知見を得ている分野です。

> Penn Stateの有用な時系列カリキュラムは、 [こちら](https://online.stat.psu.edu/stat510/Lesson01)

## はじめに

使用頻度や使用時間の経時的なデータを提供するスマートパーキングメーター群を管理しているとします。

> メーターの過去の実績をもとに、需要と供給の法則に従って将来の価値を予測できたらどうでしょうか？

目標を達成するためにいつ行動すべきかを正確に予測するのは、時系列予測で取り組める課題です。駐車場所を探している混雑時に料金を高く請求されても、利用者は喜ばないでしょう。しかし、道路清掃のための収益を上げる確実な方法にはなります。!

時系列アルゴリズムの種類をいくつか見ていき、データを整理・準備するためのノートブックを始めましょう。分析するデータは、GEFCom2014予測コンペティションから取得したものです。2012年から2014年までの3年間にわたる、電力負荷と気温の毎時データで構成されています。電力負荷と気温の過去のパターンをもとに、電力負荷の将来の値を予測できます。

このレッスンでは予測を行うのではなく、過去の負荷をプロットします。1時間先の簡単な予測を行うなら、この時間の負荷を次の時間の予測値として使えます。これを <strong>ベースライン</strong>: とし、モデルと比較するための簡単な予測値として利用できます。

## 用語の定義

「時系列」という用語に出会ったときは、さまざまな文脈での使われ方を理解する必要があります。

🎓 <strong>時系列</strong>

数学では、「時系列とは、インデックスが付けられた (または一覧表示・グラフ化された) 時間順のデータ点の系列です。一般に、時系列とは、時間上で等間隔に連続して並ぶ各時点で取得されたデータの列です。」時系列の例として、 [ダウ・ジョーンズ工業株平均](https://wikipedia.org/wiki/Time_series)の日次終値があります。時系列プロットや統計モデリングは、信号処理、天気予報、地震予測など、事象が発生し、データ点を時間の経過に沿ってプロットできる分野でよく利用されています。

🎓 <strong>時系列分析</strong>

時系列分析とは、前述の時系列データを分析することです。時系列データにはさまざまな形があり、「中断時系列」は、中断事象の前後における時系列の変化のパターンを検出します。時系列に必要な分析の種類は、データの性質によって異なります。時系列データそのものは、数値または文字の列として表されます。

行う分析には、周波数領域と時間領域、線形と非線形など、さまざまな手法が用いられます。 [詳しくはこちら](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) この種のデータを分析するさまざまな方法についてご覧ください。

🎓 <strong>時系列予測</strong>

時系列予測とは、過去に収集されたデータに示されるパターンをもとに、モデルを使って将来の値を予測することです。プロット上で時間インデックスをx変数として回帰モデルを使い、時系列データを調べることもできますが、こうしたデータの分析には専用のモデルが最適です。

時系列データは順序付けられた観測値のリストであり、線形回帰で分析できるデータとは異なります。最も一般的なものはARIMAで、「Autoregressive Integrated Moving Average（自己回帰和分移動平均）」の略です。

[ARIMAモデルは](https://online.stat.psu.edu/stat510/Lesson01) 「系列の現在値を、過去の値と過去の予測誤差に関連付けます」。データが時間順に並ぶ時間領域データの分析に最も適しています。

> ARIMAモデルにはいくつかの種類があり、 [こちら](https://people.duke.edu/~rnau/411arim.htm) で学べます。次のレッスンでも取り上げます。

次のレッスンでは、 [単変量時系列](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm)を使ってARIMAモデルを構築します。これは、時間の経過とともに値が変化する1つの変数に焦点を当てたものです。この種のデータの例として、 [このデータセット](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) があります。これはマウナロア観測所で記録された、月ごとのCO2濃度を示すものです。

|  CO2   | 年月 | 年  | 月 |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ このデータセットで、時間の経過とともに変化する変数を特定しましょう

## 時系列データで考慮すべき特性

時系列データを見ると、 [いくつかの特性](https://online.stat.psu.edu/stat510/Lesson01) に気付くかもしれません。パターンをよりよく理解するには、これらを考慮して対処する必要があります。時系列データを、分析したい「信号」と捉えるなら、こうした特性は「ノイズ」と考えられます。統計的手法を使ってこれらの特性の影響を相殺し、「ノイズ」を減らす必要があることがよくあります。

時系列を扱うために知っておくべき概念を以下に示します。

🎓 <strong>トレンド</strong>

トレンドとは、時間の経過に伴う測定可能な増加や減少のことです。 [詳しく読む](https://machinelearningmastery.com/time-series-trends-in-python)時系列の文脈では、時系列のトレンドをどのように扱い、必要に応じて取り除くかが重要です。

🎓 **[季節性](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

季節性とは、たとえば休日の繁忙期が売上に影響を及ぼすような、周期的な変動のことです。 [こちらをご覧ください](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) さまざまな種類のプロットで、データの季節性がどのように示されるかをご確認ください。

🎓 <strong>外れ値</strong>

外れ値は、通常のデータのばらつきから大きく離れています。

🎓 <strong>長期サイクル</strong>

季節性とは関係なく、1年以上続く景気後退のような長期サイクルがデータに現れることがあります。

🎓 <strong>分散一定</strong>

時間の経過にかかわらず、昼夜のエネルギー使用量のように変動が一定のデータもあります。

🎓 <strong>急激な変化</strong>

データに急激な変化が現れ、さらに分析する必要が生じることがあります。たとえば、COVIDによる企業の突然の閉鎖は、データに変化をもたらしました。

✅ こちらは [時系列プロットの例](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) で、数年間にわたるゲーム内通貨の日ごとの消費を示しています。このデータから、上記の特性を見つけられますか？

![ゲーム内通貨の消費量](../../../../translated_images/ja/currency.e7429812bfc8c608.webp)

## 演習 - 電力使用量データを使ってみる

過去の電力使用量に、将来の使用量を予測するのに役立つパターンがないか調べてみましょう。

> この例のデータは、GEFCom2014予測コンペティションから取得したものです。2012年から2014年までの3年間にわたる、電力負荷と気温の毎時データで構成されています。
>
> Tao Hong、Pierre Pinson、Shu Fan、Hamidreza Zareipour、Alberto Troccoli、Rob J. Hyndman、「Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond」、International Journal of Forecasting、第32巻、第3号、896–913ページ、2016年7–9月。

1. このレッスンの `working` フォルダーで、 _notebook.ipynb_ ファイルを開きます。まず、データの読み込みと可視化に役立つライブラリを追加します。

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    なお、同梱の `common` フォルダーにあるファイルを使います。このフォルダーは環境を設定し、データのダウンロードを処理します。

2. 次に、 `load_data()` を呼び出して、データをデータフレームとして確認します。 `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    日付と負荷を表す2つの列があることがわかります。

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. 次に、 `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![を呼び出してデータをプロットします。](../../../../translated_images/ja/energy-plot.5fdac3f397a910bc.webp)

4. 次に、2014年7月の最初の週を入力として指定してプロットします。 `energy` の中で `[from date]: [to date]` パターンを使います。

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![7月](../../../../translated_images/ja/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

次のレッスンでは、ARIMAモデルを作成して予測を行います。

---

## 🚀チャレンジ

時系列予測が役立ちそうな業界や調査分野を、思いつく限り挙げてみましょう。芸術、計量経済学、生態学、小売、産業、金融などで、こうした手法を応用できる例を考えられますか？ほかにはどんな分野があるでしょうか？

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## 復習と自主学習

ここでは取り上げませんが、時系列予測の古典的な手法を強化するために、ニューラルネットワークが使われることもあります。詳しくは [この記事](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## 課題

[時系列をさらに可視化する](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->