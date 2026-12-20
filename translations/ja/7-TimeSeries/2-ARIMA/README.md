# ARIMAによる時系列予測

前回のレッスンでは、時系列予測について少し学び、ある期間における電力負荷の変動を示すデータセットを読み込みました。

[![ARIMAの概要](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 上の画像をクリックすると動画が再生されます：ARIMAモデルの簡単な紹介です。例ではRを使用していますが、概念は普遍的です。

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## はじめに

このレッスンでは、次の方法を使ってモデルを構築する方法を学びます： [ARIMA： *A*uto（自己）*R*egressive（回帰） *I*ntegrated（積分） *M*oving（移動） *A*verage（平均）](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)。ARIMAモデルは、次のようなデータへの適合に特に適しています： [非定常性](https://wikipedia.org/wiki/Stationary_process).

## 基本概念

ARIMAを扱うには、知っておくべき概念がいくつかあります：

- 🎓 <strong>定常性</strong>. 統計学の文脈では、定常性とは、時間をずらしても分布が変化しないデータを指します。したがって、非定常データにはトレンドによる変動があり、分析するには変換が必要です。たとえば、季節性によってデータに変動が生じることがありますが、「季節差分」という処理によって取り除くことができます。

- 🎓 **[差分](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. 統計学の文脈での差分とは、変化しないトレンドを取り除いて非定常データを定常データにする変換処理を指します。「差分を取ると時系列の水準の変化が取り除かれ、トレンドと季節性が除去されるため、時系列の平均が安定します。」 [Shixiongほかによる論文](https://arxiv.org/abs/1904.07632)

## 時系列におけるARIMA

ARIMAの各要素を詳しく見て、時系列のモデル化や予測にどのように役立つのかを理解しましょう。

- **AR：AutoRegressive（自己回帰）**. 自己回帰モデルは、その名のとおり、データの過去の値を分析して、それらについて仮定を立てます。これらの過去の値は「ラグ」と呼ばれます。たとえば、鉛筆の月間売上を示すデータを考えてみましょう。各月の売上合計は、データセット内の「変化する変数」とみなされます。このモデルは、「対象となる変化する変数を、その自身のラグ値に対して回帰させる」ように構築されます (つまり、以前の) 値です。」 [ウィキペディア](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I：Integrated（積分）**. 類似する「ARMA」モデルとは異なり、ARIMAの「I」はその *[積分された](https://wikipedia.org/wiki/Order_of_integration)* 側面を指します。差分処理を適用して非定常性を取り除くと、データは「積分」されます。

- **MA：Moving Average（移動平均）**. このモデルの [移動平均の](https://wikipedia.org/wiki/Moving-average_model) 側面は、ラグの現在および過去の値を観察して決定される出力変数を指します。

要するに、ARIMAは、時系列データ特有の形式にできるだけよく適合するモデルを作るために使われます。

## 演習 - ARIMAモデルを構築する

このレッスンの [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) フォルダーを開き、 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) ファイルを探します。

1. ノートブックを実行して、次のものを読み込みます： `statsmodels` Pythonライブラリ。ARIMAモデルに必要です。

1. 必要なライブラリを読み込む

1. 次に、データのプロットに役立つライブラリをいくつか読み込みます：

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. 次のファイルからデータを読み込みます： `/data/energy.csv` ファイルをPandasのデータフレームに格納し、確認します：

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. 2012年1月から2014年12月までの利用可能なエネルギーデータをすべてプロットします。前回のレッスンで見たデータなので、特に驚くことはないでしょう：

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    それでは、モデルを構築しましょう!

### 訓練用データセットとテスト用データセットを作成する

時間順をシャッフルせずに、時間ごとの測定値を分割します。まず過去の測定値を訓練に使い、その後、各予測時点ではまだ得られていなかった後の測定値と予測を比較します。

1. 2014年11月1日から12月29日までを訓練に使用します。最後の48時間、つまり12月30日と31日はテスト用に残します：

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. 違いを可視化します：

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![訓練用データとテスト用データ](../../../../translated_images/ja/train-test.8928d14e5b91fc94.webp)

### 訓練用データを準備する

次に、データをフィルタリングしてスケーリングし、訓練用に準備します。必要な期間と列だけを含むようにデータセットをフィルタリングし、データが0から1の範囲に収まるようにスケーリングします。

1. 元のデータセットをフィルタリングして、各セットに前述の期間のみを含め、必要な「load」列と日付だけを残します：

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    データの形状を確認できます：

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. データを次の範囲にスケーリングします： (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. 元のデータとスケーリング後のデータを可視化します：

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![元のデータ](../../../../translated_images/ja/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ja/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. スケーリングしたデータの調整ができたので、テストデータもスケーリングします：

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMAを実装する

ARIMAを実装しましょう! ここからは、先ほどインストールした `statsmodels` ライブラリを使用します。

次の手順に従います

   1. 次を呼び出してモデルを定義します： `SARIMAX()` そして、モデルのパラメーターであるp、d、q、およびP、D、Qを渡します。
   2. fitを呼び出して、訓練データ用にモデルを準備します() 関数。
   3. 次の関数を呼び出して予測を行います： `forecast()` また、ステップ数を指定します (予測する `horizon`) 。

> 🎓 これらのパラメーターは何のためにあるのでしょうか？ARIMAモデルでは、時系列の主な要素である季節性、トレンド、ノイズのモデル化に役立つ3つのパラメーターを使います。これらのパラメーターは次のとおりです：

`p`：モデルの自己回帰の側面に関係するパラメーターで、 <em>過去の</em> 値を取り込みます。
`d`：モデルの積分部分に関係するパラメーターで、適用する <em>差分の</em> (🎓 差分を思い出してください👆？) 量を時系列に対して調整します。
`q`：モデルの移動平均部分に関係するパラメーターです。

> 注：このデータには季節性があるため（実際にあります）、季節性ARIMAモデルを使います (SARIMA)。その場合は、別のパラメーターセットを使う必要があります： `P`, `D`、および `Q` これらは `p`, `d`、および `q`と同じ関係を表しますが、モデルの季節成分に対応します。

1. まず、予測期間として希望する値を設定します。3時間で試してみましょう：

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    ARIMAモデルのパラメーターに最適な値を選ぶのは、ある程度主観的で時間もかかるため、難しい場合があります。 `auto_arima()` ライブラリの [`pyramid` 関数を使うことを検討してもよいでしょう](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. 今は、手動でいくつかの値を試して、適切なモデルを見つけてみましょう。

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    結果の表が出力されます。

最初のモデルができました! 次に、モデルを評価する方法を考えましょう。

### モデルを評価する

上の要約は、訓練データへの適合状況を示しています。モデルがその後の時間をどれだけうまく予測できるか確認するには、 <strong>ウォークフォワード評価を使います</strong>. 以下のループでは、直近720時間分の測定値でモデルを適合させ、その負荷を確認する前に、次の3時間を予測します。

各予測の後、新たに観測された負荷のうち最初の値だけを追加し、最も古い測定値を削除します。次の予測は3時間後ではなく、1時間後から始まります。これにより訓練ウィンドウのサイズは一定に保たれますが、各ステップでの再適合には時間がかかります。

1. まず、HORIZONの各ステップに対してテストデータポイントを作成します。

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | 負荷 | 負荷+1 | 負荷+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. テストデータの長さ分だけ繰り返すループで、このスライディングウィンドウ方式を使ってテストデータを予測します：

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    訓練の様子を確認できます：

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. 予測と実際の負荷を比較します：

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    出力
    |     |            | タイムスタンプ | 時   | 予測値 | 実測値   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### モデルの精度を確認する

平均絶対パーセント誤差を使って、モデルの精度を確認します (MAPE) すべての予測に対して計算します。

> **🧮 計算式を見せて**
>
> ![MAPE](../../../../translated_images/ja/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) は、上の式で定義される比率として予測精度を示すために使われます。実際の値<sub>t</sub> と予測値<sub>t</sub> との差を実際の値<sub>t</sub>で割ります。「この計算における絶対値を、予測対象の各時点について合計し、適合した点の数nで割ります。」 [ウィキペディア](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. 式をコードで表します：

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. 1ステップのMAPEを計算します：

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    1ステップ予測のMAPE：0.5570581332313952 %

1. 複数ステップ予測のMAPEを出力します：

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPEは低いほど優れています。基準として、各予測で3時間すべてについて、最後に観測した負荷を予測値として使ってみましょう。同じテスト時間について、予測期間ごとにその誤差とモデルの誤差を比較します。

1. ただし、いつものように、この種の精度測定は視覚的に確認するほうがわかりやすいので、プロットしてみましょう：

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![時系列モデル](../../../../translated_images/ja/accuracy.2c47fe1bf15f44b3.webp)

予測が負荷にうまく追従しているのはどこで、ピークを捉え損ねているのはどこでしょうか？

---

## 🚀課題

時系列モデルの精度を検証する方法を調べてみましょう。このレッスンではMAPEを取り上げましたが、他にも使える方法はあるでしょうか？調べて注釈を付けてください。参考になる資料は [こちら](https://otexts.com/fpp2/accuracy.html)

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## 復習と自主学習

このレッスンでは、ARIMAによる時系列予測の基本のみを扱います。知識を深めるために、時間をかけて [このリポジトリ](https://microsoft.github.io/forecasting/) とそのさまざまなモデルタイプを掘り下げ、時系列モデルを構築する他の方法を学びましょう。

## 課題

[新しいARIMAモデル](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->