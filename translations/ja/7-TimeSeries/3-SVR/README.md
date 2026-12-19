# サポートベクター回帰による時系列予測

前のレッスンでは、ARIMAモデルを使って時系列を予測する方法を学びました。今回は、連続データの予測に使われる回帰モデルであるサポートベクター回帰モデルを見ていきます。

## [講義前の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## はじめに

このレッスンでは、 [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) を回帰に用いる、特定のモデル構築方法、つまり **SVR（サポートベクター回帰）**. 

### 時系列におけるSVR [^1]

時系列予測でSVRが重要である理由を理解する前に、知っておくべき重要な概念をいくつか紹介します。

- **回帰:** 与えられた入力セットから連続値を予測する教師あり学習の手法です。特徴空間内のデータ点をできるだけ多く通る曲線 (または直線) を当てはめます。 [こちらをクリック](https://en.wikipedia.org/wiki/Regression_analysis) すると詳しい情報を確認できます。
- **サポートベクターマシン (SVM):** 分類、回帰、外れ値検出に用いられる教師あり機械学習モデルの一種です。特徴空間内の超平面であり、分類では境界として、回帰では最適な当てはめ線として機能します。SVMでは一般にカーネル関数を使ってデータセットをより高次元の空間に変換し、データを分離しやすくします。 [こちらをクリック](https://en.wikipedia.org/wiki/Support-vector_machine) するとSVMについて詳しく確認できます。
- **サポートベクター回帰 (SVR):** 最適な当てはめ線を求めるSVMの一種 (SVMの場合は超平面に相当し、) できるだけ多くのデータ点を含みます。

### なぜSVRなのか？ [^1]

前のレッスンでは、時系列データの予測に非常に有効な統計的線形手法であるARIMAについて学びました。しかし、多くの場合、時系列データには <em>非線形性</em>, があり、線形モデルでは表現できません。このような場合、回帰タスクでデータの非線形性を考慮できるSVMの能力により、SVRは時系列予測に有効です。

## 演習 - SVRモデルを構築する

データ準備の最初の手順は、前のレッスンで扱った [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

このレッスンの [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) フォルダーを開き、 [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) ファイルを見つけます。[^2]

1. ノートブックを実行し、必要なライブラリをインポートします。  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. データを読み込みます `/data/energy.csv` ファイルからデータを読み込んでPandasのデータフレームに格納し、内容を確認します。  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. 2012年1月から2014年12月までの利用可能なエネルギーデータをすべてプロットします。 [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![全データ](../../../../translated_images/ja/full-data.a82ec9957e580e97.webp)

   では、SVRモデルを構築しましょう。

### 訓練データセットとテストデータセットを作成する

入力ウィンドウを作成する前に、時間順に時間単位の読み取り値を分割します。古い方のデータで訓練し、新しい方のデータでテストします。分割前に読み取り値をシャッフルすると、予測時点ではまだ未来だった日付の情報をモデルが学習してしまう可能性があります。 [^2]

1. 2014年11月1日から12月29日までを訓練に使用します。最後の48時間、つまり12月30日と31日はテスト用に残します。 [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. 違いを可視化します。 [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![訓練データとテストデータ](../../../../translated_images/ja/train-test.ead0cecbfc341921.webp)



### 訓練用データを準備する

次に、データをフィルタリングしてスケーリングし、訓練用に準備します。必要な期間と列だけを含むようにデータセットをフィルタリングし、データが0から1の範囲に収まるようにスケーリングします。

1. 元のデータセットをフィルタリングして、前述の各期間と、必要な列である「load」および日付だけを含めます。 [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. 訓練データを0から1の範囲にスケーリングします。 (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. 次に、テストデータをスケーリングします。 [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### タイムステップを含むデータを作成する [^1]

SVRでは、入力データを次の形式に変換します。 `[batch, timesteps]`。つまり、既存の `train_data` と `test_data` を変形し、タイムステップを表す新しい次元を追加します。 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

この例では、 `timesteps = 5`を使用します。したがって、モデルへの入力は最初の4タイムステップのデータで、出力は5番目のタイムステップのデータになります。

```python
timesteps=5
```

ネストしたリスト内包表記を使って訓練データを2次元テンソルに変換します。

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

テストデータを2次元テンソルに変換します。

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 訓練データとテストデータから入力と出力を選択します。

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### SVRを実装する [^1]

では、SVRを実装しましょう。この実装について詳しくは、 [こちらのドキュメント](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)を参照してください。実装では次の手順に従います。

  1. を呼び出してモデルを定義する `SVR()` そして、カーネル、gamma、c、epsilonなどのモデルハイパーパラメーターを渡します
  2. を呼び出して訓練データに対するモデルを準備する `fit()` 関数
  3. を呼び出して予測する `predict()` 関数

ここでSVRモデルを作成します。今回は [RBFカーネル](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)を使用し、ハイパーパラメーターgamma、C、epsilonをそれぞれ0.5、10、0.05に設定します。

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### 訓練データでモデルを適合させる [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### モデルの予測を行う [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` には、適合済みの値、つまりモデルが学習に使ったものと同じウィンドウに対する予測が含まれています。 `y_test_pred` には、1時間先を予測する44個の予測値が含まれています。それぞれ、直前の4つの <strong>観測された</strong> 負荷値を使うため、44時間先を一度に予測するものではありません。

### モデルを評価する [^1]

評価では、まずデータを元のスケールに戻します。次に、元の時系列と予測した時系列をプロットして性能を確認し、MAPEの結果も表示します。

予測値と元の出力をスケーリングして戻します。

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### 訓練データとテストデータでモデルの性能を確認する [^1]

プロットのx軸に表示するため、データセットからタイムスタンプを取り出します。最初の出力の入力として最初の ```timesteps-1``` 個の値を使用するため、出力のタイムスタンプはその後から始まります。

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

訓練データの予測をプロットします。

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![訓練データの予測](../../../../translated_images/ja/train-data-predict.3c4ef4e78553104f.webp)

訓練データのMAPEを表示する

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

テストデータの予測をプロットします

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![テストデータの予測](../../../../translated_images/ja/test-data-predict.8afc47ee7e52874f.webp)

テストデータのMAPEを表示する

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

直近の負荷をそのまま予測値にするだけでも同じくらいの性能が出るでしょうか？各テストウィンドウについて、4番目の負荷値で5番目の値を予測します。同じ44時間のテストデータについて、このベースラインのMAPEとSVRのMAPEを元の負荷単位で比較してください。

### 全データセットでモデルの性能を確認する [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![全データの予測](../../../../translated_images/ja/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



全期間のプロットを見ると、モデルが負荷の変化を捉え損ねる期間を確認できます。MAPEには訓練データも含まれるため、後の時間帯をどれだけ適切に予測できたかは、個別のテストスコアで判断してください。

---

## 🚀チャレンジ

- 設定をいろいろ試すには、訓練期間の最後の部分を検証用に取り分けます。前半のデータで適合させ、検証時間帯を使ってgamma、C、epsilonを選びます。設定を選んだ後の最終確認まで、テスト期間は使わずに残しておきます。 [これらのハイパーパラメーターについて詳しく学ぶ](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- モデルで異なるカーネル関数を使い、データセット上での性能を分析してみましょう。参考になる資料は [こちら](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- モデルが予測時に参照する過去のデータの長さとして、 `timesteps` に異なる値を設定してみましょう。

## [講義後の小テスト](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## 復習と自主学習

このレッスンでは、時系列予測へのSVRの応用を紹介しました。SVRについて詳しくは、 [こちらのブログ](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/)をご覧ください。この [scikit-learnのドキュメント](https://scikit-learn.org/stable/modules/svm.html) では、SVM全般についてより詳しく説明されており、 [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) や、さまざまな [カーネル関数](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) とそのパラメーターなど、実装に関する詳細も解説されています。

## 課題

[新しいSVRモデル](assignment.md)



## クレジット


[^1]: このセクションの文章、コード、出力は、 [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: このセクションの文章、コード、出力は、 [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->