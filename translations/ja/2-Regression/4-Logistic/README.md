# カテゴリを予測するロジスティック回帰

![ロジスティック回帰と線形回帰のインフォグラフィック](../../../../translated_images/ja/linear-vs-logistic.ba180bf95e7ee667.webp)

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [このレッスンはRで利用できます!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## はじめに

回帰について学ぶこの最後のレッスンでは、基本的な _古典的な_ 機械学習の手法の一つであるロジスティック回帰を見ていきます。この手法は、パターンを見つけて二値カテゴリを予測するために使います。このキャンディーはチョコレートか、そうでないか。この病気は感染性があるか、そうでないか。この顧客はこの商品を選ぶか、そうでないか、といったことを予測できます。 

このレッスンでは、次のことを学びます。

- データ可視化のための新しいライブラリ
- ロジスティック回帰の手法

この種の回帰の使い方について理解を深めるには、こちらの [学習モジュール](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 前提条件

かぼちゃのデータを扱ったことで、扱える二値カテゴリが1つあることが分かるほど、データに慣れてきました。 `Color`.

いくつかの変数をもとに、 _特定のかぼちゃが何色になりそうか_ (オレンジ 🎃 か白 👻 か).

> 回帰を扱うレッスンのまとまりで、なぜ二値分類について話すのでしょうか。これは言葉の便宜上のことで、ロジスティック回帰は [実際には分類手法](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)だからです。ただし、線形ベースの手法ではあります。次のレッスンのまとまりでは、データを分類するほかの方法を学びます。

## 問いを定める

ここでは、「白」または「白ではない」の二値として表現します。データセットには「縞模様」というカテゴリもありますが、該当するデータが少ないため使いません。いずれにせよ、データセットから欠損値を取り除くと、このカテゴリはなくなります。

> 🎃 ちなみに、白いかぼちゃは「ゴースト」かぼちゃと呼ばれることもあります。彫刻するのはあまり簡単ではないため、オレンジ色のものほど人気はありませんが、見た目はすてきです! つまり、問いを「ゴースト」か「ゴーストではない」と言い換えることもできます。👻

## ロジスティック回帰について

ロジスティック回帰は、これまでに学んだ線形回帰とは、いくつかの重要な点で異なります。

[![初心者向け機械学習 - 機械学習の分類におけるロジスティック回帰を理解する](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 ロジスティック回帰の概要を紹介する短い動画を見るには、上の画像をクリックしてください。

### 二値分類

ロジスティック回帰には、線形回帰と同じ機能はありません。前者は二値カテゴリについて予測します。 (「白か白ではないか」) 一方、後者は連続値を予測できます。たとえば、かぼちゃの産地と収穫時期から、 _価格がどの程度上がるか_.

![かぼちゃ分類モデル](../../../../translated_images/ja/pumpkin-classifier.562771f104ad5436.webp)
> インフォグラフィック作成者： [Dasani Madipalli](https://twitter.com/dasani_decoded)

### その他の分類

ロジスティック回帰には、多項ロジスティック回帰や順序ロジスティック回帰など、ほかの種類もあります。

- <strong>多項</strong>, 「オレンジ、白、縞模様」のように、カテゴリが複数ある場合に使います。
- <strong>順序</strong>, 順序のあるカテゴリを扱います。たとえば、有限個のサイズに分けられたかぼちゃを順番に並べたい場合などに便利です。 (mini、sm、med、lg、xl、xxl).

![多項回帰と順序回帰](../../../../translated_images/ja/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 変数間に相関は必須ではない

線形回帰では、変数間の相関が強いほど適合しやすかったことを覚えていますか。ロジスティック回帰は逆で、変数が互いに関連している必要はありません。相関がやや弱いこのデータには好都合です。

### 大量のクリーンなデータが必要

ロジスティック回帰は、データを多く使うほど正確な結果が得られます。このタスクには小規模なデータセットは最適ではないので、その点に留意してください。

[![初心者向け機械学習 - ロジスティック回帰のためのデータ分析と準備](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 線形回帰のためのデータ準備を簡単に紹介する動画を見るには、上の画像をクリックしてください

✅ ロジスティック回帰に適したデータの種類について考えてみましょう

## 演習 - データを整える

まず、欠損値を削除し、一部の列だけを選択してデータを少し整理します。

1. 次のコードを追加してください。

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    新しいデータフレームをいつでも確認できます。

    ```python
    pumpkins.info
    ```

### 可視化 - カテゴリプロット

ここまでで、かぼちゃのデータを使った [スターターノートブック](./notebook.ipynb) をもう一度読み込み、いくつかの変数を含むデータセットを保持できるように整理しました。その中には `Color`も含まれています。別のライブラリを使って、ノートブック内のデータフレームを可視化しましょう。 [Seaborn](https://seaborn.pydata.org/index.html)は、先ほど使ったMatplotlibを基盤にしています。 

Seabornには、データを可視化する便利な方法がいくつかあります。たとえば、カテゴリプロットで、各 `Variety` と `Color` についてデータの分布を比較できます。

1. 次の関数を使って、このようなプロットを作成します。 `catplot` かぼちゃのデータを使い、 `pumpkins`各かぼちゃカテゴリに色を割り当てて指定します (オレンジ色または白):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![可視化したデータのグリッド](../../../../translated_images/ja/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### データの前処理：特徴量とラベルのエンコーディング
かぼちゃのデータセットでは、すべての列に文字列値が含まれています。カテゴリデータは人間にとって直感的ですが、機械にとってはそうではありません。機械学習アルゴリズムは数値を扱うのが得意です。そのため、カテゴリデータを情報を失わずに数値データへ変換できるエンコーディングは、データ前処理の非常に重要な工程です。適切なエンコーディングは、優れたモデルの構築につながります。

特徴量のエンコーディングには、主に2種類のエンコーダーがあります。

1. 順序エンコーダー：順序変数に適しています。順序変数とは、データが論理的な順序に従うカテゴリ変数のことで、データセットの `Item Size` 列がその例です。カテゴリごとに数値を割り当てます。この数値は列内でのカテゴリの順序を表します。

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. カテゴリカルエンコーダー：名義変数に適しています。名義変数とは、データが論理的な順序に従わないカテゴリ変数のことで、データセットの `Item Size` 以外のすべての特徴量がその例です。これはワンホットエンコーディングで、カテゴリごとに二値の列を作ります。つまり、かぼちゃがそのVarietyに属する場合、エンコードされた変数は1となり、それ以外の場合は0となります。

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
次に、 `ColumnTransformer` を使って複数のエンコーダーを1つのステップにまとめ、適切な列に適用します。

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
一方、ラベルのエンコードには、scikit-learnの `LabelEncoder` クラスを使います。これはラベルの値が0から n_classes-1 (まで（ここでは0と1）).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
に収まるように正規化するユーティリティクラスです。特徴量とラベルをエンコードしたら、それらを新しいデータフレームにまとめられます。 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 次の列に順序エンコーダーを使う利点は何でしょうか。 `Item Size` 列

### 変数間の関係を分析する

データの前処理が済んだので、特徴量からラベルをどの程度うまく予測できそうかを把握するため、特徴量とラベルの関係を分析できます。
この種の分析を行う最善の方法は、データをプロットすることです。ここでもSeabornの `catplot` 関数を使って、次の変数間の関係を可視化します。 `Item Size`,  `Variety` と `Color` カテゴリプロットで表示します。データをより適切にプロットするため、エンコード済みの `Item Size` 列と、エンコード前の `Variety` 列を使います。

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![データを可視化したcatplot](../../../../translated_images/ja/pumpkins_catplot_2.87a354447880b388.webp)

### スウォームプロットを使う

Colorは二値カテゴリであるため (白または白ではない)、可視化には「 [専用の方法](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 」が必要です。このカテゴリとほかの変数との関係を可視化する方法は、ほかにもあります。 

Seabornのプロットを使うと、変数を並べて可視化できます。

1. 値の分布を示すには、「スウォーム」プロットを試してください。

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![データを可視化したスウォーム](../../../../translated_images/ja/swarm_2.efeacfca536c2b57.webp)

<strong>注意</strong>: 上のコードでは、seabornがこれほど多くのデータポイントをスウォームプロットに表示しきれず、警告が発生することがあります。対処法として、「size」パラメーターを使い、マーカーのサイズを小さくできます。ただし、プロットの読みやすさに影響するので注意してください。


> **🧮 数式を見てみよう**
>
> ロジスティック回帰は、「最尤法」の概念に基づいており、 [シグモイド関数](https://wikipedia.org/wiki/Sigmoid_function)を使います。プロット上の「シグモイド関数」は「S」字型に見えます。値を受け取り、0から1の範囲の値に変換します。その曲線は「ロジスティック曲線」とも呼ばれます。式は次のとおりです。
>
> ![ロジスティック関数](../../../../translated_images/ja/sigmoid.8b7ba9d095c789cf.webp)
>
> シグモイド関数の中点はxが0の位置にあり、Lは曲線の最大値、kは曲線の傾きを表します。関数の出力が0.5を超える場合、対象のラベルには二択の「1」が割り当てられます。そうでなければ「0」に分類されます。

## モデルを構築する

二値分類を行うモデルの構築は、Scikit-learnでは驚くほど簡単です。

[![初心者向け機械学習 - データ分類のためのロジスティック回帰](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 線形回帰モデルの構築を簡単に紹介する動画を見るには、上の画像をクリックしてください

1. 分類モデルで使う変数を選択し、次を呼び出して訓練セットとテストセットに分割します。 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 次を呼び出してモデルを訓練し、 `fit()` 訓練データを使って結果を出力します。

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    モデルの評価結果を確認してみましょう。データが約1000行しかないことを考えれば、悪くありません。

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## 混同行列による理解の向上

上記の項目を出力して [レポートの内容](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) を確認することもできますが、 [混同行列](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) を使うと、モデルの性能をより簡単に理解できます。

> 🎓 「[混同行列](https://wikipedia.org/wiki/Confusion_matrix)' (または「エラー行列」) は、真陽性・偽陽性・真陰性・偽陰性を表す表で、予測の正確さを評価できます。

1. 混同行列を使うには、次を呼び出します。 `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    モデルの混同行列を確認してみましょう。

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learnでは、混同行列の行、つまり (軸0) は実際のラベルを表し、列、つまり (軸1) は予測されたラベルを表します。

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

ここで何が起きているのでしょうか。モデルがかぼちゃを「白」と「白ではない」の2つの二値カテゴリに分類するとします。

- モデルがかぼちゃを「白ではない」と予測し、実際にも「白ではない」カテゴリに属する場合、これを真陰性と呼びます。左上の数値がこれにあたります。
- モデルがかぼちゃを「白」と予測したのに、実際には「白ではない」カテゴリに属する場合、これを偽陰性と呼びます。左下の数値がこれにあたります。 
- モデルがかぼちゃを「白ではない」と予測したのに、実際には「白」カテゴリに属する場合、これを偽陽性と呼びます。右上の数値がこれにあたります。 
- モデルがかぼちゃを「白」と予測し、実際にも「白」カテゴリに属する場合、これを真陽性と呼びます。右下の数値がこれにあたります。

お分かりのように、真陽性と真陰性は多く、偽陽性と偽陰性は少ないほうが望ましく、これはモデルの性能がより高いことを示します。

混同行列は適合率や再現率とどう関係するでしょうか。上で出力した分類レポートでは、適合率が (0.85) 、再現率が (0.67).

適合率 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

再現率 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q: 混同行列によると、モデルの性能はどうでしたか？ A: 悪くありません。真陰性はかなり多い一方、偽陰性もいくつかあります。 

混同行列のTPの対応関係を使って、先ほど見た用語をもう一度確認しましょう。/TNとFP/FN：

🎓 適合率：TP/(TP + FP) 検索されたインスタンスのうち、関連性のあるものの割合 (例：正しくラベル付けされたラベルの割合)

🎓 再現率：TP/(TP + FN) 正しくラベル付けされているかどうかにかかわらず、検索された関連インスタンスの割合

🎓 F1スコア： (2 * 適合率 * 再現率)/(適合率 + 再現率) 適合率と再現率の加重平均で、最良は1、最悪は0です

🎓 サポート：検索された各ラベルの出現回数

🎓 正解率： (TP + TN)/(TP + TN + FP + FN) サンプルに対して正確に予測されたラベルの割合。

🎓 マクロ平均：ラベルの不均衡を考慮せず、各ラベルの指標の単純平均を計算したものです。

🎓 加重平均：各ラベルの指標の平均を計算したもので、サポート数で重み付けすることでラベルの不均衡を考慮します (各ラベルの真のインスタンス数).

✅ 偽陰性の数を減らしたい場合、どの指標を確認すべきか考えてみましょう。

## このモデルのROC曲線を可視化する

[![初心者向け機械学習 - ROC曲線によるロジスティック回帰の性能分析](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 ROC曲線の概要を紹介する短い動画を見るには、上の画像をクリックしてください

いわゆる「ROC」曲線を確認するために、もう1つ可視化を行いましょう。

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Matplotlibを使って、モデルの [受信者動作特性](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) （ROC）をプロットします。ROC曲線は、分類器の出力を真陽性と偽陽性の観点から把握するためによく使われます。「ROC曲線では通常、Y軸に真陽性率、X軸に偽陽性率をとります。」したがって、曲線の傾きと、中点の線と曲線の間の領域が重要です。曲線がすばやく線を越えて上昇することが望まれます。この例では、最初に偽陽性があり、その後、線は適切に上昇して越えています。

![ROC](../../../../translated_images/ja/ROC_2.777f20cdfc4988ca.webp)

最後に、Scikit-learnの [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) を使って、実際の「曲線下面積」を計算します (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
結果は `0.9749908725812341`です。AUCの範囲は0から1なので、スコアは高いほど望ましいです。予測が100%正確なモデルのAUCは1になります。この例では、モデルは _かなり優秀です_. 

分類に関する今後のレッスンでは、モデルのスコアを改善するための反復方法を学びます。それでは、おめでとうございます! これで回帰のレッスンは完了です!

---
## 🚀チャレンジ

ロジスティック回帰については、まだ掘り下げることがたくさんあります! ただし、最良の学習方法は実際に試してみることです。この種の分析に適したデータセットを見つけ、それを使ってモデルを構築してみましょう。何がわかりましたか？ヒント： [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) で興味深いデータセットを探してみましょう。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 復習と自主学習

最初の数ページを読んでください： [スタンフォード大学のこの論文](https://web.stanford.edu/~jurafsky/slp3/5.pdf) ロジスティック回帰の実用例について説明しています。これまでに学んだ一方の回帰タスクが、もう一方より適しているのはどのようなタスクでしょうか。どちらが最適でしょうか？

## 課題 

[この回帰のレッスンをもう一度受講する](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->