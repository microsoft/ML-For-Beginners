# 料理分類器 1

このレッスンでは、前回のレッスンで保存した、料理に関するクリーンで不均衡なデータが満載のデータセットを使用します。

このデータセットをさまざまな分類器で使用して、 _材料の組み合わせに基づいて、指定された国の料理を予測します_. その過程で、分類タスクにアルゴリズムを活用する方法について学びます。

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# 準備

完了していることを前提として、 [レッスン 1](../1-Introduction/README.md)、 _クリーンアップ済みの_cuisines.csv_ ファイルがルート `/data` フォルダーにあることを確認してください。この4つのレッスンで使用します。

## 演習 - 国の料理を予測する

1. このレッスンの _notebook.ipynb_ フォルダーで、そのファイルをPandasライブラリとともにインポートします。

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    データは次のようになっています:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. 次に、さらにいくつかのライブラリをインポートします:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. X座標とy座標を、学習用の2つのデータフレームに分けます。 `cuisine` をラベルのデータフレームにできます:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    次のようになります:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. その `Unnamed: 0` 列と `cuisine` 列を削除して、 `drop()`とします。残りのデータは、学習可能な特徴量として保存します:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    特徴量は次のようになります:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

これでモデルを学習する準備ができました!

## 分類器を選ぶ

データがクリーンになり、学習の準備ができたので、使用するアルゴリズムを決める必要があります。 

Scikit-learnでは分類は教師あり学習に分類されており、このカテゴリーには分類に使える多くの方法があります。 [その種類の豊富さ](https://scikit-learn.org/stable/supervised_learning.html) は、最初は圧倒されるほどです。次の方法には、いずれも分類技法が含まれています:

- 線形モデル
- サポートベクターマシン
- 確率的勾配降下法
- 最近傍法
- ガウス過程
- 決定木
- アンサンブル法 (投票分類器)
- 多クラスおよびマルチ出力アルゴリズム (多クラスおよびマルチラベル分類、多クラス・マルチ出力分類)

> データの分類には、 [ニューラルネットワーク](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)も使用できますが、このレッスンの範囲外です。

### どの分類器を選ぶべきか？

では、どの分類器を選べばよいでしょうか？いくつか試して良い結果が得られるものを探すのは、よく使われる方法です。Scikit-learnには、作成したデータセット上でKNeighbors、2種類のSVC、GaussianProcessClassifier、DecisionTreeClassifier、RandomForestClassifier、MLPClassifier、AdaBoostClassifier、GaussianNB、QuadraticDiscrinationAnalysisを比較し、結果を視覚化する [並べて比較する機能](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) があります。結果は次のように可視化されます: 

![分類器の比較](../../../../translated_images/ja/comparison.edfab56193a85e7f.webp)
> Scikit-learnのドキュメントで生成されたプロット

> AutoMLは、クラウド上でこれらの比較を実行することでこの問題をうまく解決し、データに最適なアルゴリズムを選べるようにします。こちらで [試してみてください](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### より良い方法

あれこれ推測するよりも、ダウンロードできる次の資料に記載された考え方に従うのがより良い方法です: [MLチートシート](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ここでは、多クラス問題に対していくつかの選択肢があることがわかります:

![多クラス問題のチートシート](../../../../translated_images/ja/cheatsheet.07a475ea444d2223.webp)
> Microsoftのアルゴリズムチートシートの一部。多クラス分類の選択肢が詳しく説明されています

✅ このチートシートをダウンロードして印刷し、壁に貼っておきましょう!

### 考え方

ここでの制約を踏まえて、さまざまなアプローチを検討してみましょう:

- <strong>ニューラルネットワークは負荷が大きすぎる</strong>. クリーンではあるものの小規模なデータセットを使い、ノートブック上でローカルに学習を実行するため、このタスクにはニューラルネットワークは負荷が大きすぎます。
- **2クラス分類器には多クラス戦略が必要**. one-vs-restを使って、各料理をそれ以外すべての料理と区別する二値分類器を学習できます。
- <strong>決定木またはロジスティック回帰が使える</strong>. 決定木、または多クラスデータ用のロジスティック回帰が使えるかもしれません。 
- <strong>多クラスのブースティング決定木は別の問題を解決する</strong>. 多クラスのブースティング決定木は、ランキングを作成するように設計されたタスクなど、ノンパラメトリックなタスクに最適なので、今回は役に立ちません。

### Scikit-learnを使う 

データの分析にはScikit-learnを使用します。ただし、Scikit-learnでロジスティック回帰を使う方法は複数あります。次の [指定するパラメーター](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

多クラス戦略と `solver` を選択する必要があります。Scikit-learnにロジスティック回帰を実行させる際に指定します。solverによって、モデルの適合に使われるアルゴリズムが決まります。 `multi_class` パラメーターはScikit-learn 1.5で非推奨となり、その後削除されたため、 `OneVsRestClassifier` を使ってone-vs-rest戦略を明示的に選択します。

ドキュメントによると、多クラスの場合、学習アルゴリズムは次のようになります:

- **one-vs-rest (OvR) 方式を使います** ただし、 `LogisticRegression` が [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)でラップされている場合です。これによりクラスごとに1つの二値分類器が学習され、二値分類のみをサポートする `liblinear` solverを使用できます。
- <strong>多項交差エントロピー損失を使用します</strong> ただし、 `LogisticRegression` を、次のような多クラス分類をサポートするsolverと直接使用する場合です: `lbfgs`, `sag`, `saga`、または `newton-cg`.

> 🎓 ここでの「方式」は、'ovr'（ (one-vs-rest) ）または'multinomial'のいずれかです。ロジスティック回帰は本来、二値分類をサポートするように設計されているため、これらの方式によって多クラス分類タスクにより適切に対応できます。 [出典](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 「solver」とは、「最適化問題で使用するアルゴリズム」と定義されています。 [出典](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learnでは、データ構造の種類ごとに生じるさまざまな課題に対して、solverがどのように対応するかを説明するために、次の表を用意しています:

![solver](../../../../translated_images/ja/solvers.5fc648618529e627.webp)

## 演習 - データを分割する

前のレッスンでロジスティック回帰について学んだばかりなので、最初の学習試行ではロジスティック回帰に注目しましょう。
を呼び出して、データを学習用とテスト用に分割します。 `train_test_split()`を使ってクラスの比率を維持し、その後、SMOTEは学習データにのみ適用します: `stratify`：

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

テストセットを再サンプリングしてはいけません。テストセットには、自然なクラス分布を保った元のレシピのみを含める必要があります。分割前にSMOTEを適用すると、学習セットとテストセットの間で情報漏洩が起こり、評価スコアが過大になる可能性があります。

## 演習 - ロジスティック回帰を適用する

多クラス分類を行うため、どの _方式_ を使い、どの _solver_ を設定するかを選ぶ必要があります。LogisticRegressionをOneVsRestClassifierでラップし、 **liblinear** solverを使って学習させます。

1. solverを次の値に設定して、one-vs-restロジスティック回帰を作成します: `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ 次のような別のsolverも試してみましょう: `lbfgs`。これはデフォルトに設定されていることが多いです

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. データの1行をテストして、このモデルの動作を確認できます (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    結果が出力されます:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ 別の行番号を試して、結果を確認してください

1. さらに詳しく調べるには、この予測の精度を確認できます:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    結果が出力されます。最も有力な推測は韓国料理で、確率も高くなっています:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. 回帰のレッスンで行ったように、分類レポートを出力すると、さらに詳しい情報を確認できます:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | 適合率 | 再現率 | F1スコア | サンプル数 |
    | ------------ | --------- | ------ | -------- | ------- |
    | 中国料理      | 0.72      | 0.71   | 0.72     | 133     |
    | インド料理       | 0.92      | 0.95   | 0.94     | 179     |
    | 日本料理     | 0.62      | 0.68   | 0.65     | 96      |
    | 韓国料理       | 0.85      | 0.77   | 0.81     | 240     |
    | タイ料理         | 0.70      | 0.77   | 0.73     | 87      |
    | 正解率     |           |        | 0.79     | 735     |
    | マクロ平均    | 0.76      | 0.78   | 0.77     | 735     |
    | 加重平均 | 0.80      | 0.79   | 0.79     | 735     |

## 🚀課題

このレッスンでは、前処理したデータを使って、食材の組み合わせから国別の料理を予測できる機械学習モデルを構築しました。データを分類するためにScikit-learnが提供するさまざまな方法を時間をかけて調べてみましょう。「solver」という概念について掘り下げ、舞台裏で何が起きているのかを理解しましょう。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## 復習と自主学習

ロジスティック回帰の背後にある数学について、もう少し詳しく学びましょう。 [このレッスン](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## 課題 

[ソルバーについて学ぶ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->