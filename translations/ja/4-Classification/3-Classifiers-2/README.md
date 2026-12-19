# 料理分類器 2

この2回目の分類レッスンでは、数値データを分類するためのさまざまな方法を学びます。また、どの分類器を選ぶかによって生じる影響についても学びます。

## [講義前のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### 前提条件

前のレッスンを完了し、この4レッスン用フォルダーのルートにある `data` という名前の _cleaned_cuisines.csv_ フォルダーに、クリーニング済みのデータセットがあることを前提とします。

### 準備

クリーニング済みのデータセットを含む _notebook.ipynb_ ファイルを読み込み、モデル構築の準備としてXとyのデータフレームに分割しました。

## 分類マップ

これまでに、Microsoftのチートシートを使ってデータを分類する際に利用できるさまざまな選択肢について学びました。Scikit-learnにも、推定器をさらに絞り込むのに役立つ、同様の、より詳細なチートシートがあります (分類器の別称):

![Scikit-learnのMLマップ](../../../../translated_images/ja/map.e963a6a51349425a.webp)
> ヒント: [このマップをオンラインで開き](https://scikit-learn.org/stable/tutorial/machine_learning_map/) 経路に沿ってクリックすると、ドキュメントを読めます。

### 進め方

データをしっかり把握していれば、このマップはとても役立ちます。経路をたどって判断にたどり着くことができます。

- サンプル数は >50件です
- カテゴリを予測したい
- ラベル付きデータがある
- サンプル数は10万件未満
- ✨ Linear SVCを選べます
- うまくいかない場合は、数値データがあるので
    - ✨ KNeighbors Classifierを試せます 
      - それでもうまくいかない場合は、✨ SVCや✨ Ensemble Classifiersを試してください

たどる道筋として、とても役立ちます。

## 演習 - データを分割する

この手順に沿って、まず使用するライブラリをインポートしましょう。

1. 必要なライブラリをインポートします:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. 訓練データとテストデータを分割します:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

テストセットはリサンプリングせず、元のレシピのみが自然なクラス分布で含まれるようにします。評価データへの情報漏洩を防ぐため、SMOTEは分割後に訓練データだけに適用してください。以下の結果は例であり、スコアはライブラリのバージョンや分類器のランダム性によって変わる場合があります。

## Linear SVC分類器

サポートベクタークラスタリング (SVC) は、ML技術のサポートベクターマシン系統に属する手法です (詳しくは以下をご覧ください)。この手法では、ラベルをどのように分類するかを決める「カーネル」を選択できます。「C」パラメーターは、パラメーターの影響を調整する「正則化」を指します。カーネルには次のいずれかを指定できます: [複数の選択肢](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)。ここでは線形SVCを利用するため、「linear」に設定します。確率の既定値は「false」ですが、ここでは確率推定値を取得するため「true」に設定します。確率を得るためにデータをシャッフルするよう、random stateを「0」に設定します。

### 演習 - Linear SVCを適用する

まず分類器の配列を作成します。テストを進めるにつれて、この配列に順次追加していきます。 

1. まずLinear SVCから始めます:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVCを使ってモデルを訓練し、レポートを表示します:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    結果はかなり良好です:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors分類器

K-NeighborsはML手法の「neighbors」系統に属し、教師あり学習と教師なし学習の両方に使用できます。この手法では、あらかじめ決めた数の点を作成し、その周辺にデータを集めることで、データのラベルを一般化して予測できます。

### 演習 - K-Neighbors分類器を適用する

前の分類器は良好で、データにもよく適合しましたが、もっと精度を高められるかもしれません。K-Neighbors分類器を試してみましょう。

1. 分類器の配列に1行追加します (Linear SVCの項目の後にカンマを追加します):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    結果は少し悪くなりました:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ 詳しくはこちら: [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector分類器は、次の系統に属します: [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) 分類や回帰タスクに使用されるML手法の系統です。SVMは「訓練例を空間上の点に写像」して、2つのカテゴリ間の距離を最大化します。その後のデータもこの空間に写像され、カテゴリを予測できるようになります。

### 演習 - Support Vector Classifierを適用する

Support Vector Classifierを使って、もう少し精度を高めてみましょう。

1. K-Neighborsの項目の後にカンマを追加し、次の行を追加します:

    ```python
    'SVC': SVC(),
    ```

    結果はかなり良好です!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ 詳しくはこちら: [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

前回のテスト結果はかなり良好でしたが、最後まで手順をたどってみましょう。「Ensemble Classifiers」、特にRandom ForestとAdaBoostを試します:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

この結果を使って、同じ元のテストレシピに対するRandom ForestとAdaBoostの性能を比較できます:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ 詳しくはこちら: [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

この機械学習手法は「複数の基本推定器の予測を組み合わせ」、モデルの品質を高めます。この例では、Random TreesとAdaBoostを使用しました。 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)は平均化手法であり、過学習を防ぐためにランダム性を取り入れた「決定木」の「フォレスト」を構築します。 n_estimators n_estimatorsパラメーターには、木の数を設定します。

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) はデータセットに分類器を適合させた後、同じデータセットにその分類器の複製を適合させます。誤分類された項目の重みに着目し、次の分類器の適合を調整して誤りを修正します。

---

## 🚀課題

これらの手法には、調整可能なパラメーターが数多くあります。それぞれの既定パラメーターを調べ、値を変更するとモデルの品質にどのような影響があるか考えてみましょう。

## [講義後のクイズ](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## 復習と自主学習

このレッスンには専門用語がたくさん出てくるので、少し時間をとって [こちらの一覧](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) にある便利な用語を復習しましょう!

## 課題 

[パラメーターを試す](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責事項**：
本書類は AI 翻訳サービス [Co-op Translator](https://github.com/Azure/co-op-translator) を使用して翻訳されています。正確性を期していますが、自動翻訳には誤りや不正確な部分が含まれる可能性があることをご承知おきください。原文の原語版が正式な情報源とみなされるべきです。重要な情報については、専門の人間による翻訳を推奨します。本翻訳の利用により生じたいかなる誤解や解釈違いについても、当方は責任を負いかねます。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->