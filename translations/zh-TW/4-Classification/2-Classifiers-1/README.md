# 美食分類器 1

在本課程中，你將使用上一課儲存的資料集，其中包含與美食相關的乾淨、未平衡資料。

你將使用這個資料集搭配各種分類器，來 _根據一組食材預測指定的國家美食_. 在此過程中，你也會進一步了解如何運用演算法執行分類任務。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# 準備

假設你已完成 [第 1 課](../1-Introduction/README.md)，請確認有一個 _已清理的_cuisines.csv_ 檔案位於這四堂課的根 `/data` 資料夾中。

## 練習 - 預測國家美食

1. 在本課程的 _notebook.ipynb_ 資料夾中，匯入該檔案以及 Pandas 程式庫：

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    資料看起來會像這樣：

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. 現在，再匯入幾個程式庫：

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. 將 X 和 y 座標分成兩個資料框，以供訓練。 `cuisine` 可以是標籤資料框：

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    結果會像這樣：

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. 刪除該 `Unnamed: 0` 欄位和 `cuisine` 欄位，並將結果命名為 `drop()`。將其餘資料儲存為可訓練的特徵：

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    你的特徵會像這樣：

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

現在你已準備好訓練模型了！!

## 選擇分類器

現在資料已清理完成並準備好訓練，你必須決定要使用哪種演算法來完成這項工作。 

Scikit-learn 將分類歸類於監督式學習，在這個類別中，你會找到許多分類方法。 [這些方法種類繁多](https://scikit-learn.org/stable/supervised_learning.html) 初看時可能令人眼花撩亂。以下方法都包含分類技術：

- 線性模型
- 支援向量機
- 隨機梯度下降
- 最近鄰
- 高斯程序
- 決策樹
- 集成方法 (投票分類器)
- 多類別與多輸出演算法 (多類別與多標籤分類、多類別多輸出分類)

> 你也可以使用 [神經網路來分類資料](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)，但這超出本課程的範圍。

### 該選用哪種分類器？

那麼，你應該選擇哪種分類器？通常可以試用幾種分類器，看看哪種結果較好。Scikit-learn 提供了 [並列比較](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) 功能，可在建立的資料集上比較 KNeighbors、兩種 SVC、GaussianProcessClassifier、DecisionTreeClassifier、RandomForestClassifier、MLPClassifier、AdaBoostClassifier、GaussianNB 和 QuadraticDiscrinationAnalysis，並以圖表呈現結果： 

![分類器比較](../../../../translated_images/zh-TW/comparison.edfab56193a85e7f.webp)
> Scikit-learn 文件產生的圖表

> AutoML 可在雲端執行這些比較，俐落地解決這個問題，讓你選擇最適合資料的演算法。請在 [此處](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### 採取更好的方法

不過，比起隨意猜測，更好的方法是參考這份可下載的 [機器學習速查表](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)。從中可以看出，對於我們的多類別問題，有幾種選擇：

![多類別問題速查表](../../../../translated_images/zh-TW/cheatsheet.07a475ea444d2223.webp)
> Microsoft 演算法速查表的一部分，說明多類別分類的選項

✅ 下載這份速查表、列印出來，並掛在牆上吧!

### 推理

讓我們根據目前的限制，試著推理各種方法是否可行：

- <strong>神經網路過於龐大</strong>. 考量到我們的資料集乾淨但規模很小，而且是在本機透過 Notebook 執行訓練，神經網路對這項任務來說過於龐大。
- <strong>二元分類器需要多類別策略</strong>. 我們可以使用一對其餘法，為每種美食訓練一個二元分類器，將該美食與其他所有美食區分開來。
- <strong>決策樹或邏輯迴歸都可行</strong>. 決策樹可能可行，多類別資料也可以使用邏輯迴歸。 
- <strong>多類別提升決策樹解決的是不同問題</strong>. 多類別提升決策樹最適合非參數任務，例如用來建立排名的任務，因此不適合我們。

### 使用 Scikit-learn 

我們將使用 Scikit-learn 分析資料。不過，在 Scikit-learn 中使用邏輯迴歸的方法有很多。請參閱可傳入的 [參數](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

我們需要選擇一種多類別策略，以及一個 `solver` ，以便讓 Scikit-learn 執行邏輯迴歸。求解器會決定用來配適模型的演算法。 `multi_class` 參數已在 Scikit-learn 1.5 中棄用，之後也已移除，因此我們使用 `OneVsRestClassifier` 來明確選擇一對其餘策略。

根據文件，在多類別情況下，訓練演算法會：

- **使用一對其餘 (OvR) 方法** （當） `LogisticRegression` 包裝在 [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)中時。這會為每個類別訓練一個二元分類器，並讓我們使用 `liblinear` 求解器，而此求解器僅支援二元分類。
- <strong>使用多項式交叉熵損失</strong> （當） `LogisticRegression` 直接搭配支援多類別分類的求解器使用時，例如 `lbfgs`, `sag`, `saga`或 `newton-cg`.

> 🎓 此處的「方法」可以是「ovr」 (一對其餘) 或「multinomial」。由於邏輯迴歸本來是為支援二元分類而設計，這些方法可以讓它更妥善地處理多類別分類任務。 [來源](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓「求解器」的定義是「在最佳化問題中使用的演算法」。 [來源](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn 提供下表，說明求解器如何處理不同資料結構所帶來的挑戰：

![求解器](../../../../translated_images/zh-TW/solvers.5fc648618529e627.webp)

## 練習 - 分割資料

由於你最近在先前的課程中學過邏輯迴歸，因此我們可以在第一次訓練時先使用它。
呼叫 `train_test_split()`將資料分成訓練組和測試組，同時使用 `stratify`保留類別比例。接著只對訓練資料套用 SMOTE：

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

切勿對測試集重新取樣：測試集應只包含原始食譜，並保留其自然類別分布。在分割資料前套用 SMOTE，會造成訓練集與測試集之間的資訊洩漏，並可能使評估分數虛高。

## 練習 - 套用邏輯迴歸

由於你使用的是多類別情境，因此需要選擇要使用哪種 _方法_ 以及要設定哪個 _求解器_ 。將 LogisticRegression 包裝在 OneVsRestClassifier 中，並使用 **liblinear** 求解器進行訓練。

1. 建立一個一對其餘邏輯迴歸，並將求解器設為 `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ 試試其他求解器，例如 `lbfgs`，它通常是預設值

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. 測試一筆資料，看看這個模型的實際運作情形 (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    結果會印出：

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ 試試其他列號，並查看結果

1. 進一步來看，你可以檢查這項預測的準確度：

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    結果會印出——模型最可能的預測是韓國料理，而且機率很高：

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. 如同在迴歸課程中所做的，列印分類報告以取得更多詳細資訊：

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | 精確率 | 召回率 | F1 分數 | 支持度 |
    | ------------ | --------- | ------ | -------- | ------- |
    | 中國料理      | 0.72      | 0.71   | 0.72     | 133     |
    | 印度料理       | 0.92      | 0.95   | 0.94     | 179     |
    | 日本料理     | 0.62      | 0.68   | 0.65     | 96      |
    | 韓國料理       | 0.85      | 0.77   | 0.81     | 240     |
    | 泰國料理         | 0.70      | 0.77   | 0.73     | 87      |
    | 準確度     |           |        | 0.79     | 735     |
    | 宏平均    | 0.76      | 0.78   | 0.77     | 735     |
    | 加權平均 | 0.80      | 0.79   | 0.79     | 735     |

## 🚀挑戰

在本課程中，你使用清理過的資料建立了機器學習模型，能根據一系列食材預測料理所屬的國家。花點時間閱讀 Scikit-learn 提供的各種資料分類選項。深入了解「solver」（求解器）的概念，看看幕後發生了什麼事。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## 複習與自學

深入了解邏輯迴歸背後的數學原理，請參閱 [本課程](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## 作業 

[研究求解器](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->