# 菜系分類器 1

在本課中，你會使用上節課儲存的資料集，當中包含經過清理、未平衡且與菜系相關的資料。

你會將此資料集配合多種分類器，用來 _根據一組食材預測指定國家的菜系_. 在此過程中，你會進一步了解如何運用演算法執行分類工作。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# 準備

假設你已完成 [第 1 課](../1-Introduction/README.md)，請確保有一個 _已清理的_cuisines.csv_ 檔案位於這四節課的根目錄 `/data` 資料夾中。

## 練習：預測國家的菜系

1. 在本課的 _notebook.ipynb_ 資料夾中，匯入該檔案及 Pandas 程式庫：

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    資料如下：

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

1. 將 X 和 y 座標分成兩個資料框，以供訓練使用。 `cuisine` 可以是標籤資料框：

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    結果如下：

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. 刪除該 `Unnamed: 0` 欄和 `cuisine` 欄，並將其命名為 `drop()`。將其餘資料儲存為可供訓練的特徵：

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    你的特徵如下：

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

現在，你已準備好訓練模型了!

## 選擇分類器

現在資料已清理妥當並準備好進行訓練，你需要決定使用哪種演算法。 

Scikit-learn 將分類歸類為監督式學習，而在此類別中，你會找到多種分類方法。 [種類之多](https://scikit-learn.org/stable/supervised_learning.html) 乍看之下相當令人眼花撩亂。以下方法都包含分類技術：

- 線性模型
- 支援向量機
- 隨機梯度下降
- 最近鄰居
- 高斯過程
- 決策樹
- 集成方法 (投票分類器)
- 多類別及多輸出演算法 (多類別及多標籤分類、多類別多輸出分類)

> 你亦可以使用 [神經網絡分類資料](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)，但這超出本課的範圍。

### 應該選用哪種分類器？

那麼，你應該選擇哪種分類器？通常，可以逐一試用多種分類器並找出效果理想的一種。Scikit-learn 提供 [並排比較](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) 功能，可在建立的資料集上比較 KNeighbors、兩種 SVC、GaussianProcessClassifier、DecisionTreeClassifier、RandomForestClassifier、MLPClassifier、AdaBoostClassifier、GaussianNB 和 QuadraticDiscrinationAnalysis，並以圖表顯示結果： 

![分類器比較](../../../../translated_images/zh-HK/comparison.edfab56193a85e7f.webp)
> Scikit-learn 文件中產生的圖表

> AutoML 可透過在雲端執行這些比較，妥善地解決這個問題，讓你為資料選擇最佳演算法。試試 [這裏](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### 更好的方法

不過，與其胡亂猜測，更好的方法是參考這份可下載的 [機器學習速查表](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)。從中可知，對於我們的多類別問題，有幾種選擇：

![多類別問題速查表](../../../../translated_images/zh-HK/cheatsheet.07a475ea444d2223.webp)
> Microsoft 演算法速查表中的一部分，詳細列出多類別分類選項

✅ 下載這份速查表，列印出來並掛在牆上!

### 推理

讓我們根據目前的限制，推理一下不同的方法是否可行：

- <strong>神經網絡太過繁重</strong>. 考慮到我們的資料集已清理但規模有限，而且我們會透過筆記本在本機訓練，神經網絡對這項工作來說過於繁重。
- <strong>二元分類器需要多類別策略</strong>. 我們可以使用一對多方法，為每種菜系訓練一個二元分類器，並將其他所有菜系視為另一類。
- <strong>決策樹或邏輯迴歸都可行</strong>. 決策樹或用於多類別資料的邏輯迴歸，可能都可行。 
- <strong>多類別提升決策樹用於解決不同問題</strong>. 多類別提升決策樹最適合非參數任務，例如旨在建立排名的任務，因此不適合我們。

### 使用 Scikit-learn 

我們會使用 Scikit-learn 分析資料。不過，在 Scikit-learn 中使用邏輯迴歸的方法有很多。請參閱 [要傳入的參數](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

我們需要選擇一種多類別策略，以及一個 `solver` ，以便要求 Scikit-learn 執行邏輯迴歸。solver 會決定用來擬合模型的演算法。 `multi_class` 參數已在 Scikit-learn 1.5 中棄用，之後亦已移除，因此我們會使用 `OneVsRestClassifier` 明確選擇一對多策略。

根據文件，在多類別情況下，訓練演算法會：

- **使用一對多 (OvR) 方案** 當 `LogisticRegression` 包裝在 [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)之中時。這會為每個類別訓練一個二元分類器，並讓我們使用 `liblinear` solver，而它只支援二元分類。
- <strong>使用多項式交叉熵損失</strong> 當 `LogisticRegression` 直接搭配支援多類別分類的 solver 使用時，例如 `lbfgs`, `sag`, `saga`，或 `newton-cg`.

> 🎓 此處的「方案」可以是「ovr」（ (一對多) ）或「multinomial」。由於邏輯迴歸實際上是為支援二元分類而設計，這些方案可讓它更妥善地處理多類別分類工作。 [來源](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓「solver」的定義是「最佳化問題中要使用的演算法」。 [來源](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn 提供以下表格，說明各種 solver 如何處理不同資料結構所帶來的挑戰：

![solver](../../../../translated_images/zh-HK/solvers.5fc648618529e627.webp)

## 練習：分割資料

由於你最近在之前的課堂學過邏輯迴歸，我們可以先以它進行首次訓練。
呼叫以下方法，將資料分成訓練集和測試集 `train_test_split()`，並保留各類別的比例 `stratify`。然後只對訓練資料套用 SMOTE：

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

切勿對測試集重新取樣：測試集應只包含原始食譜，並保留其自然類別分佈。在分割資料前套用 SMOTE，會令訓練集和測試集之間洩漏資訊，並可能令評估分數虛高。

## 練習：套用邏輯迴歸

由於你要處理多類別情況，因此需要選擇要使用的 _方案_ 以及要設定的 _solver_ 。將 LogisticRegression 包裝在 OneVsRestClassifier 中，並使用 **liblinear** solver 進行訓練。

1. 建立一個一對多邏輯迴歸模型，並將 solver 設定為 `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ 試試另一種 solver，例如 `lbfgs`，它通常是預設值

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. 你可以透過測試一筆資料，看看這個模型的實際運作情況 (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    結果會列印出來：

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ 試試另一個資料列編號，並查看結果

1. 深入探究一下，你可以檢查這項預測的準確度：

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    結果會列印出來——模型最可能判斷為韓國菜，而且機率相當高：

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. 如同你在迴歸課堂中所做的一樣，列印分類報告以取得更多詳細資料：

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | 精確率 | 召回率 | F1 分數 | 支援度 |
    | ------------ | --------- | ------ | -------- | ------- |
    | 中菜      | 0.72      | 0.71   | 0.72     | 133     |
    | 印度菜       | 0.92      | 0.95   | 0.94     | 179     |
    | 日本菜     | 0.62      | 0.68   | 0.65     | 96      |
    | 韓國菜       | 0.85      | 0.77   | 0.81     | 240     |
    | 泰國菜         | 0.70      | 0.77   | 0.73     | 87      |
    | 準確率     |           |        | 0.79     | 735     |
    | 宏平均    | 0.76      | 0.78   | 0.77     | 735     |
    | 加權平均 | 0.80      | 0.79   | 0.79     | 735     |

## 🚀挑戰

在本課中，你使用清理過的資料建立了一個機器學習模型，能根據一系列食材預測菜式所屬的國家或地區。花點時間閱讀 Scikit-learn 提供的各種資料分類選項。深入了解「solver」的概念，理解幕後的運作原理。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## 複習與自學

進一步了解邏輯迴歸背後的數學原理，請參閱 [本課](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## 作業 

[研習各種求解器](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->