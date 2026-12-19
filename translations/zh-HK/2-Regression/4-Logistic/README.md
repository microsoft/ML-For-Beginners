# 使用邏輯迴歸預測類別

![邏輯迴歸與線性迴歸資訊圖表](../../../../translated_images/zh-HK/linear-vs-logistic.ba180bf95e7ee667.webp)

## [課前小測](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [本課程提供 R 語言版本!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## 簡介

在這個迴歸系列的最後一課，我們會探討其中一種基本的 _經典_ 機器學習技術：邏輯迴歸。你可以運用這項技術找出模式，從而預測二元類別。例如，這種糖果是不是朱古力？這種疾病會不會傳染？這位顧客會不會選擇這件產品？ 

在本課程中，你會學到：

- 用於資料視覺化的新程式庫
- 邏輯迴歸技術

✅ 在這個 [學習模組](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 先決條件

在處理過南瓜資料後，我們現在對它已經相當熟悉，知道其中有一個二元類別可以用來分析： `Color`.

讓我們建立一個邏輯迴歸模型，根據一些變數預測 _指定南瓜可能會是甚麼顏色_ (橙色 🎃 還是白色 👻).

> 為甚麼我們要在迴歸系列課程中討論二元分類？這只是為了方便表述，因為邏輯迴歸 [實際上是一種分類方法](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)，不過是以線性為基礎。你會在下一個課程系列中了解其他資料分類方法。

## 定義問題

就我們的目的而言，我們會將問題表述為二元選擇：「白色」或「非白色」。我們的資料集中還有「條紋」類別，但例子很少，所以不會採用。反正移除空值後，這個類別也會消失。

> 🎃 趣聞：白色南瓜有時也稱為「鬼南瓜」。它們不太容易雕刻，所以不像橙色南瓜那麼受歡迎，不過外觀很有型! 因此，我們也可以將問題重新表述為：「鬼南瓜」或「非鬼南瓜」。👻

## 關於邏輯迴歸

邏輯迴歸與你之前學過的線性迴歸有幾個重要分別。

[![機器學習初學者－了解用於機器學習分類的邏輯迴歸](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 按一下上方圖片，觀看邏輯迴歸的簡短影片概覽。

### 二元分類

邏輯迴歸並不具備線性迴歸的相同特性。前者會預測二元類別 (「白色還是非白色」) 而後者則能預測連續數值，例如根據南瓜的產地和收成時間， _預測南瓜價格會上升多少_.

![南瓜分類模型](../../../../translated_images/zh-HK/pumpkin-classifier.562771f104ad5436.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

### 其他分類方式

邏輯迴歸還有其他類型，包括多項式和序數邏輯迴歸：

- <strong>多項式</strong>, 涉及多於一個類別，例如「橙色、白色和條紋」。
- <strong>序數</strong>, 涉及有次序的類別；如果想按邏輯排列結果，這種方法就很有用，例如按南瓜的有限尺寸級別排序 (迷你、小、中、大、特大、超特大).

![多項式與序數迴歸](../../../../translated_images/zh-HK/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 變數不必互相關聯

還記得線性迴歸在變數關聯性較強時效果會更好嗎？邏輯迴歸則相反，變數之間不必互相吻合。這適用於這組相關性較弱的資料。

### 需要大量乾淨資料

使用更多資料能令邏輯迴歸得出更準確的結果；我們的小型資料集並不適合這項工作，請謹記這一點。

[![機器學習初學者－邏輯迴歸的資料分析與準備](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 按一下上方圖片，觀看線性迴歸資料準備的簡短影片概覽

✅ 想想哪些類型的資料適合用於邏輯迴歸

## 練習－整理資料

首先，稍微清理資料，移除空值並只選取部分欄位：

1. 加入以下程式碼：

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    你隨時可以查看新的資料框：

    ```python
    pumpkins.info
    ```

### 視覺化－類別圖

現在你已再次載入南瓜資料的 [入門筆記本](./notebook.ipynb) ，並清理資料，保留包含數個變數的資料集，其中包括 `Color`。讓我們在筆記本中使用另一個程式庫來視覺化資料框： [Seaborn](https://seaborn.pydata.org/index.html)，它建基於我們之前用過的 Matplotlib。 

Seaborn 提供一些簡潔的資料視覺化方法。例如，你可以在類別圖中比較每個 `Variety` 和 `Color` 的資料分佈。

1. 使用以下函式建立這類圖表，並以南瓜資料 `catplot` 為例 `pumpkins`，以及為每種南瓜類別指定顏色對應 (橙色或白色):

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

    ![視覺化資料網格](../../../../translated_images/zh-HK/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### 資料前處理：特徵與標籤編碼
我們的南瓜資料集所有欄位都包含字串值。人類很容易理解類別資料，但機器並非如此。機器學習演算法很擅長處理數字。因此，編碼是資料前處理階段非常重要的一步，因為它能讓我們將類別資料轉換為數值資料，同時不會遺失任何資訊。良好的編碼有助於建立優良模型。

特徵編碼主要有兩種編碼器：

1. 序數編碼器：適用於序數變數，也就是資料具有邏輯次序的類別變數，例如資料集中的 `Item Size` 欄。它會建立對應關係，讓每個類別以一個數字表示，而該數字代表該類別在欄中的次序。

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. 類別編碼器：適用於名義變數，也就是資料沒有邏輯次序的類別變數，例如資料集中除了 `Item Size` 以外的所有特徵。它採用獨熱編碼，即每個類別都以一個二元欄表示：如果南瓜屬於該品種，編碼後的變數就等於 1，否則等於 0。

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
接着， `ColumnTransformer` 會用來將多個編碼器合併成一個步驟，並套用至適當的欄位。

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
另一方面，為了編碼標籤，我們會使用 scikit-learn 的 `LabelEncoder` 類別，這是一個工具類別，可協助將標籤正規化，令其只包含介乎 0 至 n_classes-1 (的值（此處是 0 和 1）).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
將特徵和標籤編碼後，我們便可以把它們合併到新的資料框中 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 使用序數編碼器處理 `Item Size` 欄有甚麼好處？

### 分析變數之間的關係

前處理資料後，我們可以分析特徵與標籤之間的關係，了解模型根據特徵預測標籤的效果如何。
進行這類分析的最佳方法是繪製資料圖表。我們會再次使用 Seaborn 的 `catplot` 函式，視覺化 `Item Size`,  `Variety` 和 `Color` 之間的關係，並以類別圖呈現。為了更清楚地繪製資料，我們會使用已編碼的 `Item Size` 欄和未編碼的 `Variety` 欄。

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
![視覺化資料的 catplot 圖](../../../../translated_images/zh-HK/pumpkins_catplot_2.87a354447880b388.webp)

### 使用蜂群圖

由於 Color 是二元類別 (白色或非白色)，因此需要採用 [專門的方式](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 來進行視覺化。還有其他方法可以呈現此類別與其他變數之間的關係。 

你可以使用 Seaborn 圖表並排視覺化不同變數。

1. 試試「蜂群」圖，展示數值的分佈：

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![視覺化資料的蜂群圖](../../../../translated_images/zh-HK/swarm_2.efeacfca536c2b57.webp)

<strong>注意</strong>: 上方程式碼可能會產生警告，因為 seaborn 無法在蜂群圖中呈現這麼多資料點。一個可行的解決方法是使用「size」參數縮小標記，但請留意這會影響圖表的可讀性。


> **🧮 數學解說**
>
> 邏輯迴歸採用「最大概似」概念，並使用 [sigmoid 函數](https://wikipedia.org/wiki/Sigmoid_function)。sigmoid 函數繪製成圖後會呈現「S」形。它會將一個值映射至 0 到 1 之間。它的曲線也稱為「邏輯曲線」。公式如下：
>
> ![邏輯函數](../../../../translated_images/zh-HK/sigmoid.8b7ba9d095c789cf.webp)
>
> 其中，sigmoid 函數的中點位於 x 等於 0 的位置，L 是曲線的最大值，而 k 是曲線的陡峭程度。如果函數結果大於 0.5，相關標籤就會被歸入二元選擇中的「1」類別；否則就會被歸入「0」類別。

## 建立模型

使用 Scikit-learn 建立模型，以找出這些二元分類，出乎意料地簡單。

[![機器學習初學者－使用邏輯迴歸進行資料分類](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 按一下上方圖片，觀看建立線性迴歸模型的簡短影片概覽

1. 選取要用於分類模型的變數，然後呼叫以下項目來分割訓練集和測試集 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 現在你可以呼叫以下項目來訓練模型： `fit()` 使用訓練資料，並列印結果：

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

    看看模型的評分表。考慮到你只有約 1,000 行資料，這個結果還不錯：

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

## 透過混淆矩陣深入了解

雖然你可以列印上述項目以取得評分報告 [術語](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ，但使用 [混淆矩陣](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) 可能更容易了解模型的表現。

> 🎓「[混淆矩陣](https://wikipedia.org/wiki/Confusion_matrix)' (或「錯誤矩陣」) 是一個表格，用來顯示模型預測的真陽性、假陽性、真陰性和假陰性，藉此評估預測的準確度。

1. 如要使用混淆矩陣，請呼叫 `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    看看模型的混淆矩陣：

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

在 Scikit-learn 中，混淆矩陣的行 (軸 0) 代表實際標籤，而列 (軸 1) 則代表預測標籤。

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  真陰性   |  假陽性   |
|   1   |  假陰性   |  真陽性   |

這代表甚麼？假設我們要求模型將南瓜分成兩個二元類別：「白色」和「非白色」。

- 如果模型預測南瓜為非白色，而它實際上也屬於「非白色」類別，我們稱之為真陰性，顯示在左上角的數字。
- 如果模型預測南瓜為白色，但它實際上屬於「非白色」類別，我們稱之為假陰性，顯示在左下角的數字。 
- 如果模型預測南瓜為非白色，但它實際上屬於「白色」類別，我們稱之為假陽性，顯示在右上角的數字。 
- 如果模型預測南瓜為白色，而它實際上也屬於「白色」類別，我們稱之為真陽性，顯示在右下角的數字。

你可能已經猜到，真陽性和真陰性的數量越多越好，而假陽性和假陰性的數量則越少越好；這表示模型的表現較佳。

混淆矩陣與精確率及召回率有甚麼關係？還記得上方列印的分類報告顯示了精確率 (0.85) 和召回率嗎？ (0.67).

精確率 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

召回率 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ 問：根據混淆矩陣，模型的表現如何？答：不錯；有不少真負例，但亦有少量假負例。 

讓我們借助混淆矩陣中 TP/TN 和 FP/FN 的對應關係，重溫早前見過的術語：

🎓 精確率：TP/(TP + FP) 在檢索到的項目中，相關項目所佔的比例 (例如：標籤標記正確的項目)

🎓 召回率：TP/(TP + FN) 所有相關項目中成功檢索到的比例，不論標籤是否正確

🎓 F1 分數： (2 * 精確率 * 召回率)/(精確率 + 召回率) 精確率和召回率的加權平均值；最佳為 1，最差為 0

🎓 支援度：每個標籤檢索到的出現次數

🎓 準確度： (TP + TN)/(TP + TN + FP + FN) 樣本中預測準確的標籤百分比。

🎓 宏平均：計算各標籤指標的未加權平均值，不考慮標籤不平衡。

🎓 加權平均：計算各標籤指標的平均值，並按支援度加權，以考慮標籤不平衡 (每個標籤的真實項目數量).

✅ 你認為如果想讓模型減少假負例的數量，應該留意哪個指標？

## 將此模型的 ROC 曲線視覺化

[![適合初學者的機器學習 - 使用 ROC 曲線分析邏輯回歸的效能](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 點擊上方圖片，觀看 ROC 曲線的簡短影片概覽

再做一個視覺化，看看所謂的「ROC」曲線：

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

使用 Matplotlib 繪製模型的 [接收者操作特徵曲線](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) 或 ROC 曲線。ROC 曲線常用來檢視分類器輸出中的真陽性與假陽性。「ROC 曲線通常以真陽性率為 Y 軸，以假陽性率為 X 軸。」因此，曲線的陡峭程度，以及曲線與中點線之間的空間都很重要：你會希望曲線迅速向上越過該線。在我們的例子中，一開始有假陽性，之後曲線便順利向上越過該線：

![ROC](../../../../translated_images/zh-HK/ROC_2.777f20cdfc4988ca.webp)

最後，使用 Scikit-learn 的 [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) 計算實際的「曲線下面積」 (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
結果是 `0.9749908725812341`。AUC 的範圍介乎 0 至 1，因此分數越高越好，因為預測完全正確的模型，其 AUC 會是 1；在這個例子中，模型的表現 _相當不錯_. 

在未來關於分類的課程中，你會學習如何反覆調整以提升模型的分數。不過現在，恭喜你! 完成這些回歸課程！!

---
## 🚀挑戰

關於邏輯回歸，還有很多內容值得探討! 不過，學習的最佳方法是親自嘗試。找一個適合這類分析的資料集，並用它建立模型。你有甚麼發現？提示：試試 [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) 尋找有趣的資料集。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 複習及自學

閱讀 [這篇來自 Stanford 的論文](https://web.stanford.edu/~jurafsky/slp3/5.pdf) ，了解邏輯回歸的一些實際用途。想想截至目前為止我們學過的回歸任務，哪些任務更適合其中一種回歸類型？哪種方法最合適？

## 作業 

[重試這個回歸練習](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->