# 使用邏輯迴歸預測類別

![邏輯迴歸與線性迴歸資訊圖表](../../../../translated_images/zh-MO/linear-vs-logistic.ba180bf95e7ee667.webp)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [本課程提供 R 語言版本！!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## 簡介

在這個迴歸系列的最後一課中，我們會探討其中一種基本而 _經典的_ 機器學習技術：邏輯迴歸。你可以利用這項技術找出模式，以預測二元類別。這種糖果是朱古力嗎？這種疾病會傳染嗎？這位客戶會選擇這件產品嗎？ 

在本課中，你將學到：

- 一個新的資料視覺化程式庫
- 邏輯迴歸技巧

✅ 在這個 [學習單元中，深入了解如何運用這類迴歸方法](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 先修條件

處理過南瓜資料後，我們現在對它已相當熟悉，並了解到其中有一個二元類別可以用來分析： `Color`.

讓我們建立一個邏輯迴歸模型，根據一些變數來預測 _某個南瓜可能是甚麼顏色_ (橙色 🎃 還是白色 👻).

> 為甚麼我們會在迴歸系列的課程中談論二元分類？這純粹是為了方便用語，因為邏輯迴歸 [實際上是一種分類方法](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)儘管它是以線性為基礎。你可以在下一個課程系列中了解其他資料分類方法。

## 定義問題

就我們的用途而言，我們會將它表達為二元類別：「白色」或「非白色」。我們的資料集中還有「條紋」這個類別，但樣本很少，因此不會使用。無論如何，移除空值後，這個類別便會消失。

> 🎃 趣聞：我們有時會把白色南瓜稱為「鬼南瓜」。它們不太容易雕刻，所以不如橙色南瓜受歡迎，但外型很酷! 因此，我們也可以把問題改寫為：「鬼南瓜」或「非鬼南瓜」。👻

## 關於邏輯迴歸

邏輯迴歸與你先前學過的線性迴歸，在幾個重要方面有所不同。

[![初學者機器學習 - 了解用於機器學習分類的邏輯迴歸](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 按一下上方圖片，觀看邏輯迴歸的簡短概覽影片。

### 二元分類

邏輯迴歸不具備線性迴歸的相同功能。前者會預測一個二元類別 (「白色或非白色」) 而後者則能預測連續值，例如根據南瓜的產地和收成時間， _其價格會上漲多少_.

![南瓜分類模型](../../../../translated_images/zh-MO/pumpkin-classifier.562771f104ad5436.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

### 其他分類方式

邏輯迴歸還包括其他類型，例如多項式和序數迴歸：

- <strong>多項式</strong>, 涉及多於一個類別，例如「橙色、白色和條紋」。
- <strong>序數</strong>, 涉及有次序的類別；如果我們想按邏輯排列結果，這種方法就很有用，例如按有限的尺寸順序排列南瓜 (迷你、小、中、大、特大、超大).

![多項式與序數迴歸](../../../../translated_images/zh-MO/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 變數不一定要相關

還記得線性迴歸在變數相關性較高時效果更好嗎？邏輯迴歸正好相反——變數不一定要互相配合。這適用於相關性稍弱的這組資料。

### 你需要大量乾淨的資料

使用更多資料，邏輯迴歸便能得出更準確的結果；我們的小型資料集並不適合這項工作，請謹記這一點。

[![初學者機器學習 - 邏輯迴歸的資料分析與準備](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 按一下上方圖片，觀看為線性迴歸準備資料的簡短概覽影片

✅ 想想哪些類型的資料適合用於邏輯迴歸

## 練習 - 整理資料

首先，稍微清理資料，移除空值，並只選取部分欄位：

1. 加入以下程式碼：

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    你隨時可以查看一下新的資料框：

    ```python
    pumpkins.info
    ```

### 視覺化 - 類別圖

現在，你已再次載入南瓜資料的 [入門筆記本](./notebook.ipynb) ，並清理資料，保留一個包含數個變數的資料集，其中包括 `Color`。讓我們在筆記本中使用另一個程式庫來視覺化資料框： [Seaborn](https://seaborn.pydata.org/index.html)，它是以我們先前使用過的 Matplotlib 為基礎建立的。 

Seaborn 提供一些簡潔的資料視覺化方式。例如，你可以比較每個 `Variety` 以及 `Color` 的資料分佈，並以類別圖呈現。

1. 使用 `catplot` 函式建立這類圖表，並使用我們的南瓜資料 `pumpkins`，再為每種南瓜類別指定顏色映射 (橙色或白色):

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

    ![視覺化資料網格](../../../../translated_images/zh-MO/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### 資料前處理：特徵與標籤編碼
南瓜資料集的所有欄位都是字串值。人類可以直觀地處理類別資料，但機器不行。機器學習演算法適用於數字。因此，編碼是資料前處理階段中非常重要的一步，因為它能讓我們在不遺失任何資訊的情況下，把類別資料轉換成數值資料。良好的編碼有助於建立良好的模型。

特徵編碼主要有兩種編碼器：

1. 序數編碼器：適用於序數變數，即資料具有邏輯順序的類別變數，例如資料集中的 `Item Size` 欄位。它會建立映射，讓每個類別以一個數字表示，而該數字就是該類別在欄位中的順序。

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. 類別編碼器：適用於名義變數，即資料沒有邏輯順序的類別變數，例如資料集中除了 `Item Size` 以外的所有特徵。這是一種獨熱編碼，也就是以二元欄位表示每個類別：如果南瓜屬於該 Variety，編碼後的變數便等於 1；否則便等於 0。

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
接着， `ColumnTransformer` 用來把多個編碼器合併為單一步驟，並套用至相應的欄位。

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
另一方面，為標籤編碼時，我們會使用 scikit-learn 的 `LabelEncoder` 類別；這是一個實用程式類別，可協助將標籤正規化，使其只包含介乎 0 和 n_classes-1 (之間的值（此處為 0 和 1）).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
特徵和標籤編碼完成後，我們便可以將它們合併至新的資料框 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 使用序數編碼器處理 `Item Size` 欄位有甚麼優點？

### 分析變數之間的關係

現在我們已完成資料前處理，可以分析特徵與標籤之間的關係，初步了解模型能否根據特徵有效預測標籤。
進行這類分析的最佳方法是繪製資料圖表。我們會再次使用 Seaborn 的 `catplot` 函式，視覺化 `Item Size`,  `Variety` 與 `Color` 之間的關係，並以類別圖呈現。為了更清楚地繪製資料，我們會使用已編碼的 `Item Size` 欄位，以及未編碼的 `Variety` 欄位。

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
![資料視覺化的 catplot](../../../../translated_images/zh-MO/pumpkins_catplot_2.87a354447880b388.webp)

### 使用蜂群圖

由於 Color 是一個二元類別 (白色或非白色)，因此需要採用「一種 [專用方法](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 進行視覺化」。還有其他方法可以呈現這個類別與其他變數之間的關係。 

你可以使用 Seaborn 繪圖，並排視覺化變數。

1. 試試使用「蜂群」圖展示數值分佈：

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![視覺化資料的蜂群圖](../../../../translated_images/zh-MO/swarm_2.efeacfca536c2b57.webp)

<strong>請注意</strong>: 上方的程式碼可能會產生警告，因為 seaborn 無法在蜂群圖中呈現如此大量的資料點。一個可能的解決方法是使用「size」參數縮小標記。不過請注意，這會影響圖表的可讀性。


> **🧮 數學原理**
>
> 邏輯迴歸以「最大概似」概念為基礎，並使用 [S 型函數](https://wikipedia.org/wiki/Sigmoid_function)。圖表中的「S 型函數」看起來像字母「S」。它會接收一個值，並將其映射至 0 和 1 之間。它的曲線也稱為「邏輯曲線」。其公式如下：
>
> ![邏輯函數](../../../../translated_images/zh-MO/sigmoid.8b7ba9d095c789cf.webp)
>
> 其中，S 型函數的中點位於 x 的 0 點，L 是曲線的最大值，而 k 則是曲線的陡峭程度。如果函數的結果大於 0.5，相關標籤便會被歸入二元選擇中的「1」類別；否則便會歸入「0」類別。

## 建立模型

在 Scikit-learn 中建立模型，以進行二元分類，出乎意料地簡單。

[![初學者機器學習 - 使用邏輯迴歸分類資料](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 按一下上方圖片，觀看建立線性迴歸模型的簡短概覽影片

1. 選取要用於分類模型的變數，並呼叫以下函式來分割訓練集和測試集 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 現在，你可以呼叫以下函式來訓練模型 `fit()` 並使用訓練資料，然後列印結果：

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

    看看模型的成績表。考慮到你只有約 1,000 行資料，結果還不錯：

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

雖然你可以列印上方的項目來取得成績表報告 [項目](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) 但使用 [混淆矩陣](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) 或許能讓你更容易了解模型的表現。

> 🎓「[混淆矩陣](https://wikipedia.org/wiki/Confusion_matrix)' (或「錯誤矩陣」) 是一種表格，用來呈現模型預測的真陽性、假陽性、真陰性及假陰性，從而衡量預測的準確度。

1. 若要使用混淆矩陣，請呼叫 `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    看看模型的混淆矩陣：

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

在 Scikit-learn 中，混淆矩陣的列 (軸 0) 代表實際標籤，而欄 (軸 1) 代表預測標籤。

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  真陰性   |  假陽性   |
|   1   |  假陰性   |  真陽性   |

這裏是甚麼情況？假設我們要求模型把南瓜分類為兩個二元類別：「白色」和「非白色」。

- 如果模型預測南瓜為非白色，而它實際上也屬於「非白色」類別，我們便稱之為真陰性，顯示於左上方的數字。
- 如果模型預測南瓜為白色，而它實際上屬於「非白色」類別，我們便稱之為假陰性，顯示於左下方的數字。 
- 如果模型預測南瓜為非白色，而它實際上屬於「白色」類別，我們便稱之為假陽性，顯示於右上方的數字。 
- 如果模型預測南瓜為白色，而它實際上也屬於「白色」類別，我們便稱之為真陽性，顯示於右下方的數字。

你可能已經猜到，真陽性和真陰性的數量越多越好，而假陽性和假陰性的數量越少越好；這表示模型的表現更佳。

混淆矩陣與精確率和召回率有甚麼關係？還記得上方列印的分類報告顯示了精確率 (0.85) 和召回率 (0.67).

精確率 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

召回率 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ 問：根據混淆矩陣，模型的表現如何？答：不錯；有不少真負例，但也有一些假負例。 

讓我們借助混淆矩陣對 TP 的對應關係，重溫一下之前見過的術語/TN 和 FP/FN：

🎓 精確率：TP/(TP + FP) 檢索到的實例中，相關實例所佔的比例 (例如，標籤標記正確的比例)

🎓 召回率：TP/(TP + FN) 相關實例中被檢索到的比例，無論標記是否正確

🎓 F1 分數： (2 * 精確率 * 召回率)/(精確率 + 召回率) 精確率和召回率的加權平均值，最佳為 1，最差為 0

🎓 支援度：所檢索到的每個標籤的出現次數

🎓 準確率： (TP + TN)/(TP + TN + FP + FN) 樣本中預測正確的標籤百分比。

🎓 宏平均：計算每個標籤指標的未加權平均值，不考慮標籤不平衡。

🎓 加權平均：計算每個標籤指標的平均值，並按其支援度加權，以考慮標籤不平衡 (每個標籤的真實實例數目).

✅ 你能想到如果想讓模型減少假負例數目，應該關注哪項指標嗎？

## 將此模型的 ROC 曲線視覺化

[![初學者機器學習 - 使用 ROC 曲線分析邏輯迴歸的效能](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 按一下上方圖片，觀看 ROC 曲線的簡短影片概覽

我們再來進行一次視覺化，看看所謂的「ROC」曲線：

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

使用 Matplotlib 繪製模型的 [接收者操作特徵](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) （ROC）曲線。ROC 曲線常用來從真陽性與假陽性的角度檢視分類器的輸出。「ROC 曲線通常以真陽性率為 Y 軸，以假陽性率為 X 軸。」因此，曲線的陡峭程度，以及曲線與中點線之間的空間都很重要：我們希望曲線能迅速向上並越過該線。在我們的例子中，一開始出現了假陽性，之後曲線便適當地向上並越過該線：

![ROC](../../../../translated_images/zh-MO/ROC_2.777f20cdfc4988ca.webp)

最後，使用 Scikit-learn 的 [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) 計算實際的「曲線下面積」 (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
結果是 `0.9749908725812341`。AUC 的範圍介乎 0 至 1，因此分數越高越好，因為預測百分之百正確的模型，其 AUC 會是 1；在這個例子中，模型的表現 _相當不錯_. 

在未來關於分類的課堂中，你會學到如何反覆調整以提升模型的分數。不過現在，恭喜! 你已完成這些迴歸課程!

---
## 🚀挑戰

關於邏輯迴歸，還有很多內容值得深入探討! 不過，最好的學習方法是親自實驗。找一個適合這類分析的資料集，並用它建立模型。你學到了甚麼？提示：試試 [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) 尋找有趣的資料集。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 複習與自學

閱讀 [這篇來自 Stanford 的論文](https://web.stanford.edu/~jurafsky/slp3/5.pdf) 了解邏輯迴歸的一些實際用途。想一想，迄今為止我們學過的迴歸類型中，哪些任務更適合其中一種？哪種方法最有效？

## 作業 

[重新嘗試此迴歸](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->