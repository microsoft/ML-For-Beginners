# 使用羅吉斯迴歸預測類別

![羅吉斯迴歸與線性迴歸資訊圖表](../../../../translated_images/zh-TW/linear-vs-logistic.ba180bf95e7ee667.webp)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [本課程提供 R 版本！!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## 簡介

在這個迴歸單元的最後一課中，我們將介紹一種基本的 _經典_ 機器學習技術：羅吉斯迴歸。你可以使用這項技術找出模式，以預測二元類別。這顆糖果是巧克力嗎？這種疾病會傳染嗎？這位顧客會選擇這項產品嗎？ 

在本課程中，你將學到：

- 用於資料視覺化的新程式庫
- 羅吉斯迴歸技巧

✅ 在這個 [學習單元](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## 先備知識

在處理過南瓜資料後，我們已經足夠熟悉資料，知道其中有一個二元類別可以用來分析： `Color`.

讓我們建立羅吉斯迴歸模型，根據一些變數來預測 _特定南瓜可能呈現的顏色_ (橘色 🎃 還是白色 👻).

> 為什麼我們要在迴歸單元中討論二元分類？這只是為了方便表述，因為羅吉斯迴歸 [實際上是一種分類方法](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)儘管它是以線性為基礎的方法。你可以在下一個單元中了解其他資料分類方式。

## 定義問題

為了方便討論，我們會將其表示為二元類別：「白色」或「非白色」。資料集中也有「條紋」類別，但樣本很少，所以我們不會使用。無論如何，移除空值後，這個類別就會消失。

> 🎃 趣聞：白色南瓜有時也稱為「幽靈」南瓜。它們不太容易雕刻，因此不像橘色南瓜那麼受歡迎，不過外觀很酷! 因此，我們也可以將問題改寫為：「幽靈」或「非幽靈」。👻

## 關於羅吉斯迴歸

羅吉斯迴歸與你先前學過的線性迴歸有幾個重要差異。

[![機器學習初學者 - 認識機器學習分類中的羅吉斯迴歸](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 點選上方圖片，觀看羅吉斯迴歸的簡短影片概覽。

### 二元分類

羅吉斯迴歸不具備與線性迴歸相同的功能。前者會預測二元類別 (「白色或非白色」) 而後者則能預測連續值，例如根據南瓜的產地和採收時間， _其價格會上漲多少_.

![南瓜分類模型](../../../../translated_images/zh-TW/pumpkin-classifier.562771f104ad5436.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

### 其他分類方式

羅吉斯迴歸還有其他類型，包括多項式和序位羅吉斯迴歸：

- <strong>多項式</strong>, 涉及兩個以上的類別，例如「橘色、白色和條紋」。
- <strong>序位</strong>, 涉及有順序的類別；如果我們想要依照邏輯排列結果，這種方法就很有用，例如依照有限的尺寸順序排列南瓜 (迷你、小、中、大、特大、超特大).

![多項式與序位迴歸](../../../../translated_images/zh-TW/multinomial-vs-ordinal.36701b4850e37d86.webp)

### 變數不一定要相關

還記得線性迴歸在變數相關性較高時效果更好嗎？羅吉斯迴歸則相反，變數不必彼此一致。這適用於相關性較弱的這組資料。

### 你需要大量乾淨的資料

使用更多資料能讓羅吉斯迴歸得出更準確的結果；我們的小型資料集並不適合這項任務，因此請記住這一點。

[![機器學習初學者 - 羅吉斯迴歸的資料分析與準備](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 點選上方圖片，觀看線性迴歸資料準備的簡短影片概覽

✅ 想想哪些類型的資料適合使用羅吉斯迴歸

## 練習 - 整理資料

首先，稍微清理資料，移除空值，並只選取部分欄位：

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

### 視覺化 - 類別圖

現在你已再次載入南瓜資料的 [起始筆記本](./notebook.ipynb) ，並清理資料，只保留包含數個變數的資料集，其中包括 `Color`。讓我們在筆記本中使用不同的程式庫將資料框視覺化： [Seaborn](https://seaborn.pydata.org/index.html)，它以我們稍早使用過的 Matplotlib 為基礎。 

Seaborn 提供一些簡潔的資料視覺化方式。例如，你可以比較每個 `Variety` 和 `Color` 在類別圖中的資料分布。

1. 使用 `catplot` 函式建立這種圖表，並使用我們的南瓜資料 `pumpkins`，再為每個南瓜類別指定顏色對應 (橘色或白色):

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

    ![視覺化資料網格](../../../../translated_images/zh-TW/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### 資料前處理：特徵與標籤編碼
南瓜資料集的所有欄位都是字串值。人類很容易理解類別資料，但機器卻不然。機器學習演算法很擅長處理數字。因此，編碼是資料前處理階段非常重要的一步，因為它能讓我們將類別資料轉換為數值資料，同時不遺失任何資訊。良好的編碼有助於建立良好的模型。

特徵編碼主要有兩種編碼器：

1. 序位編碼器：適用於序位變數，也就是資料具有邏輯順序的類別變數，例如資料集中的 `Item Size` 欄位。它會建立一種對應方式，讓每個類別都以一個數字表示，該數字就是類別在欄位中的順序。

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. 類別編碼器：適用於名目變數，也就是資料沒有邏輯順序的類別變數，例如資料集中除了 `Item Size` 以外的所有特徵。這是一種獨熱編碼，也就是以二元欄位表示每個類別：如果南瓜屬於該 Variety，編碼後的變數值就是 1，否則為 0。

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
接著， `ColumnTransformer` 用來將多個編碼器合併為單一步驟，並套用至適當的欄位。

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
另一方面，若要編碼標籤，我們會使用 scikit-learn 的 `LabelEncoder` 類別，這是一個協助正規化標籤的工具類別，讓標籤只包含介於 0 和 n_classes-1 (之間的值；此處為 0 和 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
特徵和標籤編碼完成後，我們可以將它們合併至新的資料框 `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ 對 `Item Size` 欄位使用序位編碼器有什麼優點？

### 分析變數之間的關係

現在資料已完成前處理，我們可以分析特徵與標籤之間的關係，大致了解模型能否根據特徵有效預測標籤。
分析這類關係的最佳方式是繪製資料圖表。我們會再次使用 Seaborn 的 `catplot` 函式，視覺化 `Item Size`,  `Variety` 和 `Color` 在類別圖中的關係。為了更清楚地呈現資料，我們會使用已編碼的 `Item Size` 欄位，以及未編碼的 `Variety` 欄位。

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
![資料視覺化的 catplot](../../../../translated_images/zh-TW/pumpkins_catplot_2.87a354447880b388.webp)

### 使用蜂群圖

由於 Color 是二元類別 (白色或非白色)，因此需要採用「 [專用方法](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) 進行視覺化」。還有其他方法可以呈現這個類別與其他變數之間的關係。 

你可以使用 Seaborn 圖表並排視覺化變數。

1. 試試「蜂群」圖，以呈現數值分布：

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![視覺化資料的蜂群圖](../../../../translated_images/zh-TW/swarm_2.efeacfca536c2b57.webp)

<strong>請注意</strong>: 上述程式碼可能會產生警告，因為 seaborn 無法在蜂群圖中呈現如此大量的資料點。一個可能的解決方法是使用「size」參數縮小標記。不過請注意，這會影響圖表的可讀性。


> **🧮 數學解說**
>
> 羅吉斯迴歸使用「最大概似」的概念，並運用 [sigmoid 函式](https://wikipedia.org/wiki/Sigmoid_function)。「Sigmoid 函式」在圖表上看起來像字母「S」。它會將一個值映射到 0 到 1 之間。它的曲線也稱為「羅吉斯曲線」。公式如下：
>
> ![羅吉斯函式](../../../../translated_images/zh-TW/sigmoid.8b7ba9d095c789cf.webp)
>
> 其中，sigmoid 函式的中點位於 x = 0，L 是曲線的最大值，而 k 是曲線的陡峭程度。如果函式的結果大於 0.5，該標籤就會被歸入二元選項中的「1」類別；否則會被分類為「0」。

## 建立模型

使用 Scikit-learn 建立模型來進行二元分類，出乎意料地簡單。

[![機器學習初學者 - 使用羅吉斯迴歸分類資料](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 點選上方圖片，觀看建立線性迴歸模型的簡短影片概覽

1. 選取要用於分類模型的變數，並呼叫以下項目來切分訓練集和測試集 `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. 接著，呼叫以下項目來訓練模型 `fit()` 並使用訓練資料，然後列印結果：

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

    看看模型的評分結果。考量到資料只有約 1000 列，這個結果還不錯：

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

## 透過混淆矩陣深入理解

雖然你可以列印上方項目來取得評分報告 [術語](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ，但使用 [混淆矩陣](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) 可能更容易理解模型的表現。

> 🎓「[混淆矩陣](https://wikipedia.org/wiki/Confusion_matrix)' (或「錯誤矩陣」) 是一種表格，用來呈現模型預測的真陽性、偽陽性、真陰性和偽陰性，藉此衡量預測準確度。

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

在 Scikit-learn 中，混淆矩陣的列 (軸 0) 代表實際標籤，欄 (軸 1) 代表預測標籤。

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  真陰性   |  偽陽性   |
|   1   |  偽陰性   |  真陽性   |

這代表什麼？假設我們的模型要將南瓜分成兩個二元類別：「白色」和「非白色」。

- 如果模型預測南瓜是非白色，而且實際上也屬於「非白色」類別，我們就稱之為真陰性，對應左上角的數字。
- 如果模型預測南瓜是白色，但實際上屬於「非白色」類別，我們就稱之為偽陰性，對應左下角的數字。 
- 如果模型預測南瓜是非白色，但實際上屬於「白色」類別，我們就稱之為偽陽性，對應右上角的數字。 
- 如果模型預測南瓜是白色，而且實際上也屬於「白色」類別，我們就稱之為真陽性，對應右下角的數字。

你可能已經猜到，真陽性和真陰性的數量越多越好，而偽陽性和偽陰性的數量越少越好，這表示模型的表現越佳。

混淆矩陣與精確率和召回率有什麼關係？還記得上方列印的分類報告中，精確率 (0.85) 和召回率 (0.67).

精確率 = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

召回率 = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ 問：根據混淆矩陣，模型的表現如何？答：還不錯；有不少真陰性，但也有一些假陰性。 

讓我們藉由混淆矩陣中 TP 的對應關係，重新回顧先前看到的術語/TN 和 FP/FN：

🎓 精確率：TP/(TP + FP) 檢索出的實例中，相關實例所占的比例 (例如，哪些標籤被正確標記)

🎓 召回率：TP/(TP + FN) 相關實例中被檢索出的比例，無論是否正確標記

🎓 F1 分數： (2 * 精確率 * 召回率)/(精確率 + 召回率) 精確率與召回率的加權平均，最佳為 1，最差為 0

🎓 支援度：每個檢索到的標籤出現的次數

🎓 準確率： (TP + TN)/(TP + TN + FP + FN) 樣本中被正確預測的標籤百分比。

🎓 宏平均：計算每個標籤的未加權平均指標，不將標籤不平衡納入考量。

🎓 加權平均：計算每個標籤的平均指標，並依照支援度加權，將標籤不平衡納入考量 (每個標籤的真實實例數量).

✅ 你想想看，如果希望模型減少假陰性的數量，應該關注哪項指標？

## 將此模型的 ROC 曲線視覺化

[![給初學者的機器學習——使用 ROC 曲線分析邏輯迴歸效能](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 點擊上方圖片，觀看 ROC 曲線的簡短影片介紹

再來做一個視覺化，看看所謂的「ROC」曲線：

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

使用 Matplotlib 繪製模型的 [接收者操作特徵](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) （ROC）曲線。ROC 曲線常用來檢視分類器輸出中的真陽性與假陽性。「ROC 曲線通常以真陽性率為 Y 軸，以假陽性率為 X 軸。」因此，曲線的陡峭程度，以及曲線與中點線之間的空間都很重要：我們希望曲線能迅速向上並超越這條線。在我們的案例中，一開始有假陽性，接著曲線就適當地向上並超越了這條線：

![ROC](../../../../translated_images/zh-TW/ROC_2.777f20cdfc4988ca.webp)

最後，使用 Scikit-learn 的 [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) 來計算實際的「曲線下面積」 (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
結果為 `0.9749908725812341`。由於 AUC 的範圍是 0 到 1，因此分數越高越好，因為預測完全正確的模型，其 AUC 會是 1；在這個案例中，模型的表現 _相當不錯_. 

在未來關於分類的課程中，你會學到如何反覆調整以提升模型分數。但現在，恭喜你! 你已完成這些迴歸課程!

---
## 🚀 挑戰

關於邏輯迴歸，還有很多內容值得深入探討! 但學習的最佳方式是親自嘗試。找一個適合這類分析的資料集，並用它建立模型。你學到了什麼？提示：試試 [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) 找一些有趣的資料集。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## 複習與自學

閱讀 [這篇來自 Stanford 的論文](https://web.stanford.edu/~jurafsky/slp3/5.pdf) 的前幾頁，了解邏輯迴歸的一些實際用途。思考一下，對於我們目前為止學過的迴歸任務，哪一類更適合哪些任務。哪一種效果最好？

## 作業 

[重試這個迴歸單元](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->