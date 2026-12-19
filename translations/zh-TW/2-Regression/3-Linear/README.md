# 使用 Scikit-learn 建立迴歸模型：四種迴歸方法

## 初學者須知

當我們想要預測一個 <strong>數值</strong> (例如房價、氣溫或銷售額).
它會找出一條最能表示輸入特徵與輸出之間關係的直線。

本課程著重於理解概念，再進一步探索更進階的迴歸技術。
![線性迴歸與多項式迴歸資訊圖表](../../../../translated_images/zh-TW/linear-polynomial.5523c7cb6576ccab.webp)
> 資訊圖表作者： [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [本課程也提供 R 版本!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### 簡介 

到目前為止，你已利用我們將在整個課程中使用的南瓜定價資料集中的範例資料，探索了迴歸的概念。你也使用 Matplotlib 將資料視覺化。

現在，你已準備好深入了解機器學習中的迴歸。視覺化能幫助你理解資料，而機器學習真正的威力來自於 _訓練模型_. 模型會利用歷史資料進行訓練，自動掌握資料之間的相依關係，並讓你預測模型從未見過的新資料結果。

本課程將進一步介紹兩種迴歸： _基本線性迴歸_ 以及 _多項式迴歸_, 並探討這些技術背後的一些數學原理。這些模型能讓我們根據不同的輸入資料預測南瓜價格。 

[![機器學習初學者－認識線性迴歸](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 點選上方圖片，觀看線性迴歸的簡短影片介紹。

> 整套課程假設你只具備最基本的數學知識，並致力於讓其他領域的學生也能輕鬆學習。因此，請留意筆記、🧮 數學提示、圖表和其他有助於理解的學習工具。

### 先備知識

你現在應該已熟悉我們所檢視的南瓜資料結構。本課程的 _notebook.ipynb_ 檔案中已預先載入並清理好資料。在檔案中，南瓜價格以每蒲式耳為單位，顯示在新的資料框中。請確認你能在 Visual Studio Code 的核心中執行這些筆記本。

### 準備

提醒一下，你載入這些資料是為了向資料提出問題。 

- 什麼時候買南瓜最划算？ 
- 一箱迷你南瓜大約會是多少錢？
- 我應該買半蒲式耳的籃子，還是買一又/九蒲式耳的箱子？
讓我們繼續深入探索這些資料。

在上一課中，你建立了 Pandas 資料框，並填入原始資料集的一部分，同時將價格統一換算為每蒲式耳的價格。不過，這麼做只能取得約 400 個資料點，而且資料只涵蓋秋季月份。 

請看看本課程隨附筆記本中預先載入的資料。資料已預先載入，並繪製了初步散佈圖來呈現月份資料。或許我們可以進一步清理資料，更詳細地了解資料的特性。

## 線性迴歸線

如同你在第 1 課所學，線性迴歸的目標是繪製一條線，以便：

- <strong>呈現變數之間的關係</strong>. 呈現變數之間的關係
- <strong>進行預測</strong>. 準確預測新的資料點會落在線上的哪個位置。 
 
通常會使用 <strong>最小平方法迴歸</strong> 來繪製這種類型的直線。「最小平方法」指的是將模型的總誤差降至最低的過程。對於每個資料點，我們會測量其與迴歸線之間的垂直距離， (稱為殘差) 也就是實際資料點與迴歸線之間的距離。  

我們將這些距離平方，主要有兩個原因：  

1. **重視大小而非方向:** 我們希望將 -5 的誤差與 +5 的誤差視為相同。平方後，所有數值都會變成正數。  

2. **加重離群值的影響:** 平方會讓較大的誤差占更高比重，使迴歸線更靠近那些距離較遠的點。  

接著，我們將所有平方後的數值相加。目標是找出一條特定的直線，讓最後的總和達到最低， (也就是可能的最小值)——因此稱為「最小平方法」。  

> **🧮 帶我看看背後的數學** 
> 
> 這條線稱為 _最佳擬合線_ 可以用 [一個方程式](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 是「解釋變數」。 `Y` 是「應變數」。直線的斜率為 `b` 而 `a` 是 y 截距，表示 `Y` 的值，當 `X = 0`. 
>
>![計算斜率](../../../../translated_images/zh-TW/slope.f3c9d5910ddbfcf9.webp)
>
> 首先，計算斜率 `b`。資訊圖表作者： [Jen Looper](https://twitter.com/jenlooper)
>
> 換句話說，回到南瓜資料最初的問題：「依月份預測每蒲式耳南瓜的價格」， `X` 代表價格，而 `Y` 代表銷售月份。 
>
>![完成方程式](../../../../translated_images/zh-TW/calculation.a209813050a1ddb1.webp)
>
> 計算 Y 的值。如果你付的價格大約是 $4，那一定是四月! 資訊圖表作者： [Jen Looper](https://twitter.com/jenlooper)
>
> 用來計算直線的數學必須呈現直線的斜率，而斜率也取決於截距，也就是 `Y` 的位置，當 `X = 0`.
>
> 你可以在以下網站查看這些數值的計算方法： [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) 。也可以造訪 [這個最小平方法計算器](https://www.mathsisfun.com/data/least-squares-calculator.html) 看看數值如何影響直線。

## 相關性

另一個需要了解的術語是 <strong>相關係數</strong> 用來表示指定的 X 與 Y 變數之間的關係。使用散佈圖可以快速將這個係數視覺化。資料點沿著整齊直線分布的圖表具有高度相關性；資料點散布在 X 與 Y 之間各處的圖表則相關性較低。

良好的線性迴歸模型應該具有較高的 (接近 1，而不是 0) 使用最小平方法迴歸計算出的相關係數，並搭配迴歸線。

✅ 執行本課程隨附的筆記本，查看月份與價格的散佈圖。依照你對散佈圖的判讀，南瓜銷售資料中的月份與價格之間似乎有高度相關性，還是低度相關性？如果使用更精細的測量方式，而不是 `Month`，例如 <em>一年中的第幾天</em> (也就是從年初起算的天數)?

在下方的程式碼中，我們假設已清理好資料，並取得名為 `new_pumpkins`的資料框，如下所示：

識別碼 | 月份 | 一年中的第幾天 | 品種 | 城市 | 包裝 | 最低價格 | 最高價格 | 價格
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> 清理資料的程式碼可在 [`notebook.ipynb`](notebook.ipynb)中找到。我們執行了與上一課相同的清理步驟，並使用以下運算式計算 `DayOfYear` 欄： 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

現在你已了解線性迴歸背後的數學原理，讓我們建立迴歸模型，看看能否預測哪種南瓜包裝的價格最划算。為節日南瓜園購買南瓜的人可能會需要這項資訊，以便最佳化為南瓜園採購的南瓜包裝。

## 尋找相關性

[![機器學習初學者－尋找相關性：線性迴歸的關鍵](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 點選上方圖片，觀看相關性的簡短影片介紹。

你可能已在上一課看過不同月份的平均價格，如下所示：

<img alt="Average price by month" src="../../../../translated_images/zh-TW/barchart.a833ea9194346d76.webp" width="50%"/>

這表示資料之間應該存在某種相關性，我們可以嘗試訓練線性迴歸模型，預測 `Month` 與 `Price`之間，或是 `DayOfYear` 與 `Price`之間的關係。以下是顯示後者關係的散佈圖：

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-TW/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

我們使用 `corr` 函式來看看是否存在相關性：

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

看來相關性相當低，使用 `Month` 計算為 -0.15，使用 `DayOfYear`則為 -0.17。不過，資料中可能還存在其他重要的關係。不同南瓜品種的價格似乎分成不同群集。為了驗證這個假設，讓我們用不同顏色繪製各個南瓜類別。將 `ax` 參數傳入 `scatter` 繪圖函式，就能在同一張圖上繪製所有資料點：

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-TW/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

我們的分析顯示，品種對整體價格的影響比實際銷售日期更大。從長條圖可以看出這一點：

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/zh-TW/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

我們先只聚焦在一種南瓜品種，也就是「派用南瓜」，看看日期對價格有什麼影響：

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-TW/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

現在，如果我們計算 `Price` 與 `DayOfYear` 之間的相關性，並使用 `corr` 函式，會得到類似 `-0.27` 的結果，這表示訓練預測模型是有意義的。

> 訓練線性迴歸模型之前，務必確認資料乾淨。線性迴歸無法妥善處理遺漏值，因此最好移除所有空白儲存格：

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

另一種做法是以相應欄位的平均值填補空值。

## 簡單線性迴歸

[![機器學習初學者－使用 Scikit-learn 進行線性與多項式迴歸](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 點選上方圖片，觀看線性與多項式迴歸的簡短影片介紹。

若要訓練線性迴歸模型，我們會使用 **Scikit-learn** 程式庫。

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

首先將輸入值 (特徵) 與預期輸出 (標籤) 分別放入不同的 numpy 陣列：

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 請注意，我們必須對輸入資料執行 `reshape` ，線性迴歸套件才能正確理解資料。線性迴歸需要以 2D 陣列作為輸入，其中陣列的每一列都對應一個輸入特徵向量。由於我們只有一個輸入，因此需要形狀為 N&times;×1 的陣列，其中 N 是資料集的大小。

接著，我們需要將資料分成訓練集與測試集，以便在訓練後驗證模型：

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

最後，訓練線性迴歸模型本身只需要兩行程式碼。我們先定義 `LinearRegression` 物件，再使用 `fit` 方法將模型套用至資料並進行擬合：

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

迴歸 `LinearRegression` 物件在 `fit`訓練後包含迴歸的所有係數，可使用 `.coef_` 屬性存取。在我們的案例中，只有一個係數，應該約為 `-0.017`。我們也可以使用 `lin_reg.intercept_` ——其值在我們的案例中約為 `21` ，代表年初的價格。

若要了解模型的準確度，可以在測試資料集上預測價格，再測量預測值與預期值有多接近。這可以使用均方根誤差 (RMSE) 指標計算，它是所有預期值與預測值之間平方差平均值的平方根。

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

我們的誤差似乎約為 2 個點，也就是 ~17%。表現不太理想。模型品質的另一項指標是 <strong>決定係數</strong>, 可以如下取得：

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
如果值為 0，代表模型沒有將輸入資料納入考量，並且表現如同 <em>最差的線性預測器</em>, 也就是結果的平均值。值為 1 則代表我們可以完美預測所有預期輸出。在我們的案例中，係數約為 0.06，相當低。

我們也可以將測試資料與迴歸線一起繪製出來，以便更清楚地了解迴歸在我們案例中的運作方式：

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/zh-TW/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 多項式迴歸

線性迴歸的另一種類型是多項式迴歸。有時變數之間存在線性關係——南瓜的體積越大，價格越高——但有時這些關係無法用平面或直線表示。 

✅ 以下是 [更多範例](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 這些資料可以使用多項式迴歸

再看看日期與價格之間的關係。這張散佈圖看起來一定要用直線分析嗎？價格不會波動嗎？在這種情況下，可以嘗試多項式迴歸。

✅ 多項式是由一個或多個變數與係數組成的數學表示式

多項式迴歸會建立一條曲線，以更貼合非線性資料。在我們的案例中，如果將平方的 `DayOfYear` 變數加入輸入資料，就能用拋物線擬合資料，並在一年中的某個時間點達到最低值。

Scikit-learn 提供了實用的 [pipeline API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) 可將不同的資料處理步驟組合在一起。 **pipeline** 是由多個 <strong>估計器</strong>. 串接而成。在我們的案例中，我們會建立一個 pipeline，先為模型加入多項式特徵，再訓練迴歸模型：

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

使用 `PolynomialFeatures(2)` 代表我們會將輸入資料中所有二次多項式都納入考量。在我們的案例中，這只會是 `DayOfYear`<sup>2</sup>，但若有兩個輸入變數 X 和 Y，則會加入 X<sup>2</sup>、XY 和 Y<sup>2</sup>。如果需要，也可以使用更高次的多項式。

Pipeline 的使用方式與原本的 `LinearRegression` 物件相同，也就是說，我們可以 `fit` 這個 pipeline，然後使用 `predict` 取得預測結果：

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

若要繪製平滑的近似曲線，我們會使用 `np.linspace` 建立均勻分布的輸入值範圍，而不是直接使用未排序的測試資料來繪圖 (否則會產生鋸齒狀的線條):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

以下是呈現測試資料與近似曲線的圖表：

<img alt="Polynomial regression" src="../../../../translated_images/zh-TW/poly-results.ee587348f0f1f60b.webp" width="50%" />

使用多項式迴歸可以得到稍低的 RMSE 和稍高的決定係數，但改善幅度不大。我們需要將其他特徵納入考量!

> 可以看到，南瓜的最低價格大約出現在萬聖節前後。你能解釋這是為什麼嗎？ 

🎃 恭喜，你剛建立了一個可以協助預測派用南瓜價格的模型。你大概可以對所有南瓜品種重複相同的流程，但那會很繁瑣。接下來我們來學習如何在模型中納入南瓜品種!

## 類別特徵

理想情況下，我們希望能使用同一個模型預測不同南瓜品種的價格。然而， `Variety` 欄位與 `Month`這類欄位不太一樣，因為它包含非數值。這類欄位稱為 <strong>類別特徵</strong>.

[![初學者的機器學習 - 使用線性迴歸預測類別特徵](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 點選上方圖片，觀看使用類別特徵的簡短影片介紹。

以下可以看到平均價格如何依品種而異：

<img alt="Average price by variety" src="../../../../translated_images/zh-TW/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

若要將品種納入考量，首先需要將其轉換為數值形式，也就是 <strong>編碼</strong> 。有幾種做法：

* 簡單的 <strong>數值編碼</strong> 會建立一份不同品種的清單，再以品種在清單中的索引取代品種名稱。這不是線性迴歸的最佳做法，因為線性迴歸會使用索引的實際數值，乘上某個係數後加到結果中。在我們的案例中，即使確保索引依特定順序排列，索引值與價格之間的關係顯然仍是非線性的。
* <strong>獨熱編碼</strong> 會將 `Variety` 欄位取代為 4 個不同欄位，每個品種各一個。每個欄位的值會是 `1` （若對應的資料列屬於該品種），否則會是 `0` 。這表示線性迴歸中會有四個係數，每個南瓜品種各一個，負責表示該品種的「起始價格」 (或者更確切地說是「額外價格」) 。

以下程式碼展示如何對品種進行獨熱編碼：

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | 童話南瓜 | 迷你南瓜 | 混合傳家寶品種 | 派用南瓜
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

若要使用獨熱編碼後的品種作為輸入來訓練線性迴歸，只要正確初始化 `X` 並正確準備 `y` 資料即可：

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

其餘程式碼與前面用來訓練線性迴歸的程式碼相同。試著執行後，你會發現均方誤差大致相同，但決定係數高得多（約 77%） (~77%)。若要讓預測更準確，可以將更多類別特徵，以及數值特徵納入考量，例如 `Month` 或 `DayOfYear`。若要取得一個大型特徵陣列，可以使用 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

這裡我們也將 `City` 和 `Package` 類型納入考量，得到 RMSE 2.84 (10.5%)，決定係數為 0.94!

## 整合所有內容

若要建立最佳模型，可以使用結合 (獨熱編碼類別特徵與數值特徵) 的資料，並搭配上例中的多項式迴歸。以下提供完整程式碼，方便你參考：

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

這應該能讓決定係數達到最佳，接近 97%，且 RMSE=2.23 (~預測誤差為 8%).

| 模型 | RMSE | 決定係數 |
|-------|-----|---------------|
| `DayOfYear` 線性 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 多項式 | 2.73 (17.0%) | 0.08 |
| `Variety` 線性 | 5.24 (19.7%) | 0.77 |
| 所有特徵線性 | 2.84 (10.5%) | 0.94 |
| 所有特徵多項式 | 2.23 (8.25%) | 0.97 |

🏆 做得好! 你在一堂課中建立了四個迴歸模型，並將模型品質提升至 97%。在迴歸單元的最後一節，你將學習如何使用邏輯迴歸判定類別。 

---
## 🚀挑戰

在這本筆記本中測試幾種不同的變數，看看相關性如何對應模型準確度。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 複習與自學

本課中我們學習了線性迴歸。還有其他重要的迴歸類型。請閱讀逐步迴歸、Ridge、Lasso 和 Elasticnet 技術。若想進一步學習，一門很棒的課程是 [史丹佛統計學習課程](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 作業 

[建立模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->