# 使用 Scikit-learn 建立回歸模型：四種回歸方法

## 初學者須知

當我們想預測一個 <strong>數值</strong> (例如樓價、溫度或銷售額時，便會使用線性回歸).
線性回歸透過找出最能代表輸入特徵與輸出之間關係的直線來運作。

本課會先着重理解概念，再探索更進階的回歸技術。
![線性回歸與多項式回歸資訊圖表](../../../../translated_images/zh-MO/linear-polynomial.5523c7cb6576ccab.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)
## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [本課亦提供 R 語言版本!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### 簡介 

到目前為止，你已透過南瓜定價資料集收集的範例資料，探索了回歸的概念；整個課程都會使用這個資料集。你亦使用 Matplotlib 將資料視覺化。

現在，你已準備好深入了解機器學習中的回歸。視覺化有助你理解資料，而機器學習的真正力量來自 _訓練模型_. 模型會以歷史資料進行訓練，自動掌握資料之間的依存關係，並讓你預測模型未曾見過的新資料的結果。

本課會進一步介紹兩種回歸： _基本線性回歸_ 以及 _多項式回歸_, 並會講解這些技術背後的一些數學原理。這些模型能讓我們根據不同的輸入資料預測南瓜價格。 

[![適合初學者的機器學習——了解線性回歸](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 按一下上方的圖片，觀看線性回歸的簡短影片概覽。

> 本課程假設學員只具備基本的數學知識，並致力讓來自其他領域的學生也能輕鬆學習。請留意筆記、🧮 數學提示、圖表及其他有助理解的學習工具。

### 先備知識

你現在應該已熟悉我們正在檢視的南瓜資料結構。資料已預先載入並完成初步清理，位於本課的 _notebook.ipynb_ 檔案中。檔案內的資料框會以蒲式耳為單位顯示南瓜價格。請確保可以在 Visual Studio Code 的核心中執行這些筆記本。

### 準備工作

提醒一下，載入這些資料是為了向資料提出問題。 

- 甚麼時候買南瓜最好？ 
- 一箱迷你南瓜大約會是多少錢？
- 應該買半蒲式耳籃裝，還是買 1 1/9 蒲式耳箱裝？
讓我們繼續深入探索這些資料。

在上一課中，你建立了一個 Pandas 資料框，並填入原始資料集的一部分，將價格標準化為每蒲式耳的價格。然而，這樣只能取得約 400 個資料點，而且資料只涵蓋秋季月份。 

看看本課隨附筆記本中預先載入的資料。資料已預先載入，並繪製了初步散佈圖來呈現月份資料。或許我們可以進一步清理資料，了解其特性。

## 線性回歸線

如第一課所學，線性回歸的目標是繪製一條線，以便：

- <strong>顯示變數之間的關係</strong>. 顯示變數之間的關係
- <strong>作出預測</strong>. 準確預測新資料點相對於該直線的位置。 
 
一般會使用 <strong>最小二乘回歸</strong> 來繪製這類直線。「最小二乘」指的是在模型中將總誤差降至最低的過程。對於每個資料點，我們會量度其垂直距離 (稱為殘差) 即實際資料點與回歸線之間的距離。  

我們將這些距離平方，主要有兩個原因：  

1. **只看大小，不看方向:** 我們希望將 -5 的誤差與 +5 的誤差視為相同。平方會令所有數值變成正數。  

2. **加重離群值的影響:** 平方會令較大的誤差佔更大比重，迫使直線更貼近距離較遠的資料點。  

然後將所有平方值相加。我們的目標是找出一條特定的直線，使最終總和達到最低 (即可能的最小值)——這就是「最小二乘」名稱的由來。  

> **🧮 讓我看看數學原理** 
> 
> 這條線稱為 _最佳擬合線_ 可以用以下方式表示： [一條方程式](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 是「解釋變數」。 `Y` 是「因變數」。直線的斜率是 `b` 而 `a` 是 y 截距，指的是當 `Y` 時的數值 `X = 0`. 
>
>![計算斜率](../../../../translated_images/zh-MO/slope.f3c9d5910ddbfcf9.webp)
>
> 首先，計算斜率 `b`。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)
>
> 換言之，對照我們最初的南瓜資料問題：「按月份預測每蒲式耳南瓜的價格」， `X` 代表價格，而 `Y` 代表銷售月份。 
>
>![完成方程式](../../../../translated_images/zh-MO/calculation.a209813050a1ddb1.webp)
>
> 計算 Y 的值。如果你支付的價格約為 $4，那一定是四月! 資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)
>
> 計算直線的數學方法必須呈現其斜率；斜率亦取決於截距，即 `Y` 在 `X = 0`.
>
> 時所在的位置。你可以在以下網站查看這些數值的計算方法： [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) 網站。亦可瀏覽 [這個最小二乘計算器](https://www.mathsisfun.com/data/least-squares-calculator.html) 了解數值如何影響直線。

## 相關性

另一個需要了解的術語是 <strong>相關係數</strong> 用來表示指定 X 和 Y 變數之間的關係。使用散佈圖便能快速將這個係數視覺化。資料點排列成整齊直線的圖表代表相關性高；資料點在 X 和 Y 之間四散分佈的圖表則代表相關性低。

理想的線性回歸模型應具有較高的 (接近 1 而非 0) 使用最小二乘回歸方法及回歸線計算所得的相關係數。

✅ 執行本課隨附的筆記本，查看月份與價格的散佈圖。根據你對散佈圖的觀察，南瓜銷售月份與價格之間的資料關係似乎是高相關還是低相關？如果使用更精細的度量，而不是 `Month`，例如 <em>一年中的日期</em> (（即自年初起計的日數），結果會有變化嗎？)?

在以下程式碼中，我們假設資料已清理完成，並取得名為 `new_pumpkins`的資料框，如下所示：

編號 | 月份 | 一年中的日數 | 品種 | 城市 | 包裝 | 最低價格 | 最高價格 | 價格
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | 派餡類型 | 巴爾的摩 | 1 1/9 蒲式耳紙箱 | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | 派餡類型 | 巴爾的摩 | 1 1/9 蒲式耳紙箱 | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | 派餡類型 | 巴爾的摩 | 1 1/9 蒲式耳紙箱 | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | 派餡類型 | 巴爾的摩 | 1 1/9 蒲式耳紙箱 | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | 派餡類型 | 巴爾的摩 | 1 1/9 蒲式耳紙箱 | 15.0 | 15.0 | 13.636364

> 清理資料的程式碼可在 [`notebook.ipynb`](notebook.ipynb)找到。我們採用了與上一課相同的清理步驟，並使用以下運算式計算 `DayOfYear` 欄： 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

現在你已了解線性回歸背後的數學原理，讓我們建立一個回歸模型，看看能否預測哪種南瓜包裝的價格最優惠。為節日南瓜園購買南瓜的人，可能會想取得這些資訊，以便最佳化為園區購買的南瓜包裝。

## 尋找相關性

[![適合初學者的機器學習——尋找相關性：線性回歸的關鍵](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 按一下上方的圖片，觀看相關性的簡短影片概覽。

你可能已從上一課看到，不同月份的平均價格如下：

<img alt="Average price by month" src="../../../../translated_images/zh-MO/barchart.a833ea9194346d76.webp" width="50%"/>

這表示兩者應該存在某種相關性，我們可以嘗試訓練線性回歸模型，預測 `Month` 與 `Price`之間的關係，或 `DayOfYear` 與 `Price`之間的關係。以下散佈圖顯示後者的關係：

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-MO/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

讓我們使用 `corr` 函式，看看兩者是否相關：

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

看來相關性相當低，使用 `Month` 計算為 -0.15，使用 `DayOfYear`計算則為 -0.17，但可能還存在另一個重要關係。不同南瓜品種似乎各自形成不同的價格群組。為了驗證這個假設，讓我們用不同顏色繪製各個南瓜類別。傳入一個 `ax` 參數至 `scatter` 繪圖函式，就可以在同一張圖表上繪製所有資料點：

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-MO/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

我們的調查顯示，品種對整體價格的影響比實際銷售日期更大。從長條圖可以看出這一點：

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/zh-MO/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

目前讓我們只聚焦於一種南瓜品種「派餡類型」，看看日期會如何影響價格：

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-MO/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

如果現在計算 `Price` 與 `DayOfYear` 之間的相關性，使用 `corr` 函式，結果會類似 `-0.27` ——這表示訓練預測模型是有意義的。

> 訓練線性回歸模型之前，必須確保資料乾淨。線性回歸不適用於含有缺失值的資料，因此最好刪除所有空白儲存格：

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

另一種做法是以相應欄位的平均值填補空白值。

## 簡單線性回歸

[![適合初學者的機器學習——使用 Scikit-learn 進行線性回歸與多項式回歸](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 按一下上方的圖片，觀看線性回歸與多項式回歸的簡短影片概覽。

要訓練線性回歸模型，我們會使用 **Scikit-learn** 程式庫。

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

我們先將輸入值 (特徵) 和預期輸出 (標籤) 分別放入不同的 numpy 陣列：

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 請注意，我們必須先對輸入資料執行 `reshape` ，才能讓線性回歸套件正確理解資料。線性回歸要求輸入為二維陣列，其中每一列都對應一個輸入特徵向量。在我們的情況下，由於只有一個輸入，因此需要形狀為 N&times;× 1 的陣列，其中 N 是資料集的大小。

接着，我們需要將資料分成訓練集和測試集，以便在訓練後驗證模型：

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

最後，只需兩行程式碼便可訓練線性回歸模型。我們會定義 `LinearRegression` 物件，並使用 `fit` 方法將其套用至資料：

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

該 `LinearRegression` 物件在 `fit`之後會包含迴歸的所有係數，並可使用 `.coef_` 屬性存取。在我們的例子中，只有一個係數，數值應約為 `-0.017`。這表示價格似乎會隨時間稍微下跌，但幅度不大，每日約下跌 2 仙。我們亦可以使用 `lin_reg.intercept_` ，存取迴歸線與 Y 軸的交點；其數值約為 `21` ，這表示年初時的價格。

要了解模型的準確度，我們可以使用測試資料集預測價格，然後量度預測值與預期值有多接近。這可以使用均方根誤差 (RMSE) 指標計算，即所有預期值與預測值之間差值平方的平均值，再取平方根。

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

我們的誤差似乎約為 2 點，即 ~17%。表現不太理想。另一個衡量模型質素的指標是 <strong>決定係數</strong>, ，可以如下取得：

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
如果值為 0，表示模型沒有考慮輸入資料，而是採用 <em>最差的線性預測器</em>, ，即結果的平均值。值為 1 則表示我們可以完美預測所有預期輸出。在我們的例子中，係數約為 0.06，相當低。

我們亦可以將測試資料與迴歸線一同繪圖，更清楚地了解迴歸在我們這個例子中的運作方式：

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/zh-MO/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 多項式迴歸

多項式迴歸是另一種線性迴歸。有時變數之間存在線性關係——南瓜體積愈大，價格愈高——但有時這些關係並不能以平面或直線表示。 

✅ 以下是 [更多例子](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 這些資料可以使用多項式迴歸分析

再看看日期與價格之間的關係。這個散佈圖是否一定應該用直線分析？價格難道不會波動嗎？在這種情況下，你可以嘗試多項式迴歸。

✅ 多項式是由一個或多個變數及係數組成的數學表示式

多項式迴歸會建立一條曲線，以更貼合非線性資料。在我們的例子中，如果在輸入資料中加入平方 `DayOfYear` 變數，我們應該就能以拋物線貼合資料，而拋物線會在年內某個位置達到最低點。

Scikit-learn 提供實用的 [pipeline API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) ，可將不同的資料處理步驟組合起來。 **pipeline** 是一串由 <strong>估算器</strong>. 組成的流程。在我們的例子中，我們會建立一個流程，先為模型加入多項式特徵，然後訓練迴歸模型：

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

使用 `PolynomialFeatures(2)` 表示我們會加入輸入資料中所有二次多項式。在我們的例子中，這只會加入 `DayOfYear`<sup>2</sup>；但如果有兩個輸入變數 X 和 Y，則會加入 X<sup>2</sup>、XY 和 Y<sup>2</sup>。如有需要，我們亦可以使用更高次數的多項式。

使用 Pipeline 的方式與原本的 `LinearRegression` 物件相同，即我們可以 `fit` 該流程，然後使用 `predict` 取得預測結果：

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

要繪製平滑的近似曲線，我們會使用 `np.linspace` 建立均勻分佈的輸入值範圍，而不是直接以沒有排序的測試資料繪圖 (（否則會產生鋸齒狀曲線）):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

以下是顯示測試資料及近似曲線的圖表：

<img alt="Polynomial regression" src="../../../../translated_images/zh-MO/poly-results.ee587348f0f1f60b.webp" width="50%" />

使用多項式迴歸後，RMSE 可以稍微降低，決定係數亦可以稍微提高，但改善並不顯著。我們需要考慮其他特徵!

> 你可以看到，南瓜的最低價格大約出現在萬聖節前後。你認為原因是甚麼？ 

🎃 恭喜你，你剛剛建立了一個可以協助預測烘焙南瓜價格的模型。你大概可以對所有南瓜種類重複相同步驟，但這樣會很麻煩。現在讓我們學習如何在模型中考慮南瓜種類!

## 類別特徵

理想情況下，我們希望能使用同一個模型預測不同南瓜種類的價格。不過， `Variety` 欄位與 `Month`等欄位有些不同，因為它包含非數值。這類欄位稱為 <strong>類別型</strong>.

[![初學者機器學習——使用線性迴歸預測類別特徵](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 點擊上方圖片，觀看使用類別特徵的簡短影片介紹。

以下可以看到平均價格如何因種類而異：

<img alt="Average price by variety" src="../../../../translated_images/zh-MO/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

要考慮種類，首先需要將其轉換為數值形式，亦即進行 <strong>編碼</strong> 。我們可以用幾種方法處理：

* 簡單的 <strong>數值編碼</strong> 會建立一個包含不同種類的表格，然後以該種類在表格中的索引取代種類名稱。這並不是線性迴歸的最佳做法，因為線性迴歸會使用索引的實際數值，乘以某個係數後加到結果中。在我們的例子中，索引數字與價格之間明顯是非線性關係，即使我們確保索引按某種方式排序亦然。
* <strong>獨熱編碼</strong> 會將 `Variety` 欄位替換為 4 個不同的欄位，每個種類各佔一欄。每欄會在相應資料列屬於指定種類時填入 `1` ，否則填入 `0` 。這表示線性迴歸會有四個係數，每個南瓜種類各有一個，用來表示該種類的「起始價格」 (更準確地說，是「額外價格」) 。

以下程式碼示範如何對種類進行獨熱編碼：

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 編號 | 童話 | 迷你 | 混合古老品種 | 烘焙型
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

若要使用獨熱編碼後的種類作為輸入來訓練線性迴歸，只需正確初始化 `X` 並 `y` 處理資料：

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

其餘程式碼與上文用來訓練線性迴歸的程式碼相同。如果你試着執行，會發現均方誤差大致相同，但決定係數高出許多 (~77%)。要進一步提高預測準確度，我們可以考慮更多類別特徵，以及數值特徵，例如 `Month` 或 `DayOfYear`。若要取得一個包含所有特徵的大型陣列，可以使用 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

這裏我們亦會考慮 `City` 和 `Package` 種類，所得的 RMSE 為 2.84 (10.5%)，決定係數為 0.94!

## 綜合運用

要建立最佳模型，我們可以將上例中的 (獨熱編碼類別資料與數值資料) 結合多項式迴歸使用。以下是完整程式碼，方便你參考：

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

這樣應可得到最佳結果：決定係數接近 97%，RMSE=2.23 (~預測誤差為 8%).

| 模型 | RMSE | 決定係數 |
|-------|-----|---------------|
| `DayOfYear` 線性 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 多項式 | 2.73 (17.0%) | 0.08 |
| `Variety` 線性 | 5.24 (19.7%) | 0.77 |
| 所有特徵線性迴歸 | 2.84 (10.5%) | 0.94 |
| 所有特徵多項式迴歸 | 2.23 (8.25%) | 0.97 |

🏆 做得好! 你在一節課中建立了四個迴歸模型，並將模型質素提升至 97%。在迴歸的最後一節中，你會學習邏輯迴歸，以判斷類別。 

---
## 🚀挑戰

在這本筆記本中測試幾個不同的變數，看看相關性與模型準確度有何關係。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 複習及自學

本課學習了線性迴歸。迴歸還有其他重要類型。請閱讀逐步迴歸、Ridge、Lasso 和 Elasticnet 技術。想深入學習的話，可以參考這個很好的課程： [史丹福統計學習課程](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 作業 

[建立模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->