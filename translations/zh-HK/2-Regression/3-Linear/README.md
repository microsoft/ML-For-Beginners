# 使用 Scikit-learn 建立迴歸模型：四種迴歸方法

## 初學者須知

當我們想預測 <strong>數值</strong> (例如樓價、氣溫或銷售額).
它透過找出一條最能代表輸入特徵與輸出之間關係的直線來運作。

本課會先集中了解概念，然後再探索更進階的迴歸技巧。
![線性迴歸與多項式迴歸資訊圖表](../../../../translated_images/zh-HK/linear-polynomial.5523c7cb6576ccab.webp)
> 資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)
## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [本課亦有 R 版本!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### 簡介 

到目前為止，你已使用從南瓜定價資料集收集的範例資料，探索迴歸的概念；我們會在整課中使用這個資料集。你亦已使用 Matplotlib 將資料視覺化。

現在你已準備好深入了解機器學習中的迴歸。視覺化能讓你理解資料，而機器學習的真正威力來自 _訓練模型_. 模型會以歷史資料進行訓練，自動掌握資料之間的相依關係，並讓你預測模型未曾見過的新資料的結果。

本課會進一步介紹兩種迴歸： _基本線性迴歸_ 和 _多項式迴歸_, 並講解這些技巧背後的一些數學原理。這些模型可讓我們根據不同的輸入資料預測南瓜價格。 

[![機器學習初學者——了解線性迴歸](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 按一下上方圖片，觀看線性迴歸的簡短影片概覽。

> 在整個課程中，我們假設你只具備基本數學知識，並致力讓來自其他範疇的學生也能輕鬆學習；請留意註解、🧮 數學提示、圖表及其他有助理解的學習工具。

### 先備知識

你現在應該已熟悉我們正在檢視的南瓜資料結構。資料已預先載入並清理好，存放在本課的 _notebook.ipynb_ 檔案中。檔案內的資料框會以蒲式耳為單位顯示南瓜價格。請確保你能在 Visual Studio Code 的核心中執行這些筆記本。

### 準備

提醒一下，你載入這些資料是為了向它們提出問題。 

- 甚麼時候買南瓜最好？ 
- 一箱迷你南瓜的價格大概是多少？
- 應該買半蒲式耳籃裝，還是買 1 1/9 蒲式耳箱？
讓我們繼續深入探索這些資料。

在上一課中，你建立了一個 Pandas 資料框，並填入部分原始資料集的內容，同時將價格標準化為每蒲式耳計算。不過，這樣只能取得約 400 個資料點，而且只涵蓋秋季月份。 

看看本課附帶筆記本中預先載入的資料。資料已預先載入，亦繪製了初步散佈圖來顯示月份資料。或許我們可以進一步清理資料，以更深入了解資料的特性。

## 線性迴歸線

正如你在第 1 課學到，線性迴歸練習的目標是繪製一條線，以便：

- <strong>顯示變數之間的關係</strong>. 顯示變數之間的關係
- <strong>作出預測</strong>. 準確預測新的資料點相對於該線的位置。 
 
一般而言， <strong>最小二乘迴歸</strong> 會繪製這類直線。「最小二乘」一詞指的是盡量減少模型總誤差的過程。對於每個資料點，我們會量度它與迴歸線之間的垂直距離， (稱為殘差，) 即實際資料點與迴歸線之間的距離。  

我們將這些距離平方，主要有兩個原因：  

1. **重視大小而非方向:** 我們希望將 -5 的誤差和 +5 的誤差視為相同。平方會令所有數值變成正數。  

2. **加重離群值的影響:** 平方會令較大的誤差權重更高，迫使直線靠近較遠的資料點。  

接着，我們會將所有平方值相加。目標是找出一條特定直線，令總和達到最小值，亦即 (可能的最小值)——因此稱為「最小二乘」。  

> **🧮 數學講解** 
> 
> 這條線稱為 _最佳擬合線_ 可用 [一條方程式](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` 是「解釋變數」。 `Y` 是「應變數」。直線的斜率是 `b` 而 `a` 是 y 截距，即 `Y` 在……時的值 `X = 0`. 
>
>![計算斜率](../../../../translated_images/zh-HK/slope.f3c9d5910ddbfcf9.webp)
>
> 首先，計算斜率 `b`。資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)
>
> 換言之，回到南瓜資料原本的問題：「按月份預測每蒲式耳南瓜的價格」， `X` 代表價格，而 `Y` 則代表銷售月份。 
>
>![完成方程式](../../../../translated_images/zh-HK/calculation.a209813050a1ddb1.webp)
>
> 計算 Y 的值。如果你付出的價格約為 $4，那一定是四月! 資訊圖表由 [Jen Looper 製作](https://twitter.com/jenlooper)
>
> 計算這條線的數學方法必須反映直線的斜率，而斜率亦取決於截距，即 `Y` 在……時所在的位置 `X = 0`.
>
> 你可以在以下網站查看這些數值的計算方法： [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) 。亦可瀏覽 [這個最小二乘計算器](https://www.mathsisfun.com/data/least-squares-calculator.html) 看看數值如何影響這條線。

## 相關性

另一個需要了解的術語是 <strong>相關係數</strong> 即指定 X 和 Y 變數之間的相關係數。你可以透過散佈圖快速將這個係數視覺化。資料點沿着整齊直線分佈的圖表代表高度相關；資料點在 X 和 Y 之間四散分佈的圖表則代表相關性較低。

良好的線性迴歸模型應該具有較高的 (接近 1 而非 0) 使用最小二乘迴歸方法和迴歸線計算的相關係數。

✅ 執行本課附帶的筆記本，查看月份與價格的散佈圖。根據你對散佈圖的觀察，南瓜銷售的月份與價格似乎高度相關還是低度相關？如果採用更細緻的度量，而不是 `Month`，例如 <em>一年中的日數</em> (即自年初起計的日數)?

在以下程式碼中，我們會假設已清理資料，並取得一個名為 `new_pumpkins`的資料框，類似以下內容：

編號 | 月份 | 一年中的日數 | 品種 | 城市 | 包裝 | 最低價格 | 最高價格 | 價格
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> 清理資料的程式碼可在 [`notebook.ipynb`](notebook.ipynb)找到。我們採用了與上一課相同的清理步驟，並使用以下運算式計算 `DayOfYear` 欄： 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

現在你已了解線性迴歸背後的數學原理，讓我們建立迴歸模型，看看能否預測哪種南瓜包裝的價格最划算。為節日南瓜園購買南瓜的人，可能會想了解這些資訊，以便為南瓜園選購最合適的包裝。

## 探索相關性

[![機器學習初學者——探索相關性：線性迴歸的關鍵](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 按一下上方圖片，觀看相關性的簡短影片概覽。

你可能已在上一課看到，不同月份的平均價格如下：

<img alt="Average price by month" src="../../../../translated_images/zh-HK/barchart.a833ea9194346d76.webp" width="50%"/>

這表示資料之間可能存在某種相關性，我們可以嘗試訓練線性迴歸模型，預測 `Month` 與 `Price`之間，或 `DayOfYear` 與 `Price`之間的關係。以下散佈圖顯示後者的關係：

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-HK/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

讓我們使用 `corr` 函數

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

看看是否存在相關性：相關性似乎相當低；使用 `Month` 計算為 -0.15，使用 `DayOfYear`則為 -0.17。不過，可能還有另一種重要關係。不同南瓜品種的價格似乎各自形成不同群組。為確認這個假設，讓我們用不同顏色繪製各個南瓜類別。透過向 `ax` 參數傳入 `scatter` 繪圖函數，我們就能在同一張圖上繪製所有點：

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-HK/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

我們的研究顯示，品種對整體價格的影響比實際銷售日期更大。從長條圖可以看出這一點：

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/zh-HK/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

現在先只看一種南瓜品種——「派用南瓜」，看看日期對價格有甚麼影響：

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/zh-HK/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

如果現在計算 `Price` 與 `DayOfYear` 之間的相關性，並使用 `corr` 函數，就會得到類似 `-0.27` 的結果——這表示值得訓練預測模型。

> 訓練線性迴歸模型前，必須確保資料乾淨。線性迴歸無法妥善處理缺失值，因此最好移除所有空白儲存格：

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

另一種做法是以相應欄的平均值填補空白值。

## 簡單線性迴歸

[![機器學習初學者——使用 Scikit-learn 進行線性與多項式迴歸](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 按一下上方圖片，觀看線性與多項式迴歸的簡短影片概覽。

要訓練線性迴歸模型，我們會使用 **Scikit-learn** 程式庫。

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

我們首先將輸入值 (特徵) 和預期輸出 (標籤) 分別放入不同的 numpy 陣列：

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> 請注意，我們必須對輸入資料執行 `reshape` ，線性迴歸套件才能正確理解資料。線性迴歸要求輸入為二維陣列，陣列的每一列都對應一個輸入特徵向量。在我們的例子中，由於只有一個輸入，因此需要形狀為 N&times;× 1 的陣列，其中 N 是資料集的大小。

接着，我們需要將資料分成訓練集和測試集，以便在訓練後驗證模型：

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

最後，只需兩行程式碼即可訓練線性迴歸模型。我們先定義 `LinearRegression` 物件，再使用 `fit` 方法將它套用到資料上：

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

該 `LinearRegression` 物件在 `fit`後包含迴歸的所有係數，可使用 `.coef_` 屬性存取。在我們的例子中，只有一個係數，應該約為 `-0.017`。這表示價格似乎會隨時間稍微下跌，但幅度不大，每日約兩仙。我們亦可以使用 `lin_reg.intercept_` 來存取迴歸線與 Y 軸的交點，數值約為 `21` ，表示年初的價格。

要了解模型有多準確，我們可以在測試資料集上預測價格，然後量度預測結果與預期值有多接近。這可以使用均方根誤差 (RMSE) 指標計算，即預期值與預測值之間所有平方差的平均值再開平方根。

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

我們的誤差似乎約為 2 點，即 ~17%。表現不太好。另一個模型品質指標是 <strong>決定係數</strong>, 可按以下方式取得：

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
如果數值為 0，表示模型沒有考慮輸入資料，而是採用 <em>最差的線性預測器</em>, 即結果的平均值。數值為 1 則表示我們可以完美預測所有預期輸出。在我們的例子中，係數約為 0.06，相當低。

我們亦可以將測試資料與迴歸線一同繪製，從而更清楚了解迴歸在我們這個例子中的運作方式：

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/zh-HK/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## 多項式迴歸

多項式迴歸是另一種線性迴歸。變數之間有時會呈線性關係——南瓜的體積越大，價格越高——但有時這些關係無法用平面或直線表示。 

✅ 以下是 [更多例子](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) 這些資料可以使用多項式迴歸

再看看日期與價格之間的關係。這個散佈圖是否必然要用直線分析？價格不能有波動嗎？在這種情況下，你可以嘗試多項式迴歸。

✅ 多項式是由一個或多個變數及係數組成的數學表達式

多項式迴歸會建立一條曲線，以更貼合非線性資料。在我們的例子中，如果在輸入資料中加入一個平方 `DayOfYear` 變數，我們應該就能以拋物線貼合資料，而拋物線會在年內某個時間點達到最低點。

Scikit-learn 提供實用的 [管線 API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) 來結合不同的資料處理步驟。 <strong>管線</strong> 是由多個 <strong>估算器</strong>. 串連而成。在我們的例子中，我們會建立一條管線，先為模型加入多項式特徵，然後訓練迴歸模型：

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

使用 `PolynomialFeatures(2)` 代表我們會納入輸入資料中所有二次多項式。在我們的例子中，這只會包括 `DayOfYear`<sup>2</sup>；但若有兩個輸入變數 X 和 Y，就會加入 X<sup>2</sup>、XY 和 Y<sup>2</sup>。如有需要，我們亦可以使用更高次的多項式。

管線的用法與原本的 `LinearRegression` 物件相同，即我們可以 `fit` 管線，然後使用 `predict` 取得預測結果：

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

要繪製平滑的近似曲線，我們會使用 `np.linspace` 建立一組均勻分佈的輸入值，而不是直接以無序的測試資料繪圖 (，否則會產生鋸齒狀的線):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

以下圖表顯示測試資料和近似曲線：

<img alt="Polynomial regression" src="../../../../translated_images/zh-HK/poly-results.ee587348f0f1f60b.webp" width="50%" />

使用多項式迴歸可以令 RMSE 稍低、決定係數稍高，但改善並不顯著。我們需要考慮其他特徵!

> 你可以看到，南瓜的最低價格大約在萬聖節前後出現。你可以如何解釋這一點？ 

🎃 恭喜！你剛建立了一個可以協助預測派餡南瓜價格的模型。你大概可以為所有南瓜品種重複相同步驟，但這樣做會很繁瑣。現在讓我們學習如何在模型中考慮南瓜品種!

## 類別特徵

理想情況下，我們希望能用同一個模型預測不同南瓜品種的價格。不過， `Variety` 欄與 `Month`等欄位有點不同，因為當中包含非數值。這類欄位稱為 <strong>類別</strong>.

[![初學者機器學習——使用線性迴歸預測類別特徵](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 點擊上方圖片，觀看使用類別特徵的簡短影片介紹。

以下圖表顯示平均價格如何因品種而異：

<img alt="Average price by variety" src="../../../../translated_images/zh-HK/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

要考慮品種，我們首先需要將其轉換成數值形式，即進行 <strong>編碼</strong> 。有幾種方法可以做到：

* 簡單的 <strong>數值編碼</strong> 會建立一個列出不同品種的表格，然後以表格中的索引取代品種名稱。這並不適合線性迴歸，因為線性迴歸會採用索引的實際數值，乘以某個係數後加到結果中。在我們的例子中，索引數字與價格之間明顯不是線性關係，即使我們確保索引按某種特定方式排序，情況亦一樣。
* <strong>獨熱編碼</strong> 會將 `Variety` 欄轉換成 4 個不同的欄，每個品種各佔一欄。若相應的資料列屬於某個品種，該欄會填入 `1` ；否則則填入 `0` 。這表示線性迴歸中會有四個係數，每個南瓜品種各有一個，負責設定該品種的「起始價格」 (或者更準確地說，是「額外價格」) 。以下程式碼展示如何對品種進行獨熱編碼：

以下程式碼展示如何對品種進行獨熱編碼：

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 編號 | 童話 | 迷你 | 混合傳家品種 | 派餡型
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

要使用獨熱編碼後的品種作為輸入來訓練線性迴歸，我們只需正確初始化 `X` 及 `y` 資料：

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

其餘程式碼與上文用來訓練線性迴歸的程式碼相同。試着執行後，你會看到均方誤差大致相同，但決定係數高得多 (~77%)。要令預測更準確，我們可以考慮更多類別特徵，以及數值特徵，例如 `Month` 或 `DayOfYear`。要將特徵合併成一個大型陣列，我們可以使用 `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

這裏亦會考慮 `City` 及 `Package` 類型，所得 RMSE 為 2.84 (10.5%)，決定係數為 0.94!

## 整合所有部分

要建立最佳模型，我們可以將以下項目結合使用： (獨熱編碼的類別資料 + 數值資料) 再配合上例中的多項式迴歸。以下是完整程式碼，方便你使用：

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

這樣應可讓我們取得近 97% 的最佳決定係數，以及 RMSE=2.23 (~8% 預測誤差).

| 模型 | RMSE | 決定係數 |
|-------|-----|---------------|
| `DayOfYear` 線性 | 2.77 (17.2%) | 0.07 |
| `DayOfYear` 多項式 | 2.73 (17.0%) | 0.08 |
| `Variety` 線性 | 5.24 (19.7%) | 0.77 |
| 所有特徵線性 | 2.84 (10.5%) | 0.94 |
| 所有特徵多項式 | 2.23 (8.25%) | 0.97 |

🏆 做得好! 你在一節課內建立了四個迴歸模型，並將模型品質提升至 97%。在迴歸單元的最後一節，你會學習邏輯迴歸，以判斷類別。 

---
## 🚀 挑戰

在這個筆記本中測試幾個不同的變數，看看相關性如何對應模型準確度。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## 複習與自學

本課學習了線性迴歸。迴歸還有其他重要類型。請閱讀逐步迴歸、嶺迴歸、Lasso 及 Elasticnet 技術。若想深入學習，一個不錯的課程是 [史丹福統計學習課程](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## 作業 

[建立模型](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->