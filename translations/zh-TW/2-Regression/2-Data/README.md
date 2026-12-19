# 使用 Scikit-learn 建立迴歸模型：準備並視覺化資料

![資料視覺化資訊圖表](../../../../translated_images/zh-TW/data-visualization.54e56dded7c1a804.webp)

資訊圖表製作： [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [本課程也提供 R 版本！!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## 簡介

現在，你已準備好開始使用 Scikit-learn 建置機器學習模型所需的工具，可以開始對資料提出問題了。在處理資料並套用機器學習解決方案時，了解如何提出正確的問題，以充分發揮資料集的潛力，是非常重要的。

在本課程中，你將學到：

- 如何為建置模型準備資料。
- 如何使用 Matplotlib 視覺化資料。
- 如何使用 Seaborn 製作更具表現力的資料視覺化。

## 向資料提出正確的問題

你需要解答的問題，將決定你會使用哪一種機器學習演算法。而你所得到的答案品質，也很大程度取決於資料的性質。

請看看本課程提供的 [資料](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) 。你可以在 VS Code 中開啟這個 .csv 檔案。快速瀏覽一下就會發現，裡面有空白值，也混雜著字串和數值資料。還有一個名為「Package」的奇怪欄位，其中的資料混雜了「sacks」、「bins」和其他值。事實上，這份資料有點雜亂。

[![機器學習入門 - 如何分析及清理資料集](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 點擊上方圖片，觀看一段簡短影片，了解如何準備本課程的資料。

事實上，能直接拿來建立機器學習模型、完全無須處理的資料集並不常見。在本課程中，你將學習如何使用標準 Python 程式庫準備原始資料集，也會學到各種資料視覺化技巧。

## 案例研究：「南瓜市場」

在這個資料夾的根目錄中，你會找到一個 .csv 檔案，名稱為 `data` 名為 [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，其中包含 1757 筆南瓜市場資料，依城市分類。這些原始資料擷取自美國農業部發布的 [特用作物終端市場標準報告](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) 。

### 準備資料

這些資料屬於公有領域。你可以從 USDA 網站依城市下載多個個別檔案。為了避免產生太多個別檔案，我們已將所有城市的資料合併到一份試算表中，因此我們已經先 _整理_ 過這些資料。接下來，讓我們仔細看看這些資料。

### 南瓜資料－初步結論

你從這些資料中注意到什麼？你已經看到其中混雜著字串、數字、空白值和一些需要釐清的奇怪值。

你可以使用迴歸技術，從這些資料提出什麼問題？例如：「預測某個月份出售的南瓜價格」。再次查看資料後，你會發現需要進行一些變更，才能建立完成這項任務所需的資料結構。
## 練習－分析南瓜資料

讓我們使用 [Pandas](https://pandas.pydata.org/), (這個名稱代表 `Python Data Analysis`) 這個非常適合整理資料的工具，來分析並準備這些南瓜資料。

### 首先，檢查日期是否缺漏

首先，你需要採取步驟來檢查是否有日期缺漏：

1. 將日期轉換為月份格式 (這些是美國日期，因此格式為 `MM/DD/YYYY`).
2. 將月份擷取到新的欄位。

在 Visual Studio Code 中開啟 _notebook.ipynb_ 檔案，並將試算表匯入新的 Pandas dataframe。

1. 使用 `head()` 函式檢視前五列。

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 你會使用哪個函式來檢視最後五列？

1. 檢查目前的 dataframe 是否有缺漏資料：

    ```python
    pumpkins.isnull().sum()
    ```

    資料確實有缺漏，不過這或許不會影響目前的任務。

1. 為了讓 dataframe 更容易處理，請使用 `loc` 函式從原始 dataframe 中擷取一組列 (作為第一個參數傳入) 以及欄 (作為第二個參數傳入)。以下的運算式 `:` 代表「所有列」。

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 其次，計算南瓜的平均價格

想一想，要如何計算某個月份南瓜的平均價格。這項任務要選取哪些欄位？提示：你需要 3 個欄位。

解法：計算 `Low Price` 和 `High Price` 欄位的平均值，填入新的 Price 欄位，並將 Date 欄位轉換為只顯示月份。幸好，根據上述檢查結果，日期或價格都沒有缺漏資料。

1. 若要計算平均值，請加入以下程式碼：

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 你可以使用 `print(month)`.

2. 列印任何想檢查的資料

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    列印 dataframe 後，你會看到一份乾淨整齊的資料集，可以用來建立新的迴歸模型。

### 等等! 這裡有些奇怪

如果你查看 `Package` 欄位，會發現南瓜以許多不同的方式販售。有些以「1 1/9 bushel」為單位，有些以「1/2 bushel」為單位；有些按顆販售，有些按磅販售，還有些裝在寬度不一的大箱子裡。

> 南瓜似乎很難用一致的方式秤重

深入查看原始資料後會發現，有趣的是，凡是 `Unit of Sale` 等於「EACH」或「PER BIN」的項目，也會有「per inch」、「per bin」或「each」這些 `Package` 類型。南瓜似乎很難用一致的方式秤重，因此我們來篩選資料，只保留其 `Package` 欄位中含有字串「bushel」的南瓜。

1. 在檔案頂端、初始 .csv 匯入程式碼下方加入篩選條件：

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    現在列印資料，你會看到只剩下約 415 列以 bushel 為單位販售的南瓜資料。

### 等等! 還有一件事要做

你是否注意到每列的 bushel 數量都不同？你需要將價格標準化，讓價格以每 bushel 為單位表示，因此請進行一些計算來統一價格。

1. 在建立 new_pumpkins dataframe 的程式碼區塊後方加入以下幾行：

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ 根據 [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)的說法，bushel 的重量會依農產品種類而異，因為它是以體積計量。「例如，一 bushel 番茄理應重 56 磅……葉菜類佔的空間較大、重量較輕，因此一 bushel 菠菜只有 20 磅。」這一切相當複雜! 我們不必費心將 bushel 換算成磅，而是直接以每 bushel 計價。不過，這番對南瓜 bushel 的研究，正好說明了了解資料性質有多麼重要!

現在，你可以根據 bushel 的計量單位分析單位價格。再列印一次資料，就會看到資料已標準化。

✅ 你是否注意到，以半個 bushel 為單位販售的南瓜價格非常高？你知道原因嗎？提示：小南瓜比大南瓜貴得多；一個又大又中空的派用南瓜會浪費不少空間，因此每個 bushel 能裝進更多小南瓜。

## 視覺化策略

資料科學家的工作之一，是展現所處理資料的品質與特性。為此，他們經常製作有趣的視覺化圖表，例如繪圖、圖形和圖表，呈現資料的不同面向。如此一來，他們便能以視覺方式呈現關係與資料缺口，這些往往難以透過其他方式發現。

[![機器學習入門 - 如何使用 Matplotlib 視覺化資料](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 點擊上方圖片，觀看一段簡短影片，了解如何視覺化本課程的資料。

視覺化也有助於判斷最適合資料的機器學習技術。例如，若散佈圖中的點看起來沿著一條線分布，就表示這些資料很適合用於線性迴歸。

有一個適用於 Jupyter 筆記本的資料視覺化程式庫，名為 [Matplotlib](https://matplotlib.org/) (你在上一課也看過它).

> 透過 [這些教學課程](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 更深入練習資料視覺化

試著建立一些基本圖表，呈現你剛建立的新 dataframe。基本的折線圖會顯示什麼？

1. 在檔案頂端、Pandas 匯入程式碼下方匯入 Matplotlib：

    ```python
    import matplotlib.pyplot as plt
    ```

1. 重新執行整本筆記本以更新內容。
1. 在筆記本底部新增一個儲存格，將資料繪製成箱形圖：

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![顯示價格與月份關係的散佈圖](../../../../translated_images/zh-TW/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 讓圖表更實用

若要讓圖表呈現有用的資料，通常需要先以某種方式將資料分組。試著建立一張 y 軸顯示月份、資料則呈現分布情形的圖表。

1. 新增一個儲存格來建立分組長條圖：

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![顯示價格與月份關係的長條圖](../../../../translated_images/zh-TW/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 練習－使用 Seaborn

Matplotlib 功能強大，但要用它製作精緻圖表，可能需要撰寫不少程式碼。 [Seaborn](https://seaborn.pydata.org/) 是一個建構於 _之上_ 的程式庫，專為統計資料視覺化而設計。它可以直接處理 Pandas dataframe、套用美觀的預設樣式，並讓你用少得多的程式碼建立資訊豐富的圖表。由於 Seaborn 會回傳 Matplotlib 物件，你仍然可以運用已熟悉的 Matplotlib 功能，微調結果。

> 如果尚未安裝 Seaborn，請使用 `pip install seaborn`.

1. 安裝它。在筆記本頂端、其他匯入項目下方匯入 Seaborn。慣例上會將它匯入為 `sns`:

    ```python
    import seaborn as sns
    ```

### 使用散佈圖呈現關係

建置模型之前，探索資料的一大重點是尋找變數之間的 _關係_ 。 [散佈圖](https://en.wikipedia.org/wiki/Scatter_plot) 是最適合的工具之一：如果資料點看起來沿著一條線分布，這兩個變數可能具有相關性，這表示線性迴歸模型可能適用。

1. 這次使用 Seaborn 的 [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (關係圖)，重新繪製先前的價格與月份散佈圖。這個函式可以直接使用 dataframe 欄位：

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 散佈圖](../../../../translated_images/zh-TW/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. 傳入 `kind="line"`即可改用折線圖。Seaborn 甚至會繪製陰影帶，顯示折線周圍的信賴區間：

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 折線圖](../../../../translated_images/zh-TW/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 長條圖呈現分布

先前你曾手動將資料分組，並使用 Matplotlib 建立長條圖。Seaborn 的 [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (類別圖) 可以替你完成分組和彙總。預設情況下， `kind="bar"` 會顯示各類別的平均值，並以黑線表示信賴區間。

1. 建立長條圖，顯示每個月的平均價格：

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn 長條圖，顯示每個月的價格分布](../../../../translated_images/zh-TW/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 熱圖呈現相關性

散佈圖一次比較兩個變數。當你有多個數值欄位時， [熱圖](https://en.wikipedia.org/wiki/Heat_map) 可以讓你檢視 _每個_ 欄位配對之間的關係強度。這是選擇要輸入模型的欄位前，常用來找出相關性最高特徵的方法 (而分類中也會使用相同類型的圖表來呈現混淆矩陣).

1. 使用 Pandas 建立相關係數矩陣，再用 Seaborn 的 [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)。此 `annot=True` 選項會在每個儲存格中顯示相關係數：

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn 熱圖，顯示數值欄位之間的相關性](../../../../translated_images/zh-TW/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib 還是 Seaborn？

這兩個函式庫都值得認識：

- **Matplotlib** 讓你能細緻控制圖表的每個元素，也是幾乎所有其他 Python 繪圖函式庫的基礎。
- **Seaborn** 提供更高階的函式和美觀的統計圖表預設樣式，可直接搭配資料框使用，而且通常能更快完成探索性資料分析。

常見的工作流程是先使用 Seaborn 快速探索資料，再在需要自訂細節時改用 Matplotlib。

---

## 🚀挑戰

探索 Matplotlib 和 Seaborn 提供的各種視覺化類型。哪些類型最適合迴歸問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 複習與自學

看看資料視覺化的各種方式。列出可用的各種函式庫，並註明哪些最適合特定類型的任務，例如 2D 視覺化與 3D 視覺化。你有什麼發現？

## 作業

[探索視覺化](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->