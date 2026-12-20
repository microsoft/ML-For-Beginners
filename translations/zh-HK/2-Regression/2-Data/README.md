# 使用 Scikit-learn 建立迴歸模型：準備及視覺化資料

![資料視覺化資訊圖表](../../../../translated_images/zh-HK/data-visualization.54e56dded7c1a804.webp)

資訊圖表由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [本課堂亦提供 R 版本！!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## 簡介

現在你已準備好所需工具，可以開始使用 Scikit-learn 建立機器學習模型，亦可以開始向資料提出問題。處理資料及套用機器學習方案時，了解如何提出正確問題非常重要，這樣才能充分發掘資料集的潛力。

本課堂會教你：

- 如何準備資料以建立模型。
- 如何使用 Matplotlib 視覺化資料。
- 如何使用 Seaborn 進行更豐富的資料視覺化。

## 向資料提出正確問題

你想解答的問題，會決定你採用哪類機器學習演算法。而答案的質素，很大程度上取決於資料的特性。

看看 [資料](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，這些資料是為本課堂提供的。你可以在 VS Code 開啟這個 .csv 檔案。快速瀏覽一下，就會發現當中有空白欄位，亦混合了字串和數值資料。還有一個名為 'Package' 的奇怪欄位，資料值混雜了 'sacks'、'bins' 和其他項目。事實上，這些資料有點凌亂。

[![初學者機器學習 - 如何分析及清理資料集](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 按一下上方圖片，觀看短片了解如何準備本課堂的資料。

事實上，能夠直接用來建立機器學習模型、完全準備妥當的資料集並不常見。本課堂會教你如何使用標準 Python 程式庫準備原始資料集，亦會介紹多種資料視覺化技巧。

## 個案研究：「南瓜市場」

在這個資料夾的根目錄中，你會找到一個 .csv 檔案 `data` 資料夾，檔案名為 [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，當中有 1757 行按城市分類的南瓜市場資料。這些原始資料取自 [特色農產品終端市場標準報告](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) ，由美國農業部發佈。

### 準備資料

這些資料屬於公有領域。你可以從 USDA 網站按城市下載多個獨立檔案。為免檔案數量太多，我們已將所有城市的資料合併到一個試算表中，因此已經 _整理_ 了一部分資料。接下來，讓我們仔細看看這些資料。

### 南瓜資料——初步結論

你從這些資料中留意到甚麼？你已經看到當中混雜了字串、數字、空白欄位和奇怪的值，需要弄清楚它們的意思。

你可以運用迴歸技巧，根據這些資料提出甚麼問題？例如「預測指定月份出售的南瓜價格」。再看看這些資料，你會發現需要作出一些修改，才能建立執行這項工作所需的資料結構。
## 練習——分析南瓜資料

讓我們使用 [Pandas](https://pandas.pydata.org/), (這個名稱代表 `Python Data Analysis`) 一個非常適合整理資料的工具，來分析及準備這些南瓜資料。

### 首先，檢查日期是否缺漏

首先，你需要採取步驟檢查是否有日期缺漏：

1. 將日期轉換為月份格式 (這些是美國日期，因此格式是 `MM/DD/YYYY`).
2. 將月份擷取到新欄位。

在 Visual Studio Code 中開啟 _notebook.ipynb_ 檔案，並將試算表匯入新的 Pandas 資料框。

1. 使用 `head()` 函式查看首五行。

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 你會使用哪個函式查看最後五行？

1. 檢查目前的資料框是否有缺漏資料：

    ```python
    pumpkins.isnull().sum()
    ```

    資料中有缺漏，但對目前要做的工作來說，或許不會造成影響。

1. 要令資料框更易處理，請使用 `loc` 函式，只選取所需欄位。這個函式會從原始資料框擷取一組列 (（作為第一個參數傳入）) 及欄 (（作為第二個參數傳入）)。以下的表達式 `:` 代表「所有列」。

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 其次，計算南瓜的平均價格

想一想如何計算指定月份南瓜的平均價格。你會選取哪些欄位來完成這項工作？提示：你需要 3 個欄位。

解答：計算 `Low Price` 和 `High Price` 欄位的平均值，填入新的 Price 欄，並將 Date 欄轉換成只顯示月份。幸好，根據以上的檢查結果，日期或價格都沒有缺漏資料。

1. 要計算平均值，請加入以下程式碼：

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 你可以使用 `print(month)`.

2. 來列印想檢查的任何資料：

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    列印資料框後，你會看到一個整潔乾淨的資料集，可用來建立新的迴歸模型。

### 不過等等! 這裏有點奇怪

如果你查看 `Package` 欄位，會發現南瓜有很多不同的出售方式。有些以 '1 1/9 蒲式耳' 為單位出售，有些以 '1/2 蒲式耳' 為單位出售；有些按個、按磅出售，亦有些裝在大小不一的大箱中出售。

> 南瓜似乎很難以一致的方法稱重

深入查看原始資料後會發現，凡是 `Unit of Sale` 等於 'EACH' 或 'PER BIN' 的項目，其 `Package` 類型亦會是「每吋」、「每箱」或「每個」。南瓜似乎很難以一致的方法稱重，因此讓我們只選取 `Package` 欄中含有字串 'bushel' 的南瓜來篩選資料。

1. 在檔案頂部的初始 .csv 匯入程式碼下方加入篩選條件：

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    現在列印資料，就會看到只剩下約 415 行以蒲式耳為單位出售南瓜的資料。

### 不過等等! 還有一件事要做

你有沒有留意到每一列的蒲式耳數量都不同？你需要將價格標準化，讓價格以每蒲式耳計算，因此要透過一些運算統一價格。

1. 在建立 new_pumpkins 資料框的程式碼區塊後加入以下幾行：

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ 根據 [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)的資料，蒲式耳的重量視乎農產品種類而定，因為它是容量單位。「例如，一蒲式耳番茄應重 56 磅……葉菜佔用較多空間但重量較輕，因此一蒲式耳菠菜只有 20 磅。」情況相當複雜! 我們不用費心將蒲式耳換算成磅，改為按蒲式耳計價即可。不過，這番對南瓜蒲式耳的研究，正好說明了解資料特性有多重要!

現在，你可以根據蒲式耳的計量單位分析每單位價格。再列印一次資料，就會看到價格已標準化。

✅ 你有沒有留意到，以半蒲式耳出售的南瓜價格非常高？你知道原因嗎？提示：小南瓜比大南瓜貴得多，可能是因為一蒲式耳可以裝入更多小南瓜，而一個大而中空的派用南瓜會佔去不少空間。

## 視覺化策略

資料科學家的工作之一，是展示所處理資料的質素和特性。為此，他們經常會製作有趣的視覺化圖像、繪圖、圖形和圖表，呈現資料的不同面向。透過這種方式，他們可以直觀地展示平時難以發現的關係和差異。

[![初學者機器學習 - 如何使用 Matplotlib 視覺化資料](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 按一下上方圖片，觀看短片了解如何將本課堂的資料視覺化。

視覺化亦有助於判斷哪種機器學習技巧最適合這些資料。例如，若散佈圖上的點似乎沿直線排列，表示這些資料很適合用來進行線性迴歸。

其中一個適用於 Jupyter Notebook 的資料視覺化程式庫是 [Matplotlib](https://matplotlib.org/) (你在上一課亦見過這個程式庫).

> 你可以透過 [這些教學](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 進一步熟習使用 Matplotlib

試著建立一些基本圖表，展示你剛建立的新資料框。基本折線圖會呈現甚麼？

1. 在檔案頂部的 Pandas 匯入程式碼下方匯入 Matplotlib：

    ```python
    import matplotlib.pyplot as plt
    ```

1. 重新執行整個 Notebook 以更新內容。
1. 在 Notebook 底部新增一個儲存格，將資料繪製成方框圖：

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![顯示價格與月份關係的散佈圖](../../../../translated_images/zh-HK/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 讓圖表更有用

要讓圖表呈現有用的資料，通常需要先將資料分組。試著建立一個圖表，讓 y 軸顯示月份，而資料則呈現分佈情況。

1. 新增一個儲存格來建立分組長條圖：

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![顯示價格與月份關係的長條圖](../../../../translated_images/zh-HK/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 練習——試用 Seaborn

Matplotlib 功能強大，但要製作精美的圖表，可能需要編寫大量程式碼。 [Seaborn](https://seaborn.pydata.org/) 是建立於 _之上_ 的程式庫，專為統計資料視覺化而設計。它可直接處理 Pandas 資料框、套用美觀的預設樣式，並讓你用少得多的程式碼建立資訊豐富的圖表。由於 Seaborn 會傳回 Matplotlib 物件，你仍然可以使用已掌握的 Matplotlib 技巧進一步調整結果。

> 如果你尚未安裝 Seaborn，請使用以下指令安裝： `pip install seaborn`.

1. 在 Notebook 頂部其他匯入程式碼下方匯入 Seaborn。慣例上會將它匯入為 `sns`:

    ```python
    import seaborn as sns
    ```

### 使用散佈圖呈現關係

建立模型之前，探索資料的一大部分工作是尋找變數之間的 _關係_ 。 [散佈圖](https://en.wikipedia.org/wiki/Scatter_plot) 是其中一種最佳工具：如果圖上的點似乎沿直線排列，兩個變數可能有相關性，這是線性迴歸模型可能奏效的好跡象。

1. 再次建立之前的價格與月份散佈圖，這次使用 Seaborn 的 [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (關係圖)，直接處理資料框中的欄位：

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 散佈圖](../../../../translated_images/zh-HK/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. 傳入 `kind="line"`即可改用折線圖。Seaborn 甚至會繪製陰影帶，顯示線條周圍的信賴區間：

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 折線圖](../../../../translated_images/zh-HK/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 用長條圖顯示分佈

之前你曾手動將資料分組，並用 Matplotlib 建立長條圖。Seaborn 的 [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (分類圖) 可以代你進行分組和彙總。預設情況下， `kind="bar"` 會顯示每個類別的平均值，並以黑線標示信賴區間。

1. 建立每月平均價格的長條圖：

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![顯示每月價格分佈的 Seaborn 長條圖](../../../../translated_images/zh-HK/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 用熱圖顯示相關性

散佈圖一次比較兩個變數。當你有多個數值欄時， [熱圖](https://en.wikipedia.org/wiki/Heat_map) 可讓你檢視 _每一_ 對欄之間關係的強度。這是選擇要輸入模型的特徵前，找出彼此相關性最高的特徵的常用方法 (而分類中也會用同類圖表來顯示混淆矩陣).

1. 用 Pandas 建立相關矩陣，再用 Seaborn 的 [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)繪製。 `annot=True` 選項會在每個儲存格中顯示相關值：

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![顯示數值欄之間相關性的 Seaborn 熱圖](../../../../translated_images/zh-HK/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib 還是 Seaborn？

這兩個程式庫都值得認識：

- **Matplotlib** 讓你精細控制圖表的每個元素，也是幾乎所有其他 Python 繪圖程式庫所建基於的基礎。
- **Seaborn** 提供更高階的函式和美觀的統計圖表預設樣式，可直接配合資料框使用，而且通常更適合快速進行探索性資料分析。

常見的工作流程是先用 Seaborn 快速探索資料，然後在需要自訂細節時再使用 Matplotlib。

---

## 🚀挑戰

探索 Matplotlib 和 Seaborn 提供的不同視覺化類型。哪些類型最適合迴歸問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 複習及自主學習

看看資料視覺化的多種方法。列出各種可用的程式庫，並記下哪些最適合不同類型的任務，例如 2D 視覺化與 3D 視覺化。你有甚麼發現？

## 作業

[探索視覺化](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->