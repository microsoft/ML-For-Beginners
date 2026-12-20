# 使用 Scikit-learn 建立迴歸模型：準備及視覺化資料

![資料視覺化資訊圖](../../../../translated_images/zh-MO/data-visualization.54e56dded7c1a804.webp)

資訊圖由 [Dasani Madipalli 製作](https://twitter.com/dasani_decoded)

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [本課程亦有 R 語言版本!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## 簡介

現在，你已準備好所需工具，可以開始使用 Scikit-learn 建立機器學習模型，並開始向資料提出問題。在處理資料及套用機器學習方案時，了解如何提出正確問題，以充分發揮資料集的潛力，十分重要。

在本課程中，你將學會：

- 如何準備資料以建立模型。
- 如何使用 Matplotlib 進行資料視覺化。
- 如何使用 Seaborn 進行更豐富的資料視覺化。

## 向資料提出正確的問題

你需要解答的問題，會決定你採用哪類機器學習演算法。而答案的質素，很大程度取決於資料的特性。

請看看這份 [資料](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，它是本課程提供的。你可以在 VS Code 中開啟這個 .csv 檔案。快速瀏覽一下便會發現，當中有空白欄位，也混有字串和數值資料。另外，還有一個名為「Package」的奇怪欄位，資料混雜了「sacks」、「bins」及其他值。事實上，這份資料有點混亂。

[![機器學習初學者 - 如何分析及清理資料集](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 按一下上方圖片，觀看短片，了解如何準備本課程的資料。

事實上，能夠直接用來建立機器學習模型的資料集並不常見。在本課程中，你將學會如何使用標準 Python 程式庫準備原始資料集，也會學習多種資料視覺化技巧。

## 個案研究：「南瓜市場」

在這個資料夾的根目錄中，你會找到一個 .csv 檔案 `data` ，檔名為 [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ，當中有 1757 行南瓜市場資料，按城市分組。這些原始資料取自美國農業部發佈的 [特色農產品批發市場標準報告](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) 。

### 準備資料

這些資料屬於公有領域。你可以從美國農業部網站按城市下載多個獨立檔案。為免檔案數量過多，我們已將所有城市的資料合併到一個試算表中，因此我們已經 _整理_ 了一部分資料。接下來，讓我們仔細看看這些資料。

### 南瓜資料：初步結論

你從這些資料中注意到甚麼？你已經看到當中混有字串、數字、空白欄位和奇怪的值，需要弄清楚它們的意思。

你可以運用迴歸技巧，從這些資料中提出甚麼問題？例如：「預測某月份出售的南瓜價格」。再次查看資料後，你會發現需要作出一些修改，才能建立符合這項任務所需的資料結構。
## 練習：分析南瓜資料

讓我們使用 [Pandas](https://pandas.pydata.org/), (這個名稱代表 `Python Data Analysis`) 這是一個非常實用的工具，可用來整理資料、分析和準備這些南瓜資料。

### 首先，檢查日期是否缺漏

首先，你需要採取一些步驟，檢查是否有日期缺漏：

1. 將日期轉換為月份格式 (這些是美式日期，因此格式為 `MM/DD/YYYY`).
2. 將月份擷取到新欄位。

開啟 _notebook.ipynb_ 檔案，並在 Visual Studio Code 中將試算表匯入新的 Pandas 資料框。

1. 使用 `head()` 函數查看首五行。

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ 你會使用甚麼函數查看最後五行？

1. 檢查目前的資料框中是否有缺漏資料：

    ```python
    pumpkins.isnull().sum()
    ```

    有一些缺漏資料，但對目前的任務來說，或許並無大礙。

1. 為了讓資料框更易處理，請使用 `loc` 函數，從原始資料框中擷取一組列 (作為第一個參數傳入) ，並將欄 (作為第二個參數傳入)。以下的運算式 `:` 表示「所有列」。

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### 其次，計算南瓜的平均價格

想想怎樣計算某個月份南瓜的平均價格。你會選取哪些欄位來完成這項任務？提示：你需要 3 個欄位。

解答：取 `Low Price` 和 `High Price` 欄位的平均值，以填入新的 Price 欄位，並將 Date 欄位轉換為只顯示月份。幸好，根據上述檢查，日期或價格都沒有缺漏資料。

1. 要計算平均值，請加入以下程式碼：

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ 你可以使用 `print(month)`.

2. 隨意列印任何想檢查的資料：

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    列印資料框後，你會看到一份乾淨整齊的資料集，可用來建立新的迴歸模型。

### 等等! 這裡有些地方不太對勁

如果你查看 `Package` 欄位，會發現南瓜以多種不同的規格出售。有些以「1 1/9 蒲式耳」為計量單位，有些以「1/2 蒲式耳」為計量單位；有些按個出售，有些按磅出售，還有些裝在大小不一的大箱子裡。

> 南瓜似乎很難以一致的方式秤重

深入查看原始資料後，你會發現任何 `Unit of Sale` 等於「EACH」或「PER BIN」的項目，其 `Package` 類型亦會是每英寸、每箱或「每個」。南瓜似乎很難以一致的方式秤重，因此我們只選取其 `Package` 欄位中含有字串「bushel」的南瓜來篩選資料。

1. 在檔案開頭的 .csv 匯入程式碼下方加入篩選條件：

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    現在列印資料，你會看到只剩下約 415 行以蒲式耳計量的南瓜資料。

### 等等! 還有一件事要做

你有留意到每列的蒲式耳數量都不同嗎？你需要將價格標準化，以蒲式耳為單位顯示價格，因此要進行一些計算來統一計量方式。

1. 在建立 new_pumpkins 資料框的程式碼區塊後加入以下幾行：

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ 根據 [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)的資料，蒲式耳的重量取決於農產品種類，因為蒲式耳是容量單位。「例如，一蒲式耳番茄理應重 56 磅……葉菜類佔用空間較大但重量較輕，因此一蒲式耳菠菜只有 20 磅。」情況相當複雜! 我們不必費心把蒲式耳換算成磅，改為按蒲式耳計價即可。不過，研究南瓜的蒲式耳計量方式，正好說明了了解資料特性有多重要!

現在，你可以根據蒲式耳計量方式分析每單位價格。再次列印資料，就會看到資料已標準化。

✅ 你有留意到按半蒲式耳出售的南瓜價格很貴嗎？你能想出原因嗎？提示：小南瓜比大南瓜貴得多，可能是因為每蒲式耳能裝進更多小南瓜，而一個大而中空的派用南瓜會佔去不少空間。

## 視覺化策略

資料科學家的工作之一，是展示所處理資料的質素和特性。為此，他們經常製作各種有趣的視覺化圖像、繪圖、圖表和圖形，以呈現資料的不同面向。這樣便能以視覺方式展示各種關係和差異，揭示原本難以發現的資訊。

[![機器學習初學者 - 如何使用 Matplotlib 視覺化資料](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 按一下上方圖片，觀看短片，了解如何將本課程的資料視覺化。

視覺化亦有助判斷哪種機器學習技巧最適合這些資料。例如，散點圖若呈現沿直線分佈的趨勢，便表示這些資料適合用於線性迴歸。

有一個很適合在 Jupyter notebook 中使用的資料視覺化程式庫，名為 [Matplotlib](https://matplotlib.org/) (你在上一課也見過它).

> 透過 [這些教學課程](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## 進一步學習資料視覺化

嘗試繪製一些基本圖表，展示你剛建立的新資料框。基本折線圖會顯示甚麼？

1. 在檔案頂部的 Pandas 匯入程式碼下方匯入 Matplotlib：

    ```python
    import matplotlib.pyplot as plt
    ```

1. 重新執行整個 notebook 以更新內容。
1. 在 notebook 底部新增一個儲存格，將資料繪製成箱形圖：

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![顯示價格與月份關係的散點圖](../../../../translated_images/zh-MO/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### 讓圖表更有用

要讓圖表顯示有用的資料，通常需要先將資料分組。試試建立一幅圖表，讓 y 軸顯示月份，並以資料呈現其分佈情況。

1. 新增一個儲存格以建立分組長條圖：

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![顯示價格與月份關係的長條圖](../../../../translated_images/zh-MO/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## 練習：試用 Seaborn

Matplotlib 功能強大，但要製作精美的圖表，可能需要編寫不少程式碼。 [Seaborn](https://seaborn.pydata.org/) 是一個建基於 _Matplotlib_ 之上的程式庫，專為統計資料視覺化而設。它可以直接處理 Pandas 資料框、套用美觀的預設樣式，並讓你用少得多的程式碼製作資訊豐富的圖表。由於 Seaborn 會傳回 Matplotlib 物件，你仍然可以運用已掌握的 Matplotlib 技巧，進一步調整結果。

> 如果你尚未安裝 Seaborn，請使用 `pip install seaborn`.

1. 在 notebook 頂部、其他匯入項目下方匯入 Seaborn。慣例上會將它匯入為 `sns`:

    ```python
    import seaborn as sns
    ```

### 以散點圖呈現關係

建立模型前探索資料的重要一環，是尋找變數之間的 _關係_ 。 [散點圖](https://en.wikipedia.org/wiki/Scatter_plot) 是最適合用來觀察關係的工具之一：如果各點看起來沿直線分佈，兩個變數可能互有關聯，這表示線性迴歸模型或許適用。

1. 這次使用 Seaborn 的 [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (關係圖)，重現之前的價格與月份散點圖。這種圖可以直接使用資料框中的欄位：

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 散點圖](../../../../translated_images/zh-MO/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. 傳入 `kind="line"`即可改用折線圖。Seaborn 甚至會在折線周圍繪出陰影帶，顯示信賴區間：

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![顯示價格與月份關係的 Seaborn 折線圖](../../../../translated_images/zh-MO/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### 用長條圖展示分佈

之前，你曾手動將資料分組，使用 Matplotlib 製作長條圖。Seaborn 的 [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (類別圖) 可以替你完成分組和彙總。預設情況下， `kind="bar"` 會顯示每個類別的平均值，並以黑線標示信賴區間。

1. 製作一張按月份顯示平均價格的長條圖：

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn 長條圖，按月份顯示價格分佈](../../../../translated_images/zh-MO/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### 用熱圖展示相關性

散佈圖一次比較兩個變數。如果有多個數值欄位， [熱圖](https://en.wikipedia.org/wiki/Heat_map) 讓你一次查看 _每一_ 對欄位之間的關係強度。這是常見的做法，可在選擇要輸入模型的特徵前，找出哪些特徵的相關性最高 (而分類中也會用到同類圖表來顯示混淆矩陣).

1. 使用 Pandas 建立相關矩陣，然後用 Seaborn 的 [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html)繪製。 `annot=True` 選項會在每個儲存格中顯示相關係數：

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn 熱圖，顯示數值欄位之間的相關性](../../../../translated_images/zh-MO/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib 還是 Seaborn？

這兩個程式庫都值得認識：

- **Matplotlib** 讓你精細控制圖表的每個元素，也是幾乎所有其他 Python 繪圖程式庫所建基於的基礎。
- **Seaborn** 提供較高層次的函數和美觀的統計圖表預設樣式，可直接配合資料框使用，而且通常能更快完成探索性資料分析。

常見的工作流程是先使用 Seaborn 快速探索資料，再在需要自訂細節時改用 Matplotlib。

---

## 🚀挑戰

探索 Matplotlib 和 Seaborn 提供的不同視覺化類型。哪些類型最適合回歸問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## 複習及自學

看看資料視覺化的多種方式。列出各種可用的程式庫，並記下哪些最適合不同類型的工作，例如 2D 視覺化與 3D 視覺化。你有甚麼發現？

## 作業

[探索視覺化](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->