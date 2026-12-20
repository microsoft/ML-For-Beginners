# Build regression model wit Scikit-learn: prepare and visualize data

![Infographic wey dey show data visualization](../../../../translated_images/pcm/data-visualization.54e56dded7c1a804.webp)

Infographic na work by [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Dis lesson dey available for R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Introduction

Now wey you don set up di tools wey you need to start building machine learning model wit Scikit-learn, you don ready to start ask questions about your data. As you dey work wit data and apply ML solutions, e dey very important make you sabi how to ask di correct question so you fit properly unlock di potential of your dataset.

For dis lesson, you go learn:

- How to prepare your data to build model.
- How to use Matplotlib to visualize data.
- How to use Seaborn to visualize data in a more expressive way.

## Ask your data di correct question

Di question wey you need answer go determine di kind ML algorithms wey you go use. And di quality of di answer wey you get go depend well-well on di kind data wey you get.

Make you look [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) wey dem provide for dis lesson. You fit open dis .csv file for VS Code. If you quickly scan am, you go see say some places dey blank and e mix strings wit numeric data. E still get one strange column wey dem call 'Package', wey get mixed values like 'sacks', 'bins' and other things. In fact, di data no too tidy.

[![ML for beginners - How to Analyze and Clean a Dataset](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Click di image wey dey up to watch short video wey show how to prepare di data for dis lesson.

In fact, e no too common make person give you dataset wey don ready completely to use create ML model straight away. For dis lesson, you go learn how to prepare raw dataset wit standard Python libraries. You go still learn different ways to visualize di data.

## Case study: 'di pumpkin market'

For dis folder, you go find .csv file for di main `data` folder wey dem call [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) wey get 1757 lines of data about di pumpkin market, arranged by city. Dem extract dis raw data from di [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) wey United States Department of Agriculture distribute.

### Prepare data

Dis data dey for public use. You fit download am as plenty separate files, one for each city, from di USDA website. To avoid too many separate files, we join all di city data together into one spreadsheet, so we don already _prepare_ di data small. Next, make we look di data well-well.

### Di pumpkin data - first things we notice

Wetin you notice about dis data? You don already see say e mix strings, numbers, blank spaces and strange values wey you need understand.

Wetin question you fit ask about dis data, using Regression technique? How about "Predict di price of pumpkin wey dem dey sell for one particular month". If you look di data again, you go see say you need change some things to create di data structure wey di task need.
## Exercise - analyze di pumpkin data

Make we use [Pandas](https://pandas.pydata.org/), (di name mean `Python Data Analysis`) tool wey dey very useful to arrange data, analyze am and prepare dis pumpkin data.

### First, check for dates wey dey miss

First, you go need do some things to check whether any dates dey miss:

1. Change di dates to month format (na US dates, so di format na `MM/DD/YYYY`).
2. Take di month put am for new column.

Open di _notebook.ipynb_ file for Visual Studio Code and import di spreadsheet into new Pandas dataframe.

1. Use di `head()` function to see di first five rows.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Which function you go use to see di last five rows?

1. Check whether current dataframe get missing data:

    ```python
    pumpkins.isnull().sum()
    ```

    Some data dey miss, but e fit no affect di task wey we wan do.

1. To make am easier to work wit your dataframe, select only di columns wey you need, using di `loc` function wey dey take some rows from di original dataframe (wey you pass as di first parameter) and columns (wey you pass as di second parameter). Di expression `:` for di example wey follow mean "all rows".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Second, find di average price of pumpkin

Think about how to find di average price of pumpkin for one particular month. Which columns you go choose for dis task? Hint: you go need 3 columns.

Solution: take di average of di `Low Price` and `High Price` columns to fill di new Price column, and change di Date column so e go show only di month. Lucky for us, according to di check wey we do above, no dates or prices dey miss.

1. To calculate di average, add dis code:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ You fit print any data wey you wan check wit `print(month)`.

2. Now, copy di data wey you don convert into new Pandas dataframe:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    If you print your dataframe, you go see clean, tidy dataset wey you fit use build your new regression model.

### But wait! Something no look right here

If you look di `Package` column, pumpkins dey sell in plenty different ways. Dem dey sell some by '1 1/9 bushel', and some by '1/2 bushel', some one pumpkin at a time, some by pound, and some for big boxes wey get different widths.

> E look like say e hard to weigh pumpkins consistently

As you dey check di original data, e interesting say anything wey get `Unit of Sale` equal to 'EACH' or 'PER BIN' still get di `Package` type as per inch, per bin, or 'each'. E look like say e hard to weigh pumpkins consistently, so make we filter dem by choosing only pumpkins wey get di string 'bushel' for dia `Package` column.

1. Add filter for top of di file, under di first .csv import:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    If you print di data now, you go see say you dey get only around 415 rows of data wey get pumpkins wey dem sell by di bushel.

### But wait! One more thing still remain

You notice say di bushel amount dey change from row to row? You need normalize di price so e go show di price per bushel, so do some calculation to make am consistent.

1. Add dis lines after di block wey create di new_pumpkins dataframe:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ According to [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), how much one bushel weigh dey depend on di kind produce, because na measurement by volume. "For example, one bushel of tomatoes suppose weigh 56 pounds... Leaves and greens dey take more space but weigh less, so one bushel of spinach na only 20 pounds." Di matter get plenty complication! Make we no bother convert bushel to pound; instead, make we set di price by bushel. All dis study of bushels of pumpkins show how important e be to understand di kind data wey you get!

Now you fit analyze di price per unit based on di bushel measurement. If you print di data one more time, you go see how dem don make am consistent.

✅ You notice say pumpkins wey dem sell by half-bushel dey cost plenty? You fit figure out why? Hint: small pumpkins cost more than big ones, maybe because plenty more small pumpkins fit enter one bushel, since one big hollow pie pumpkin dey leave plenty unused space.

## Ways to Visualize Data

One part of data scientist work na to show di quality and kind of data wey dem dey work wit. To do dis, dem often create interesting visualizations, or plots, graphs, and charts, to show different parts of di data. Dis way, dem fit show relationships and gaps wey otherwise hard to find.

[![ML for beginners - How to Visualize Data with Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Click di image wey dey up to watch short video wey show how to visualize di data for dis lesson.

Visualizations fit still help you choose di machine learning technique wey go work best for di data. For example, scatterplot wey seem to follow line show say di data fit work well for linear regression exercise.

One data visualization library wey dey work well for Jupyter notebooks na [Matplotlib](https://matplotlib.org/) (wey you don see for di previous lesson too).

> Get more practice wit data visualization for [dis tutorials](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Exercise - try different things wit Matplotlib

Try create some basic plots to show di new dataframe wey you just create. Wetin basic line plot go show?

1. Import Matplotlib for di top of di file, under di Pandas import:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Run di whole notebook again to refresh am.
1. For di bottom of di notebook, add cell to plot di data as box:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Scatterplot wey dey show relationship between price and month](../../../../translated_images/pcm/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Make am useful

To make charts show useful data, most times you need to group di data somehow. Make we try create plot wey y axis show di months and di data show how di data dey spread.

1. Add cell to create grouped bar chart:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Bar chart wey dey show relationship between price and month](../../../../translated_images/pcm/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Exercise - try different things wit Seaborn

Matplotlib get plenty power, but e fit need plenty code to create polished chart. [Seaborn](https://seaborn.pydata.org/) na library wey dem build _on top of_ Matplotlib wey dem design for statistical data visualization. E dey work directly wit Pandas dataframes, use attractive default styles, and allow you create informative plots wit far less code. Because Seaborn dey return Matplotlib objects, you fit still use everything wey you don sabi about Matplotlib to fine-tune di result.

> If you never install Seaborn, install am wit `pip install seaborn`.

1. Import Seaborn for top of di notebook, under di other imports. People usually import am as `sns`:

    ```python
    import seaborn as sns
    ```

### Use scatter plots to show relationships

One big part of exploring data before you build model na to look for _relationships_ between variables. One [scatter plot](https://en.wikipedia.org/wiki/Scatter_plot) na one of di best tools for dis: if di points seem to follow line, di two variables fit dey correlated, and dat one na good sign say linear regression model fit work.

1. Create di price-to-month scatter plot again like before, dis time use Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relational plot), wey dey work directly wit your dataframe columns:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn scatterplot wey dey show relationship between price and month](../../../../translated_images/pcm/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. You fit change am to line plot by passing `kind="line"`. Seaborn even dey draw shaded band wey show di confidence interval around di line:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn line plot wey dey show relationship between price and month](../../../../translated_images/pcm/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Bar chart to show how things dey spread

Before, you group the data by hand to make bar chart with Matplotlib. Seaborn own [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (categorical plot) fit do the grouping and aggregation for you. By default `kind="bar"` e dey show the mean for each category, plus one black line wey show the confidence interval.

1. Make bar chart of average price for each month:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![One Seaborn bar chart wey dey show how price spread for each month](../../../../translated_images/pcm/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Heatmap to show correlation

Scatter plot dey compare two variables at a time. When you get plenty numeric columns, one [heatmap](https://en.wikipedia.org/wiki/Heat_map) go let you see how strong the relationship be between _every_ pair of columns at once. Na common way to spot which features get the strongest correlation before you choose wetin to give model (and dem dey later use the same kind chart to show confusion matrices for classification).

1. Make correlation matrix with Pandas, then draw am with Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). The `annot=True` option dey print the correlation values inside each cell:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![One Seaborn heatmap wey dey show correlation between the numeric columns](../../../../translated_images/pcm/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib or Seaborn?

E good make you sabi both libraries:

- **Matplotlib** dey give you fine control over every part of chart, and e be the foundation wey almost every other Python plotting library build on.
- **Seaborn** get higher-level functions and fine default settings for statistical charts, e dey work directly with dataframes, and e dey often faster for exploratory data analysis.

Common way to work na to use Seaborn first make you explore your data quick, then switch go Matplotlib when you need customize the small details.

---

## 🚀Challenge

Explore the different kinds of visualization wey Matplotlib and Seaborn get. Which kinds dey most suitable for regression problems?

## [Quiz after lecture](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Review and study by yourself

Check the plenty ways to visualize data. Make list of the different libraries wey dey available, and note which ones best for different kinds of tasks, like 2D visualization compared with 3D visualization. Wetin you discover?

## Assignment

[Explore visualization](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->