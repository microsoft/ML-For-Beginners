# Introdushon to classification

For dis lesson dem, you go explore one important part of classic machine learning - _classification_. We go show you how to use different classification algorithms wit one dataset about all di beta cuisines for Asia and India. Hope say you dey hungry!

![just small pinch!](../../../../translated_images/pcm/pinch.1b035ec9ba7e0d40.webp)

> Celebrate pan-Asian cuisines for dis lesson dem! Image by [Jen Looper](https://twitter.com/jenlooper)

Classification na one kind of [supervised learning](https://wikipedia.org/wiki/Supervised_learning) wey get plenty things in common wit regression techniques. If machine learning na to predict values or names for things by using datasets, then classification dey usually fall into two groups: _binary classification_ and _multiclass classification_.

[![Introdushon to classification](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Click di image wey dey above to watch video: John Guttag from MIT dey introduce classification

Remember:

- **Linear regression** help you predict di relationship between variables and make correct predictions about where new datapoint go fall compared to dat line. So, for example, you fit predict _wetin price pumpkin go cost for September compared to December_, for example.
- **Logistic regression** help you find "binary categories": for dis price, _dis pumpkin orange or e no orange_?

Classification dey use different algorithms to find other ways to determine di label or class of one data point. Make we work wit dis cuisine data see if, by looking at one group of ingredients, we fit determine di cuisine wey e come from.

## [Quiz before di lesson](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Dis lesson dey available for R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Introduction

Classification na one of di main things machine learning researchers and data scientists dey do. From simple classification of one binary value ("dis email na spam or e no be spam?"), reach complex image classification and segmentation wey computer vision dey use, e always dey useful to fit sort data into classes and ask am questions.

To explain di process in a more scientific way, your classification method dey create predictive model wey allow you map di relationship between input variables and output variables.

![binary vs. multiclass classification](../../../../translated_images/pcm/binary-multiclass.b56d0c86c81105a6.webp)

> Binary and multiclass problems wey classification algorithms dey handle. Infographic by [Jen Looper](https://twitter.com/jenlooper)

Before we start to clean our data, show am visually, and prepare am for our ML tasks, make we learn small about di different ways wey machine learning fit help classify data.

E come from [statistics](https://wikipedia.org/wiki/Statistical_classification), classification wey dey use classic machine learning dey use features, like `smoker`, `weight`, and `age` to determine _di chance say person go develop X disease_. As supervised learning technique wey be like di regression exercises wey you do earlier, your data get labels and di ML algorithms dey use those labels to classify and predict classes (or 'features') for one dataset and put dem into one group or outcome.

✅ Take small time imagine one dataset about cuisines. Wetin multiclass model fit answer? Wetin binary model fit answer? What if you wan determine whether one cuisine likely dey use fenugreek? What if you wan see whether, if person give you grocery bag full of star anise, artichokes, cauliflower, and horseradish, you fit make typical Indian dish?

[![Crazy mystery baskets](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Click di image wey dey above to watch video. Di whole idea of di show 'Chopped' na di 'mystery basket' wey chefs must use random ingredients make one dish. Surely, ML model for don help!

## Hello 'classifier'

Di question wey we wan ask about dis cuisine dataset na actually **multiclass question**, because we get plenty possible national cuisines to work with. If we get some ingredients, which of all dese classes di data go fit into?

Scikit-learn get different algorithms wey you fit use classify data, depending on di kind of problem wey you wan solve. For di next two lessons, you go learn about some of dese algorithms.

## Exercise - clean and balance your data

Di first task before we start dis project na to clean your data and check how to **balance** am. Start wit di empty _notebook.ipynb_ file wey dey di root of dis folder.

Di first thing to install na [imblearn](https://imbalanced-learn.org/stable/). Dis na Scikit-learn package wey go help you balance di data better (you go learn more about dis task shortly).

1. To install `imblearn`, run `pip install`, like dis:

    ```python
    pip install imblearn
    ```

1. Import di packages wey you need to import your data and show am visually; also import `SMOTE` from `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Now everything don set to read and import di data next.

1. Di next task na to import di data:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Use `read_csv()` go read di content of di csv file _cusines.csv_ and put am inside di variable `df`.

1. Check di shape of di data:

    ```python
    df.head()
    ```

   Di first five rows look like dis:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Get information about dis data by calling `info()`:

    ```python
    df.info()
    ```

    Your output go look like dis:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Exercise - learn about cuisines

Now di work dey become more interesting. Make we find out how di data dey spread across each cuisine 

1. Show di data as bars by calling `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![how di cuisine data dey spread](../../../../translated_images/pcm/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Find out how much data dey for each cuisine and print am:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    di output go look like dis:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Find out about ingredients

Now you fit dig deeper into di data and learn which ingredients dey common for each cuisine. You suppose remove repeated data wey dey cause confusion between cuisines, so make we learn about dis problem.

1. Create one function `create_ingredient()` for Python to create ingredient dataframe. Dis function go start by dropping one column wey no help and sorting ingredients by how many times dem show:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Now you fit use dat function to find out di top ten most popular ingredients for each cuisine.

1. Call `create_ingredient()` and show am by calling `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![thai](../../../../translated_images/pcm/thai.0269dbab2e78bd38.webp)

1. Do di same for di Japanese data:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japanese](../../../../translated_images/pcm/japanese.30260486f2a05c46.webp)

1. Now make we check di Chinese ingredients:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chinese](../../../../translated_images/pcm/chinese.e62cafa5309f111a.webp)

1. Show di Indian ingredients:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indian](../../../../translated_images/pcm/indian.2c4292002af1a1f9.webp)

1. Last, show di Korean ingredients:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![korean](../../../../translated_images/pcm/korean.4a4f0274f3d9805a.webp)

1. Now, drop di ingredients wey dey common pass and dey cause confusion between different cuisines, by calling `drop()`: 

   Everybody like rice, garlic and ginger!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Balance di dataset

Now wey you don clean di data, use [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - "Synthetic Minority Over-sampling Technique" - to balance am.

Na only demonstration be dis: we go save di cleaned original data, no be dese synthetic samples. For di next lessons, split di data first and apply SMOTE only to di training set. If you resample before splitting, information go leak between training and test samples, and e fit make di evaluation scores look higher than dem suppose be. Di test set suppose get only original samples wit their natural class distribution. For cross-validation, use one `imblearn` pipeline so SMOTE go run only inside each training fold.

1. Call `fit_resample()`, dis strategy dey create new samples through interpolation.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    If you balance your data, your results go better when you classify am. Think about binary classification. If most of your data belong to one class, ML model go predict dat class more often, just because more data dey for am. Balancing di data dey correct any uneven distribution and help remove dis imbalance. 

1. Now you fit check how many labels dey for each ingredient:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Your output go look like dis:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Di data don clean well, e don balance, and e dey very delicious! 

1. Di last step na to join di original labels and cleaned features, while keeping di unbalanced data for future lessons:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. You fit look di data one more time by using `cleaned_df.head()` and `cleaned_df.info()`. Save one copy of dis data to use for future lessons:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    You fit find dis fresh CSV for di root data folder now.

---

## 🚀Challenge

Dis curriculum get several interesting datasets. Check di `data` folders and see if any get datasets wey go work for binary or multi-class classification? Wetin you go ask about dis dataset?

## [Quiz after di lesson](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Review & Self Study

Explore SMOTE API. For which kind situations e dey work best? Which problems e dey solve?

## Assignment 

[Explore classification methods](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->