# 分類簡介

在這四節課中，你將探索經典機器學習的一個核心重點—— _分類_. 我們會以一個涵蓋亞洲及印度各種精彩菜系的資料集，逐步示範如何使用不同的分類演算法。希望你看了會食指大動！!

![只需一小撮!](../../../../translated_images/zh-MO/pinch.1b035ec9ba7e0d40.webp)

> 在這幾節課中，一起欣賞泛亞洲菜系! 圖片作者： [Jen Looper](https://twitter.com/jenlooper)

分類是一種 [監督式學習](https://wikipedia.org/wiki/Supervised_learning) 方法，與迴歸技術有很多共同之處。如果說機器學習就是利用資料集預測數值或事物名稱，那麼分類一般可分為兩類： _二元分類_ 和 _多類別分類_.

[![分類簡介](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 按一下上方圖片觀看影片：MIT 的 John Guttag 介紹分類

請記住：

- <strong>線性迴歸</strong> 協助你預測變數之間的關係，並準確預測新的資料點相對於該直線的位置。例如，你可以預測 _南瓜在九月和十二月的價格_, 會是多少。
- <strong>邏輯迴歸</strong> 協助你找出「二元類別」：在這個價格範圍內， _這個南瓜是橙色還是非橙色_?

分類會運用不同的演算法，以其他方式判斷資料點的標籤或類別。讓我們使用這個菜系資料集，看看能否透過觀察一組食材，判斷其菜系來源。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [本課提供 R 版本!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### 簡介

分類是機器學習研究人員和資料科學家的核心工作之一。從對二元值進行基本分類 (「這封電郵是垃圾郵件還是正常郵件？」)到使用電腦視覺進行複雜的圖像分類和分割，能夠將資料分類並據此提出問題總是很有用。

更科學地說，分類方法會建立一個預測模型，讓你能夠將輸入變數與輸出變數之間的關係對應起來。

![二元分類與多類別分類](../../../../translated_images/zh-MO/binary-multiclass.b56d0c86c81105a6.webp)

> 分類演算法要處理的二元與多類別問題。資訊圖由 [Jen Looper](https://twitter.com/jenlooper)

在開始清理、視覺化資料，並為機器學習任務作準備之前，先了解一下機器學習可以如何用來分類資料。

源自 [統計學](https://wikipedia.org/wiki/Statistical_classification)，經典機器學習中的分類會使用特徵，例如 `smoker`, `weight`，以及 `age` 來判斷 _患上 X 疾病的可能性_. 分類是一種監督式學習技術，與你之前進行的迴歸練習相似；你的資料會附有標籤，而機器學習演算法會利用這些標籤來分類並預測資料集的類別 (或「特徵」) ，並將它們歸入某個群組或結果。

✅ 花點時間想像一個關於菜系的資料集。多類別模型可以回答甚麼問題？二元模型又可以回答甚麼問題？如果你想判斷某種菜系是否可能使用葫蘆巴，會怎樣做？如果收到一袋裝滿八角、洋薊、椰菜花和辣根的食材，你想看看能否做出一道典型的印度菜，又會怎樣做？

[![瘋狂神秘食材籃](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 按一下上方圖片觀看影片。《Chopped》節目的整個概念就是「神秘食材籃」：廚師必須用隨機挑選的食材做出一道菜。要是有機器學習模型幫忙，肯定會!

## 你好，「分類器」

我們想向這個菜系資料集提出的問題，其實是一個 <strong>多類別問題</strong>, 因為我們有多個可能的國家菜系可供分類。給定一批食材，資料會屬於這些類別中的哪一類？

Scikit-learn 提供多種不同的演算法來分類資料，適用於不同類型的問題。在接下來兩節課中，你會認識其中幾種演算法。

## 練習——清理及平衡資料

開始這個專案之前，首先要清理資料，並了解如何 <strong>平衡</strong> 資料。請從此資料夾根目錄中的空白 _notebook.ipynb_ 檔案開始。

首先要安裝的是 [imblearn](https://imbalanced-learn.org/stable/)。這是 Scikit-learn 的套件，可讓你更妥善地平衡資料 (稍後你會進一步了解這項工作).

1. 如要安裝 `imblearn`，請執行 `pip install`，如下所示：

    ```python
    pip install imblearn
    ```

1. 匯入所需套件，以匯入及視覺化資料；另外也匯入 `SMOTE` 自 `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    現在已準備好在下一步讀取並匯入資料。

1. 下一步是匯入資料：

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   使用 `read_csv()` 會讀取 CSV 檔案的內容 _cusines.csv_ 並將其放入變數 `df`.

1. 查看資料的形狀：

    ```python
    df.head()
    ```

   前五列如下：

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. 呼叫以下項目以取得資料資訊 `info()`:

    ```python
    df.info()
    ```

    輸出結果如下：

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## 練習——了解菜系資料

現在開始變得更有趣了。讓我們看看各菜系的資料分佈 

1. 呼叫以下項目，將資料繪製成長條圖 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![菜系資料分佈](../../../../translated_images/zh-MO/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 查看每種菜系有多少資料，並將結果列印出來：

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

    輸出結果如下：

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## 探索食材

現在你可以深入了解資料，看看各菜系的典型食材是甚麼。你應清理那些會混淆不同菜系的重複資料，讓我們了解一下這個問題。

1. 建立一個 `create_ingredient()` Python 函式來建立食材資料框。這個函式會先刪除一個沒有幫助的欄位，再按食材數量排序：

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   現在可以使用這個函式，了解各菜系中最常見的十大食材。

1. 呼叫 `create_ingredient()` 並呼叫以下項目繪製圖表 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![泰國菜](../../../../translated_images/zh-MO/thai.0269dbab2e78bd38.webp)

1. 日本菜資料也進行相同操作：

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![日本菜](../../../../translated_images/zh-MO/japanese.30260486f2a05c46.webp)

1. 接着查看中國菜食材：

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![中國菜](../../../../translated_images/zh-MO/chinese.e62cafa5309f111a.webp)

1. 繪製印度菜食材圖表：

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![印度菜](../../../../translated_images/zh-MO/indian.2c4292002af1a1f9.webp)

1. 最後，繪製韓國菜食材圖表：

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![韓國菜](../../../../translated_images/zh-MO/korean.4a4f0274f3d9805a.webp)

1. 現在，呼叫以下項目，刪除那些容易混淆不同菜系的常見食材 `drop()`: 

   人人都喜歡米飯、蒜和薑!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## 平衡資料集

現在你已清理好資料，請使用 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) ——「合成少數類別過度取樣技術」——來平衡資料。

這只是示範：我們會儲存清理後的原始資料，而不是這些合成樣本。在接下來的課程中，請先分割資料，並只對訓練集套用 SMOTE。在分割資料前重新取樣會造成訓練樣本與測試樣本之間的資訊洩漏，並可能令評估分數虛高。測試集只應包含原始樣本，並維持其自然的類別分佈。進行交叉驗證時，請使用 `imblearn` 管道，讓 SMOTE 只在每個訓練折中執行。

1. 呼叫 `fit_resample()`，這種策略會透過插值產生新樣本。

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    平衡資料有助你在分類時取得更好的結果。想想二元分類：如果大部分資料都屬於同一類別，機器學習模型就會更常預測該類別，單純因為它的資料較多。平衡資料可以處理偏斜的資料，並協助消除這種不平衡。 

1. 現在可以查看每種食材的標籤數量：

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    輸出結果如下：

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

    資料乾淨整齊、類別平衡，而且非常美味! 

1. 最後一步是合併原始標籤和清理後的特徵，並保留未平衡的資料供日後課程使用：

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. 你可以使用以下項目再查看一次資料 `cleaned_df.head()` 以及 `cleaned_df.info()`。儲存一份資料副本，供日後課程使用：

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    這份全新的 CSV 現已存放在資料根目錄中。

---

## 🚀挑戰

本課程包含多個有趣的資料集。探索一下 `data` 資料夾，看看當中是否有適合二元或多類別分類的資料集？你會對這個資料集提出甚麼問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 複習與自學

探索 SMOTE 的 API。它最適合用於哪些情境？它能解決甚麼問題？

## 作業 

[探索分類方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->