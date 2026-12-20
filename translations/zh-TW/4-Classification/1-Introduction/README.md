# 分類簡介

在這四堂課中，你將探索經典機器學習的一個核心主題—— _分類_. 我們將使用一份涵蓋亞洲與印度各種精彩料理的資料集，逐步示範如何運用不同的分類演算法。希望你已經餓了!

![只要一小撮!](../../../../translated_images/zh-TW/pinch.1b035ec9ba7e0d40.webp)

> 在這幾堂課中，一起讚頌泛亞洲料理! 圖片來源： [Jen Looper](https://twitter.com/jenlooper)

分類是一種 [監督式學習](https://wikipedia.org/wiki/Supervised_learning) ，與迴歸技術有許多相似之處。如果機器學習的目標是透過資料集來預測數值或事物名稱，那麼分類通常可分為兩類： _二元分類_ 和 _多類別分類_.

[![分類簡介](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 點選上方圖片觀看影片：MIT 的 John Guttag 介紹分類

請記住：

- <strong>線性迴歸</strong> 能協助你預測變數之間的關係，並準確預測新的資料點相對於該直線的位置。因此，例如，你可以預測 _南瓜在九月和十二月的價格_, 會是多少。
- <strong>邏輯斯迴歸</strong> 能協助你找出「二元類別」：在這個價格下， _這顆南瓜是橘色還是非橘色_?

分類會運用不同的演算法，找出判定資料點標籤或類別的其他方法。讓我們使用這份料理資料，看看能否透過觀察一組食材，判斷它的來源料理類別。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [本課程也提供 R 版本！!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### 簡介

分類是機器學習研究人員與資料科學家的核心工作之一。從簡單的二元值分類，例如 (「這封電子郵件是垃圾郵件嗎？」)，到運用電腦視覺進行複雜的影像分類與分割，能夠將資料分類並據此提出問題，總是很有用。

更科學地說，分類方法會建立一個預測模型，讓你能夠建立輸入變數與輸出變數之間的關係。

![二元分類與多類別分類](../../../../translated_images/zh-TW/binary-multiclass.b56d0c86c81105a6.webp)

> 分類演算法要處理的二元與多類別問題。資訊圖表由 [Jen Looper](https://twitter.com/jenlooper)

在開始清理、視覺化資料，並為機器學習任務做好準備之前，先來了解機器學習如何運用不同方式為資料分類。

源自 [統計學](https://wikipedia.org/wiki/Statistical_classification)，使用經典機器學習進行分類時會運用特徵，例如 `smoker`, `weight`，以及 `age` 來判定 _罹患 X 疾病的可能性_. 這是一種監督式學習技術，與你先前進行的迴歸練習相似。你的資料已經有標籤，而機器學習演算法會運用這些標籤來分類並預測資料集的類別 (或「特徵」) ，並將它們指派到某個群組或結果。

✅ 花點時間想像一份料理資料集。多類別模型可以回答什麼問題？二元模型又能回答什麼問題？如果你想判斷某種料理是否可能使用葫蘆巴呢？如果你想知道，給你一袋裝滿八角、朝鮮薊、花椰菜和辣根的食材時，能不能做出一道典型的印度料理呢？

[![瘋狂神祕食材籃](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 點選上方圖片觀看影片。《Chopped》節目的核心概念就是「神祕食材籃」：廚師必須用隨機挑選的食材做出一道料理。想必機器學習模型會很有幫助!

## 哈囉，分類器

我們想從這份料理資料集中探討的問題，其實是個 <strong>多類別問題</strong>, 因為我們有多種可能的國家料理類別可供選擇。給定一批食材，資料會符合這些類別中的哪一種？

Scikit-learn 提供多種不同演算法，可依照你想解決的問題來為資料分類。在接下來的兩堂課中，你將認識其中幾種演算法。

## 練習－清理並平衡資料

開始這個專案前，首先要清理資料，並了解如何 <strong>平衡</strong> 資料。請從這個資料夾根目錄中的空白 _notebook.ipynb_ 檔案開始。

首先要安裝的是 [imblearn](https://imbalanced-learn.org/stable/)。這是 Scikit-learn 的套件，可協助你更妥善地平衡資料 (稍後你會進一步了解這項任務).

1. 若要安裝 `imblearn`，請執行 `pip install`，如下所示：

    ```python
    pip install imblearn
    ```

1. 匯入所需套件，以便匯入並視覺化資料；另外也匯入 `SMOTE` 自 `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    現在已準備好，接下來可以讀取並匯入資料。

1. 接下來要匯入資料：

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   使用 `read_csv()` 會讀取 csv 檔案的內容 _cusines.csv_ 並將內容放入變數 `df`.

1. 檢查資料的形狀：

    ```python
    df.head()
    ```

   前五列如下所示：

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. 呼叫以下函式來取得這份資料的資訊 `info()`:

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

## 練習－認識料理資料

現在開始進入比較有趣的部分。讓我們看看各種料理的資料分布 

1. 呼叫以下函式，將資料繪製成長條圖 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![料理資料分布](../../../../translated_images/zh-TW/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 找出每種料理有多少筆資料並列印出來：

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

現在你可以深入檢視資料，了解各種料理常用哪些食材。你應該清除那些容易造成料理類別混淆的重複資料，讓我們來了解這個問題。

1. 建立一個函式 `create_ingredient()` ，在 Python 中建立食材資料框。這個函式會先刪除一個沒有幫助的欄位，再依照食材出現次數排序：

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   現在可以使用這個函式，了解各種料理中最常見的前十種食材。

1. 呼叫 `create_ingredient()` 並呼叫以下函式繪製圖表 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![泰國料理](../../../../translated_images/zh-TW/thai.0269dbab2e78bd38.webp)

1. 對日本料理資料也做同樣的處理：

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![日本料理](../../../../translated_images/zh-TW/japanese.30260486f2a05c46.webp)

1. 接著處理中國料理食材：

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![中國料理](../../../../translated_images/zh-TW/chinese.e62cafa5309f111a.webp)

1. 繪製印度料理食材圖表：

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![印度料理](../../../../translated_images/zh-TW/indian.2c4292002af1a1f9.webp)

1. 最後，繪製韓國料理食材圖表：

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![韓國料理](../../../../translated_images/zh-TW/korean.4a4f0274f3d9805a.webp)

1. 現在，呼叫以下函式，移除最常見、容易造成不同料理類別混淆的食材 `drop()`: 

   人人都愛米飯、大蒜和薑!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## 平衡資料集

現在資料已經清理完畢，請使用 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) －「合成少數類別過度取樣技術」－來平衡資料。

這只是示範：我們會儲存清理過的原始資料，而不是這些合成樣本。在接下來的課程中，請先切分資料，再只對訓練集套用 SMOTE。在切分前重新取樣會讓訓練樣本與測試樣本之間發生資訊洩漏，並可能使評估分數偏高。測試集應只包含原始樣本，並維持其自然的類別分布。若要進行交叉驗證，請使用 `imblearn` 管線，讓 SMOTE 只在每個訓練摺疊中執行。

1. 呼叫 `fit_resample()`，這個策略會透過插值產生新樣本。

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    平衡資料能讓分類結果更理想。想想二元分類的情況：如果大部分資料都屬於同一個類別，機器學習模型就會更常預測該類別，因為這類資料比較多。平衡資料可以處理資料偏斜，並協助消除這種不平衡。 

1. 現在可以檢查每種食材的標籤數量：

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

    資料清理得很好，也已平衡，而且看起來非常美味! 

1. 最後一步是合併原始標籤與清理後的特徵，並保留未平衡的資料供後續課程使用：

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. 你可以使用以下函式再檢視一次資料 `cleaned_df.head()` 以及 `cleaned_df.info()`。儲存一份資料副本，供後續課程使用：

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    這份全新的 CSV 現在可以在 data 資料夾根目錄中找到。

---

## 🚀挑戰

本課程包含幾份有趣的資料集。請瀏覽 `data` 資料夾，看看其中是否有適合二元或多類別分類的資料集？你會針對這份資料集提出什麼問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 複習與自學

探索 SMOTE 的 API。它最適合用於哪些情境？能解決哪些問題？

## 作業 

[探索分類方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->