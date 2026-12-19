# 分類簡介

在這四節課中，你將探索傳統機器學習的一個基本重點—— _分類_. 我們會透過一個涵蓋亞洲及印度各種精彩菜式的資料集，逐步示範如何使用不同的分類演算法。希望你已經肚餓了!

![少許調味!](../../../../translated_images/zh-HK/pinch.1b035ec9ba7e0d40.webp)

> 在這些課堂中一同慶祝泛亞洲菜式! 圖片由 [Jen Looper](https://twitter.com/jenlooper)

分類是一種 [監督式學習](https://wikipedia.org/wiki/Supervised_learning) ，與迴歸技術有很多共通之處。如果機器學習是利用資料集來預測數值或事物的名稱，那麼分類一般可分為兩類： _二元分類_ 及 _多類別分類_.

[![分類簡介](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 按一下上方圖片觀看影片：MIT 的 John Guttag 為你介紹分類

請記住：

- <strong>線性迴歸</strong> 幫助你預測變數之間的關係，並準確預測新資料點相對於該直線的位置。因此，你可以預測 _南瓜在九月與十二月的價格會有甚麼差別_, 例如。
- <strong>邏輯斯迴歸</strong> 幫助你找出「二元類別」：在這個價格點， _這個南瓜是橙色還是非橙色？_?

分類會使用不同演算法，從其他角度判定資料點的標籤或類別。讓我們使用這個菜式資料集，看看能否透過觀察一組食材，判斷它源自哪種菜系。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [本課提供 R 版本!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### 簡介

分類是機器學習研究人員和數據科學家的基本工作之一。從簡單的二元值分類 (「這封電郵是垃圾郵件還是不是？」)，到使用電腦視覺進行複雜的圖像分類和分割，能夠將資料分類並提出相關問題總是很有用。

更科學地說，你的分類方法會建立一個預測模型，讓你映射輸入變數與輸出變數之間的關係。

![二元與多類別分類](../../../../translated_images/zh-HK/binary-multiclass.b56d0c86c81105a6.webp)

> 分類演算法需要處理的二元與多類別問題。資訊圖由 [Jen Looper](https://twitter.com/jenlooper)

在開始清理、視覺化及整理資料，以便執行 ML 工作之前，讓我們先了解一下機器學習如何以不同方式用於分類資料。

源自 [統計學](https://wikipedia.org/wiki/Statistical_classification)，傳統機器學習的分類會使用特徵，例如 `smoker`, `weight`，以及 `age` 來判斷 _患上 X 疾病的可能性_. 這是一種監督式學習技術，與你之前進行的迴歸練習相似；你的資料會附有標籤，而 ML 演算法會利用這些標籤來分類及預測資料集的類別 (或「特徵」) ，並將它們歸入某個群組或結果。

✅ 不妨想像一下有關各種菜式的資料集。多類別模型可以回答甚麼問題？二元模型又可以回答甚麼問題？如果你想判斷某種菜式會否使用葫蘆巴，該怎麼辦？如果你收到一袋裝滿八角、雅枝竹、椰菜花和辣根的食材，想知道能否用它們製作一道典型的印度菜，又該怎麼辦？

[![瘋狂神秘食材籃](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 按一下上方圖片觀看影片。《Chopped》節目的整個概念都圍繞着「神秘食材籃」：廚師必須用隨機挑選的食材製作菜式。想必 ML 模型會很有幫助!

## 認識「分類器」

我們想從這個菜式資料集探討的問題，其實是一個 <strong>多類別問題</strong>, 因為我們有多種可能的國家菜系可供分析。給定一批食材，資料會屬於這些類別中的哪一類？

Scikit-learn 提供多種不同的演算法來分類資料，適用於不同類型的問題。在接下來兩節課中，你會認識其中幾種演算法。

## 練習——清理及平衡資料

開始這個專案之前，首要任務是清理資料，並了解如何 <strong>平衡</strong> 資料。先開啟這個資料夾根目錄中的空白 _notebook.ipynb_ 檔案。

首先要安裝的是 [imblearn](https://imbalanced-learn.org/stable/)。這是 Scikit-learn 套件，可讓你更有效地平衡資料 (稍後你會進一步了解這項工作).

1. 要安裝 `imblearn`，請執行 `pip install`，如下所示：

    ```python
    pip install imblearn
    ```

1. 匯入用來匯入及視覺化資料所需的套件，並同時匯入 `SMOTE` 自 `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    現在已準備好匯入資料。

1. 下一項工作是匯入資料：

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   使用 `read_csv()` 會讀取 csv 檔案的內容 _cusines.csv_ 並將內容放入變數 `df`.

1. 檢查資料的形狀：

    ```python
    df.head()
    ```

   首五行如下：

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. 呼叫以下內容以取得這些資料的資訊 `info()`:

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

## 練習——認識菜式資料

現在工作開始變得更有趣。讓我們看看各種菜式的資料分佈 

1. 呼叫以下內容，以長條圖繪製資料 `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![菜式資料分佈](../../../../translated_images/zh-HK/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. 找出各種菜式有多少筆資料，並列印結果：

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

現在你可以深入分析資料，了解各種菜式的典型食材。你應該清除會混淆不同菜系的重複資料，讓我們來了解這個問題。

1. 建立一個函式 `create_ingredient()` 以 Python 建立食材資料框。這個函式會先移除沒有用的欄位，再按出現次數整理食材：

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   現在你可以使用該函式，了解各種菜式中最常見的十大食材。

1. 呼叫 `create_ingredient()` 並呼叫以下內容繪製圖表 `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![泰國菜](../../../../translated_images/zh-HK/thai.0269dbab2e78bd38.webp)

1. 對日本菜資料執行相同步驟：

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![日本菜](../../../../translated_images/zh-HK/japanese.30260486f2a05c46.webp)

1. 接着查看中國菜食材：

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![中國菜](../../../../translated_images/zh-HK/chinese.e62cafa5309f111a.webp)

1. 繪製印度菜食材圖表：

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![印度菜](../../../../translated_images/zh-HK/indian.2c4292002af1a1f9.webp)

1. 最後，繪製韓國菜食材圖表：

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![韓國菜](../../../../translated_images/zh-HK/korean.4a4f0274f3d9805a.webp)

1. 現在呼叫以下內容，移除最常見、會混淆不同菜系的食材 `drop()`: 

   人人都喜歡米飯、大蒜和薑!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## 平衡資料集

現在已清理好資料，請使用 [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) ——「合成少數類別過度取樣技術」——來平衡資料。

這只是示範：我們會儲存清理後的原始資料，而非這些合成樣本。在接下來的課堂中，請先分割資料，並只對訓練集套用 SMOTE。在分割資料前重新取樣會令訓練樣本與測試樣本之間的資訊洩漏，並可能令評估分數虛高。測試集應只包含原始樣本，並維持其自然類別分佈。進行交叉驗證時，請使用一個 `imblearn` 管線，讓 SMOTE 只會在每個訓練摺疊內執行。

1. 呼叫 `fit_resample()`，這個策略會透過插值產生新樣本。

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    平衡資料後，分類結果會更理想。試想想二元分類的情況：如果大部分資料屬於同一類別，ML 模型就會更頻繁地預測該類別，單純因為這類資料較多。平衡資料有助消除資料偏斜所造成的不平衡。 

1. 現在你可以查看每種食材的標籤數量：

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

    資料乾淨、平衡，而且非常美味! 

1. 最後一步是合併原始標籤和清理後的特徵，同時保留未平衡的資料供日後課堂使用：

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. 你可以使用以下內容再查看一次資料 `cleaned_df.head()` 以及 `cleaned_df.info()`。儲存一份資料副本，以供日後課堂使用：

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    這份全新的 CSV 現已儲存在 data 根資料夾中。

---

## 🚀挑戰

本課程包含多個有趣的資料集。深入探索這些 `data` 資料夾，看看當中有沒有適合用於二元或多類別分類的資料集？你會就這個資料集提出甚麼問題？

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## 複習及自學

探索 SMOTE 的 API。它最適合用於哪些情況？可以解決甚麼問題？

## 作業 

[探索分類方法](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->