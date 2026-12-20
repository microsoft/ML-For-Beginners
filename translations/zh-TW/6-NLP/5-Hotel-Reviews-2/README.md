# 使用飯店評論進行情緒分析

現在你已詳細探索資料集，接下來該篩選欄位，並在資料集上使用 NLP 技術，深入了解飯店的新資訊。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### 篩選與情緒分析操作

你可能已經注意到，資料集有一些問題。有些欄位填入了無用資訊，其他欄位則似乎不正確。即使資料正確，也不清楚其計算方式，而且無法透過自己的計算獨立驗證答案。

## 練習：進一步處理資料

再稍微清理一下資料。新增之後會用到的欄位、修改其他欄位中的值，並完全移除某些欄位。

1. 初步欄位處理

   1. 移除 `lat` 和 `lng`

   2. 將 `Hotel_Address` 值替換為以下值 (如果地址包含城市名稱和國家名稱，請將其改為只有城市和國家名稱).

      資料集中的城市和國家只有以下這些：

      荷蘭阿姆斯特丹

      西班牙巴塞隆納

      英國倫敦

      義大利米蘭

      法國巴黎

      奧地利維也納 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      現在你可以查詢國家層級的資料：

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | 荷蘭阿姆斯特丹 |    105     |
      | 西班牙巴塞隆納       |    211     |
      | 英國倫敦 |    400     |
      | 義大利米蘭           |    162     |
      | 法國巴黎          |    458     |
      | 奧地利維也納        |    158     |

2. 處理飯店評價彙總欄位

  1. 移除 `Additional_Number_of_Scoring`

  1. 將 `Total_Number_of_Reviews` 替換為資料集中實際屬於該飯店的評論總數 

  1. 將 `Average_Score` 替換為我們自行計算的分數

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. 處理評論欄位

   1. 移除 `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` 和 `days_since_review`

   2. 保留 `Reviewer_Score`, `Negative_Review`，以及 `Positive_Review` 原樣保留，
     
   3. 保留 `Tags` 目前

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. 處理評論者欄位

  1. 移除 `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. 保留 `Reviewer_Nationality`

### 標籤欄位

這個 `Tag` 欄位有問題，因為它是以文字形式 (表示的) 清單。很遺憾，此欄位中的子項目順序和數量並不總是相同。要找出感興趣的正確詞句並不容易，因為這裡有 515,000 列和 1427 家飯店，而且每家飯店提供評論者選擇的選項都略有不同。這正是 NLP 發揮所長之處。你可以掃描文字、找出最常見的詞句，並計算其出現次數。

很遺憾，我們感興趣的不是單一詞彙，而是多詞詞組 (例如， <em>商務旅行</em>)。對這麼大量的資料執行多詞頻率分布演算法 (6,762,646 個詞) 可能會花費極長的時間；但如果不先查看資料，這似乎是必要的成本。這時探索性資料分析就派上用場了，因為你已經看過一些標籤範例，例如 `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ，你可以開始思考是否有辦法大幅減少所需的處理量。幸運的是，確實可以，但你得先完成幾個步驟，確認感興趣的標籤。

### 篩選標籤

請記住，這個資料集的目標是加入情緒資訊和欄位，協助你選出最好的飯店 (供自己使用，或是供委託你製作飯店推薦機器人的客戶使用)。你需要思考這些標籤對最終資料集是否有用。以下是一種解讀方式 (如果你因其他目的而需要這個資料集，可能會保留不同的標籤/或從選取結果中排除):

1. 旅行類型很重要，應該保留
2. 旅客群體類型很重要，應該保留
3. 旅客入住的房間、套房或套房公寓類型並不重要 (所有飯店的房間基本上都一樣)
4. 提交評論時所使用的裝置並不重要
5. 評論者入住的晚數 <em>可能</em> 具有參考價值，例如入住時間較長代表旅客更喜歡這家飯店，但這個推論有點牽強，而且可能不重要

總而言之， **保留兩種標籤，移除其他標籤**.

首先，在標籤格式整理妥當之前，先不要計算標籤，因此要移除方括號和引號。這可以透過幾種方式完成，但你會想用最快的方式，因為處理大量資料可能需要很長時間。幸運的是，pandas 提供了簡單的方法來完成這些步驟。

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

每個標籤會變成類似這樣的內容： `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

接著會發現一個問題。有些評論（或資料列）有 5 個欄位，有些有 3 個，有些則有 6 個。這是資料集建立方式所造成的結果，而且很難修正。你想要統計每個詞組的頻率，但每則評論中的詞組順序都不同，因此計數可能不準確，飯店也可能未被指派應有的標籤。

你可以反過來利用順序不同這一點，因為每個標籤都是多詞詞組，而且以逗號分隔! 最簡單的做法是建立 6 個暫存欄位，將每個標籤依照其在標籤中的順序放入對應的欄位。接著你可以將這 6 個欄位合併成一個大欄位，並對 `value_counts()` 方法處理後的欄位執行操作。將結果印出後，你會看到有 2428 個不重複標籤。以下是其中一小部分：

| 標籤                            | 計數  |
| ------------------------------ | ------ |
| 休閒旅行                   | 417778 |
| 透過行動裝置提交 | 307640 |
| 伴侶                         | 252294 |
| 入住 1 晚                 | 193645 |
| 入住 2 晚                | 133937 |
| 獨自旅行                  | 108545 |
| 入住 3 晚                | 95821  |
| 商務旅行                  | 82939  |
| 團體                          | 65392  |
| 有年幼子女的家庭     | 61015  |
| 入住 4 晚                | 47817  |
| 雙人房                    | 35207  |
| 標準雙人房           | 32248  |
| 高級雙人房           | 31393  |
| 有年長子女的家庭     | 26349  |
| 豪華雙人房             | 24823  |
| 雙人房或兩床房            | 22393  |
| 入住 5 晚                | 20845  |
| 標準雙人房或兩床房   | 17483  |
| 經典雙人房            | 16989  |
| 高級雙人房或兩床房   | 13570  |
| 2 間客房                        | 12393  |

有些常見標籤，例如 `Submitted from a mobile device` 對我們毫無用處，因此在計算詞組出現次數前先移除它們或許是明智之舉；不過這項操作非常快，所以也可以保留它們並忽略不計。

### 移除入住晚數標籤

移除這些標籤是第一個步驟，可以稍微減少需要考慮的標籤總數。請注意，你不會將它們從資料集中移除，只是不把它們列入評論資料集中要計數的值/保留。

| 入住晚數   | 計數  |
| ---------------- | ------ |
| 入住 1 晚   | 193645 |
| 入住 2 晚 | 133937 |
| 入住 3 晚  | 95821  |
| 入住 4 晚 | 47817  |
| 入住 5 晚  | 20845  |
| 入住 6 晚 | 9776   |
| 入住 7 晚  | 7399   |
| 入住 8 晚 | 2502   |
| 入住 9 晚  | 1293   |
| ...              | ...    |

房間、套房、套房公寓、公寓等類型非常多。它們的意思大致相同，對你而言也不重要，因此請將它們排除在考量之外。

| 房間類型                  | 計數 |
| ----------------------------- | ----- |
| 雙人房                   | 35207 |
| 標準雙人房         | 32248 |
| 高級雙人房          | 31393 |
| 豪華雙人房           | 24823 |
| 雙人房或兩床房           | 22393 |
| 標準雙人房或兩床房 | 17483 |
| 經典雙人房           | 16989 |
| 高級雙人房或兩床房 | 13570 |

最後，令人欣慰的是 (因為幾乎不需要花費太多處理時間)，你會得到以下 <em>有用的</em> 標籤：

| 標籤                                           | 計數  |
| --------------------------------------------- | ------ |
| 休閒旅行                                  | 417778 |
| 伴侶                                        | 252294 |
| 獨自旅行                                | 108545 |
| 商務旅行                                 | 82939  |
| 團體 (與朋友同行) | 67535  |
| 有年幼子女的家庭                    | 61015  |
| 有年長子女的家庭                   | 26349  |
| 攜帶寵物                                   | 1405   |

你可以認為 `Travellers with friends` 和 `Group` 大致相同，因此如上所示，將兩者合併也很合理。用來識別正確標籤的程式碼位於 [Tags 筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

最後一步是為上述每個標籤建立新欄位。接著，對每一列評論，如果 `Tag` 欄位與其中一個新欄位相符，就填入 1；否則填入 0。最終結果會統計有多少評論者選擇這家飯店 (整體而言) 例如，選擇商務或休閒旅行，或是攜帶寵物入住；在推薦飯店時，這些都是很有用的資訊。

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### 儲存檔案

最後，以新的名稱儲存目前的資料集。

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## 情緒分析操作

在最後一個部分，你會對評論欄位進行情緒分析，並將結果儲存至資料集。

## 練習：載入並儲存篩選後的資料

請注意，現在你載入的是上一節儲存的篩選後資料集， <strong>而不是</strong> 原始資料集。

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### 移除停用詞

如果對負面和正面評論欄位執行情緒分析，可能會花上很長時間。在一台效能強大的測試筆電上進行測試，使用快速 CPU，依採用的情緒分析函式庫不同，耗時 12 到 14 分鐘。這算是 (相當) 長的時間，因此值得探究能否加快處理速度。 

第一步是移除停用詞，也就是不會改變句子情緒的常見英文詞彙。移除這些詞彙後，情緒分析應該會執行得更快，而且準確度不會降低 (因為停用詞不會影響情緒，但會拖慢分析速度). 

最長的負面評論有 395 個詞，但移除停用詞後只剩 195 個詞。

移除停用詞也是一項快速操作。在測試裝置上，對 515,000 列中兩個評論欄位移除停用詞只花了 3.3 秒。依你的裝置 CPU 速度、RAM、是否配備 SSD 及其他因素而定，所需時間可能略長或略短。由於這項操作相對快速，如果能縮短情緒分析所需時間，就值得執行。

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### 執行情緒分析

現在你應該對正面和負面評論欄位分別計算情緒分析結果，並將結果存入兩個新欄位。你可以將情緒分析結果與同一則評論的評論者分數進行比較，以測試情緒分析效果。例如，如果情緒分析認為負面評論的情緒分數是 1，表示 (情緒極度正面) 而正面評論的情緒分數也是 1，但評論者給飯店的分數卻是最低分，那麼可能是評論文字與分數不符，或是情緒分析器未能正確辨識情緒。你應該預期有些情緒分數會完全錯誤，而且通常可以解釋原因，例如評論可能極度諷刺：「我當然超愛睡在沒有暖氣的房間裡」，而情緒分析器卻認為這是正面情緒，儘管人類讀者一看就知道這是在諷刺。 

NLTK 提供了不同的情緒分析器供你學習使用，你可以替換分析器，看看情緒辨識是否更準確。這裡使用的是 VADER 情緒分析器。

> Hutto, C.J. 與 Gilbert, E.E. (2014)。VADER：一種用於社群媒體文字情緒分析的簡約規則式模型。第八屆網誌與社群媒體國際會議 (ICWSM-14)。密西根州安娜堡，2014 年 6 月。

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

稍後在程式中準備好計算情緒時，可以對每則評論套用如下方式：

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

在我的電腦上，這大約需要 120 秒，但所需時間會因電腦而異。如果你想列印結果，並確認情緒分析是否符合評論內容：

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

在挑戰中使用這個檔案之前，最後一件要做的事是將它儲存! 你也可以考慮重新排列所有新增的欄位，讓它們更容易使用 (這對使用者來說只是外觀上的調整).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

你應該執行以下程式碼的全部內容： [分析筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (在執行完 [篩選筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 之後，以產生 Hotel_Reviews_Filtered.csv 檔案).

回顧一下，步驟如下：

1. 原始資料集檔案 **Hotel_Reviews.csv** 在上一課中透過 [資料探索筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv 由 [篩選筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 篩選後產生 **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv 由 [情緒分析筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) 處理後產生 **Hotel_Reviews_NLP.csv**
4. 使用 Hotel_Reviews_NLP下方 NLP 挑戰中的 .csv

### 結論

一開始，你有一個包含欄位和資料的資料集，但並非所有內容都能驗證或使用。你已探索資料、篩除不需要的內容、將標籤轉換成有用的資訊、計算自己的平均值、新增一些情緒欄位，也希望你學到了處理自然語言文字的一些有趣知識。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## 挑戰

現在你已經完成資料集的情緒分析，看看能否運用在本課程中學到的策略 (或許是分群？) 來找出與情緒相關的模式。 

## 複習與自學

修習 [這個 Learn 模組](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) 進一步學習，並使用不同工具探索文字中的情緒。
## 作業 

[試試不同的資料集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->