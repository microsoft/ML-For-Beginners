# 使用酒店評價進行情感分析

現在你已詳細了解這個資料集，是時候篩選欄位，然後在資料集上運用自然語言處理（NLP）技術，深入了解各間酒店。

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### 篩選及情感分析操作

你可能已注意到，這個資料集有幾個問題。有些欄位填滿了無用資料，有些則似乎不正確。即使資料正確，也不清楚它們是如何計算出來的，而且無法透過自行計算獨立驗證答案。

## 練習：進一步處理資料

再稍微清理一下資料。新增稍後會用到的欄位，修改其他欄位中的值，並徹底刪除某些欄位。

1. 初步欄位處理

   1. 刪除 `lat` 及 `lng`

   2. 將 `Hotel_Address` 值替換為以下值 (如果地址包含相同的城市和國家／地區名稱，則只保留城市和國家／地區名稱).

      這是資料集內唯一的城市和國家／地區：

      荷蘭阿姆斯特丹

      西班牙巴塞隆拿

      英國倫敦

      意大利米蘭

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

      現在你可以查詢國家／地區層級的資料：

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | 荷蘭阿姆斯特丹 |    105     |
      | 西班牙巴塞隆拿       |    211     |
      | 英國倫敦 |    400     |
      | 意大利米蘭           |    162     |
      | 法國巴黎          |    458     |
      | 奧地利維也納        |    158     |

2. 處理酒店元評論欄位

  1. 刪除 `Additional_Number_of_Scoring`

  1. 將 `Total_Number_of_Reviews` 替換為資料集中該酒店的實際評論總數 

  1. 將 `Average_Score` 替換為我們自行計算的分數

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. 處理評論欄位

   1. 刪除 `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` 及 `days_since_review`

   2. 保留 `Reviewer_Score`, `Negative_Review`，以及 `Positive_Review` 原樣保留，
     
   3. 保留 `Tags` 暫時

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. 處理評論者欄位

  1. 刪除 `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. 保留 `Reviewer_Nationality`

### 標籤欄位

該 `Tag` 欄位有問題，因為它是一個以文字形式 (呈現的清單) 儲存在欄位中。可惜這個欄位內子項目的排列次序和數量並不總是一致。人手很難辨認出值得關注的正確詞組，因為共有 515,000 列、1,427 間酒店，而且每間酒店都提供略有不同的選項，供評論者選擇。這正是 NLP 大派用場之處。你可以掃描文字，找出最常見的詞組，並計算其出現次數。

可惜我們感興趣的不是單一詞語，而是多詞詞組 (例如 <em>商務旅遊</em>)。對如此大量的資料執行多詞頻率分佈演算法 (6,762,646 個詞語) 可能需要極長時間，但如果不查看資料，這似乎是必要的付出。這正是探索性資料分析派上用場之處，因為你已看過標籤樣本，例如 `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` ，便可以開始思考能否大幅減少所需的處理工作。幸運的是，這是可以做到的，但首先你需要採取幾個步驟，確定感興趣的標籤。

### 篩選標籤

請記住，這個資料集的目標是加入情感及其他欄位，協助你選出最好的酒店 (供自己入住，或供委託你製作酒店推薦機械人的客戶使用)。你需要問問自己，這些標籤對最終資料集是否有用。以下是一種解讀方式 (如果你因其他原因需要這個資料集，可能會保留不同的標籤/在所選項目中):

1. 旅程類型有參考價值，應予以保留
2. 住客群組類型很重要，應予以保留
3. 住客入住的客房、套房或開放式單位類型並不重要 (所有酒店基本上都有相同的房間)
4. 提交評論所用的裝置並不重要
5. 評論者入住的晚數 <em>可能</em> 有參考價值，例如把較長的住宿時間與住客更喜歡該酒店連繫起來，但這有點牽強，而且很可能並不重要

總括而言， **保留兩類標籤，並移除其餘標籤**.

首先，在標籤格式整理妥當之前，不要計算其出現次數；這表示要移除方括號和引號。你可以用幾種方法做到這一點，但應選擇最快的方法，因為處理大量資料可能需要很長時間。幸運的是，pandas 有簡單的方法逐一完成這些步驟。

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

每個標籤會變成類似以下的內容： `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

接下來我們會發現一個問題。有些評論或資料列有 5 個欄位，有些有 3 個，有些則有 6 個。這是資料集建立方式所造成的結果，而且很難修正。你想統計每個詞組的出現頻率，但它們在每則評論中的排列次序各不相同，因此計數可能不準確，而且酒店可能會漏掉本應獲分配的標籤。

相反，你會善用排列次序各異這一點，因為每個標籤都是多詞詞組，而且以逗號分隔! 最簡單的方法是建立 6 個暫存欄位，並按標籤的排列次序，將每個標籤放入相應欄位。然後你可以把這 6 個欄位合併成一個大欄位，並對合併後的欄位執行 `value_counts()` 方法。將結果列印出來後，你會看到共有 2,428 個不重複標籤。以下是其中一小部分：

| 標籤                            | 次數  |
| ------------------------------ | ------ |
| 休閒旅遊                   | 417778 |
| 透過流動裝置提交 | 307640 |
| 情侶                         | 252294 |
| 入住 1 晚                 | 193645 |
| 入住 2 晚                | 133937 |
| 獨自旅遊                  | 108545 |
| 入住 3 晚                | 95821  |
| 商務旅遊                  | 82939  |
| 團體                          | 65392  |
| 帶年幼子女的家庭     | 61015  |
| 入住 4 晚                | 47817  |
| 雙人房                    | 35207  |
| 標準雙人房           | 32248  |
| 高級雙人房           | 31393  |
| 帶較年長子女的家庭     | 26349  |
| 豪華雙人房             | 24823  |
| 雙人房或雙床房            | 22393  |
| 入住 5 晚                | 20845  |
| 標準雙人房或雙床房   | 17483  |
| 經典雙人房            | 16989  |
| 高級雙人房或雙床房   | 13570  |
| 2 間房                        | 12393  |

一些常見標籤，例如 `Submitted from a mobile device` 對我們毫無用處，因此在統計詞組出現次數前移除它們或許是明智之舉。不過，這項操作很快，所以也可以保留它們，然後忽略不計。

### 移除住宿晚數標籤

移除這些標籤是第一步，這會稍微減少需要考慮的標籤總數。請注意，你不會從資料集中移除它們，只是選擇不把它們作為計數值來/保留在評論資料集中。

| 住宿晚數   | 次數  |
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

房間、套房、開放式單位、公寓等有很多不同類型。它們大致上都代表相同的意思，對你而言並不重要，因此不予考慮。

| 房間類型                  | 次數 |
| ----------------------------- | ----- |
| 雙人房                   | 35207 |
| 標準雙人房         | 32248 |
| 高級雙人房          | 31393 |
| 豪華雙人房           | 24823 |
| 雙人房或雙床房           | 22393 |
| 標準雙人房或雙床房 | 17483 |
| 經典雙人房           | 16989 |
| 高級雙人房或雙床房 | 13570 |

最後，令人欣喜的是 (因為幾乎不需要花多少時間處理)，你會得到以下 <em>有用的</em> 標籤：

| 標籤                                           | 次數  |
| --------------------------------------------- | ------ |
| 休閒旅遊                                  | 417778 |
| 情侶                                        | 252294 |
| 獨自旅遊                                | 108545 |
| 商務旅遊                                 | 82939  |
| 團體 (與朋友同行合併計算) | 67535  |
| 帶年幼子女的家庭                    | 61015  |
| 帶較年長子女的家庭                   | 26349  |
| 攜帶寵物                                   | 1405   |

你可以認為 `Travellers with friends` 與 `Group` 大致相同，因此如上所示，將兩者合併也很合理。用來識別正確標籤的程式碼位於 [Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

最後一步是為這些標籤各自建立新欄位。然後，對每一列評論，如果 `Tag` 欄位符合其中一個新欄位，就填入 1；否則填入 0。最終結果會統計有多少評論者選擇這間酒店 (整體而言) 例如商務或休閒旅遊，或是攜帶寵物入住；這些資料在推薦酒店時很有用。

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

最後，將目前的資料集另存為新名稱。

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## 情感分析操作

在最後一節中，你會對評論欄位進行情感分析，並將結果儲存至資料集。

## 練習：載入及儲存已篩選的資料

請注意，現在你載入的是上一節儲存的已篩選資料集， <strong>而不是</strong> 原始資料集。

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

如果你對負面及正面評論欄位執行情感分析，可能會花很長時間。在一部配備快速 CPU 的高效能測試手提電腦上測試，視乎使用哪個情感分析程式庫，耗時約 12 至 14 分鐘。這算是 (相當) 長的時間，因此值得探討能否加快處理速度。 

移除停用詞，即不會改變句子情感的常見英文詞語，是第一步。移除這些詞語後，情感分析應會執行得更快，而且準確度不會降低 (因為停用詞不會影響情感，但會拖慢分析速度). 

最長的負面評論有 395 個詞語，但移除停用詞後，就只剩下 195 個詞語。

移除停用詞也是一項快速操作；在測試裝置上，從 515,000 列資料的兩個評論欄位中移除停用詞，只需 3.3 秒。視乎裝置的 CPU 速度、RAM、是否配備 SSD 及其他因素，你的處理時間可能略長或略短。由於這項操作相對快捷，如果它能縮短情感分析時間，就值得執行。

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

### 進行情感分析

現在你應該計算負面及正面評論欄位的情感分析結果，並將結果儲存至兩個新欄位。評估情感分析的方式，是將結果與評論者對同一則評論給予的分數作比較。例如，如果情感分析判定負面評論的情感分數為 1 (即極度正面的情感) 而正面評論的情感分數也為 1，但評論者給該酒店的卻是最低分，那麼可能是評論文字與分數不符，也可能是情感分析器未能正確辨認情感。你應預期有些情感分數會完全錯誤，而且通常可以解釋原因，例如評論可能極度諷刺：「我當然很喜歡在沒有暖氣的房間裏睡覺」，而情感分析器卻認為這是正面情感，儘管人類讀者會知道這是在諷刺。 

NLTK 提供不同的情感分析器供你學習使用，你可以替換它們，看看情感判斷是否更準確。這裏使用的是 VADER 情感分析器。

> Hutto, C.J. & Gilbert, E.E. (2014)。VADER：一種用於社交媒體文字情感分析的簡約規則式模型。第八屆網誌與社交媒體國際會議 (ICWSM-14)。美國密歇根州安娜堡，2014年6月。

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

在程式中稍後準備好計算情感時，可按以下方式將其套用至每則評論：

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

在我的電腦上，這大約需要120秒，但實際所需時間會因電腦而異。如果你想列印結果，並看看情感分析是否與評論相符：

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

在挑戰中使用檔案前，最後要做的事就是將它儲存! 你亦應考慮重新排列所有新增欄位，讓它們更易於處理 (方便人閱讀，這只是外觀上的調整).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

你應執行整段程式碼，以便進行 [分析筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (（在執行 [你的篩選筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 之後，以產生 Hotel_Reviews_Filtered.csv 檔案).

回顧一下，步驟如下：

1. 原始資料集檔案 **Hotel_Reviews.csv** 已在上一課中透過 [資料探索筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv 由 [篩選筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) 進行篩選，產生 **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv 由 [情感分析筆記本](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) 處理，產生 **Hotel_Reviews_NLP.csv**
4. 使用 Hotel_Reviews_NLP以下 NLP 挑戰中的 .csv

### 總結

開始時，你有一個包含欄位和資料的資料集，但並非所有內容都能核實或使用。你已探索資料、篩走不需要的內容、將標籤轉換成有用的資訊、計算自己的平均值、加入一些情感欄位，並希望從中學到一些處理自然語言文字的有趣知識。

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## 挑戰

現在你已分析資料集中的情感，看看能否運用本課程中學到的策略 (例如分群？) 以找出情感方面的模式。 

## 回顧與自學

修讀 [這個 Learn 模組](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) 以進一步學習，並使用不同工具探索文字中的情感。
## 作業 

[嘗試使用另一個資料集](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->