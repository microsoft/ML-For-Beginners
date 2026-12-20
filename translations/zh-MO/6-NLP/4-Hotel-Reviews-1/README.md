# 酒店評論情感分析－處理資料

在本節中，您會運用之前課堂學過的技巧，對大型資料集進行一些探索性資料分析。了解各欄的用途後，您將學習： 

- 如何移除不必要的欄
- 如何根據現有欄計算一些新資料
- 如何儲存所得的資料集，以供最後的挑戰使用

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### 簡介

到目前為止，您已學到文字資料與數值資料截然不同。如果文字由人類撰寫或說出，便可以分析其中的模式、出現頻率、情感和含義。本課會帶您探索一個真實資料集，並面對一項實際挑戰： **[歐洲 515K 酒店評論資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** 並採用 [CC0：公眾領域授權](https://creativecommons.org/publicdomain/zero/1.0/)。資料是從 Booking.com 的公開來源抓取的。資料集的建立者是 Jiashen Liu。

### 準備工作

您需要：

* 使用 Python 3 執行 .ipynb 筆記本的能力
* pandas
* NLTK， [請在本機安裝](https://www.nltk.org/install.html)
* Kaggle 上提供的資料集 [歐洲 515K 酒店評論資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)。解壓後約 230 MB。請下載至與這些 NLP 課程相關的根 `/data` 目錄。

## 探索性資料分析

本挑戰假設您正在利用情感分析和住客評論評分建立酒店推薦機械人。您將使用的資料集包含 6 個城市中 1493 間不同酒店的評論。 

使用 Python、酒店評論資料集和 NLTK 的情感分析，您可以找出：

* 評論中最常用的字詞和短語是甚麼？
<em> 官方 </em>標籤<em> 是否與酒店評論評分相關 (例如，某間酒店較負面的評論是否來自  </em>帶年幼子女的家庭<em> 而非 </em>獨自旅行者<em>, 這或許表示酒店較適合 </em>獨自旅行者*?)
* NLTK 的情感評分是否與酒店評論者給出的數字評分「一致」？

#### 資料集

讓我們探索您已下載並儲存在本機的資料集。請使用 VS Code 等編輯器，甚至 Excel，開啟該檔案。

資料集的標題如下：

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

以下按類別分組，可能更容易查看： 
##### 酒店欄

* `Hotel_Name`, `Hotel_Address`, `lat` (緯度), `lng` (經度)
  * 使用 *lat* 和 *lng* 您可以用 Python 繪製地圖，顯示酒店位置 (並以不同顏色標示負面和正面評論)
  * Hotel_Address 對我們而言並無明顯用途，我們可能會以國家／地區取代，方便排序和搜尋

<strong>酒店評分彙整欄</strong>

* `Average_Score`
  <em> 據資料集建立者所述，此欄是酒店的 </em>平均評分，根據過去一年內最新的評論計算*. 這種計算評分的方法似乎不尋常，但這是抓取所得的資料，因此目前我們先照單全收。 
  
  ✅ 根據此資料中的其他欄，您能否想到另一種計算平均評分的方法？

* `Total_Number_of_Reviews`
  * 這間酒店收到的評論總數－目前不清楚 (除非編寫程式碼) 才能知道這是否指資料集中的評論。
* `Additional_Number_of_Scoring`
  * 這表示評論者給出了評分，但沒有撰寫正面或負面評論

<strong>評論欄</strong>

- `Reviewer_Score`
  - 這是一個數值，介乎最小值 2.5 和最大值 10 之間，最多有一位小數
  - 未有說明為何最低分是 2.5
- `Negative_Review`
  - 如果評論者沒有寫任何內容，此欄會顯示 "<strong>沒有負面評論</strong>"
  - 請注意，評論者可能會在「負面評論」欄中撰寫正面評論 (例如：「這間酒店沒有任何不好的地方」)
- `Review_Total_Negative_Word_Counts`
  - 負面字詞數目越多，評分越低 (但沒有檢查情感傾向)
- `Positive_Review`
  - 如果評論者沒有寫任何內容，此欄會顯示 "<strong>沒有正面評論</strong>"
  - 請注意，評論者可能會在「正面評論」欄中撰寫負面評論 (例如：「這間酒店完全沒有任何好的地方」)
- `Review_Total_Positive_Word_Counts`
  - 正面字詞數目越多，評分越高 (但沒有檢查情感傾向)
- `Review_Date` 以及 `days_since_review`
  - 評論亦可套用新舊程度指標 (較舊的評論未必如較新的評論準確，因為酒店管理層可能已更換、酒店可能已翻新，或增設了泳池等設施。)
- `Tags`
  - 這些是評論者可選擇用來描述住客類型的簡短標籤 (例如獨自旅行或家庭出遊)、房間類型、住宿時間，以及提交評論的方式。 
  - 可惜，使用這些標籤會帶來問題；請參閱下文有關其用途的部分

<strong>評論者欄</strong>

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - 例如，若能判斷評論數以百計的活躍評論者較可能給出負面評分，而非正面評分，這或許可成為推薦模型中的一項因素。然而，每則評論的評論者並沒有以唯一代碼識別，因此無法將其與一組評論連結。共有 30 位評論者撰寫了 100 則或以上評論，但難以看出這如何有助於推薦模型。
- `Reviewer_Nationality`
  - 有些人可能認為，由於民族傾向，某些國籍的人較可能給出正面或負面評論。請小心，不要把這類軼聞式觀點納入模型。這些都是關於國籍的 (有時甚至是種族的) 刻板印象；每位評論者都是根據自身經歷撰寫評論的個人。評論可能受到許多因素影響，例如以往入住酒店的經驗、旅程距離，以及個人性情。認為評論評分是由其國籍所致，實在難以成立。

##### 示例

| 平均評分 | 評論總數 | 評論者評分 | 負面 <br />評論                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 正面評論                 | 標籤                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | 這裡目前不是酒店，而是建築工地。長途旅行後，我在房間休息和工作，從清晨到整天都受到令人無法接受的施工噪音困擾，簡直飽受折磨。隔壁房間的人整天施工，例如使用電鎚。我要求更換房間，但沒有安靜的房間可安排。更糟的是，我被多收費用。由於我要乘搭很早的航班離開，我在晚上退房，並收到一張合適的帳單。一天後，酒店未經我同意，再次收取超出預訂價格的費用。這地方糟透了。別預訂這裡，免得自討苦吃 | 沒有。糟透了，避開這裡 | 商務旅程                                情侶 標準雙人房 入住 2 晚 |

如您所見，這位住客在這間酒店住得並不愉快。酒店的平均評分不錯，為 7.8 分，共有 1945 則評論，但這位評論者只給了 2.5 分，並用 115 個字描述住宿經歷有多糟。如果他們完全沒有在 Positive_Review 欄中寫任何內容，您或許會以為沒有任何正面之處；但他們寫了 7 個字提出警告。如果我們只計算字數，而不理會字詞的含義或情感，便可能會錯誤理解評論者的意圖。奇怪的是，他們給予 2.5 分令人費解，因為如果住宿經歷如此糟糕，為甚麼還要給任何分數？仔細調查資料集後，您會發現最低分是 2.5，而不是 0。最高分是 10。

##### 標籤

如上所述，乍看之下，使用 `Tags` 來分類資料似乎合理。可惜，這些標籤並沒有標準化，這表示在某間酒店，選項可能是 <em>單人房</em>, <em>雙床房</em>, 和 <em>雙人房</em>, 但到了下一間酒店，卻變成 <em>豪華單人房</em>, <em>典雅大床房</em>, 和 <em>行政特大床房</em>. 這些可能是相同的房間類型，但變化實在太多，因此便要選擇：

1. 嘗試將所有詞語改為統一標準。這非常困難，因為不清楚每種情況下應如何轉換 (例如， <em>典雅單人房</em> 對應到 <em>單人房</em> 但 *高級大床房（庭園景或城市景）* 就難以對應得多)

1. 我們可以採用 NLP 方法，測量某些詞語的出現頻率，例如 <em>獨自旅行</em>, <em>商務旅客</em>, 或 <em>帶年幼子女的家庭</em> 然後按照它們適用於各酒店的情況，納入推薦因素  

標籤通常是 (但不一定是) 單一欄位，當中包含 5 至 6 個以逗號分隔的值，分別對應 <em>旅程類型</em>, <em>住客類型</em>, <em>房間類型</em>, <em>住宿晚數</em>, 以及 <em>提交評論所用的裝置類型</em>. 不過，由於有些評論者沒有填寫每個欄位 (可能會留空其中一項)，因此值的排列次序並不總是一致。

舉例來說，看看 <em>同行群組類型</em>. 在 `Tags` 欄位中有 1025 種不同可能，但可惜只有部分指的是同行群組 (有些指的是房間類型等)。如果只篩選提及家庭的項目，結果會包含許多 <em>家庭房</em> 類型的結果。如果加入 <em>帶有</em>, 一詞，即計算 <em>家庭出遊</em> 這些值，結果會較理想：515,000 個結果中，超過 80,000 個包含「帶年幼子女的家庭」或「帶較年長子女的家庭」這些短語。

這表示標籤欄並非完全沒有用處，但要讓它發揮作用，還需要一些處理。

##### 酒店平均評分

資料集中有一些奇怪之處或不一致的地方，我無法解釋；但我在此列出來，讓您在建立模型時留意。如果您找出原因，請在討論區告訴我們!

資料集包含以下與平均評分及評論數量相關的欄： 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

此資料集中評論數量最多的單一酒店是 *Britannia International Hotel Canary Wharf* 共有 515,000 則評論中的 4789 則。但如果我們查看這間酒店的 `Total_Number_of_Reviews` 值，會發現是 9086。您或許會推測還有許多沒有評論的評分，因此我們應該加上 `Additional_Number_of_Scoring` 欄的值。該值為 2682，與 4789 相加後是 7471，仍比 `Total_Number_of_Reviews`. 

少 1615。如果您查看 `Average_Score` 欄，或許會推測它是資料集中評論的平均分，但 Kaggle 的說明是 "*酒店平均評分，根據過去一年內最新的評論計算*". 這似乎不太有用，但我們可以根據資料集中的評論評分，計算自己的平均值。以同一間酒店為例，酒店平均評分列為 7.1，但計算所得的評分 (評論者平均評分 <em>在</em> 資料集中) 是 6.8。這個數字相近，但並不相同；我們只能猜測 `Additional_Number_of_Scoring` 評論中的評分令平均分升至 7.1。可惜，我們無法測試或證明這項推測，因此很難使用或信任 `Average_Score`, `Additional_Number_of_Scoring` 以及 `Total_Number_of_Reviews` 當它們依據或指向我們沒有的資料時。

更令人費解的是，評論數量第二多的酒店，計算所得的平均評分是 8.12，而資料集 `Average_Score` 列出的評分是 8.1。這個正確的評分只是巧合，還是第一間酒店的資料有出入？ 

考慮到這些酒店可能是離群值，也可能大多數數值都吻合 (但有些數值因某些原因並不吻合) 接下來，我們會編寫一個簡短程式，探索資料集中的數值，並判斷應如何使用這些數值 (或不使用) 這些數值。

> 🚨 注意事項
>
> 使用此資料集時，你會編寫程式碼，從文字中計算某些內容，而無須自行閱讀或分析文字。這正是 NLP 的核心：無須由人手處理，便能解讀意思或情感。不過，你可能會讀到一些負面評論。我建議你不要這樣做，因為你不必閱讀。有些評論很荒謬，或是與酒店無關的負面評論，例如「天氣不太好」；這並非酒店，甚至任何人所能控制的事。不過，部分評論也有陰暗的一面。負面評論有時帶有種族歧視、性別歧視或年齡歧視。這固然令人遺憾，但在從公共網站擷取的資料集中，卻是意料之內的事。有些評論者留下的評論，會令你覺得品味低俗、難以接受或感到不安。讓程式碼衡量情感，比起你親自閱讀後感到不快，會更好。話雖如此，寫下這類內容的人只是少數，但他們確實存在。 

## 練習－資料探索
### 載入資料

資料的視覺檢視已經足夠，現在你會編寫一些程式碼並找出答案! 本節會使用 pandas 程式庫。你的首要任務是確保能夠載入及讀取 CSV 資料。pandas 程式庫提供快速的 CSV 載入器，載入結果會放在資料框中，就如之前的課堂所示。我們要載入的 CSV 有超過五十萬列，但只有 17 欄。Pandas 提供許多強大的方法，讓你操作資料框，包括對每一列執行操作。 

從本課開始，內容會包括程式碼片段、一些程式碼說明，以及對結果意義的討論。請使用隨附的 _notebook.ipynb_ 編寫程式碼。

先從載入你將會使用的資料檔案開始：

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

資料載入後，我們便可以對它執行一些操作。接下來的部分，請將這段程式碼保留在程式頂部。

## 探索資料

在這個情況下，資料已經 <em>清理妥當</em>, 即表示資料已準備就緒，可以使用，而且不含其他語言的字元，避免預期只處理英文字符的演算法受到干擾。 

✅ 你可能需要先處理資料並調整格式，才能套用 NLP 技術，但這次不用。如果你需要處理非英文字元，會如何處理？

花點時間確保資料載入後，你可以透過程式碼探索資料。很容易會想集中處理 `Negative_Review` 和 `Positive_Review` 欄。這些欄內有自然語言文字，可供你的 NLP 演算法處理。不過，等一等! 開始處理 NLP 和情感分析之前，你應先按照以下程式碼，確認資料集所提供的數值是否與你使用 pandas 計算的數值相符。

## 資料框操作

本課的第一項任務是編寫程式碼檢查資料框，確認以下斷言是否正確 (而不作任何更改).

> 與許多程式設計任務一樣，完成這項任務的方法有很多，但建議盡量使用最簡單、最容易的方法，尤其是日後重看程式碼時會更容易理解。資料框提供全面的 API，通常會有高效的方法來完成你想做的事。

請將以下問題視為編碼任務，並嘗試自行作答，不要查看答案。 

1. 列印 *shape* 你剛載入的資料框 (shape 是列數和欄數)
2. 計算評論者國籍的頻數：
   1. 欄有多少個不同的值 `Reviewer_Nationality` 分別是甚麼？
   2. 資料集中最常見的評論者國籍是甚麼 (列印國家和評論數目)?
   3. 接下來最常見的 10 個國籍是甚麼，它們的頻數又是多少？
3. 每個評論者國籍排名前 10 位的國籍中，哪間酒店獲得最多評論？
4. 每間酒店有多少則評論 (酒店的頻數) 在資料集中是多少？
5. 雖然資料集中每間酒店都有一個 `Average_Score` 欄，你也可以計算平均分 (即計算資料集中每間酒店所有評論者評分的平均值)。在資料框新增一欄，欄標題為 `Calc_Average_Score` 並填入計算所得的平均值。 
6. 有沒有酒店的 (四捨五入至小數點後一位) `Average_Score` 和 `Calc_Average_Score`?
   1. 試寫一個 Python 函式，接收一個 Series (列) 作為參數，並比較各個值；如值不相等，便列印訊息。然後使用 `.apply()` 方法，將函式套用至每一列。
7. 計算並列印欄位值為 `Negative_Review` 「No Negative」的列數 
8. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數
9. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數 <strong>及</strong> `Negative_Review` 值為「No Negative」的列數
### 程式碼答案

1. 列印 *shape* 你剛載入的資料框 (shape 是列數和欄數)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. 計算評論者國籍的頻數：

   1. 欄有多少個不同的值 `Reviewer_Nationality` 分別是甚麼？
   2. 資料集中最常見的評論者國籍是甚麼 (列印國家和評論數目)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. 接下來最常見的 10 個國籍是甚麼，它們的頻數又是多少？

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. 每個評論者國籍排名前 10 位的國籍中，哪間酒店獲得最多評論？

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. 每間酒店有多少則評論 (酒店的頻數) 在資料集中是多少？

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   你可能會留意到，資料集中的 <em>計數</em> 結果與 `Total_Number_of_Reviews`中的數值並不相符。我們無法確定資料集中的這個數值，代表酒店的評論總數但並非所有評論均已擷取，還是由其他方式計算得出。 `Total_Number_of_Reviews` 由於情況不明，因此模型不會使用這項資料。

5. 雖然資料集中每間酒店都有一個 `Average_Score` 欄，你也可以計算平均分 (即計算資料集中每間酒店所有評論者評分的平均值)。在資料框新增一欄，欄標題為 `Calc_Average_Score` 並填入計算所得的平均值。列印各欄 `Hotel_Name`, `Average_Score`以及 `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   你可能也會好奇 `Average_Score` 數值，以及它有時為何會與計算所得的平均分不同。由於我們無法得知為何部分數值相符、但其他數值卻有差異，在這種情況下，最穩妥的做法是使用現有評論分數自行計算平均值。話雖如此，差異通常非常小；以下是資料集平均值與計算所得平均值偏差最大的酒店：

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   只有一間酒店的評分差異大於 1，因此我們大概可以忽略差異，並使用計算所得的平均分。

6. 計算並列印欄位值為 `Negative_Review` 「No Negative」的列數 

7. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數

8. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數 <strong>及</strong> `Negative_Review` 值為「No Negative」的列數

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## 另一種方法

另一種方法是不用 Lambda 來計算項目，並使用 sum 計算列數：

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   你可能已留意到，有 127 列的 `Negative_Review` 和 `Positive_Review` 欄分別同時有「No Negative」和「No Positive」值。這表示評論者給酒店一個數字評分，但沒有撰寫正面或負面評論。幸好這類列的數目不多 (在 515738 列中佔 127 列，即 0.02%)，因此大概不會令模型或結果朝任何特定方向偏移。不過，你可能沒想到評論資料集中會有沒有評論的列，因此值得探索資料，找出這類列。

探索資料集後，下一課你將會篩選資料並加入一些情感分析。

---
## 🚀挑戰

正如之前的課堂所見，本課展示了在執行操作前，了解資料及其特性有多重要。文字資料尤其需要仔細審視。深入檢視各種以文字為主的資料集，看看能否找出可能令模型產生偏差或情感傾向失衡的地方。 

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 複習及自學

參加 [這個 NLP 學習路徑](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) 了解建立以語音和文字為主的模型時可嘗試使用的工具。

## 作業 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們力求準確，但請注意，自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議尋求專業人工翻譯。我們不對因使用本翻譯而引起的任何誤解或曲解承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->