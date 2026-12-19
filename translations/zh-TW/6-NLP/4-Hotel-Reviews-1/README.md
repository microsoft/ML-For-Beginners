# 使用飯店評論進行情緒分析－資料處理

在本節中，你將運用前幾課學到的技巧，對大型資料集進行探索性資料分析。充分了解各欄位的用途後，你將學會： 

- 如何移除不必要的欄位
- 如何根據現有欄位計算一些新資料
- 如何儲存產生的資料集，以供最後的挑戰使用

## [課前測驗](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### 簡介

到目前為止，你已經學過文字資料與數值資料很不一樣。如果文字是由人類書寫或說出的，就可以透過分析找出模式和頻率、情緒及意義。本課將帶你使用一個真實資料集，面對一項實際挑戰： **[歐洲 515K 飯店評論資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** 並採用 [CC0：公眾領域授權](https://creativecommons.org/publicdomain/zero/1.0/)。這些資料是從 Booking.com 的公開來源擷取而來。資料集的建立者是 Jiashen Liu。

### 準備工作

你需要：

* 能夠使用 Python 3 執行 .ipynb 筆記本
* pandas
* NLTK， [請在本機安裝](https://www.nltk.org/install.html)
* 可在 Kaggle 取得的資料集 [歐洲 515K 飯店評論資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)。解壓縮後約為 230 MB。請將它下載到與這些 NLP 課程相關的根 `/data` 資料夾。

## 探索性資料分析

這項挑戰假設你正在使用情緒分析和住客評論分數來建立飯店推薦機器人。你將使用的資料集包含 6 個城市中 1493 間不同飯店的評論。 

使用 Python、飯店評論資料集和 NLTK 的情緒分析功能，你可以找出：

* 評論中最常使用的字詞和片語是什麼？
<em> 官方 </em>標籤<em> 用來描述飯店的標籤是否與評論分數相關 (例如，某間飯店較負面的評論是否來自  </em>帶著年幼子女的家庭<em> 而不是來自 </em>獨自旅行者<em>, 這或許表示該飯店更適合 </em>獨自旅行者*?)
* NLTK 的情緒分數是否與飯店評論者給的數值分數「一致」？

#### 資料集

讓我們來探索你下載並儲存在本機的資料集。請使用 VS Code 或 Excel 等編輯器開啟檔案。

資料集中的標題如下：

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

以下按照較容易檢視的方式分組： 
##### 飯店欄位

* `Hotel_Name`, `Hotel_Address`, `lat` (緯度), `lng` (經度)
  * 使用 *lat* 和 *lng* 你可以用 Python 繪製地圖，顯示飯店的位置 (或許也可以用不同顏色標示正面和負面評論)
  * Hotel_Address 對我們來說似乎沒有明顯用途，我們可能會改用國家欄位，以便排序和搜尋

<strong>飯店彙整評論欄位</strong>

* `Average_Score`
  <em> 根據資料集建立者的說明，這個欄位是 </em>飯店平均分數，根據過去一年中最新的評論計算*. 這種計算分數的方式似乎不太尋常，但這是擷取到的資料，因此目前我們先照單全收。 
  
  ✅ 根據此資料中的其他欄位，你想得到其他計算平均分數的方法嗎？

* `Total_Number_of_Reviews`
  * 這間飯店收到的評論總數——但不清楚 (如果不寫程式) 的話，無法知道這是否指資料集中的評論數。
* `Additional_Number_of_Scoring`
  * 這表示評論者給了分數，但沒有撰寫正面或負面評論

<strong>評論欄位</strong>

- `Reviewer_Score`
  - 這是介於最小值 2.5 與最大值 10 之間的數值，最多有一位小數
  - 沒有說明為什麼最低分數是 2.5
- `Negative_Review`
  - 如果評論者沒有寫任何內容，此欄位會顯示 "<strong>沒有負面評論</strong>"
  - 請注意，評論者可能會在負面評論欄位中寫下正面評論 (例如：「這間飯店沒有任何不好的地方」)
- `Review_Total_Negative_Word_Counts`
  - 負面字數越多，分數越低 (但未檢查情緒傾向)
- `Positive_Review`
  - 如果評論者沒有寫任何內容，此欄位會顯示 "<strong>沒有正面評論</strong>"
  - 請注意，評論者可能會在正面評論欄位中寫下負面評論 (例如：「這間飯店根本沒有任何好的地方」)
- `Review_Total_Positive_Word_Counts`
  - 正面字數越多，分數越高 (但未檢查情緒傾向)
- `Review_Date` 以及 `days_since_review`
  - 也可以對評論套用新舊程度指標 (舊評論可能不如新評論準確，因為飯店管理層可能已經更換、進行過整修，或新增了游泳池等設施)
- `Tags`
  - 這些是評論者可選用的簡短描述，用來說明他們是哪一類住客 (例如獨自旅行或家庭出遊)、房型、住宿天數，以及提交評論的方式。 
  - 很遺憾，使用這些標籤會有問題，請參閱下方討論其用途的章節

<strong>評論者欄位</strong>

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - 舉例來說，這可能是推薦模型的一項因素：如果你能判斷評論數達數百則的高產評論者是否比起給予正面評論，更常給予負面評論，就能將此納入考量。不過，每則評論的評論者都沒有以唯一代碼識別，因此無法將他們連結到一組評論。共有 30 位評論者留下 100 則以上的評論，但很難看出這如何協助推薦模型。
- `Reviewer_Nationality`
  - 有些人可能會認為，某些國籍的人比較可能給予正面或負面評論，因為這是其民族傾向。請謹慎處理，不要將這類軼聞式觀點帶入模型。這些是國籍 (有時甚至是種族) 刻板印象；每位評論者都是根據自身經驗撰寫評論的個人。評論內容可能受到許多因素影響，例如他們過去入住飯店的經驗、旅行距離和個人性情。認為評論分數是由其國籍造成，實在難以成立。

##### 範例

| 平均分數 | 評論總數 | 評論者分數 | 負面 <br />評論                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 正面評論                 | 標籤                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | 這裡目前不是飯店，而是建築工地。我從清晨起就受到驚嚇，休息和在房間工作時，整天都被難以接受的施工噪音打擾。我剛結束一趟長途旅行。隔壁房間整天都有人施工，例如使用電鑽。我要求換房，但沒有安靜的房間可換。更糟的是，我被多收了費用。我因為搭乘很早的班機，晚上就辦理退房，並收到一張正確的帳單。一天後，飯店未經我同意又收了一筆費用，超過預訂價格。這地方糟透了。別訂這裡來折磨自己 | 沒什麼。糟透的地方，請避開 | 商務旅行　情侶　標準雙人房　住宿 2 晚 |

如你所見，這位住客在這間飯店住得並不愉快。這間飯店的平均分數很不錯，有 7.8 分和 1945 則評論，但這位評論者只給了 2.5 分，並寫了 115 個字描述入住期間有多不愉快。如果他們完全沒有在 Positive_Review 欄位中寫任何內容，你或許會推測這次住宿沒有任何正面之處；但他們寫了 7 個字提出警告。如果我們只計算字數，而不考慮字詞的意義或情緒，可能會誤判評論者的意圖。奇怪的是，他們給了 2.5 分，令人困惑：如果住宿體驗這麼糟，為什麼還要給任何分數？仔細調查資料集後，你會發現最低分數是 2.5，而不是 0。最高分數是 10。

##### 標籤

如上所述，乍看之下，使用標籤來 `Tags` 分類資料的想法很合理。很遺憾，這些標籤並未標準化，這表示不同飯店提供的選項可能是 <em>單人房</em>, <em>雙床房</em>, 和 <em>雙人房</em>, 但到了下一間飯店，選項卻是 <em>豪華單人房</em>, <em>經典大床房</em>, 和 <em>行政特大床房</em>. 這些選項可能指的是同一類房型，但變化實在太多，因此只能選擇：

1. 嘗試將所有詞彙轉換成單一標準，但這非常困難，因為每種情況都不清楚該如何轉換 (例如， <em>經典單人房</em> 對應到 <em>單人房</em> 但 <em>帶庭園或城市景觀的高級大床房</em> 就很難對應)

1. 我們可以採用 NLP 方法，衡量特定詞彙的出現頻率，例如 <em>獨自旅行</em>, <em>商務旅客</em>, 或 <em>帶著年幼子女的家庭</em> 在各間飯店的評論中出現的頻率，並將結果納入推薦考量  

標籤通常 (但並非總是) 由一個欄位構成，其中包含以逗號分隔的 5 到 6 個值，依序對應到 <em>旅行類型</em>, <em>旅客類型</em>, <em>房型</em>, <em>住宿晚數</em>, 以及 <em>提交評論時使用的裝置類型</em>. 然而，由於有些評論者不會填寫每個欄位 (可能會留白某個欄位)，因此這些值的順序不一定相同。

舉例來說，看看 <em>團體類型</em>. 在 `Tags` 欄位中有 1025 種不同的可能值，很遺憾，只有其中一部分指的是團體類型 (有些其實是房型等資訊)。如果你只篩選提到家庭的項目，結果會包含許多 <em>家庭房</em> 類型的結果。如果也加入 <em>帶著</em>, 這個詞，也就是計算 <em>帶著家庭</em> 的值，結果會更好；在 515,000 筆結果中，超過 80,000 筆包含「帶著年幼子女的家庭」或「帶著年長子女的家庭」這類片語。

這表示標籤欄位並非完全沒有用，但需要花些工夫才能讓它發揮作用。

##### 飯店平均分數

資料集中有一些我無法釐清的奇怪之處或不一致之處，但我在此列出來，讓你在建立模型時能留意。如果你找出原因，請在討論區告訴我們。!

資料集包含以下與平均分數和評論數量有關的欄位： 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

這個資料集中評論數最多的單一飯店是 *Britannia International Hotel Canary Wharf* 共有 515,000 則評論中的 4789 則。但如果我們查看這間飯店的 `Total_Number_of_Reviews` 值，會發現是 9086。你可能會推測有許多分數沒有對應評論，所以也許我們應該加上 `Additional_Number_of_Scoring` 欄位的值。該值為 2682，加上 4789 得到 7,471，但仍比 `Total_Number_of_Reviews`. 

少 1615。如果查看 `Average_Score` 欄位，你可能會推測這是資料集中評論的平均值，但 Kaggle 上的說明是 "*飯店平均分數，根據過去一年中最新的評論計算*". 這似乎不太有用，不過我們可以根據資料集中的評論分數自行計算平均值。以同一間飯店為例，飯店平均分數標示為 7.1，但計算出的分數 (評論者平均分數 <em>在</em> 資料集中) 是 6.8。兩者接近，但並非相同數值；我們只能推測 `Additional_Number_of_Scoring` 評論提高了平均分數，使其達到 7.1。很遺憾，沒有方法可以測試或證明這項推論，因此很難使用或信任 `Average_Score`, `Additional_Number_of_Scoring` 以及 `Total_Number_of_Reviews` 以我們沒有的資料為基礎或參照的數值。

讓事情更複雜的是，評論數第二多的飯店，計算出的平均分數為 8.12，而資料集 `Average_Score` 中的分數是 8.1。這個正確的分數只是巧合，還是第一間飯店的數據不一致？ 

考量到這些飯店可能是離群值，而大多數數值或許都能對得上 (但有些數值因某些原因對不上) 接下來我們會撰寫一個簡短程式，探索資料集中的數值，並判斷這些數值應如何使用 (或不使用) 。

> 🚨 注意事項
>
> 使用這個資料集時，你會撰寫程式碼，從文字中計算某些結果，而不必親自閱讀或分析文字。這正是 NLP 的核心：無須由人親自處理，就能解讀意義或情緒。不過，你可能會讀到一些負評。我建議你不要這麼做，因為沒有必要。有些負評很荒謬，或與飯店無關，例如「天氣不太好」；這不是飯店，甚至任何人所能控制的。但有些評論也有陰暗的一面。有時負評帶有種族歧視、性別歧視或年齡歧視。這很令人遺憾，但從公開網站擷取的資料集中出現這類內容，也是意料之中。有些評論者留下的評論會讓你覺得品味不佳、不舒服或難以接受。最好讓程式碼衡量情緒，而不是親自閱讀後感到難受。話雖如此，寫下這類內容的人只是少數，但他們確實存在。 

## 練習－資料探索
### 載入資料

目視檢視資料已經足夠了，現在你將撰寫程式碼並找出一些答案! 本節會使用 pandas 程式庫。你的第一項任務是確認自己能載入並讀取 CSV 資料。pandas 程式庫提供快速的 CSV 載入器，結果會放在資料框中，就像先前課程一樣。我們要載入的 CSV 有超過五十萬列，但只有 17 個欄位。pandas 提供許多強大的方式讓你操作資料框，包括對每一列執行運算。 

從本課程這裡開始，會有程式碼片段、部分程式碼說明，以及一些對結果意義的討論。請使用附上的 _notebook.ipynb_ 撰寫程式碼。

先從載入你將使用的資料檔案開始：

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

資料載入後，我們就能對它執行一些操作。接下來的部分，請將這段程式碼保留在程式最上方。

## 探索資料

在這個例子中，資料已經 <em>清理完成</em>, ，也就是說，資料已經可以使用，而且沒有其他語言的字元可能會使預期只處理英文字符的演算法出錯。 

✅ 你可能需要先處理資料並調整格式，才能套用 NLP 技術，但這次不必如此。如果需要處理，你會如何處理非英文字符？

請花點時間確認資料載入後，你能用程式碼探索資料。很容易會想把注意力放在 `Negative_Review` 和 `Positive_Review` 欄位上。這些欄位包含自然語言文字，可供 NLP 演算法處理。不過等等! 在開始進行 NLP 和情緒分析之前，你應先依照下方程式碼，確認資料集中提供的數值是否與你用 pandas 算出的數值相符。

## 資料框操作

本課程的第一項任務是撰寫程式碼檢視資料框，確認下列敘述是否正確 (且不變更資料).

> 和許多程式設計任務一樣，完成這件事有好幾種方法，但良好的建議是盡量採用最簡單、最容易的方法，尤其是未來回頭查看程式碼時，這樣會更容易理解。資料框有完整的 API，通常能讓你有效率地完成想做的事。

請將下列問題視為程式設計任務，試著自行作答，不要查看解答。 

1. 列印 *shape* 你剛載入的資料框 (shape 是列數和欄數)
2. 計算評論者國籍的次數：
   1. 欄位中有多少個不同的值 `Reviewer_Nationality` 分別是哪些值？
   2. 資料集中最常見的評論者國籍是什麼 (列印國家和評論數)?
   3. 接下來最常出現的 10 個國籍及其次數為何？
3. 評論者人數最多的前 10 個國籍中，各自最常被評論的飯店是哪一家？
4. 每家飯店有多少則評論 (飯店的評論次數) 在資料集中是多少？
5. 雖然資料集中每家飯店都有一個 `Average_Score` 欄位，你也可以計算平均分數 (也就是計算資料集中每家飯店所有評論者分數的平均值)。在資料框中新增一個欄位，欄位標題為 `Calc_Average_Score` ，並填入計算出的平均值。 
6. 是否有飯店的 (四捨五入至小數點後一位) `Average_Score` 和 `Calc_Average_Score`?
   1. 試著撰寫一個 Python 函式，接收一個 Series (列) 作為引數，比較這些值，並在值不相等時列印訊息。接著使用 `.apply()` 方法，將該函式套用至每一列。
7. 計算並列印欄位值為 `Negative_Review` 「No Negative」的列數 
8. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數
9. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數 <strong>且</strong> `Negative_Review` 值為「No Negative」的列數
### 程式碼解答

1. 列印 *shape* 你剛載入的資料框 (shape 是列數和欄數)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. 計算評論者國籍的次數：

   1. 欄位中有多少個不同的值 `Reviewer_Nationality` 分別是哪些值？
   2. 資料集中最常見的評論者國籍是什麼 (列印國家和評論數)?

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

   3. 接下來最常出現的 10 個國籍及其次數為何？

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

3. 評論者人數最多的前 10 個國籍中，各自最常被評論的飯店是哪一家？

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

4. 每家飯店有多少則評論 (飯店的評論次數) 在資料集中是多少？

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
   
   你可能會注意到，資料集中 <em>計算出的</em> 結果與 `Total_Number_of_Reviews`中的數值不符。目前不清楚資料集中的這個數值是否代表飯店的評論總數，但並非所有評論都被擷取到，或是由其他方式計算而來。 `Total_Number_of_Reviews` 由於這點不明確，因此模型不會使用

5. 雖然資料集中每家飯店都有一個 `Average_Score` 欄位，你也可以計算平均分數 (也就是計算資料集中每家飯店所有評論者分數的平均值)。在資料框中新增一個欄位，欄位標題為 `Calc_Average_Score` ，並填入計算出的平均值。列印欄位 `Hotel_Name`, `Average_Score`，以及 `Calc_Average_Score`.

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

   你可能也會想知道 `Average_Score` 的值，以及為什麼它有時會與計算出的平均分數不同。我們無法得知為什麼有些值相符、另一些卻有差異，因此在這種情況下，最安全的做法是使用現有的評論分數自行計算平均值。話雖如此，差異通常很小，以下列出資料集平均值與計算平均值之間偏差最大的飯店：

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

   只有一家飯店的分數差異大於 1，這表示我們大概可以忽略差異，並使用計算出的平均分數。

6. 計算並列印欄位值為 `Negative_Review` 「No Negative」的列數 

7. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數

8. 計算並列印欄位值為 `Positive_Review` 「No Positive」的列數 <strong>且</strong> `Negative_Review` 值為「No Negative」的列數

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

另一種不使用 Lambda 的項目計數方式，是使用 sum 來計算列數：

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

   你可能注意到，有 127 列在 `Negative_Review` 和 `Positive_Review` 這兩個欄位中分別同時有「No Negative」和「No Positive」值。這表示評論者給了飯店數字評分，但沒有寫正面或負面評論。幸好這樣的列數很少 (127 列，占 515738 列中的 0.02%)，所以它可能不會讓模型或結果往特定方向偏移。不過，你可能沒料到評論資料集中會有沒有評論內容的列，因此值得探索資料，找出這類列。

現在你已探索過資料集，下一課將會篩選資料並加入一些情緒分析。

---
## 🚀挑戰

正如我們在先前課程中看到的，本課程說明在對資料執行操作之前，充分了解資料及其特性有多麼重要。尤其是文字資料，更需要仔細檢視。深入探索各種以文字為主的資料集，看看能否找出可能讓模型產生偏差或情緒傾向的因素。 

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 複習與自學

參加 [這個 NLP 學習路徑](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) 了解建置語音及大量文字模型時可以嘗試的工具。

## 作業 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
此文件已使用 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 進行翻譯。雖然我們努力追求準確性，但請注意自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應視為權威來源。對於關鍵資訊，建議採用專業人工翻譯。我們不對因使用此翻譯所產生的任何誤解或誤譯承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->