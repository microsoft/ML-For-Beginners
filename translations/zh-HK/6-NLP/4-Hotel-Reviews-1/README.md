# 酒店評價情感分析－處理資料

在本節中，你會運用之前課堂學過的技巧，對大型資料集進行探索性資料分析。了解各欄位的用途後，你會學習： 

- 如何移除不必要的欄位
- 如何根據現有欄位計算一些新資料
- 如何儲存結果資料集，以便在最後的挑戰中使用

## [課前小測驗](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### 簡介

到目前為止，你已學到文字資料與數值類型的資料截然不同。如果文字是由人撰寫或說出的，便可以分析其中的模式和頻率、情感傾向及意思。本課會帶你探索一個真實資料集，並面對一項實際挑戰： **[歐洲 515K 酒店評價資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** 並採用 [CC0：公眾領域授權](https://creativecommons.org/publicdomain/zero/1.0/)。資料是從 Booking.com 的公開來源擷取的。資料集由 Jiashen Liu 建立。

### 準備工作

你需要：

* 能夠使用 Python 3 執行 .ipynb 筆記本
* pandas
* NLTK， [你應該在本機安裝](https://www.nltk.org/install.html)
* 可在 Kaggle 取得的資料集 [歐洲 515K 酒店評價資料](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)解壓縮後約有 230 MB。請下載到 `/data` 這些 NLP 課堂所用的根目錄。

## 探索性資料分析

這項挑戰假設你正在利用情感分析和住客評分，建立酒店推薦機械人。你將使用的資料集包含 6 個城市中 1493 間不同酒店的評價。 

使用 Python、酒店評價資料集和 NLTK 的情感分析，你可以找出：

* 評價中最常用的字詞和詞組是甚麼？
<em> 酒店的官方 </em>標籤<em> 是否與評分相關 (例如，某間酒店的負面評價是否較多來自  </em>帶小孩的家庭<em> 而非 </em>單獨旅客<em>, 或許表示酒店較適合 </em>單獨旅客*?)
* NLTK 的情感分數是否與酒店評價者的數值評分「一致」？

#### 資料集

讓我們探索你已下載並儲存在本機的資料集。使用 VS Code 等編輯器，甚至 Excel，開啟檔案。

資料集的標題如下：

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, 標籤, days_since_review, 緯度, 經度*

以下按類別分組，可能會較容易檢視： 
##### 酒店欄位

* `Hotel_Name`, `Hotel_Address`, `lat` (緯度), `lng` (經度)
  * 使用 *lat* 和 *lng* 你可以用 Python 繪製地圖，顯示酒店的位置 (或許可以用顏色區分正面和負面評價)
  * Hotel_Address 對我們來說並無明顯用途，我們可能會改用國家名稱，方便排序和搜尋

<strong>酒店綜合評價欄位</strong>

* `Average_Score`
  <em> 根據資料集建立者的說明，此欄位是酒店的 </em>平均分數，根據過去一年內的最新評價計算*. 這種計算分數的方法似乎不太尋常，但這是擷取所得的資料，所以目前我們姑且照單全收。 
  
  ✅ 根據這份資料中的其他欄位，你能想到另一種計算平均分數的方法嗎？

* `Total_Number_of_Reviews`
  * 這間酒店收到的評價總數——但不清楚 (除非編寫一些程式碼，否則) 無法確定這是否指資料集中的評價。
* `Additional_Number_of_Scoring`
  * 這表示評價者給了分數，但沒有寫下正面或負面評價

<strong>評價欄位</strong>

- `Reviewer_Score`
  - 這是一個數值，最多有一位小數，介乎最低值 2.5 和最高值 10 之間
  - 資料沒有解釋為甚麼最低分數是 2.5
- `Negative_Review`
  - 如果評價者沒有寫任何內容，此欄位會顯示 "<strong>沒有負面評價</strong>"
  - 請注意，評價者可能會在負面評價欄位寫下正面評價 (例如：「這間酒店沒有任何不好的地方」)
- `Review_Total_Negative_Word_Counts`
  - 負面字詞數目越多，分數越低 (但未有檢查情感傾向)
- `Positive_Review`
  - 如果評價者沒有寫任何內容，此欄位會顯示 "<strong>沒有正面評價</strong>"
  - 請注意，評價者可能會在正面評價欄位寫下負面評價 (例如：「這間酒店完全沒有任何好的地方」)
- `Review_Total_Positive_Word_Counts`
  - 正面字詞數目越多，分數越高 (但未有檢查情感傾向)
- `Review_Date` 以及 `days_since_review`
  - 評價亦可套用新舊程度的衡量方式 (較舊的評價未必如較新的評價準確，因為酒店管理層可能已更換、進行過翻新，或增設了泳池等)
- `Tags`
  - 這些是評價者可以選擇的簡短描述，用來說明自己是哪類住客 (例如獨自出遊或與家人同行)、入住的房間類型、住宿時長，以及提交評價時所用的方式。 
  - 可惜，使用這些標籤會帶來問題；請參閱下文討論其用途的部分

<strong>評價者欄位</strong>

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - 例如，若你能確定發表過數百則評價的活躍評價者更常給予負面評價而非正面評價，這或許可成為推薦模型的一項因素。不過，每則評價的評價者都沒有以唯一代碼識別，因此無法將其連結至一組評價。共有 30 位評價者發表了 100 則或以上評價，但難以看出這如何有助推薦模型。
- `Reviewer_Nationality`
  - 有人可能認為，某些國籍的人因為民族傾向而較常給予正面或負面評價。建構模型時，應小心避免把這類以軼事為依據的觀點納入其中。這些是基於國籍的 (有時甚至是種族) 刻板印象；每位評價者都是根據自身經歷撰寫評價的個體。其看法可能受多種因素影響，例如過往入住酒店的經驗、旅程距離，以及個人性情。若認為評價者的國籍是其評分的原因，實在難以成立。

##### 例子

| 平均分數 | 評價總數 | 評價者分數 | 負面 <br />評價                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | 正面評價                 | 標籤                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | 這裏目前不是酒店，而是建築工地。我長途跋涉後在房間休息和工作，從清晨到整天都受到無法接受的建築噪音騷擾。旁邊的房間整天有人施工，例如使用風炮。我要求換房，但沒有安靜的房間可以安排。更糟的是，我被多收了費用。我因為要趕很早的航班，在晚上退房並收到正確的帳單。一天後，酒店未經我同意再次收費，超出預訂價格。這地方糟透了。別訂這裏來折磨自己 | 甚麼都沒有。糟透了，別來 | 商務旅程                                伴侶 標準雙人房 入住 2 晚 |

如你所見，這位住客在這間酒店住得並不愉快。酒店的平均分數不低，有 7.8 分和 1945 則評價，但這位評價者只給了 2.5 分，並寫了 115 個字，詳述住宿體驗有多差。如果他們在 Positive_Review 欄位中甚麼也沒寫，你可能會推斷住宿沒有任何值得稱讚之處；但他們寫了 7 個字作警告。如果我們只計算字數，而不理會字詞的意思或情感，便可能扭曲對評價者意圖的理解。奇怪的是，他們給了 2.5 分，令人費解：既然住宿體驗如此糟糕，為甚麼還要給分？仔細檢視資料集便會發現，最低分數是 2.5，而非 0。最高分數是 10。

##### 標籤

如上所述，乍看之下，使用標籤來 `Tags` 分類資料似乎很合理。可惜，這些標籤並未標準化，意思是同一間酒店可能會有以下選項： <em>單人房</em>, <em>雙床房</em>, 和 <em>雙人房</em>, 但另一間酒店的選項卻是： <em>豪華單人房</em>, <em>經典大床房</em>, 和 <em>行政特大床房</em>. 這些可能是同一類房間，但變化實在太多，於是便要選擇：

1. 嘗試將所有用詞統一成同一標準。這非常困難，因為每種情況應如何轉換並不清楚 (例如， <em>經典單人房</em> 對應 <em>單人房</em> 但 *高級大床房，附庭園或城市景觀* 就難以對應得多)

1. 我們可以採用 NLP 方法，計算某些詞語的出現頻率，例如 <em>獨自出遊</em>, <em>商務旅客</em>, 或 <em>帶年幼子女的家庭</em> 在每間酒店的相關標籤中出現的頻率，並將其納入推薦考量  

標籤通常 (但並非總是) 以單一欄位呈現，內含 5 至 6 個以逗號分隔的值，依次對應 <em>旅程類型</em>, <em>住客類型</em>, <em>房間類型</em>, <em>住宿晚數</em>, 以及 <em>提交評價時所用的裝置類型</em>. 不過，由於部分評價者沒有填寫每個欄位 (可能會留空其中一項)，所以各值的次序未必相同。

舉例來說，看看 <em>團體類型</em>. 在 `Tags` 欄位中有 1025 種不同的值，可惜只有部分是指團體 (有些指的是房間類型等。)如果只篩選提到家庭的項目，結果中會有很多 <em>家庭房</em> 類型的結果。如果也包括 <em>帶</em>, 這個詞，即計算 *帶……的家庭* 這些值，結果會好得多；515,000 個結果中，超過 80,000 個包含「帶年幼子女的家庭」或「帶年長子女的家庭」這些詞組。

這表示標籤欄位並非完全毫無用處，但要花些工夫才能善用。

##### 酒店平均分數

資料集中有一些我無法解釋的異常或差異，現列出來讓你在建立模型時留意。如果你能找出原因，請在討論區告訴我們。!

資料集包含以下與平均分數及評價數量相關的欄位： 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

這個資料集中評價數量最多的單一酒店是 *Britannia International Hotel Canary Wharf* 有 4789 則評價，佔 515,000 則評價中的一部分。但如果我們查看這間酒店的 `Total_Number_of_Reviews` 值，會發現是 9086。你可能會推斷，還有許多沒有評價的分數，因此或許應把 `Additional_Number_of_Scoring` 欄位的值也加進去。該值是 2682，與 4789 相加得 7,471，仍比 `Total_Number_of_Reviews`. 

少 1615。 `Average_Score` 如果你查看 "*欄位，可能會推斷這是資料集中評價的平均分數，但 Kaggle 的說明是：*". 根據過去一年內的最新評價計算酒店平均分數 (這似乎不太有用，但我們可以根據資料集中的評價分數自行計算平均值。以同一間酒店為例，酒店平均分數列為 7.1，但計算所得的 <em>評價者平均分數</em> 在) 資料集中 `Additional_Number_of_Scoring` 是 6.8。這個數值很接近，但並不相同；我們只能猜測 `Average_Score`, `Additional_Number_of_Scoring` 評價 `Total_Number_of_Reviews` 令平均分數升至 7.1。可惜，無法測試或證明這個推斷，因此很難使用或信任

和 `Average_Score` 等資料，尤其當它們是根據我們沒有的資料計算，或指向我們沒有的資料時。 

令事情更加複雜的是，評價數量第二多的酒店，計算所得的平均分數是 8.12，而資料集列出的 (是 8.1。這個正確分數只是巧合，還是第一間酒店出現了差異？) 假設這間酒店可能是異常值，而大部分數值或許都能吻合 (但有些數值因某些原因不吻合) 我們下一步會編寫一個簡短程式，探索資料集中的數值，並判斷這些數值應如何使用

> 🚨 注意事項
>
> 使用這個資料集時，你會編寫程式碼，從文字計算出某些結果，而毋須親自閱讀或分析文字。這就是 NLP 的核心：毋須由人親自處理，便能解讀意思或情感。不過，你可能會讀到一些負面評論。我建議你不要這樣做，因為沒有必要。有些評論很無聊，或是對酒店作出無關痛癢的負面評價，例如「天氣不太好」，但這並非酒店，甚至任何人所能控制的事。不過，有些評論也有陰暗的一面。有時，負面評論帶有種族歧視、性別歧視或年齡歧視。這固然令人遺憾，但從公開網站擷取的資料集中出現這些內容，亦在意料之內。有些評論者會留下令人反感、不安或難受的評論。與其親自閱讀後感到難受，不如讓程式碼衡量這些評論的情感。話雖如此，撰寫這類內容的人只是少數，但他們確實存在。 

## 練習 - 資料探索
### 載入資料

用肉眼查看資料已經足夠，現在你會編寫一些程式碼並找出答案! 本節會使用 pandas 程式庫。你的首要任務是確保自己能夠載入和讀取 CSV 資料。pandas 程式庫提供快速的 CSV 載入器，載入結果會放入資料框，就如之前的課堂所示。我們要載入的 CSV 有超過五十萬列，但只有 17 個欄位。pandas 提供許多強大的方式，讓你操作資料框，包括對每一列執行運算。 

由本課開始，內容會包括程式碼片段、部分程式碼說明，以及對結果含意的討論。請使用隨附的 _notebook.ipynb_ 編寫程式碼。

先從載入你會使用的資料檔案開始：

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

資料載入後，我們便可以對它執行一些操作。接下來的部分，請把這段程式碼保留在程式最上方。

## 探索資料

在這個例子中，資料已經 <em>清理</em>, 即代表資料已準備好可供使用，而且不含其他語言的字元，因此不會令預期只處理英文字元的演算法出錯。 

✅ 你可能需要先處理資料並調整格式，才能套用 NLP 技術，但這次不用。如果你需要處理非英文字元，會怎樣做？

花點時間確認資料載入後，你能用程式碼探索資料。很容易會想集中查看 `Negative_Review` 和 `Positive_Review` 欄位。這些欄位填滿了自然語言文字，供你的 NLP 演算法處理。不過，等等! 在開始進行 NLP 和情感分析之前，你應先按照以下程式碼操作，確認資料集所提供的數值是否與你使用 pandas 計算出的數值相符。

## 資料框操作

本課的第一項任務，是編寫程式碼檢查資料框，確認以下陳述是否正確 (而不修改資料).

> 與許多程式設計任務一樣，完成這項任務的方法有很多，但建議你採用最簡單、最容易的方法，尤其是這樣日後重新閱讀程式碼時會更容易理解。對於資料框而言，其 API 相當全面，通常都能找到有效率的方法來完成你想做的事。

請把以下問題視為編碼任務，試着在不查看解答的情況下作答。 

1. 列印你剛載入的資料框的 <em>形狀</em> 。 (形狀即列數和欄數)
2. 計算評論者國籍的出現次數：
   1. 欄位有多少個不同的值 `Reviewer_Nationality` 這些值是甚麼？
   2. 資料集中最常見的評論者國籍是甚麼 (列印國家和評論數目)?
   3. 接下來出現頻率最高的 10 個國籍是甚麼？各自的出現次數是多少？
3. 十大評論者國籍各自最常被評論的酒店是甚麼？
4. 每間酒店有多少則評論 (酒店的出現次數) 在資料集中是多少？
5. 雖然資料集中每間酒店都有一個 `Average_Score` 欄位，但你亦可以計算平均分 (即計算資料集中每間酒店所有評論者評分的平均值)。在資料框中新增一個欄位，欄位標題為 `Calc_Average_Score` 並填入計算出的平均值。 
6. 有沒有酒店的 (四捨五入至小數點後一位的分數) `Average_Score` 相同？ `Calc_Average_Score`?
   1. 試着編寫一個 Python 函式，接收一個 Series (列) 作為引數，並比較其中的值；如果值不相同，就列印訊息。然後使用 `.apply()` 方法，將該函式套用到每一列。
7. 計算並列印欄位值為「No Negative」的列數 `Negative_Review` 的值 
8. 計算並列印欄位值為「No Positive」的列數 `Positive_Review` 的值
9. 計算並列印欄位值為「No Positive」的列數 `Positive_Review` 的值 <strong>和</strong> `Negative_Review` 值
### 程式碼解答

1. 列印你剛載入的資料框的 <em>形狀</em> 。 (形狀即列數和欄數)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. 計算評論者國籍的出現次數：

   1. 欄位有多少個不同的值 `Reviewer_Nationality` 這些值是甚麼？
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

   3. 接下來出現頻率最高的 10 個國籍是甚麼？各自的出現次數是多少？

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

3. 十大評論者國籍各自最常被評論的酒店是甚麼？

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

4. 每間酒店有多少則評論 (酒店的出現次數) 在資料集中是多少？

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
   
   你可能會留意到 <em>在資料集中計算出的</em> 結果與 `Total_Number_of_Reviews`中的數值並不相符。無法確定資料集中的數值代表酒店的評論總數但未有全部擷取，還是來自其他計算方式。 `Total_Number_of_Reviews` 由於這一點不明確，因此模型不會使用

5. 雖然資料集中每間酒店都有一個 `Average_Score` 欄位，但你亦可以計算平均分 (即計算資料集中每間酒店所有評論者評分的平均值)。在資料框中新增一個欄位，欄位標題為 `Calc_Average_Score` 並填入計算出的平均值。列印欄位 `Hotel_Name`, `Average_Score`和 `Calc_Average_Score`.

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

   你可能也會好奇 `Average_Score` 這個值是甚麼，以及為甚麼它有時會與計算出的平均分不同。由於我們無法得知為甚麼有些數值相符，有些卻有差異，在這種情況下，最穩妥的做法是使用現有的評論評分自行計算平均值。話雖如此，兩者的差異通常很小；以下是資料集平均值與計算平均值之間差異最大的酒店：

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

   只有 1 間酒店的評分差異大於 1，因此我們大概可以忽略這項差異，改用計算出的平均分。

6. 計算並列印欄位值為「No Negative」的列數 `Negative_Review` 的值 

7. 計算並列印欄位值為「No Positive」的列數 `Positive_Review` 的值

8. 計算並列印欄位值為「No Positive」的列數 `Positive_Review` 的值 <strong>和</strong> `Negative_Review` 值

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

另一種不用 Lambda 計算項目數的方法，是使用 sum 計算列數：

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

   你可能已留意到，有 127 列的 `Negative_Review` 和 `Positive_Review` 欄位分別同時有「No Negative」和「No Positive」的值。這表示評論者給了酒店數字評分，但沒有撰寫正面或負面評論。幸好這類列數量不多 (127 列，佔 515738 列的 0.02%)，所以它們大概不會令模型或結果偏向任何特定方向。不過，你可能沒想到評論資料集會有沒有評論的列，因此值得探索資料，找出這類列。

現在你已探索過資料集，下一課會篩選資料並加入一些情感分析。

---
## 🚀挑戰

正如之前的課堂所示，本課說明在對資料執行操作之前，充分了解資料及其特性有多重要。尤其是以文字為本的資料，更需要仔細檢視。深入探究各種文字內容豐富的資料集，看看能否找出可能令模型產生偏差或令情感分析結果偏斜的地方。 

## [課後測驗](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## 複習與自學

參加 [這個 NLP 學習路徑](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) 了解建立語音及文字內容豐富的模型時可以嘗試使用哪些工具。

## 作業 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**免責聲明**：
本文件由 AI 翻譯服務 [Co-op Translator](https://github.com/Azure/co-op-translator) 翻譯而成。雖然我們致力於確保準確性，但請注意，機器自動翻譯可能包含錯誤或不準確之處。原始文件的母語版本應被視為權威來源。對於重要資訊，建議進行專業人工翻譯。我們不對因使用本翻譯而產生的任何誤解或誤釋承擔責任。
<!-- CO-OP TRANSLATOR DISCLAIMER END -->