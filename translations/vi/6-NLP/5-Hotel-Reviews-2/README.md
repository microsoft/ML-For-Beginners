# Phân tích cảm xúc từ đánh giá khách sạn

Giờ đây, sau khi đã tìm hiểu chi tiết về tập dữ liệu, đã đến lúc lọc các cột rồi sử dụng kỹ thuật NLP trên tập dữ liệu để khám phá những thông tin mới về các khách sạn.

## [Câu đố trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Các thao tác lọc và phân tích cảm xúc

Có lẽ bạn đã nhận thấy tập dữ liệu có một vài vấn đề. Một số cột chứa thông tin vô ích, còn một số cột khác có vẻ không chính xác. Nếu chúng chính xác thì cũng không rõ chúng được tính như thế nào, và bạn không thể tự tính toán để kiểm chứng độc lập các câu trả lời.

## Bài tập: xử lý thêm một chút dữ liệu

Làm sạch dữ liệu thêm một chút. Thêm các cột sẽ hữu ích về sau, thay đổi giá trị trong một số cột khác và xóa hoàn toàn một số cột nhất định.

1. Xử lý các cột ban đầu

   1. Xóa `lat` và `lng`

   2. Thay thế `Hotel_Address` các giá trị bằng những giá trị sau (nếu địa chỉ có tên thành phố và quốc gia giống nhau, hãy đổi thành chỉ còn thành phố và quốc gia).

      Đây là các thành phố và quốc gia duy nhất trong tập dữ liệu:

      Amsterdam, Hà Lan

      Barcelona, Tây Ban Nha

      London, Vương quốc Anh

      Milan, Ý

      Paris, Pháp

      Vienna, Áo 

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

      Giờ đây, bạn có thể truy vấn dữ liệu ở cấp quốc gia:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Hà Lan |    105     |
      | Barcelona, Tây Ban Nha       |    211     |
      | London, Vương quốc Anh |    400     |
      | Milan, Ý           |    162     |
      | Paris, Pháp          |    458     |
      | Vienna, Áo        |    158     |

2. Xử lý các cột đánh giá tổng hợp về khách sạn

  1. Xóa `Additional_Number_of_Scoring`

  1. Thay thế `Total_Number_of_Reviews` bằng tổng số bài đánh giá về khách sạn đó thực sự có trong tập dữ liệu 

  1. Thay thế `Average_Score` bằng điểm số do chúng ta tự tính

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Xử lý các cột đánh giá

   1. Xóa `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` và `days_since_review`

   2. Giữ lại `Reviewer_Score`, `Negative_Review`, và `Positive_Review` ở nguyên trạng,
     
   3. Giữ lại `Tags` tạm thời

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Xử lý các cột về người đánh giá

  1. Xóa `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Giữ lại `Reviewer_Nationality`

### Các cột thẻ

Cột `Tag` có vấn đề vì đây là một danh sách (ở dạng văn bản) được lưu trong cột. Rất tiếc, thứ tự và số lượng các mục con trong cột này không phải lúc nào cũng giống nhau. Con người khó xác định được các cụm từ phù hợp cần quan tâm, vì có 515.000 hàng và 1.427 khách sạn, mỗi khách sạn lại có các lựa chọn hơi khác nhau mà người đánh giá có thể chọn. Đây là lúc NLP phát huy thế mạnh. Bạn có thể quét văn bản để tìm những cụm từ phổ biến nhất và đếm chúng.

Rất tiếc, chúng ta không quan tâm đến các từ đơn lẻ mà quan tâm đến các cụm từ gồm nhiều từ (ví dụ *Chuyến công tác*). Việc chạy thuật toán phân phối tần suất cụm từ gồm nhiều từ trên lượng dữ liệu lớn như vậy (6.762.646 từ) có thể mất một khoảng thời gian khổng lồ, nhưng nếu chưa xem dữ liệu thì có vẻ đây là chi phí cần thiết. Đây là lúc phân tích dữ liệu khám phá trở nên hữu ích, vì bạn đã xem qua một mẫu các thẻ như `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , bạn có thể bắt đầu đặt câu hỏi liệu có thể giảm đáng kể lượng xử lý cần thực hiện hay không. May mắn là có thể, nhưng trước tiên bạn cần làm theo một vài bước để xác định những thẻ cần quan tâm.

### Lọc thẻ

Hãy nhớ rằng mục tiêu của tập dữ liệu là bổ sung thông tin cảm xúc và các cột giúp bạn chọn khách sạn tốt nhất (cho bản thân hoặc có thể cho khách hàng giao cho bạn nhiệm vụ tạo bot đề xuất khách sạn). Bạn cần tự hỏi liệu các thẻ có hữu ích trong tập dữ liệu cuối cùng hay không. Dưới đây là một cách diễn giải (nếu cần tập dữ liệu vì những lý do khác thì có thể giữ lại các thẻ khác/trong tập lựa chọn):

1. Loại chuyến đi có liên quan và nên được giữ lại
2. Loại nhóm khách là yếu tố quan trọng và nên được giữ lại
3. Loại phòng, phòng suite hoặc studio mà khách đã ở không liên quan (vì về cơ bản khách sạn nào cũng có các loại phòng giống nhau)
4. Thiết bị dùng để gửi đánh giá không liên quan
5. Số đêm người đánh giá đã lưu trú *có thể* liên quan nếu bạn cho rằng thời gian lưu trú dài hơn đồng nghĩa với việc họ thích khách sạn hơn, nhưng suy luận này khá khiên cưỡng và có lẽ không liên quan

Tóm lại, **hãy giữ lại 2 loại thẻ và xóa các loại còn lại**.

Trước tiên, bạn không nên đếm thẻ cho đến khi chúng có định dạng phù hợp hơn, tức là cần xóa dấu ngoặc vuông và dấu ngoặc kép. Có thể thực hiện theo nhiều cách, nhưng bạn nên chọn cách nhanh nhất vì xử lý nhiều dữ liệu có thể mất nhiều thời gian. May mắn là pandas có cách đơn giản để thực hiện từng bước này.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Mỗi thẻ sẽ trở thành một thứ như sau: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Tiếp theo, ta gặp một vấn đề. Một số bài đánh giá, hay hàng, có 5 cột, một số có 3, một số có 6. Đây là kết quả của cách tạo tập dữ liệu và khó khắc phục. Bạn muốn đếm tần suất của từng cụm từ, nhưng thứ tự của chúng khác nhau trong mỗi bài đánh giá, nên kết quả đếm có thể không chính xác và khách sạn có thể không được gán một thẻ đáng lẽ phải có.

Thay vào đó, bạn sẽ tận dụng thứ tự khác nhau này, vì mỗi thẻ gồm nhiều từ và được phân cách bằng dấu phẩy! Cách đơn giản nhất là tạo 6 cột tạm thời, mỗi thẻ được chèn vào cột tương ứng với thứ tự của nó trong thẻ. Sau đó, bạn có thể gộp 6 cột thành một cột lớn rồi chạy phương thức `value_counts()` trên cột thu được. Khi in ra, bạn sẽ thấy có 2.428 thẻ riêng biệt. Dưới đây là một mẫu nhỏ:

| Thẻ                            | Số lượng  |
| ------------------------------ | ------ |
| Chuyến đi nghỉ dưỡng                   | 417778 |
| Gửi từ thiết bị di động | 307640 |
| Cặp đôi                         | 252294 |
| Lưu trú 1 đêm                 | 193645 |
| Lưu trú 2 đêm                | 133937 |
| Khách đi một mình                  | 108545 |
| Lưu trú 3 đêm                | 95821  |
| Chuyến công tác                  | 82939  |
| Nhóm                          | 65392  |
| Gia đình có con nhỏ     | 61015  |
| Lưu trú 4 đêm                | 47817  |
| Phòng đôi                    | 35207  |
| Phòng đôi tiêu chuẩn           | 32248  |
| Phòng đôi cao cấp           | 31393  |
| Gia đình có con lớn     | 26349  |
| Phòng đôi hạng sang             | 24823  |
| Phòng đôi hoặc phòng 2 giường đơn            | 22393  |
| Lưu trú 5 đêm                | 20845  |
| Phòng đôi hoặc phòng 2 giường đơn tiêu chuẩn   | 17483  |
| Phòng đôi cổ điển            | 16989  |
| Phòng đôi hoặc phòng 2 giường đơn cao cấp   | 13570  |
| 2 phòng                        | 12393  |

Một số thẻ phổ biến như `Submitted from a mobile device` không có ích với chúng ta, vì vậy có thể nên xóa chúng trước khi đếm số lần xuất hiện của cụm từ. Tuy nhiên, thao tác này rất nhanh nên bạn có thể giữ lại và bỏ qua chúng.

### Xóa các thẻ về thời gian lưu trú

Xóa các thẻ này là bước 1, giúp giảm nhẹ tổng số thẻ cần xem xét. Lưu ý rằng bạn không xóa chúng khỏi tập dữ liệu, mà chỉ loại chúng khỏi các giá trị được tính/giữ lại trong tập dữ liệu đánh giá.

| Thời gian lưu trú   | Số lượng  |
| ---------------- | ------ |
| Lưu trú 1 đêm   | 193645 |
| Lưu trú 2 đêm | 133937 |
| Lưu trú 3 đêm  | 95821  |
| Lưu trú 4 đêm | 47817  |
| Lưu trú 5 đêm  | 20845  |
| Lưu trú 6 đêm | 9776   |
| Lưu trú 7 đêm  | 7399   |
| Lưu trú 8 đêm | 2502   |
| Lưu trú 9 đêm  | 1293   |
| ...              | ...    |

Có rất nhiều loại phòng, phòng suite, studio, căn hộ, v.v. Chúng đều có ý nghĩa gần như giống nhau và không liên quan đến bạn, vì vậy hãy loại chúng khỏi các mục cần xem xét.

| Loại phòng                  | Số lượng |
| ----------------------------- | ----- |
| Phòng đôi                   | 35207 |
| Phòng đôi tiêu chuẩn         | 32248 |
| Phòng đôi cao cấp          | 31393 |
| Phòng đôi hạng sang           | 24823 |
| Phòng đôi hoặc phòng 2 giường đơn           | 22393 |
| Phòng đôi hoặc phòng 2 giường đơn tiêu chuẩn | 17483 |
| Phòng đôi cổ điển           | 16989 |
| Phòng đôi hoặc phòng 2 giường đơn cao cấp | 13570 |

Cuối cùng, và đây là điều đáng mừng (vì việc này không cần xử lý nhiều), bạn sẽ còn lại những *thẻ* hữu ích sau đây:

| Thẻ                                           | Số lượng  |
| --------------------------------------------- | ------ |
| Chuyến đi nghỉ dưỡng                                  | 417778 |
| Cặp đôi                                        | 252294 |
| Khách đi một mình                                | 108545 |
| Chuyến công tác                                 | 82939  |
| Nhóm (kết hợp với Du khách cùng bạn bè) | 67535  |
| Gia đình có con nhỏ                    | 61015  |
| Gia đình có con lớn                   | 26349  |
| Có thú cưng                                   | 1405   |

Bạn có thể lập luận rằng `Travellers with friends` cũng giống như `Group` ít nhiều, và cũng hợp lý nếu gộp hai loại này lại như trên. Mã để xác định các thẻ phù hợp nằm trong [sổ tay Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Bước cuối cùng là tạo các cột mới cho từng thẻ này. Sau đó, với mỗi hàng đánh giá, nếu `Tag` cột khớp với một trong các cột mới thì thêm số 1, nếu không thì thêm số 0. Kết quả cuối cùng sẽ cho biết số người đánh giá chọn khách sạn này (tính tổng thể) cho mục đích như công tác hay nghỉ dưỡng, hoặc mang theo thú cưng; đây là thông tin hữu ích khi đề xuất khách sạn.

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

### Lưu tệp của bạn

Cuối cùng, hãy lưu tập dữ liệu hiện tại với tên mới.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Các thao tác phân tích cảm xúc

Trong phần cuối này, bạn sẽ áp dụng phân tích cảm xúc cho các cột đánh giá và lưu kết quả vào một tập dữ liệu.

## Bài tập: tải và lưu dữ liệu đã lọc

Lưu ý rằng giờ đây bạn đang tải tập dữ liệu đã lọc được lưu ở phần trước, **chứ không phải** tập dữ liệu ban đầu.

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

### Xóa từ dừng

Nếu chạy Phân tích cảm xúc trên các cột đánh giá Tiêu cực và Tích cực, quá trình này có thể mất nhiều thời gian. Thử nghiệm trên một máy tính xách tay mạnh, có CPU nhanh, mất 12–14 phút tùy theo thư viện phân tích cảm xúc được sử dụng. Đó là (một khoảng thời gian) khá dài, vì vậy đáng để tìm hiểu xem có thể tăng tốc quá trình này hay không. 

Xóa từ dừng, tức các từ tiếng Anh phổ biến không làm thay đổi cảm xúc của câu, là bước đầu tiên. Việc xóa chúng sẽ giúp phân tích cảm xúc chạy nhanh hơn mà không làm giảm độ chính xác (vì các từ dừng không ảnh hưởng đến cảm xúc nhưng lại làm chậm quá trình phân tích). 

Bài đánh giá tiêu cực dài nhất có 395 từ, nhưng sau khi xóa từ dừng thì chỉ còn 195 từ.

Xóa từ dừng cũng là thao tác nhanh: xóa từ dừng khỏi 2 cột đánh giá với hơn 515.000 hàng chỉ mất 3,3 giây trên thiết bị thử nghiệm. Tùy thuộc vào tốc độ CPU, RAM, việc thiết bị có SSD hay không và một số yếu tố khác, quá trình này có thể mất nhiều hoặc ít thời gian hơn một chút. Vì thao tác này tương đối nhanh, nên nếu nó giúp giảm thời gian phân tích cảm xúc thì rất đáng thực hiện.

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

### Thực hiện phân tích cảm xúc

Giờ đây, bạn nên tính toán kết quả phân tích cảm xúc cho cả cột đánh giá tiêu cực lẫn tích cực, rồi lưu kết quả vào 2 cột mới. Bạn sẽ đánh giá kết quả phân tích cảm xúc bằng cách so sánh với điểm số của người đánh giá cho cùng bài đánh giá. Ví dụ, nếu mô hình phân tích cảm xúc cho rằng bài đánh giá tiêu cực có cảm xúc ở mức 1 (cực kỳ tích cực) và bài đánh giá tích cực cũng có mức cảm xúc là 1, nhưng người đánh giá lại cho khách sạn điểm thấp nhất có thể, thì hoặc nội dung đánh giá không khớp với điểm số, hoặc công cụ phân tích cảm xúc không nhận diện chính xác cảm xúc. Bạn nên dự đoán rằng một số điểm cảm xúc sẽ hoàn toàn sai, và thường có thể giải thích được. Chẳng hạn, bài đánh giá có thể đầy mỉa mai: "Dĩ nhiên là tôi RẤT THÍCH ngủ trong một căn phòng không có hệ thống sưởi", nhưng công cụ phân tích cảm xúc lại cho rằng đó là cảm xúc tích cực, dù người đọc sẽ hiểu đây là lời mỉa mai. 

NLTK cung cấp nhiều công cụ phân tích cảm xúc khác nhau để bạn tìm hiểu; bạn có thể thay thế chúng và xem công cụ nào cho kết quả chính xác hơn. Ở đây sử dụng công cụ phân tích cảm xúc VADER.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Mô hình dựa trên quy tắc gọn nhẹ để phân tích cảm xúc trong văn bản mạng xã hội. Hội nghị Quốc tế lần thứ Tám về Nhật ký web và Mạng xã hội (ICWSM-14). Ann Arbor, MI, tháng 6 năm 2014.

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

Ở phần sau của chương trình, khi đã sẵn sàng tính toán cảm xúc, bạn có thể áp dụng phương pháp này cho từng bài đánh giá như sau:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Việc này mất khoảng 120 giây trên máy tính của tôi, nhưng thời gian sẽ khác nhau tùy từng máy. Nếu muốn in kết quả ra và xem cảm xúc có khớp với bài đánh giá hay không:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Việc cuối cùng cần làm với tệp trước khi sử dụng nó trong thử thách là lưu tệp lại! Bạn cũng nên cân nhắc sắp xếp lại tất cả các cột mới để chúng dễ thao tác hơn (đây chỉ là thay đổi mang tính hình thức để con người dễ đọc).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Bạn nên chạy toàn bộ mã trong [sổ tay phân tích](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (sau khi chạy [sổ tay lọc dữ liệu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) để tạo ra tệp Hotel_Reviews_Filtered.csv).

Tóm lại, các bước là:

1. Tệp bộ dữ liệu gốc **Hotel_Reviews.csv** được khám phá trong bài học trước bằng [sổ tay khám phá dữ liệu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv được lọc bằng [sổ tay lọc dữ liệu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) tạo ra **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv được xử lý bằng [sổ tay phân tích cảm xúc](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) tạo ra **Hotel_Reviews_NLP.csv**
4. Sử dụng Hotel_Reviews_NLP.csv trong Thử thách NLP bên dưới

### Kết luận

Khi bắt đầu, bạn có một bộ dữ liệu gồm các cột và dữ liệu, nhưng không phải tất cả đều có thể được xác minh hoặc sử dụng. Bạn đã khám phá dữ liệu, lọc bỏ những gì không cần thiết, chuyển đổi các thẻ thành thông tin hữu ích, tự tính các giá trị trung bình, thêm một số cột cảm xúc và hy vọng đã học được những điều thú vị về cách xử lý văn bản tự nhiên.

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Thử thách

Giờ đây, khi đã phân tích cảm xúc cho bộ dữ liệu, hãy xem bạn có thể vận dụng những chiến lược đã học trong chương trình này (chẳng hạn như phân cụm?) để xác định các xu hướng liên quan đến cảm xúc. 

## Ôn tập & Tự học

Hãy xem [mô-đun Learn này](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) để tìm hiểu thêm và sử dụng các công cụ khác nhau nhằm khám phá cảm xúc trong văn bản.
## Bài tập 

[Hãy thử một bộ dữ liệu khác](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->