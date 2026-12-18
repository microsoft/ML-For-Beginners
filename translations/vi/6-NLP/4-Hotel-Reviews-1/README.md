# Phân tích cảm xúc từ các bài đánh giá khách sạn - xử lý dữ liệu

Trong phần này, bạn sẽ sử dụng các kỹ thuật ở những bài học trước để thực hiện một số phân tích dữ liệu khám phá trên một tập dữ liệu lớn. Sau khi hiểu rõ công dụng của các cột khác nhau, bạn sẽ học cách: 

- loại bỏ các cột không cần thiết
- tính toán một số dữ liệu mới dựa trên các cột hiện có
- lưu tập dữ liệu thu được để sử dụng trong thử thách cuối cùng

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Giới thiệu

Đến giờ, bạn đã biết dữ liệu văn bản khác dữ liệu dạng số như thế nào. Nếu đó là văn bản do con người viết hoặc nói, ta có thể phân tích để tìm ra các mẫu, tần suất, cảm xúc và ý nghĩa. Bài học này sẽ đưa bạn đến với một tập dữ liệu thực tế và một thử thách thực tế: **[Dữ liệu 515K bài đánh giá khách sạn ở châu Âu](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** và đi kèm với [giấy phép CC0: Phạm vi công cộng](https://creativecommons.org/publicdomain/zero/1.0/). Dữ liệu được thu thập từ các nguồn công khai trên Booking.com. Người tạo tập dữ liệu là Jiashen Liu.

### Chuẩn bị

Bạn sẽ cần:

* Khả năng chạy các sổ tay .ipynb bằng Python 3
* pandas
* NLTK, [bạn nên cài đặt thư viện này trên máy](https://www.nltk.org/install.html)
* Tập dữ liệu có trên Kaggle [Dữ liệu 515K bài đánh giá khách sạn ở châu Âu](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Tập dữ liệu có dung lượng khoảng 230 MB sau khi giải nén. Hãy tải xuống thư mục gốc `/data` được dùng cho các bài học NLP này.

## Phân tích dữ liệu khám phá

Thử thách này giả định rằng bạn đang xây dựng một bot đề xuất khách sạn bằng cách sử dụng phân tích cảm xúc và điểm đánh giá của khách. Tập dữ liệu bạn sẽ sử dụng bao gồm các bài đánh giá về 1493 khách sạn khác nhau tại 6 thành phố. 

Sử dụng Python, tập dữ liệu đánh giá khách sạn và phân tích cảm xúc của NLTK, bạn có thể tìm hiểu:

* Những từ và cụm từ nào được dùng thường xuyên nhất trong các bài đánh giá?
* Liệu các *thẻ* chính thức mô tả khách sạn có tương quan với điểm đánh giá không (ví dụ, liệu các bài đánh giá tiêu cực hơn về một khách sạn cụ thể có đến từ  *Gia đình có con nhỏ* nhiều hơn so với *Khách du lịch đi một mình*, có lẽ cho thấy khách sạn phù hợp hơn với *Khách du lịch đi một mình*?)
* Điểm cảm xúc của NLTK có “đồng thuận” với điểm số mà người đánh giá khách sạn đưa ra không?

#### Tập dữ liệu

Hãy khám phá tập dữ liệu bạn đã tải xuống và lưu trên máy. Mở tệp bằng trình soạn thảo như VS Code hoặc thậm chí Excel.

Các tiêu đề trong tập dữ liệu như sau:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Dưới đây là các tiêu đề được nhóm lại theo cách có thể dễ xem xét hơn: 
##### Các cột về khách sạn

* `Hotel_Name`, `Hotel_Address`, `lat` (vĩ độ), `lng` (kinh độ)
  * Sử dụng *lat* và *lng* bạn có thể dùng Python để vẽ bản đồ thể hiện vị trí các khách sạn (và có thể tô màu theo các bài đánh giá tích cực và tiêu cực)
  * Hotel_Address không có vẻ hữu ích với chúng ta, và có lẽ ta sẽ thay thế bằng tên quốc gia để dễ sắp xếp và tìm kiếm hơn

**Các cột đánh giá tổng quan về khách sạn**

* `Average_Score`
  * Theo người tạo tập dữ liệu, cột này là *điểm trung bình của khách sạn, được tính dựa trên bình luận mới nhất trong năm vừa qua*. Đây có vẻ là một cách tính điểm khá lạ, nhưng đó là dữ liệu được thu thập, nên hiện tại ta có thể tạm chấp nhận. 
  
  ✅ Dựa trên các cột khác trong dữ liệu này, bạn có nghĩ ra cách nào khác để tính điểm trung bình không?

* `Total_Number_of_Reviews`
  * Tổng số bài đánh giá mà khách sạn này nhận được — không rõ (nếu không viết một đoạn mã) thì con số này có đề cập đến các bài đánh giá trong tập dữ liệu hay không.
* `Additional_Number_of_Scoring`
  * Điều này có nghĩa là người đánh giá đã cho điểm nhưng không viết bài đánh giá tích cực hay tiêu cực nào

**Các cột về bài đánh giá**

- `Reviewer_Score`
  - Đây là một giá trị số có tối đa 1 chữ số thập phân, nằm trong khoảng từ giá trị nhỏ nhất đến lớn nhất là 2.5 và 10
  - Không có giải thích vì sao 2.5 là điểm thấp nhất có thể
- `Negative_Review`
  - Nếu người đánh giá không viết gì, trường này sẽ có giá trị "**No Negative**"
  - Lưu ý rằng người đánh giá có thể viết nội dung tích cực trong cột đánh giá tiêu cực (ví dụ: “khách sạn này không có gì tệ cả”)
- `Review_Total_Negative_Word_Counts`
  - Số từ tiêu cực cao hơn cho thấy điểm số thấp hơn (nếu không kiểm tra sắc thái cảm xúc)
- `Positive_Review`
  - Nếu người đánh giá không viết gì, trường này sẽ có giá trị "**No Positive**"
  - Lưu ý rằng người đánh giá có thể viết nội dung tiêu cực trong cột đánh giá tích cực (ví dụ: “khách sạn này chẳng có gì tốt cả”)
- `Review_Total_Positive_Word_Counts`
  - Số từ tích cực cao hơn cho thấy điểm số cao hơn (nếu không kiểm tra sắc thái cảm xúc)
- `Review_Date` và `days_since_review`
  - Có thể áp dụng thước đo mức độ mới hoặc cũ cho bài đánh giá (các bài đánh giá cũ có thể không chính xác bằng bài mới vì ban quản lý khách sạn có thể đã thay đổi, khách sạn được cải tạo, hoặc có thêm hồ bơi, v.v.)
- `Tags`
  - Đây là những mô tả ngắn mà người đánh giá có thể chọn để cho biết họ thuộc kiểu khách nào (ví dụ: đi một mình hoặc đi cùng gia đình), loại phòng họ ở, thời gian lưu trú và cách gửi bài đánh giá. 
  - Đáng tiếc là việc sử dụng các thẻ này có vấn đề; hãy xem phần bên dưới để biết chúng hữu ích đến đâu

**Các cột về người đánh giá**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Đây có thể là một yếu tố trong mô hình đề xuất; chẳng hạn, nếu xác định được rằng những người đánh giá tích cực hơn, đã viết hàng trăm bài, có xu hướng đưa ra đánh giá tiêu cực thay vì tích cực. Tuy nhiên, người viết từng bài đánh giá cụ thể không được nhận diện bằng mã duy nhất, nên không thể liên kết họ với một nhóm bài đánh giá. Có 30 người đánh giá đã viết từ 100 bài trở lên, nhưng khó thấy điều này có thể giúp ích cho mô hình đề xuất như thế nào.
- `Reviewer_Nationality`
  - Một số người có thể nghĩ rằng người thuộc một số quốc tịch nhất định có xu hướng đưa ra đánh giá tích cực hoặc tiêu cực hơn do đặc điểm của dân tộc mình. Hãy cẩn trọng khi đưa những nhận định mang tính giai thoại như vậy vào mô hình. Đây là những định kiến về quốc tịch (và đôi khi cả chủng tộc) , trong khi mỗi người đánh giá là một cá nhân viết bài dựa trên trải nghiệm của họ. Trải nghiệm đó có thể chịu ảnh hưởng của nhiều yếu tố, chẳng hạn như những lần lưu trú trước đây tại khách sạn, quãng đường đã đi và tính khí cá nhân. Thật khó để biện minh cho việc cho rằng quốc tịch của họ là nguyên nhân dẫn đến điểm đánh giá.

##### Ví dụ

| Điểm trung bình | Tổng số bài đánh giá | Điểm của người đánh giá | Tiêu cực <br />Bài đánh giá                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Tích cực                 | Thẻ                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Hiện tại đây không phải là khách sạn mà là một công trường. Tôi bị tra tấn từ sáng sớm đến tối bởi tiếng ồn xây dựng không thể chấp nhận được, trong khi đang nghỉ ngơi sau chuyến đi dài và làm việc trong phòng. Mọi người làm việc cả ngày, chẳng hạn như dùng búa khoan ở các phòng liền kề. Tôi yêu cầu đổi phòng nhưng không còn phòng nào yên tĩnh. Tệ hơn nữa, tôi còn bị tính phí quá mức. Tôi trả phòng vào buổi tối vì phải đi chuyến bay rất sớm và đã nhận được hóa đơn phù hợp. Một ngày sau, khách sạn lại tự ý tính thêm tiền mà không có sự đồng ý của tôi, vượt quá giá đã đặt. Đây là một nơi tồi tệ. Đừng tự hành hạ mình bằng cách đặt phòng ở đây | Chẳng có gì. Nơi tồi tệ, hãy tránh xa | Chuyến công tác                                Cặp đôi Phòng đôi tiêu chuẩn  Ở 2 đêm |

Như bạn thấy, vị khách này đã không có kỳ nghỉ vui vẻ tại khách sạn. Điểm trung bình của khách sạn khá tốt, 7.8, với 1945 bài đánh giá, nhưng người này chỉ chấm 2.5 và viết 115 từ về trải nghiệm tiêu cực của mình. Nếu họ không viết gì trong cột Positive_Review Positive_Review, bạn có thể cho rằng chẳng có gì tích cực, nhưng tiếc thay, họ đã viết 7 từ để cảnh báo. Nếu chỉ đếm từ thay vì xét ý nghĩa hoặc sắc thái cảm xúc của chúng, ta có thể hiểu sai ý định của người đánh giá. Thật kỳ lạ, điểm 2.5 của họ khiến ta bối rối: nếu kỳ nghỉ ở khách sạn tệ đến vậy thì tại sao vẫn cho điểm? Khi xem xét kỹ tập dữ liệu, bạn sẽ thấy điểm thấp nhất có thể là 2.5 chứ không phải 0. Điểm cao nhất có thể là 10.

##### Thẻ

Như đã đề cập ở trên, thoạt nhìn, ý tưởng sử dụng `Tags` để phân loại dữ liệu có vẻ hợp lý. Đáng tiếc là các thẻ này không được chuẩn hóa, nghĩa là ở một khách sạn, các lựa chọn có thể là *Phòng đơn*, *Phòng hai giường đơn*, và *Phòng giường đôi*, nhưng ở khách sạn tiếp theo, chúng lại là *Phòng đơn hạng sang*, *Phòng Queen cổ điển*, và *Phòng King hạng thương gia*. Chúng có thể là cùng một loại phòng, nhưng có quá nhiều biến thể nên ta phải lựa chọn:

1. Cố gắng chuyển tất cả các thuật ngữ về cùng một chuẩn; việc này rất khó vì trong từng trường hợp, không rõ nên chuyển đổi như thế nào (ví dụ: *Phòng đơn cổ điển* được ánh xạ thành *Phòng đơn* nhưng *Phòng Queen cao cấp có tầm nhìn ra vườn trong sân hoặc thành phố* thì khó ánh xạ hơn nhiều)

1. Ta có thể áp dụng cách tiếp cận NLP và đo tần suất xuất hiện của một số thuật ngữ như *Đi một mình*, *Khách đi công tác*, hoặc *Gia đình có con nhỏ* theo từng khách sạn, rồi đưa yếu tố đó vào hệ thống đề xuất  

Các thẻ thường là (nhưng không phải lúc nào cũng vậy) một trường duy nhất chứa danh sách từ 5 đến 6 giá trị được phân cách bằng dấu phẩy, tương ứng với *Loại chuyến đi*, *Loại khách*, *Loại phòng*, *Số đêm*, và *Loại thiết bị dùng để gửi bài đánh giá*. Tuy nhiên, vì một số người đánh giá không điền tất cả các trường (họ có thể để trống một trường), nên các giá trị không phải lúc nào cũng theo cùng một thứ tự.

Ví dụ, hãy xem *Loại nhóm*. Trong trường `Tags` có 1025 giá trị khác nhau, nhưng tiếc là chỉ một số giá trị trong đó đề cập đến nhóm khách (một số giá trị lại chỉ loại phòng, v.v.). Nếu chỉ lọc những giá trị có nhắc đến gia đình, kết quả sẽ có nhiều *Phòng gia đình* loại kết quả. Nếu đưa thuật ngữ *với*, vào, tức là đếm các giá trị *Gia đình với* , kết quả sẽ tốt hơn: hơn 80.000 trong số 515.000 kết quả chứa cụm từ “Gia đình có con nhỏ” hoặc “Gia đình có con lớn”.

Điều này có nghĩa là cột thẻ không hoàn toàn vô dụng với chúng ta, nhưng sẽ cần một chút công sức để sử dụng nó hiệu quả.

##### Điểm trung bình của khách sạn

Có một số điểm bất thường hoặc sai khác trong tập dữ liệu mà tôi không thể lý giải, nhưng được minh họa ở đây để bạn biết về chúng khi xây dựng mô hình. Nếu tìm ra lời giải, vui lòng cho chúng tôi biết trong phần thảo luận!

Tập dữ liệu có các cột sau liên quan đến điểm trung bình và số lượng bài đánh giá: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Khách sạn có nhiều bài đánh giá nhất trong tập dữ liệu này là *Britannia International Hotel Canary Wharf* với 4789 bài đánh giá trong tổng số 515.000. Nhưng nếu xem `Total_Number_of_Reviews` giá trị của khách sạn này, con số là 9086. Bạn có thể suy đoán rằng có nhiều điểm số hơn mà không kèm bài đánh giá, nên có lẽ ta nên cộng thêm giá trị của cột `Additional_Number_of_Scoring` . Giá trị đó là 2682; cộng với 4789 ta được 7,471, vẫn còn thiếu 1615 so với `Total_Number_of_Reviews`. 

Nếu xem các cột `Average_Score` , bạn có thể suy đoán rằng đây là điểm trung bình của các bài đánh giá trong tập dữ liệu, nhưng phần mô tả trên Kaggle là "*Điểm trung bình của khách sạn, được tính dựa trên bình luận mới nhất trong năm vừa qua*". Điều đó có vẻ không hữu ích lắm, nhưng ta có thể tự tính điểm trung bình dựa trên điểm đánh giá trong tập dữ liệu. Lấy cùng khách sạn đó làm ví dụ, điểm trung bình của khách sạn được ghi là 7.1, nhưng điểm được tính toán (điểm trung bình của người đánh giá *trong* tập dữ liệu) là 6.8. Con số này gần bằng nhưng không giống nhau, và ta chỉ có thể đoán rằng điểm số trong các bài đánh giá `Additional_Number_of_Scoring` đã làm tăng điểm trung bình lên 7.1. Đáng tiếc là không có cách nào kiểm tra hay chứng minh nhận định đó, nên rất khó sử dụng hoặc tin tưởng `Average_Score`, `Additional_Number_of_Scoring` và `Total_Number_of_Reviews` khi chúng được tính dựa trên hoặc đề cập đến dữ liệu mà ta không có.

Để mọi chuyện phức tạp hơn, điểm trung bình được tính của khách sạn có số bài đánh giá nhiều thứ hai là 8.12, còn tập dữ liệu `Average_Score` ghi là 8.1. Điểm số này chính xác chỉ là sự trùng hợp, hay khách sạn đầu tiên có sai khác? 

Trong trường hợp các khách sạn này là ngoại lệ và có thể phần lớn các giá trị đều khớp (nhưng một số giá trị lại không khớp vì lý do nào đó) ở phần tiếp theo, chúng ta sẽ viết một chương trình ngắn để khám phá các giá trị trong tập dữ liệu và xác định cách sử dụng phù hợp (hoặc không sử dụng) các giá trị đó.

> 🚨 Lưu ý thận trọng
>
> Khi làm việc với bộ dữ liệu này, bạn sẽ viết mã để tính toán dựa trên văn bản mà không cần tự đọc hay phân tích văn bản. Đây chính là bản chất của NLP: diễn giải ý nghĩa hoặc sắc thái mà không cần con người thực hiện. Tuy nhiên, có thể bạn sẽ đọc một số đánh giá tiêu cực. Tôi khuyên bạn không nên đọc, vì bạn không cần phải làm vậy. Một số đánh giá thật ngớ ngẩn hoặc tiêu cực không liên quan đến khách sạn, chẳng hạn như “Thời tiết không đẹp”, điều nằm ngoài khả năng kiểm soát của khách sạn hay bất kỳ ai. Nhưng một số đánh giá cũng có mặt tối. Đôi khi, các đánh giá tiêu cực mang tính phân biệt chủng tộc, giới tính hoặc tuổi tác. Điều này thật đáng tiếc, nhưng có thể dự đoán được ở một bộ dữ liệu được thu thập từ một trang web công khai. Một số người đánh giá để lại những nhận xét mà bạn có thể thấy khó chịu, không thoải mái hoặc buồn bực. Tốt hơn hết là để mã đo lường sắc thái thay vì tự đọc rồi phiền lòng. Dù vậy, chỉ có một số ít người viết những điều như thế, nhưng chúng vẫn tồn tại. 

## Bài tập - Khám phá dữ liệu
### Tải dữ liệu

Đã xem dữ liệu trực quan đủ rồi, giờ bạn sẽ viết một ít mã và tìm câu trả lời! Phần này sử dụng thư viện pandas. Nhiệm vụ đầu tiên của bạn là đảm bảo có thể tải và đọc dữ liệu CSV. Thư viện pandas có trình tải CSV nhanh, và kết quả được đặt trong một dataframe, như trong các bài học trước. Tệp CSV mà chúng ta đang tải có hơn nửa triệu hàng nhưng chỉ có 17 cột. Pandas cung cấp nhiều cách mạnh mẽ để tương tác với dataframe, bao gồm khả năng thực hiện thao tác trên mọi hàng. 

Từ đây trở đi trong bài học này sẽ có các đoạn mã, phần giải thích một số đoạn mã và thảo luận về ý nghĩa của kết quả. Hãy sử dụng _notebook.ipynb_ được cung cấp để viết mã.

Hãy bắt đầu bằng cách tải tệp dữ liệu bạn sẽ sử dụng:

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

Giờ đây dữ liệu đã được tải, chúng ta có thể thực hiện một số thao tác trên đó. Hãy giữ đoạn mã này ở đầu chương trình cho phần tiếp theo.

## Khám phá dữ liệu

Trong trường hợp này, dữ liệu đã được *làm sạch*, nghĩa là dữ liệu đã sẵn sàng để sử dụng và không có ký tự thuộc ngôn ngữ khác có thể gây trở ngại cho các thuật toán chỉ mong đợi ký tự tiếng Anh. 

✅ Có thể bạn sẽ phải làm việc với dữ liệu cần được xử lý sơ bộ để định dạng trước khi áp dụng các kỹ thuật NLP, nhưng lần này thì không. Nếu phải làm vậy, bạn sẽ xử lý các ký tự không phải tiếng Anh như thế nào?

Hãy dành chút thời gian để đảm bảo rằng sau khi tải dữ liệu, bạn có thể khám phá dữ liệu bằng mã. Rất dễ muốn tập trung vào các cột `Negative_Review` và `Positive_Review` . Chúng chứa văn bản tự nhiên để các thuật toán NLP của bạn xử lý. Nhưng khoan đã! Trước khi bắt đầu với NLP và phân tích sắc thái, bạn nên chạy đoạn mã bên dưới để xác định xem các giá trị trong bộ dữ liệu có khớp với những giá trị bạn tính toán bằng pandas hay không.

## Thao tác với dataframe

Nhiệm vụ đầu tiên trong bài học này là kiểm tra xem các khẳng định sau có đúng không bằng cách viết mã kiểm tra dataframe (mà không thay đổi nó).

> Giống như nhiều nhiệm vụ lập trình khác, có nhiều cách để hoàn thành việc này, nhưng lời khuyên hữu ích là hãy làm theo cách đơn giản và dễ dàng nhất có thể, đặc biệt nếu cách đó giúp bạn dễ hiểu hơn khi quay lại đoạn mã này trong tương lai. Với dataframe, có một API toàn diện thường cung cấp cách hiệu quả để thực hiện điều bạn muốn.

Hãy xem các câu hỏi sau là những nhiệm vụ viết mã và thử trả lời mà không xem lời giải. 

1. In ra *hình dạng* của dataframe bạn vừa tải (hình dạng là số hàng và số cột)
2. Tính tần suất quốc tịch của người đánh giá:
   1. Cột có bao nhiêu giá trị riêng biệt `Reviewer_Nationality` và đó là những giá trị nào?
   2. Quốc tịch nào của người đánh giá phổ biến nhất trong bộ dữ liệu (in quốc gia và số lượng đánh giá)?
   3. 10 quốc tịch phổ biến tiếp theo là gì và tần suất của chúng là bao nhiêu?
3. Khách sạn nào được đánh giá nhiều nhất trong số 10 quốc tịch có nhiều người đánh giá nhất?
4. Mỗi khách sạn có bao nhiêu đánh giá (tần suất của khách sạn) trong bộ dữ liệu?
5. Mặc dù có một cột `Average_Score` cho mỗi khách sạn trong bộ dữ liệu, bạn cũng có thể tính điểm trung bình (bằng cách lấy trung bình tất cả điểm số của người đánh giá trong bộ dữ liệu cho từng khách sạn). Thêm một cột mới vào dataframe với tiêu đề cột `Calc_Average_Score` chứa điểm trung bình đã tính đó. 
6. Có khách sạn nào có cùng (được làm tròn đến 1 chữ số thập phân) `Average_Score` và `Calc_Average_Score`?
   1. Hãy thử viết một hàm Python nhận một Series (hàng) làm đối số và so sánh các giá trị, in thông báo khi các giá trị không bằng nhau. Sau đó dùng phương thức `.apply()` để xử lý từng hàng bằng hàm đó.
7. Tính và in số hàng có giá trị ở cột `Negative_Review` là "No Negative" 
8. Tính và in số hàng có giá trị ở cột `Positive_Review` là "No Positive"
9. Tính và in số hàng có giá trị ở cột `Positive_Review` là "No Positive" **và** `Negative_Review` là "No Negative"
### Lời giải mã

1. In ra *hình dạng* của dataframe bạn vừa tải (hình dạng là số hàng và số cột)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Tính tần suất quốc tịch của người đánh giá:

   1. Cột có bao nhiêu giá trị riêng biệt `Reviewer_Nationality` và đó là những giá trị nào?
   2. Quốc tịch nào của người đánh giá phổ biến nhất trong bộ dữ liệu (in quốc gia và số lượng đánh giá)?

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

   3. 10 quốc tịch phổ biến tiếp theo là gì và tần suất của chúng là bao nhiêu?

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

3. Khách sạn nào được đánh giá nhiều nhất trong số 10 quốc tịch có nhiều người đánh giá nhất?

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

4. Mỗi khách sạn có bao nhiêu đánh giá (tần suất của khách sạn) trong bộ dữ liệu?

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
   
   Bạn có thể nhận thấy rằng số *được đếm trong bộ dữ liệu* không khớp với giá trị trong `Total_Number_of_Reviews`. Không rõ giá trị này trong bộ dữ liệu thể hiện tổng số đánh giá khách sạn nhận được nhưng không phải tất cả đều được thu thập, hay là kết quả của một phép tính nào khác. `Total_Number_of_Reviews` Vì sự không rõ ràng này, giá trị này không được dùng trong mô hình.

5. Mặc dù có một cột `Average_Score` cho mỗi khách sạn trong bộ dữ liệu, bạn cũng có thể tính điểm trung bình (bằng cách lấy trung bình tất cả điểm số của người đánh giá trong bộ dữ liệu cho từng khách sạn). Thêm một cột mới vào dataframe với tiêu đề cột `Calc_Average_Score` chứa điểm trung bình đã tính đó. In các cột `Hotel_Name`, `Average_Score`và `Calc_Average_Score`.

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

   Bạn cũng có thể thắc mắc về giá trị `Average_Score` và lý do đôi khi nó khác với điểm trung bình đã tính. Vì chúng ta không thể biết tại sao một số giá trị khớp nhau còn những giá trị khác lại chênh lệch, nên trong trường hợp này, an toàn nhất là dùng điểm đánh giá hiện có để tự tính điểm trung bình. Dù vậy, các mức chênh lệch thường rất nhỏ; dưới đây là những khách sạn có độ lệch lớn nhất giữa giá trị trung bình trong bộ dữ liệu và giá trị trung bình đã tính:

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

   Chỉ có 1 khách sạn có chênh lệch điểm số lớn hơn 1, nên có lẽ chúng ta có thể bỏ qua mức chênh lệch và dùng điểm trung bình đã tính.

6. Tính và in số hàng có giá trị ở cột `Negative_Review` là "No Negative" 

7. Tính và in số hàng có giá trị ở cột `Positive_Review` là "No Positive"

8. Tính và in số hàng có giá trị ở cột `Positive_Review` là "No Positive" **và** `Negative_Review` là "No Negative"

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

## Một cách khác

Một cách khác để đếm các mục mà không cần Lambda là dùng sum để đếm số hàng:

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

   Có thể bạn đã nhận thấy có 127 hàng có cả giá trị "No Negative" và "No Positive" trong các cột `Negative_Review` và `Positive_Review` tương ứng. Điều đó có nghĩa là người đánh giá đã cho khách sạn điểm số bằng số nhưng không viết đánh giá tích cực hay tiêu cực. May mắn là số hàng này khá ít (127 trên 515738, tức 0,02%), nên có lẽ chúng sẽ không làm lệch mô hình hay kết quả theo hướng cụ thể nào. Tuy nhiên, có thể bạn không ngờ một bộ dữ liệu đánh giá lại có những hàng không chứa đánh giá nào, vì vậy việc khám phá dữ liệu để tìm những hàng như thế này cũng đáng làm.

Giờ đây bạn đã khám phá bộ dữ liệu; trong bài học tiếp theo, bạn sẽ lọc dữ liệu và thêm một số phân tích sắc thái.

---
## 🚀Thử thách

Bài học này cho thấy, như chúng ta đã thấy trong các bài học trước, việc hiểu rõ dữ liệu và những đặc điểm bất thường của nó trước khi thực hiện thao tác quan trọng đến mức nào. Đặc biệt, dữ liệu dạng văn bản cần được xem xét kỹ lưỡng. Hãy tìm hiểu nhiều bộ dữ liệu chứa nhiều văn bản và xem liệu bạn có thể phát hiện những yếu tố có thể gây thiên lệch hoặc làm sai lệch sắc thái trong mô hình hay không. 

## [Câu đố sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Ôn tập & Tự học

Hãy thực hiện [Lộ trình học tập này về NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) để khám phá các công cụ có thể thử khi xây dựng mô hình xử lý giọng nói và nhiều văn bản.

## Bài tập 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->