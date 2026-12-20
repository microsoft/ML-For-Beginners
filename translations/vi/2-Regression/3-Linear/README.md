# Tạo mô hình hồi quy bằng Scikit-learn: bốn cách hồi quy

## Ghi chú cho người mới bắt đầu

Hồi quy tuyến tính được sử dụng khi chúng ta muốn dự đoán một **giá trị số** (ví dụ như giá nhà, nhiệt độ hoặc doanh số).
Phương pháp này hoạt động bằng cách tìm một đường thẳng thể hiện tốt nhất mối quan hệ giữa các đặc trưng đầu vào và đầu ra.

Trong bài học này, chúng ta tập trung tìm hiểu khái niệm trước khi khám phá các kỹ thuật hồi quy nâng cao hơn.
![Infographic về hồi quy tuyến tính và hồi quy đa thức](../../../../translated_images/vi/linear-polynomial.5523c7cb6576ccab.webp)
> Infographic của [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Bài học này có phiên bản R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Giới thiệu 

Cho đến nay, bạn đã tìm hiểu hồi quy là gì thông qua dữ liệu mẫu thu thập từ bộ dữ liệu định giá bí ngô mà chúng ta sẽ sử dụng trong suốt bài học này. Bạn cũng đã trực quan hóa dữ liệu bằng Matplotlib.

Giờ đây, bạn đã sẵn sàng tìm hiểu sâu hơn về hồi quy trong ML. Trực quan hóa giúp bạn hiểu dữ liệu, nhưng sức mạnh thực sự của Học máy đến từ việc _huấn luyện mô hình_. Mô hình được huấn luyện trên dữ liệu lịch sử để tự động nắm bắt các mối phụ thuộc trong dữ liệu, cho phép dự đoán kết quả cho dữ liệu mới mà mô hình chưa từng thấy trước đó.

Trong bài học này, bạn sẽ tìm hiểu thêm về hai loại hồi quy: _hồi quy tuyến tính cơ bản_ và _hồi quy đa thức_, cùng một số kiến thức toán học nền tảng cho các kỹ thuật này. Những mô hình đó sẽ giúp chúng ta dự đoán giá bí ngô dựa trên các dữ liệu đầu vào khác nhau. 

[![ML cho người mới bắt đầu - Tìm hiểu về hồi quy tuyến tính](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Nhấp vào hình ảnh phía trên để xem video tổng quan ngắn về hồi quy tuyến tính.

> Trong suốt chương trình học này, chúng tôi giả định rằng bạn chỉ biết rất ít về toán và cố gắng giúp nội dung dễ tiếp cận với học viên đến từ các lĩnh vực khác. Vì vậy, hãy chú ý đến các ghi chú, phần giải thích 🧮, sơ đồ và những công cụ học tập khác hỗ trợ việc nắm bắt kiến thức.

### Kiến thức tiên quyết

Chắc hẳn đến lúc này bạn đã quen với cấu trúc của dữ liệu bí ngô mà chúng ta đang xem xét. Dữ liệu đã được tải sẵn và làm sạch sơ bộ trong _notebook.ipynb_ của bài học này. Trong tệp, giá bí ngô được thể hiện theo bushel trong một khung dữ liệu mới. Hãy đảm bảo bạn có thể chạy các notebook này trong kernel của Visual Studio Code.

### Chuẩn bị

Xin nhắc lại, bạn tải dữ liệu này để đặt câu hỏi về nó. 

- Khi nào là thời điểm tốt nhất để mua bí ngô? 
- Tôi có thể kỳ vọng mức giá nào cho một thùng bí ngô mini?
- Nên mua chúng theo giỏ nửa bushel hay theo thùng 1 1/9 bushel?
Hãy tiếp tục tìm hiểu sâu hơn về dữ liệu này.

Trong bài học trước, bạn đã tạo một khung dữ liệu Pandas và điền vào đó một phần của bộ dữ liệu gốc, đồng thời chuẩn hóa giá theo bushel. Tuy nhiên, bằng cách đó, bạn chỉ thu thập được khoảng 400 điểm dữ liệu và chỉ cho các tháng mùa thu. 

Hãy xem dữ liệu được tải sẵn trong notebook đi kèm bài học này. Dữ liệu đã được tải sẵn và một biểu đồ phân tán ban đầu được vẽ để hiển thị dữ liệu theo tháng. Có lẽ chúng ta có thể hiểu rõ hơn một chút về đặc điểm của dữ liệu bằng cách làm sạch dữ liệu kỹ hơn.

## Đường hồi quy tuyến tính

Như bạn đã học trong Bài 1, mục tiêu của bài tập hồi quy tuyến tính là vẽ được một đường thẳng để:

- **Thể hiện mối quan hệ giữa các biến**. Cho thấy mối quan hệ giữa các biến
- **Đưa ra dự đoán**. Dự đoán chính xác vị trí của một điểm dữ liệu mới so với đường thẳng đó. 
 
Thông thường, **hồi quy bình phương tối thiểu** được dùng để vẽ loại đường thẳng này. Thuật ngữ "Bình phương tối thiểu" nói đến quá trình giảm thiểu tổng sai số trong mô hình. Với mỗi điểm dữ liệu, chúng ta đo khoảng cách theo chiều dọc (được gọi là phần dư) giữa điểm thực tế và đường hồi quy.  

Chúng ta bình phương các khoảng cách này vì hai lý do chính:  

1. **Độ lớn thay vì hướng:** Chúng ta muốn xem sai số -5 giống như sai số +5. Bình phương khiến tất cả các giá trị trở thành số dương.  

2. **Phạt các giá trị ngoại lệ:** Bình phương khiến các sai số lớn có trọng số cao hơn, buộc đường thẳng nằm gần hơn với các điểm ở xa.  

Sau đó, chúng ta cộng tất cả các giá trị bình phương này lại. Mục tiêu là tìm đường thẳng cụ thể sao cho tổng cuối cùng này nhỏ nhất (giá trị nhỏ nhất có thể)—đó là lý do có tên "Bình phương tối thiểu".  

> **🧮 Hãy cho tôi xem phần toán học** 
> 
> Đường thẳng này, được gọi là _đường khớp nhất_ có thể được biểu diễn bằng [một phương trình](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` là 'biến giải thích'. `Y` là 'biến phụ thuộc'. Độ dốc của đường thẳng là `b` và `a` là tung độ gốc, tức là giá trị của `Y` khi `X = 0`. 
>
>![tính độ dốc](../../../../translated_images/vi/slope.f3c9d5910ddbfcf9.webp)
>
> Trước tiên, hãy tính độ dốc `b`. Infographic của [Jen Looper](https://twitter.com/jenlooper)
>
> Nói cách khác, nếu xét câu hỏi ban đầu về dữ liệu bí ngô: "dự đoán giá bí ngô theo bushel theo từng tháng", `X` sẽ biểu thị giá và `Y` sẽ biểu thị tháng bán. 
>
>![hoàn thành phương trình](../../../../translated_images/vi/calculation.a209813050a1ddb1.webp)
>
> Tính giá trị Y. Nếu bạn đang trả khoảng $4, thì chắc hẳn đang là tháng Tư! Infographic của [Jen Looper](https://twitter.com/jenlooper)
>
> Phép toán tính đường thẳng phải thể hiện độ dốc của đường thẳng, vốn cũng phụ thuộc vào tung độ gốc, hay vị trí mà `Y` nằm khi `X = 0`.
>
> Bạn có thể xem cách tính các giá trị này trên trang [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Ngoài ra, hãy truy cập [máy tính bình phương tối thiểu này](https://www.mathsisfun.com/data/least-squares-calculator.html) để xem các giá trị số ảnh hưởng đến đường thẳng như thế nào.

## Tương quan

Một thuật ngữ khác cần hiểu là **hệ số tương quan** giữa các biến X và Y đã cho. Bạn có thể nhanh chóng hình dung hệ số này bằng biểu đồ phân tán. Biểu đồ có các điểm dữ liệu phân bố thành một đường thẳng gọn gàng thì có tương quan cao, còn biểu đồ có các điểm dữ liệu phân tán khắp nơi giữa X và Y thì có tương quan thấp.

Một mô hình hồi quy tuyến tính tốt sẽ có (gần 1 hơn 0) hệ số tương quan khi dùng phương pháp hồi quy bình phương tối thiểu với đường hồi quy.

✅ Chạy notebook đi kèm bài học này và xem biểu đồ phân tán Tháng so với Giá. Theo quan sát của bạn về biểu đồ, dữ liệu liên hệ giữa Tháng và Giá trong việc bán bí ngô có vẻ tương quan cao hay thấp? Kết quả có thay đổi nếu bạn dùng thước đo chi tiết hơn thay vì `Month`, ví dụ *ngày trong năm* (tức là số ngày kể từ đầu năm)?

Trong đoạn mã bên dưới, chúng ta sẽ giả định rằng dữ liệu đã được làm sạch và thu được một khung dữ liệu có tên là `new_pumpkins`, tương tự như sau:

ID | Tháng | NgàyTrongNăm | Giống | Thành phố | Quy cách đóng gói | Giá thấp | Giá cao | Giá
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | LOẠI BÁNH | BALTIMORE | 1 1/thùng 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | LOẠI BÁNH | BALTIMORE | 1 1/thùng 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | LOẠI BÁNH | BALTIMORE | 1 1/thùng 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | LOẠI BÁNH | BALTIMORE | 1 1/thùng 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | LOẠI BÁNH | BALTIMORE | 1 1/thùng 9 bushel | 15.0 | 15.0 | 13.636364

> Mã để làm sạch dữ liệu có trong [`notebook.ipynb`](notebook.ipynb). Chúng ta đã thực hiện các bước làm sạch giống như trong bài học trước và tính `DayOfYear` cột bằng biểu thức sau: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Giờ đây, khi đã hiểu về cơ sở toán học của hồi quy tuyến tính, hãy tạo một mô hình Hồi quy để xem liệu chúng ta có thể dự đoán gói bí ngô nào có giá tốt nhất hay không. Người mua bí ngô để trang trí khu vườn bí ngô dịp lễ có thể muốn biết thông tin này để tối ưu hóa việc mua các gói bí ngô cho khu vườn.

## Tìm hiểu tương quan

[![ML cho người mới bắt đầu - Tìm hiểu tương quan: Chìa khóa của hồi quy tuyến tính](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Nhấp vào hình ảnh phía trên để xem video tổng quan ngắn về tương quan.

Có lẽ từ bài học trước bạn đã thấy giá trung bình của các tháng khác nhau trông như sau:

<img alt="Average price by month" src="../../../../translated_images/vi/barchart.a833ea9194346d76.webp" width="50%"/>

Điều này cho thấy có thể tồn tại một mức độ tương quan nào đó, và chúng ta có thể thử huấn luyện mô hình hồi quy tuyến tính để dự đoán mối quan hệ giữa `Month` và `Price`, hoặc giữa `DayOfYear` và `Price`. Đây là biểu đồ phân tán thể hiện mối quan hệ sau:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/vi/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Hãy xem có mối tương quan nào không bằng cách sử dụng hàm `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Có vẻ như mức tương quan khá thấp, -0.15 theo `Month` và -0.17 theo `DayOfYear`, nhưng có thể còn một mối quan hệ quan trọng khác. Có vẻ như các mức giá tạo thành những cụm khác nhau tương ứng với các giống bí ngô khác nhau. Để xác nhận giả thuyết này, hãy vẽ từng loại bí ngô bằng một màu khác nhau. Bằng cách truyền một tham số `ax` cho hàm `scatter` vẽ, chúng ta có thể biểu diễn tất cả các điểm trên cùng một đồ thị:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/vi/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Kết quả tìm hiểu cho thấy giống bí ngô ảnh hưởng đến giá tổng thể nhiều hơn ngày bán thực tế. Ta có thể thấy điều này qua biểu đồ cột:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/vi/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Tạm thời, hãy chỉ tập trung vào một giống bí ngô là 'loại làm bánh' và xem ngày tháng ảnh hưởng thế nào đến giá:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/vi/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Nếu giờ đây chúng ta tính tương quan giữa `Price` và `DayOfYear` bằng hàm `corr` , ta sẽ nhận được kết quả tương tự như `-0.27` —điều đó có nghĩa là việc huấn luyện mô hình dự đoán là hợp lý.

> Trước khi huấn luyện mô hình hồi quy tuyến tính, điều quan trọng là phải đảm bảo dữ liệu sạch. Hồi quy tuyến tính không hoạt động tốt với các giá trị bị thiếu, vì vậy nên loại bỏ tất cả các ô trống:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Một cách khác là điền các giá trị còn thiếu bằng giá trị trung bình của cột tương ứng.

## Hồi quy tuyến tính đơn giản

[![ML cho người mới bắt đầu - Hồi quy tuyến tính và hồi quy đa thức bằng Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Nhấp vào hình ảnh phía trên để xem video tổng quan ngắn về hồi quy tuyến tính và hồi quy đa thức.

Để huấn luyện mô hình Hồi quy tuyến tính, chúng ta sẽ dùng thư viện **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Chúng ta bắt đầu bằng cách tách các giá trị đầu vào (đặc trưng) và đầu ra mong muốn (nhãn) thành các mảng numpy riêng biệt:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Lưu ý rằng chúng ta phải thực hiện `reshape` trên dữ liệu đầu vào để gói Hồi quy tuyến tính có thể hiểu dữ liệu đúng cách. Hồi quy tuyến tính yêu cầu đầu vào là một mảng 2D, trong đó mỗi hàng của mảng tương ứng với một vector đặc trưng đầu vào. Trong trường hợp của chúng ta, vì chỉ có một đầu vào nên cần một mảng có hình dạng N&times;1, trong đó N là kích thước của bộ dữ liệu.

Tiếp theo, chúng ta cần chia dữ liệu thành tập huấn luyện và tập kiểm tra để có thể đánh giá mô hình sau khi huấn luyện:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Cuối cùng, chỉ cần hai dòng mã để huấn luyện mô hình Hồi quy tuyến tính thực tế. Chúng ta định nghĩa đối tượng `LinearRegression` và khớp nó với dữ liệu bằng phương thức `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Đối tượng `LinearRegression` đối tượng sau `fit`chứa tất cả các hệ số của hồi quy, có thể truy cập bằng `.coef_` thuộc tính. Trong trường hợp của chúng ta, chỉ có một hệ số, dự kiến vào khoảng `-0.017`. Điều đó có nghĩa là giá dường như giảm nhẹ theo thời gian, nhưng không nhiều, khoảng 2 xu mỗi ngày. Ta cũng có thể truy cập điểm giao của đường hồi quy với trục Y bằng `lin_reg.intercept_` — giá trị này sẽ vào khoảng `21` trong trường hợp của chúng ta, cho biết giá tại thời điểm đầu năm.

Để xem mô hình của chúng ta chính xác đến mức nào, ta có thể dự đoán giá trên một tập dữ liệu kiểm tra, rồi đo mức độ gần với các giá trị kỳ vọng của những dự đoán đó. Việc này có thể được thực hiện bằng sai số căn bậc hai trung bình (RMSE) , là căn bậc hai của trung bình tất cả các bình phương chênh lệch giữa giá trị kỳ vọng và giá trị dự đoán.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Sai số của chúng ta có vẻ vào khoảng 2 điểm, tức là ~17%. Không tốt lắm. Một chỉ số khác về chất lượng mô hình là **hệ số xác định**, có thể được tính như sau:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Nếu giá trị bằng 0, điều đó có nghĩa là mô hình không xét đến dữ liệu đầu vào và hoạt động như *bộ dự đoán tuyến tính kém nhất*, chỉ đơn giản là giá trị trung bình của kết quả. Giá trị bằng 1 có nghĩa là ta có thể dự đoán chính xác mọi đầu ra kỳ vọng. Trong trường hợp của chúng ta, hệ số vào khoảng 0,06, khá thấp.

Ta cũng có thể vẽ dữ liệu kiểm tra cùng với đường hồi quy để thấy rõ hơn cách hồi quy hoạt động trong trường hợp của chúng ta:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/vi/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Hồi quy đa thức

Một dạng khác của hồi quy tuyến tính là hồi quy đa thức. Đôi khi giữa các biến có mối quan hệ tuyến tính—quả bí ngô càng lớn về thể tích thì giá càng cao—nhưng đôi khi những mối quan hệ này không thể biểu diễn bằng một mặt phẳng hay đường thẳng. 

✅ Dưới đây là [một số ví dụ khác](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) về dữ liệu có thể dùng hồi quy đa thức

Hãy xem lại mối quan hệ giữa Ngày và Giá. Biểu đồ phân tán này có nhất thiết phải được phân tích bằng một đường thẳng không? Giá cả không thể dao động sao? Trong trường hợp này, bạn có thể thử hồi quy đa thức.

✅ Đa thức là các biểu thức toán học có thể gồm một hoặc nhiều biến và hệ số

Hồi quy đa thức tạo ra một đường cong để khớp với dữ liệu phi tuyến tốt hơn. Trong trường hợp của chúng ta, nếu đưa một biến bình phương `DayOfYear` vào dữ liệu đầu vào, ta có thể khớp dữ liệu bằng một đường cong parabol, với điểm cực tiểu nằm ở một thời điểm nào đó trong năm.

Scikit-learn có một [API pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) hữu ích để kết hợp các bước xử lý dữ liệu khác nhau. Một **pipeline** là một chuỗi các **bộ ước lượng**. Trong trường hợp của chúng ta, ta sẽ tạo một pipeline trước tiên bổ sung các đặc trưng đa thức vào mô hình, sau đó huấn luyện hồi quy:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Dùng `PolynomialFeatures(2)` có nghĩa là ta sẽ đưa vào tất cả các đa thức bậc hai từ dữ liệu đầu vào. Trong trường hợp của chúng ta, điều đó chỉ có nghĩa là `DayOfYear`<sup>2</sup>, nhưng với hai biến đầu vào X và Y, thao tác này sẽ bổ sung X<sup>2</sup>, XY và Y<sup>2</sup>. Ta cũng có thể dùng đa thức bậc cao hơn nếu muốn.

Có thể sử dụng pipeline theo cách tương tự như đối tượng `LinearRegression` ban đầu, tức là ta có thể `fit` pipeline, rồi dùng `predict` để lấy kết quả dự đoán:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Để vẽ đường cong xấp xỉ mượt mà, ta dùng `np.linspace` để tạo một dải giá trị đầu vào đồng đều, thay vì vẽ trực tiếp trên dữ liệu kiểm tra chưa được sắp xếp (vốn sẽ tạo ra một đường ngoằn ngoèo):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Đây là biểu đồ thể hiện dữ liệu kiểm tra và đường cong xấp xỉ:

<img alt="Polynomial regression" src="../../../../translated_images/vi/poly-results.ee587348f0f1f60b.webp" width="50%" />

Dùng hồi quy đa thức, ta có thể giảm nhẹ RMSE và tăng hệ số xác định, nhưng không đáng kể. Ta cần tính đến các đặc trưng khác!

> Bạn có thể thấy giá bí ngô thấp nhất thường xuất hiện vào khoảng dịp Halloween. Bạn giải thích điều này như thế nào? 

🎃 Chúc mừng, bạn vừa tạo được một mô hình có thể giúp dự đoán giá bí ngô dùng làm bánh. Có lẽ bạn có thể lặp lại quy trình tương tự cho tất cả các loại bí ngô, nhưng việc đó sẽ khá tẻ nhạt. Bây giờ hãy cùng tìm hiểu cách tính đến giống bí ngô trong mô hình của chúng ta!

## Đặc trưng phân loại

Trong một thế giới lý tưởng, ta muốn có thể dự đoán giá của các giống bí ngô khác nhau bằng cùng một mô hình. Tuy nhiên, cột `Variety` có phần khác với các cột như `Month`, vì nó chứa các giá trị không phải số. Những cột như vậy được gọi là **phân loại**.

[![Học máy cho người mới bắt đầu - Dự đoán đặc trưng phân loại bằng hồi quy tuyến tính](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Nhấp vào hình phía trên để xem video tổng quan ngắn về cách sử dụng các đặc trưng phân loại.

Ở đây, bạn có thể thấy giá trung bình phụ thuộc vào giống bí ngô như thế nào:

<img alt="Average price by variety" src="../../../../translated_images/vi/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Để tính đến giống bí ngô, trước tiên ta cần chuyển nó sang dạng số, hay **mã hóa** nó. Có một số cách để thực hiện việc này:

* Mã hóa **số** sẽ tạo một bảng gồm các giống khác nhau, rồi thay tên giống bằng chỉ số của nó trong bảng. Đây không phải là ý hay đối với hồi quy tuyến tính, vì hồi quy tuyến tính lấy giá trị số thực tế của chỉ số, nhân với một hệ số rồi cộng vào kết quả. Trong trường hợp của chúng ta, mối quan hệ giữa số thứ tự và giá rõ ràng là phi tuyến, ngay cả khi ta đảm bảo các chỉ số được sắp xếp theo một thứ tự nhất định.
* **Mã hóa one-hot** sẽ thay cột `Variety` bằng 4 cột khác nhau, mỗi cột ứng với một giống. Mỗi cột sẽ chứa `1` nếu hàng tương ứng thuộc một giống nhất định, và `0` nếu không. Điều này có nghĩa là hồi quy tuyến tính sẽ có bốn hệ số, mỗi hệ số ứng với một giống bí ngô và xác định “giá khởi điểm” (hay chính xác hơn là “giá cộng thêm”) cho giống đó.

Đoạn mã dưới đây cho thấy cách mã hóa one-hot một giống bí ngô:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Để huấn luyện hồi quy tuyến tính bằng giống đã được mã hóa one-hot làm đầu vào, ta chỉ cần khởi tạo `X` và `y` dữ liệu cho đúng:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Phần còn lại của đoạn mã giống như phần ta đã dùng ở trên để huấn luyện hồi quy tuyến tính. Nếu thử chạy, bạn sẽ thấy sai số bình phương trung bình gần như không đổi, nhưng hệ số xác định cao hơn nhiều (~77%). Để có dự đoán chính xác hơn nữa, ta có thể tính đến nhiều đặc trưng phân loại hơn, cũng như các đặc trưng số, chẳng hạn như `Month` hoặc `DayOfYear`. Để tạo một mảng đặc trưng lớn, ta có thể dùng `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Ở đây, ta cũng tính đến `City` và `Package` loại, cho kết quả RMSE là 2,84 (10.5%), và hệ số xác định là 0,94!

## Gộp tất cả lại

Để tạo mô hình tốt nhất, ta có thể kết hợp dữ liệu (phân loại được mã hóa one-hot + dữ liệu số) trong ví dụ trên với hồi quy đa thức. Dưới đây là toàn bộ mã để bạn tiện sử dụng:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Kết quả này sẽ cho hệ số xác định tốt nhất, gần 97%, và RMSE=2,23 (~sai số dự đoán 8%).

| Mô hình | RMSE | Hệ số xác định |
|-------|-----|---------------|
| `DayOfYear` Tuyến tính | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Đa thức | 2.73 (17.0%) | 0.08 |
| `Variety` Tuyến tính | 5.24 (19.7%) | 0.77 |
| Tuyến tính với tất cả đặc trưng | 2.84 (10.5%) | 0.94 |
| Đa thức với tất cả đặc trưng | 2.23 (8.25%) | 0.97 |

🏆 Làm tốt lắm! Bạn đã tạo bốn mô hình hồi quy trong một bài học và nâng chất lượng mô hình lên 97%. Trong phần cuối về hồi quy, bạn sẽ tìm hiểu hồi quy logistic để xác định các loại. 

---
## 🚀Thử thách

Thử một số biến khác nhau trong sổ tay này để xem mối tương quan liên hệ thế nào với độ chính xác của mô hình.

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ôn tập & Tự học

Trong bài học này, chúng ta đã tìm hiểu hồi quy tuyến tính. Còn có những dạng hồi quy quan trọng khác. Hãy đọc về các kỹ thuật Stepwise, Ridge, Lasso và Elasticnet. Một khóa học hay để tìm hiểu thêm là [Khóa học Học thống kê của Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Bài tập 

[Xây dựng mô hình](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->