# Giới thiệu về dự báo chuỗi thời gian

![Tóm tắt về chuỗi thời gian dưới dạng ghi chú minh họa](../../../../translated_images/vi/ml-timeseries.fb98d25f1013fc0c.webp)

> Ghi chú minh họa của [Tomomi Imura](https://www.twitter.com/girlie_mac)

Trong bài học này và bài tiếp theo, bạn sẽ tìm hiểu đôi chút về dự báo chuỗi thời gian, một lĩnh vực thú vị và hữu ích trong bộ kỹ năng của nhà khoa học ML nhưng ít được biết đến hơn các chủ đề khác. Dự báo chuỗi thời gian giống như một “quả cầu pha lê”: dựa trên hiệu suất trước đây của một biến như giá cả, bạn có thể dự đoán giá trị tiềm năng của nó trong tương lai.

[![Giới thiệu về dự báo chuỗi thời gian](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Nhấp vào hình ảnh phía trên để xem video về dự báo chuỗi thời gian

## [Câu đố trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Đây là một lĩnh vực hữu ích, thú vị và có giá trị thực tiễn đối với doanh nghiệp nhờ ứng dụng trực tiếp vào các vấn đề về định giá, hàng tồn kho và chuỗi cung ứng. Mặc dù các kỹ thuật học sâu đã bắt đầu được sử dụng để khai thác thêm thông tin nhằm dự đoán tốt hơn hiệu suất trong tương lai, dự báo chuỗi thời gian vẫn là lĩnh vực chịu ảnh hưởng đáng kể từ các kỹ thuật ML cổ điển.

> Bạn có thể tìm thấy chương trình học hữu ích về chuỗi thời gian của Penn State [tại đây](https://online.stat.psu.edu/stat510/Lesson01)

## Giới thiệu

Giả sử bạn quản lý một hệ thống đồng hồ đỗ xe thông minh, cung cấp dữ liệu về tần suất và thời lượng sử dụng theo thời gian.

> Nếu dựa vào hiệu suất trước đây của đồng hồ để dự đoán giá trị trong tương lai theo quy luật cung cầu thì sao?

Dự đoán chính xác thời điểm cần hành động để đạt được mục tiêu là một thách thức mà dự báo chuỗi thời gian có thể giải quyết. Người tìm chỗ đỗ xe sẽ không vui khi phải trả phí cao hơn vào những lúc đông đúc, nhưng đó sẽ là một cách chắc chắn để tạo doanh thu dọn dẹp đường phố!

Hãy cùng tìm hiểu một số loại thuật toán chuỗi thời gian và bắt đầu một sổ tay để làm sạch cũng như chuẩn bị dữ liệu. Dữ liệu bạn sẽ phân tích được lấy từ cuộc thi dự báo GEFCom2014. Dữ liệu gồm các giá trị tải điện và nhiệt độ theo giờ trong 3 năm, từ 2012 đến 2014. Dựa trên các mẫu lịch sử của tải điện và nhiệt độ, bạn có thể dự đoán các giá trị tải điện trong tương lai.

Trong bài học này, bạn sẽ vẽ biểu đồ tải điện trong quá khứ thay vì đưa ra dự báo. Để dự báo trước một giờ đơn giản, bạn có thể dùng tải điện của giờ này làm dự đoán cho giờ tiếp theo. Cách này tạo ra một mức **cơ sở**: làm dự báo đơn giản để so sánh với một mô hình.

## Một số định nghĩa

Khi gặp thuật ngữ “chuỗi thời gian”, bạn cần hiểu cách dùng của nó trong một số ngữ cảnh khác nhau.

🎓 **Chuỗi thời gian**

Trong toán học, “chuỗi thời gian là một chuỗi các điểm dữ liệu được lập chỉ mục (hoặc liệt kê hay biểu diễn trên đồ thị) theo thứ tự thời gian. Thông thường nhất, chuỗi thời gian là một chuỗi được ghi nhận tại các thời điểm liên tiếp cách đều nhau.” Một ví dụ về chuỗi thời gian là giá đóng cửa hằng ngày của [Chỉ số Trung bình Công nghiệp Dow Jones](https://wikipedia.org/wiki/Time_series). Biểu đồ chuỗi thời gian và mô hình thống kê thường được sử dụng trong xử lý tín hiệu, dự báo thời tiết, dự đoán động đất và các lĩnh vực khác, nơi sự kiện diễn ra và các điểm dữ liệu có thể được biểu diễn theo thời gian.

🎓 **Phân tích chuỗi thời gian**

Phân tích chuỗi thời gian là việc phân tích dữ liệu chuỗi thời gian đã đề cập ở trên. Dữ liệu chuỗi thời gian có thể có nhiều dạng riêng biệt, bao gồm “chuỗi thời gian bị gián đoạn”, dùng để phát hiện các mẫu trong diễn tiến của chuỗi trước và sau một sự kiện gây gián đoạn. Loại phân tích cần thiết phụ thuộc vào bản chất của dữ liệu chuỗi thời gian. Bản thân dữ liệu chuỗi thời gian có thể là một chuỗi số hoặc ký tự.

Phân tích cần thực hiện sử dụng nhiều phương pháp khác nhau, bao gồm miền tần số và miền thời gian, tuyến tính và phi tuyến, cùng nhiều phương pháp khác. [Tìm hiểu thêm](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) về nhiều cách phân tích loại dữ liệu này.

🎓 **Dự báo chuỗi thời gian**

Dự báo chuỗi thời gian là việc sử dụng một mô hình để dự đoán các giá trị trong tương lai dựa trên các mẫu thể hiện trong dữ liệu đã thu thập trước đó. Dù có thể dùng các mô hình hồi quy để khảo sát dữ liệu chuỗi thời gian, với chỉ số thời gian làm biến x trên biểu đồ, loại dữ liệu này sẽ được phân tích tốt nhất bằng các kiểu mô hình chuyên biệt.

Dữ liệu chuỗi thời gian là danh sách các quan sát có thứ tự, khác với dữ liệu có thể được phân tích bằng hồi quy tuyến tính.   Phương pháp phổ biến nhất là ARIMA, viết tắt của “Autoregressive Integrated Moving Average” (Trung bình trượt tích hợp tự hồi quy).

[Các mô hình ARIMA](https://online.stat.psu.edu/stat510/Lesson01) “liên hệ giá trị hiện tại của một chuỗi với các giá trị trong quá khứ và sai số dự đoán trước đó”. Chúng phù hợp nhất để phân tích dữ liệu miền thời gian, trong đó dữ liệu được sắp xếp theo thời gian.

> Có một số loại mô hình ARIMA khác nhau; bạn có thể tìm hiểu về chúng [tại đây](https://people.duke.edu/~rnau/411arim.htm) và sẽ tìm hiểu sơ lược trong bài học tiếp theo.

Trong bài học tiếp theo, bạn sẽ xây dựng một mô hình ARIMA bằng cách sử dụng [Chuỗi thời gian đơn biến](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), tập trung vào một biến thay đổi giá trị theo thời gian. Một ví dụ về loại dữ liệu này là [tập dữ liệu này](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) ghi lại nồng độ CO2 hằng tháng tại Đài quan sát Mauna Loa:

|  CO2   | NămTháng | Năm  | Tháng |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Xác định biến thay đổi theo thời gian trong tập dữ liệu này

## Các đặc điểm của dữ liệu chuỗi thời gian cần lưu ý

Khi xem dữ liệu chuỗi thời gian, bạn có thể nhận thấy dữ liệu có [một số đặc điểm](https://online.stat.psu.edu/stat510/Lesson01) cần được tính đến và khắc phục để hiểu rõ hơn các mẫu của dữ liệu. Nếu xem dữ liệu chuỗi thời gian như một “tín hiệu” tiềm năng cần phân tích, bạn có thể coi những đặc điểm này là “nhiễu”. Thường thì bạn cần giảm “nhiễu” này bằng cách xử lý một số đặc điểm bằng các kỹ thuật thống kê.

Dưới đây là một số khái niệm bạn cần biết để làm việc với chuỗi thời gian:

🎓 **Xu hướng**

Xu hướng được định nghĩa là mức tăng hoặc giảm có thể đo lường được theo thời gian. [Đọc thêm](https://machinelearningmastery.com/time-series-trends-in-python). Trong ngữ cảnh chuỗi thời gian, nội dung này nói về cách sử dụng và, nếu cần, loại bỏ xu hướng khỏi chuỗi thời gian của bạn.

🎓 **[Tính mùa vụ](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Tính mùa vụ được định nghĩa là những dao động định kỳ, chẳng hạn như đợt mua sắm dịp lễ có thể ảnh hưởng đến doanh số. [Hãy xem](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) các loại biểu đồ khác nhau thể hiện tính mùa vụ trong dữ liệu như thế nào.

🎓 **Giá trị ngoại lệ**

Giá trị ngoại lệ nằm cách xa mức biến thiên thông thường của dữ liệu.

🎓 **Chu kỳ dài hạn**

Không phụ thuộc vào tính mùa vụ, dữ liệu có thể thể hiện một chu kỳ dài hạn, chẳng hạn như suy thoái kinh tế kéo dài hơn một năm.

🎓 **Phương sai không đổi**

Theo thời gian, một số dữ liệu thể hiện các dao động không đổi, chẳng hạn như mức tiêu thụ năng lượng ngày và đêm.

🎓 **Thay đổi đột ngột**

Dữ liệu có thể cho thấy một thay đổi đột ngột cần được phân tích thêm. Ví dụ, việc các doanh nghiệp đột ngột đóng cửa do COVID đã gây ra những thay đổi trong dữ liệu.

✅ Đây là một [biểu đồ chuỗi thời gian mẫu](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) cho thấy lượng tiền tệ trong trò chơi được chi tiêu mỗi ngày trong vài năm. Bạn có thể xác định đặc điểm nào ở trên trong dữ liệu này không?

![Chi tiêu tiền tệ trong trò chơi](../../../../translated_images/vi/currency.e7429812bfc8c608.webp)

## Bài tập - bắt đầu với dữ liệu sử dụng điện

Hãy tìm kiếm các mẫu trong mức sử dụng điện trước đây có thể giúp chúng ta dự đoán mức sử dụng trong tương lai.

> Dữ liệu trong ví dụ này được lấy từ cuộc thi dự báo GEFCom2014. Dữ liệu gồm các giá trị tải điện và nhiệt độ theo giờ trong 3 năm, từ 2012 đến 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli và Rob J. Hyndman, “Dự báo năng lượng xác suất: Cuộc thi Dự báo Năng lượng Toàn cầu 2014 và những bước tiếp theo”, International Journal of Forecasting, tập 32, số 3, trang 896-913, tháng 7-tháng 9 năm 2016.

1. Trong `working` thư mục của bài học này, hãy mở _notebook.ipynb_ . Bắt đầu bằng cách thêm các thư viện giúp bạn tải và trực quan hóa dữ liệu

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Lưu ý, bạn đang sử dụng các tệp trong `common` thư mục đi kèm, thư mục này thiết lập môi trường và xử lý việc tải dữ liệu xuống.

2. Tiếp theo, kiểm tra dữ liệu dưới dạng dataframe bằng cách gọi `load_data()` và `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Bạn có thể thấy có hai cột biểu thị ngày tháng và tải điện:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Bây giờ, hãy vẽ biểu đồ dữ liệu bằng cách gọi `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![biểu đồ năng lượng](../../../../translated_images/vi/energy-plot.5fdac3f397a910bc.webp)

4. Bây giờ, hãy vẽ biểu đồ tuần đầu tiên của tháng 7 năm 2014 bằng cách truyền dữ liệu đó làm đầu vào cho `energy` theo `[from date]: [to date]` mẫu:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![tháng 7](../../../../translated_images/vi/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

Trong bài học tiếp theo, bạn sẽ tạo một mô hình ARIMA để đưa ra một số dự báo.

---

## 🚀Thử thách

Hãy liệt kê tất cả các ngành và lĩnh vực nghiên cứu mà bạn nghĩ sẽ được hưởng lợi từ dự báo chuỗi thời gian. Bạn có nghĩ ra ứng dụng nào của các kỹ thuật này trong nghệ thuật không? Trong kinh tế lượng? Sinh thái học? Bán lẻ? Công nghiệp? Tài chính? Còn lĩnh vực nào khác?

## [Câu đố sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Ôn tập & Tự học

Mặc dù không tìm hiểu ở đây, mạng nơ-ron đôi khi được dùng để cải thiện các phương pháp dự báo chuỗi thời gian cổ điển. Đọc thêm về chúng [trong bài viết này](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Bài tập

[Trực quan hóa thêm một số chuỗi thời gian](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->