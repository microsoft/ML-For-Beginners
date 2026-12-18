# Xây dựng mô hình hồi quy bằng Scikit-learn: chuẩn bị và trực quan hóa dữ liệu

![Infographic về trực quan hóa dữ liệu](../../../../translated_images/vi/data-visualization.54e56dded7c1a804.webp)

Infographic của [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Bài học này có phiên bản R!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Giới thiệu

Giờ đây, khi đã có các công cụ cần thiết để bắt đầu xây dựng mô hình học máy bằng Scikit-learn, bạn đã sẵn sàng đặt câu hỏi về dữ liệu của mình. Khi làm việc với dữ liệu và áp dụng các giải pháp học máy, việc biết cách đặt câu hỏi phù hợp để khai thác tối đa tiềm năng của tập dữ liệu là vô cùng quan trọng.

Trong bài học này, bạn sẽ tìm hiểu:

- Cách chuẩn bị dữ liệu để xây dựng mô hình.
- Cách sử dụng Matplotlib để trực quan hóa dữ liệu.
- Cách sử dụng Seaborn để trực quan hóa dữ liệu biểu đạt hơn.

## Đặt câu hỏi phù hợp về dữ liệu

Câu hỏi bạn cần được giải đáp sẽ quyết định loại thuật toán học máy bạn sẽ sử dụng. Chất lượng câu trả lời nhận được sẽ phụ thuộc rất nhiều vào bản chất dữ liệu của bạn.

Hãy xem [dữ liệu](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) được cung cấp cho bài học này. Bạn có thể mở tệp .csv này trong VS Code. Chỉ cần xem lướt qua cũng thấy có các ô trống và sự pha trộn giữa dữ liệu dạng chuỗi và dữ liệu số. Ngoài ra còn có một cột lạ tên là 'Package', trong đó dữ liệu gồm nhiều giá trị như 'sacks', 'bins' và các giá trị khác. Thực tế, dữ liệu này hơi lộn xộn.

[![ML dành cho người mới bắt đầu - Cách phân tích và làm sạch tập dữ liệu](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn chuẩn bị dữ liệu cho bài học này.

Trên thực tế, hiếm khi bạn được cung cấp một tập dữ liệu đã sẵn sàng hoàn toàn để dùng ngay nhằm tạo mô hình học máy. Trong bài học này, bạn sẽ tìm hiểu cách chuẩn bị một tập dữ liệu thô bằng các thư viện Python tiêu chuẩn. Bạn cũng sẽ học nhiều kỹ thuật trực quan hóa dữ liệu.

## Nghiên cứu tình huống: 'thị trường bí ngô'

Trong thư mục này, bạn sẽ tìm thấy một tệp .csv ở thư mục gốc `data` có tên [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) bao gồm 1757 dòng dữ liệu về thị trường bí ngô, được nhóm theo thành phố. Đây là dữ liệu thô trích xuất từ [Báo cáo tiêu chuẩn về các chợ đầu mối nông sản đặc sản](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) do Bộ Nông nghiệp Hoa Kỳ phát hành.

### Chuẩn bị dữ liệu

Dữ liệu này thuộc phạm vi công cộng. Bạn có thể tải dữ liệu xuống từ trang web của USDA dưới dạng nhiều tệp riêng biệt, mỗi tệp tương ứng với một thành phố. Để tránh có quá nhiều tệp riêng lẻ, chúng tôi đã ghép dữ liệu của tất cả các thành phố vào một bảng tính, vì vậy chúng tôi đã _chuẩn bị_ dữ liệu phần nào. Tiếp theo, hãy xem xét kỹ hơn dữ liệu.

### Dữ liệu bí ngô - những nhận định ban đầu

Bạn nhận thấy điều gì về dữ liệu này? Bạn đã thấy dữ liệu bao gồm chuỗi, số, ô trống và các giá trị lạ mà bạn cần tìm cách diễn giải.

Bạn có thể đặt câu hỏi nào về dữ liệu này bằng kỹ thuật hồi quy? Chẳng hạn: "Dự đoán giá bí ngô được bán trong một tháng nhất định". Xem lại dữ liệu, bạn sẽ thấy cần thực hiện một số thay đổi để tạo cấu trúc dữ liệu phù hợp cho tác vụ này.
## Bài tập - phân tích dữ liệu bí ngô

Hãy sử dụng [Pandas](https://pandas.pydata.org/), (tên này là viết tắt của `Python Data Analysis`) một công cụ rất hữu ích để định hình dữ liệu, phân tích và chuẩn bị dữ liệu bí ngô này.

### Trước tiên, kiểm tra ngày bị thiếu

Trước tiên, bạn cần thực hiện các bước để kiểm tra ngày bị thiếu:

1. Chuyển đổi ngày sang định dạng tháng (đây là ngày tháng theo định dạng Hoa Kỳ, nên định dạng là `MM/DD/YYYY`).
2. Trích xuất tháng sang một cột mới.

Mở tệp _notebook.ipynb_ trong Visual Studio Code và nhập bảng tính vào một dataframe Pandas mới.

1. Sử dụng `head()` để xem năm hàng đầu tiên.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Bạn sẽ dùng hàm nào để xem năm hàng cuối cùng?

1. Kiểm tra xem dataframe hiện tại có dữ liệu bị thiếu hay không:

    ```python
    pumpkins.isnull().sum()
    ```

    Có dữ liệu bị thiếu, nhưng có thể điều đó không ảnh hưởng đến tác vụ hiện tại.

1. Để dataframe dễ thao tác hơn, hãy chỉ chọn những cột bạn cần bằng cách sử dụng `loc` hàm trích xuất một nhóm hàng từ dataframe ban đầu (được truyền làm tham số thứ nhất) và các cột (được truyền làm tham số thứ hai). Biểu thức `:` trong ví dụ bên dưới có nghĩa là "tất cả các hàng".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Thứ hai, xác định giá trung bình của bí ngô

Hãy nghĩ cách xác định giá trung bình của một quả bí ngô trong một tháng nhất định. Bạn sẽ chọn những cột nào cho tác vụ này? Gợi ý: bạn sẽ cần 3 cột.

Lời giải: lấy giá trị trung bình của các cột `Low Price` và `High Price` để điền vào cột Price mới, đồng thời chuyển đổi cột Date để chỉ hiển thị tháng. May mắn là theo kết quả kiểm tra ở trên, không có dữ liệu nào bị thiếu về ngày tháng hoặc giá cả.

1. Để tính giá trung bình, hãy thêm đoạn mã sau:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Bạn có thể in bất kỳ dữ liệu nào mình muốn kiểm tra bằng `print(month)`.

2. Bây giờ, hãy sao chép dữ liệu đã chuyển đổi vào một dataframe Pandas mới:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    In dataframe ra sẽ cho bạn thấy một tập dữ liệu sạch, ngăn nắp để xây dựng mô hình hồi quy mới.

### Khoan đã! Có điều gì đó không ổn ở đây

Nếu nhìn vào cột `Package` này, bạn sẽ thấy bí ngô được bán theo nhiều quy cách khác nhau. Một số được bán theo đơn vị '1 1/9 bushel', một số theo đơn vị '1/2 bushel', một số bán theo từng quả, một số theo pound, và một số được đóng trong các thùng lớn có chiều rộng khác nhau.

> Có vẻ rất khó cân bí ngô một cách nhất quán

Khi xem kỹ dữ liệu gốc, thật thú vị khi thấy những mục có `Unit of Sale` bằng 'EACH' hoặc 'PER BIN' cũng có đơn vị `Package` là inch, bin hoặc 'each'. Có vẻ rất khó cân bí ngô một cách nhất quán, vì vậy hãy lọc dữ liệu để chỉ chọn những quả bí ngô có chuỗi 'bushel' trong cột `Package` .

1. Thêm bộ lọc ở đầu tệp, bên dưới phần nhập .csv ban đầu:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Nếu in dữ liệu lúc này, bạn sẽ thấy chỉ còn khoảng 415 hàng chứa bí ngô được bán theo bushel.

### Khoan đã! Còn một việc nữa cần làm

Bạn có nhận thấy số lượng bushel thay đổi theo từng hàng không? Bạn cần chuẩn hóa giá để hiển thị giá theo mỗi bushel, vì vậy hãy tính toán để quy đổi thống nhất.

1. Thêm các dòng này sau đoạn mã tạo dataframe new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Theo [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), trọng lượng của một bushel phụ thuộc vào loại nông sản, vì đây là đơn vị đo thể tích. "Ví dụ, một bushel cà chua được cho là nặng 56 pound... Lá và rau xanh chiếm nhiều thể tích nhưng nhẹ hơn, nên một bushel rau bina chỉ nặng 20 pound." Mọi thứ khá phức tạp! Chúng ta không cần quy đổi bushel sang pound, mà thay vào đó hãy tính giá theo bushel. Tuy nhiên, toàn bộ quá trình tìm hiểu về các bushel bí ngô này cho thấy việc hiểu rõ bản chất dữ liệu quan trọng đến mức nào!

Giờ đây, bạn có thể phân tích giá theo đơn vị dựa trên số đo bushel. Nếu in dữ liệu thêm một lần nữa, bạn sẽ thấy dữ liệu đã được chuẩn hóa.

✅ Bạn có nhận thấy bí ngô bán theo nửa bushel có giá rất cao không? Bạn có đoán được lý do không? Gợi ý: bí ngô nhỏ đắt hơn nhiều so với bí ngô lớn, có lẽ vì mỗi bushel chứa được nhiều quả hơn do bí ngô lớn dùng làm bánh chiếm nhiều thể tích bên trong nhưng rỗng ruột.

## Chiến lược trực quan hóa

Một phần công việc của nhà khoa học dữ liệu là thể hiện chất lượng và bản chất của dữ liệu họ đang làm việc. Để làm điều này, họ thường tạo ra các hình ảnh trực quan thú vị như đồ thị, biểu đồ và sơ đồ, thể hiện những khía cạnh khác nhau của dữ liệu. Nhờ đó, họ có thể trực quan cho thấy các mối quan hệ và khoảng trống vốn khó phát hiện.

[![ML dành cho người mới bắt đầu - Cách trực quan hóa dữ liệu bằng Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn trực quan hóa dữ liệu cho bài học này.

Hình ảnh trực quan cũng có thể giúp xác định kỹ thuật học máy phù hợp nhất với dữ liệu. Chẳng hạn, biểu đồ phân tán có các điểm gần như nằm trên một đường thẳng cho thấy dữ liệu phù hợp để thực hiện hồi quy tuyến tính.

Một thư viện trực quan hóa dữ liệu hoạt động hiệu quả trong Jupyter notebook là [Matplotlib](https://matplotlib.org/) (mà bạn cũng đã thấy trong bài học trước).

> Tìm hiểu thêm về trực quan hóa dữ liệu qua [các hướng dẫn này](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Bài tập - thử nghiệm với Matplotlib

Hãy thử tạo một số biểu đồ cơ bản để hiển thị dataframe mới vừa tạo. Biểu đồ đường cơ bản sẽ thể hiện điều gì?

1. Nhập Matplotlib ở đầu tệp, bên dưới phần nhập Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Chạy lại toàn bộ notebook để làm mới dữ liệu.
1. Ở cuối notebook, thêm một ô để vẽ dữ liệu dưới dạng biểu đồ hộp:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Biểu đồ phân tán thể hiện mối quan hệ giữa giá và tháng](../../../../translated_images/vi/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Làm cho biểu đồ hữu ích

Để biểu đồ hiển thị dữ liệu hữu ích, bạn thường cần nhóm dữ liệu theo một cách nào đó. Hãy thử tạo một biểu đồ có trục y hiển thị các tháng và dữ liệu thể hiện phân bố.

1. Thêm một ô để tạo biểu đồ cột nhóm:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Biểu đồ cột thể hiện mối quan hệ giữa giá và tháng](../../../../translated_images/vi/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Bài tập - thử nghiệm với Seaborn

Matplotlib rất mạnh, nhưng có thể cần khá nhiều mã để tạo ra một biểu đồ hoàn thiện. [Seaborn](https://seaborn.pydata.org/) là một thư viện được xây dựng _dựa trên_ Matplotlib, chuyên dùng để trực quan hóa dữ liệu thống kê. Thư viện này hoạt động trực tiếp với dataframe Pandas, áp dụng sẵn các kiểu trình bày đẹp mắt và cho phép bạn tạo biểu đồ giàu thông tin với ít mã hơn nhiều. Vì Seaborn trả về các đối tượng Matplotlib, bạn vẫn có thể dùng mọi thứ đã biết về Matplotlib để tinh chỉnh kết quả.

> Nếu chưa cài Seaborn, hãy cài đặt bằng `pip install seaborn`.

1. Nhập Seaborn ở đầu notebook, bên dưới các thư viện đã nhập khác. Theo quy ước, thư viện này được nhập với tên `sns`:

    ```python
    import seaborn as sns
    ```

### Biểu đồ phân tán để thể hiện mối quan hệ

Một phần quan trọng trong quá trình khám phá dữ liệu trước khi xây dựng mô hình là tìm kiếm các _mối quan hệ_ giữa các biến. Một [biểu đồ phân tán](https://en.wikipedia.org/wiki/Scatter_plot) là một trong những công cụ tốt nhất cho việc này: nếu các điểm có vẻ nằm dọc theo một đường thẳng, hai biến có thể có tương quan với nhau, đây là dấu hiệu tốt cho thấy mô hình hồi quy tuyến tính có thể hoạt động hiệu quả.

1. Vẽ lại biểu đồ phân tán giá theo tháng đã tạo trước đó, lần này sử dụng [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (biểu đồ quan hệ)của Seaborn, hoạt động trực tiếp với các cột trong dataframe của bạn:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Biểu đồ phân tán của Seaborn thể hiện mối quan hệ giữa giá và tháng](../../../../translated_images/vi/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Bạn có thể chuyển sang biểu đồ đường bằng cách truyền `kind="line"`. Seaborn thậm chí còn vẽ một dải tô bóng thể hiện khoảng tin cậy quanh đường:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Biểu đồ đường của Seaborn thể hiện mối quan hệ giữa giá và tháng](../../../../translated_images/vi/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Biểu đồ cột để thể hiện phân phối

Trước đó, bạn đã tự nhóm dữ liệu để tạo biểu đồ cột bằng Matplotlib. Seaborn có hàm [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (biểu đồ phân loại) có thể tự thực hiện việc nhóm và tổng hợp dữ liệu cho bạn. Theo mặc định, `kind="bar"` hiển thị giá trị trung bình của từng danh mục cùng với một đường màu đen biểu thị khoảng tin cậy.

1. Tạo biểu đồ cột thể hiện giá trung bình theo tháng:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Biểu đồ cột Seaborn thể hiện phân phối giá theo tháng](../../../../translated_images/vi/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Bản đồ nhiệt để thể hiện tương quan

Biểu đồ phân tán so sánh từng cặp hai biến. Khi có nhiều cột dạng số, một [bản đồ nhiệt](https://en.wikipedia.org/wiki/Heat_map) cho phép bạn xem mức độ liên hệ giữa _từng_ cặp cột cùng lúc. Đây là cách phổ biến để xác định những đặc trưng nào tương quan mạnh nhất trước khi chọn dữ liệu đưa vào mô hình (và loại biểu đồ này cũng được dùng sau đó để hiển thị ma trận nhầm lẫn trong bài toán phân loại).

1. Tạo ma trận tương quan bằng Pandas, sau đó vẽ nó bằng Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Tùy chọn `annot=True` sẽ in các giá trị tương quan trong từng ô:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Bản đồ nhiệt Seaborn thể hiện tương quan giữa các cột dạng số](../../../../translated_images/vi/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib hay Seaborn?

Cả hai thư viện đều đáng để tìm hiểu:

- **Matplotlib** cho phép bạn kiểm soát tỉ mỉ mọi thành phần của biểu đồ và là nền tảng mà gần như mọi thư viện vẽ biểu đồ Python khác được xây dựng dựa trên.
- **Seaborn** cung cấp các hàm cấp cao hơn và thiết lập mặc định đẹp mắt cho biểu đồ thống kê, hoạt động trực tiếp với dataframe và thường giúp phân tích dữ liệu khám phá nhanh hơn.

Một quy trình làm việc phổ biến là dùng Seaborn để nhanh chóng khám phá dữ liệu, sau đó chuyển sang Matplotlib khi cần tùy chỉnh chi tiết.

---

## 🚀Thử thách

Khám phá các loại hình trực quan hóa khác nhau mà Matplotlib và Seaborn cung cấp. Những loại nào phù hợp nhất với các bài toán hồi quy?

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ôn tập và tự học

Tìm hiểu nhiều cách trực quan hóa dữ liệu. Hãy lập danh sách các thư viện hiện có và ghi chú thư viện nào phù hợp nhất với từng loại tác vụ, chẳng hạn như trực quan hóa 2D so với 3D. Bạn khám phá được điều gì?

## Bài tập

[Khám phá trực quan hóa](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->