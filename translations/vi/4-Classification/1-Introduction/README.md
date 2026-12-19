# Giới thiệu về phân loại

Trong bốn bài học này, bạn sẽ khám phá một trọng tâm cơ bản của học máy cổ điển - _phân loại_. Chúng ta sẽ tìm hiểu cách sử dụng nhiều thuật toán phân loại với một bộ dữ liệu về những nền ẩm thực tuyệt vời của châu Á và Ấn Độ. Mong bạn đang đói bụng!

![chỉ một nhúm thôi!](../../../../translated_images/vi/pinch.1b035ec9ba7e0d40.webp)

> Cùng tôn vinh các nền ẩm thực châu Á trong những bài học này! Hình ảnh của [Jen Looper](https://twitter.com/jenlooper)

Phân loại là một dạng [học có giám sát](https://wikipedia.org/wiki/Supervised_learning) có nhiều điểm tương đồng với các kỹ thuật hồi quy. Nếu học máy chỉ xoay quanh việc dự đoán giá trị hoặc tên gọi cho các đối tượng bằng cách sử dụng bộ dữ liệu, thì phân loại thường được chia thành hai nhóm: _phân loại nhị phân_ và _phân loại đa lớp_.

[![Giới thiệu về phân loại](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: John Guttag của MIT giới thiệu về phân loại

Hãy nhớ:

- **Hồi quy tuyến tính** giúp bạn dự đoán mối quan hệ giữa các biến và đưa ra dự đoán chính xác về vị trí của một điểm dữ liệu mới so với đường thẳng đó. Vì vậy, chẳng hạn, bạn có thể dự đoán _giá bí ngô sẽ là bao nhiêu vào tháng Chín so với tháng Mười hai_, chẳng hạn.
- **Hồi quy logistic** giúp bạn xác định "các nhóm nhị phân": ở mức giá này, _quả bí ngô có màu cam hay không có màu cam_?

Phân loại sử dụng nhiều thuật toán để xác định nhãn hoặc lớp của một điểm dữ liệu theo những cách khác nhau. Hãy cùng làm việc với dữ liệu về ẩm thực này để xem liệu bằng cách quan sát một nhóm nguyên liệu, ta có thể xác định nguồn gốc ẩm thực của chúng hay không.

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Bài học này có phiên bản R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Giới thiệu

Phân loại là một trong những hoạt động cơ bản của các nhà nghiên cứu học máy và nhà khoa học dữ liệu. Từ việc phân loại nhị phân cơ bản một giá trị ("email này có phải thư rác không?"), đến phân loại và phân đoạn hình ảnh phức tạp bằng thị giác máy tính, việc có thể sắp xếp dữ liệu thành các lớp và đặt câu hỏi về chúng luôn hữu ích.

Diễn đạt quy trình theo cách khoa học hơn, phương pháp phân loại của bạn tạo ra một mô hình dự đoán cho phép lập bản đồ mối quan hệ giữa các biến đầu vào và biến đầu ra.

![phân loại nhị phân và đa lớp](../../../../translated_images/vi/binary-multiclass.b56d0c86c81105a6.webp)

> Các bài toán nhị phân và đa lớp mà thuật toán phân loại cần xử lý. Đồ họa thông tin của [Jen Looper](https://twitter.com/jenlooper)

Trước khi bắt đầu làm sạch, trực quan hóa dữ liệu và chuẩn bị dữ liệu cho các tác vụ học máy, hãy cùng tìm hiểu đôi chút về những cách khác nhau để khai thác học máy nhằm phân loại dữ liệu.

Bắt nguồn từ [thống kê](https://wikipedia.org/wiki/Statistical_classification), phân loại bằng học máy cổ điển sử dụng các đặc trưng, chẳng hạn như `smoker`, `weight`, và `age` để xác định _khả năng mắc bệnh X_. Là một kỹ thuật học có giám sát tương tự như các bài tập hồi quy bạn đã thực hiện trước đó, dữ liệu của bạn được gán nhãn và các thuật toán học máy sử dụng những nhãn đó để phân loại và dự đoán các lớp (hay 'đặc trưng') của một bộ dữ liệu và gán chúng vào một nhóm hoặc kết quả.

✅ Hãy dành chút thời gian hình dung một bộ dữ liệu về ẩm thực. Mô hình đa lớp có thể trả lời câu hỏi nào? Mô hình nhị phân có thể trả lời câu hỏi nào? Nếu muốn xác định liệu một nền ẩm thực nào đó có khả năng sử dụng cỏ cà ri hay không thì sao? Nếu muốn biết liệu từ một túi nguyên liệu gồm hoa hồi, atisô, súp lơ và cải ngựa, bạn có thể làm một món ăn Ấn Độ đặc trưng hay không thì sao?

[![Những chiếc giỏ bí ẩn kỳ quặc](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Nhấp vào hình ảnh phía trên để xem video. Toàn bộ ý tưởng của chương trình 'Chopped' xoay quanh 'chiếc giỏ bí ẩn', nơi các đầu bếp phải chế biến món ăn từ một lựa chọn nguyên liệu ngẫu nhiên. Chắc chắn một mô hình học máy sẽ hữu ích!

## Xin chào, 'bộ phân loại'

Câu hỏi chúng ta muốn đặt ra về bộ dữ liệu ẩm thực này thực ra là một câu hỏi **đa lớp**, vì chúng ta có nhiều nền ẩm thực quốc gia tiềm năng để xem xét. Với một nhóm nguyên liệu, dữ liệu sẽ thuộc lớp nào trong số nhiều lớp này?

Scikit-learn cung cấp nhiều thuật toán khác nhau để phân loại dữ liệu, tùy thuộc vào loại bài toán bạn muốn giải quyết. Trong hai bài học tiếp theo, bạn sẽ tìm hiểu một số thuật toán trong đó.

## Bài tập - làm sạch và cân bằng dữ liệu

Nhiệm vụ đầu tiên cần làm, trước khi bắt đầu dự án này, là làm sạch dữ liệu và tìm hiểu cách **cân bằng** dữ liệu. Hãy bắt đầu với tệp trống _notebook.ipynb_ trong thư mục gốc này.

Điều đầu tiên cần cài đặt là [imblearn](https://imbalanced-learn.org/stable/). Đây là một gói Scikit-learn giúp bạn cân bằng dữ liệu tốt hơn (bạn sẽ tìm hiểu thêm về tác vụ này sau ít phút nữa).

1. Để cài đặt `imblearn`, hãy chạy `pip install`, như sau:

    ```python
    pip install imblearn
    ```

1. Nhập các gói cần thiết để nhập dữ liệu và trực quan hóa dữ liệu; đồng thời nhập `SMOTE` từ `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Giờ bạn đã sẵn sàng để đọc và nhập dữ liệu ở bước tiếp theo.

1. Nhiệm vụ tiếp theo là nhập dữ liệu:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Sử dụng `read_csv()` sẽ đọc nội dung của tệp csv _cusines.csv_ và lưu nội dung đó vào biến `df`.

1. Kiểm tra hình dạng của dữ liệu:

    ```python
    df.head()
    ```

   Năm hàng đầu tiên trông như sau:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Lấy thông tin về dữ liệu này bằng cách gọi `info()`:

    ```python
    df.info()
    ```

    Kết quả của bạn sẽ có dạng:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Bài tập - tìm hiểu về ẩm thực

Giờ đây công việc bắt đầu trở nên thú vị hơn. Hãy khám phá phân bố dữ liệu theo từng nền ẩm thực 

1. Vẽ dữ liệu dưới dạng biểu đồ cột bằng cách gọi `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![phân bố dữ liệu ẩm thực](../../../../translated_images/vi/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Tìm hiểu lượng dữ liệu có sẵn cho mỗi nền ẩm thực và in ra:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    kết quả sẽ có dạng như sau:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Khám phá nguyên liệu

Giờ đây bạn có thể đào sâu hơn vào dữ liệu và tìm hiểu những nguyên liệu điển hình của từng nền ẩm thực. Bạn nên loại bỏ dữ liệu lặp lại gây nhầm lẫn giữa các nền ẩm thực, vậy hãy cùng tìm hiểu vấn đề này.

1. Tạo một hàm `create_ingredient()` trong Python để tạo một khung dữ liệu nguyên liệu. Hàm này sẽ bắt đầu bằng cách loại bỏ một cột không hữu ích rồi sắp xếp các nguyên liệu theo số lần xuất hiện:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Giờ đây bạn có thể dùng hàm đó để xem mười nguyên liệu phổ biến nhất theo từng nền ẩm thực.

1. Gọi `create_ingredient()` và vẽ biểu đồ bằng cách gọi `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![Thái Lan](../../../../translated_images/vi/thai.0269dbab2e78bd38.webp)

1. Thực hiện tương tự với dữ liệu Nhật Bản:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![Nhật Bản](../../../../translated_images/vi/japanese.30260486f2a05c46.webp)

1. Tiếp theo là các nguyên liệu Trung Quốc:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![Trung Quốc](../../../../translated_images/vi/chinese.e62cafa5309f111a.webp)

1. Vẽ biểu đồ các nguyên liệu Ấn Độ:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![Ấn Độ](../../../../translated_images/vi/indian.2c4292002af1a1f9.webp)

1. Cuối cùng, vẽ biểu đồ các nguyên liệu Hàn Quốc:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![Hàn Quốc](../../../../translated_images/vi/korean.4a4f0274f3d9805a.webp)

1. Giờ hãy loại bỏ những nguyên liệu phổ biến nhất gây nhầm lẫn giữa các nền ẩm thực khác nhau bằng cách gọi `drop()`: 

   Ai cũng thích cơm, tỏi và gừng!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Cân bằng bộ dữ liệu

Giờ bạn đã làm sạch dữ liệu, hãy dùng [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) - "Kỹ thuật tăng mẫu tổng hợp cho lớp thiểu số" - để cân bằng dữ liệu.

Đây chỉ là phần minh họa: chúng ta sẽ lưu dữ liệu gốc đã làm sạch, chứ không lưu những mẫu tổng hợp này. Trong các bài học tiếp theo, trước tiên hãy chia dữ liệu rồi chỉ áp dụng SMOTE cho tập huấn luyện. Lấy mẫu lại trước khi chia sẽ làm rò rỉ thông tin giữa các mẫu huấn luyện và kiểm tra, đồng thời có thể làm tăng giả tạo điểm đánh giá. Tập kiểm tra chỉ nên chứa các mẫu gốc với phân bố lớp tự nhiên của chúng. Khi xác thực chéo, hãy sử dụng một `imblearn` pipeline để SMOTE chỉ chạy bên trong mỗi phần huấn luyện.

1. Gọi `fit_resample()`, chiến lược này tạo ra các mẫu mới bằng phép nội suy.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Cân bằng dữ liệu sẽ giúp bạn đạt kết quả tốt hơn khi phân loại dữ liệu. Hãy nghĩ về bài toán phân loại nhị phân. Nếu phần lớn dữ liệu thuộc về một lớp, mô hình học máy sẽ dự đoán lớp đó thường xuyên hơn chỉ vì có nhiều dữ liệu thuộc lớp này hơn. Cân bằng dữ liệu giúp xử lý dữ liệu bị lệch và giảm tình trạng mất cân bằng này. 

1. Giờ đây bạn có thể kiểm tra số lượng nhãn theo từng nguyên liệu:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Kết quả của bạn sẽ có dạng như sau:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Dữ liệu đã sạch đẹp, cân bằng và vô cùng ngon miệng! 

1. Bước cuối cùng là kết hợp các nhãn gốc với các đặc trưng đã làm sạch, đồng thời giữ lại dữ liệu chưa cân bằng để dùng trong các bài học sau:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Bạn có thể xem lại dữ liệu một lần nữa bằng cách sử dụng `cleaned_df.head()` và `cleaned_df.info()`. Hãy lưu một bản sao dữ liệu này để dùng trong các bài học sau:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Tệp CSV mới này hiện có trong thư mục dữ liệu gốc.

---

## 🚀Thử thách

Chương trình học này có một số bộ dữ liệu thú vị. Hãy khám phá các `data` thư mục và xem có bộ dữ liệu nào phù hợp để phân loại nhị phân hoặc đa lớp không. Bạn sẽ đặt những câu hỏi nào về bộ dữ liệu này?

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Ôn tập và tự học

Khám phá API của SMOTE. Phương pháp này phù hợp nhất với những trường hợp sử dụng nào? Nó giải quyết những vấn đề gì?

## Bài tập 

[Khám phá các phương pháp phân loại](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->