# Giới thiệu về phân cụm

Phân cụm là một dạng [Học không giám sát](https://wikipedia.org/wiki/Unsupervised_learning) giả định rằng tập dữ liệu chưa được gán nhãn hoặc dữ liệu đầu vào không được ghép với các đầu ra đã xác định trước. Phương pháp này sử dụng nhiều thuật toán để sắp xếp dữ liệu chưa gán nhãn và tạo ra các nhóm dựa trên những mẫu hình nhận diện được trong dữ liệu. 

[![No One Like You của PSquare](https://img.youtube.com/vi/ty2advRiWJM/0.jpg)](https://youtu.be/ty2advRiWJM "No One Like You by PSquare")

> 🎥 Nhấp vào hình ảnh phía trên để xem video. Trong lúc học về học máy với phân cụm, hãy thưởng thức vài giai điệu Dance Hall Nigeria — đây là một ca khúc được đánh giá cao của PSquare phát hành năm 2014.

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/27)

### Giới thiệu

[Phân cụm](https://doi.org/10.1007/978-0-387-30164-8_124) rất hữu ích cho việc khám phá dữ liệu. Hãy xem liệu phương pháp này có thể giúp phát hiện xu hướng và mẫu hình trong cách khán giả Nigeria nghe nhạc hay không.

✅ Hãy dành một phút suy nghĩ về những ứng dụng của phân cụm. Trong đời thực, việc phân cụm diễn ra mỗi khi bạn có một đống quần áo cần phân loại quần áo của các thành viên trong gia đình 🧦👕👖🩲. Trong khoa học dữ liệu, phân cụm được dùng khi phân tích sở thích của người dùng hoặc xác định đặc điểm của một tập dữ liệu chưa được gán nhãn. Theo một cách nào đó, phân cụm giúp sắp xếp sự hỗn độn, giống như ngăn kéo đựng tất.

[![Giới thiệu về ML](https://img.youtube.com/vi/esmzYhuFnds/0.jpg)](https://youtu.be/esmzYhuFnds "Introduction to Clustering")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: John Guttag của MIT giới thiệu về phân cụm

Trong môi trường chuyên nghiệp, phân cụm có thể được dùng để xác định những yếu tố như phân khúc thị trường, chẳng hạn như nhóm tuổi nào mua mặt hàng nào. Một ứng dụng khác là phát hiện bất thường, có thể dùng để phát hiện gian lận trong tập dữ liệu giao dịch thẻ tín dụng. Hoặc bạn có thể dùng phân cụm để xác định khối u trong một loạt ảnh quét y tế. 

✅ Hãy dành một phút suy nghĩ xem bạn có thể đã bắt gặp phân cụm «trong thực tế» như thế nào, trong lĩnh vực ngân hàng, thương mại điện tử hoặc kinh doanh.

> 🎓 Điều thú vị là phân tích cụm bắt nguồn từ các lĩnh vực Nhân học và Tâm lý học vào những năm 1930. Bạn có thể hình dung phương pháp này đã được sử dụng như thế nào không?

Ngoài ra, bạn có thể dùng phương pháp này để nhóm các kết quả tìm kiếm — chẳng hạn theo liên kết mua sắm, hình ảnh hoặc bài đánh giá. Phân cụm hữu ích khi bạn có một tập dữ liệu lớn muốn thu gọn và phân tích chi tiết hơn; vì vậy, kỹ thuật này có thể được dùng để tìm hiểu dữ liệu trước khi xây dựng các mô hình khác.

✅ Khi dữ liệu đã được sắp xếp thành các cụm, bạn gán cho dữ liệu một ID cụm. Kỹ thuật này có thể hữu ích để bảo vệ quyền riêng tư của tập dữ liệu: thay vì dùng dữ liệu nhận dạng có thể tiết lộ nhiều thông tin hơn, bạn có thể tham chiếu đến một điểm dữ liệu bằng ID cụm của nó. Bạn có nghĩ ra lý do nào khác để dùng ID cụm thay vì các yếu tố khác trong cụm để nhận diện nó không?

Tìm hiểu sâu hơn về các kỹ thuật phân cụm trong [mô-đun học tập này](https://docs.microsoft.com/learn/modules/train-evaluate-cluster-models?WT.mc_id=academic-77952-leestott)
## Bắt đầu với phân cụm

[Scikit-learn cung cấp một loạt lớn](https://scikit-learn.org/stable/modules/clustering.html) các phương pháp để thực hiện phân cụm. Loại phương pháp bạn chọn sẽ tùy thuộc vào trường hợp sử dụng. Theo tài liệu hướng dẫn, mỗi phương pháp có những ưu điểm khác nhau. Sau đây là bảng rút gọn về các phương pháp Scikit-learn hỗ trợ cùng những trường hợp sử dụng phù hợp:

| Tên phương pháp                  | Trường hợp sử dụng                                                               |
| :--------------------------- | :--------------------------------------------------------------------- |
| K-Means                      | mục đích chung, quy nạp                                             |
| Lan truyền tương đồng         | nhiều cụm không đồng đều, quy nạp                                       |
| Mean-shift                   | nhiều cụm không đồng đều, quy nạp                                       |
| Phân cụm phổ          | ít cụm đồng đều, ngoại suy                                       |
| Phân cụm phân cấp Ward | nhiều cụm có ràng buộc, ngoại suy                               |
| Phân cụm kết tụ     | nhiều cụm có ràng buộc, khoảng cách phi Euclid, ngoại suy               |
| DBSCAN                       | hình học không phẳng, cụm không đồng đều, ngoại suy                       |
| OPTICS                       | hình học không phẳng, cụm không đồng đều với mật độ biến thiên, ngoại suy |
| Hỗn hợp Gaussian            | hình học phẳng, quy nạp                                               |
| BIRCH                        | tập dữ liệu lớn có giá trị ngoại lệ, quy nạp                                 |

> 🎓 Cách chúng ta tạo cụm phụ thuộc nhiều vào cách gom các điểm dữ liệu thành nhóm. Hãy cùng tìm hiểu một số thuật ngữ:
>
> 🎓 [«Ngoại suy» và «quy nạp»](https://wikipedia.org/wiki/Transduction_(machine_learning))
> 
> Suy luận ngoại suy được rút ra từ các trường hợp huấn luyện đã quan sát, ứng với những trường hợp kiểm tra cụ thể. Suy luận quy nạp được rút ra từ các trường hợp huấn luyện để hình thành những quy tắc tổng quát, rồi mới áp dụng các quy tắc đó cho những trường hợp kiểm tra. 
> 
> Ví dụ: Hãy tưởng tượng bạn có một tập dữ liệu chỉ được gán nhãn một phần. Một số mục là «đĩa than», một số là «CD», còn một số để trống. Nhiệm vụ của bạn là gán nhãn cho các mục còn trống. Nếu chọn cách tiếp cận quy nạp, bạn sẽ huấn luyện một mô hình để nhận diện «đĩa than» và «CD», rồi áp dụng các nhãn đó cho dữ liệu chưa được gán nhãn. Cách này sẽ gặp khó khăn khi phân loại những mục thực chất là «băng cassette». Ngược lại, cách tiếp cận ngoại suy xử lý dữ liệu chưa biết này hiệu quả hơn, vì nó nhóm các mục tương tự lại với nhau rồi gán nhãn cho cả nhóm. Trong trường hợp này, các cụm có thể đại diện cho «đồ vật âm nhạc hình tròn» và «đồ vật âm nhạc hình vuông». 
> 
> 🎓 [Hình học «không phẳng» và «phẳng»](https://datascience.stackexchange.com/questions/52260/terminology-flat-geometry-in-the-context-of-clustering)
> 
> Bắt nguồn từ thuật ngữ toán học, hình học không phẳng và hình học phẳng đề cập đến việc đo khoảng cách giữa các điểm bằng phương pháp «phẳng» ([Euclid](https://wikipedia.org/wiki/Euclidean_geometry)) hoặc «không phẳng» (phi Euclid) . 
>
>«Phẳng» trong ngữ cảnh này chỉ hình học Euclid (một phần của hình học này được dạy dưới tên hình học «mặt phẳng»), còn không phẳng chỉ hình học phi Euclid. Hình học có liên quan gì đến học máy? Vì cả hai lĩnh vực đều bắt nguồn từ toán học, hẳn phải có một cách chung để đo khoảng cách giữa các điểm trong cụm; việc đo đó có thể được thực hiện theo cách «phẳng» hoặc «không phẳng», tùy vào bản chất của dữ liệu. [Khoảng cách Euclid](https://wikipedia.org/wiki/Euclidean_distance) được đo bằng độ dài đoạn thẳng nối hai điểm. [Khoảng cách phi Euclid](https://wikipedia.org/wiki/Non-Euclidean_geometry) được đo dọc theo một đường cong. Nếu dữ liệu sau khi trực quan hóa có vẻ không nằm trên một mặt phẳng, bạn có thể cần dùng một thuật toán chuyên biệt để xử lý dữ liệu đó.
>
![Đồ họa thông tin về hình học phẳng và không phẳng](../../../../translated_images/vi/flat-nonflat.d1c8c6e2a96110c1.webp)
> Đồ họa thông tin của [Dasani Madipalli](https://twitter.com/dasani_decoded)
> 
> 🎓 [«Khoảng cách»](https://web.stanford.edu/class/cs345a/slides/12-clustering.pdf)
> 
> Các cụm được xác định bằng ma trận khoảng cách, chẳng hạn như khoảng cách giữa các điểm. Khoảng cách này có thể được đo theo một số cách. Cụm Euclid được xác định bằng giá trị trung bình của các điểm và có một «tâm» hay điểm trung tâm. Vì vậy, khoảng cách được đo từ tâm đó. Khoảng cách phi Euclid gắn với «điểm cụm», tức điểm gần các điểm khác nhất. Điểm cụm có thể được xác định theo nhiều cách.
> 
> 🎓 [«Có ràng buộc»](https://wikipedia.org/wiki/Constrained_clustering)
> 
> [Phân cụm có ràng buộc](https://web.cs.ucdavis.edu/~davidson/Publications/ICDMTutorial.pdf) đưa học «bán giám sát» vào phương pháp không giám sát này. Mối quan hệ giữa các điểm được đánh dấu là «không được liên kết» hoặc «phải liên kết», qua đó áp đặt một số quy tắc lên tập dữ liệu.
>
>Ví dụ: Nếu để một thuật toán tự do xử lý một loạt dữ liệu chưa được gán nhãn hoặc chỉ được gán nhãn một phần, các cụm mà thuật toán tạo ra có thể không đạt chất lượng tốt. Trong ví dụ trên, các cụm có thể gồm «đồ vật âm nhạc hình tròn», «đồ vật âm nhạc hình vuông», «đồ vật hình tam giác» và «bánh quy». Nếu đặt ra một số ràng buộc hoặc quy tắc cần tuân theo («món đồ phải làm bằng nhựa», «món đồ phải có khả năng phát ra âm nhạc») thì điều này có thể giúp «ràng buộc» thuật toán để đưa ra lựa chọn tốt hơn.
> 
> 🎓 «Mật độ»
> 
> Dữ liệu «nhiễu» được xem là «dày đặc». Khi xem xét, khoảng cách giữa các điểm trong từng cụm có thể cho thấy mật độ cao thấp khác nhau, hay «chen chúc», vì vậy cần phân tích dữ liệu bằng phương pháp phân cụm phù hợp. [Bài viết này](https://www.kdnuggets.com/2020/02/understanding-density-based-clustering.html) minh họa sự khác biệt giữa việc dùng phân cụm K-Means và các thuật toán HDBSCAN để khám phá tập dữ liệu nhiễu có mật độ cụm không đồng đều.

## Các thuật toán phân cụm

Có hơn 100 thuật toán phân cụm, và cách sử dụng chúng tùy thuộc vào bản chất của dữ liệu hiện có. Hãy cùng tìm hiểu một số thuật toán chính:

- **Phân cụm phân cấp**. Nếu một đối tượng được phân loại dựa trên mức độ gần với một đối tượng lân cận, thay vì với một đối tượng ở xa hơn, các cụm sẽ được hình thành dựa trên khoảng cách giữa các thành viên với những đối tượng khác. Phân cụm kết tụ của Scikit-learn là phương pháp phân cấp.

   ![Đồ họa thông tin về phân cụm phân cấp](../../../../translated_images/vi/hierarchical.bf59403aa43c8c47.webp)
   > Đồ họa thông tin của [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Phân cụm theo tâm**. Thuật toán phổ biến này yêu cầu chọn «k», tức số cụm cần tạo. Sau đó, thuật toán xác định tâm của một cụm và gom dữ liệu xung quanh tâm đó. [Phân cụm K-means](https://wikipedia.org/wiki/K-means_clustering) là một dạng phân cụm theo tâm phổ biến. Tâm được xác định bằng giá trị trung bình gần nhất, do đó có tên gọi này. Tổng bình phương khoảng cách đến cụm được tối thiểu hóa.

   ![Đồ họa thông tin về phân cụm theo tâm](../../../../translated_images/vi/centroid.097fde836cf6c918.webp)
   > Đồ họa thông tin của [Dasani Madipalli](https://twitter.com/dasani_decoded)

- **Phân cụm dựa trên phân phối**. Dựa trên mô hình thống kê, phân cụm dựa trên phân phối tập trung vào việc xác định xác suất một điểm dữ liệu thuộc về một cụm, rồi gán điểm đó vào cụm tương ứng. Các phương pháp hỗn hợp Gaussian thuộc loại này.

- **Phân cụm dựa trên mật độ**. Các điểm dữ liệu được gán vào cụm dựa trên mật độ của chúng, hay cách chúng tụ lại với nhau. Những điểm dữ liệu nằm xa nhóm được xem là giá trị ngoại lệ hoặc nhiễu. DBSCAN, Mean-shift và OPTICS thuộc loại phân cụm này.

- **Phân cụm dựa trên lưới**. Đối với tập dữ liệu đa chiều, một lưới được tạo ra và dữ liệu được chia vào các ô của lưới, từ đó hình thành các cụm.

## Bài tập — phân cụm dữ liệu của bạn

Trực quan hóa phù hợp giúp ích rất nhiều cho kỹ thuật phân cụm, vì vậy hãy bắt đầu bằng cách trực quan hóa dữ liệu âm nhạc của chúng ta. Bài tập này sẽ giúp chúng ta quyết định nên sử dụng phương pháp phân cụm nào để phù hợp nhất với bản chất của dữ liệu.

1. Mở tệp [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/1-Visualize/notebook.ipynb) trong thư mục này.

1. Nhập `Seaborn` để trực quan hóa dữ liệu thật tốt.

    ```python
    !pip install seaborn
    ```

1. Thêm dữ liệu bài hát từ [_nigerian-songs.csv_](https://github.com/microsoft/ML-For-Beginners/blob/main/5-Clustering/data/nigerian-songs.csv). Tải một dataframe chứa một số dữ liệu về các bài hát. Hãy sẵn sàng khám phá dữ liệu này bằng cách nhập các thư viện và xuất dữ liệu ra:

    ```python
    import matplotlib.pyplot as plt
    import pandas as pd
    
    df = pd.read_csv("../data/nigerian-songs.csv")
    df.head()
    ```

    Kiểm tra vài dòng dữ liệu đầu tiên:

    |     | name                     | album                        | artist              | artist_top_genre | release_date | length | popularity | danceability | acousticness | energy | instrumentalness | liveness | loudness | speechiness | tempo   | time_signature |
    | --- | ------------------------ | ---------------------------- | ------------------- | ---------------- | ------------ | ------ | ---------- | ------------ | ------------ | ------ | ---------------- | -------- | -------- | ----------- | ------- | -------------- |
    | 0   | Sparky                   | Mandy & The Jungle           | Cruel Santino       | alternative r&b  | 2019         | 144000 | 48         | 0.666        | 0.851        | 0.42   | 0.534            | 0.11     | -6.699   | 0.0829      | 133.015 | 5              |
    | 1   | shuga rush               | EVERYTHING YOU HEARD IS TRUE | Odunsi (The Engine) | afropop          | 2020         | 89488  | 30         | 0.71         | 0.0822       | 0.683  | 0.000169         | 0.101    | -5.64    | 0.36        | 129.993 | 3              |
    | 2   | LITT!                    | LITT!                        | AYLØ                | indie r&b        | 2018         | 207758 | 40         | 0.836        | 0.272        | 0.564  | 0.000537         | 0.11     | -7.127   | 0.0424      | 130.005 | 4              |
    | 3   | Confident / Feeling Cool | Enjoy Your Life              | Lady Donli          | nigerian pop     | 2019         | 175135 | 14         | 0.894        | 0.798        | 0.611  | 0.000187         | 0.0964   | -4.961   | 0.113       | 111.087 | 4              |
    | 4   | wanted you               | rare.                        | Odunsi (The Engine) | afropop          | 2018         | 152049 | 25         | 0.702        | 0.116        | 0.833  | 0.91             | 0.348    | -6.044   | 0.0447      | 105.115 | 4              |

1. Tìm hiểu một số thông tin về dataframe bằng cách gọi `info()`:

    ```python
    df.info()
    ```

   Kết quả trông như sau:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 530 entries, 0 to 529
    Data columns (total 16 columns):
     #   Column            Non-Null Count  Dtype  
    ---  ------            --------------  -----  
     0   name              530 non-null    object 
     1   album             530 non-null    object 
     2   artist            530 non-null    object 
     3   artist_top_genre  530 non-null    object 
     4   release_date      530 non-null    int64  
     5   length            530 non-null    int64  
     6   popularity        530 non-null    int64  
     7   danceability      530 non-null    float64
     8   acousticness      530 non-null    float64
     9   energy            530 non-null    float64
     10  instrumentalness  530 non-null    float64
     11  liveness          530 non-null    float64
     12  loudness          530 non-null    float64
     13  speechiness       530 non-null    float64
     14  tempo             530 non-null    float64
     15  time_signature    530 non-null    int64  
    dtypes: float64(8), int64(4), object(4)
    memory usage: 66.4+ KB
    ```

1. Kiểm tra lại xem có giá trị null nào không bằng cách gọi `isnull()` và xác minh tổng bằng 0:

    ```python
    df.isnull().sum()
    ```

    Có vẻ ổn:

    ```output
    name                0
    album               0
    artist              0
    artist_top_genre    0
    release_date        0
    length              0
    popularity          0
    danceability        0
    acousticness        0
    energy              0
    instrumentalness    0
    liveness            0
    loudness            0
    speechiness         0
    tempo               0
    time_signature      0
    dtype: int64
    ```

1. Mô tả dữ liệu:

    ```python
    df.describe()
    ```

    |       | release_date | length      | popularity | danceability | acousticness | energy   | instrumentalness | liveness | loudness  | speechiness | tempo      | time_signature |
    | ----- | ------------ | ----------- | ---------- | ------------ | ------------ | -------- | ---------------- | -------- | --------- | ----------- | ---------- | -------------- |
    | count | 530          | 530         | 530        | 530          | 530          | 530      | 530              | 530      | 530       | 530         | 530        | 530            |
    | mean  | 2015.390566  | 222298.1698 | 17.507547  | 0.741619     | 0.265412     | 0.760623 | 0.016305         | 0.147308 | -4.953011 | 0.130748    | 116.487864 | 3.986792       |
    | std   | 3.131688     | 39696.82226 | 18.992212  | 0.117522     | 0.208342     | 0.148533 | 0.090321         | 0.123588 | 2.464186  | 0.092939    | 23.518601  | 0.333701       |
    | min   | 1998         | 89488       | 0          | 0.255        | 0.000665     | 0.111    | 0                | 0.0283   | -19.362   | 0.0278      | 61.695     | 3              |
    | 25%   | 2014         | 199305      | 0          | 0.681        | 0.089525     | 0.669    | 0                | 0.07565  | -6.29875  | 0.0591      | 102.96125  | 4              |
    | 50%   | 2016         | 218509      | 13         | 0.761        | 0.2205       | 0.7845   | 0.000004         | 0.1035   | -4.5585   | 0.09795     | 112.7145   | 4              |
    | 75%   | 2017         | 242098.5    | 31         | 0.8295       | 0.403        | 0.87575  | 0.000234         | 0.164    | -3.331    | 0.177       | 125.03925  | 4              |
    | max   | 2020         | 511738      | 73         | 0.966        | 0.954        | 0.995    | 0.91             | 0.811    | 0.582     | 0.514       | 206.007    | 5              |

> 🤔 Nếu chúng ta đang làm việc với phân cụm, một phương pháp không giám sát không yêu cầu dữ liệu được gắn nhãn, tại sao lại hiển thị dữ liệu này cùng với nhãn? Trong giai đoạn khám phá dữ liệu, chúng rất hữu ích, nhưng không cần thiết để các thuật toán phân cụm hoạt động. Bạn cũng có thể xóa các tiêu đề cột và tham chiếu dữ liệu theo số cột. 

Hãy xem các giá trị tổng quát của dữ liệu. Lưu ý rằng popularity có thể là '0', biểu thị các bài hát không có thứ hạng. Chúng ta sẽ sớm xóa những giá trị đó.

1. Dùng biểu đồ thanh để tìm các thể loại phổ biến nhất:

    ```python
    import seaborn as sns
    
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top[:5].index,y=top[:5].values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    ![phổ biến nhất](../../../../translated_images/vi/popular.9c48d84b3386705f.webp)

✅ Nếu muốn xem thêm các giá trị hàng đầu, hãy đổi giá trị top `[:5]` thành một giá trị lớn hơn hoặc bỏ nó đi để xem tất cả.

Lưu ý, khi thể loại hàng đầu được ghi là 'Missing', điều đó có nghĩa là Spotify không phân loại thể loại đó, vậy hãy loại bỏ nó.

1. Loại bỏ dữ liệu bị thiếu bằng cách lọc chúng

    ```python
    df = df[df['artist_top_genre'] != 'Missing']
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

    Bây giờ hãy kiểm tra lại các thể loại:

    ![most popular](../../../../translated_images/vi/all-genres.1d56ef06cefbfcd6.webp)

1. Ba thể loại hàng đầu áp đảo bộ dữ liệu này. Hãy tập trung vào `afro dancehall`, `afropop`, và `nigerian pop`, đồng thời lọc bộ dữ liệu để loại bỏ mọi giá trị có popularity bằng 0 (nghĩa là thể loại đó không được phân loại theo popularity trong bộ dữ liệu và có thể được xem là nhiễu cho mục đích của chúng ta):

    ```python
    # value_counts() lists genres from most to least common; keep the names of the top three
    top_genres = df['artist_top_genre'].value_counts().index[:3]
    # Keep rows in one of those genres (isin) that also have a popularity above 0
    df = df[df['artist_top_genre'].isin(top_genres) & (df['popularity'] > 0)]
    top = df['artist_top_genre'].value_counts()
    plt.figure(figsize=(10,7))
    sns.barplot(x=top.index,y=top.values)
    plt.xticks(rotation=45)
    plt.title('Top genres',color = 'blue')
    ```

1. Thử nhanh để xem dữ liệu có tương quan theo cách đặc biệt mạnh nào không:

    ```python
    corrmat = df.corr(numeric_only=True)
    f, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corrmat, vmax=.8, square=True)
    ```

    ![tương quan](../../../../translated_images/vi/correlation.a9356bb798f5eea5.webp)

    The only strong correlation is between `energy` and `loudness`, which is not too surprising, given that loud music is usually pretty energetic. Otherwise, the correlations are relatively weak. It will be interesting to see what a clustering algorithm can make of this data.

    > 🎓 Note that correlation does not imply causation! We have proof of correlation but no proof of causation. An [amusing web site](https://tylervigen.com/spurious-correlations) has some visuals that emphasize this point.

Liệu trong bộ dữ liệu này có sự hội tụ nào giữa mức độ phổ biến được cảm nhận của bài hát và khả năng khiêu vũ không? FacetGrid cho thấy có những vòng tròn đồng tâm thẳng hàng, bất kể thể loại. Có thể nào thị hiếu ở Nigeria hội tụ ở một mức độ danceability nhất định đối với thể loại này?  

✅ Thử các điểm dữ liệu khác nhau (energy, loudness, speechiness) cùng nhiều thể loại âm nhạc khác hoặc khác biệt hơn. Bạn có thể khám phá ra điều gì? Hãy xem `df.describe()` bảng để thấy phân bố tổng quát của các điểm dữ liệu.

### Bài tập - phân bố dữ liệu

Xét theo mức độ phổ biến, liệu ba thể loại này có khác biệt đáng kể về cảm nhận khả năng khiêu vũ không?

1. Khảo sát phân bố popularity và danceability của ba thể loại hàng đầu trên các trục x và y.

    ```python
    sns.set_theme(style="ticks")
    
    g = sns.jointplot(
        data=df,
        x="popularity", y="danceability", hue="artist_top_genre",
        kind="kde",
    )
    ```

    Bạn có thể phát hiện các vòng tròn đồng tâm quanh một điểm hội tụ chung, thể hiện sự phân bố của các điểm.

    > 🎓 Note that this example uses a KDE (Kernel Density Estimate) graph that represents the data using a continuous probability density curve. This allows us to interpret data when working with multiple distributions.

    In general, the three genres align loosely in terms of their popularity and danceability. Determining clusters in this loosely-aligned data will be a challenge:

    ![distribution](../../../../translated_images/vi/distribution.9be11df42356ca95.webp)

1. Tạo biểu đồ phân tán:

    ```python
    sns.FacetGrid(df, hue="artist_top_genre", height=5) \
       .map(plt.scatter, "popularity", "danceability") \
       .add_legend()
    ```

    Biểu đồ phân tán trên cùng các trục cho thấy mô hình hội tụ tương tự

    ![Facetgrid](../../../../translated_images/vi/facetgrid.9b2e65ce707eba1f.webp)

Nhìn chung, trong phân cụm, bạn có thể dùng biểu đồ phân tán để thể hiện các cụm dữ liệu, vì vậy thành thạo kiểu trực quan hóa này rất hữu ích. Trong bài học tiếp theo, chúng ta sẽ lấy dữ liệu đã lọc này và dùng phân cụm k-means để khám phá các nhóm dữ liệu dường như chồng lấn lên nhau theo những cách thú vị.

---

## 🚀Thử thách

Để chuẩn bị cho bài học tiếp theo, hãy lập biểu đồ về các thuật toán phân cụm khác nhau mà bạn có thể tìm hiểu và sử dụng trong môi trường sản xuất. Phân cụm đang cố gắng giải quyết những loại vấn đề nào?

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/28)

## Ôn tập & Tự học

Như chúng ta đã tìm hiểu, trước khi áp dụng các thuật toán phân cụm, bạn nên hiểu rõ bản chất của bộ dữ liệu. Đọc thêm về chủ đề này [tại đây](https://www.kdnuggets.com/2019/10/right-clustering-algorithm.html)

[Bài viết hữu ích này](https://www.freecodecamp.org/news/8-clustering-algorithms-in-machine-learning-that-all-data-scientists-should-know/) hướng dẫn bạn tìm hiểu những cách khác nhau mà các thuật toán phân cụm khác nhau hoạt động với các hình dạng dữ liệu khác nhau.

## Bài tập

[Tìm hiểu các cách trực quan hóa khác dành cho phân cụm](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->