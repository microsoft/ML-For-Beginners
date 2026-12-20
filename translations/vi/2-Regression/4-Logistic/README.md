# Hồi quy logistic để dự đoán các nhóm

![Infographic về hồi quy logistic và hồi quy tuyến tính](../../../../translated_images/vi/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Bài học này có phiên bản R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Giới thiệu

Trong bài học cuối cùng này về Hồi quy, một trong những kỹ thuật _kinh điển_ cơ bản của học máy, chúng ta sẽ tìm hiểu về Hồi quy logistic. Bạn có thể dùng kỹ thuật này để khám phá các mẫu nhằm dự đoán các nhóm nhị phân. Viên kẹo này có phải sô-cô-la không? Căn bệnh này có lây không? Khách hàng này có chọn sản phẩm này không? 

Trong bài học này, bạn sẽ tìm hiểu:

- Một thư viện trực quan hóa dữ liệu mới
- Các kỹ thuật hồi quy logistic

✅ Tìm hiểu sâu hơn về cách làm việc với loại hồi quy này trong [mô-đun học tập](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Điều kiện tiên quyết

Sau khi làm việc với dữ liệu bí ngô, giờ đây chúng ta đã đủ quen thuộc để nhận ra có một nhóm nhị phân mà ta có thể sử dụng: `Color`.

Hãy xây dựng một mô hình hồi quy logistic để dự đoán, dựa trên một số biến, _màu sắc có khả năng có của một quả bí ngô_ (màu cam 🎃 hay màu trắng 👻).

> Tại sao chúng ta lại nói về phân loại nhị phân trong một nhóm bài học về hồi quy? Chỉ vì thuận tiện về mặt ngôn từ; hồi quy logistic [thực chất là một phương pháp phân loại](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), dù dựa trên mô hình tuyến tính. Hãy tìm hiểu các cách phân loại dữ liệu khác trong nhóm bài học tiếp theo.

## Xác định câu hỏi

Với mục đích của chúng ta, ta sẽ biểu diễn điều này dưới dạng nhị phân: “Trắng” hoặc “Không trắng”. Trong tập dữ liệu còn có nhóm “sọc”, nhưng số lượng rất ít nên ta sẽ không dùng nhóm này. Dù sao thì nhóm đó cũng biến mất khi ta loại bỏ các giá trị null khỏi tập dữ liệu.

> 🎃 Thông tin thú vị: đôi khi chúng ta gọi bí ngô trắng là bí ngô “ma”. Chúng không dễ để khoét tạo hình, vì vậy không phổ biến bằng bí ngô màu cam, nhưng trông rất bắt mắt! Vậy chúng ta cũng có thể diễn đạt lại câu hỏi như sau: “Ma” hay “Không phải ma”. 👻

## Giới thiệu về hồi quy logistic

Hồi quy logistic khác hồi quy tuyến tính mà bạn đã học trước đây ở một vài điểm quan trọng.

[![Học máy cho người mới bắt đầu - Tìm hiểu về hồi quy logistic trong phân loại bằng học máy](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Nhấp vào hình trên để xem video tổng quan ngắn về hồi quy logistic.

### Phân loại nhị phân

Hồi quy logistic không có những tính năng giống như hồi quy tuyến tính. Phương pháp thứ nhất đưa ra dự đoán về một nhóm nhị phân (“trắng hoặc không trắng”) trong khi phương pháp thứ hai có thể dự đoán các giá trị liên tục, chẳng hạn như dựa vào nơi xuất xứ và thời điểm thu hoạch của quả bí ngô, _giá của nó sẽ tăng bao nhiêu_.

![Mô hình phân loại bí ngô](../../../../translated_images/vi/pumpkin-classifier.562771f104ad5436.webp)
> Infographic của [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Các kiểu phân loại khác

Có những kiểu hồi quy logistic khác, bao gồm hồi quy đa thức và hồi quy thứ bậc:

- **Đa thức**, bao gồm nhiều hơn một nhóm — “Cam, Trắng và Sọc”.
- **Thứ bậc**, bao gồm các nhóm có thứ tự; hữu ích nếu chúng ta muốn sắp xếp các kết quả theo một trật tự hợp lý, chẳng hạn như bí ngô được xếp theo một số kích cỡ nhất định (mini,sm,med,lg,xl,xxl).

![Hồi quy đa thức và hồi quy thứ bậc](../../../../translated_images/vi/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Các biến KHÔNG CẦN phải tương quan

Bạn còn nhớ hồi quy tuyến tính hoạt động tốt hơn khi các biến tương quan mạnh không? Hồi quy logistic thì ngược lại — các biến không cần phải tương quan với nhau. Điều đó phù hợp với dữ liệu này, vốn có tương quan khá yếu.

### Bạn cần nhiều dữ liệu sạch

Hồi quy logistic sẽ cho kết quả chính xác hơn nếu bạn dùng nhiều dữ liệu hơn; tập dữ liệu nhỏ của chúng ta không tối ưu cho tác vụ này, vì vậy hãy ghi nhớ điều đó.

[![Học máy cho người mới bắt đầu - Phân tích và chuẩn bị dữ liệu cho hồi quy logistic](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Nhấp vào hình trên để xem video tổng quan ngắn về cách chuẩn bị dữ liệu cho hồi quy tuyến tính

✅ Hãy suy nghĩ về những loại dữ liệu phù hợp để áp dụng hồi quy logistic

## Bài tập - làm sạch dữ liệu

Trước tiên, hãy làm sạch dữ liệu một chút bằng cách loại bỏ các giá trị null và chỉ chọn một số cột:

1. Thêm đoạn mã sau:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Bạn luôn có thể xem qua dataframe mới của mình:

    ```python
    pumpkins.info
    ```

### Trực quan hóa - biểu đồ phân loại

Đến đây, bạn đã tải [notebook khởi đầu](./notebook.ipynb) với dữ liệu bí ngô một lần nữa và làm sạch dữ liệu để giữ lại một tập dữ liệu có một vài biến, trong đó có `Color`. Hãy trực quan hóa dataframe trong notebook bằng một thư viện khác: [Seaborn](https://seaborn.pydata.org/index.html), được xây dựng dựa trên Matplotlib mà chúng ta đã dùng trước đó. 

Seaborn cung cấp một số cách trực quan hóa dữ liệu khá tiện lợi. Ví dụ: bạn có thể so sánh phân phối dữ liệu cho từng `Variety` và `Color` trong biểu đồ phân loại.

1. Tạo biểu đồ như vậy bằng cách sử dụng hàm `catplot` , với dữ liệu bí ngô của chúng ta `pumpkins`, đồng thời chỉ định ánh xạ màu cho từng nhóm bí ngô (màu cam hoặc màu trắng):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Lưới dữ liệu được trực quan hóa](../../../../translated_images/vi/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Tiền xử lý dữ liệu: mã hóa đặc trưng và nhãn
Tập dữ liệu bí ngô của chúng ta chứa các giá trị chuỗi trong tất cả các cột. Con người có thể hiểu dữ liệu phân loại một cách trực quan, nhưng máy móc thì không. Các thuật toán học máy hoạt động tốt với số. Đó là lý do mã hóa là một bước rất quan trọng trong giai đoạn tiền xử lý dữ liệu, vì nó cho phép chuyển dữ liệu phân loại thành dữ liệu số mà không làm mất thông tin. Mã hóa tốt giúp xây dựng mô hình tốt.

Có hai loại bộ mã hóa chính cho đặc trưng:

1. Bộ mã hóa thứ bậc: phù hợp với các biến thứ bậc, tức là các biến phân loại có dữ liệu tuân theo một thứ tự hợp lý, như cột `Item Size` trong tập dữ liệu của chúng ta. Bộ mã hóa này tạo ánh xạ để biểu diễn mỗi nhóm bằng một số, tương ứng với thứ tự của nhóm trong cột.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Bộ mã hóa phân loại: phù hợp với các biến định danh, tức là các biến phân loại có dữ liệu không tuân theo một thứ tự hợp lý, như tất cả các đặc trưng khác với `Item Size` trong tập dữ liệu của chúng ta. Đây là mã hóa one-hot, nghĩa là mỗi nhóm được biểu diễn bằng một cột nhị phân: biến được mã hóa bằng 1 nếu quả bí ngô thuộc nhóm Variety đó và bằng 0 trong trường hợp ngược lại.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Sau đó, `ColumnTransformer` được dùng để kết hợp nhiều bộ mã hóa thành một bước duy nhất và áp dụng chúng cho các cột phù hợp.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Mặt khác, để mã hóa nhãn, chúng ta sử dụng lớp `LabelEncoder` của scikit-learn, một lớp tiện ích giúp chuẩn hóa nhãn để chúng chỉ chứa các giá trị từ 0 đến n_classes-1 (ở đây là 0 và 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Sau khi mã hóa các đặc trưng và nhãn, chúng ta có thể gộp chúng vào một dataframe mới `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Ưu điểm của việc sử dụng bộ mã hóa thứ bậc cho cột `Item Size` là gì?

### Phân tích mối quan hệ giữa các biến

Giờ đây, khi đã tiền xử lý dữ liệu, chúng ta có thể phân tích mối quan hệ giữa các đặc trưng và nhãn để hình dung mô hình có thể dự đoán nhãn từ các đặc trưng tốt đến mức nào.
Cách tốt nhất để thực hiện kiểu phân tích này là vẽ biểu đồ dữ liệu. Một lần nữa, chúng ta sẽ dùng hàm `catplot` của Seaborn để trực quan hóa mối quan hệ giữa `Item Size`,  `Variety` và `Color` trong biểu đồ phân loại. Để biểu diễn dữ liệu tốt hơn, chúng ta sẽ dùng cột `Item Size` đã mã hóa và cột `Variety` chưa mã hóa.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Biểu đồ catplot của dữ liệu được trực quan hóa](../../../../translated_images/vi/pumpkins_catplot_2.87a354447880b388.webp)

### Dùng biểu đồ swarm

Vì Color là một nhóm nhị phân (Trắng hoặc Không), nên cần có “một [cách tiếp cận chuyên biệt](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) để trực quan hóa”. Có những cách khác để trực quan hóa mối quan hệ giữa nhóm này với các biến khác. 

Bạn có thể trực quan hóa các biến cạnh nhau bằng biểu đồ Seaborn.

1. Hãy thử biểu đồ “swarm” để thể hiện phân phối các giá trị:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Một swarm dữ liệu được trực quan hóa](../../../../translated_images/vi/swarm_2.efeacfca536c2b57.webp)

**Lưu ý**: đoạn mã trên có thể tạo ra cảnh báo vì seaborn không thể biểu diễn quá nhiều điểm dữ liệu như vậy trong biểu đồ swarm. Một giải pháp có thể là giảm kích thước dấu điểm bằng cách dùng tham số 'size'. Tuy nhiên, hãy lưu ý rằng việc này ảnh hưởng đến độ dễ đọc của biểu đồ.


> **🧮 Giải thích toán học**
>
> Hồi quy logistic dựa trên khái niệm “hợp lý cực đại”, sử dụng [các hàm sigmoid](https://wikipedia.org/wiki/Sigmoid_function). “Hàm sigmoid” trên biểu đồ có hình dạng giống chữ “S”. Hàm này nhận một giá trị và ánh xạ nó thành một giá trị trong khoảng từ 0 đến 1. Đường cong của nó còn được gọi là “đường cong logistic”. Công thức của hàm như sau:
>
> ![hàm logistic](../../../../translated_images/vi/sigmoid.8b7ba9d095c789cf.webp)
>
> trong đó điểm giữa của sigmoid nằm tại điểm x = 0, L là giá trị cực đại của đường cong và k là độ dốc của đường cong. Nếu kết quả của hàm lớn hơn 0,5, nhãn đang xét sẽ được xếp vào lớp “1” trong lựa chọn nhị phân. Nếu không, nhãn sẽ được phân loại là “0”.

## Xây dựng mô hình

Việc xây dựng mô hình để tìm các phân loại nhị phân này trong Scikit-learn đơn giản đến bất ngờ.

[![Học máy cho người mới bắt đầu - Hồi quy logistic để phân loại dữ liệu](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Nhấp vào hình trên để xem video tổng quan ngắn về cách xây dựng mô hình hồi quy tuyến tính

1. Chọn các biến bạn muốn dùng trong mô hình phân loại, rồi chia tập huấn luyện và tập kiểm tra bằng cách gọi `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Bây giờ bạn có thể huấn luyện mô hình bằng cách gọi `fit()` với dữ liệu huấn luyện và in kết quả của nó:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Hãy xem bảng điểm của mô hình. Kết quả không tệ, nếu xét đến việc bạn chỉ có khoảng 1000 hàng dữ liệu:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Hiểu rõ hơn bằng ma trận nhầm lẫn

Mặc dù bạn có thể lấy báo cáo bảng điểm [thuật ngữ](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) bằng cách in các mục ở trên, bạn có thể hiểu mô hình dễ hơn khi dùng [ma trận nhầm lẫn](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) để giúp chúng ta hiểu mô hình hoạt động như thế nào.

> 🎓 “[ma trận nhầm lẫn](https://wikipedia.org/wiki/Confusion_matrix)' (hay “ma trận lỗi”) là một bảng thể hiện các kết quả dương tính và âm tính thật và giả của mô hình, qua đó đánh giá độ chính xác của các dự đoán.

1. Để dùng các chỉ số nhầm lẫn, hãy gọi `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Hãy xem ma trận nhầm lẫn của mô hình:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Trong Scikit-learn, các hàng của ma trận nhầm lẫn (trục 0) là nhãn thực tế, còn các cột (trục 1) là nhãn được dự đoán.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  Âm tính thật (TN)   |  Dương tính giả (FP)   |
|   1   |  Âm tính giả (FN)   |  Dương tính thật (TP)   |

Điều gì đang xảy ra ở đây? Giả sử mô hình được yêu cầu phân loại bí ngô thành hai nhóm nhị phân: nhóm “trắng” và nhóm “không trắng”.

- Nếu mô hình dự đoán một quả bí ngô là không trắng và trên thực tế nó thuộc nhóm “không trắng”, ta gọi đó là âm tính thật, được biểu thị bằng số ở góc trên bên trái.
- Nếu mô hình dự đoán một quả bí ngô là trắng nhưng trên thực tế nó thuộc nhóm “không trắng”, ta gọi đó là âm tính giả, được biểu thị bằng số ở góc dưới bên trái. 
- Nếu mô hình dự đoán một quả bí ngô là không trắng nhưng trên thực tế nó thuộc nhóm “trắng”, ta gọi đó là dương tính giả, được biểu thị bằng số ở góc trên bên phải. 
- Nếu mô hình dự đoán một quả bí ngô là trắng và trên thực tế nó thuộc nhóm “trắng”, ta gọi đó là dương tính thật, được biểu thị bằng số ở góc dưới bên phải.

Có lẽ bạn đã đoán ra rằng tốt nhất là có nhiều kết quả dương tính thật và âm tính thật hơn, đồng thời có ít kết quả dương tính giả và âm tính giả hơn; điều đó cho thấy mô hình hoạt động tốt hơn.

Ma trận nhầm lẫn liên quan thế nào đến độ chính xác và độ thu hồi? Hãy nhớ rằng báo cáo phân loại được in ở trên cho biết độ chính xác (0.85) và độ thu hồi (0.67).

Độ chính xác = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Độ thu hồi = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ H: Theo ma trận nhầm lẫn, mô hình hoạt động thế nào? Đ: Không tệ; có khá nhiều âm tính thật nhưng cũng có một vài âm tính giả. 

Hãy xem lại các thuật ngữ đã gặp trước đó với sự trợ giúp của cách ma trận nhầm lẫn ánh xạ TP/TN và FP/FN:

🎓 Độ chính xác: TP/(TP + FP) Tỷ lệ các trường hợp phù hợp trong số những trường hợp được truy xuất (ví dụ: những nhãn nào được gán nhãn chính xác)

🎓 Độ thu hồi: TP/(TP + FN) Tỷ lệ các trường hợp phù hợp được truy xuất, bất kể chúng có được gán nhãn chính xác hay không

🎓 Điểm F1: (2 * độ chính xác * độ thu hồi)/(độ chính xác + độ thu hồi) Trung bình có trọng số của độ chính xác và độ thu hồi; giá trị tốt nhất là 1 và tệ nhất là 0

🎓 Mức hỗ trợ: Số lần xuất hiện của mỗi nhãn được truy xuất

🎓 Độ chính xác tổng thể: (TP + TN)/(TP + TN + FP + FN) Tỷ lệ phần trăm nhãn được dự đoán chính xác cho một mẫu.

🎓 Trung bình vĩ mô: Tính các chỉ số trung bình không trọng số cho từng nhãn, không tính đến sự mất cân bằng giữa các nhãn.

🎓 Trung bình có trọng số: Tính các chỉ số trung bình cho từng nhãn, có tính đến sự mất cân bằng giữa các nhãn bằng cách lấy mức hỗ trợ làm trọng số (số lượng trường hợp thực tế của mỗi nhãn).

✅ Bạn nghĩ nên theo dõi chỉ số nào nếu muốn mô hình giảm số lượng âm tính giả?

## Trực quan hóa đường cong ROC của mô hình này

[![Học máy cho người mới bắt đầu - Phân tích hiệu suất hồi quy logistic bằng đường cong ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Nhấp vào hình ảnh phía trên để xem video tổng quan ngắn về đường cong ROC

Hãy tạo thêm một hình ảnh trực quan để xem đường cong được gọi là “ROC”:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Dùng Matplotlib để vẽ [Đặc tính hoạt động của bộ thu](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) hay ROC của mô hình. Đường cong ROC thường được dùng để xem đầu ra của bộ phân loại xét theo số lượng dương tính thật và dương tính giả. “Đường cong ROC thường biểu thị tỷ lệ dương tính thật trên trục Y và tỷ lệ dương tính giả trên trục X.” Vì vậy, độ dốc của đường cong và khoảng cách giữa đường trung điểm với đường cong rất quan trọng: bạn muốn đường cong nhanh chóng đi lên và vượt qua đường này. Trong trường hợp của chúng ta, ban đầu có các dương tính giả, sau đó đường cong đi lên và vượt qua đường này một cách phù hợp:

![ROC](../../../../translated_images/vi/ROC_2.777f20cdfc4988ca.webp)

Cuối cùng, dùng [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) của Scikit-learn để tính “Diện tích dưới đường cong” thực tế (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Kết quả là `0.9749908725812341`. Vì AUC nằm trong khoảng từ 0 đến 1, bạn muốn đạt điểm số cao, bởi một mô hình dự đoán chính xác 100% sẽ có AUC bằng 1; trong trường hợp này, mô hình _khá tốt_. 

Trong các bài học tương lai về phân loại, bạn sẽ học cách lặp lại quy trình để cải thiện điểm số của mô hình. Nhưng hiện tại, xin chúc mừng! Bạn đã hoàn thành các bài học về hồi quy này!

---
## 🚀Thử thách

Còn rất nhiều điều cần khám phá về hồi quy logistic! Nhưng cách học tốt nhất là thử nghiệm. Hãy tìm một tập dữ liệu phù hợp với kiểu phân tích này và xây dựng mô hình bằng tập dữ liệu đó. Bạn học được điều gì? Gợi ý: thử [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) để tìm các tập dữ liệu thú vị.

## [Câu đố sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Ôn tập & Tự học

Đọc vài trang đầu của [bài báo này của Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) về một số ứng dụng thực tế của hồi quy logistic. Hãy suy nghĩ về những tác vụ phù hợp hơn với một trong hai loại hồi quy mà chúng ta đã học đến thời điểm này. Loại nào sẽ hiệu quả nhất?

## Bài tập 

[Thử lại phần hồi quy này](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->