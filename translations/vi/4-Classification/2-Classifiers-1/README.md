# Bộ phân loại ẩm thực 1

Trong bài học này, bạn sẽ sử dụng tập dữ liệu đã lưu từ bài học trước, gồm dữ liệu sạch, mất cân bằng về các món ăn.

Bạn sẽ sử dụng tập dữ liệu này với nhiều bộ phân loại khác nhau để _dự đoán nền ẩm thực quốc gia dựa trên một nhóm nguyên liệu_. Trong quá trình đó, bạn sẽ tìm hiểu thêm một số cách có thể tận dụng thuật toán cho các tác vụ phân loại.

## [Bài trắc nghiệm trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Chuẩn bị

Giả sử bạn đã hoàn thành [Bài học 1](../1-Introduction/README.md), hãy đảm bảo rằng một tệp _đã làm sạch_cuisines.csv_ nằm trong thư mục gốc `/data` dùng cho bốn bài học này.

## Bài tập - dự đoán nền ẩm thực quốc gia

1. Trong thư mục _notebook.ipynb_ của bài học này, hãy nhập tệp đó cùng với thư viện Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Dữ liệu có dạng như sau:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Bây giờ, hãy nhập thêm một số thư viện:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Chia các tọa độ X và y thành hai khung dữ liệu để huấn luyện. `cuisine` có thể là khung dữ liệu nhãn:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Kết quả sẽ có dạng như sau:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Loại bỏ cột `Unnamed: 0` và cột `cuisine` , gọi `drop()`. Lưu phần dữ liệu còn lại làm đặc trưng có thể huấn luyện:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Các đặc trưng của bạn sẽ có dạng như sau:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Bây giờ bạn đã sẵn sàng huấn luyện mô hình!

## Chọn bộ phân loại

Giờ đây dữ liệu đã sạch và sẵn sàng để huấn luyện, bạn cần quyết định sẽ dùng thuật toán nào cho tác vụ này. 

Scikit-learn xếp các bài toán phân loại vào nhóm Học có giám sát; trong nhóm này, bạn sẽ tìm thấy nhiều cách để phân loại. [Sự đa dạng](https://scikit-learn.org/stable/supervised_learning.html) thoạt nhìn có thể khiến bạn khá bối rối. Tất cả các phương pháp sau đều bao gồm kỹ thuật phân loại:

- Mô hình tuyến tính
- Máy vectơ hỗ trợ
- Giảm độ dốc ngẫu nhiên
- Láng giềng gần nhất
- Quy trình Gaussian
- Cây quyết định
- Các phương pháp tổ hợp (Bộ phân loại bỏ phiếu)
- Thuật toán đa lớp và đa đầu ra (phân loại đa lớp và đa nhãn, phân loại đa lớp-đa đầu ra)

> Bạn cũng có thể dùng [mạng nơ-ron để phân loại dữ liệu](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), nhưng nội dung đó nằm ngoài phạm vi bài học này.

### Nên chọn bộ phân loại nào?

Vậy bạn nên chọn bộ phân loại nào? Thông thường, chạy thử một vài bộ phân loại và tìm kết quả tốt là một cách kiểm tra. Scikit-learn cung cấp bản [so sánh song song](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) trên một tập dữ liệu được tạo, so sánh KNeighbors, SVC theo hai cách, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB và QuadraticDiscrinationAnalysis, đồng thời trực quan hóa kết quả: 

![so sánh các bộ phân loại](../../../../translated_images/vi/comparison.edfab56193a85e7f.webp)
> Biểu đồ được tạo từ tài liệu Scikit-learn

> AutoML giải quyết gọn gàng vấn đề này bằng cách chạy các phép so sánh đó trên đám mây, cho phép bạn chọn thuật toán phù hợp nhất với dữ liệu của mình. Hãy thử [tại đây](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Một cách tiếp cận tốt hơn

Tuy nhiên, thay vì phỏng đoán tùy tiện, cách tốt hơn là làm theo các ý tưởng trong tài liệu có thể tải xuống này: [Tài liệu tóm tắt về ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Tại đây, ta thấy rằng với bài toán đa lớp, có một số lựa chọn:

![bảng tóm tắt cho bài toán đa lớp](../../../../translated_images/vi/cheatsheet.07a475ea444d2223.webp)
> Một phần trong Bảng tóm tắt thuật toán của Microsoft, trình bày các lựa chọn phân loại đa lớp

✅ Tải bảng tóm tắt này xuống, in ra và treo lên tường!

### Lập luận

Hãy xem liệu ta có thể suy luận để chọn các cách tiếp cận khác nhau dựa trên những ràng buộc hiện có hay không:

- **Mạng nơ-ron quá nặng**. Với tập dữ liệu sạch nhưng nhỏ, và vì chúng ta đang huấn luyện cục bộ bằng notebook, mạng nơ-ron quá nặng cho tác vụ này.
- **Bộ phân loại hai lớp cần có chiến lược đa lớp**. Ta có thể dùng chiến lược một-chống-phần-còn-lại để huấn luyện một bộ phân loại nhị phân cho từng nền ẩm thực, phân biệt nền ẩm thực đó với tất cả nền ẩm thực còn lại.
- **Cây quyết định hoặc hồi quy logistic có thể phù hợp**. Cây quyết định có thể hiệu quả, hoặc cũng có thể dùng hồi quy logistic cho dữ liệu đa lớp. 
- **Cây quyết định tăng cường đa lớp giải quyết một bài toán khác**. Cây quyết định tăng cường đa lớp phù hợp nhất với các tác vụ phi tham số, chẳng hạn như những tác vụ được thiết kế để xây dựng bảng xếp hạng, nên không hữu ích với chúng ta.

### Sử dụng Scikit-learn 

Chúng ta sẽ dùng Scikit-learn để phân tích dữ liệu. Tuy nhiên, có nhiều cách để sử dụng hồi quy logistic trong Scikit-learn. Hãy xem [các tham số cần truyền](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Chúng ta cần chọn một chiến lược đa lớp và một `solver` khi yêu cầu Scikit-learn thực hiện hồi quy logistic. Bộ giải quyết định thuật toán nào được dùng để khớp mô hình. Tham số `multi_class` đã bị đánh dấu là lỗi thời trong Scikit-learn 1.5 và sau đó bị loại bỏ, vì vậy chúng ta dùng `OneVsRestClassifier` để chọn rõ ràng chiến lược một-chống-phần-còn-lại.

Theo tài liệu, trong trường hợp đa lớp, thuật toán huấn luyện sẽ:

- **Sử dụng phương pháp một-chống-phần-còn-lại (OvR) khi** được bọc trong `LogisticRegression` . Cách này huấn luyện một bộ phân loại nhị phân cho mỗi lớp và cho phép chúng ta dùng bộ [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), vốn chỉ hỗ trợ phân loại nhị phân. `liblinear` Sử dụng hàm mất mát entropy chéo đa thức
- **khi** được dùng trực tiếp với một bộ giải hỗ trợ phân loại đa lớp, chẳng hạn như `LogisticRegression` , hoặc `lbfgs`, `sag`, `saga`🎓 'Phương pháp' ở đây có thể là 'ovr' `newton-cg`.

> một-chống-phần-còn-lại (hoặc 'multinomial'. Vì hồi quy logistic vốn được thiết kế để hỗ trợ phân loại nhị phân, các phương pháp này giúp nó xử lý tốt hơn các tác vụ phân loại đa lớp.) nguồn [🎓 'Bộ giải' được định nghĩa là "thuật toán được dùng trong bài toán tối ưu hóa".](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> nguồn [Scikit-learn cung cấp bảng này để giải thích cách các bộ giải xử lý những thách thức khác nhau do các kiểu cấu trúc dữ liệu khác nhau đặt ra:](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

các bộ giải

![Bài tập - chia dữ liệu](../../../../translated_images/vi/solvers.5fc648618529e627.webp)

## Ta có thể tập trung vào hồi quy logistic cho lần thử huấn luyện đầu tiên, vì gần đây bạn đã tìm hiểu phương pháp này trong bài học trước.

Chia dữ liệu thành các nhóm huấn luyện và kiểm tra bằng cách gọi
, đồng thời giữ nguyên tỷ lệ các lớp bằng `train_test_split()`. Sau đó chỉ áp dụng SMOTE lên dữ liệu huấn luyện: `stratify`Không bao giờ lấy mẫu lại tập kiểm tra: tập này chỉ nên chứa các công thức gốc với phân bố lớp tự nhiên. Áp dụng SMOTE trước khi chia tập sẽ làm rò rỉ thông tin giữa tập huấn luyện và tập kiểm tra, đồng thời có thể khiến điểm đánh giá bị thổi phồng.

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Bài tập - áp dụng hồi quy logistic

## Vì đang xử lý trường hợp đa lớp, bạn cần chọn

phương pháp _để sử dụng và_ bộ giải _cần đặt. Bọc LogisticRegression trong OneVsRestClassifier và dùng bộ giải_ liblinear **để huấn luyện.** Tạo một mô hình hồi quy logistic một-chống-phần-còn-lại với bộ giải được đặt thành

1. ✅ Hãy thử một bộ giải khác như `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    , thường được đặt làm mặc định `lbfgs`.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Bạn có thể xem mô hình này hoạt động bằng cách kiểm tra một hàng dữ liệu (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Kết quả được in ra:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Hãy thử một số hàng khác và kiểm tra kết quả

1. Tìm hiểu sâu hơn, bạn có thể kiểm tra độ chính xác của dự đoán này:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Kết quả được in ra — ẩm thực Hàn Quốc là dự đoán tốt nhất, với xác suất cao:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Xem thêm chi tiết bằng cách in báo cáo phân loại, như bạn đã làm trong các bài học về hồi quy:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | độ chính xác | độ bao phủ | điểm F1 | số mẫu |
    | ------------ | --------- | ------ | -------- | ------- |
    | ẩm thực Trung Quốc      | 0.72      | 0.71   | 0.72     | 133     |
    | ẩm thực Ấn Độ       | 0.92      | 0.95   | 0.94     | 179     |
    | ẩm thực Nhật Bản     | 0.62      | 0.68   | 0.65     | 96      |
    | ẩm thực Hàn Quốc       | 0.85      | 0.77   | 0.81     | 240     |
    | ẩm thực Thái Lan         | 0.70      | 0.77   | 0.73     | 87      |
    | độ chính xác     |           |        | 0.79     | 735     |
    | trung bình macro    | 0.76      | 0.78   | 0.77     | 735     |
    | trung bình có trọng số | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Thử thách

Trong bài học này, bạn đã sử dụng dữ liệu đã làm sạch để xây dựng một mô hình học máy có thể dự đoán nền ẩm thực quốc gia dựa trên một loạt nguyên liệu. Hãy dành thời gian tìm hiểu nhiều tùy chọn mà Scikit-learn cung cấp để phân loại dữ liệu. Tìm hiểu sâu hơn về khái niệm 'solver' để hiểu những gì diễn ra bên trong.

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ôn tập & Tự học

Tìm hiểu thêm một chút về toán học đằng sau hồi quy logistic trong [bài học này](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Bài tập 

[Tìm hiểu các bộ giải](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->