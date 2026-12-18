# Bộ phân loại món ăn 2

Trong bài học phân loại thứ hai này, bạn sẽ khám phá thêm nhiều cách phân loại dữ liệu dạng số. Bạn cũng sẽ tìm hiểu những hệ quả của việc chọn bộ phân loại này thay vì bộ phân loại khác.

## [Bài kiểm tra trước buổi học](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Điều kiện tiên quyết

Chúng tôi giả định rằng bạn đã hoàn thành các bài học trước và có một tập dữ liệu đã được làm sạch trong thư mục `data` của bạn có tên _cleaned_cuisines.csv_ ở thư mục gốc của thư mục gồm 4 bài học này.

### Chuẩn bị

Chúng tôi đã tải tệp _notebook.ipynb_ của bạn cùng tập dữ liệu đã được làm sạch và chia dữ liệu thành các khung dữ liệu X và y, sẵn sàng cho quá trình xây dựng mô hình.

## Bản đồ phân loại

Trước đây, bạn đã tìm hiểu về các tùy chọn khác nhau khi phân loại dữ liệu bằng bảng hướng dẫn của Microsoft. Scikit-learn cũng có một bảng hướng dẫn tương tự nhưng chi tiết hơn, giúp bạn thu hẹp thêm lựa chọn các bộ ước lượng (một thuật ngữ khác chỉ bộ phân loại):

![Bản đồ ML từ Scikit-learn](../../../../translated_images/vi/map.e963a6a51349425a.webp)
> Mẹo: [truy cập bản đồ này trực tuyến](https://scikit-learn.org/stable/tutorial/machine_learning_map/) và nhấp theo lộ trình để đọc tài liệu.

### Kế hoạch

Bản đồ này rất hữu ích khi bạn đã nắm rõ dữ liệu của mình, vì bạn có thể 'đi theo' các nhánh để đưa ra quyết định:

- Chúng ta có >50 mẫu
- Chúng ta muốn dự đoán một danh mục
- Chúng ta có dữ liệu được gắn nhãn
- Chúng ta có ít hơn 100K mẫu
- ✨ Chúng ta có thể chọn Linear SVC
- Nếu cách đó không hiệu quả, vì chúng ta có dữ liệu dạng số
    - Chúng ta có thể thử KNeighbors Classifier ✨ 
      - Nếu cách đó không hiệu quả, hãy thử SVC ✨ và Ensemble Classifiers ✨

Đây là một lộ trình rất hữu ích để làm theo.

## Bài tập - chia dữ liệu

Theo lộ trình này, trước tiên chúng ta nên nhập một số thư viện cần dùng.

1. Nhập các thư viện cần thiết:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Chia dữ liệu huấn luyện và kiểm tra:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Giữ nguyên tập kiểm tra, không lấy mẫu lại, để tập này chỉ chứa các công thức gốc với phân phối lớp tự nhiên. SMOTE phải được áp dụng sau khi chia dữ liệu và chỉ trên dữ liệu huấn luyện, nhằm tránh rò rỉ thông tin vào quá trình đánh giá. Kết quả bên dưới chỉ là ví dụ; điểm số có thể thay đổi tùy theo phiên bản thư viện và tính ngẫu nhiên của bộ phân loại.

## Bộ phân loại Linear SVC

Phân cụm Support-Vector (SVC) là một nhánh thuộc nhóm kỹ thuật ML Support-Vector machines (tìm hiểu thêm về các kỹ thuật này bên dưới). Với phương pháp này, bạn có thể chọn một 'kernel' để quyết định cách phân cụm các nhãn. Tham số 'C' chỉ 'regularization', có tác dụng điều chỉnh mức ảnh hưởng của các tham số. Kernel có thể là một trong [một số lựa chọn](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ở đây, chúng ta đặt giá trị là 'linear' để sử dụng Linear SVC. Mặc định, Probability là 'false'; ở đây, chúng ta đặt thành 'true' để thu thập các ước lượng xác suất. Chúng ta đặt trạng thái ngẫu nhiên là '0' để xáo trộn dữ liệu và nhận được các xác suất.

### Bài tập - áp dụng Linear SVC

Bắt đầu bằng cách tạo một mảng các bộ phân loại. Bạn sẽ dần thêm vào mảng này khi chúng ta thử nghiệm. 

1. Bắt đầu với Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Huấn luyện mô hình bằng Linear SVC và in báo cáo:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Kết quả khá tốt:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## Bộ phân loại K-Neighbors

K-Neighbors thuộc nhóm phương pháp ML "neighbors", có thể dùng cho cả học có giám sát lẫn học không giám sát. Với phương pháp này, một số lượng điểm được xác định trước, sau đó dữ liệu được tập hợp xung quanh các điểm đó để có thể dự đoán nhãn tổng quát cho dữ liệu.

### Bài tập - áp dụng bộ phân loại K-Neighbors

Bộ phân loại trước hoạt động tốt với dữ liệu, nhưng có lẽ chúng ta có thể đạt độ chính xác cao hơn. Hãy thử bộ phân loại K-Neighbors.

1. Thêm một dòng vào mảng bộ phân loại của bạn (thêm dấu phẩy sau mục Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Kết quả kém hơn một chút:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Tìm hiểu về [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Bộ phân loại Support Vector

Các bộ phân loại Support-Vector thuộc nhóm [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) các phương pháp ML dùng cho những tác vụ phân loại và hồi quy. SVM "ánh xạ các ví dụ huấn luyện thành các điểm trong không gian" để tối đa hóa khoảng cách giữa hai danh mục. Dữ liệu tiếp theo được ánh xạ vào không gian này để có thể dự đoán danh mục của chúng.

### Bài tập - áp dụng bộ phân loại Support Vector

Hãy thử cải thiện đôi chút độ chính xác bằng bộ phân loại Support Vector.

1. Thêm dấu phẩy sau mục K-Neighbors, rồi thêm dòng này:

    ```python
    'SVC': SVC(),
    ```

    Kết quả khá tốt!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Tìm hiểu về [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Các bộ phân loại Ensemble

Hãy đi theo lộ trình đến tận cùng, dù kết quả thử nghiệm trước đó khá tốt. Hãy thử một số 'Ensemble Classifiers', cụ thể là Random Forest và AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Kết quả cho phép chúng ta so sánh Random Forest và AdaBoost trên cùng các công thức gốc trong tập kiểm tra:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Tìm hiểu về [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Phương pháp Machine Learning này "kết hợp các dự đoán từ một số bộ ước lượng cơ sở" để cải thiện chất lượng mô hình. Trong ví dụ của chúng ta, chúng ta đã dùng Random Trees và AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), một phương pháp lấy trung bình, tạo ra một 'rừng' gồm các 'cây quyết định' được bổ sung tính ngẫu nhiên để tránh quá khớp. Tham số n_estimators được đặt bằng số lượng cây.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) huấn luyện một bộ phân loại trên tập dữ liệu, sau đó huấn luyện các bản sao của bộ phân loại đó trên cùng tập dữ liệu. Phương pháp này tập trung vào trọng số của các mục bị phân loại sai và điều chỉnh quá trình huấn luyện của bộ phân loại tiếp theo để khắc phục.

---

## 🚀Thử thách

Mỗi kỹ thuật này có rất nhiều tham số mà bạn có thể điều chỉnh. Hãy tìm hiểu các tham số mặc định của từng kỹ thuật và suy nghĩ xem việc điều chỉnh chúng sẽ ảnh hưởng thế nào đến chất lượng mô hình.

## [Bài kiểm tra sau buổi học](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Ôn tập & Tự học

Các bài học này có nhiều thuật ngữ chuyên môn, vì vậy hãy dành chút thời gian xem lại [danh sách này](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) các thuật ngữ hữu ích!

## Bài tập 

[Thử nghiệm với tham số](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->