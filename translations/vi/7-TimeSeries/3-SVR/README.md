# Dự báo chuỗi thời gian bằng Support Vector Regressor

Trong bài học trước, bạn đã học cách sử dụng mô hình ARIMA để dự đoán chuỗi thời gian. Giờ đây, bạn sẽ tìm hiểu mô hình Support Vector Regressor, một mô hình hồi quy được dùng để dự đoán dữ liệu liên tục.

## [Câu đố trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/51)

## Giới thiệu

Trong bài học này, bạn sẽ khám phá một cách cụ thể để xây dựng mô hình bằng [**SVM**: **S**upport **V**ector **M**achine](https://en.wikipedia.org/wiki/Support-vector_machine) để hồi quy, hay **SVR: Support Vector Regressor**. 

### SVR trong bối cảnh chuỗi thời gian [^1]

Trước khi tìm hiểu tầm quan trọng của SVR trong dự đoán chuỗi thời gian, dưới đây là một số khái niệm quan trọng bạn cần biết:

- **Hồi quy:** Kỹ thuật học có giám sát dùng để dự đoán các giá trị liên tục từ một tập hợp đầu vào cho trước. Ý tưởng là khớp một đường cong (hoặc đường thẳng) trong không gian đặc trưng sao cho có số điểm dữ liệu nằm trên đó nhiều nhất. [Nhấp vào đây](https://en.wikipedia.org/wiki/Regression_analysis) để biết thêm thông tin.
- **Máy véc-tơ hỗ trợ (SVM):** Một loại mô hình học máy có giám sát được dùng cho phân loại, hồi quy và phát hiện ngoại lệ. Mô hình là một siêu phẳng trong không gian đặc trưng; trong trường hợp phân loại, nó đóng vai trò là ranh giới, còn trong trường hợp hồi quy, nó là đường khớp tốt nhất. Trong SVM, hàm kernel thường được dùng để biến đổi tập dữ liệu sang không gian có số chiều cao hơn, nhờ đó các điểm dữ liệu dễ dàng được phân tách. [Nhấp vào đây](https://en.wikipedia.org/wiki/Support-vector_machine) để biết thêm thông tin về SVM.
- **Support Vector Regressor (SVR):** Một loại SVM dùng để tìm đường khớp tốt nhất (mà trong SVM là một siêu phẳng) có số điểm dữ liệu nằm trên đó nhiều nhất.

### Tại sao dùng SVR? [^1]

Trong bài học trước, bạn đã tìm hiểu về ARIMA, một phương pháp tuyến tính thống kê rất hiệu quả để dự báo dữ liệu chuỗi thời gian. Tuy nhiên, trong nhiều trường hợp, dữ liệu chuỗi thời gian có *tính phi tuyến*, mà các mô hình tuyến tính không thể biểu diễn được. Trong những trường hợp như vậy, khả năng xét đến tính phi tuyến của dữ liệu trong các tác vụ hồi quy giúp SVM trở thành một phương pháp hiệu quả cho dự báo chuỗi thời gian.

## Bài tập - xây dựng mô hình SVR

Các bước đầu tiên để chuẩn bị dữ liệu cũng giống như trong bài học trước về [ARIMA](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA). 

Mở [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/3-SVR/working) thư mục trong bài học này và tìm [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/3-SVR/working/notebook.ipynb) .[^2]

1. Chạy notebook và nhập các thư viện cần thiết:  [^2]

   ```python
   import sys
   sys.path.append('../../')
   ```

   ```python
   import os
   import warnings
   import matplotlib.pyplot as plt
   import numpy as np
   import pandas as pd
   import datetime as dt
   import math
   
   from sklearn.svm import SVR
   from sklearn.preprocessing import MinMaxScaler
   from common.utils import load_data, mape
   ```

2. Tải dữ liệu từ `/data/energy.csv` tệp vào dataframe của Pandas và xem qua dữ liệu:  [^2]

   ```python
   energy = load_data('../../data')[['load']]
   ```

3. Vẽ biểu đồ toàn bộ dữ liệu năng lượng hiện có từ tháng 1 năm 2012 đến tháng 12 năm 2014: [^2]

   ```python
   energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![toàn bộ dữ liệu](../../../../translated_images/vi/full-data.a82ec9957e580e97.webp)

   Bây giờ, hãy xây dựng mô hình SVR.

### Tạo tập dữ liệu huấn luyện và kiểm tra

Chia các số liệu theo giờ theo trình tự thời gian trước khi tạo các cửa sổ đầu vào. Huấn luyện trên các số liệu cũ hơn và kiểm tra trên các số liệu mới hơn. Nếu xáo trộn các số liệu trước khi chia, mô hình có thể học từ những ngày vẫn còn ở tương lai tại thời điểm dự báo. [^2]

1. Dùng dữ liệu từ ngày 1 tháng 11 đến ngày 29 tháng 12 năm 2014 để huấn luyện. Dành 48 giờ cuối cùng, ngày 30 và 31 tháng 12, để kiểm tra: [^2]

   ```python
   train_start_dt = '2014-11-01 00:00:00'
   test_start_dt = '2014-12-30 00:00:00'
   ```

2. Trực quan hóa sự khác biệt: [^2]

   ```python
   energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
       .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
       .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
   plt.xlabel('timestamp', fontsize=12)
   plt.ylabel('load', fontsize=12)
   plt.show()
   ```

   ![dữ liệu huấn luyện và kiểm tra](../../../../translated_images/vi/train-test.ead0cecbfc341921.webp)



### Chuẩn bị dữ liệu để huấn luyện

Bây giờ, bạn cần chuẩn bị dữ liệu để huấn luyện bằng cách lọc và chuẩn hóa dữ liệu. Lọc tập dữ liệu để chỉ bao gồm các khoảng thời gian và cột cần thiết, rồi chuẩn hóa để đảm bảo dữ liệu nằm trong khoảng 0,1.

1. Lọc tập dữ liệu ban đầu để chỉ bao gồm các khoảng thời gian đã nêu cho từng tập và chỉ lấy cột cần thiết 'load' cùng với ngày tháng: [^2]

   ```python
   train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
   test = energy.copy()[energy.index >= test_start_dt][['load']]
   
   print('Training data shape: ', train.shape)
   print('Test data shape: ', test.shape)
   ```

   ```output
   Training data shape:  (1416, 1)
   Test data shape:  (48, 1)
   ```
   
2. Chuẩn hóa dữ liệu huấn luyện để nằm trong khoảng (0, 1): [^2]

   ```python
   scaler = MinMaxScaler()
   train['load'] = scaler.fit_transform(train)
   ```
   
4. Bây giờ, hãy chuẩn hóa dữ liệu kiểm tra: [^2]

   ```python
   test['load'] = scaler.transform(test)
   ```

### Tạo dữ liệu theo các bước thời gian [^1]

Đối với SVR, bạn chuyển đổi dữ liệu đầu vào sang dạng `[batch, timesteps]`. Sau đó, bạn định hình lại các `train_data` và `test_data` hiện có sao cho có thêm một chiều mới biểu thị các bước thời gian. 

```python
# Converting to numpy arrays
train_data = train.values
test_data = test.values
```

Trong ví dụ này, ta lấy `timesteps = 5`. Như vậy, đầu vào của mô hình là dữ liệu của 4 bước thời gian đầu tiên, còn đầu ra là dữ liệu của bước thời gian thứ 5.

```python
timesteps=5
```

Chuyển dữ liệu huấn luyện thành tensor 2D bằng cách sử dụng phép hiểu danh sách lồng nhau:

```python
train_data_timesteps=np.array([[j for j in train_data[i:i+timesteps]] for i in range(0,len(train_data)-timesteps+1)])[:,:,0]
train_data_timesteps.shape
```

```output
(1412, 5)
```

Chuyển dữ liệu kiểm tra thành tensor 2D:

```python
test_data_timesteps=np.array([[j for j in test_data[i:i+timesteps]] for i in range(0,len(test_data)-timesteps+1)])[:,:,0]
test_data_timesteps.shape
```

```output
(44, 5)
```

 Chọn đầu vào và đầu ra từ dữ liệu huấn luyện và kiểm tra:

```python
x_train, y_train = train_data_timesteps[:,:timesteps-1],train_data_timesteps[:,[timesteps-1]]
x_test, y_test = test_data_timesteps[:,:timesteps-1],test_data_timesteps[:,[timesteps-1]]

print(x_train.shape, y_train.shape)
print(x_test.shape, y_test.shape)
```

```output
(1412, 4) (1412, 1)
(44, 4) (44, 1)
```

### Triển khai SVR [^1]

Bây giờ là lúc triển khai SVR. Để đọc thêm về cách triển khai này, bạn có thể tham khảo [tài liệu này](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html). Trong phần triển khai, chúng ta thực hiện các bước sau:

  1. Định nghĩa mô hình bằng cách gọi `SVR()` và truyền vào các siêu tham số của mô hình: kernel, gamma, c và epsilon
  2. Chuẩn bị mô hình với dữ liệu huấn luyện bằng cách gọi `fit()` hàm
  3. Đưa ra dự đoán bằng cách gọi `predict()` hàm

Bây giờ, chúng ta tạo một mô hình SVR. Ở đây, ta dùng [kernel RBF](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel)và lần lượt đặt các siêu tham số gamma, C và epsilon thành 0.5, 10 và 0.05.

```python
model = SVR(kernel='rbf',gamma=0.5, C=10, epsilon = 0.05)
```

#### Khớp mô hình với dữ liệu huấn luyện [^1]

```python
model.fit(x_train, y_train[:,0])
```

```output
SVR(C=10, cache_size=200, coef0=0.0, degree=3, epsilon=0.05, gamma=0.5,
    kernel='rbf', max_iter=-1, shrinking=True, tol=0.001, verbose=False)
```

#### Đưa ra dự đoán bằng mô hình [^1]

```python
y_train_pred = model.predict(x_train).reshape(-1,1)
y_test_pred = model.predict(x_test).reshape(-1,1)

print(y_train_pred.shape, y_test_pred.shape)
```

```output
(1412, 1) (44, 1)
```

`y_train_pred` chứa các giá trị đã khớp: dự đoán cho chính những cửa sổ mà mô hình đã học. `y_test_pred` chứa 44 dự báo riêng biệt trước một giờ. Mỗi dự báo sử dụng bốn giá trị **quan sát được** trước đó, vì vậy đây không phải là một dự báo duy nhất cho 44 giờ.

### Đánh giá mô hình [^1]

Để đánh giá, trước tiên chúng ta sẽ đưa dữ liệu về lại thang đo ban đầu. Sau đó, để kiểm tra hiệu suất, chúng ta sẽ vẽ biểu đồ chuỗi thời gian gốc và chuỗi thời gian dự đoán, đồng thời in kết quả MAPE.

Đưa đầu ra dự đoán và đầu ra gốc về thang đo ban đầu:

```python
# Scaling the predictions
y_train_pred = scaler.inverse_transform(y_train_pred)
y_test_pred = scaler.inverse_transform(y_test_pred)

print(len(y_train_pred), len(y_test_pred))
```

```python
# Scaling the original values
y_train = scaler.inverse_transform(y_train)
y_test = scaler.inverse_transform(y_test)

print(len(y_train), len(y_test))
```

#### Kiểm tra hiệu suất mô hình trên dữ liệu huấn luyện và kiểm tra [^1]

Chúng ta lấy dấu thời gian từ tập dữ liệu để hiển thị trên trục x của biểu đồ. Lưu ý rằng ta dùng các giá trị đầu tiên ```timesteps-1``` làm đầu vào cho đầu ra đầu tiên, vì vậy dấu thời gian của đầu ra sẽ bắt đầu sau đó.

```python
train_timestamps = energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)].index[timesteps-1:]
test_timestamps = energy[test_start_dt:].index[timesteps-1:]

print(len(train_timestamps), len(test_timestamps))
```

```output
1412 44
```

Vẽ biểu đồ dự đoán cho dữ liệu huấn luyện:

```python
plt.figure(figsize=(25,6))
plt.plot(train_timestamps, y_train, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(train_timestamps, y_train_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.title("Training data prediction")
plt.show()
```

![dự đoán trên dữ liệu huấn luyện](../../../../translated_images/vi/train-data-predict.3c4ef4e78553104f.webp)

In MAPE cho dữ liệu huấn luyện

```python
print('MAPE for training data: ', mape(y_train_pred, y_train)*100, '%')
```

```output
MAPE for training data: 1.7195710200875551 %
```

Vẽ biểu đồ dự đoán cho dữ liệu kiểm tra

```python
plt.figure(figsize=(10,3))
plt.plot(test_timestamps, y_test, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(test_timestamps, y_test_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![dự đoán trên dữ liệu kiểm tra](../../../../translated_images/vi/test-data-predict.8afc47ee7e52874f.webp)

In MAPE cho dữ liệu kiểm tra

```python
print('MAPE for testing data: ', mape(y_test_pred, y_test)*100, '%')
```

```output
MAPE for testing data:  1.2623790187854018 %
```

Liệu chỉ cần dự đoán mức phụ tải gần nhất có cho kết quả tốt tương đương không? Với mỗi cửa sổ kiểm tra, dùng mức phụ tải thứ tư để dự đoán mức thứ năm. So sánh MAPE của đường cơ sở này với MAPE của SVR trên cùng 44 giờ kiểm tra, sử dụng đơn vị phụ tải ban đầu.

### Kiểm tra hiệu suất mô hình trên toàn bộ tập dữ liệu [^1]

```python
# Extracting load values as numpy array
data = energy.copy().values

# Scaling
data = scaler.transform(data)

# Transforming to 2D tensor as per model input requirement
data_timesteps=np.array([[j for j in data[i:i+timesteps]] for i in range(0,len(data)-timesteps+1)])[:,:,0]
print("Tensor shape: ", data_timesteps.shape)

# Selecting inputs and outputs from data
X, Y = data_timesteps[:,:timesteps-1],data_timesteps[:,[timesteps-1]]
print("X shape: ", X.shape,"\nY shape: ", Y.shape)
```

```output
Tensor shape:  (26300, 5)
X shape:  (26300, 4) 
Y shape:  (26300, 1)
```

```python
# Make model predictions
Y_pred = model.predict(X).reshape(-1,1)

# Inverse scale and reshape
Y_pred = scaler.inverse_transform(Y_pred)
Y = scaler.inverse_transform(Y)
```

```python
plt.figure(figsize=(30,8))
plt.plot(Y, color = 'red', linewidth=2.0, alpha = 0.6)
plt.plot(Y_pred, color = 'blue', linewidth=0.8)
plt.legend(['Actual','Predicted'])
plt.xlabel('Timestamp')
plt.show()
```

![dự đoán trên toàn bộ dữ liệu](../../../../translated_images/vi/full-data-predict.4f0fed16a131c8f3.webp)

```python
print('MAPE: ', mape(Y_pred, Y)*100, '%')
```

```output
MAPE:  2.0572089029888656 %
```



Biểu đồ toàn bộ chuỗi giúp bạn nhận ra những khoảng thời gian mô hình không nắm bắt được các thay đổi về phụ tải. MAPE của biểu đồ bao gồm cả dữ liệu huấn luyện, vì vậy hãy dùng điểm số riêng trên tập kiểm tra để đánh giá mức độ chính xác của dự báo cho các giờ tiếp theo.

---

## 🚀Thử thách

- Để thử các thiết lập khác nhau, hãy dành phần cuối của giai đoạn huấn luyện làm tập xác thực. Huấn luyện trên phần dữ liệu trước đó và dùng các giờ xác thực để chọn gamma, C và epsilon. Sau khi chọn thiết lập, hãy giữ nguyên giai đoạn kiểm tra để đánh giá lần cuối. [Tìm hiểu thêm về các siêu tham số này](https://scikit-learn.org/stable/modules/svm.html#parameters-of-the-rbf-kernel).
- Hãy thử dùng các hàm kernel khác nhau cho mô hình và phân tích hiệu suất của chúng trên tập dữ liệu. Bạn có thể xem tài liệu hữu ích [tại đây](https://scikit-learn.org/stable/modules/svm.html#kernel-functions).
- Hãy thử dùng các giá trị khác nhau cho `timesteps` để mô hình lùi lại bao nhiêu bước khi dự đoán.

## [Câu đố sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/52)

## Ôn tập & Tự học

Bài học này giới thiệu ứng dụng của SVR trong dự báo chuỗi thời gian. Để tìm hiểu thêm về SVR, bạn có thể tham khảo [bài viết blog này](https://www.analyticsvidhya.com/blog/2020/03/support-vector-regression-tutorial-for-machine-learning/). Tài liệu [về scikit-learn](https://scikit-learn.org/stable/modules/svm.html) giải thích toàn diện hơn về SVM nói chung, [SVR](https://scikit-learn.org/stable/modules/svm.html#regression) cũng như các chi tiết triển khai khác, chẳng hạn như các [hàm kernel](https://scikit-learn.org/stable/modules/svm.html#kernel-functions) khác nhau có thể sử dụng và các tham số của chúng.

## Bài tập

[Một mô hình SVR mới](assignment.md)



## Ghi nhận đóng góp


[^1]: Nội dung, mã và kết quả trong phần này do [@AnirbanMukherjeeXD](https://github.com/AnirbanMukherjeeXD)
[^2]: đóng góp [Nội dung, mã và kết quả trong phần này được lấy từ](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->