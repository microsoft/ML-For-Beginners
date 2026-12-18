# Dự báo chuỗi thời gian bằng ARIMA

Trong bài học trước, bạn đã tìm hiểu đôi chút về dự báo chuỗi thời gian và tải một tập dữ liệu thể hiện sự dao động của phụ tải điện trong một khoảng thời gian.

[![Giới thiệu về ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Nhấp vào hình ảnh phía trên để xem video: Giới thiệu ngắn gọn về các mô hình ARIMA. Ví dụ được thực hiện bằng R, nhưng các khái niệm có thể áp dụng phổ quát.

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Giới thiệu

Trong bài học này, bạn sẽ khám phá một phương pháp cụ thể để xây dựng mô hình bằng [ARIMA: *T*ự*H*ồi quy *T*ích phân *T*rượt *T*rung bình](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Các mô hình ARIMA đặc biệt phù hợp để khớp với dữ liệu có [tính không dừng](https://wikipedia.org/wiki/Stationary_process).

## Các khái niệm chung

Để có thể làm việc với ARIMA, bạn cần biết một số khái niệm sau:

- 🎓 **Tính dừng**. Theo nghĩa thống kê, tính dừng dùng để chỉ dữ liệu có phân phối không thay đổi khi dịch chuyển theo thời gian. Vì vậy, dữ liệu không dừng có những dao động do xu hướng gây ra và cần được biến đổi để phân tích. Chẳng hạn, tính mùa vụ có thể tạo ra dao động trong dữ liệu và có thể được loại bỏ bằng quy trình “sai phân mùa vụ”.

- 🎓 **[Sai phân](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Cũng theo nghĩa thống kê, sai phân dữ liệu là quá trình biến đổi dữ liệu không dừng thành dữ liệu dừng bằng cách loại bỏ xu hướng không cố định. “Sai phân loại bỏ những thay đổi về mức của chuỗi thời gian, loại bỏ xu hướng và tính mùa vụ, qua đó ổn định giá trị trung bình của chuỗi thời gian.” [Bài viết của Shixiong và cộng sự](https://arxiv.org/abs/1904.07632)

## ARIMA trong bối cảnh chuỗi thời gian

Hãy cùng phân tích các thành phần của ARIMA để hiểu rõ hơn cách mô hình này giúp chúng ta mô hình hóa chuỗi thời gian và đưa ra dự đoán.

- **AR - Tự hồi quy (AutoRegressive)**. Đúng như tên gọi, các mô hình tự hồi quy nhìn “ngược lại” theo thời gian để phân tích những giá trị trước đó trong dữ liệu và đưa ra giả định về chúng. Những giá trị trước đó này được gọi là “độ trễ”. Ví dụ, dữ liệu có thể thể hiện doanh số bút chì hằng tháng. Tổng doanh số của mỗi tháng được xem là một “biến diễn tiến” trong tập dữ liệu. Mô hình này được xây dựng theo cách “biến diễn tiến cần quan tâm được hồi quy theo các giá trị trễ của chính nó (tức là các giá trị trước đó) .” [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I - Tích phân (Integrated)**. Khác với các mô hình “ARMA” tương tự, chữ “I” trong ARIMA chỉ thành phần *[tích phân](https://wikipedia.org/wiki/Order_of_integration)* . Dữ liệu được “tích phân” khi áp dụng các bước sai phân để loại bỏ tính không dừng.

- **MA - Trung bình trượt (Moving Average)**. Thành phần [trung bình trượt](https://wikipedia.org/wiki/Moving-average_model) của mô hình này chỉ biến đầu ra được xác định bằng cách quan sát các giá trị độ trễ hiện tại và trong quá khứ.

Tóm lại: ARIMA được dùng để xây dựng mô hình khớp sát nhất có thể với dạng đặc thù của dữ liệu chuỗi thời gian.

## Bài tập - xây dựng mô hình ARIMA

Mở [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) trong bài học này và tìm tệp [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Chạy sổ tay để tải thư viện `statsmodels` Python; bạn sẽ cần thư viện này để xây dựng mô hình ARIMA.

1. Tải các thư viện cần thiết

1. Tiếp theo, tải thêm một số thư viện hữu ích để vẽ dữ liệu:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Tải dữ liệu từ tệp `/data/energy.csv` vào một dataframe Pandas và xem thử:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Vẽ biểu đồ toàn bộ dữ liệu năng lượng hiện có từ tháng 1 năm 2012 đến tháng 12 năm 2014. Kết quả hẳn không có gì bất ngờ vì chúng ta đã xem dữ liệu này trong bài học trước:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Giờ hãy xây dựng mô hình!

### Tạo tập dữ liệu huấn luyện và kiểm tra

Chia các số liệu theo giờ theo thời gian, không xáo trộn chúng. Bắt đầu bằng các số liệu cũ hơn để huấn luyện, sau đó đối chiếu dự báo với các số liệu mới hơn chưa có tại thời điểm đưa ra từng dự báo.

1. Dùng dữ liệu từ ngày 1 tháng 11 đến ngày 29 tháng 12 năm 2014 để huấn luyện. Giữ lại 48 giờ cuối cùng, tức ngày 30 và 31 tháng 12, để kiểm tra:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Trực quan hóa các khác biệt:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![dữ liệu huấn luyện và kiểm tra](../../../../translated_images/vi/train-test.8928d14e5b91fc94.webp)

### Chuẩn bị dữ liệu để huấn luyện

Bây giờ, bạn cần chuẩn bị dữ liệu để huấn luyện bằng cách lọc và chuẩn hóa dữ liệu. Lọc tập dữ liệu để chỉ giữ lại những khoảng thời gian và cột cần thiết, đồng thời chuẩn hóa để dữ liệu nằm trong khoảng 0,1.

1. Lọc tập dữ liệu gốc để chỉ giữ lại các khoảng thời gian đã nêu cho mỗi tập, cùng với cột “load” cần thiết và ngày tháng:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Bạn có thể xem hình dạng của dữ liệu:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Chuẩn hóa dữ liệu để đưa về phạm vi (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Trực quan hóa dữ liệu gốc và dữ liệu đã chuẩn hóa:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![gốc](../../../../translated_images/vi/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/vi/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Sau khi đã hiệu chỉnh dữ liệu chuẩn hóa, bạn có thể chuẩn hóa dữ liệu kiểm tra:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Triển khai ARIMA

Đã đến lúc triển khai ARIMA! Bây giờ bạn sẽ sử dụng thư viện `statsmodels` mà bạn đã cài đặt trước đó.

Tiếp theo, bạn cần thực hiện một số bước

   1. Xác định mô hình bằng cách gọi `SARIMAX()` và truyền vào các tham số của mô hình: p, d và q, cùng với P, D và Q.
   2. Chuẩn bị mô hình bằng dữ liệu huấn luyện bằng cách gọi hàm fit() .
   3. Đưa ra dự đoán bằng cách gọi hàm `forecast()` và chỉ định số bước (mà `horizon`) cần dự báo.

> 🎓 Các tham số này có ý nghĩa gì? Trong mô hình ARIMA có 3 tham số giúp mô hình hóa các khía cạnh chính của chuỗi thời gian: tính mùa vụ, xu hướng và nhiễu. Các tham số đó là:

`p`: tham số gắn với thành phần tự hồi quy của mô hình, sử dụng *các giá trị trong quá khứ* .
`d`: tham số gắn với thành phần tích phân của mô hình, ảnh hưởng đến mức độ *sai phân* (🎓 Còn nhớ sai phân 👆 chứ?) được áp dụng cho chuỗi thời gian.
`q`: tham số gắn với thành phần trung bình trượt của mô hình.

> Lưu ý: Nếu dữ liệu có yếu tố mùa vụ — như dữ liệu này — chúng ta dùng mô hình ARIMA mùa vụ (SARIMA). Trong trường hợp đó, bạn cần dùng một bộ tham số khác: `P`, `D`, và `Q` các tham số này mô tả những mối liên hệ tương tự như `p`, `d`, và `q`, nhưng tương ứng với các thành phần mùa vụ của mô hình.

1. Trước tiên, hãy đặt giá trị chân trời dự báo mong muốn. Thử 3 giờ nhé:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Việc chọn các giá trị phù hợp nhất cho tham số của mô hình ARIMA có thể khó khăn vì phần nào mang tính chủ quan và tốn thời gian. Bạn có thể cân nhắc dùng hàm `auto_arima()` từ thư viện [`pyramid` để chọn](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Tạm thời, hãy thử chọn thủ công một vài giá trị để tìm mô hình phù hợp.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Một bảng kết quả sẽ được in ra.

Bạn đã xây dựng mô hình đầu tiên! Giờ chúng ta cần tìm cách đánh giá mô hình.

### Đánh giá mô hình

Phần tóm tắt phía trên mô tả độ khớp với dữ liệu huấn luyện. Để xem mô hình dự báo các giờ tiếp theo tốt đến đâu, hãy dùng phương pháp **đánh giá cuốn chiếu**. Vòng lặp bên dưới khớp mô hình với 720 số liệu theo giờ gần nhất và dự báo ba giờ tiếp theo trước khi biết phụ tải của các giờ đó.

Sau mỗi lần dự báo, chỉ thêm phụ tải mới được quan sát đầu tiên và loại bỏ số liệu cũ nhất. Lần dự báo tiếp theo bắt đầu sau đó một giờ, chứ không phải ba giờ. Cách này giữ nguyên kích thước cửa sổ huấn luyện, dù việc khớp lại mô hình ở mỗi bước sẽ tốn thời gian.

1. Trước tiên, tạo một điểm dữ liệu kiểm tra cho mỗi bước HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | phụ tải | phụ tải+1 | phụ tải+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Dự đoán trên dữ liệu kiểm tra bằng phương pháp cửa sổ trượt này, trong một vòng lặp có số lần lặp bằng độ dài dữ liệu kiểm tra:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Bạn có thể theo dõi quá trình huấn luyện:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. So sánh các dự đoán với phụ tải thực tế:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Kết quả
    |     |            | dấu thời gian | giờ   | dự đoán | thực tế   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Kiểm tra độ chính xác của mô hình

Kiểm tra độ chính xác của mô hình bằng cách tính sai số phần trăm tuyệt đối trung bình (MAPE) trên tất cả các dự đoán.

> **🧮 Cho tôi xem phép tính**
>
> ![MAPE](../../../../translated_images/vi/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) được dùng để biểu thị độ chính xác của dự đoán dưới dạng tỷ lệ, theo công thức phía trên. Chênh lệch giữa giá trị thực tế<sub>t</sub> và giá trị dự đoán<sub>t</sub> được chia cho giá trị thực tế<sub>t</sub>. “Giá trị tuyệt đối trong phép tính này được cộng lại cho mọi thời điểm dự báo rồi chia cho số điểm được khớp n.” [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Biểu diễn phương trình bằng mã:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Tính MAPE cho một bước:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE dự báo một bước: 0.5570581332313952 %

1. In MAPE dự báo nhiều bước:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    MAPE càng thấp càng tốt. Để làm mốc so sánh, hãy thử dự đoán phụ tải được quan sát gần nhất cho cả ba giờ của mỗi lần dự báo. So sánh sai số của cách này với sai số của mô hình trong cùng các giờ kiểm tra, lần lượt theo từng chân trời dự báo.

1. Nhưng như thường lệ, cách dễ nhất để xem dạng đo lường độ chính xác này là trực quan hóa, vậy hãy vẽ biểu đồ:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![mô hình chuỗi thời gian](../../../../translated_images/vi/accuracy.2c47fe1bf15f44b3.webp)

Dự báo bám sát phụ tải ở những đoạn nào, và bỏ lỡ đỉnh ở những đoạn nào?

---

## 🚀Thử thách

Tìm hiểu các cách kiểm tra độ chính xác của mô hình chuỗi thời gian. Trong bài học này, chúng ta có đề cập đến MAPE, nhưng còn phương pháp nào khác có thể dùng không? Hãy tìm hiểu và ghi chú về chúng. Bạn có thể tìm thấy một tài liệu hữu ích [tại đây](https://otexts.com/fpp2/accuracy.html)

## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ôn tập và tự học

Bài học này chỉ đề cập đến những kiến thức cơ bản về Dự báo chuỗi thời gian bằng ARIMA. Hãy dành thời gian đào sâu kiến thức bằng cách khám phá [kho lưu trữ này](https://microsoft.github.io/forecasting/) và các loại mô hình khác nhau trong đó để tìm hiểu những cách khác để xây dựng mô hình chuỗi thời gian.

## Bài tập

[Một mô hình ARIMA mới](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->