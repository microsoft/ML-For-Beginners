# Bắt đầu với Python và Scikit-learn để xây dựng các mô hình hồi quy

![Tóm tắt về hồi quy trong một bản phác họa ghi chú](../../../../translated_images/vi/ml-regression.4e4f70e3b3ed446e.webp)

> Bản phác họa ghi chú của [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Bài kiểm tra trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Bài học này có phiên bản dành cho R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Giới thiệu

Trong bốn bài học này, bạn sẽ khám phá cách xây dựng các mô hình hồi quy. Chúng ta sẽ sớm thảo luận về mục đích của chúng. Nhưng trước khi bắt đầu, hãy đảm bảo bạn đã chuẩn bị đúng các công cụ cần thiết!

Trong bài học này, bạn sẽ học cách:

- Cấu hình máy tính để thực hiện các tác vụ học máy cục bộ.
- Làm việc với Jupyter Notebooks.
- Sử dụng Scikit-learn, bao gồm cả cách cài đặt.
- Khám phá hồi quy tuyến tính qua một bài thực hành.

## Cài đặt và cấu hình

[![ML cho người mới bắt đầu - Chuẩn bị công cụ để xây dựng các mô hình Machine Learning](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn cấu hình máy tính cho ML.

1. **Cài đặt Python**. Đảm bảo rằng [Python](https://www.python.org/downloads/) đã được cài đặt trên máy tính của bạn. Bạn sẽ dùng Python cho nhiều tác vụ khoa học dữ liệu và học máy. Hầu hết hệ thống máy tính đều đã có Python. Để được hướng dẫn cài đặt, hãy làm theo [hướng dẫn Python cho Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Tuy nhiên, một số cách sử dụng Python cần một phiên bản phần mềm, trong khi những cách khác lại cần phiên bản khác. Vì lý do này, bạn nên làm việc trong một [môi trường ảo](https://docs.python.org/3/library/venv.html).

2. **Cài đặt Visual Studio Code**. Đảm bảo bạn đã cài đặt Visual Studio Code trên máy tính. Hãy làm theo hướng dẫn này để [cài đặt Visual Studio Code](https://code.visualstudio.com/) theo cách cài đặt cơ bản. Trong khóa học này, bạn sẽ dùng Python trong Visual Studio Code, vì vậy bạn có thể muốn tìm hiểu cách [sử dụng Python trong Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Làm quen với Python bằng cách thực hành qua bộ [mô-đun học tập](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Thiết lập Python với Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Nhấp vào hình ảnh phía trên để xem video: sử dụng Python trong VS Code.

3. **Cài đặt Scikit-learn**, bằng cách làm theo [những hướng dẫn này](https://scikit-learn.org/stable/install.html). Vì bạn cần đảm bảo sử dụng Python 3, bạn nên dùng một môi trường ảo. Lưu ý, nếu cài đặt thư viện này trên máy Mac M1, trang được liên kết phía trên có hướng dẫn đặc biệt.

1. **Cài đặt Jupyter Notebook**. Bạn sẽ cần [cài đặt gói Jupyter](https://pypi.org/project/jupyter/).

## Môi trường soạn thảo ML của bạn

Bạn sẽ sử dụng **notebook** để phát triển mã Python và tạo các mô hình học máy. Đây là loại tệp phổ biến với các nhà khoa học dữ liệu; bạn có thể nhận biết chúng qua hậu tố hoặc phần mở rộng `.ipynb`.

Notebook là một môi trường tương tác cho phép nhà phát triển vừa viết mã, vừa thêm ghi chú và viết tài liệu xoay quanh mã. Điều này rất hữu ích cho các dự án mang tính thử nghiệm hoặc nghiên cứu.

[![ML cho người mới bắt đầu - Thiết lập Jupyter Notebooks để bắt đầu xây dựng các mô hình hồi quy](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn thực hiện bài tập này.

### Bài tập - làm việc với notebook

Trong thư mục này, bạn sẽ tìm thấy tệp _notebook.ipynb_.

1. Mở _notebook.ipynb_ trong Visual Studio Code.

   Một máy chủ Jupyter sẽ khởi động cùng Python 3 trở lên. Bạn sẽ thấy trong notebook có những vùng có thể `run`, tức là các đoạn mã. Bạn có thể chạy một khối mã bằng cách chọn biểu tượng trông giống nút phát.

1. Chọn biểu tượng `md` và thêm một chút Markdown cùng nội dung sau **# Chào mừng bạn đến với notebook**.

   Tiếp theo, thêm một ít mã Python.

1. Nhập **print('hello notebook')** vào khối mã.
1. Chọn mũi tên để chạy mã.

   Bạn sẽ thấy câu lệnh được in ra:

    ```output
    hello notebook
    ```

![VS Code với một notebook đang mở](../../../../translated_images/vi/notebook.4a3ee31f396b8832.webp)

Bạn có thể xen kẽ mã với các nhận xét để tự ghi chú cho notebook.

✅ Hãy dành một phút suy nghĩ xem môi trường làm việc của nhà phát triển web khác với môi trường của nhà khoa học dữ liệu như thế nào.

## Bắt đầu sử dụng Scikit-learn

Giờ đây Python đã được thiết lập trong môi trường cục bộ và bạn đã quen với Jupyter Notebooks, hãy cùng làm quen với Scikit-learn (đọc là `sci` như trong `science`). Scikit-learn cung cấp một [API phong phú](https://scikit-learn.org/stable/modules/classes.html#api-ref) để giúp bạn thực hiện các tác vụ ML.

Theo [trang web](https://scikit-learn.org/stable/getting_started.html)của họ, “Scikit-learn là thư viện học máy mã nguồn mở hỗ trợ học có giám sát và không giám sát. Thư viện này cũng cung cấp nhiều công cụ để khớp mô hình, tiền xử lý dữ liệu, lựa chọn và đánh giá mô hình cùng nhiều tiện ích khác.”

Trong khóa học này, bạn sẽ sử dụng Scikit-learn và các công cụ khác để xây dựng mô hình học máy nhằm thực hiện những tác vụ mà chúng ta gọi là “học máy truyền thống”. Chúng tôi chủ ý không đề cập đến mạng nơ-ron và học sâu, vì các chủ đề này phù hợp hơn với chương trình giảng dạy “AI cho người mới bắt đầu” sắp ra mắt.

Scikit-learn giúp bạn dễ dàng xây dựng và đánh giá các mô hình để sử dụng. Thư viện này chủ yếu tập trung vào dữ liệu số và có sẵn một số bộ dữ liệu để dùng làm công cụ học tập. Ngoài ra, thư viện còn có các mô hình dựng sẵn để học viên thử nghiệm. Hãy cùng khám phá quy trình tải dữ liệu đóng gói sẵn và sử dụng một bộ ước lượng tích hợp để tạo mô hình ML đầu tiên với Scikit-learn bằng một số dữ liệu cơ bản.

## Bài tập - notebook Scikit-learn đầu tiên của bạn

> Hướng dẫn này được gợi ý từ [ví dụ hồi quy tuyến tính](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) trên trang web của Scikit-learn.


[![ML cho người mới bắt đầu - Dự án hồi quy tuyến tính đầu tiên của bạn bằng Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Nhấp vào hình ảnh phía trên để xem video ngắn hướng dẫn thực hiện bài tập này.

Trong tệp _notebook.ipynb_ đi kèm bài học này, hãy xóa tất cả các ô bằng cách nhấn vào biểu tượng “thùng rác”.

Trong phần này, bạn sẽ làm việc với một tập dữ liệu nhỏ về bệnh tiểu đường được tích hợp trong Scikit-learn nhằm mục đích học tập. Hãy tưởng tượng bạn muốn thử nghiệm một phương pháp điều trị cho bệnh nhân tiểu đường. Các mô hình Machine Learning có thể giúp bạn xác định bệnh nhân nào sẽ đáp ứng tốt hơn với phương pháp điều trị dựa trên sự kết hợp của các biến số. Ngay cả một mô hình hồi quy rất cơ bản, khi được trực quan hóa, cũng có thể cho thấy thông tin về các biến số giúp bạn tổ chức các thử nghiệm lâm sàng trên lý thuyết.

✅ Có nhiều loại phương pháp hồi quy, và việc chọn phương pháp nào tùy thuộc vào câu trả lời bạn muốn tìm. Nếu muốn dự đoán chiều cao có thể có của một người ở độ tuổi nhất định, bạn sẽ dùng hồi quy tuyến tính vì bạn đang tìm một **giá trị số**. Nếu muốn tìm hiểu xem một loại món ăn có nên được xem là thuần chay hay không, bạn đang cần **phân loại thành một nhóm** nên bạn sẽ dùng hồi quy logistic. Bạn sẽ tìm hiểu thêm về hồi quy logistic sau. Hãy suy nghĩ về một số câu hỏi bạn có thể đặt ra cho dữ liệu và xem phương pháp nào phù hợp hơn.

Hãy bắt đầu thực hiện nhiệm vụ này.

### Nhập các thư viện

Đối với nhiệm vụ này, chúng ta sẽ nhập một số thư viện:

- **matplotlib**. Đây là một [công cụ vẽ biểu đồ](https://matplotlib.org/) hữu ích và chúng ta sẽ dùng nó để tạo biểu đồ đường.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) là một thư viện hữu ích để xử lý dữ liệu số trong Python.
- **sklearn**. Đây là thư viện [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Nhập một số thư viện để hỗ trợ các tác vụ của bạn.

1. Thêm các lệnh nhập bằng cách nhập đoạn mã sau:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ở trên, bạn đang nhập `matplotlib`, `numpy` và bạn đang nhập `datasets`, `linear_model` và `model_selection` từ `sklearn`. `model_selection` được dùng để chia dữ liệu thành các tập huấn luyện và kiểm tra.

### Bộ dữ liệu diabetes

Bộ dữ liệu tích hợp sẵn [diabetes](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) bao gồm 442 mẫu dữ liệu về bệnh tiểu đường với 10 biến đặc trưng, trong đó có một số biến như:

- age: tuổi tính theo năm
- bmi: chỉ số khối cơ thể
- bp: huyết áp trung bình
- s1 tc: tế bào T (một loại tế bào bạch cầu)

✅ Bộ dữ liệu này bao gồm khái niệm “giới tính” như một biến đặc trưng quan trọng trong nghiên cứu về bệnh tiểu đường. Nhiều bộ dữ liệu y tế bao gồm kiểu phân loại nhị phân này. Hãy suy nghĩ về việc những cách phân loại như vậy có thể khiến một số nhóm dân cư không được tiếp cận điều trị như thế nào.

Bây giờ, hãy tải dữ liệu X và y.

> 🎓 Hãy nhớ rằng đây là học có giám sát, và chúng ta cần một mục tiêu có tên là “y”.

Trong một ô mã mới, hãy tải bộ dữ liệu diabetes bằng cách gọi `load_diabetes()`. Đầu vào `return_X_y=True` cho biết rằng `X` sẽ là một ma trận dữ liệu, còn `y` sẽ là mục tiêu hồi quy.

1. Thêm một số lệnh in để hiển thị hình dạng của ma trận dữ liệu và phần tử đầu tiên:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Kết quả trả về là một bộ. Bạn đang gán hai giá trị đầu tiên của bộ đó cho `X` và `y` tương ứng. Tìm hiểu thêm [về bộ dữ liệu dạng tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Hãy suy nghĩ về mối quan hệ giữa dữ liệu và mục tiêu hồi quy. Hồi quy tuyến tính dự đoán mối quan hệ giữa đặc trưng X và biến mục tiêu y. Bạn có thể tìm thấy [mục tiêu](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) của bộ dữ liệu diabetes trong tài liệu không? Xét mục tiêu đó, bộ dữ liệu này thể hiện điều gì?

2. Tiếp theo, chọn một phần của bộ dữ liệu này để vẽ biểu đồ bằng cách chọn cột thứ 3. Bạn có thể làm điều này bằng cách sử dụng toán tử `:` để chọn tất cả các hàng, rồi chọn cột thứ 3 bằng chỉ mục (2). Bạn cũng có thể định hình lại dữ liệu thành mảng 2D - như yêu cầu khi vẽ biểu đồ - bằng cách sử dụng `reshape(n_rows, n_columns)`. Nếu một trong các tham số là -1, kích thước tương ứng sẽ được tính tự động.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Bất cứ lúc nào, hãy in dữ liệu ra để kiểm tra hình dạng của nó.

3. Giờ đây bạn đã có dữ liệu sẵn sàng để vẽ biểu đồ, hãy xem liệu máy có thể giúp xác định ranh giới hợp lý giữa các con số trong bộ dữ liệu này hay không. Để làm điều đó, bạn cần chia cả dữ liệu (X) và mục tiêu (y) thành các tập kiểm tra và huấn luyện. Scikit-learn có cách đơn giản để thực hiện việc này; bạn có thể chia dữ liệu kiểm tra tại một điểm xác định.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Bây giờ bạn đã sẵn sàng huấn luyện mô hình! Tải mô hình hồi quy tuyến tính và huấn luyện mô hình bằng các tập X và y huấn luyện thông qua `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` là một hàm bạn sẽ gặp trong nhiều thư viện ML như TensorFlow

5. Tiếp theo, tạo một dự đoán bằng dữ liệu kiểm tra, sử dụng hàm `predict()`. Hàm này sẽ được dùng để vẽ đường thẳng giữa các nhóm dữ liệu

    ```python
    y_pred = model.predict(X_test)
    ```

6. Bây giờ là lúc hiển thị dữ liệu trên biểu đồ. Matplotlib là một công cụ rất hữu ích cho nhiệm vụ này. Tạo biểu đồ phân tán cho toàn bộ dữ liệu X và y kiểm tra, rồi dùng dự đoán để vẽ một đường thẳng ở vị trí phù hợp nhất, giữa các nhóm dữ liệu của mô hình.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![biểu đồ phân tán thể hiện các điểm dữ liệu về bệnh tiểu đường](../../../../translated_images/vi/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Hãy suy nghĩ về những gì đang diễn ra ở đây. Một đường thẳng chạy qua nhiều chấm dữ liệu nhỏ, nhưng chính xác thì nó đang làm gì? Bạn có thấy mình có thể dùng đường này để dự đoán vị trí của một điểm dữ liệu mới chưa từng thấy trên trục y của biểu đồ không? Hãy thử diễn đạt mục đích thực tế của mô hình này bằng lời.

Xin chúc mừng, bạn đã xây dựng mô hình hồi quy tuyến tính đầu tiên, tạo dự đoán bằng mô hình đó và hiển thị kết quả trên biểu đồ!

---
## 🚀Thử thách

Vẽ biểu đồ cho một biến khác trong bộ dữ liệu này. Gợi ý: chỉnh sửa dòng này: `X = X[:,2]`. Với mục tiêu của bộ dữ liệu này, bạn có thể khám phá điều gì về diễn tiến của bệnh tiểu đường?
## [Bài kiểm tra sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Ôn tập & Tự học

Trong hướng dẫn này, bạn đã làm việc với hồi quy tuyến tính đơn giản thay vì hồi quy tuyến tính đơn biến hoặc đa biến. Hãy đọc thêm đôi chút về sự khác biệt giữa các phương pháp này, hoặc xem [video này](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Đọc thêm về khái niệm hồi quy và suy nghĩ về những loại câu hỏi nào có thể được trả lời bằng kỹ thuật này. Hãy xem [hướng dẫn](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) này để hiểu sâu hơn.

## Bài tập

[Một bộ dữ liệu khác](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->