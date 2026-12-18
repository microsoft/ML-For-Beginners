# Xây dựng ứng dụng web đề xuất món ăn

Trong bài học này, bạn sẽ xây dựng một mô hình phân loại bằng một số kỹ thuật đã học ở các bài trước và bộ dữ liệu món ăn ngon được sử dụng xuyên suốt chuỗi bài học này. Ngoài ra, bạn sẽ xây dựng một ứng dụng web nhỏ để sử dụng mô hình đã lưu, tận dụng môi trường chạy web của Onnx.

Một trong những ứng dụng thực tiễn hữu ích nhất của học máy là xây dựng hệ thống đề xuất, và hôm nay bạn có thể thực hiện bước đầu tiên theo hướng đó!

[![Giới thiệu ứng dụng web này](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Nhấp vào hình phía trên để xem video: Jen Looper xây dựng ứng dụng web sử dụng dữ liệu món ăn đã phân loại

## [Câu hỏi trắc nghiệm trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Trong bài học này, bạn sẽ tìm hiểu:

- Cách xây dựng mô hình và lưu mô hình dưới dạng Onnx
- Cách dùng Netron để kiểm tra mô hình
- Cách dùng mô hình trong ứng dụng web để suy luận

## Xây dựng mô hình

Xây dựng các hệ thống ML ứng dụng là một phần quan trọng trong việc tận dụng những công nghệ này cho các hệ thống doanh nghiệp. Bạn có thể sử dụng mô hình trong các ứng dụng web của mình (và do đó sử dụng chúng ngoại tuyến nếu cần) bằng cách dùng Onnx.

Trong [bài học trước](../../3-Web-App/1-Web-App/README.md), bạn đã xây dựng mô hình Hồi quy về các lần nhìn thấy UFO, "đóng gói" mô hình đó và sử dụng trong ứng dụng Flask. Kiến trúc này rất hữu ích để tìm hiểu, nhưng đây là một ứng dụng Python toàn ngăn xếp, trong khi yêu cầu của bạn có thể bao gồm việc sử dụng ứng dụng JavaScript. 

Trong bài học này, bạn có thể xây dựng một hệ thống suy luận cơ bản dựa trên JavaScript. Tuy nhiên, trước tiên bạn cần huấn luyện mô hình và chuyển đổi mô hình để sử dụng với Onnx.

## Bài tập - huấn luyện mô hình phân loại

Trước tiên, hãy huấn luyện mô hình phân loại bằng bộ dữ liệu món ăn đã được làm sạch mà chúng ta đã sử dụng. 

1. Bắt đầu bằng cách nhập các thư viện hữu ích:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Bạn cần có '[skl2onnx](https://onnx.ai/sklearn-onnx/)' để chuyển đổi mô hình Scikit-learn sang định dạng Onnx.

1. Tiếp theo, xử lý dữ liệu giống như trong các bài học trước bằng cách đọc tệp CSV với `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Loại bỏ hai cột không cần thiết đầu tiên và lưu phần dữ liệu còn lại dưới tên 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Lưu nhãn dưới tên 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Bắt đầu quy trình huấn luyện

Chúng ta sẽ dùng thư viện 'SVC', vốn có độ chính xác tốt.

1. Nhập các thư viện thích hợp từ Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Tách tập huấn luyện và tập kiểm tra, giữ nguyên tỷ lệ các lớp, rồi chỉ cân bằng tập huấn luyện:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Áp dụng SMOTE trước khi chia tập có thể làm rò rỉ thông tin và khiến điểm đánh giá bị thổi phồng. Giữ nguyên tập kiểm tra: tập này chỉ nên chứa các công thức gốc với phân bố lớp tự nhiên của chúng.

1. Xây dựng mô hình phân loại SVC như trong bài học trước:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Bây giờ, hãy kiểm tra mô hình bằng cách gọi `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. In báo cáo phân loại để kiểm tra chất lượng mô hình:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Đây là ví dụ về báo cáo trên các công thức ban đầu trong tập kiểm tra (kết quả có thể khác nhau tùy phiên bản thư viện):

    ```output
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

### Chuyển đổi mô hình sang Onnx

Đảm bảo thực hiện chuyển đổi với số lượng Tensor phù hợp. Bộ dữ liệu này liệt kê 380 nguyên liệu, vì vậy bạn cần ghi số đó trong `FloatTensorType`:

1. Chuyển đổi bằng cách sử dụng số lượng Tensor là 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Tạo onx và lưu thành tệp **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Lưu ý, bạn có thể truyền [các tùy chọn](https://onnx.ai/sklearn-onnx/parameterized.html) vào tập lệnh chuyển đổi. Trong trường hợp này, chúng ta truyền 'nocl' với giá trị True và 'zipmap' với giá trị False. Vì đây là mô hình phân loại, bạn có thể chọn loại bỏ ZipMap, vốn tạo ra một danh sách các từ điển (không cần thiết). `nocl` đề cập đến việc thông tin lớp được đưa vào mô hình. Giảm kích thước mô hình bằng cách đặt `nocl` thành 'True'. 

Giờ đây, khi chạy toàn bộ notebook, một mô hình Onnx sẽ được tạo và lưu vào thư mục này.

## Xem mô hình

Mô hình Onnx không dễ quan sát trong Visual Studio Code, nhưng có một phần mềm miễn phí rất tốt được nhiều nhà nghiên cứu sử dụng để trực quan hóa mô hình và đảm bảo mô hình được xây dựng đúng cách. Tải xuống [Netron](https://github.com/lutzroeder/Netron) rồi mở tệp model.onnx. Bạn có thể xem mô hình đơn giản của mình dưới dạng trực quan, với 380 đầu vào và bộ phân loại được liệt kê:

![Hình ảnh Netron](../../../../translated_images/vi/netron.a05f39410211915e.webp)

Netron là công cụ hữu ích để xem các mô hình của bạn.

Giờ đây, bạn đã sẵn sàng sử dụng mô hình hữu ích này trong ứng dụng web. Hãy xây dựng một ứng dụng tiện lợi khi bạn mở tủ lạnh và muốn tìm hiểu có thể dùng kết hợp những nguyên liệu còn thừa nào để nấu một món ăn thuộc một nền ẩm thực nhất định, theo kết quả xác định của mô hình.

## Xây dựng ứng dụng web đề xuất

Bạn có thể sử dụng mô hình trực tiếp trong ứng dụng web. Kiến trúc này cũng cho phép bạn chạy ứng dụng cục bộ và thậm chí ngoại tuyến nếu cần. Hãy bắt đầu bằng cách tạo một tệp `index.html` trong cùng thư mục nơi bạn đã lưu tệp `model.onnx` .

1. Trong tệp này _index.html_, hãy thêm đoạn mã đánh dấu sau:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Tiếp theo, trong `body` các thẻ, hãy thêm một chút mã đánh dấu để hiển thị danh sách các hộp kiểm tương ứng với một số nguyên liệu:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Lưu ý rằng mỗi hộp kiểm được gán một giá trị. Giá trị này thể hiện chỉ số của nguyên liệu trong bộ dữ liệu. Ví dụ, trong danh sách theo thứ tự bảng chữ cái này, Apple nằm ở cột thứ năm, nên giá trị của nó là '4' vì chúng ta bắt đầu đếm từ 0. Bạn có thể tham khảo [bảng tính nguyên liệu](../../../../4-Classification/data/ingredient_indexes.csv) để tìm chỉ số của một nguyên liệu cụ thể.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Trước tiên, hãy nhập [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime được dùng để chạy các mô hình Onnx trên nhiều nền tảng phần cứng, đồng thời cung cấp khả năng tối ưu hóa và một API để sử dụng.

1. Sau khi đã thiết lập Runtime, bạn có thể gọi nó:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

Trong đoạn mã này, có một số việc đang diễn ra:

1. Bạn đã tạo một mảng gồm 380 giá trị có thể có (1 hoặc 0) để thiết lập và gửi đến mô hình nhằm suy luận, tùy thuộc vào việc hộp kiểm của nguyên liệu có được chọn hay không.
2. Bạn đã tạo một mảng các hộp kiểm và một cách xác định xem chúng có được chọn hay không trong một `init` hàm được gọi khi ứng dụng khởi chạy. Khi một hộp kiểm được chọn, mảng `ingredients` được thay đổi để phản ánh nguyên liệu đã chọn.
3. Bạn đã tạo một hàm `testCheckboxes` để kiểm tra xem có hộp kiểm nào được chọn hay không.
4. Bạn sử dụng hàm `startInference` khi nhấn nút; nếu có hộp kiểm nào được chọn, bạn sẽ bắt đầu suy luận.
5. Quy trình suy luận bao gồm:
   1. Thiết lập tải mô hình bất đồng bộ
   2. Tạo cấu trúc Tensor để gửi đến mô hình
   3. Tạo 'feeds' phản ánh `float_input` đầu vào mà bạn đã tạo khi huấn luyện mô hình (bạn có thể dùng Netron để xác minh tên đó)
   4. Gửi các 'feeds' này đến mô hình và chờ phản hồi

## Kiểm tra ứng dụng

Mở một phiên terminal trong Visual Studio Code tại thư mục chứa tệp index.html. Đảm bảo bạn đã cài đặt [http-server](https://www.npmjs.com/package/http-server) trên toàn hệ thống, rồi nhập `http-server` tại dấu nhắc lệnh. Một trang localhost sẽ mở ra để bạn xem ứng dụng web. Hãy kiểm tra món ăn thuộc nền ẩm thực nào được đề xuất dựa trên các nguyên liệu khác nhau:

![Ứng dụng web về nguyên liệu](../../../../translated_images/vi/web-app.4c76450cabe20036.webp)

Xin chúc mừng, bạn đã tạo một ứng dụng web 'đề xuất' với một vài trường. Hãy dành thời gian phát triển thêm hệ thống này!
## 🚀Thử thách

Ứng dụng web của bạn còn rất đơn giản, vì vậy hãy tiếp tục mở rộng ứng dụng bằng cách sử dụng các nguyên liệu và chỉ số của chúng từ [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dữ liệu. Những cách kết hợp hương vị nào phù hợp để tạo nên một món ăn đặc trưng của một quốc gia?

## [Câu hỏi trắc nghiệm sau bài học](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ôn tập & Tự học

Bài học này mới chỉ đề cập sơ lược đến ích lợi của việc tạo hệ thống đề xuất nguyên liệu món ăn; lĩnh vực ứng dụng ML này có rất nhiều ví dụ phong phú. Hãy đọc thêm về cách xây dựng các hệ thống này:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Bài tập 

[Xây dựng một hệ thống đề xuất mới](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->