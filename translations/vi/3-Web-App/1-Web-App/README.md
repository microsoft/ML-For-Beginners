# Xây dựng ứng dụng web để sử dụng mô hình ML

Trong bài học này, bạn sẽ huấn luyện mô hình ML trên một tập dữ liệu ngoài sức tưởng tượng: _các lần nhìn thấy UFO trong thế kỷ vừa qua_, được lấy từ cơ sở dữ liệu của NUFORC.

Bạn sẽ học cách:

- “pickle” một mô hình đã huấn luyện
- sử dụng mô hình đó trong ứng dụng Flask

Chúng ta sẽ tiếp tục dùng notebook để làm sạch dữ liệu và huấn luyện mô hình, nhưng bạn có thể tiến thêm một bước bằng cách khám phá việc sử dụng mô hình trong thực tế, có thể nói vậy: trong một ứng dụng web.

Để làm việc này, bạn cần xây dựng một ứng dụng web bằng Flask.

## [Bài trắc nghiệm trước bài học](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Xây dựng ứng dụng

Có nhiều cách xây dựng ứng dụng web để sử dụng các mô hình học máy. Kiến trúc web của bạn có thể ảnh hưởng đến cách huấn luyện mô hình. Hãy tưởng tượng bạn đang làm việc trong một doanh nghiệp, nơi nhóm khoa học dữ liệu đã huấn luyện một mô hình và muốn bạn sử dụng nó trong ứng dụng.

### Những điều cần cân nhắc

Có nhiều câu hỏi bạn cần đặt ra:

- **Đây là ứng dụng web hay ứng dụng di động?** Nếu đang xây dựng ứng dụng di động hoặc cần sử dụng mô hình trong bối cảnh IoT, bạn có thể dùng [TensorFlow Lite](https://www.tensorflow.org/lite/) và sử dụng mô hình trong ứng dụng Android hoặc iOS.
- **Mô hình sẽ nằm ở đâu?** Trên đám mây hay trên thiết bị?
- **Hỗ trợ ngoại tuyến.** Ứng dụng có cần hoạt động ngoại tuyến không?
- **Công nghệ nào đã được dùng để huấn luyện mô hình?** Công nghệ được chọn có thể ảnh hưởng đến các công cụ bạn cần dùng.
    - **Sử dụng TensorFlow.** Ví dụ, nếu bạn huấn luyện mô hình bằng TensorFlow, hệ sinh thái này cho phép chuyển đổi mô hình TensorFlow để sử dụng trong ứng dụng web bằng [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Sử dụng PyTorch.** Nếu bạn xây dựng mô hình bằng thư viện như [PyTorch](https://pytorch.org/), bạn có thể xuất mô hình sang định dạng [ONNX](https://onnx.ai/) (Open Neural Network Exchange) để sử dụng trong các ứng dụng web JavaScript có thể dùng [Onnx Runtime](https://www.onnxruntime.ai/). Tùy chọn này sẽ được khám phá trong một bài học sau với mô hình được huấn luyện bằng Scikit-learn.
    - **Sử dụng Lobe.ai hoặc Azure Custom Vision.** Nếu bạn đang sử dụng một dịch vụ ML SaaS (Phần mềm dưới dạng dịch vụ) như [Lobe.ai](https://lobe.ai/) hoặc [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) để huấn luyện mô hình, loại phần mềm này cung cấp cách xuất mô hình cho nhiều nền tảng, bao gồm cả việc tạo API riêng để ứng dụng trực tuyến của bạn có thể gửi yêu cầu trên đám mây.

Bạn cũng có thể xây dựng cả một ứng dụng web Flask có khả năng tự huấn luyện mô hình trong trình duyệt web. Việc này cũng có thể thực hiện bằng TensorFlow.js trong môi trường JavaScript.

Với mục đích của chúng ta, vì đã làm việc với các notebook dựa trên Python, hãy cùng tìm hiểu các bước cần thực hiện để xuất mô hình đã huấn luyện từ notebook sang định dạng mà ứng dụng web được xây dựng bằng Python có thể đọc.

## Công cụ

Trong bài tập này, bạn cần hai công cụ: Flask và Pickle; cả hai đều chạy trên Python.

✅ Còn [Flask](https://palletsprojects.com/p/flask/)? Được những người tạo ra định nghĩa là một “micro-framework”, Flask cung cấp các tính năng cơ bản của khung web bằng Python và một công cụ tạo khuôn mẫu để xây dựng trang web. Hãy xem [mô-đun Learn này](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) để thực hành xây dựng ứng dụng bằng Flask.

✅ Còn [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 là một mô-đun Python dùng để tuần tự hóa và giải tuần tự cấu trúc đối tượng Python. Khi “pickle” một mô hình, bạn tuần tự hóa hoặc làm phẳng cấu trúc của nó để sử dụng trên web. Hãy cẩn thận: bản thân pickle không an toàn, vì vậy hãy thận trọng nếu được nhắc “un-pickle” một tệp. Tệp đã pickle có phần mở rộng `.pkl`.

## Bài tập - làm sạch dữ liệu

Trong bài học này, bạn sẽ sử dụng dữ liệu về 80.000 lần nhìn thấy UFO, do [NUFORC](https://nuforc.org) (Trung tâm Báo cáo UFO Quốc gia)thu thập. Dữ liệu này có một số mô tả thú vị về các lần nhìn thấy UFO, chẳng hạn:

- **Mô tả dài.** “Một người đàn ông bước ra từ luồng sáng chiếu xuống bãi cỏ vào ban đêm rồi chạy về phía bãi đỗ xe của Texas Instruments.”
- **Mô tả ngắn.** “những ánh đèn đuổi theo chúng tôi.”

Tệp [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) bảng tính bao gồm các cột về `city`, `state` và `country` nơi xảy ra lần nhìn thấy, `shape` của vật thể `latitude` và `longitude`.

Trong [notebook trống](notebook.ipynb) được đính kèm trong bài học này:

1. import `pandas`, `matplotlib`và `numpy` như trong các bài học trước, rồi nhập bảng tính ufos. Bạn có thể xem một tập dữ liệu mẫu:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Chuyển dữ liệu ufos thành một dataframe nhỏ với các tiêu đề mới. Kiểm tra các giá trị riêng biệt trong trường `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Bây giờ, bạn có thể giảm lượng dữ liệu cần xử lý bằng cách loại bỏ mọi giá trị null và chỉ nhập các lần nhìn thấy kéo dài từ 1 đến 60 giây:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Nhập thư viện `LabelEncoder` của Scikit-learn để chuyển các giá trị văn bản về quốc gia thành số:

    ✅ LabelEncoder mã hóa dữ liệu theo thứ tự bảng chữ cái

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dữ liệu của bạn sẽ trông như sau:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Bài tập - xây dựng mô hình

Bây giờ, bạn có thể chuẩn bị huấn luyện mô hình bằng cách chia dữ liệu thành nhóm huấn luyện và nhóm kiểm tra.

1. Chọn ba đặc trưng bạn muốn dùng để huấn luyện làm vector X; vector y sẽ là `Country`. Bạn cần có thể nhập `Seconds`, `Latitude` và `Longitude` để nhận về mã quốc gia.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Huấn luyện mô hình bằng hồi quy logistic:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

Độ chính xác khá ổn **(khoảng)**, điều này không có gì đáng ngạc nhiên, vì `Country` và `Latitude/Longitude` có tương quan với nhau.

Mô hình bạn tạo ra không có gì đột phá; bạn lẽ ra có thể suy ra `Country` từ `Latitude` và `Longitude`của nó, nhưng đây là một bài tập tốt để thử huấn luyện từ dữ liệu thô mà bạn đã làm sạch, xuất ra, rồi sử dụng mô hình này trong ứng dụng web.

## Bài tập - “pickle” mô hình

Bây giờ là lúc _pickle_ mô hình của bạn! Bạn có thể thực hiện việc đó chỉ với vài dòng mã. Sau khi mô hình được _pickle_, hãy tải mô hình đã pickle và kiểm thử bằng một mảng dữ liệu mẫu chứa các giá trị về số giây, vĩ độ và kinh độ,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Mô hình trả về **'3'**, là mã quốc gia của Vương quốc Anh. Thật kỳ lạ! 👽! 👽

Chỉ tải tệp pickle do chính bạn tạo hoặc lấy từ nguồn đáng tin cậy: việc tải tệp pickle có thể thực thi mã Python. Hãy huấn luyện và lưu mô hình trong cùng môi trường Python mà bạn dùng cho Flask để các phiên bản thư viện khớp nhau.

> **Chỉ dùng ứng dụng này làm bản minh họa học tập cục bộ.** Ứng dụng đặt `debug=False`, nhưng máy chủ phát triển tích hợp của Flask vẫn chỉ dành cho thực hành cục bộ, không phải môi trường sản xuất. Đừng công khai máy chủ này như một dịch vụ; khi triển khai, hãy làm theo [hướng dẫn triển khai Flask lên môi trường sản xuất](https://flask.palletsprojects.com/en/stable/deploying/).

## Bài tập - xây dựng ứng dụng Flask

Bây giờ, bạn có thể xây dựng một ứng dụng Flask để gọi mô hình và trả về kết quả tương tự theo cách trực quan hơn.

1. Bắt đầu bằng cách tạo một thư mục có tên **web-app** cạnh tệp _notebook.ipynb_ chứa tệp _ufo-model.pkl_ .

1. Trong thư mục đó, tạo thêm ba thư mục: **static**, bên trong có thư mục **css** , và **templates**. Bây giờ, bạn sẽ có các tệp và thư mục sau:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Tham khảo thư mục solution để xem ứng dụng hoàn chỉnh

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Tệp đầu tiên cần tạo trong thư mục _web-app_ là tệp **requirements.txt** . Giống như _package.json_ trong ứng dụng JavaScript, tệp này liệt kê các phần phụ thuộc mà ứng dụng cần. Trong tệp **requirements.txt** hãy thêm các dòng sau:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Bây giờ, chạy tệp này bằng cách chuyển đến thư mục _web-app_:

    ```bash
    cd web-app
    ```

1. Trong terminal, nhập `pip install`để cài đặt các thư viện được liệt kê trong _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Bây giờ, bạn đã sẵn sàng tạo thêm ba tệp để hoàn thiện ứng dụng:

    1. Tạo **app.py** ở thư mục gốc.
    2. Tạo **index.html** trong thư mục _templates_ .
    3. Tạo **styles.css** trong thư mục _static/css_ .

1. Hoàn thiện tệp _styles.css_ bằng một vài kiểu định dạng:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. Tiếp theo, hoàn thiện tệp _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Hãy xem cách tạo khuôn mẫu trong tệp này. Lưu ý cú pháp “mustache” quanh các biến do ứng dụng cung cấp, chẳng hạn như văn bản dự đoán: `{{}}`. Ngoài ra còn có một biểu mẫu gửi yêu cầu dự đoán đến tuyến `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Trong `app.py` hãy thêm:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 Mẹo: hãy tắt chế độ gỡ lỗi trong ví dụ này. Máy chủ tích hợp của Flask dành cho việc học tập cục bộ, không phải để lưu trữ ứng dụng trong môi trường sản xuất.

Nếu bạn chạy `python app.py` hoặc `python3 app.py` - máy chủ web sẽ khởi động trên máy của bạn, và bạn có thể điền một biểu mẫu ngắn để tìm câu trả lời cho câu hỏi đang khiến bạn tò mò: UFO đã được nhìn thấy ở đâu!

Trước khi làm vậy, hãy xem các phần của `app.py`:

1. Trước tiên, các phần phụ thuộc được tải và ứng dụng khởi động.
1. Tiếp theo, mô hình được nhập.
1. Sau đó, index.html được hiển thị trên tuyến trang chủ.

Trên `/predict` tuyến này, một số việc sẽ diễn ra khi biểu mẫu được gửi:

1. Ứng dụng kiểm tra xem biểu mẫu có chứa chính xác một giá trị cho mỗi trường được đặt tên hay không. Số giây phải nằm trong khoảng từ 1 đến 60, khớp với dữ liệu huấn luyện; vĩ độ phải nằm trong khoảng từ -90 đến 90 độ, còn kinh độ từ -180 đến 180 độ. Chấp nhận các giá trị thập phân. Nếu thiếu, thừa, lặp lại, không phải số, không hữu hạn hoặc nằm ngoài phạm vi, biểu mẫu sẽ được trả về kèm lời giải thích và trạng thái HTTP `400` (yêu cầu không hợp lệ).
1. Các giá trị hợp lệ được đưa vào một DataFrame gồm một hàng, với cùng tên cột và thứ tự như dữ liệu huấn luyện: `Seconds`, `Latitude`, `Longitude`. Thứ tự các trường được gửi trong biểu mẫu không làm thay đổi ý nghĩa của các đặc trưng.
2. Tên quốc gia cần hiển thị được chuyển từ mã quốc gia dự đoán thành văn bản dễ đọc, rồi giá trị đó được gửi lại cho index.html để hiển thị trong mẫu.

Sử dụng mô hình theo cách này với Flask và mô hình đã pickle tương đối đơn giản. Khó nhất là hiểu dữ liệu cần gửi đến mô hình có cấu trúc ra sao để nhận được dự đoán. Điều đó hoàn toàn phụ thuộc vào cách mô hình được huấn luyện. Với mô hình này, cần nhập ba điểm dữ liệu để đưa ra dự đoán.

Để kiểm tra ví dụ hoàn chỉnh, hãy chạy `python -m unittest discover -s solution/web-app -p test_app.py -v` từ thư mục bài học này. Các bài kiểm thử thực thi những ô Python trong notebook lời giải ở một bản sao tạm thời, tự tạo mô hình và kiểm tra các dự đoán hợp lệ, thứ tự trường, dữ liệu đầu vào không hợp lệ, vị trí mô hình và cài đặt gỡ lỗi. Chúng không ghi đè mô hình hay notebook của bạn.

Trong môi trường chuyên nghiệp, bạn sẽ thấy việc giao tiếp tốt giữa những người huấn luyện mô hình và những người sử dụng nó trong ứng dụng web hoặc di động là cần thiết. Trong trường hợp của chúng ta, chỉ có một người, chính là bạn!

---

## 🚀 Thử thách

Thay vì làm việc trong notebook rồi nhập mô hình vào ứng dụng Flask, bạn có thể huấn luyện mô hình ngay trong ứng dụng Flask! Hãy thử chuyển đổi mã Python trong notebook của bạn, chẳng hạn sau khi dữ liệu đã được làm sạch, để huấn luyện mô hình ngay trong ứng dụng thông qua một route có tên `train`. Ưu và nhược điểm của phương pháp này là gì?

## [Bài kiểm tra sau bài giảng](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ôn tập & Tự học

Có nhiều cách để xây dựng ứng dụng web sử dụng các mô hình ML. Hãy liệt kê những cách bạn có thể dùng JavaScript hoặc Python để xây dựng ứng dụng web khai thác machine learning. Hãy cân nhắc về kiến trúc: mô hình nên nằm trong ứng dụng hay trên đám mây? Nếu chọn cách thứ hai, bạn sẽ truy cập mô hình như thế nào? Hãy phác thảo kiến trúc cho một giải pháp web ứng dụng ML.

## Bài tập

[Thử một mô hình khác](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Tuyên bố miễn trừ trách nhiệm**:
Tài liệu này đã được dịch bằng dịch vụ dịch thuật AI [Co-op Translator](https://github.com/Azure/co-op-translator). Mặc dù chúng tôi cố gắng đảm bảo độ chính xác, xin lưu ý rằng bản dịch tự động có thể chứa lỗi hoặc sai sót. Tài liệu gốc bằng ngôn ngữ gốc nên được coi là nguồn tin chính thức. Đối với thông tin quan trọng, nên sử dụng dịch vụ dịch thuật chuyên nghiệp bởi con người. Chúng tôi không chịu trách nhiệm về bất kỳ hiểu lầm hoặc giải thích sai nào phát sinh từ việc sử dụng bản dịch này.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->