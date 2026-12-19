# ساخت یک برنامهٔ وب برای استفاده از یک مدل یادگیری ماشین

در این درس، مدلی از یادگیری ماشین را با مجموعه‌داده‌ای آموزش می‌دهید که واقعاً فرازمینی است: _گزارش‌های مشاهدهٔ بشقاب‌پرنده‌ها در یک قرن گذشته_, که از پایگاه دادهٔ NUFORC گردآوری شده‌اند.

یاد می‌گیرید:

- چطور یک مدل آموزش‌دیده را «pickle» کنید
- چطور از آن مدل در یک برنامهٔ Flask استفاده کنید

ما همچنان از نوت‌بوک‌ها برای پاک‌سازی داده‌ها و آموزش مدل استفاده می‌کنیم، اما می‌توانید یک گام جلوتر بروید و استفاده از یک مدل را به‌اصطلاح «در دنیای واقعی» بررسی کنید: در یک برنامهٔ وب.

برای این کار باید با استفاده از Flask یک برنامهٔ وب بسازید.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ساخت یک برنامه

روش‌های مختلفی برای ساخت برنامه‌های وبی وجود دارد که از مدل‌های یادگیری ماشین استفاده می‌کنند. معماری وب شما ممکن است بر نحوهٔ آموزش مدل تأثیر بگذارد. تصور کنید در شرکتی کار می‌کنید که گروه علم دادهٔ آن مدلی آموزش داده و از شما می‌خواهد در یک برنامه از آن استفاده کنید.

### ملاحظات

باید پرسش‌های زیادی مطرح کنید:

- **آیا برنامه وب است یا موبایل?** اگر برنامهٔ موبایل می‌سازید یا لازم است از مدل در بافت IoT استفاده کنید، می‌توانید از [TensorFlow Lite](https://www.tensorflow.org/lite/) استفاده کنید و مدل را در یک برنامهٔ Android یا iOS به کار ببرید.
- **مدل کجا قرار می‌گیرد?** در فضای ابری یا به‌صورت محلی؟
- **پشتیبانی آفلاین.** آیا برنامه باید به‌صورت آفلاین کار کند؟
- **برای آموزش مدل از چه فناوری‌ای استفاده شده است?** فناوری انتخاب‌شده ممکن است بر ابزارهایی که باید استفاده کنید تأثیر بگذارد.
    - **استفاده از TensorFlow.** برای مثال، اگر مدلی را با TensorFlow آموزش می‌دهید، این اکوسیستم امکان تبدیل مدل TensorFlow را برای استفاده در یک برنامهٔ وب فراهم می‌کند؛ این کار با استفاده از [TensorFlow.js](https://www.tensorflow.org/js/).
    - **استفاده از PyTorch.** اگر مدلی را با کتابخانه‌ای مانند [PyTorch](https://pytorch.org/)بسازید، می‌توانید آن را در قالب [ONNX](https://onnx.ai/) ((تبادل شبکهٔ عصبی باز)) برای استفاده در برنامه‌های وب JavaScript که می‌توانند از [Onnx Runtime](https://www.onnxruntime.ai/)استفاده کنند، صادر کنید. این گزینه در درسی آینده برای مدلی آموزش‌دیده با Scikit-learn بررسی خواهد شد.
    - **استفاده از Lobe.ai یا Azure Custom Vision.** اگر از یک سامانهٔ یادگیری ماشین به‌عنوان خدمت (ML SaaS) ((نرم‌افزار به‌عنوان خدمت)) مانند [Lobe.ai](https://lobe.ai/) یا [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) برای آموزش مدل استفاده می‌کنید، این نوع نرم‌افزار روش‌هایی برای صادر کردن مدل به پلتفرم‌های مختلف دارد؛ از جمله ساخت یک API اختصاصی که برنامهٔ آنلاین شما بتواند در فضای ابری آن را فراخوانی کند.

همچنین می‌توانید یک برنامهٔ وب کامل با Flask بسازید که خودش در مرورگر وب مدل را آموزش دهد. این کار را می‌توان در محیط JavaScript و با TensorFlow.js نیز انجام داد.

برای هدف ما، چون با نوت‌بوک‌های مبتنی بر Python کار کرده‌ایم، مراحل لازم برای صادر کردن یک مدل آموزش‌دیده از چنین نوت‌بوکی به قالبی را بررسی می‌کنیم که یک برنامهٔ وب ساخته‌شده با Python بتواند بخواند.

## ابزار

برای این کار به دو ابزار نیاز دارید: Flask و Pickle؛ هر دو با Python اجرا می‌شوند.

✅ چیستیِ [Flask](https://palletsprojects.com/p/flask/)؟ Flask که سازندگانش آن را «ریزچارچوب» تعریف کرده‌اند، با استفاده از Python و یک موتور قالب‌سازی، قابلیت‌های پایهٔ چارچوب‌های وب را برای ساخت صفحات وب فراهم می‌کند. برای تمرین ساخت برنامه با Flask، نگاهی به [این ماژول Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) بیندازید.

✅ چیستیِ [Pickle](https://docs.python.org/3/library/pickle.html)؟ Pickle 🥒 یک ماژول Python است که ساختار اشیای Python را سریال‌سازی و از حالت سریال خارج می‌کند. وقتی مدلی را «pickle» می‌کنید، ساختار آن را سریال‌سازی یا تخت می‌کنید تا در وب استفاده شود. مراقب باشید: pickle ذاتاً امن نیست؛ بنابراین اگر از شما خواسته شد فایلی را از حالت pickle خارج کنید، احتیاط کنید. پسوند فایل pickle‌شده `.pkl`.

## تمرین - پاک‌سازی داده‌ها

در این درس از داده‌های ۸۰٬۰۰۰ مشاهدهٔ بشقاب‌پرنده استفاده می‌کنید که توسط [NUFORC](https://nuforc.org) (مرکز ملی گزارش‌دهی بشقاب‌پرنده‌ها)گردآوری شده‌اند. این داده‌ها شامل توصیف‌های جالبی از مشاهدهٔ بشقاب‌پرنده‌ها هستند؛ برای مثال:

- **توصیف نمونهٔ طولانی.** «مردی از پرتوی نوری که شب بر چمنزاری می‌تابد بیرون می‌آید و به‌سوی پارکینگ Texas Instruments می‌دود.»
- **توصیف نمونهٔ کوتاه.** «چراغ‌ها ما را تعقیب کردند.»

صفحه‌گستردهٔ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) شامل ستون‌هایی دربارهٔ `city`, `state` و `country` محل وقوع مشاهده، `shape` و `latitude` آن شیء `longitude`.

در [نوت‌بوک خالی](notebook.ipynb) که در این درس ارائه شده است:

1. import `pandas`, `matplotlib`، و `numpy` همان‌طور که در درس‌های قبلی انجام دادید، صفحه‌گستردهٔ ufos را وارد کنید. می‌توانید نگاهی به یک نمونه‌مجموعه‌داده بیندازید:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. داده‌های ufos را به یک DataFrame کوچک با عنوان‌های تازه تبدیل کنید. مقادیر یکتای فیلد `Country` را بررسی کنید.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. حالا می‌توانید با حذف مقادیر null و وارد کردن فقط مشاهداتی که بین ۱ تا ۶۰ ثانیه طول کشیده‌اند، حجم داده‌هایی را که باید با آن‌ها کار کنیم کاهش دهید:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. کتابخانهٔ Scikit-learn به نام `LabelEncoder` را وارد کنید تا مقادیر متنی کشورها را به عدد تبدیل کنید:

    ✅ LabelEncoder داده‌ها را به‌ترتیب حروف الفبا کدگذاری می‌کند

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    داده‌های شما باید به این شکل باشند:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## تمرین - ساخت مدل

حالا می‌توانید با تقسیم داده‌ها به گروه‌های آموزش و آزمون، برای آموزش مدل آماده شوید.

1. سه ویژگی را که می‌خواهید برای آموزش استفاده کنید به‌عنوان بردار X انتخاب کنید؛ بردار y نیز برابر با `Country`خواهد بود. باید بتوانید `Seconds`, `Latitude` و `Longitude` را وارد کنید و شناسهٔ کشور را به‌عنوان خروجی بگیرید.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. مدل خود را با رگرسیون لجستیک آموزش دهید:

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

دقت بد نیست **(حدود ۹۵٪)**, که جای تعجب ندارد، چون `Country` و `Latitude/Longitude` با هم هم‌بستگی دارند.

مدلی که ساختید چندان انقلابی نیست، چون باید بتوانید `Country` را از روی `Latitude` و `Longitude`آن حدس بزنید؛ اما این تمرین خوبی است برای آموزش از داده‌های خامی که پاک‌سازی و صادر کرده‌اید و سپس استفاده از این مدل در یک برنامهٔ وب.

## تمرین - مدل خود را «pickle» کنید

حالا وقت آن است که مدل خود را _pickle_ کنید.! این کار را می‌توانید با چند خط کد انجام دهید. پس از آنکه مدل _pickle شد،_, مدل pickle‌شدهٔ خود را بارگیری کنید و با یک آرایهٔ نمونه از داده‌ها که شامل مقادیر ثانیه، عرض جغرافیایی و طول جغرافیایی است، آن را بیازمایید.

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

مدل مقدار **'3'**, را برمی‌گرداند که کد کشور بریتانیاست. شگفت‌انگیز 👽! 👽

فقط فایل pickle‌ای را بارگیری کنید که خودتان ساخته‌اید یا از منبعی قابل‌اعتماد گرفته‌اید: بارگیری یک فایل pickle می‌تواند کد Python را اجرا کند. مدل را در همان محیط Pythonای آموزش دهید و ذخیره کنید که برای Flask استفاده می‌کنید تا نسخه‌های کتابخانه‌ها با هم سازگار باشند.

> **این را به‌عنوان یک نمونهٔ آموزشی محلی نگه دارید.** برنامه مقدار `debug=False`را تنظیم می‌کند، اما سرور توسعهٔ داخلی Flask همچنان برای تمرین محلی در نظر گرفته شده است، نه برای محیط عملیاتی. آن را در معرض عموم قرار ندهید؛ برای استقرار، از راهنمای [استقرار Flask در محیط عملیاتی](https://flask.palletsprojects.com/en/stable/deploying/).

## استفاده کنید.

تمرین - ساخت یک برنامهٔ Flask

1. حالا می‌توانید برنامه‌ای با Flask بسازید که مدل را فراخوانی کند و نتایج مشابهی برگرداند، اما به‌شکلی دیداری دل‌پسندتر. **با ساخت پوشه‌ای به نام** web-app _در کنار فایل_ notebook.ipynb _که فایل_ ufo-model.pkl

1. در آن قرار دارد، شروع کنید. **در آن پوشه سه پوشهٔ دیگر بسازید:**, static **به‌همراه پوشه‌ای به نام** css **درون آن، و پوشهٔ**. templates

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    اکنون باید فایل‌ها و پوشه‌های زیر را داشته باشید:

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. ✅ برای دیدن شکل نهایی برنامه، به پوشهٔ solution مراجعه کنید _اولین فایلی که باید در پوشهٔ_ web-app **بسازید، فایل** requirements.txt _است. این فایل، مانند_ package.json **در یک برنامهٔ JavaScript، وابستگی‌های موردنیاز برنامه را فهرست می‌کند. در فایل** requirements.txt

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. این خط‌ها را اضافه کنید: _حالا با رفتن به پوشهٔ_:

    ```bash
    cd web-app
    ```

1. web-app `pip install`این فایل را اجرا کنید. _در ترمینال خود بنویسید_:

    ```bash
    pip install -r requirements.txt
    ```

1. تا کتابخانه‌های فهرست‌شده در

    1. requirements.txt **نصب شوند.** حالا آماده‌اید سه فایل دیگر بسازید تا برنامه کامل شود:
    2. فایل **app.py** را در پوشهٔ اصلی بسازید. _فایل_ index.html
    3. را در پوشهٔ **templates** بسازید. _فایل/styles.css_ را در پوشهٔ

1. static _css_ بسازید.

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

1. فایل _styles.css_ را با چند سبک تکمیل کنید:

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

    سپس فایل `{{}}`index.html `/predict` را تکمیل کنید:

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. به قالب‌سازی این فایل نگاهی بیندازید. به نحو «mustache» پیرامون متغیرهایی توجه کنید که برنامه فراهم می‌کند؛ برای نمونه، متن پیش‌بینی: `app.py` همچنین فرمی وجود دارد که یک پیش‌بینی را به مسیر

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

    > ارسال می‌کند.

در `python app.py` اضافه کنید: `python3 app.py` 💡 نکته: برای این مثال، حالت اشکال‌زدایی را خاموش نگه دارید. سرور داخلی Flask برای یادگیری محلی است، نه میزبانی در محیط عملیاتی.!

اگر `app.py`:

1. یا
1. را اجرا کنید، وب‌سرور شما به‌صورت محلی راه‌اندازی می‌شود و می‌توانید فرمی کوتاه را پر کنید تا پاسخ پرسش مهمتان را دربارهٔ محل مشاهدهٔ بشقاب‌پرنده‌ها بگیرید
1. پیش از انجام این کار، نگاهی به بخش‌های

بیندازید `/predict` ابتدا وابستگی‌ها بارگیری می‌شوند و برنامه راه می‌افتد.

1. سپس مدل وارد می‌شود. `400` (سپس index.html در مسیر اصلی رندر می‌شود.).
1. در مسیر `Seconds`, `Latitude`, `Longitude`، هنگام ارسال فرم چند اتفاق می‌افتد:
2. برنامه بررسی می‌کند که فرم دقیقاً برای هر فیلد نام‌گذاری‌شده یک مقدار داشته باشد. مقدار ثانیه باید بین ۱ و ۶۰ باشد تا با داده‌های آموزش مطابقت کند؛ عرض جغرافیایی باید بین ۹۰- و ۹۰ درجه و طول جغرافیایی بین ۱۸۰- و ۱۸۰ درجه باشد. مقادیر اعشاری پذیرفته می‌شوند. در صورت وجود مقدارهای گمشده، اضافی، تکراری، غیرعددی، نامتناهی یا خارج از محدوده، فرم همراه با توضیح و وضعیت HTTP

bad request

برگردانده می‌شود. `python -m unittest discover -s solution/web-app -p test_app.py -v` مقادیر معتبر در یک DataFrame تک‌ردیفی، با همان نام ستون‌ها و ترتیب داده‌های آموزش، قرار می‌گیرند:

ترتیب فیلدهای ارسالی در فرم معنای ویژگی‌ها را تغییر نمی‌دهد.!

---

## کشورهایی که می‌خواهیم نمایش داده شوند، از کد کشور پیش‌بینی‌شده دوباره به متن خوانا تبدیل می‌شوند و آن مقدار به index.html فرستاده می‌شود تا در قالب رندر شود.

به‌جای کار کردن در یک نوت‌بوک و وارد کردن مدل به برنامهٔ Flask، می‌توانید مدل را مستقیماً در خود برنامهٔ Flask آموزش دهید! سعی کنید کد Python خود را در نوت‌بوک، شاید پس از پاک‌سازی داده‌هایتان، به‌گونه‌ای تبدیل کنید که مدل را از داخل برنامه و در مسیری به نام `train`. مزایا و معایب دنبال‌کردن این روش چیست؟

## [آزمون پس از سخنرانی](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## مرور و مطالعهٔ خودآموز

راه‌های زیادی برای ساخت یک برنامهٔ وب جهت استفاده از مدل‌های ML وجود دارد. فهرستی از روش‌هایی تهیه کنید که با استفاده از JavaScript یا Python می‌توانید یک برنامهٔ وب برای بهره‌گیری از یادگیری ماشین بسازید. معماری را در نظر بگیرید: آیا مدل باید در برنامه بماند یا در فضای ابری قرار گیرد؟ اگر حالت دوم را انتخاب می‌کنید، چگونه به آن دسترسی پیدا خواهید کرد؟ یک مدل معماری برای راهکار وب یادگیری ماشین کاربردی ترسیم کنید.

## تکلیف

[یک مدل متفاوت را امتحان کنید](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->