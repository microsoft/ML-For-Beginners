# مشین لرننگ ماڈل استعمال کرنے کے لیے ویب ایپ بنائیں

اس سبق میں، آپ ایک ایسی ڈیٹا سیٹ پر مشین لرننگ ماڈل تربیت دیں گے جو اس دنیا سے باہر کی ہے: _گزشتہ صدی میں دیکھے گئے یو ایف اوز_, جس کا ڈیٹا NUFORC کے ڈیٹا بیس سے لیا گیا ہے۔

آپ سیکھیں گے:

- تربیت یافتہ ماڈل کو 'pickle' کرنے کا طریقہ
- Flask ایپ میں اس ماڈل کو استعمال کرنے کا طریقہ

ہم ڈیٹا صاف کرنے اور اپنا ماڈل تربیت دینے کے لیے نوٹ بکس کا استعمال جاری رکھیں گے، لیکن آپ اس عمل کو ایک قدم آگے بڑھا کر ماڈل کو 'حقیقی دنیا میں'، یعنی ویب ایپ میں استعمال کرنے کا جائزہ لے سکتے ہیں۔

ایسا کرنے کے لیے، آپ کو Flask استعمال کرتے ہوئے ایک ویب ایپ بنانی ہوگی۔

## [سبق سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ایپ بنانا

مشین لرننگ ماڈلز استعمال کرنے والی ویب ایپس بنانے کے کئی طریقے ہیں۔ آپ کا ویب آرکیٹیکچر اس بات پر اثر انداز ہو سکتا ہے کہ آپ کے ماڈل کو کیسے تربیت دی جائے۔ تصور کریں کہ آپ ایک ایسے کاروبار میں کام کر رہے ہیں جہاں ڈیٹا سائنس گروپ نے ایک ماڈل تربیت دیا ہے جسے وہ چاہتے ہیں کہ آپ کسی ایپ میں استعمال کریں۔

### غور طلب باتیں

آپ کو بہت سے سوالات پوچھنے چاہییں:

- **کیا یہ ویب ایپ ہے یا موبائل ایپ?** اگر آپ موبائل ایپ بنا رہے ہیں یا IoT کے تناظر میں ماڈل استعمال کرنا چاہتے ہیں، تو آپ استعمال کر سکتے ہیں [TensorFlow Lite](https://www.tensorflow.org/lite/) اور ماڈل کو Android یا iOS ایپ میں استعمال کر سکتے ہیں۔
- **ماڈل کہاں موجود ہوگا?** کلاؤڈ میں یا مقامی طور پر؟
- **آف لائن معاونت.** کیا ایپ کو آف لائن کام کرنا ہوگا؟
- **ماڈل کی تربیت کے لیے کون سی ٹیکنالوجی استعمال کی گئی?** منتخب کردہ ٹیکنالوجی اس بات پر اثر انداز ہو سکتی ہے کہ آپ کو کون سے ٹولز استعمال کرنے ہوں گے۔
    - **TensorFlow استعمال کرنا.** مثال کے طور پر، اگر آپ TensorFlow استعمال کرتے ہوئے ماڈل تربیت دے رہے ہیں، تو اس کا ایکو سسٹم TensorFlow ماڈل کو ویب ایپ میں استعمال کے لیے تبدیل کرنے کی سہولت دیتا ہے، جس کے لیے [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch استعمال کرنا.** اگر آپ کسی ایسی لائبریری کے ذریعے ماڈل بنا رہے ہیں جیسے [PyTorch](https://pytorch.org/)، تو آپ اسے اس فارمیٹ میں برآمد کر سکتے ہیں [ONNX](https://onnx.ai/) (اوپن نیورل نیٹ ورک ایکسچینج) تاکہ اسے ایسی JavaScript ویب ایپس میں استعمال کیا جا سکے جو [Onnx Runtime](https://www.onnxruntime.ai/)استعمال کر سکتی ہیں۔ اس اختیار کا جائزہ آئندہ سبق میں Scikit-learn سے تربیت یافتہ ماڈل کے لیے لیا جائے گا۔
    - **Lobe.ai یا Azure Custom Vision استعمال کرنا.** اگر آپ کوئی ML SaaS (سافٹ ویئر بطور سروس) سسٹم استعمال کر رہے ہیں، جیسے [Lobe.ai](https://lobe.ai/) یا [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) ماڈل کی تربیت کے لیے، تو اس قسم کا سافٹ ویئر کئی پلیٹ فارمز کے لیے ماڈل برآمد کرنے کے طریقے فراہم کرتا ہے، جن میں ایک مخصوص API بنانا بھی شامل ہے جس سے آپ کی آن لائن ایپلیکیشن کلاؤڈ میں درخواست کر سکتی ہے۔

آپ کے پاس ایک مکمل Flask ویب ایپ بنانے کا موقع بھی ہے جو ویب براؤزر میں خود ماڈل کو تربیت دے سکے۔ یہ JavaScript کے ماحول میں TensorFlow.js استعمال کرتے ہوئے بھی کیا جا سکتا ہے۔

ہمارے مقصد کے لیے، چونکہ ہم Python پر مبنی نوٹ بکس استعمال کر رہے ہیں، آئیے ان اقدامات کا جائزہ لیتے ہیں جن کے ذریعے آپ نوٹ بک سے تربیت یافتہ ماڈل برآمد کرکے ایسے فارمیٹ میں محفوظ کر سکتے ہیں جسے Python سے بنی ویب ایپ پڑھ سکے۔

## ٹولز

اس کام کے لیے آپ کو دو ٹولز درکار ہیں: Flask اور Pickle، جو دونوں Python پر چلتے ہیں۔

✅ کیا ہے [Flask](https://palletsprojects.com/p/flask/)؟ اس کے تخلیق کاروں نے اسے 'مائیکرو فریم ورک' قرار دیا ہے۔ Flask، Python اور ایک ٹیمپلیٹنگ انجن استعمال کرتے ہوئے ویب صفحات بنانے کے لیے ویب فریم ورکس کی بنیادی خصوصیات فراہم کرتا ہے۔ دیکھیں [یہ Learn ماڈیول](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) تاکہ Flask کے ساتھ ایپ بنانے کی مشق کریں۔

✅ کیا ہے [Pickle](https://docs.python.org/3/library/pickle.html)؟ Pickle 🥒 ایک Python ماڈیول ہے جو Python آبجیکٹ کی ساخت کو سیریلائز اور ڈی سیریلائز کرتا ہے۔ جب آپ کسی ماڈل کو 'pickle' کرتے ہیں، تو ویب پر استعمال کے لیے اس کی ساخت کو سیریلائز یا چپٹا کرتے ہیں۔ احتیاط کریں: pickle بذاتِ خود محفوظ نہیں ہے، اس لیے اگر کسی فائل کو 'un-pickle' کرنے کا کہا جائے تو ہوشیار رہیں۔ pickle کی گئی فائل کا لاحقہ `.pkl`.

## مشق - اپنا ڈیٹا صاف کریں

اس سبق میں آپ 80,000 یو ایف او مشاہدات کا ڈیٹا استعمال کریں گے، جو جمع کیا گیا ہے [NUFORC](https://nuforc.org) (نیشنل یو ایف او رپورٹنگ سینٹر)سے۔ اس ڈیٹا میں یو ایف او مشاہدات کی کچھ دلچسپ تفصیلات ہیں، مثلاً:

- **تفصیل کی طویل مثال.** «ایک شخص روشنی کی ایک کرن سے نکلتا ہے جو رات کے وقت گھاس کے میدان پر چمک رہی ہوتی ہے، اور وہ ٹیکساس انسٹرومنٹس کی پارکنگ کی طرف دوڑتا ہے۔»
- **تفصیل کی مختصر مثال.** «روشنیوں نے ہمارا پیچھا کیا۔»

یہ [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) اسپریڈشیٹ ان کالموں پر مشتمل ہے جو `city`, `state` اور `country` مشاہدے کے مقام، شے کے `shape` اور اس کے `latitude` اور `longitude`.

خالی [نوٹ بک](notebook.ipynb) میں شامل ہیں، جو اس سبق کے ساتھ فراہم کی گئی ہے:

1. درآمد کریں `pandas`, `matplotlib`، اور `numpy` جیسا کہ آپ نے پچھلے اسباق میں کیا تھا، پھر ufos اسپریڈشیٹ درآمد کریں۔ آپ نمونہ ڈیٹا سیٹ دیکھ سکتے ہیں:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos ڈیٹا کو نئے عنوانات کے ساتھ ایک چھوٹے ڈیٹا فریم میں تبدیل کریں۔ اس میں موجود منفرد اقدار دیکھیں `Country` فیلڈ۔

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. اب آپ تمام خالی اقدار کو حذف کرکے اور صرف 1 سے 60 سیکنڈ کے درمیان کے مشاہدات درآمد کرکے، اس ڈیٹا کی مقدار کم کر سکتے ہیں جس پر ہمیں کام کرنا ہے:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn کی `LabelEncoder` لائبریری درآمد کریں تاکہ ممالک کے متنی ناموں کو اعداد میں تبدیل کیا جا سکے:

    ✅ LabelEncoder ڈیٹا کو حروفِ تہجی کی ترتیب سے کوڈ کرتا ہے

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    آپ کا ڈیٹا کچھ اس طرح دکھائی دینا چاہیے:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## مشق - اپنا ماڈل بنائیں

اب آپ ڈیٹا کو تربیتی اور آزمائشی گروپس میں تقسیم کرکے ماڈل کی تربیت کے لیے تیار ہو سکتے ہیں۔

1. تربیت کے لیے تین خصوصیات کو اپنا X ویکٹر منتخب کریں، اور y ویکٹر ہوگا `Country`۔ آپ یہ صلاحیت چاہتے ہیں کہ `Seconds`, `Latitude` اور `Longitude` داخل کرکے ملک کا شناختی نمبر حاصل کر سکیں۔

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. لاجسٹک ریگریشن استعمال کرتے ہوئے اپنے ماڈل کو تربیت دیں:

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

درستگی بری نہیں ہے **(تقریباً 95 فیصد)**, ، جو حیران کن نہیں، کیونکہ `Country` اور `Latitude/Longitude` ایک دوسرے سے مربوط ہیں۔

آپ کا بنایا ہوا ماڈل کوئی انقلابی چیز نہیں ہے، کیونکہ آپ کو `Country` ملک `Latitude` اس کے `Longitude`اور

## مشق - اپنے ماڈل کو 'pickle' کریں

اب وقت آگیا ہے کہ آپ اپنے ماڈل کو _pickle_ کریں! آپ یہ کام کوڈ کی چند سطروں میں کر سکتے ہیں۔ جب اسے _pickle_, کر لیا جائے، تو اپنے pickle کیے ہوئے ماڈل کو لوڈ کریں اور اسے ایک نمونہ ڈیٹا ارے کے مقابلے میں آزمائیں، جس میں سیکنڈ، عرض بلد اور طول بلد کی قدریں ہوں،

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

ماڈل واپس کرتا ہے **'3'**, جو UK کا ملکی کوڈ ہے۔ حیرت انگیز! 👽

صرف وہی pickle فائل لوڈ کریں جو آپ نے خود بنائی ہو یا کسی قابلِ اعتماد ذریعے سے حاصل کی ہو: pickle فائل لوڈ کرنے سے Python کوڈ چل سکتا ہے۔ ماڈل کو اسی Python ماحول میں تربیت دے کر محفوظ کریں جس میں آپ Flask استعمال کرتے ہیں، تاکہ لائبریری کے ورژنز ایک جیسے ہوں۔

> **اسے مقامی تعلیمی ڈیمو تک محدود رکھیں.** ایپ سیٹ کرتی ہے `debug=False`، لیکن Flask کا بلٹ اِن ڈیولپمنٹ سرور اب بھی صرف مقامی مشق کے لیے ہے، پروڈکشن کے لیے نہیں۔ اسے عوامی سروس کے طور پر دستیاب نہ کریں؛ تعیناتی کے لیے ان ہدایات پر عمل کریں [Flask کی پروڈکشن سے متعلق رہنمائی](https://flask.palletsprojects.com/en/stable/deploying/).

## مشق - Flask ایپ بنائیں

اب آپ اپنے ماڈل کو کال کرنے اور اسی طرح کے نتائج واپس کرنے کے لیے Flask ایپ بنا سکتے ہیں، لیکن اس بار انداز زیادہ خوش نما ہوگا۔

1. ایک فولڈر بنا کر شروع کریں جس کا نام ہو **web-app** کے ساتھ، اور _notebook.ipynb_ فائل کے قریب، جہاں آپ کی _ufo-model.pkl_ فائل موجود ہے۔

1. اس فولڈر میں مزید تین فولڈر بنائیں: **static**, جس کے اندر ایک فولڈر ہو **css** ، اور اس کے اندر **templates**. اب آپ کے پاس درج ذیل فائلیں اور ڈائریکٹریز ہونی چاہییں:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ مکمل ایپ دیکھنے کے لیے حل والے فولڈر کا حوالہ لیں

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. سب سے پہلے جو فائل آپ _web-app_ فولڈر میں بنائیں گے، وہ ہے **requirements.txt** فائل۔ بالکل _package.json_ کی طرح، جو JavaScript ایپ میں ہوتا ہے، یہ فائل ایپ کے لیے درکار انحصارات کی فہرست دیتی ہے۔ **requirements.txt** میں یہ سطریں شامل کریں:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. اب اس فائل کو چلانے کے لیے _web-app_:

    ```bash
    cd web-app
    ```

1. پر جا کر اپنے ٹرمینل میں ٹائپ کریں `pip install`، تاکہ درج ذیل لائبریریاں انسٹال ہو جائیں _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. اب آپ ایپ مکمل کرنے کے لیے مزید تین فائلیں بنانے کو تیار ہیں:

    1. بنائیں **app.py** روٹ میں۔
    2. بنائیں **index.html** میں _templates_ ڈائریکٹری۔
    3. بنائیں **styles.css** میں _static/css_ ڈائریکٹری۔

1. چند اسٹائلز کے ساتھ _styles.css_ فائل تیار کریں:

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

1. اگلا، _index.html_ فائل تیار کریں:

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

    اس فائل میں ٹیمپلیٹنگ کا جائزہ لیں۔ متغیرات کے گرد موجود 'مچھروں جیسی' علامتوں کی نحو پر غور کریں، مثلاً پیش گوئی کے متن کے لیے، جو ایپ فراہم کرے گی: `{{}}`۔ ایک فارم بھی ہے جو پیش گوئی کو `/predict` روٹ پر بھیجتا ہے۔

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. میں `app.py` یہ شامل کریں:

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

    > 💡 مشورہ: اس مثال کے لیے ڈیبگ موڈ بند رکھیں۔ Flask کا بلٹ اِن سرور مقامی سیکھنے کے لیے ہے، پروڈکشن ہوسٹنگ کے لیے نہیں۔

اگر آپ چلاتے ہیں `python app.py` یا `python3 app.py` ، تو آپ کا ویب سرور مقامی طور پر شروع ہو جائے گا، اور آپ یہ جاننے کے لیے ایک مختصر فارم پُر کر سکتے ہیں کہ یو ایف اوز کہاں دیکھے گئے ہیں!

ایسا کرنے سے پہلے، ان حصوں کا جائزہ لیں `app.py`:

1. سب سے پہلے، انحصارات لوڈ ہوتے ہیں اور ایپ شروع ہوتی ہے۔
1. پھر، ماڈل درآمد کیا جاتا ہے۔
1. اس کے بعد، ہوم روٹ پر index.html رینڈر کیا جاتا ہے۔

روٹ پر `/predict` ، فارم جمع کرانے پر کئی چیزیں ہوتی ہیں:

1. ایپ تصدیق کرتی ہے کہ فارم میں ہر نامزد فیلڈ کے لیے بالکل ایک قدر موجود ہے۔ سیکنڈ کی قدر 1 اور 60 کے درمیان ہونی چاہیے، جو تربیتی ڈیٹا سے مطابقت رکھتی ہے؛ عرض بلد -90 سے 90 ڈگری کے درمیان، اور طول بلد -180 سے 180 ڈگری کے درمیان ہونا چاہیے۔ اعشاری قدریں قبول کی جاتی ہیں۔ غائب، اضافی، دہرائی گئی، غیر عددی، غیر محدود یا مقررہ حد سے باہر کی قدروں کی صورت میں وضاحت کے ساتھ فارم واپس کیا جاتا ہے اور HTTP اسٹیٹس `400` (bad request).
1. درست قدروں کو تربیتی ڈیٹا کے جیسے کالم ناموں اور ترتیب کے ساتھ ایک قطار والے DataFrame میں رکھا جاتا ہے: `Seconds`, `Latitude`, `Longitude`۔ جمع کرائے گئے فارم میں فیلڈز کی ترتیب خصوصیات کے معنی نہیں بدلتی۔
2. وہ ممالک جنہیں ہم دکھانا چاہتے ہیں، ان کے پیش گوئی کردہ ملکی کوڈ کو قابلِ مطالعہ متن میں بدل کر دوبارہ رینڈر کیا جاتا ہے، اور یہ قدر index.html کو واپس بھیجی جاتی ہے تاکہ اسے ٹیمپلیٹ میں رینڈر کیا جا سکے۔

Flask اور pickle کیے ہوئے ماڈل کے ساتھ ماڈل کو اس طرح استعمال کرنا نسبتاً آسان ہے۔ سب سے مشکل بات یہ سمجھنا ہے کہ پیش گوئی حاصل کرنے کے لیے ماڈل کو بھیجے جانے والے ڈیٹا کی ساخت کیا ہونی چاہیے۔ یہ سب اس بات پر منحصر ہے کہ ماڈل کو کیسے تربیت دی گئی تھی۔ پیش گوئی حاصل کرنے کے لیے اس ماڈل میں تین ڈیٹا پوائنٹس داخل کرنے ہوتے ہیں۔

مکمل مثال کی جانچ کے لیے، چلائیں `python -m unittest discover -s solution/web-app -p test_app.py -v` اس سبق کی ڈائریکٹری سے۔ یہ ٹیسٹ حل والی نوٹ بک کے Python سیلز کو ایک عارضی نقل میں چلاتے ہیں، اپنا ماڈل بناتے ہیں، اور درست پیش گوئیوں، فیلڈز کی ترتیب، غلط ان پٹس، ماڈل کے مقام اور ڈیبگ سیٹنگ کو جانچتے ہیں۔ یہ آپ کے ماڈل یا نوٹ بک کو اوور رائٹ نہیں کرتے۔

پیشہ ورانہ ماحول میں، آپ دیکھ سکتے ہیں کہ ماڈل کی تربیت کرنے والوں اور اسے ویب یا موبائل ایپ میں استعمال کرنے والوں کے درمیان اچھا رابطہ کتنا ضروری ہے۔ ہمارے معاملے میں یہ صرف ایک ہی شخص ہے، آپ!

---

## 🚀 چیلنج

نوٹ بک میں کام کرنے اور ماڈل کو Flask ایپ میں درآمد کرنے کے بجائے، آپ ماڈل کو براہِ راست Flask ایپ کے اندر تربیت دے سکتے ہیں! نوٹ بک میں اپنے Python کوڈ کو تبدیل کرنے کی کوشش کریں، شاید اپنا ڈیٹا صاف کرنے کے بعد، تاکہ ایپ کے اندر ایک ایسے روٹ پر ماڈل کو تربیت دی جا سکے جس کا نام `train`. اس طریقے کو اپنانے کے کیا فوائد اور نقصانات ہیں؟

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## جائزہ اور خود مطالعہ

ML ماڈلز استعمال کرنے کے لیے ویب ایپ بنانے کے کئی طریقے ہیں۔ ان طریقوں کی فہرست بنائیں جن سے آپ مشین لرننگ سے فائدہ اٹھانے والی ویب ایپ بنانے کے لیے JavaScript یا Python استعمال کر سکتے ہیں۔ آرکیٹیکچر پر غور کریں: کیا ماڈل ایپ میں ہی رہنا چاہیے یا کلاؤڈ میں؟ اگر کلاؤڈ میں ہو، تو آپ اس تک کیسے رسائی حاصل کریں گے؟ اپلائیڈ ML ویب حل کے لیے ایک آرکیٹیکچرل ماڈل بنائیں۔

## اسائنمنٹ

[کوئی مختلف ماڈل آزمائیں](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->