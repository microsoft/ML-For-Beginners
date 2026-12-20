# একটি ML মডেল ব্যবহার করে ওয়েব অ্যাপ তৈরি করুন

এই পাঠে, আপনি এমন একটি ডেটাসেটে ML মডেল প্রশিক্ষণ দেবেন যা এই পৃথিবীর বাইরের: _গত শতাব্দীর UFO দেখার ঘটনা_, যার তথ্য NUFORC-এর ডেটাবেস থেকে নেওয়া হয়েছে।

আপনি শিখবেন:

- প্রশিক্ষিত মডেলকে কীভাবে 'pickle' করতে হয়
- Flask অ্যাপে সেই মডেল কীভাবে ব্যবহার করতে হয়

ডেটা পরিষ্কার করতে এবং আমাদের মডেল প্রশিক্ষণ দিতে আমরা নোটবুক ব্যবহার চালিয়ে যাব। তবে ‘বাস্তব জগতে’—অর্থাৎ একটি ওয়েব অ্যাপে—মডেল ব্যবহার করে প্রক্রিয়াটিকে আরও এক ধাপ এগিয়ে নিতে পারেন।

এটি করতে, আপনাকে Flask ব্যবহার করে একটি ওয়েব অ্যাপ তৈরি করতে হবে।

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## একটি অ্যাপ তৈরি করা

মেশিন লার্নিং মডেল ব্যবহার করার জন্য ওয়েব অ্যাপ তৈরির বেশ কয়েকটি উপায় রয়েছে। আপনার ওয়েব আর্কিটেকচার মডেলটি কীভাবে প্রশিক্ষণ দেওয়া হবে, তাতে প্রভাব ফেলতে পারে। কল্পনা করুন, আপনি এমন একটি প্রতিষ্ঠানে কাজ করছেন যেখানে ডেটা সায়েন্স দল একটি মডেল প্রশিক্ষণ দিয়েছে, যেটি তারা চায় আপনি একটি অ্যাপে ব্যবহার করুন।

### যেসব বিষয় বিবেচনা করতে হবে

আপনাকে অনেক প্রশ্ন করতে হবে:

- **এটি কি ওয়েব অ্যাপ, নাকি মোবাইল অ্যাপ?** আপনি যদি মোবাইল অ্যাপ তৈরি করেন বা IoT প্রসঙ্গে মডেলটি ব্যবহার করতে চান, তাহলে ব্যবহার করতে পারেন [TensorFlow Lite](https://www.tensorflow.org/lite/) এবং Android বা iOS অ্যাপে মডেলটি ব্যবহার করতে পারেন।
- **মডেলটি কোথায় থাকবে?** ক্লাউডে, নাকি স্থানীয়ভাবে?
- **অফলাইনে ব্যবহারের সুবিধা.** অ্যাপটি কি অফলাইনে কাজ করতে হবে?
- **মডেলটি প্রশিক্ষণ দিতে কোন প্রযুক্তি ব্যবহার করা হয়েছে?** নির্বাচিত প্রযুক্তি আপনার ব্যবহারযোগ্য টুলিংকে প্রভাবিত করতে পারে।
    - **TensorFlow ব্যবহার.** উদাহরণস্বরূপ, আপনি যদি TensorFlow ব্যবহার করে মডেল প্রশিক্ষণ দেন, তাহলে সেই ইকোসিস্টেমে একটি TensorFlow মডেলকে ওয়েব অ্যাপে ব্যবহারের জন্য রূপান্তর করার সুবিধা রয়েছে, যার জন্য ব্যবহার করা যায় [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch ব্যবহার.** আপনি যদি এমন কোনো লাইব্রেরি ব্যবহার করে মডেল তৈরি করেন, যেমন [PyTorch](https://pytorch.org/), তাহলে সেটি রপ্তানি করার সুযোগ আছে [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ফরম্যাটে, যাতে এটি JavaScript ওয়েব অ্যাপে ব্যবহার করা যায়, যেগুলো ব্যবহার করতে পারে [Onnx Runtime](https://www.onnxruntime.ai/)। Scikit-learn দিয়ে প্রশিক্ষিত মডেলের ক্ষেত্রে এই বিকল্পটি ভবিষ্যতের একটি পাঠে আলোচনা করা হবে।
    - **Lobe.ai বা Azure Custom Vision ব্যবহার.** আপনি যদি কোনো ML SaaS (Software as a Service) সিস্টেম ব্যবহার করেন, যেমন [Lobe.ai](https://lobe.ai/) অথবা [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) দিয়ে মডেল প্রশিক্ষণ দিতে, তাহলে এই ধরনের সফটওয়্যারে মডেলকে অনেক প্ল্যাটফর্মের জন্য রপ্তানি করার উপায় রয়েছে; এর মধ্যে এমন একটি কাস্টম API তৈরি করাও রয়েছে, যেটিকে আপনার অনলাইন অ্যাপ্লিকেশন ক্লাউডে অনুরোধ পাঠিয়ে ব্যবহার করতে পারে।

আপনি চাইলে এমন একটি সম্পূর্ণ Flask ওয়েব অ্যাপও তৈরি করতে পারেন, যা নিজেই ওয়েব ব্রাউজারে মডেলটি প্রশিক্ষণ দিতে সক্ষম। JavaScript প্রসঙ্গে TensorFlow.js ব্যবহার করেও এটি করা যায়।

আমাদের ক্ষেত্রে, যেহেতু আমরা Python-ভিত্তিক নোটবুক নিয়ে কাজ করছি, তাই প্রশিক্ষিত মডেলকে এমন ফরম্যাটে রপ্তানি করার ধাপগুলো দেখে নেওয়া যাক, যা Python দিয়ে তৈরি ওয়েব অ্যাপ পড়তে পারে।

## টুল

এই কাজের জন্য আপনার দুটি টুল লাগবে: Flask এবং Pickle—দুটিই Python-এ চলে।

✅ কী [Flask](https://palletsprojects.com/p/flask/)? এর নির্মাতারা Flask-কে ‘মাইক্রো-ফ্রেমওয়ার্ক’ হিসেবে সংজ্ঞায়িত করেছেন। ওয়েব পেজ তৈরির জন্য Flask Python এবং একটি টেমপ্লেটিং ইঞ্জিন ব্যবহার করে ওয়েব ফ্রেমওয়ার্কের মৌলিক সুবিধাগুলো দেয়। দেখে নিন [এই Learn মডিউলটি](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) Flask দিয়ে তৈরি করার অনুশীলন করতে।

✅ কী [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 হলো একটি Python মডিউল, যা Python অবজেক্টের গঠনকে সিরিয়ালাইজ ও ডি-সিরিয়ালাইজ করে। কোনো মডেলকে 'pickle' করলে, ওয়েবে ব্যবহারের জন্য তার গঠনকে সিরিয়ালাইজ বা ফ্ল্যাট করা হয়। সতর্ক থাকুন: pickle স্বভাবতই নিরাপদ নয়, তাই কোনো ফাইলকে 'un-pickle' করতে বলা হলে সাবধান থাকুন। pickled ফাইলের প্রত্যয় হলো `.pkl`.

## অনুশীলন - আপনার ডেটা পরিষ্কার করুন

এই পাঠে আপনি 80,000টি UFO দেখার ঘটনার ডেটা ব্যবহার করবেন, যা সংগ্রহ করেছে [NUFORC](https://nuforc.org) (The National UFO Reporting Center)। এই ডেটায় UFO দেখার কিছু আকর্ষণীয় বর্ণনা রয়েছে, যেমন:

- **দীর্ঘ বর্ণনার উদাহরণ.** "রাতে ঘাসে ঢাকা মাঠে আলোর একটি রশ্মি থেকে এক ব্যক্তি বেরিয়ে আসে, তারপর সে দৌড়ে Texas Instruments-এর পার্কিং লটের দিকে যায়"।
- **সংক্ষিপ্ত বর্ণনার উদাহরণ.** "আলো আমাদের তাড়া করেছিল"।

এই [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) স্প্রেডশিটে কলাম রয়েছে, যেখানে আছে `city`, `state` এবং `country` দেখার ঘটনাটি কোথায় ঘটেছে, বস্তুটির `shape` এবং তার `latitude` এবং `longitude`.

ফাঁকা [নোটবুকে](notebook.ipynb) যা এই পাঠে অন্তর্ভুক্ত রয়েছে:

1. import `pandas`, `matplotlib`, এবং `numpy` আগের পাঠগুলোতে যেভাবে করেছিলেন, সেভাবে UFO স্প্রেডশিটটি ইমপোর্ট করুন। একটি নমুনা ডেটাসেট দেখে নিতে পারেন:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. UFO-র ডেটাকে নতুন শিরোনামসহ একটি ছোট ডেটাফ্রেমে রূপান্তর করুন। এর `Country` ক্ষেত্রের অনন্য মানগুলো দেখুন।

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. এখন, যেসব মান অনুপস্থিত, সেগুলো বাদ দিয়ে এবং কেবল 1-60 সেকেন্ডের মধ্যে স্থায়ী হওয়া দেখার ঘটনাগুলো ইমপোর্ট করে প্রক্রিয়াকরণের ডেটার পরিমাণ কমাতে পারেন:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn-এর `LabelEncoder` লাইব্রেরিটি ইমপোর্ট করে দেশের টেক্সট মানগুলোকে সংখ্যায় রূপান্তর করুন:

    ✅ LabelEncoder ডেটাকে বর্ণানুক্রমে এনকোড করে

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    আপনার ডেটা দেখতে এমন হওয়া উচিত:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## অনুশীলন - আপনার মডেল তৈরি করুন

এখন, ডেটাকে প্রশিক্ষণ ও পরীক্ষার দলে ভাগ করে মডেল প্রশিক্ষণ দেওয়ার প্রস্তুতি নিতে পারেন।

1. প্রশিক্ষণের জন্য তিনটি বৈশিষ্ট্য বেছে নিয়ে সেগুলোকে আপনার X ভেক্টর হিসেবে নির্ধারণ করুন, আর y ভেক্টর হবে `Country`। আপনি যেন ইনপুট দিতে পারেন `Seconds`, `Latitude` এবং `Longitude` এবং একটি দেশের ID ফেরত পেতে পারেন।

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. লজিস্টিক রিগ্রেশন ব্যবহার করে আপনার মডেল প্রশিক্ষণ দিন:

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

নির্ভুলতা মন্দ নয় **(প্রায় 95%)**, যা আশ্চর্যজনক নয়, কারণ `Country` এবং `Latitude/Longitude` একে অপরের সঙ্গে সম্পর্কিত।

আপনার তৈরি মডেলটি খুব বৈপ্লবিক নয়, কারণ আপনি একটি `Country` এর `Latitude` এবং `Longitude`থেকে তা অনুমান করতে পারবেন। তবে নিজে পরিষ্কার করা কাঁচা ডেটা থেকে মডেল প্রশিক্ষণ দিয়ে, সেটি রপ্তানি করে ওয়েব অ্যাপে ব্যবহার করার এটি একটি ভালো অনুশীলন।

## অনুশীলন - আপনার মডেলকে 'pickle' করুন

এখন সময় হয়েছে আপনার মডেলকে _pickle_ করার! কয়েক লাইনের কোডেই তা করতে পারবেন। একবার এটি _pickled_, হয়ে গেলে, pickled মডেলটি লোড করুন এবং সেকেন্ড, অক্ষাংশ ও দ্রাঘিমাংশের মানসহ একটি নমুনা ডেটা অ্যারের বিপরীতে পরীক্ষা করুন,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

মডেলটি ফেরত দেয় **'3'**, যা UK-এর দেশের কোড। দারুণ!! 👽

শুধু নিজের তৈরি করা বা বিশ্বস্ত উৎস থেকে পাওয়া pickle ফাইলই লোড করুন: pickle লোড করলে Python কোড চলতে পারে। Flask-এর জন্য যে Python পরিবেশ ব্যবহার করছেন, সেই একই পরিবেশে মডেলটি প্রশিক্ষণ ও সংরক্ষণ করুন, যাতে লাইব্রেরির সংস্করণগুলো মিলে যায়।

> **এটিকে স্থানীয়ভাবে শেখার ডেমো হিসেবেই রাখুন.** অ্যাপটি সেট করে `debug=False`, কিন্তু Flask-এর বিল্ট-ইন ডেভেলপমেন্ট সার্ভার এখনো স্থানীয়ভাবে অনুশীলনের জন্য, প্রোডাকশনের জন্য নয়। এটিকে জনসাধারণের জন্য উন্মুক্ত কোনো পরিষেবা হিসেবে প্রকাশ করবেন না; ডেপ্লয় করার জন্য অনুসরণ করুন [Flask-এর প্রোডাকশন নির্দেশিকা](https://flask.palletsprojects.com/en/stable/deploying/).

## অনুশীলন - একটি Flask অ্যাপ তৈরি করুন

এখন আপনি একটি Flask অ্যাপ তৈরি করতে পারেন, যা আপনার মডেলকে কল করে একই ধরনের ফলাফল দেবে, তবে আরও আকর্ষণীয়ভাবে।

1. প্রথমে একটি ফোল্ডার তৈরি করুন, যার নাম **web-app** এর পাশে _notebook.ipynb_ ফাইলটি, যেখানে আপনার _ufo-model.pkl_ ফাইলটি রয়েছে।

1. সেই ফোল্ডারের মধ্যে আরও তিনটি ফোল্ডার তৈরি করুন: **static**, এর ভেতরে একটি **css** ফোল্ডার, এবং **templates**. এখন আপনার কাছে নিচের ফাইল ও ডিরেক্টরিগুলো থাকা উচিত:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ সম্পূর্ণ অ্যাপটি কেমন হবে দেখতে solution ফোল্ডারটি দেখুন

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. প্রথম যে ফাইলটি তৈরি করবেন, সেটি _web-app_ ফোল্ডারের মধ্যে **requirements.txt** ফাইল। একটি JavaScript অ্যাপের _package.json_ ফাইলের মতোই, এই ফাইলে অ্যাপটির প্রয়োজনীয় নির্ভরতাগুলোর তালিকা থাকে। **requirements.txt** ফাইলে এই লাইনগুলো যোগ করুন:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. এখন, এই ফাইলটি চালাতে _web-app_:

    ```bash
    cd web-app
    ```

1. ডিরেক্টরিতে যান `pip install`টাইপ করুন, যাতে _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. ফাইলে তালিকাভুক্ত লাইব্রেরিগুলো ইনস্টল হয়।

    1. এখন, অ্যাপটি সম্পূর্ণ করতে আরও তিনটি ফাইল তৈরি করার জন্য আপনি প্রস্তুত: **তৈরি করুন** app.py
    2. রুটে। **তৈরি করুন** index.html _ফাইলে_ templates
    3. ডিরেক্টরিতে। **তৈরি করুন** styles.css _ফাইলে/static_ css

1. ডিরেক্টরিতে। _এখন তৈরি করুন_ styles.css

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

1. ফাইলটিতে কয়েকটি স্টাইল যোগ করুন: _এরপর তৈরি করুন_ index.html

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

    ফাইলটি: `{{}}`এই ফাইলের টেমপ্লেটিংটি দেখুন। লক্ষ্য করুন, অ্যাপ থেকে সরবরাহ করা হবে এমন ভেরিয়েবলের চারপাশে ‘mustache’ সিনট্যাক্স রয়েছে, যেমন পূর্বাভাসের টেক্সট: `/predict` । এ ছাড়া একটি ফর্ম আছে, যা একটি পূর্বাভাস পাঠায়

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. রুটে। `app.py` এ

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

    > যোগ করুন:

💡 পরামর্শ: এই উদাহরণে debug mode বন্ধ রাখুন। Flask-এর বিল্ট-ইন সার্ভার স্থানীয়ভাবে শেখার জন্য, প্রোডাকশন হোস্টিংয়ের জন্য নয়। `python app.py` আপনি যদি চালান `python3 app.py` অথবা!

—আপনার ওয়েব সার্ভারটি স্থানীয়ভাবে চালু হবে, এবং আপনি একটি ছোট ফর্ম পূরণ করে UFO কোথায় দেখা গেছে, সে সম্পর্কে আপনার জ্বলন্ত প্রশ্নের উত্তর পেতে পারবেন `app.py`:

1. এটি করার আগে, এর অংশগুলো একবার দেখে নিন
1. প্রথমে, নির্ভরতাগুলো লোড হয় এবং অ্যাপটি চালু হয়।
1. তারপর, মডেলটি ইমপোর্ট করা হয়।

তারপর, হোম রুটে index.html রেন্ডার করা হয়। `/predict` ফর্ম জমা দেওয়ার সময়

1. রুটে কয়েকটি বিষয় ঘটে: `400` (অ্যাপটি যাচাই করে, ফর্মে প্রতিটি নামযুক্ত ফিল্ডের জন্য ঠিক একটি মান আছে কি না। সেকেন্ড অবশ্যই 1 থেকে 60-এর মধ্যে হতে হবে, যা প্রশিক্ষণ ডেটার সঙ্গে মেলে; অক্ষাংশ অবশ্যই -90 থেকে 90 ডিগ্রির মধ্যে এবং দ্রাঘিমাংশ -180 থেকে 180 ডিগ্রির মধ্যে হতে হবে। দশমিক মান গ্রহণ করা হয়। কোনো মান অনুপস্থিত, অতিরিক্ত, পুনরাবৃত্ত, সংখ্যাসূচক নয়, সসীম নয় বা নির্ধারিত সীমার বাইরে হলে, ব্যাখ্যাসহ ফর্মটি ফেরত দেওয়া হয় এবং HTTP স্ট্যাটাস).
1. bad request `Seconds`, `Latitude`, `Longitude`দেওয়া হয়।
2. বৈধ মানগুলোকে প্রশিক্ষণ ডেটার মতো একই কলামের নাম ও ক্রমসহ এক সারির DataFrame-এ রাখা হয়:

। ফর্মে মান জমা দেওয়ার ক্রম বৈশিষ্ট্যগুলোর অর্থ বদলে দেয় না।

যেসব দেশের নাম আমরা দেখাতে চাই, সেগুলো পূর্বাভাসে পাওয়া দেশের কোড থেকে আবার পাঠযোগ্য টেক্সটে রূপান্তর করা হয়; এরপর সেই মানটি টেমপ্লেটে রেন্ডার করার জন্য index.html-এ ফেরত পাঠানো হয়। `python -m unittest discover -s solution/web-app -p test_app.py -v` Flask ও pickled মডেল ব্যবহার করে এভাবে মডেল ব্যবহার করা তুলনামূলকভাবে সহজ। সবচেয়ে কঠিন বিষয় হলো, পূর্বাভাস পেতে মডেলে পাঠাতে হবে এমন ডেটার গঠন বোঝা। তা সম্পূর্ণ নির্ভর করে মডেলটি কীভাবে প্রশিক্ষণ দেওয়া হয়েছে তার ওপর। এই মডেলে পূর্বাভাস পেতে তিনটি ডেটা পয়েন্ট ইনপুট দিতে হয়।

সম্পূর্ণ উদাহরণটি পরীক্ষা করতে চালান!

---

## এই পাঠের ডিরেক্টরি থেকে। পরীক্ষাগুলো সমাধানের নোটবুকের Python সেলগুলো একটি অস্থায়ী কপিতে চালায়, নিজেরাই একটি মডেল তৈরি করে, এবং বৈধ পূর্বাভাস, ফিল্ডের ক্রম, অবৈধ ইনপুট, মডেলের অবস্থান ও debug সেটিং যাচাই করে। এগুলো আপনার মডেল বা নোটবুকের ওপর কোনো পরিবর্তন করে না।

নোটবুকে কাজ করে মডেলটি Flask অ্যাপে ইমপোর্ট করার পরিবর্তে, আপনি মডেলটি সরাসরি Flask অ্যাপের মধ্যেই প্রশিক্ষণ দিতে পারেন! নোটবুকে আপনার Python কোডটি রূপান্তর করে দেখুন—হয়তো আপনার ডেটা পরিষ্কার করার পর—যাতে অ্যাপের একটি রুটের ভেতর থেকেই মডেলটি প্রশিক্ষণ দেওয়া যায়, যার নাম `train`. এই পদ্ধতি অনুসরণ করার সুবিধা ও অসুবিধাগুলো কী?

## [লেকচার-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## পুনরালোচনা ও স্ব-অধ্যয়ন

ML মডেল ব্যবহার করার জন্য ওয়েব অ্যাপ তৈরির অনেক উপায় আছে। মেশিন লার্নিং কাজে লাগাতে JavaScript বা Python ব্যবহার করে ওয়েব অ্যাপ তৈরির উপায়গুলোর একটি তালিকা করুন। স্থাপত্য বিবেচনা করুন: মডেলটি কি অ্যাপের মধ্যেই থাকবে, নাকি ক্লাউডে থাকবে? ক্লাউডে থাকলে, আপনি কীভাবে সেটি ব্যবহার করবেন? অ্যাপ্লায়েড ML ওয়েব সমাধানের জন্য একটি স্থাপত্যগত মডেল এঁকে দেখান।

## অ্যাসাইনমেন্ট

[অন্য একটি মডেল চেষ্টা করুন](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->