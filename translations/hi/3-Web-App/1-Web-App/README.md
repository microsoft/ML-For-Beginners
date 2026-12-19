# ML मॉडल का उपयोग करने के लिए वेब ऐप बनाएँ

इस पाठ में, आप एक ऐसे डेटा सेट पर ML मॉडल को प्रशिक्षित करेंगे जो इस दुनिया से बाहर का है: _पिछली एक सदी में देखे गए UFO_, जिसका स्रोत NUFORC का डेटाबेस है।

आप सीखेंगे:

- प्रशिक्षित मॉडल को 'pickle' करना
- उस मॉडल का Flask ऐप में उपयोग करना

हम डेटा साफ़ करने और अपने मॉडल को प्रशिक्षित करने के लिए नोटबुक का उपयोग जारी रखेंगे, लेकिन आप इस प्रक्रिया को एक कदम आगे बढ़ाकर किसी मॉडल को 'वास्तविक दुनिया' में—कहें तो किसी वेब ऐप में—उपयोग करने की संभावना तलाश सकते हैं।

इसके लिए, आपको Flask का उपयोग करके एक वेब ऐप बनाना होगा।

## [पाठ-पूर्व क्विज़](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## ऐप बनाना

मशीन लर्निंग मॉडल का उपयोग करने वाले वेब ऐप बनाने के कई तरीके हैं। आपका वेब आर्किटेक्चर मॉडल को प्रशिक्षित करने के तरीके को प्रभावित कर सकता है। कल्पना करें कि आप ऐसे व्यवसाय में काम करते हैं जहाँ डेटा साइंस समूह ने एक मॉडल प्रशिक्षित किया है और वे चाहते हैं कि आप उसे किसी ऐप में इस्तेमाल करें।

### विचार करने योग्य बातें

आपको कई सवाल पूछने होंगे:

- **क्या यह वेब ऐप है या मोबाइल ऐप?** अगर आप मोबाइल ऐप बना रहे हैं या मॉडल को IoT संदर्भ में उपयोग करना चाहते हैं, तो आप इसका उपयोग कर सकते हैं [TensorFlow Lite](https://www.tensorflow.org/lite/) और मॉडल को Android या iOS ऐप में उपयोग कर सकते हैं।
- **मॉडल कहाँ रखा जाएगा?** क्लाउड में या स्थानीय रूप से?
- **ऑफ़लाइन सहायता.** क्या ऐप को ऑफ़लाइन काम करना होगा?
- **मॉडल को प्रशिक्षित करने के लिए किस तकनीक का उपयोग किया गया था?** चुनी गई तकनीक यह प्रभावित कर सकती है कि आपको किन टूल्स का उपयोग करना होगा।
    - **TensorFlow का उपयोग.** उदाहरण के लिए, अगर आप TensorFlow का उपयोग करके मॉडल को प्रशिक्षित करते हैं, तो उसका इकोसिस्टम TensorFlow मॉडल को वेब ऐप में उपयोग के लिए बदलने की सुविधा देता है। इसके लिए आप उपयोग कर सकते हैं [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch का उपयोग.** अगर आप किसी ऐसी लाइब्रेरी का उपयोग करके मॉडल बना रहे हैं, जैसे [PyTorch](https://pytorch.org/), तो आपके पास उसे इस फ़ॉर्मैट में निर्यात करने का विकल्प है [ONNX](https://onnx.ai/) (Open Neural Network Exchange) फ़ॉर्मैट, ताकि इसे उन JavaScript वेब ऐप्स में उपयोग किया जा सके जो इसका उपयोग कर सकते हैं [Onnx Runtime](https://www.onnxruntime.ai/). Scikit-learn से प्रशिक्षित मॉडल के लिए इस विकल्प को भविष्य के पाठ में देखा जाएगा।
    - **Lobe.ai या Azure Custom Vision का उपयोग.** अगर आप किसी ML SaaS (सॉफ़्टवेयर ऐज़ अ सर्विस) सिस्टम का उपयोग कर रहे हैं, जैसे [Lobe.ai](https://lobe.ai/) या [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) से मॉडल को प्रशिक्षित कर रहे हैं, तो इस प्रकार का सॉफ़्टवेयर कई प्लेटफ़ॉर्म के लिए मॉडल निर्यात करने के तरीके उपलब्ध कराता है। इसमें ऐसा कस्टम API बनाना भी शामिल है, जिसे आपका ऑनलाइन ऐप क्लाउड में क्वेरी कर सके।

आपके पास एक पूरा Flask वेब ऐप बनाने का विकल्प भी है, जो वेब ब्राउज़र में ही मॉडल को प्रशिक्षित कर सके। यह JavaScript संदर्भ में TensorFlow.js का उपयोग करके भी किया जा सकता है।

हमारे उद्देश्य के लिए, चूँकि हम Python-आधारित नोटबुक के साथ काम कर रहे हैं, आइए उन चरणों को देखें जिनकी मदद से आप ऐसी नोटबुक से प्रशिक्षित मॉडल को Python में बने वेब ऐप द्वारा पढ़े जा सकने वाले फ़ॉर्मैट में निर्यात कर सकते हैं।

## टूल

इस काम के लिए आपको दो टूल चाहिए: Flask और Pickle, जो दोनों Python पर चलते हैं।

✅ क्या है [Flask](https://palletsprojects.com/p/flask/)? इसके निर्माताओं द्वारा 'माइक्रो-फ़्रेमवर्क' कहा जाने वाला Flask, वेब पेज बनाने के लिए Python और टेम्प्लेटिंग इंजन का उपयोग करते हुए वेब फ़्रेमवर्क की बुनियादी सुविधाएँ देता है। देखें [यह Learn मॉड्यूल](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) और Flask के साथ ऐप बनाना सीखें।

✅ क्या है [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 एक Python मॉड्यूल है जो Python ऑब्जेक्ट संरचना को क्रमबद्ध और पुनः अस क्रमबद्ध करता है। जब आप किसी मॉडल को 'pickle' करते हैं, तो वेब पर उपयोग के लिए उसकी संरचना को क्रमबद्ध या समतल करते हैं। सावधान रहें: pickle अपने आप में सुरक्षित नहीं है, इसलिए किसी फ़ाइल को 'un-pickle' करने का संकेत मिलने पर सावधानी बरतें। Pickle की गई फ़ाइल का प्रत्यय होता है `.pkl`.

## अभ्यास - अपना डेटा साफ़ करें

इस पाठ में आप 80,000 UFO देखे जाने की घटनाओं का डेटा उपयोग करेंगे, जिसे एकत्र किया गया है [NUFORC](https://nuforc.org) (The National UFO Reporting Center)से। इस डेटा में UFO देखे जाने के कुछ दिलचस्प विवरण हैं, उदाहरण के लिए:

- **विवरण का लंबा उदाहरण.** "रात में घास के मैदान पर पड़ती प्रकाश की किरण से एक आदमी निकलता है और Texas Instruments की पार्किंग की ओर दौड़ता है"।
- **विवरण का छोटा उदाहरण.** "रोशनियाँ हमारा पीछा कर रही थीं"।

यह [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) स्प्रेडशीट में इनसे संबंधित कॉलम शामिल हैं `city`, `state` और `country` देखे जाने की जगह, वस्तु की `shape` और उसकी `latitude` और `longitude`.

खाली [नोटबुक](notebook.ipynb) इस पाठ में शामिल:

1. इंपोर्ट करें `pandas`, `matplotlib`, और `numpy` जैसा आपने पिछले पाठों में किया था, और ufos स्प्रेडशीट इंपोर्ट करें। आप एक नमूना डेटा सेट देख सकते हैं:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos डेटा को नए शीर्षकों वाले छोटे डेटा फ़्रेम में बदलें। इसमें मौजूद विशिष्ट मान जाँचें `Country` फ़ील्ड।

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. अब, null मानों वाली पंक्तियाँ हटाकर और केवल 1–60 सेकंड के बीच की घटनाएँ इंपोर्ट करके, आप संसाधित किए जाने वाले डेटा की मात्रा कम कर सकते हैं:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn की `LabelEncoder` लाइब्रेरी इंपोर्ट करें, ताकि देशों के टेक्स्ट मानों को संख्याओं में बदला जा सके:

    ✅ LabelEncoder डेटा को वर्णमाला क्रम में एन्कोड करता है

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    आपका डेटा कुछ ऐसा दिखना चाहिए:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## अभ्यास - अपना मॉडल बनाएँ

अब आप डेटा को प्रशिक्षण और परीक्षण समूहों में बाँटकर मॉडल को प्रशिक्षित करने की तैयारी कर सकते हैं।

1. प्रशिक्षण के लिए तीन फ़ीचर चुनें, जिन्हें आपका X वेक्टर बनाएगा, और y वेक्टर होगा `Country`. आप इनपुट देना चाहेंगे `Seconds`, `Latitude` और `Longitude` और बदले में देश की ID प्राप्त करना चाहेंगे।

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. लॉजिस्टिक रिग्रेशन का उपयोग करके अपने मॉडल को प्रशिक्षित करें:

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

सटीकता बुरी नहीं है **(लगभग 95%)**, और यह आश्चर्यजनक भी नहीं है, क्योंकि `Country` और `Latitude/Longitude` आपस में सहसंबंधित हैं।

आपने जो मॉडल बनाया है, वह बहुत क्रांतिकारी नहीं है, क्योंकि आपको `Country` का अनुमान इसके `Latitude` और `Longitude`से लगा लेना चाहिए। फिर भी, साफ़ किए गए कच्चे डेटा से मॉडल को प्रशिक्षित करना, उसे निर्यात करना और फिर वेब ऐप में उसका उपयोग करना अच्छा अभ्यास है।

## अभ्यास - अपने मॉडल को 'pickle' करें

अब समय है कि आप अपने मॉडल को _pickle_ करें! आप कोड की कुछ पंक्तियों में ऐसा कर सकते हैं। जब यह _pickle_, हो जाए, तो अपने pickle किए गए मॉडल को लोड करें और सेकंड, अक्षांश तथा देशांतर के मानों वाली नमूना डेटा ऐरे पर उसका परीक्षण करें।

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

मॉडल यह परिणाम देता है **'3'**, जो UK का देश कोड है। कमाल है! 👽

केवल वही pickle फ़ाइल लोड करें जिसे आपने स्वयं बनाया हो या किसी विश्वसनीय स्रोत से प्राप्त किया हो: pickle लोड करने से Python कोड चल सकता है। मॉडल को उसी Python वातावरण में प्रशिक्षित और सहेजें जिसका उपयोग आप Flask के लिए करते हैं, ताकि लाइब्रेरी के संस्करण मेल खाएँ।

> **इसे स्थानीय शिक्षण डेमो के रूप में ही रखें.** ऐप सेट करता है `debug=False`, लेकिन Flask का अंतर्निहित डेवलपमेंट सर्वर अब भी स्थानीय अभ्यास के लिए है, प्रोडक्शन के लिए नहीं। इसे सार्वजनिक सेवा के रूप में उपलब्ध न कराएँ; तैनाती के लिए, Flask के [प्रोडक्शन संबंधी दिशानिर्देश](https://flask.palletsprojects.com/en/stable/deploying/).

## अभ्यास - Flask ऐप बनाएँ

अब आप अपने मॉडल को कॉल करने और मिलते-जुलते परिणाम लौटाने के लिए Flask ऐप बना सकते हैं, लेकिन इसे अधिक आकर्षक रूप में प्रस्तुत कर सकते हैं।

1. सबसे पहले, एक फ़ोल्डर बनाएँ जिसका नाम हो **web-app** उस _notebook.ipynb_ फ़ाइल के पास, जिसमें आपकी _ufo-model.pkl_ फ़ाइल मौजूद है।

1. उस फ़ोल्डर में तीन और फ़ोल्डर बनाएँ: **static**, जिसके भीतर एक फ़ोल्डर हो **css** और उसके भीतर **templates**. अब आपके पास निम्नलिखित फ़ाइलें और डायरेक्टरी होनी चाहिए:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ तैयार ऐप देखने के लिए समाधान फ़ोल्डर देखें

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. बनाने वाली पहली फ़ाइल _web-app_ फ़ोल्डर में है **requirements.txt** फ़ाइल। किसी JavaScript ऐप में _package.json_ की तरह, यह फ़ाइल ऐप के लिए ज़रूरी निर्भरताओं की सूची देती है। **requirements.txt** में ये पंक्तियाँ जोड़ें:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. अब, इस फ़ाइल को चलाने के लिए यहाँ जाएँ _web-app_:

    ```bash
    cd web-app
    ```

1. अपने टर्मिनल में यह टाइप करें `pip install`, ताकि इसमें सूचीबद्ध लाइब्रेरी इंस्टॉल हो जाएँ _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. अब, ऐप पूरा करने के लिए तीन और फ़ाइलें बनाने की तैयारी है:

    1. बनाएँ **app.py** रूट डायरेक्टरी में।
    2. बनाएँ **index.html** में _templates_ डायरेक्टरी।
    3. बनाएँ **styles.css** में _static/css_ डायरेक्टरी।

1. इसमें कुछ स्टाइल जोड़कर _styles.css_ फ़ाइल तैयार करें:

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

1. इसके बाद, _index.html_ फ़ाइल तैयार करें:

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

    इस फ़ाइल में टेम्प्लेटिंग पर ध्यान दें। ऐप द्वारा उपलब्ध कराए जाने वाले वेरिएबल—जैसे prediction टेक्स्ट—के आसपास 'mustache' सिंटैक्स देखें: `{{}}`. इसमें एक फ़ॉर्म भी है जो prediction को `/predict` रूट पर भेजता है।

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. में `app.py` यह जोड़ें:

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

    > 💡 सुझाव: इस उदाहरण के लिए debug मोड बंद रखें। Flask का अंतर्निहित सर्वर स्थानीय शिक्षण के लिए है, प्रोडक्शन होस्टिंग के लिए नहीं।

अगर आप चलाते हैं `python app.py` या `python3 app.py` - तो आपका वेब सर्वर स्थानीय रूप से शुरू हो जाएगा और आप एक छोटा फ़ॉर्म भरकर अपने उस ज्वलंत सवाल का जवाब पा सकते हैं कि UFO कहाँ देखे गए हैं!

ऐसा करने से पहले, इसके हिस्सों पर नज़र डालें `app.py`:

1. सबसे पहले, निर्भरताएँ लोड होती हैं और ऐप शुरू होता है।
1. फिर, मॉडल इंपोर्ट किया जाता है।
1. इसके बाद, होम रूट पर index.html रेंडर किया जाता है।

इस `/predict` रूट पर, फ़ॉर्म सबमिट होने पर कई चीज़ें होती हैं:

1. ऐप जाँचता है कि फ़ॉर्म में हर नामित फ़ील्ड के लिए ठीक एक मान मौजूद है। सेकंड 1 से 60 के बीच होने चाहिए, जो प्रशिक्षण डेटा से मेल खाते हैं; अक्षांश -90 से 90 डिग्री के बीच और देशांतर -180 से 180 डिग्री के बीच होना चाहिए। दशमलव मान स्वीकार किए जाते हैं। अनुपस्थित, अतिरिक्त, दोहराए गए, गैर-संख्यात्मक, गैर-सीमित या निर्धारित सीमा से बाहर के मानों पर फ़ॉर्म के साथ स्पष्टीकरण और HTTP स्थिति `400` (ख़राब अनुरोध).
1. के साथ वापस किया जाता है। मान्य मानों को प्रशिक्षण डेटा के समान कॉलम नामों और क्रम वाले एक-पंक्ति DataFrame में रखा जाता है: `Seconds`, `Latitude`, `Longitude`. सबमिट किए गए फ़ॉर्म में फ़ील्ड का क्रम फ़ीचरों का अर्थ नहीं बदलता।
2. हम जिन देशों को दिखाना चाहते हैं, उनके अनुमानित देश कोड को फिर से पढ़ने योग्य टेक्स्ट में बदला जाता है और वह मान index.html को भेजा जाता है, ताकि टेम्प्लेट में रेंडर किया जा सके।

Flask और pickle किए गए मॉडल के साथ इस तरह मॉडल का उपयोग करना अपेक्षाकृत सरल है। सबसे मुश्किल बात यह समझना है कि prediction पाने के लिए मॉडल को भेजे जाने वाले डेटा का स्वरूप कैसा होना चाहिए। यह पूरी तरह इस बात पर निर्भर करता है कि मॉडल को कैसे प्रशिक्षित किया गया था। इस मॉडल से prediction पाने के लिए तीन डेटा बिंदु इनपुट करने होते हैं।

तैयार उदाहरण जाँचने के लिए, चलाएँ `python -m unittest discover -s solution/web-app -p test_app.py -v` इस पाठ की डायरेक्टरी से। परीक्षण समाधान नोटबुक के Python सेल को एक अस्थायी प्रतिलिपि में चलाते हैं, अपना मॉडल बनाते हैं और मान्य predictions, फ़ील्ड क्रम, अमान्य इनपुट, मॉडल की लोकेशन तथा debug सेटिंग की जाँच करते हैं। वे आपके मॉडल या नोटबुक को अधिलेखित नहीं करते।

पेशेवर परिवेश में, आप देख सकते हैं कि वेब या मोबाइल ऐप में मॉडल को प्रशिक्षित करने वाले लोगों और उसका उपयोग करने वालों के बीच अच्छा संवाद कितना ज़रूरी है। हमारे मामले में, यह सब एक ही व्यक्ति है—आप!

---

## 🚀 चुनौती

नोटबुक में काम करके मॉडल को Flask ऐप में आयात करने के बजाय, आप मॉडल को सीधे Flask ऐप के भीतर प्रशिक्षित कर सकते हैं! नोटबुक में अपने Python कोड को बदलकर देखें—शायद डेटा साफ़ हो जाने के बाद—ताकि ऐप के भीतर एक ऐसे रूट पर मॉडल को प्रशिक्षित किया जा सके जिसका नाम `train`. इस तरीके को अपनाने के क्या फायदे और नुकसान हैं?

## [व्याख्यान के बाद की प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## समीक्षा और स्व-अध्ययन

ML मॉडल इस्तेमाल करने वाले वेब ऐप बनाने के कई तरीके हैं। मशीन लर्निंग का लाभ उठाने वाला वेब ऐप बनाने के लिए JavaScript या Python का उपयोग करने के तरीकों की सूची बनाएँ। आर्किटेक्चर पर विचार करें: क्या मॉडल ऐप में ही रहना चाहिए या क्लाउड में? अगर क्लाउड में रहे, तो आप उस तक कैसे पहुँचेंगे? मशीन लर्निंग के व्यावहारिक उपयोग वाले वेब समाधान का एक आर्किटेक्चरल मॉडल बनाएँ।

## असाइनमेंट

[कोई दूसरा मॉडल आज़माएँ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->