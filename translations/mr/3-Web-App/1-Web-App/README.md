# ML मॉडेल वापरण्यासाठी वेब अॅप तयार करा

या धड्यात, तुम्ही जगावेगळ्या डेटासेटवर ML मॉडेल प्रशिक्षित कराल: _गेल्या शतकातील UFO दिसल्याच्या घटना_, NUFORC च्या डेटाबेसमधून घेतलेल्या.

तुम्ही शिकाल:

- प्रशिक्षित मॉडेलचे ‘पिकलिंग’ कसे करायचे
- Flask अॅपमध्ये ते मॉडेल कसे वापरायचे

डेटा स्वच्छ करण्यासाठी आणि मॉडेल प्रशिक्षित करण्यासाठी आपण नोटबुकचा वापर सुरू ठेवू; पण ‘प्रत्यक्ष जगात’—म्हणजे वेब अॅपमध्ये—मॉडेल वापरण्याचा शोध घेऊन ही प्रक्रिया आणखी एक पाऊल पुढे नेता येईल.

हे करण्यासाठी Flask वापरून वेब अॅप तयार करणे आवश्यक आहे.

## [धड्यापूर्वीची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## अॅप तयार करणे

मशीन लर्निंग मॉडेल वापरणारी वेब अॅप्स तयार करण्याचे अनेक मार्ग आहेत. तुमची वेब रचना मॉडेल कसे प्रशिक्षित केले जाईल यावर प्रभाव टाकू शकते. कल्पना करा की तुम्ही अशा व्यवसायात काम करता जिथे डेटा सायन्स गटाने एक मॉडेल प्रशिक्षित केले आहे आणि त्यांना तुम्ही ते अॅपमध्ये वापरावे असे वाटते.

### विचार करण्याच्या बाबी

तुम्हाला अनेक प्रश्न विचारावे लागतील:

- **हे वेब अॅप आहे की मोबाइल अॅप?** तुम्ही मोबाइल अॅप तयार करत असाल किंवा IoT संदर्भात मॉडेल वापरायचे असल्यास, तुम्ही [TensorFlow Lite](https://www.tensorflow.org/lite/) वापरून Android किंवा iOS अॅपमध्ये मॉडेल वापरू शकता.
- **मॉडेल कुठे असेल?** क्लाउडमध्ये की स्थानिक पातळीवर?
- **ऑफलाइन समर्थन.** अॅप ऑफलाइन असतानाही चालणे आवश्यक आहे का?
- **मॉडेल प्रशिक्षित करण्यासाठी कोणते तंत्रज्ञान वापरले?** निवडलेल्या तंत्रज्ञानामुळे तुम्हाला कोणती साधने वापरावी लागतील हे ठरू शकते.
    - **TensorFlow वापरणे.** उदाहरणार्थ, तुम्ही TensorFlow वापरून मॉडेल प्रशिक्षित करत असाल, तर या परिसंस्थेत TensorFlow मॉडेल वेब अॅपमध्ये वापरण्यासाठी रूपांतरित करण्याची सुविधा आहे. यासाठी [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch वापरणे.** तुम्ही यासारख्या लायब्ररीचा वापर करून मॉडेल तयार करत असाल तर [PyTorch](https://pytorch.org/), ते निर्यात करण्याचा पर्याय तुमच्याकडे आहे [ONNX](https://onnx.ai/) (Open Neural Network Exchange) या स्वरूपात, जेणेकरून ते वापरू शकणाऱ्या JavaScript वेब अॅप्समध्ये वापरता येईल [Onnx Runtime](https://www.onnxruntime.ai/). Scikit-learn वापरून प्रशिक्षित केलेल्या मॉडेलसाठी हा पर्याय पुढील धड्यात पाहिला जाईल.
    - **Lobe.ai किंवा Azure Custom Vision वापरणे.** तुम्ही ML SaaS (सेवा म्हणून सॉफ्टवेअर) सारखी प्रणाली [Lobe.ai](https://lobe.ai/) किंवा [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) वापरून मॉडेल प्रशिक्षित करत असाल, तर अशा प्रकारचे सॉफ्टवेअर अनेक प्लॅटफॉर्मसाठी मॉडेल निर्यात करण्याचे मार्ग उपलब्ध करून देते. यात तुमच्या ऑनलाइन अॅप्लिकेशनला क्लाउडमध्ये क्वेरी करता येईल असा खास API तयार करण्याचाही समावेश आहे.

मॉडेलला वेब ब्राउझरमध्येच प्रशिक्षित करू शकणारे संपूर्ण Flask वेब अॅप तयार करण्याची संधीही तुमच्याकडे आहे. JavaScript संदर्भात TensorFlow.js वापरूनही हे करता येते.

आपल्या उद्देशासाठी, आपण Python-आधारित नोटबुक वापरत आलो आहोत. अशा नोटबुकमधून प्रशिक्षित मॉडेल निर्यात करून Python मध्ये तयार केलेल्या वेब अॅपला वाचता येईल अशा स्वरूपात आणण्यासाठी कोणती पावले उचलावी लागतात, ते पाहूया.

## साधने

या कामासाठी तुम्हाला दोन साधनांची गरज आहे: Flask आणि Pickle. ही दोन्ही Python वर चालतात.

✅ काय आहे [Flask](https://palletsprojects.com/p/flask/)? त्याच्या निर्मात्यांनी ‘मायक्रो-फ्रेमवर्क’ म्हणून वर्णन केलेले Flask, Python आणि टेम्पलेटिंग इंजिन वापरून वेब पेज तयार करण्यासाठी वेब फ्रेमवर्कची मूलभूत वैशिष्ट्ये पुरवते. सरावासाठी [हे Learn मॉड्यूल](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) पाहा आणि Flask वापरून अॅप तयार करा.

✅ काय आहे [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 हे Python मॉड्यूल Python ऑब्जेक्टची रचना सिरीयलाइझ आणि डी-सिरीयलाइझ करते. मॉडेलचे ‘पिकलिंग’ केल्यावर, वेबवर वापरण्यासाठी तुम्ही त्याची रचना सिरीयलाइझ करता किंवा सपाट करता. काळजी घ्या: pickle स्वतःहून सुरक्षित नसते; त्यामुळे एखादी फाइल ‘अन-पिकल’ करण्यास सांगितल्यास सावध राहा. पिकल केलेल्या फाइलला हा प्रत्यय असतो `.pkl`.

## सराव - तुमचा डेटा स्वच्छ करा

या धड्यात तुम्ही 80,000 UFO दिसल्याच्या घटनांचा डेटा वापराल. तो गोळा केला आहे [NUFORC](https://nuforc.org) (The National UFO Reporting Center)येथून. या डेटामध्ये UFO दिसल्याच्या काही रोचक वर्णनांचा समावेश आहे. उदाहरणार्थ:

- **दीर्घ वर्णनाचे उदाहरण.** “रात्री गवताळ मैदानावर प्रकाशकिरणातून एक माणूस बाहेर येतो आणि तो Texas Instruments च्या पार्किंगच्या जागेकडे धावतो.”
- **लघु वर्णनाचे उदाहरण.** “दिवे आमचा पाठलाग करत होते.”

ही [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) स्प्रेडशीटमध्ये `city`, `state` आणि `country` दर्शन कुठे घडले, त्या वस्तूचा `shape` आणि तिच्या `latitude` आणि `longitude`.

या रिकाम्या [नोटबुकमध्ये](notebook.ipynb) या धड्यात दिलेल्या:

1. आयात करा `pandas`, `matplotlib`, आणि `numpy` मागील धड्यांप्रमाणे डेटा स्वच्छ करून ufos स्प्रेडशीट आयात करा. नमुना डेटासेट पाहण्यासाठी:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos डेटाचे नवीन शीर्षकांसह लहान डेटा फ्रेममध्ये रूपांतर करा. मधील अद्वितीय मूल्ये तपासा `Country` फील्ड.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. आता, null मूल्ये वगळून आणि केवळ 1-60 सेकंदांदरम्यानच्या दर्शनांच्या नोंदी आयात करून, हाताळाव्या लागणाऱ्या डेटाचे प्रमाण कमी करू शकता:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn ची `LabelEncoder` लायब्ररी आयात करा, जी देशांची मजकूर मूल्ये संख्येत रूपांतरित करते:

    ✅ LabelEncoder डेटाला वर्णानुक्रमाने कोड करतो

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    तुमचा डेटा असा दिसायला हवा:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## सराव - तुमचे मॉडेल तयार करा

आता डेटाचे प्रशिक्षण आणि चाचणी गटांमध्ये विभाजन करून मॉडेल प्रशिक्षित करण्याची तयारी करू शकता.

1. प्रशिक्षणासाठी हव्या असलेल्या तीन वैशिष्ट्यांची X वेक्टर म्हणून निवड करा आणि y वेक्टर असेल `Country`. तुम्हाला इनपुट देता यायला हवे `Seconds`, `Latitude` आणि `Longitude` आणि त्यातून देशाचा ID मिळवता यायला हवा.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. लॉजिस्टिक रिग्रेशन वापरून तुमचे मॉडेल प्रशिक्षित करा:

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

अचूकता वाईट नाही **(सुमारे 95%)**, जे आश्चर्यकारक नाही, कारण `Country` आणि `Latitude/Longitude` यांचा परस्परसंबंध आहे.

तुम्ही तयार केलेले मॉडेल फार क्रांतिकारी नाही; कारण तुम्हाला `Country` त्याच्या `Latitude` आणि `Longitude`वरून अंदाज बांधता यायला हवा. तरीही, स्वतः स्वच्छ केलेल्या आणि निर्यात केलेल्या कच्च्या डेटावरून मॉडेल प्रशिक्षित करून ते वेब अॅपमध्ये वापरण्याचा हा चांगला सराव आहे.

## सराव - तुमचे मॉडेल ‘पिकल’ करा

आता वेळ आली आहे _पिकल_ तुमचे मॉडेल! हे कोडच्या काही ओळींमध्ये करता येते. एकदा ते _पिकल_, झाल्यावर, पिकल केलेले मॉडेल लोड करा आणि सेकंद, अक्षांश व रेखांशाची मूल्ये असलेल्या नमुना डेटा अॅरेवर त्याची चाचणी घ्या,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

मॉडेल उत्तर देते **'3'**, जो UK चा देश कोड आहे. कमाल!! 👽

फक्त स्वतः तयार केलेली किंवा विश्वासार्ह स्रोताकडून मिळालेली pickle फाइलच लोड करा: pickle लोड केल्याने Python कोड कार्यान्वित होऊ शकतो. Flask साठी वापरत असलेल्या त्याच Python वातावरणात मॉडेल प्रशिक्षित करून जतन करा, जेणेकरून लायब्ररीच्या आवृत्त्या जुळतील.

> **हा स्थानिक शिक्षणासाठीचा डेमो म्हणूनच ठेवा.** अॅपमध्ये `debug=False`सेट केले आहे, पण Flask चा अंगभूत विकास सर्व्हर अजूनही स्थानिक सरावासाठी आहे; उत्पादन वापरासाठी नाही. तो सार्वजनिक सेवेसाठी उपलब्ध करू नका; तैनातीसाठी [Flask च्या उत्पादन-वापर मार्गदर्शनाचे](https://flask.palletsprojects.com/en/stable/deploying/).

## सराव - Flask अॅप तयार करा

आता तुम्ही मॉडेलला कॉल करून तशाच प्रकारचे परिणाम अधिक आकर्षक दृश्यरूपात दाखवणारे Flask अॅप तयार करू शकता.

1. सुरुवात करण्यासाठी, **web-app** या नावाचा फोल्डर _notebook.ipynb_ ज्या फाइलमध्ये तुमची _ufo-model.pkl_ फाइल आहे, तिच्या शेजारी तयार करा.

1. त्या फोल्डरमध्ये आणखी तीन फोल्डर तयार करा: **static**, यात **css** नावाचा फोल्डर, आणि **templates**. यात असावा. आता तुमच्याकडे पुढील फाइल्स आणि डिरेक्टरी असायला हव्यात:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ तयार अॅप कसे दिसते हे पाहण्यासाठी solution फोल्डरचा संदर्भ घ्या

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. मध्ये तयार करायची पहिली फाइल _web-app_ फोल्डरमधील आहे **requirements.txt** ही फाइल. JavaScript अॅपमधील _package.json_ प्रमाणे, या फाइलमध्ये अॅपसाठी आवश्यक असलेल्या अवलंबनांची यादी असते. मध्ये **requirements.txt** या ओळी जोडा:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. आता, येथे जाऊन ही फाइल चालवा _web-app_:

    ```bash
    cd web-app
    ```

1. तुमच्या टर्मिनलमध्ये टाइप करा `pip install`, requirements.txt मध्ये दिलेल्या लायब्ररी स्थापित करण्यासाठी _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. आता अॅप पूर्ण करण्यासाठी आणखी तीन फाइल्स तयार करण्याची तयारी झाली आहे:

    1. तयार करा **app.py** मूळ फोल्डरमध्ये.
    2. तयार करा **index.html** या _templates_ डिरेक्टरीमध्ये.
    3. तयार करा **styles.css** या _static/css_ डिरेक्टरीमध्ये.

1. मध्ये काही शैली लिहा _styles.css_ या फाइलमध्ये:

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

1. पुढे, तयार करा _index.html_ ही फाइल:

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

    या फाइलमधील टेम्पलेटिंग पाहा. अॅपकडून दिल्या जाणाऱ्या व्हेरिएबल्सभोवती, उदाहरणार्थ अंदाजाच्या मजकुराभोवती, असलेली ‘मिशा’सारखी खूण लक्षात घ्या: `{{}}`. अंदाज पोस्ट करणारा फॉर्मही आहे `/predict` रूटवर.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. मध्ये `app.py` जोडा:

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

    > 💡 सूचना: या उदाहरणासाठी debug मोड बंद ठेवा. Flask चा अंगभूत सर्व्हर स्थानिक शिक्षणासाठी आहे, उत्पादन होस्टिंगसाठी नाही.

तुम्ही चालवल्यास `python app.py` किंवा `python3 app.py` - तुमचा वेब सर्व्हर स्थानिक पातळीवर सुरू होतो. त्यानंतर तुम्ही एक छोटा फॉर्म भरून UFO कुठे दिसले याबद्दलच्या तुमच्या महत्त्वाच्या प्रश्नाचे उत्तर मिळवू शकता!

असे करण्यापूर्वी, यातील भाग पाहा `app.py`:

1. प्रथम, अवलंबने लोड होतात आणि अॅप सुरू होते.
1. नंतर, मॉडेल आयात केले जाते.
1. मग, होम रूटवर index.html रेंडर केले जाते.

या `/predict` रूटवर फॉर्म सबमिट झाल्यावर अनेक गोष्टी घडतात:

1. फॉर्ममध्ये नाव दिलेल्या प्रत्येक फील्डसाठी नेमके एकच मूल्य आहे का, हे अॅप तपासते. सेकंद 1 ते 60 दरम्यान असणे आवश्यक आहे, जे प्रशिक्षण डेटाशी जुळते; अक्षांश -90 ते 90 अंशांच्या दरम्यान आणि रेखांश -180 ते 180 अंशांच्या दरम्यान असणे आवश्यक आहे. दशांश मूल्ये स्वीकारली जातात. गहाळ, अतिरिक्त, पुनरावृत्त, संख्यात्मक नसलेली, मर्यादित नसलेली किंवा मर्यादेबाहेरील मूल्ये असल्यास, स्पष्टीकरण आणि HTTP स्थितीसह फॉर्म परत दाखवला जातो `400` (अवैध विनंती).
1. वैध मूल्ये प्रशिक्षण डेटासारखीच स्तंभनावे आणि क्रम असलेल्या एका ओळीच्या DataFrame मध्ये ठेवली जातात: `Seconds`, `Latitude`, `Longitude`. सबमिट केलेल्या फॉर्मचा क्रम वैशिष्ट्यांचा अर्थ बदलत नाही.
2. दाखवायचे देश त्यांच्या अंदाजित देश कोडवरून वाचनीय मजकूर म्हणून पुन्हा रेंडर केले जातात आणि तो मजकूर टेम्पलेटमध्ये रेंडर करण्यासाठी index.html कडे परत पाठवला जातो.

Flask आणि पिकल केलेले मॉडेल वापरून अशा प्रकारे मॉडेल वापरणे तुलनेने सोपे आहे. अंदाज मिळवण्यासाठी मॉडेलला कोणत्या आकाराचा डेटा पाठवावा लागतो, हे समजून घेणे सर्वात अवघड आहे. हे सर्व मॉडेल कसे प्रशिक्षित केले गेले यावर अवलंबून असते. या मॉडेलला अंदाज देण्यासाठी तीन डेटा पॉइंट इनपुट करावे लागतात.

पूर्ण झालेले उदाहरण तपासण्यासाठी, चालवा `python -m unittest discover -s solution/web-app -p test_app.py -v` या धड्याच्या डिरेक्टरीमधून. चाचण्या solution नोटबुकमधील Python सेल्सची तात्पुरत्या प्रतीत अंमलबजावणी करतात, स्वतःचे मॉडेल तयार करतात आणि वैध अंदाज, फील्डचा क्रम, अवैध इनपुट, मॉडेलचे स्थान आणि debug सेटिंग तपासतात. त्या तुमचे मॉडेल किंवा नोटबुक बदलत नाहीत.

व्यावसायिक वातावरणात, मॉडेल प्रशिक्षित करणारे आणि वेब किंवा मोबाइल अॅपमध्ये त्याचा वापर करणारे यांच्यात चांगला संवाद किती आवश्यक आहे हे लक्षात येते. आपल्या बाबतीत मात्र ही एकच व्यक्ती आहे—तुम्ही!

---

## 🚀 आव्हान

नोटबुकमध्ये काम करून मॉडेल Flask अॅपमध्ये आयात करण्याऐवजी, तुम्ही मॉडेल थेट Flask अॅपमध्येच प्रशिक्षित करू शकता! नोटबुकमधील तुमचा Python कोड, कदाचित डेटा स्वच्छ केल्यानंतर, रूपांतरित करून अॅपमधील एका रूटवरून मॉडेल प्रशिक्षित करण्याचा प्रयत्न करा, ज्याला `train`असे म्हणतात. या पद्धतीचा अवलंब करण्याचे फायदे आणि तोटे काय आहेत?

## [व्याख्यानानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## पुनरावलोकन आणि स्व-अभ्यास

ML मॉडेल वापरण्यासाठी वेब अॅप तयार करण्याचे अनेक मार्ग आहेत. मशीन लर्निंगचा लाभ घेणारे वेब अॅप तयार करण्यासाठी JavaScript किंवा Python वापरण्याच्या विविध मार्गांची यादी करा. आर्किटेक्चरचा विचार करा: मॉडेल अॅपमध्येच राहावे की क्लाउडमध्ये? दुसरा पर्याय असल्यास, तुम्ही त्याचा वापर कसा कराल? उपयोजित ML वेब सोल्यूशनचे आर्किटेक्चरल मॉडेल रेखाटून दाखवा.

## असाइनमेंट

[वेगळे मॉडेल वापरून पाहा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->