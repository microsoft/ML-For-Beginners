# ML मोडेल प्रयोग गर्न वेब एप बनाउनुहोस्

यस पाठमा, तपाईंले संसारबाहिरको एउटा डेटा सेटमा ML मोडेल तालिम दिनुहुनेछ: _विगत शताब्दीभरका UFO देखिएका घटनाहरू_, NUFORC को डेटाबेसबाट सङ्कलित।

तपाईंले सिक्नुहुनेछ:

- तालिम दिइएको मोडेललाई कसरी 'pickle' गर्ने
- Flask एपमा त्यो मोडेल कसरी प्रयोग गर्ने

हामी डेटा सफा गर्न र आफ्नो मोडेल तालिम दिन नोटबुक प्रयोग गर्न जारी राख्नेछौँ, तर तपाईं मोडेललाई वेब एपमा प्रयोग गरेर अझ एक कदम अघि बढ्न सक्नुहुन्छ।

यसका लागि, Flask प्रयोग गरेर वेब एप बनाउनुपर्छ।

## [पाठअघिको प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## एप बनाउने

मेसिन लर्निङ मोडेल प्रयोग गर्ने वेब एप बनाउनका धेरै तरिकाहरू छन्। तपाईंको वेब आर्किटेक्चरले मोडेललाई तालिम दिने तरिकालाई असर गर्न सक्छ। कल्पना गर्नुहोस्, तपाईं यस्तो व्यवसायमा काम गर्दै हुनुहुन्छ जहाँ डेटा विज्ञान समूहले एउटा मोडेल तालिम दिएको छ र तपाईंले त्यसलाई एपमा प्रयोग गर्नुपर्नेछ।

### ध्यान दिनुपर्ने कुराहरू

तपाईंले सोध्नुपर्ने धेरै प्रश्नहरू छन्:

- **यो वेब एप हो कि मोबाइल एप?** यदि तपाईं मोबाइल एप बनाउँदै हुनुहुन्छ वा IoT सन्दर्भमा मोडेल प्रयोग गर्नुपर्छ भने, तपाईं प्रयोग गर्न सक्नुहुन्छ [TensorFlow Lite](https://www.tensorflow.org/lite/) र Android वा iOS एपमा मोडेल प्रयोग गर्न सक्नुहुन्छ।
- **मोडेल कहाँ रहनेछ?** क्लाउडमा कि स्थानीय रूपमा?
- **अफलाइन समर्थन.** के एप अफलाइन हुँदा पनि चल्नुपर्छ?
- **मोडेल तालिम दिन कुन प्रविधि प्रयोग गरिएको थियो?** छानिएको प्रविधिले तपाईंले प्रयोग गर्नुपर्ने उपकरणहरूमा असर पार्न सक्छ।
    - **TensorFlow प्रयोग गर्दै.** उदाहरणका लागि, यदि तपाईं TensorFlow प्रयोग गरेर मोडेल तालिम दिँदै हुनुहुन्छ भने, यस इकोसिस्टमले TensorFlow मोडेललाई वेब एपमा प्रयोग गर्न रूपान्तरण गर्ने सुविधा दिन्छ, जसका लागि [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch प्रयोग गर्दै.** यदि तपाईं यस्तो लाइब्रेरी प्रयोग गरेर मोडेल बनाउँदै हुनुहुन्छ भने, जस्तै [PyTorch](https://pytorch.org/)तपाईंसँग यसलाई [ONNX](https://onnx.ai/) (Open Neural Network Exchange) ढाँचामा निर्यात गर्ने विकल्प हुन्छ, ताकि यसलाई प्रयोग गर्न सक्ने JavaScript वेब एपहरूमा [Onnx Runtime](https://www.onnxruntime.ai/)प्रयोग गर्न सकियोस्। यो विकल्पलाई भविष्यको पाठमा Scikit-learn प्रयोग गरी तालिम दिइएको मोडेलका लागि हेरिनेछ।
    - **Lobe.ai वा Azure Custom Vision प्रयोग गर्दै.** यदि तपाईं मोडेल तालिम दिन (Software as a Service) प्रणाली, जस्तै [Lobe.ai](https://lobe.ai/) वा [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) जस्ता ML SaaS प्रयोग गर्नुहुन्छ भने, यस प्रकारको सफ्टवेयरले धेरै प्लेटफर्मका लागि मोडेल निर्यात गर्ने तरिकाहरू उपलब्ध गराउँछ। यसमा तपाईंको अनलाइन एपले क्लाउडमा अनुरोध गर्न सक्ने आफ्नै API बनाउने सुविधा पनि समावेश छ।

तपाईंले वेब ब्राउजरमै मोडेल तालिम दिन सक्ने पूरा Flask वेब एप बनाउने अवसर पनि पाउनुहुन्छ। यो JavaScript परिवेशमा TensorFlow.js प्रयोग गरेर पनि गर्न सकिन्छ।

हाम्रो उद्देश्यका लागि, हामी Python-आधारित नोटबुकहरूसँग काम गरिरहेका हुनाले, यस्तो नोटबुकबाट तालिम दिइएको मोडेललाई Python प्रयोग गरी बनाइएको वेब एपले पढ्न सक्ने ढाँचामा निर्यात गर्नुपर्ने चरणहरू हेरौँ।

## उपकरणहरू

यो कामका लागि तपाईंलाई दुईवटा उपकरण चाहिन्छ: Flask र Pickle, दुवै Python मा चल्छन्।

✅ के हो [Flask](https://palletsprojects.com/p/flask/)? यसको निर्माताहरूले यसलाई 'माइक्रो-फ्रेमवर्क' भनेका छन्। Flask ले Python र टेम्प्लेटिङ इन्जिन प्रयोग गरेर वेब पृष्ठहरू बनाउन वेब फ्रेमवर्कका आधारभूत सुविधाहरू उपलब्ध गराउँछ। [यो Learn मोड्युल](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) हेरेर Flask प्रयोग गरी बनाउने अभ्यास गर्नुहोस्।

✅ के हो [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 Python को एउटा मोड्युल हो, जसले Python वस्तुको संरचनालाई क्रमबद्ध र पुनःक्रमबद्ध गर्छ। मोडेललाई 'pickle' गर्दा, वेबमा प्रयोग गर्न यसको संरचनालाई क्रमबद्ध वा समतल बनाइन्छ। सावधान रहनुहोस्: pickle आफैँमा सुरक्षित हुँदैन, त्यसैले फाइललाई 'un-pickle' गर्न भनिएमा होसियार हुनुहोस्। pickle गरिएको फाइलको प्रत्यय `.pkl`.

## अभ्यास - आफ्नो डेटा सफा गर्नुहोस्

यस पाठमा तपाईंले ८०,००० वटा UFO देखिएका घटनाहरूको डेटा प्रयोग गर्नुहुनेछ, जुन [NUFORC](https://nuforc.org) (The National UFO Reporting Center)बाट सङ्कलन गरिएको हो। यस डेटामा UFO देखिएका घटनाहरूका केही रोचक विवरण छन्, उदाहरणका लागि:

- **लामो उदाहरण विवरण.** "राति घाँसे मैदानमा चम्किरहेको प्रकाशको किरणबाट एक जना मानिस निस्कन्छ र Texas Instruments को पार्किङ स्थलतिर दौडन्छ"।
- **छोटो उदाहरण विवरण.** "बत्तीहरूले हामीलाई पछ्याए"।

यो [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) स्प्रेडसिटमा यी विषयसँग सम्बन्धित स्तम्भहरू छन्: `city`, `state` विवरण `country` घटना कहाँ भयो, वस्तुको `shape` आकार `latitude` र `longitude`.

खाली [नोटबुक](notebook.ipynb) यस पाठसँगै समावेश गरिएको:

1. आयात गर्नुहोस् `pandas`, `matplotlib`, र `numpy` अघिल्ला पाठहरूमा जस्तै गरी ufos स्प्रेडसिट आयात गर्नुहोस्। नमुना डेटा सेट हेर्न सक्नुहुन्छ:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. ufos डेटालाई नयाँ शीर्षकहरू भएको सानो dataframe मा रूपान्तरण गर्नुहोस्। यस `Country` फिल्डका अद्वितीय मानहरू जाँच गर्नुहोस्।

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. अब, null मान भएका सबै पङ्क्ति हटाएर र १–६० सेकेन्डबीचका दृश्यहरू मात्र आयात गरेर प्रशोधन गर्नुपर्ने डेटाको मात्रा घटाउन सक्नुहुन्छ:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Scikit-learn को `LabelEncoder` लाइब्रेरी आयात गरी देशका पाठ मानहरूलाई सङ्ख्यामा रूपान्तरण गर्नुहोस्:

    ✅ LabelEncoder ले डेटा वर्णानुक्रमअनुसार सङ्केत गर्छ

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    तपाईंको डेटा यस्तो देखिनुपर्छ:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## अभ्यास - आफ्नो मोडेल बनाउनुहोस्

अब, डेटालाई तालिम समूह र परीक्षण समूहमा विभाजन गरेर मोडेल तालिम दिन तयार हुन सक्नुहुन्छ।

1. आफ्नो X भेक्टरका रूपमा तालिम दिन चाहनुभएका तीनवटा विशेषता छान्नुहोस्, र y भेक्टर `Country`हुनेछ। तपाईंले इनपुट दिन सक्ने हुनुपर्छ `Seconds`, `Latitude` र `Longitude` र फर्काइएको देशको ID प्राप्त गर्न सक्नुपर्छ।

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. लजिस्टिक रिग्रेसन प्रयोग गरेर आफ्नो मोडेललाई तालिम दिनुहोस्:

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

शुद्धता नराम्रो छैन **(करिब ९५%)**, अचम्मको कुरा होइन, किनकि `Country` र `Latitude/Longitude` एकअर्कासँग सम्बन्धित छन्।

तपाईंले बनाएको मोडेल खासै क्रान्तिकारी छैन, किनकि तपाईंले `Country` यसको `Latitude` र `Longitude`बाट अनुमान लगाउन सक्नुहुन्छ। तर सफा गरी निर्यात गरिएको कच्चा डेटाबाट तालिम दिने अभ्यास गर्न र त्यसपछि यो मोडेल वेब एपमा प्रयोग गर्न यो राम्रो अभ्यास हो।

## अभ्यास - आफ्नो मोडेललाई 'pickle' गर्नुहोस्

अब समय भयो _pickle_ आफ्नो मोडेललाई! केही पङ्क्ति कोडमै यो गर्न सक्नुहुन्छ। मोडेललाई _pickle_, गरिसकेपछि, pickle गरिएको मोडेल लोड गर्नुहोस् र सेकेन्ड, अक्षांश तथा देशान्तरका मानहरू भएको नमुना डेटा एरेसँग परीक्षण गर्नुहोस्।

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

मोडेलले फर्काउँछ **'3'**, जुन UK को देश कोड हो। गजब! 👽

आफैँले बनाएको वा विश्वासिलो स्रोतबाट प्राप्त गरेको pickle फाइल मात्र लोड गर्नुहोस्: pickle लोड गर्दा Python कोड चल्न सक्छ। लाइब्रेरीका संस्करणहरू मिलून् भनेर Flask का लागि प्रयोग गर्ने Python परिवेशमै मोडेललाई तालिम दिएर सुरक्षित गर्नुहोस्।

> **यसलाई स्थानीय सिकाइ प्रदर्शनका रूपमा मात्र राख्नुहोस्.** एपले `debug=False`सेट गर्छ, तर Flask को अन्तर्निर्मित विकास सर्भर अझै पनि स्थानीय अभ्यासका लागि हो, उत्पादन प्रयोगका लागि होइन। यसलाई सार्वजनिक सेवाका रूपमा उपलब्ध नगराउनुहोस्; डिप्लोय गर्दा [Flask को उत्पादनसम्बन्धी मार्गदर्शन](https://flask.palletsprojects.com/en/stable/deploying/).

## अभ्यास - Flask एप बनाउनुहोस्

अब तपाईं आफ्नो मोडेललाई बोलाएर उस्तै नतिजाहरू फर्काउने Flask एप बनाउन सक्नुहुन्छ, तर अझ आकर्षक दृश्य स्वरूपमा।

1. पहिले एउटा फोल्डर बनाउनुहोस्, जसको नाम **web-app** राख्नुहोस्। यसलाई _notebook.ipynb_ फाइल भएको स्थानको छेउमा राख्नुहोस्, जहाँ तपाईंको _ufo-model.pkl_ फाइल छ।

1. त्यस फोल्डरभित्र थप तीनवटा फोल्डर बनाउनुहोस्: **static**, भित्र एउटा **css** फोल्डर र **templates**. फोल्डर। अब तपाईंसँग निम्न फाइलहरू र डाइरेक्टरीहरू हुनुपर्छ:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ पूरा भएको एप कस्तो देखिन्छ भनेर समाधान फोल्डर हेर्नुहोस्

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. यसमा बनाउने पहिलो फाइल _web-app_ फोल्डरको **requirements.txt** फाइल हो। _package.json_ जस्तै, जुन JavaScript एपमा प्रयोग हुन्छ, यो फाइलमा एपलाई आवश्यक पर्ने निर्भरताहरूको सूची हुन्छ। **requirements.txt** मा यी पङ्क्तिहरू थप्नुहोस्:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. अब, यसमा गएर यो फाइल चलाउनुहोस् _web-app_:

    ```bash
    cd web-app
    ```

1. आफ्नो टर्मिनलमा टाइप गर्नुहोस् `pip install`, यसमा सूचीकृत लाइब्रेरीहरू स्थापना गर्न _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. अब एप पूरा गर्न थप तीनवटा फाइल बनाउन तयार हुनुहुन्छ:

    1. बनाउनुहोस् **app.py** मूल डाइरेक्टरीमा।
    2. बनाउनुहोस् **index.html** यसमा _templates_ डाइरेक्टरी।
    3. बनाउनुहोस् **styles.css** यसमा _static/css_ डाइरेक्टरी।

1. यसलाई विस्तार गर्नुहोस् _styles.css_ फाइलमा केही शैलीहरू थपेर:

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

1. त्यसपछि विस्तार गर्नुहोस् _index.html_ फाइल:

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

    यस फाइलमा भएको टेम्प्लेटिङ हेर्नुहोस्। एपले उपलब्ध गराउने भेरिएबलहरू, जस्तै भविष्यवाणीको पाठ, वरिपरि रहेको 'mustache' सिन्ट्याक्स याद गर्नुहोस्: `{{}}`. यहाँ भविष्यवाणीलाई `/predict` रुटमा

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. पठाउने फाराम पनि छ। `app.py` मा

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

    > 💡 सुझाव: यो उदाहरणमा डिबग मोड बन्द राख्नुहोस्। Flask को अन्तर्निर्मित सर्भर स्थानीय सिकाइका लागि हो, उत्पादन होस्टिङका लागि होइन।

यदि तपाईंले चलाउनुभयो भने `python app.py` वा `python3 app.py` - तपाईंको वेब सर्भर स्थानीय रूपमा सुरु हुन्छ, र UFO कहाँ देखिएका छन् भन्ने तपाईंको जिज्ञासाको जवाफ पाउन छोटो फाराम भर्न सक्नुहुन्छ!

त्यसो गर्नुअघि, यसका भागहरू हेरौँ `app.py`:

1. पहिले, निर्भरताहरू लोड हुन्छन् र एप सुरु हुन्छ।
1. त्यसपछि, मोडेल आयात गरिन्छ।
1. अनि, गृह रुटमा index.html रेन्डर गरिन्छ।

मा `/predict` रुटमा, फाराम पेस भएपछि विभिन्न कामहरू हुन्छन्:

1. फाराममा नाम दिइएको प्रत्येक फिल्डका लागि ठ्याक्कै एउटा मान छ कि छैन भनेर एपले जाँच गर्छ। सेकेन्डको मान १ देखि ६० सम्म हुनुपर्छ, जुन तालिम डेटासँग मेल खान्छ; अक्षांश -९० देखि ९० डिग्रीसम्म र देशान्तर -१८० देखि १८० डिग्रीसम्म हुनुपर्छ। दशमलव मान स्वीकार गरिन्छ। मान नभएको, अतिरिक्त, दोहोरिएको, सङ्ख्या नभएको, सीमित नभएको वा तोकिएको सीमाभन्दा बाहिरको मान भएमा, स्पष्टीकरणसहित फाराम फर्काइन्छ र HTTP स्थिति `400` (bad request).
1. कोड दिइन्छ। मान्य मानहरूलाई तालिम डेटासँग उही स्तम्भ नाम र क्रम भएको एक-पङ्क्तिको DataFrame मा राखिन्छ: `Seconds`, `Latitude`, `Longitude`. पेश गरिएको फाराममा मानहरूको क्रमले विशेषताहरूको अर्थ बदल्दैन।
2. देखाउन चाहेका देशहरूको नाम तिनको अनुमानित देश कोडबाट पढ्न मिल्ने पाठका रूपमा फेरि तयार गरिन्छ, र त्यो मान टेम्प्लेटमा रेन्डर गर्न index.html मा पठाइन्छ।

यसरी Flask र pickle गरिएको मोडेल प्रयोग गर्नु तुलनात्मक रूपमा सरल छ। सबैभन्दा कठिन कुरा भनेको भविष्यवाणी पाउन मोडेलमा पठाउनुपर्ने डेटाको स्वरूप बुझ्नु हो। त्यो सबै मोडेललाई कसरी तालिम दिइयो भन्नेमा निर्भर गर्छ। यो मोडेलमा भविष्यवाणी पाउन क्रममा तीनवटा डेटा बिन्दु इनपुट गर्नुपर्छ।

पूरा भएको उदाहरण जाँच्न, चलाउनुहोस् `python -m unittest discover -s solution/web-app -p test_app.py -v` यस पाठको डाइरेक्टरीबाट। परीक्षणहरूले समाधान नोटबुकका Python सेलहरू अस्थायी प्रतिलिपिमा चलाउँछन्, आफ्नै मोडेल बनाउँछन्, र मान्य भविष्यवाणी, फिल्डको क्रम, अमान्य इनपुट, मोडेलको स्थान तथा डिबग सेटिङ जाँच्छन्। तिनले तपाईंको मोडेल वा नोटबुक अधिलेखन गर्दैनन्।

व्यावसायिक परिवेशमा, वेब वा मोबाइल एपमा मोडेल तालिम दिने व्यक्तिहरू र त्यसलाई प्रयोग गर्ने व्यक्तिहरूबीच राम्रो सञ्चार कति आवश्यक हुन्छ भन्ने देख्न सक्नुहुन्छ। हाम्रो मामिलामा भने यो काम गर्ने व्यक्ति एउटै हो—तपाईं!

---

## 🚀 चुनौती

नोटबुकमा काम गरेर मोडेललाई Flask एपमा आयात गर्नुको सट्टा, तपाईं मोडेललाई Flask एपभित्रै तालिम दिन सक्नुहुन्छ! नोटबुकमा रहेको आफ्नो Python कोडलाई रूपान्तरण गरेर, सम्भवतः डेटा सफा गरिसकेपछि, नाम दिइएको रुटमा एपभित्रै मोडेललाई तालिम दिन प्रयास गर्नुहोस् `train`। यो तरिका अपनाउँदा के-कस्ता फाइदा र बेफाइदा हुन्छन्?

## [व्याख्यानपछिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## पुनरावलोकन र स्व-अध्ययन

ML मोडेलहरू प्रयोग गर्ने वेब एप बनाउने धेरै तरिकाहरू छन्। मेसिन लर्निङको उपयोग गर्ने वेब एप बनाउन JavaScript वा Python कसरी प्रयोग गर्न सकिन्छ भन्ने तरिकाहरूको सूची बनाउनुहोस्। वास्तुकलाबारे विचार गर्नुहोस्: मोडेल एपमै रहनुपर्छ कि क्लाउडमा? यदि क्लाउडमा राख्ने हो भने, त्यसमा कसरी पहुँच गर्नुहुन्छ? लागू गरिएको ML वेब समाधानका लागि वास्तुकलाको नमुना चित्रण गर्नुहोस्।

## असाइनमेन्ट

[अर्को मोडेल प्रयास गर्नुहोस्](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->