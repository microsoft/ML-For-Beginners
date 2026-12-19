# Bumuo ng Web App para Gumamit ng ML Model

Sa araling ito, magsasanay ka ng ML model gamit ang isang dataset na talagang kakaiba: _mga nakita sa UFO sa nakalipas na siglo_, na kinuha mula sa database ng NUFORC.

Matututuhan mo ang:

- Kung paano i-'pickle' ang isang sinanay na modelo
- Kung paano gamitin ang modelong iyon sa isang Flask app

Ipagpapatuloy natin ang paggamit ng mga notebook para maglinis ng data at magsanay ng ating modelo, pero maaari mong palawakin pa ang proseso sa pamamagitan ng pagtuklas kung paano gamitin ang isang modelo sa aktuwal na sitwasyon: sa isang web app.

Para magawa ito, kailangan mong bumuo ng web app gamit ang Flask.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Pagbuo ng app

May ilang paraan para bumuo ng mga web app na gumagamit ng mga machine learning model. Maaaring makaapekto ang arkitektura ng iyong web app sa paraan ng pagsasanay sa modelo. Isipin na nagtatrabaho ka sa isang negosyo kung saan nagsanay ang pangkat ng data science ng modelong gusto nilang gamitin mo sa isang app.

### Mga dapat isaalang-alang

Maraming tanong ang kailangan mong itanong:

- **Web app ba ito o mobile app?** Kung bumubuo ka ng mobile app o kailangang gamitin ang modelo sa konteksto ng IoT, maaari mong gamitin ang [TensorFlow Lite](https://www.tensorflow.org/lite/) at gamitin ang modelo sa isang Android o iOS app.
- **Saan ilalagay ang modelo?** Sa cloud o lokal?
- **Suporta sa offline na paggamit.** Kailangan bang gumana offline ang app?
- **Anong teknolohiya ang ginamit sa pagsasanay ng modelo?** Maaaring makaapekto ang napiling teknolohiya sa mga tool na kailangan mong gamitin.
    - **Paggamit ng TensorFlow.** Kung nagsasanay ka ng modelo gamit ang TensorFlow, halimbawa, nagbibigay ang ecosystem na iyon ng kakayahang mag-convert ng TensorFlow model para magamit sa web app sa pamamagitan ng paggamit ng [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Paggamit ng PyTorch.** Kung bumubuo ka ng modelo gamit ang isang library gaya ng [PyTorch](https://pytorch.org/), maaari mo itong i-export sa [ONNX](https://onnx.ai/) (Open Neural Network Exchange) na format para magamit sa mga JavaScript web app na maaaring gumamit ng [Onnx Runtime](https://www.onnxruntime.ai/). Tatalakayin ang opsyong ito sa isang susunod na aralin para sa modelong sinanay gamit ang Scikit-learn.
    - **Paggamit ng Lobe.ai o Azure Custom Vision.** Kung gumagamit ka ng ML SaaS (Software bilang Serbisyo) na sistema gaya ng [Lobe.ai](https://lobe.ai/) o [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) para magsanay ng modelo, may mga paraan ang ganitong uri ng software para i-export ang modelo sa maraming platform, pati na ang pagbuo ng pasadyang API na maaaring tawagin sa cloud ng iyong online na application.

Maaari ka ring bumuo ng isang buong Flask web app na kayang magsanay mismo ng modelo sa isang web browser. Magagawa rin ito gamit ang TensorFlow.js sa konteksto ng JavaScript.

Para sa ating layunin, dahil gumagamit tayo ng mga notebook na nakabatay sa Python, tuklasin natin ang mga hakbang na kailangan mong gawin para i-export ang sinanay na modelo mula sa naturang notebook sa isang format na mababasa ng web app na binuo gamit ang Python.

## Mga tool

Para sa gawaing ito, kailangan mo ng dalawang tool: Flask at Pickle, na parehong tumatakbo sa Python.

✅ Ano ang [Flask](https://palletsprojects.com/p/flask/)? Itinuturing ng mga gumawa nito na isang 'micro-framework' ang Flask. Nagbibigay ito ng mga pangunahing feature ng mga web framework gamit ang Python at isang templating engine para bumuo ng mga web page. Tingnan ang [modyul na ito sa Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) para magsanay sa pagbuo gamit ang Flask.

✅ Ano ang [Pickle](https://docs.python.org/3/library/pickle.html)? Ang Pickle 🥒 ay isang Python module na nagseseryal at nag-aalis ng serialisasyon sa isang istruktura ng Python object. Kapag 'pickle' mo ang isang modelo, iseseryal mo o papasimplehin ang istruktura nito para magamit sa web. Mag-ingat: likas na hindi ligtas ang pickle, kaya mag-ingat kung hihilinging i-'un-pickle' ang isang file. Ang suffix ng isang pickled file ay `.pkl`.

## Ehersisyo - linisin ang iyong data

Sa araling ito, gagamit ka ng data mula sa 80,000 pagkakita ng UFO na tinipon ng [NUFORC](https://nuforc.org) (The National UFO Reporting Center). May ilang kawili-wiling paglalarawan ang data na ito tungkol sa mga pagkakita ng UFO, halimbawa:

- **Mahabang halimbawang paglalarawan.** "May lalaking lumilitaw mula sa sinag ng liwanag na tumatama sa isang madamong bukid sa gabi, at tumatakbo siya papunta sa paradahan ng Texas Instruments".
- **Maikling halimbawang paglalarawan.** "hinabol kami ng mga ilaw".

Ang [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) spreadsheet ay may mga column tungkol sa `city`, `state` at `country` kung saan naganap ang pagkakita, sa `shape` ng bagay at sa `latitude` nito at `longitude`.

Sa blangkong [notebook](notebook.ipynb) na kasama sa araling ito:

1. import `pandas`, `matplotlib`, at `numpy` gaya ng ginawa mo sa mga nakaraang aralin at i-import ang ufos spreadsheet. Maaari mong tingnan ang isang halimbawang dataset:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. I-convert ang data ng ufos sa isang maliit na dataframe na may mga bagong pamagat. Tingnan ang mga natatanging value sa field na `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Ngayon, maaari mong bawasan ang dami ng data na kailangan nating asikasuhin sa pamamagitan ng pag-aalis ng anumang null value at pag-import lamang ng mga pagkakita na tumagal nang 1-60 segundo:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. I-import ang `LabelEncoder` library ng Scikit-learn para gawing numero ang mga text value para sa mga bansa:

    ✅ Ine-encode ng LabelEncoder ang data ayon sa alpabeto

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dapat ganito ang hitsura ng iyong data:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Ehersisyo - buuin ang iyong modelo

Ngayon, maaari ka nang maghanda para magsanay ng modelo sa pamamagitan ng paghahati ng data sa pangkat ng pagsasanay at pangkat ng pagsubok.

1. Piliin ang tatlong feature na gusto mong pagsanayan bilang iyong X vector, at ang y vector naman ay ang `Country`. Dapat ay maipasok mo ang `Seconds`, `Latitude` at `Longitude` at makakuha ng country id bilang resulta.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Sanayin ang iyong modelo gamit ang logistic regression:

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

Hindi naman masama ang katumpakan **(humigit-kumulang 95%)**, na hindi nakapagtataka, dahil `Country` at `Latitude/Longitude` ay magkaugnay.

Hindi naman gaanong rebolusyonaryo ang modelong ginawa mo dahil dapat mahinuha mo ang isang `Country` mula sa `Latitude` nito at `Longitude`, pero magandang ehersisyo ito para subukang magsanay gamit ang hilaw na data na nilinis mo, in-export, at pagkatapos ay gamitin ang modelong ito sa isang web app.

## Ehersisyo - i-'pickle' ang iyong modelo

Ngayon, oras na para _i-pickle_ ang iyong modelo! Magagawa mo ito gamit ang ilang linya ng code. Kapag _na-pickle na_, ito, i-load ang iyong pickled model at subukan ito gamit ang isang halimbawang data array na naglalaman ng mga value para sa mga segundo, latitude at longitude,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Ibinabalik ng modelo ang **'3'**, na code ng bansa para sa UK. Astig! 👽! 👽

Mag-load lamang ng pickle file na ikaw mismo ang gumawa o nakuha mula sa pinagkakatiwalaang pinagmulan: maaaring magpatakbo ng Python code ang pag-load ng pickle. Sanayin at i-save ang modelo sa parehong Python environment na ginagamit mo para sa Flask upang magkatugma ang mga bersyon ng library.

> **Panatilihin ito bilang lokal na demo para sa pag-aaral.** Itinatakda ng app ang `debug=False`, pero para pa rin sa lokal na pagsasanay ang built-in development server ng Flask, hindi para sa production. Huwag itong ilantad bilang pampublikong serbisyo; para sa deployment, sundin ang [gabay ng Flask para sa production](https://flask.palletsprojects.com/en/stable/deploying/).

## Ehersisyo - bumuo ng Flask app

Ngayon, maaari ka nang bumuo ng Flask app para tawagin ang iyong modelo at magbalik ng katulad na mga resulta, pero sa mas kaaya-ayang anyo.

1. Magsimula sa paggawa ng folder na tinatawag na **web-app** sa tabi ng _notebook.ipynb_ file kung saan nakalagay ang iyong _ufo-model.pkl_ file.

1. Gumawa ng tatlo pang folder sa folder na iyon: **static**, na may folder na **css** sa loob nito, at **templates**. Dapat ay mayroon ka na ngayong mga sumusunod na file at direktoryo:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Tingnan ang folder ng solusyon para makita ang tapos nang app

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Ang unang file na gagawin sa folder na _web-app_ ay ang **requirements.txt** file. Gaya ng _package.json_ sa isang JavaScript app, inililista ng file na ito ang mga dependency na kailangan ng app. Sa **requirements.txt** idagdag ang mga linyang ito:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Ngayon, patakbuhin ang file na ito sa pamamagitan ng pagpunta sa _web-app_:

    ```bash
    cd web-app
    ```

1. Sa iyong terminal, i-type ang `pip install`, para mai-install ang mga library na nakalista sa _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Ngayon, handa ka nang gumawa ng tatlo pang file para tapusin ang app:

    1. Gumawa ng **app.py** sa root na folder.
    2. Gumawa ng **index.html** sa _templates_ direktoryo.
    3. Gumawa ng **styles.css** sa _static/css_ direktoryo.

1. Buuin ang _styles.css_ file sa pamamagitan ng pagdaragdag ng ilang style:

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

1. Susunod, buuin ang _index.html_ file:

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

    Tingnan ang templating sa file na ito. Pansinin ang syntax na 'mustache' sa paligid ng mga variable na ibibigay ng app, gaya ng text ng prediksiyon: `{{}}`. Mayroon ding form na nagpapadala ng prediksiyon sa `/predict` route.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Sa `app.py` idagdag ang:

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

    > 💡 Tip: huwag paganahin ang debug mode para sa halimbawang ito. Para sa lokal na pag-aaral ang built-in server ng Flask, hindi para sa production hosting.

Kung patakbuhin mo ang `python app.py` o `python3 app.py` - magsisimula nang lokal ang iyong web server, at maaari kang sumagot sa isang maikling form para makuha ang sagot sa tanong mong bumabagabag kung saan nakita ang mga UFO!

Bago gawin iyon, tingnan muna ang mga bahagi ng `app.py`:

1. Una, nilo-load ang mga dependency at sinisimulan ang app.
1. Pagkatapos, ini-import ang modelo.
1. Pagkatapos, nire-render ang index.html sa home route.

Sa `/predict` route, ilang bagay ang nangyayari kapag ipinadala ang form:

1. Sinusuri ng app kung eksaktong isang value ang laman ng form para sa bawat pinangalanang field. Dapat nasa pagitan ng 1 at 60 ang mga segundo, alinsunod sa training data; dapat nasa pagitan ng -90 at 90 degree ang latitude, at nasa pagitan ng -180 at 180 degree ang longitude. Tinatanggap ang mga decimal value. Kung may nawawala, sobra, paulit-ulit, hindi numeriko, hindi finite, o wala sa pinapahintulutang saklaw na value, ibinabalik ang form na may paliwanag at HTTP status na `400` (bad request).
1. Inilalagay ang mga wastong value sa isang DataFrame na may iisang row at kaparehong mga pangalan at pagkakasunod-sunod ng column gaya ng training data: `Seconds`, `Latitude`, `Longitude`. Hindi binabago ng pagkakasunod-sunod ng isinumiteng form ang kahulugan ng mga feature.
2. Muling nire-render bilang nababasang text ang mga bansa na gusto nating ipakita, batay sa hinulaang country code, at ipinapadala ang value na iyon pabalik sa index.html para i-render sa template.

Medyo madali ang paggamit ng modelo sa ganitong paraan, sa pamamagitan ng Flask at isang pickled model. Ang pinakamahirap ay unawain kung ano ang anyo ng data na kailangang ipadala sa modelo para makakuha ng prediksiyon. Nakadepende iyon sa paraan ng pagsasanay sa modelo. Para makakuha ng prediksiyon mula sa modelong ito, kailangang magpasok ng tatlong data point.

Para subukan ang natapos na halimbawa, patakbuhin ang `python -m unittest discover -s solution/web-app -p test_app.py -v` mula sa direktoryo ng araling ito. Isinasagawa ng mga test ang mga Python cell ng notebook ng solusyon sa isang pansamantalang kopya, bumubuo ng sarili nilang modelo, at sinusuri ang mga wastong prediksiyon, pagkakasunod-sunod ng mga field, mga invalid na input, lokasyon ng modelo, at setting ng debug. Hindi nila ino-overwrite ang iyong modelo o ang notebook.

Sa isang propesyonal na sitwasyon, makikita mo kung gaano kahalaga ang mahusay na komunikasyon sa pagitan ng mga nagsasanay ng modelo at ng mga gumagamit nito sa isang web o mobile app. Sa kaso natin, iisang tao lang ito—ikaw!

---

## 🚀 Hamon

Sa halip na magtrabaho sa isang notebook at i-import ang modelo sa Flask app, maaari mong sanayin ang modelo mismo sa Flask app! Subukang i-convert ang iyong Python code sa notebook, marahil pagkatapos linisin ang iyong data, upang sanayin ang modelo mula mismo sa app sa isang route na tinatawag na `train`. Ano ang mga kalamangan at kahinaan ng pagsasagawa sa paraang ito?

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Pagbabalik-aral at Sariling Pag-aaral

Maraming paraan para bumuo ng web app na gagamit ng mga ML model. Gumawa ng listahan ng mga paraang magagamit mo ang JavaScript o Python para bumuo ng web app na gumagamit ng machine learning. Isaalang-alang ang arkitektura: dapat bang manatili ang modelo sa app o nasa cloud? Kung nasa cloud ito, paano mo ito maa-access? Gumuhit ng arkitektural na modelo para sa isang web solution na gumagamit ng ML.

## Takdang-aralin

[Subukan ang ibang modelo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->