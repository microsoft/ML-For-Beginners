# Sukurkite žiniatinklio programą, naudojančią ML modelį

Šioje pamokoje išmokysite ML modelį naudodami ne iš šio pasaulio duomenų rinkinį: _per pastarąjį šimtmetį pastebėtus NSO_, duomenys gauti iš NUFORC duomenų bazės.

Išmoksite:

- Kaip „supakuoti“ išmokytą modelį naudojant pickle
- Kaip naudoti šį modelį „Flask“ programoje

Toliau naudosime bloknotus duomenims išvalyti ir modeliui išmokyti, tačiau galite žengti dar vieną žingsnį ir išbandyti modelį, taip sakant, „laukinėje aplinkoje“ – žiniatinklio programoje.

Tam reikia sukurti žiniatinklio programą naudojant „Flask“.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Programos kūrimas

Yra keletas būdų kurti žiniatinklio programas, naudojančias mašininio mokymosi modelius. Jūsų žiniatinklio architektūra gali turėti įtakos tam, kaip išmokomas modelis. Įsivaizduokite, kad dirbate įmonėje, kurioje duomenų mokslo grupė išmokė modelį, kurį norima naudoti jūsų programoje.

### Į ką atsižvelgti

Turite užduoti daug klausimų:

- **Ar tai žiniatinklio, ar mobilioji programa?** Jei kuriate mobiliąją programą arba norite naudoti modelį daiktų interneto aplinkoje, galite naudoti [TensorFlow Lite](https://www.tensorflow.org/lite/) ir naudoti modelį „Android“ arba „iOS“ programoje.
- **Kur bus modelis?** Debesyje ar vietoje?
- **Darbas neprisijungus.** Ar programa turi veikti neprisijungus?
- **Kokia technologija buvo naudojama modeliui išmokyti?** Pasirinkta technologija gali turėti įtakos įrankiams, kuriuos turėsite naudoti.
    - **„TensorFlow“ naudojimas.** Pavyzdžiui, jei mokote modelį naudodami „TensorFlow“, ši ekosistema suteikia galimybę konvertuoti „TensorFlow“ modelį ir naudoti jį žiniatinklio programoje pasitelkus [TensorFlow.js](https://www.tensorflow.org/js/).
    - **„PyTorch“ naudojimas.** Jei kuriate modelį naudodami tokią biblioteką kaip [PyTorch](https://pytorch.org/), galite jį eksportuoti [ONNX](https://onnx.ai/) („Open Neural Network Exchange“) formatu ir naudoti „JavaScript“ žiniatinklio programose, kurios gali naudoti [„Onnx Runtime“](https://www.onnxruntime.ai/). Šią parinktį aptarsime būsimoje pamokoje, kurioje naudosime su „Scikit-learn“ išmokytą modelį.
    - **„Lobe.ai“ arba „Azure Custom Vision“ naudojimas.** Jei naudojate ML SaaS (programinės įrangos kaip paslaugos) sistemą, pavyzdžiui, [Lobe.ai](https://lobe.ai/) arba [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) modeliui išmokyti, tokio tipo programinė įranga suteikia galimybę eksportuoti modelį į daugelį platformų, įskaitant specialiai pritaikytos API, į kurią jūsų internetinė programa galėtų siųsti užklausas debesyje, kūrimą.

Taip pat galite sukurti visą „Flask“ žiniatinklio programą, kuri pati galėtų išmokyti modelį žiniatinklio naršyklėje. Tai taip pat galima atlikti naudojant „TensorFlow.js“ „JavaScript“ aplinkoje.

Kadangi dirbome su „Python“ pagrįstais bloknotais, panagrinėkime, kokius veiksmus reikia atlikti norint eksportuoti išmokytą modelį iš tokio bloknoto į formatą, kurį galėtų skaityti „Python“ sukurta žiniatinklio programa.

## Įrankiai

Šiai užduočiai atlikti reikia dviejų įrankių: „Flask“ ir „Pickle“; abu veikia su „Python“.

✅ Kas yra [Flask](https://palletsprojects.com/p/flask/)? Kūrėjų apibūdinama kaip „mikrostruktūra“, „Flask“ suteikia pagrindines žiniatinklio struktūrų funkcijas, naudojant „Python“ ir šablonų variklį žiniatinklio puslapiams kurti. Peržiūrėkite [šį „Learn“ modulį](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) ir pasipraktikuokite kurti su „Flask“.

✅ Kas yra [Pickle](https://docs.python.org/3/library/pickle.html)? „Pickle“ 🥒 yra „Python“ modulis, kuris serializuoja ir deserializuoja „Python“ objektų struktūrą. Kai modelį „supakuojate“ naudodami pickle, serializuojate arba supaprastinate jo struktūrą, kad galėtumėte jį naudoti žiniatinklyje. Būkite atsargūs: pickle iš esmės nėra saugus, todėl elkitės apdairiai, jei būsite paraginti „išpakuoti“ failą. Supakuoto failo plėtinys yra `.pkl`.

## Praktinė užduotis – išvalykite duomenis

Šioje pamokoje naudosite 80 000 NSO pastebėjimų duomenis, kuriuos surinko [NUFORC](https://nuforc.org) (Nacionalinis NSO pranešimų centras). Šiuose duomenyse pateikta įdomių NSO pastebėjimų aprašymų, pavyzdžiui:

- **Ilgo aprašymo pavyzdys.** „Naktį iš šviesos spindulio, apšvietusio žole apaugusį lauką, išnyra vyras ir bėga link „Texas Instruments“ automobilių stovėjimo aikštelės.“
- **Trumpo aprašymo pavyzdys.** „šviesos mus vijosi.“

Skaičiuoklėje [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) yra stulpelių apie `city`, `state` ir `country` pastebėjimo vietą, objekto `shape` ir jo `latitude` bei `longitude`.

Tuščiame [bloknote](notebook.ipynb) iš šios pamokos:

1. importuokite `pandas`, `matplotlib`ir `numpy` kaip darėte ankstesnėse pamokose, ir importuokite NSO skaičiuoklę. Galite peržiūrėti duomenų rinkinio pavyzdį:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Konvertuokite NSO duomenis į nedidelį duomenų kadrą su naujais pavadinimais. Patikrinkite unikalias reikšmes laukelyje `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Dabar galite sumažinti duomenų kiekį, kurį turėsime apdoroti: pašalinkite visas nulines reikšmes ir importuokite tik 1–60 sekundžių trukusius pastebėjimus:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importuokite „Scikit-learn“ `LabelEncoder` biblioteką, kad šalių tekstines reikšmes konvertuotumėte į skaičius:

    ✅ „LabelEncoder“ užkoduoja duomenis abėcėlės tvarka

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Jūsų duomenys turėtų atrodyti taip:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Praktinė užduotis – sukurkite modelį

Dabar galite pasiruošti mokyti modelį, padalydami duomenis į mokymo ir testavimo grupes.

1. Pasirinkite tris požymius, pagal kuriuos mokysite modelį, kaip savo X vektorių, o y vektorius bus `Country`. Norite galėti įvesti `Seconds`, `Latitude` ir `Longitude` bei gauti šalies ID.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Išmokykite modelį naudodami logistinę regresiją:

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

Tikslumas neblogas **(apie 95 %)**, kaip ir galima tikėtis, nes `Country` ir `Latitude/Longitude` yra susiję.

Sukurtas modelis nėra itin novatoriškas, nes turėtumėte galėti nustatyti `Country` pagal jo `Latitude` ir `Longitude`, tačiau tai gera praktinė užduotis: išmokyti modelį naudojant neapdorotus duomenis, kuriuos išvalėte ir eksportavote, o tada panaudoti šį modelį žiniatinklio programoje.

## Praktinė užduotis – „supakuokite“ modelį naudodami pickle

Dabar atėjo laikas _supakuoti naudojant pickle_ savo modelį! Tai galite padaryti keliomis kodo eilutėmis. Kai jis bus _supakuotas_, įkelkite supakuotą modelį ir patikrinkite jį naudodami pavyzdinį duomenų masyvą, kuriame pateiktos sekundžių, platumos ir ilgumos reikšmės,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Modelis grąžina **'3'**, tai Jungtinės Karalystės šalies kodas. Neįtikėtina 👽! 👽

Įkelkite tik tokį pickle failą, kurį sukūrėte patys arba gavote iš patikimo šaltinio: įkeliant pickle failą gali būti vykdomas „Python“ kodas. Modelį mokykite ir išsaugokite toje pačioje „Python“ aplinkoje, kurią naudojate su „Flask“, kad bibliotekų versijos sutaptų.

> **Tai laikykite vietine mokomąja demonstracija.** Programa nustato `debug=False`, tačiau „Flask“ integruotasis kūrimo serveris vis tiek skirtas vietinei praktikai, o ne produkcinei aplinkai. Neviešinkite jo kaip viešosios paslaugos; diegdami vadovaukitės [„Flask“ rekomendacijomis dėl produkcinės aplinkos](https://flask.palletsprojects.com/en/stable/deploying/).

## Praktinė užduotis – sukurkite „Flask“ programą

Dabar galite sukurti „Flask“ programą, kuri iškvies jūsų modelį ir grąžins panašius rezultatus, tik patrauklesniu vaizdiniu formatu.

1. Pradėkite sukurdami aplanką, pavadintą **web-app** šalia _notebook.ipynb_ failo, kuriame yra jūsų _ufo-model.pkl_ failas.

1. Tame aplanke sukurkite dar tris aplankus: **static**, su aplanku **css** jame ir **templates**. Dabar turėtumėte turėti šiuos failus ir katalogus:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Užbaigtos programos peržiūrą rasite sprendimo aplanke

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Pirmasis failas, kurį reikia sukurti _web-app_ aplanke, yra **requirements.txt** failas. Kaip ir _package.json_ „JavaScript“ programoje, šiame faile išvardijamos programai reikalingos priklausomybės. Faile **requirements.txt** įrašykite šias eilutes:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Dabar paleiskite šį failą, pereidami į katalogą _web-app_:

    ```bash
    cd web-app
    ```

1. Terminale įveskite `pip install`, kad įdiegtumėte bibliotekas, išvardytas faile _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Dabar galite sukurti dar tris failus, reikalingus programai užbaigti:

    1. Sukurkite **app.py** šakniniame kataloge.
    2. Sukurkite **index.html** kataloge _templates_ .
    3. Sukurkite **styles.css** kataloge _static/css_ .

1. Papildykite _styles.css_ failą keliais stiliais:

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

1. Tada papildykite _index.html_ failą:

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

    Peržiūrėkite šio failo šablonų sintaksę. Atkreipkite dėmesį į „ūsinių skliaustų“ sintaksę aplink kintamuosius, kuriuos pateiks programa, pavyzdžiui, prognozės tekstą: `{{}}`. Taip pat yra forma, kuri pateikia prognozės duomenis į `/predict` maršrutą.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Faile `app.py` pridėkite:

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

    > 💡 Patarimas: šiuo atveju išjunkite derinimo režimą. „Flask“ integruotasis serveris skirtas mokymuisi vietoje, o ne prieglobai produkcinėje aplinkoje.

Jei paleisite `python app.py` arba `python3 app.py` – žiniatinklio serveris paleidžiamas vietoje ir galite užpildyti trumpą formą, kad gautumėte atsakymą į jums rūpimą klausimą apie tai, kur buvo pastebėti NSO!

Prieš tai darydami peržiūrėkite dalis faile `app.py`:

1. Pirmiausia įkeliamos priklausomybės ir paleidžiama programa.
1. Tada importuojamas modelis.
1. Galiausiai pradiniame maršrute atvaizduojamas index.html.

Maršrute `/predict` atliekami keli veiksmai, kai pateikiama forma:

1. Programa patikrina, ar formoje yra tiksliai po vieną reikšmę kiekvienam įvardytam laukui. Sekundžių reikšmė turi būti nuo 1 iki 60, kaip ir mokymo duomenyse; platuma turi būti nuo -90 iki 90 laipsnių, o ilguma – nuo -180 iki 180 laipsnių. Dešimtainės reikšmės priimamos. Jei reikšmių trūksta, jos yra perteklinės, pasikartojančios, neskaitinės, nebaigtinės arba nepatenka į leistiną intervalą, forma grąžinama su paaiškinimu ir HTTP būsena `400` (neteisinga užklausa).
1. Tinkamos reikšmės įrašomos į vienos eilutės DataFrame su tokiais pačiais stulpelių pavadinimais ir ta pačia tvarka kaip mokymo duomenyse: `Seconds`, `Latitude`, `Longitude`. Pateiktų formos laukų tvarka požymių reikšmės nekeičia.
2. Norimos parodyti šalys pateikiamos kaip skaitomas tekstas, gautas iš prognozuoto šalies kodo, o ši reikšmė grąžinama į index.html ir atvaizduojama šablone.

Taip naudoti modelį su „Flask“ ir supakuotu pickle modeliu gana paprasta. Sunkiausia suprasti, kokios formos duomenis reikia pateikti modeliui, kad gautumėte prognozę. Tai priklauso nuo to, kaip modelis buvo mokomas. Šiam modeliui prognozei gauti reikia pateikti tris duomenų taškus.

Norėdami patikrinti užbaigtą pavyzdį, paleiskite `python -m unittest discover -s solution/web-app -p test_app.py -v` iš šios pamokos katalogo. Testai vykdo sprendimo bloknoto „Python“ kodo langelius laikinoje kopijoje, sugeneruoja savo modelį ir tikrina tinkamas prognozes, laukų tvarką, netinkamas įvestis, modelio vietą ir derinimo nustatymą. Jie neperrašo jūsų modelio ar bloknoto.

Profesinėje aplinkoje matyti, kad būtinas geras bendravimas tarp modelį mokančių žmonių ir tų, kurie jį naudoja žiniatinklio ar mobiliojoje programoje. Mūsų atveju tai vienas žmogus – jūs!

---

## 🚀 Iššūkis

Užuot dirbę užrašinėje ir importavę modelį į Flask programą, galite apmokyti modelį tiesiog Flask programoje! Pabandykite konvertuoti savo Python kodą užrašinėje, galbūt išvalę duomenis, kad apmokytumėte modelį pačioje programoje maršrute, pavadintame `train`. Kokie yra šio metodo privalumai ir trūkumai?

## [Paskaitos pabaigos testas](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Apžvalga ir savarankiškas mokymasis

Yra daug būdų sukurti žiniatinklio programą, naudojančią ML modelius. Sudarykite sąrašą būdų, kaip galėtumėte naudoti JavaScript arba Python žiniatinklio programai, išnaudojančiai mašininį mokymąsi, kurti. Apsvarstykite architektūrą: ar modelis turėtų likti programoje, ar veikti debesijoje? Jei pastaruoju atveju – kaip jį pasiektumėte? Nubraižykite taikomojo mašininio mokymosi žiniatinklio sprendimo architektūros modelį.

## Užduotis

[Išbandykite kitą modelį](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->