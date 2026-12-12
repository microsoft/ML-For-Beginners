# Webalkalmazás készítése egy ML-modell használatához

Ebben a leckében egy egészen különleges adathalmazon tanítasz be egy ML-modellt: _az elmúlt évszázad UFO-észlelései_, a NUFORC adatbázisából.

A következőket fogod megtanulni:

- Hogyan „pickle”-ölj egy betanított modellt
- Hogyan használj egy ilyen modellt egy Flask-alkalmazásban

Továbbra is jegyzetfüzeteket használunk az adatok tisztítására és a modell betanítására, de egy lépéssel tovább is mehetsz: kipróbálhatod a modellt „élesben”, vagyis egy webalkalmazásban.

Ehhez Flask használatával kell webalkalmazást készítened.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Alkalmazás készítése

Többféleképpen is készíthetünk olyan webalkalmazásokat, amelyek gépi tanulási modelleket használnak. A webalkalmazás architektúrája hatással lehet a modell betanításának módjára. Képzeld el, hogy egy olyan vállalatnál dolgozol, ahol az adattudományi csapat betanított egy modellt, amelyet neked kell használnod egy alkalmazásban.

### Megfontolandó szempontok

Számos kérdést kell feltenned:

- **Webalkalmazásról vagy mobilalkalmazásról van szó?** Ha mobilalkalmazást készítesz, vagy IoT-környezetben kell használnod a modellt, használhatod a [TensorFlow Lite-ot](https://www.tensorflow.org/lite/) és a modellt Android- vagy iOS-alkalmazásban használhatod.
- **Hol lesz a modell?** A felhőben vagy helyben?
- **Offline támogatás.** Offline is működnie kell az alkalmazásnak?
- **Milyen technológiával tanították be a modellt?** A választott technológia befolyásolhatja, milyen eszközökre lesz szükséged.
    - **TensorFlow használata.** Ha például TensorFlow segítségével tanítasz be egy modellt, az ökoszisztéma lehetővé teszi a TensorFlow-modell webalkalmazásban való használatra történő átalakítását a [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch használata.** Ha egy olyan könyvtár használatával készítesz modellt, mint a [PyTorch](https://pytorch.org/), exportálhatod [ONNX](https://onnx.ai/) (Open Neural Network Exchange) formátumba, így olyan JavaScript-alapú webalkalmazásokban használhatod, amelyek a [Onnx Runtime-ot](https://www.onnxruntime.ai/)használják. Ezt a lehetőséget egy későbbi leckében ismerjük meg egy Scikit-learnnel betanított modell kapcsán.
    - **Lobe.ai vagy Azure Custom Vision használata.** Ha egy ML SaaS- (szoftver mint szolgáltatás) rendszert használsz, például a [Lobe.ai-t](https://lobe.ai/) vagy az [Azure Custom Visiont](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) egy modell betanítására, az ilyen szoftverek számos platformra kínálnak exportálási lehetőséget, többek között egyéni API létrehozását is, amelyet az online alkalmazásod a felhőben hívhat meg.

Lehetőséged van arra is, hogy egy teljes Flask-webalkalmazást készíts, amely magában a webböngészőben képes betanítani a modellt. Ez JavaScript-környezetben, a TensorFlow.js használatával is megvalósítható.

Mivel mi Python-alapú jegyzetfüzetekkel dolgoztunk, nézzük meg, milyen lépésekkel exportálhatsz egy betanított modellt egy ilyen jegyzetfüzetből a Pythonban készített webalkalmazások által olvasható formátumba.

## Eszközök

Ehhez a feladathoz két eszközre van szükséged: Flaskra és Pickle-re. Mindkettő Pythonon fut.

✅ Mi az a [Flask](https://palletsprojects.com/p/flask/)? A készítői „mikrokeretrendszerként” határozzák meg. A Flask biztosítja a webes keretrendszerek alapvető funkcióit Python és egy sablonkezelő motor segítségével weboldalak létrehozásához. Nézd meg [ezt a Learn-modult](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) a Flaskkal való gyakorláshoz.

✅ Mi az a [Pickle](https://docs.python.org/3/library/pickle.html)? A Pickle 🥒 egy Python-modul, amely Python-objektumok szerkezetét szerializálja és visszaalakítja. Amikor „pickle”-ölsz egy modellt, szerializálod vagy kilapítod a szerkezetét, hogy a weben használhasd. Légy óvatos: a pickle önmagában nem biztonságos, ezért körültekintően járj el, ha egy fájl „unpickle”-ölésére kérnek. A pickle-ölt fájl kiterjesztése `.pkl`.

## Gyakorlat – tisztítsd meg az adatokat

Ebben a leckében 80 000 UFO-észlelés adataival dolgozol, amelyeket a [NUFORC](https://nuforc.org) ((National UFO Reporting Center))gyűjtött össze. Az adatok között érdekes leírások is találhatók az UFO-észlelésekről, például:

- **Hosszú leírás példa.** „Egy férfi kilép az éjszaka egy füves mezőre vetülő fénysugárból, majd a Texas Instruments parkolója felé fut.”
- **Rövid leírás példa.** „A fények üldöztek minket.”

A [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) táblázat az alábbiakról tartalmaz oszlopokat: `city`, `state` és `country` az észlelés helye, az objektum `shape` valamint annak `latitude` és `longitude`.

Az üres [jegyzetfüzetben](notebook.ipynb) amely ehhez a leckéhez tartozik:

1. importáld a `pandas`, `matplotlib`-t, valamint a `numpy` korábbi leckékhez hasonlóan, majd importáld az UFO-k táblázatát. Megtekinthetsz egy mintát az adathalmazból:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Alakítsd át az UFO-adatokat egy kisebb adatkeretté, új oszlopnevekkel. Ellenőrizd az egyedi értékeket a `Country` mezőben.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Most csökkentheted a feldolgozandó adatok mennyiségét úgy, hogy eldobod a hiányzó értékeket, és csak az 1–60 másodpercig tartó észleléseket importálod:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importáld a Scikit-learn `LabelEncoder` könyvtárát, hogy a szöveges országértékeket számokká alakítsd:

    ✅ A LabelEncoder ábécésorrendben kódolja az adatokat

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Az adatoknak így kell kinézniük:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Gyakorlat – készítsd el a modellt

Most már felkészülhetsz a modell betanítására az adatok betanító- és tesztcsoportra osztásával.

1. Válaszd ki a betanításhoz használni kívánt három jellemzőt X vektorként; az y vektor pedig a `Country`lesz. Olyan modellt szeretnél, amelynek megadható `Seconds`, `Latitude` és `Longitude` értékként, majd visszaad egy országazonosítót.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Tanítsd be a modellt logisztikus regresszióval:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

A pontosság nem rossz **(körülbelül 95%)**, ami nem meglepő, hiszen a `Country` és a `Latitude/Longitude` korrelálnak.

Az általad létrehozott modell nem túl forradalmi, hiszen egy `Country` következtetni lehet a `Latitude` és a `Longitude`alapján, de jó gyakorlat kipróbálni a nyers adatokból történő betanítást: tisztítsd meg és exportáld az adatokat, majd használd a modellt egy webalkalmazásban.

## Gyakorlat – „pickle”-öld a modelledet

Most itt az ideje, hogy _pickle-öld_ a modelledet! Néhány sor kóddal megteheted. Miután _pickle-ölted,_, töltsd be a pickle-ölt modellt, és teszteld egy olyan mintatömbbel, amely a másodpercek, a földrajzi szélesség és a hosszúság értékeit tartalmazza.

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

A modell ezt adja vissza: **'3'**, ez az Egyesült Királyság országkódja. Vad!! 👽

Csak olyan pickle-fájlt tölts be, amelyet te hoztál létre, vagy megbízható forrásból szereztél be: a pickle betöltése Python-kódot hajthat végre. A modellt ugyanabban a Python-környezetben tanítsd be és mentsd el, amelyet a Flaskhoz használsz, hogy a könyvtárverziók megegyezzenek.

## Gyakorlat – készíts Flask-alkalmazást

Most már készíthetsz egy Flask-alkalmazást, amely meghívja a modelledet, és hasonló eredményeket ad vissza, de esztétikusabb formában.

1. Kezdésként hozz létre egy **web-app** mappát a _notebook.ipynb_ fájl mellett, ahol az _ufo-model.pkl_ fájl található.

1. Hozz létre ebben a mappában még három mappát: **static**, és benne egy **css** nevű mappát, valamint egy **templates**. mappát. Most a következő fájloknak és könyvtáraknak kell rendelkezésedre állniuk:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ A kész alkalmazás megtekintéséhez nézd meg a megoldás mappáját

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Az első létrehozandó fájl a _web-app_ mappában a **requirements.txt** fájl. A JavaScript-alkalmazásokban használt _package.json_ fájlhoz hasonlóan ez sorolja fel az alkalmazáshoz szükséges függőségeket. A **requirements.txt** fájlba írd be a következő sorokat:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Most futtasd ezt a fájlt úgy, hogy belépsz a _web-app_:

    ```bash
    cd web-app
    ```

1. mappába, majd a terminálban írd be a `pip install`parancsot _a requirements.txt fájlban felsorolt könyvtárak telepítéséhez._:

    ```bash
    pip install -r requirements.txt
    ```

1. Most már készen állsz arra, hogy létrehozd az alkalmazás befejezéséhez szükséges további három fájlt:

    1. Hozd létre az **app.py** fájlt a gyökérkönyvtárban.
    2. Hozd létre az **index.html** fájlt a _templates_ könyvtárban.
    3. Hozd létre a **styles.css** fájlt a _static/css_ könyvtárban.

1. Egészítsd ki a _styles.css_ fájlt néhány stílussal:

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

1. Ezután egészítsd ki az _index.html_ fájlt:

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

    Nézd meg a fájl sablonkezelését. Figyeld meg az alkalmazás által megadott változókat, például az előrejelzés szövegét körülvevő „bajusz” szintaxist: `{{}}`. Emellett egy űrlap is elküldi az előrejelzést a `/predict` útvonalra.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Az `app.py` fájlba ezt írd:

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

    > 💡 Tipp: ennél a példánál hagyd kikapcsolva a hibakeresési módot. A Flask beépített szervere helyi tanulásra való, nem éles üzemű tárhelyként.

Ha futtatod a `python app.py` vagy a `python3 app.py` parancsot, elindul a webszervered helyben, és kitölthetsz egy rövid űrlapot, hogy választ kapj arra az égető kérdésedre, hol észleltek UFO-kat!

Mielőtt ezt megtennéd, nézd meg az `app.py`:

1. Először betöltődnek a függőségek, és elindul az alkalmazás.
1. Ezután importálódik a modell.
1. Végül az index.html megjelenik a kezdő útvonalon.

A `/predict` útvonalon az űrlap elküldésekor több dolog történik:

1. Az alkalmazás ellenőrzi, hogy az űrlap minden megnevezett mezőhöz pontosan egy értéket tartalmaz-e. A másodperc értékének 1 és 60 közé kell esnie, a betanítási adatoknak megfelelően; a földrajzi szélességnek -90 és 90 fok, a hosszúságnak pedig -180 és 180 fok közé kell esnie. Tizedes értékek is megadhatók. Hiányzó, többlet-, ismétlődő, nem numerikus, nem véges vagy tartományon kívüli értékek esetén az alkalmazás magyarázattal együtt újra megjeleníti az űrlapot, és HTTP-állapotként ezt adja vissza: `400` (hibás kérés).
1. Az érvényes értékek egyetlen sorból álló DataFrame-be kerülnek, a betanítási adatokkal azonos oszlopnevekkel és -sorrenddel: `Seconds`, `Latitude`, `Longitude`. Az űrlap elküldött mezőinek sorrendje nem változtatja meg a jellemzők jelentését.
2. A megjeleníteni kívánt országok a becsült országkódjuk alapján olvasható szöveggé alakulnak, majd ez az érték visszakerül az index.html fájlba, hogy a sablon megjeleníthesse.

Egy modell ilyen módon, Flaskkal és pickle-ölt modellel történő használata viszonylag egyszerű. A legnehezebb megérteni, milyen alakú adatot kell átadni a modellnek ahhoz, hogy előrejelzést adjon. Ez teljes mértékben a modell betanításának módjától függ. Ennél a modellnél három adatpontot kell megadni az előrejelzéshez.

A kész példa ellenőrzéséhez futtasd a `python -m unittest discover -s solution/web-app -p test_app.py -v` parancsot a leckéhez tartozó könyvtárból. A tesztek a megoldás jegyzetfüzetének Python-celláit egy ideiglenes másolatban hajtják végre, létrehozzák a saját modelljüket, és ellenőrzik az érvényes előrejelzéseket, a mezők sorrendjét, az érvénytelen bemeneteket, a modell helyét és a hibakeresési beállítást. Nem írják felül a modelledet vagy a jegyzetfüzetet.

Professzionális környezetben láthatod, mennyire fontos a megfelelő kommunikáció a modellt betanító és azt webes vagy mobilalkalmazásban felhasználó emberek között. A mi esetünkben ez egyetlen személy: te!

---

## 🚀 Kihívás

Ahelyett, hogy jegyzetfüzetben dolgoznál, majd importálnád a modellt a Flask-alkalmazásba, közvetlenül a Flask-alkalmazásban is betaníthatnád a modellt.! Próbáld meg átalakítani a jegyzetfüzetben lévő Python-kódodat – akár az adatok megtisztítása után –, hogy az alkalmazáson belül tanítsd be a modellt egy `train`nevű útvonalon. Milyen előnyei és hátrányai vannak ennek a módszernek?

## [Óra utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Áttekintés és önálló tanulás

Számos módja van annak, hogy webalkalmazást készítsünk ML-modellek használatához. Készíts listát arról, hogyan használhatnád a JavaScriptet vagy a Pythont egy gépi tanulást hasznosító webalkalmazás létrehozásához. Gondold át az architektúrát: maradjon a modell az alkalmazásban, vagy működjön a felhőben? Ha az utóbbi, hogyan férnél hozzá? Rajzold fel egy alkalmazott ML-megoldás webes architektúráját.

## Feladat

[Próbálj ki egy másik modellt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->