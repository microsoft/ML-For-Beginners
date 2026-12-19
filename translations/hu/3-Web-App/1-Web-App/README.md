# Webalkalmazás készítése egy ML-modell használatához

Ebben a leckében egy igazán különleges adathalmazon tanítasz be egy ML-modellt: _az elmúlt évszázadban észlelt UFO-król_, a NUFORC adatbázisából.

Ezeket fogod megtanulni:

- Hogyan „pickle”-ölj egy betanított modellt
- Hogyan használd a modellt egy Flask-alkalmazásban

Továbbra is notebookokat használunk az adatok tisztítására és a modell betanítására, de egy lépéssel tovább is mehetsz, és kipróbálhatod, milyen egy modellt „élesben”, vagyis egy webalkalmazásban használni.

Ehhez Flask segítségével kell webalkalmazást készítened.

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Alkalmazás készítése

Többféleképpen is készíthetsz webalkalmazást gépi tanulási modellek használatához. A webes architektúra befolyásolhatja, hogyan tanítod be a modellt. Képzeld el, hogy egy olyan vállalatnál dolgozol, ahol az adattudományi csoport betanított egy modellt, amelyet neked kell használnod egy alkalmazásban.

### Megfontolandó szempontok

Számos kérdést kell feltenned:

- **Webalkalmazásról vagy mobilalkalmazásról van szó?** Ha mobilalkalmazást készítesz, vagy IoT-környezetben kell használnod a modellt, használhatod a [TensorFlow Lite](https://www.tensorflow.org/lite/) és a modellt egy Android- vagy iOS-alkalmazásban használhatod.
- **Hol lesz a modell?** A felhőben vagy helyben?
- **Offline támogatás.** Offline módban is működnie kell az alkalmazásnak?
- **Milyen technológiával tanították be a modellt?** A választott technológia befolyásolhatja, milyen eszközöket kell használnod.
    - **TensorFlow használata.** Ha például TensorFlow-val tanítasz be egy modellt, az ökoszisztéma lehetőséget ad arra, hogy a TensorFlow-modellt webalkalmazásban való használatra alakítsd át a következő segítségével: [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch használata.** Ha olyan könyvtárral készítesz modellt, mint például a [PyTorch](https://pytorch.org/), lehetőséged van exportálni [ONNX](https://onnx.ai/) (Open Neural Network Exchange) formátumban, hogy olyan JavaScript-alapú webalkalmazásokban használd, amelyek a következőt alkalmazzák: [Onnx Runtime](https://www.onnxruntime.ai/). Ezt a lehetőséget egy későbbi leckében vizsgáljuk meg egy Scikit-learnnel betanított modell esetében.
    - **Lobe.ai vagy Azure Custom Vision használata.** Ha ML SaaS- (Szoftver mint szolgáltatás) rendszert használsz, például a következőt: [Lobe.ai](https://lobe.ai/) vagy [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) modell betanítására, az ilyen szoftverek lehetővé teszik a modell számos platformra történő exportálását, többek között egy egyedi API létrehozását is, amelyet az online alkalmazásod a felhőben érhet el.

Arra is lehetőséged van, hogy olyan teljes Flask-webalkalmazást készíts, amely magában a webböngészőben tanítja be a modellt. Ez JavaScript-környezetben, a TensorFlow.js segítségével is megvalósítható.

A mi esetünkben, mivel Python-alapú notebookokkal dolgoztunk, nézzük meg, milyen lépésekkel exportálhatsz egy betanított modellt egy ilyen notebookból olyan formátumba, amelyet egy Pythonban készített webalkalmazás be tud olvasni.

## Eszközök

Ehhez a feladathoz két eszközre van szükséged: a Flaskre és a Pickle-re, amelyek mindketten Pythonban futnak.

✅ Mi az a [Flask](https://palletsprojects.com/p/flask/)? Készítői „mikrokeretrendszerként” határozzák meg; a Flask a webes keretrendszerek alapvető funkcióit nyújtja Pythonban, valamint sablonmotort biztosít weboldalak készítéséhez. Nézd meg ezt: [Learn-modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) hogy gyakorold a Flask használatát.

✅ Mi az a [Pickle](https://docs.python.org/3/library/pickle.html)? A Pickle 🥒 egy Python-modul, amely Python-objektumok szerkezetének szerializálására és deszerializálására szolgál. Amikor „pickle”-ölsz egy modellt, szerializálod, vagyis kilapítod a szerkezetét, hogy a weben használhasd. Vigyázz: a pickle önmagában nem biztonságos, ezért légy óvatos, ha egy fájl „un-pickle”-ölésére kérnek. A pickle-ölt fájl kiterjesztése `.pkl`.

## Gyakorlat – az adatok tisztítása

Ebben a leckében a 80 000 UFO-észlelés adatait fogod használni, amelyeket a következő gyűjtött össze: [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Az adatok között érdekes UFO-észlelési leírások is találhatók, például:

- **Hosszú leírás példa.** „Egy férfi lép elő az éjszaka egy füves mezőre vetülő fénysugárból, majd a Texas Instruments parkolója felé fut.”
- **Rövid leírás példa.** „A fények üldöztek minket.”

A [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) táblázat oszlopokat tartalmaz a következőkről: `city`, `state` és `country` az észlelés helyéről, az objektum `shape` és a `latitude` valamint `longitude`.

Az üres [notebookban](notebook.ipynb) ebben a leckében találod:

1. importáld `pandas`, `matplotlib`, majd `numpy` az előző leckékhez hasonlóan importáld az ufos táblázatot. Megnézhetsz egy mintát az adathalmazból:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Alakítsd át az ufos adatokat egy kis méretű, új oszlopnevekkel ellátott DataFrame-mé. Ellenőrizd az egyedi értékeket a következő mezőben: `Country` mezőben.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Most csökkentheted a feldolgozandó adatok mennyiségét azzal, hogy eldobod a null értékeket, és csak az 1–60 másodperc közötti észleléseket importálod:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importáld a Scikit-learn `LabelEncoder` könyvtárát, amely a szöveges országértékeket számokká alakítja:

    ✅ A LabelEncoder ábécésorrend szerint kódolja az adatokat

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Az adataidnak így kell kinézniük:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Gyakorlat – a modell összeállítása

Most már felkészülhetsz a modell betanítására az adatok betanító- és tesztcsoportra osztásával.

1. Válaszd ki azt a három jellemzőt, amelyre betanítod a modellt az X vektorban; az y vektor pedig a `Country`lesz. Azt szeretnéd, hogy meg lehessen adni a `Seconds`, `Latitude` és a `Longitude` értékét, és az eredményként egy országazonosítót kapj.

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
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

A pontosság nem rossz **(körülbelül 95%)**, ami nem meglepő, hiszen a `Country` és a `Latitude/Longitude` összefüggnek.

Az általad létrehozott modell nem túl forradalmi, hiszen ki kellene tudnod következtetni egy `Country` értéket az `Latitude` és a `Longitude`alapján, de jó gyakorlat kipróbálni a nyers adatokból történő betanítást: megtisztítani és exportálni az adatokat, majd ezt a modellt egy webalkalmazásban használni.

## Gyakorlat – a modell „pickle”-ölése

Most itt az ideje, hogy _pickle-öld_ a modelledet! Ezt néhány kódsorral megteheted. Miután _pickle-ölted,_, töltsd be a pickle-ölt modellt, majd teszteld egy olyan mintaadattömbbel, amely másodperc-, szélességi és hosszúsági értékeket tartalmaz,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

A modell ezt adja vissza: **'3'**, vagyis az Egyesült Királyság országkódját. Érdekes! 👽! 👽

Csak olyan pickle-fájlt tölts be, amelyet te hoztál létre, vagy megbízható forrásból szereztél: egy pickle betöltése Python-kódot hajthat végre. A modellt ugyanabban a Python-környezetben tanítsd be és mentsd el, amelyet a Flaskhez használsz, hogy a könyvtárverziók egyezzenek.

> **Ez maradjon helyi tanulási bemutató.** Az alkalmazás beállítja a `debug=False`értékét, de a Flask beépített fejlesztői szervere továbbra is csak helyi gyakorlásra való, éles környezetben nem használható. Ne tedd nyilvánosan elérhető szolgáltatássá; telepítéshez kövesd a [Flask éles környezetre vonatkozó útmutatóját](https://flask.palletsprojects.com/en/stable/deploying/).

## Gyakorlat – Flask-alkalmazás készítése

Most már készíthetsz egy Flask-alkalmazást, amely meghívja a modellt, és hasonló eredményeket ad vissza, de sokkal tetszetősebb formában.

1. Kezdésként hozz létre egy **web-app** nevű mappát a következő _notebook.ipynb_ fájlja mellett, amelyben az _ufo-model.pkl_ fájl található.

1. Ebben a mappában hozz létre még három mappát: **static**, benne egy **css** nevű mappával, valamint egy **templates**. mappával. Ekkor a következő fájlokkal és mappákkal kell rendelkezned:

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

1. A létrehozandó első fájl a _web-app_ mappában a **requirements.txt** fájl. A JavaScript-alkalmazásokban használt _package.json_ fájlhoz hasonlóan ez tartalmazza az alkalmazás függőségeit. A **requirements.txt** fájlba a következő sorokat írd:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Most futtasd ezt a fájlt úgy, hogy a _web-app_:

    ```bash
    cd web-app
    ```

1. mappába lépsz, majd a terminálba írd be a következőt: `pip install`, hogy telepítsd a következőben felsorolt könyvtárakat: _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Most már létrehozhatsz még három fájlt az alkalmazás befejezéséhez:

    1. Hozd létre az **app.py** fájlt a gyökérmappában.
    2. Hozd létre az **index.html** fájlt a _templates_ mappában.
    3. Hozd létre a **styles.css** fájlt a _static/css_ mappában.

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

    Nézd meg a fájlban használt sablonokat. Figyeld meg a „mustache” szintaxist az alkalmazás által megadott változók körül, például az előrejelzés szövegénél: `{{}}`. Van egy űrlap is, amely egy előrejelzést küld a következő `/predict` útvonalra.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. A következő fájlban: `app.py` add hozzá:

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

    > 💡 Tipp: ennél a példánál hagyd kikapcsolva a hibakeresési módot. A Flask beépített szervere helyi tanulásra való, nem éles üzemeltetésre.

Ha futtatod a `python app.py` vagy a `python3 app.py` parancsot, helyben elindul a webszervered, és kitölthetsz egy rövid űrlapot, hogy választ kapj arra az égető kérdésedre, hol észleltek UFO-kat!

Mielőtt ezt megtennéd, nézd meg a következő részeket: `app.py`:

1. Először betöltődnek a függőségek, és elindul az alkalmazás.
1. Ezután a modell importálódik.
1. Végül az index.html megjelenik a kezdő útvonalon.

A következő `/predict` útvonalon több dolog is történik, amikor elküldik az űrlapot:

1. Az alkalmazás ellenőrzi, hogy az űrlap pontosan egy értéket tartalmaz-e minden megnevezett mezőhöz. A másodpercértéknek 1 és 60 közé kell esnie, a betanítóadatoknak megfelelően; a szélességnek -90 és 90 fok közé, a hosszúságnak pedig -180 és 180 fok közé kell esnie. A tizedes értékek elfogadottak. Hiányzó, többlet-, ismétlődő, nem numerikus, nem véges vagy tartományon kívüli érték esetén az alkalmazás magyarázattal együtt jeleníti meg újra az űrlapot, és HTTP-állapotként a következőt adja vissza: `400` (hibás kérés).
1. Az érvényes értékek egyetlen sorból álló DataFrame-be kerülnek, amelynek oszlopnevei és sorrendje megegyezik a betanítóadatokéval: `Seconds`, `Latitude`, `Longitude`. Az űrlapon megadott értékek sorrendje nem változtatja meg a jellemzők jelentését.
2. A megjeleníteni kívánt országokat az előre jelzett országkódjuk alapján olvasható szöveggé alakítjuk, majd ezt az értéket visszaküldjük az index.html fájlnak, hogy a sablon megjelenítse.

Egy modell ilyen módon, Flaskkel és egy pickle-ölt modellel történő használata viszonylag egyszerű. A legnehezebb megérteni, milyen alakú adatokat kell elküldeni a modellnek az előrejelzéshez. Ez teljes mértékben attól függ, hogyan tanították be a modellt. Ennél a modellnél három adatpontot kell megadni az előrejelzéshez.

A kész példa ellenőrzéséhez futtasd a következőt: `python -m unittest discover -s solution/web-app -p test_app.py -v` a lecke mappájából. A tesztek egy ideiglenes másolatban végrehajtják a megoldáshoz tartozó notebook Python-celláit, létrehozzák a saját modelljüket, majd ellenőrzik az érvényes előrejelzéseket, a mezők sorrendjét, az érvénytelen bemeneteket, a modell helyét és a hibakeresési beállítást. Nem írják felül sem a modelledet, sem a notebookot.

Professzionális környezetben láthatod, mennyire fontos a megfelelő kommunikáció a modellt betanítók és a webes vagy mobilalkalmazásban felhasználók között. A mi esetünkben csak egyetlen emberről van szó: rólad!

---

## 🚀 Kihívás

Ahelyett, hogy egy notebookban dolgoznál, majd importálnád a modellt a Flask-alkalmazásba, közvetlenül a Flask-alkalmazáson belül is betaníthatod a modellt! Próbáld meg átalakítani a notebookban lévő Python-kódodat, például az adatok megtisztítása után, hogy az alkalmazáson belül, egy `train`nevű útvonalon tanítsd be a modellt. Milyen előnyei és hátrányai vannak ennek a módszernek?

## [Előadás utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ismétlés és önálló tanulás

Számos módja van annak, hogy webalkalmazást készítsünk ML-modellek használatához. Készíts listát arról, hogy milyen módokon használhatnád a JavaScriptet vagy a Pythont egy gépi tanulást hasznosító webalkalmazás létrehozásához. Gondold át az architektúrát: maradjon a modell az alkalmazásban, vagy kerüljön a felhőbe? Ha az utóbbi, hogyan férnél hozzá? Rajzold fel egy alkalmazott gépi tanulási megoldást használó webalkalmazás architektúráját.

## Feladat

[Próbálj ki egy másik modellt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->