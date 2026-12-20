# Een webapp bouwen om een ML-model te gebruiken

In deze les train je een ML-model met een dataset die niet van deze wereld is: _UFO-waarnemingen van de afgelopen eeuw_, afkomstig uit de database van NUFORC.

Je leert:

- Hoe je een getraind model kunt 'picken'
- Hoe je dat model in een Flask-app gebruikt

We blijven notebooks gebruiken om gegevens op te schonen en ons model te trainen, maar je kunt nog een stap verder gaan door een model als het ware 'in het wild' te gebruiken: in een webapp.

Hiervoor moet je een webapp bouwen met Flask.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Een app bouwen

Er zijn verschillende manieren om webapps te bouwen die machinelearningmodellen gebruiken. Je webarchitectuur kan van invloed zijn op de manier waarop je model wordt getraind. Stel je voor dat je bij een bedrijf werkt waar de datawetenschapsgroep een model heeft getraind dat jij in een app moet gebruiken.

### Aandachtspunten

Je moet jezelf veel vragen stellen:

- **Is het een webapp of een mobiele app?** Als je een mobiele app bouwt of het model in een IoT-context moet gebruiken, kun je [TensorFlow Lite](https://www.tensorflow.org/lite/) gebruiken om het model in een Android- of iOS-app te gebruiken.
- **Waar komt het model te staan?** In de cloud of lokaal?
- **Offline-ondersteuning.** Moet de app offline kunnen werken?
- **Welke technologie is gebruikt om het model te trainen?** De gekozen technologie kan van invloed zijn op de tools die je moet gebruiken.
    - **TensorFlow gebruiken.** Als je bijvoorbeeld een model traint met TensorFlow, biedt dat ecosysteem de mogelijkheid om een TensorFlow-model om te zetten voor gebruik in een webapp met [TensorFlow.js](https://www.tensorflow.org/js/).
    - **PyTorch gebruiken.** Als je een model bouwt met een bibliotheek zoals [PyTorch](https://pytorch.org/), kun je het exporteren in het [ONNX](https://onnx.ai/) (Open Neural Network Exchange-) formaat voor gebruik in JavaScript-webapps die [Onnx Runtime](https://www.onnxruntime.ai/)kunnen gebruiken. Deze optie komt in een toekomstige les aan bod voor een model dat met Scikit-learn is getraind.
    - **Lobe.ai of Azure Custom Vision gebruiken.** Als je een ML-SaaS (Software as a Service) -systeem gebruikt, zoals [Lobe.ai](https://lobe.ai/) of [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) om een model te trainen, biedt dit soort software mogelijkheden om het model naar veel platforms te exporteren, waaronder het bouwen van een aangepaste API die je online toepassing in de cloud kan aanroepen.

Je kunt ook een volledige Flask-webapp bouwen die het model zelf in een webbrowser kan trainen. Dit kan ook met TensorFlow.js in een JavaScript-context.

Voor onze doeleinden verkennen we, omdat we met notebooks op basis van Python hebben gewerkt, de stappen die je moet volgen om een getraind model vanuit zo'n notebook te exporteren naar een indeling die een met Python gebouwde webapp kan lezen.

## Hulpmiddelen

Voor deze taak heb je twee hulpmiddelen nodig: Flask en Pickle. Beide werken met Python.

✅ Wat is [Flask](https://palletsprojects.com/p/flask/)? Flask wordt door de makers een 'microframework' genoemd en biedt de basisfuncties van webframeworks met Python en een template-engine om webpagina's te bouwen. Bekijk [deze Learn-module](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) om te oefenen met het bouwen met Flask.

✅ Wat is [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 is een Python-module die een objectstructuur van Python serialiseert en deserialiseert. Wanneer je een model 'pickelt', serialiseer je de structuur of maak je die plat voor gebruik op het web. Let op: pickle is niet inherent veilig, dus wees voorzichtig als je wordt gevraagd een bestand te 'un-picklen'. Een gepickeld bestand heeft de extensie `.pkl`.

## Oefening - je gegevens opschonen

In deze les gebruik je gegevens van 80.000 UFO-waarnemingen, verzameld door [NUFORC](https://nuforc.org) (het National UFO Reporting Center). Deze gegevens bevatten enkele interessante beschrijvingen van UFO-waarnemingen, bijvoorbeeld:

- **Lange voorbeeldbeschrijving.** "Een man komt tevoorschijn uit een lichtstraal die 's nachts op een grasveld schijnt, en rent naar de parkeerplaats van Texas Instruments".
- **Korte voorbeeldbeschrijving.** "de lichten achtervolgden ons".

Het [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) spreadsheet bevat kolommen over de `city`, `state` en `country` locatie van de waarneming, het `shape` en de `latitude` en `longitude`.

Open in het lege [notebook](notebook.ipynb) dat bij deze les is opgenomen:

1. importeer `pandas`, `matplotlib`, en `numpy` zoals je in eerdere lessen hebt gedaan, en importeer het UFO-spreadsheet. Je kunt een voorbeeld van een dataset bekijken:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Zet de UFO-gegevens om naar een kleine dataframe met nieuwe kolomnamen. Controleer de unieke waarden in het `Country` -veld.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nu kun je de hoeveelheid gegevens waarmee we moeten werken beperken door alle nullwaarden te verwijderen en alleen waarnemingen van 1 tot 60 seconden te importeren:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importeer de `LabelEncoder` -bibliotheek van Scikit-learn om de tekstwaarden voor landen om te zetten in getallen:

    ✅ LabelEncoder codeert gegevens alfabetisch

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Je gegevens zouden er zo uit moeten zien:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Oefening - je model bouwen

Nu kun je je voorbereiden op het trainen van een model door de gegevens op te splitsen in een trainingsgroep en een testgroep.

1. Selecteer de drie kenmerken waarop je wilt trainen als je X-vector; de y-vector is de `Country`. Je wilt kunnen invoeren `Seconds`, `Latitude` en `Longitude` en een land-ID als resultaat krijgen.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Train je model met logistische regressie:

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

De nauwkeurigheid is niet slecht **(ongeveer 95%)**, wat niet verrassend is, omdat `Country` en `Latitude/Longitude` met elkaar samenhangen.

Het model dat je hebt gemaakt is niet erg revolutionair, want je zou een `Country` kunnen afleiden uit de `Latitude` en `Longitude`, maar het is een goede oefening om een model te trainen met ruwe gegevens die je hebt opgeschoond en geëxporteerd, en dit model vervolgens in een webapp te gebruiken.

## Oefening - je model 'picken'

Nu is het tijd om je model te _picklen_ model! Dat kan met een paar regels code. Zodra het is _gepickled_, laad je het gepickelde model en test je het met een voorbeeldarray met waarden voor seconden, breedtegraad en lengtegraad,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Het model retourneert **'3'**, wat de landcode voor het VK is. Bizar! 👽

Laad alleen een pickle-bestand dat je zelf hebt gemaakt of van een vertrouwde bron hebt gekregen: bij het laden van een pickle-bestand kan Python-code worden uitgevoerd. Train en sla het model op in dezelfde Python-omgeving die je voor Flask gebruikt, zodat de bibliotheekversies overeenkomen.

> **Gebruik dit alleen als lokale leer-demo.** De app stelt `debug=False`in, maar de ingebouwde ontwikkelserver van Flask is nog steeds bedoeld voor lokaal oefenen, niet voor productie. Stel de server niet bloot als openbare service; volg voor implementatie de [productierichtlijnen van Flask](https://flask.palletsprojects.com/en/stable/deploying/).

## Oefening - een Flask-app bouwen

Nu kun je een Flask-app bouwen die je model aanroept en vergelijkbare resultaten teruggeeft, maar dan op een visueel aantrekkelijkere manier.

1. Maak eerst een map met de naam **web-app** naast het _notebook.ipynb_ -bestand waarin je _ufo-model.pkl_ -bestand staat.

1. Maak in die map nog drie mappen aan: **static**, met daarin een map **css** en **templates**. Je zou nu de volgende bestanden en mappen moeten hebben:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Raadpleeg de oplossingenmap om te zien hoe de voltooide app eruitziet

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Het eerste bestand dat je in de map _web-app_ maakt, is het bestand **requirements.txt** . Net als _package.json_ in een JavaScript-app bevat dit bestand de afhankelijkheden die de app nodig heeft. Voeg in **requirements.txt** de volgende regels toe:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Voer dit bestand nu uit door naar _web-app_:

    ```bash
    cd web-app
    ```

1. te navigeren en in je terminal `pip install`te typen om de bibliotheken in _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. te installeren. Nu kun je nog drie bestanden maken om de app af te ronden:

    1. Maak **app.py** aan in de hoofdmap.
    2. Maak **index.html** aan in de map _templates_ .
    3. Maak **styles.css** aan in de map _static/css_ .

1. Vul het bestand _styles.css_ aan met een paar stijlen:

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

1. Vul vervolgens het bestand _index.html_ aan:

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

    Bekijk de templating in dit bestand. Let op de 'mustache'-syntaxis rond variabelen die door de app worden aangeleverd, zoals de voorspellingstekst: `{{}}`. Er is ook een formulier dat een voorspelling naar de route `/predict` verstuurt.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Voeg in `app.py` het volgende toe:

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

    > 💡 Tip: houd de debugmodus voor dit voorbeeld uitgeschakeld. De ingebouwde server van Flask is bedoeld om lokaal mee te leren, niet voor hosting in productie.

Als je `python app.py` of `python3 app.py` uitvoert, start je webserver lokaal op en kun je een kort formulier invullen om antwoord te krijgen op de prangende vraag waar UFO's zijn waargenomen!

Bekijk voordat je dat doet de onderdelen van `app.py`:

1. Eerst worden de afhankelijkheden geladen en start de app.
1. Daarna wordt het model geïmporteerd.
1. Vervolgens wordt index.html weergegeven op de home-route.

Op de `/predict` -route gebeuren verschillende dingen wanneer het formulier wordt verstuurd:

1. De app controleert of het formulier precies één waarde bevat voor elk benoemd veld. Het aantal seconden moet tussen 1 en 60 liggen, overeenkomstig de trainingsgegevens; de breedtegraad moet tussen -90 en 90 graden liggen en de lengtegraad tussen -180 en 180 graden. Decimale waarden zijn toegestaan. Bij ontbrekende, extra, herhaalde, niet-numerieke, niet-eindige of buiten het bereik vallende waarden wordt het formulier met een toelichting en de HTTP-status `400` (Bad Request).
1. Geldige waarden worden in een DataFrame met één rij geplaatst, met dezelfde kolomnamen en volgorde als in de trainingsgegevens: `Seconds`, `Latitude`, `Longitude`. De volgorde van de velden in het ingestuurde formulier verandert de betekenis van de kenmerken niet.
2. De landen die we willen weergeven, worden opnieuw weergegeven als leesbare tekst op basis van de voorspelde landcode. Die waarde wordt teruggestuurd naar index.html om in de template te worden weergegeven.

Een model op deze manier gebruiken, met Flask en een gepickeld model, is vrij eenvoudig. Het moeilijkste is te begrijpen welke vorm de gegevens moeten hebben die naar het model worden gestuurd om een voorspelling te krijgen. Dat hangt volledig af van de manier waarop het model is getraind. Voor dit model moeten drie gegevenspunten worden ingevoerd om een voorspelling te krijgen.

Voer het volgende uit om het voltooide voorbeeld te testen: `python -m unittest discover -s solution/web-app -p test_app.py -v` vanuit de map van deze les. De tests voeren de Python-cellen van het oplossingsnotebook uit in een tijdelijke kopie, genereren hun eigen model en controleren geldige voorspellingen, de volgorde van velden, ongeldige invoer, de modellocatie en de debuginstelling. Ze overschrijven je model of notebook niet.

In een professionele omgeving zie je hoe belangrijk goede communicatie is tussen degenen die het model trainen en degenen die het gebruiken in een web- of mobiele app. In ons geval is dat maar één persoon: jij!

---

## 🚀 Uitdaging

In plaats van in een notebook te werken en het model in de Flask-app te importeren, kun je het model ook rechtstreeks in de Flask-app trainen! Probeer je Python-code uit de notebook om te zetten, bijvoorbeeld nadat je gegevens zijn opgeschoond, zodat je het model vanuit de app kunt trainen op een route met de naam `train`. Wat zijn de voor- en nadelen van deze aanpak?

## [Quiz na het college](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Herhaling en zelfstudie

Er zijn veel manieren om een webapp te bouwen die ML-modellen gebruikt. Maak een lijst van manieren waarop je JavaScript of Python kunt gebruiken om een webapp te bouwen die gebruikmaakt van machine learning. Denk na over de architectuur: moet het model in de app blijven of in de cloud draaien? Als het laatste, hoe krijg je er dan toegang toe? Teken een architectuurmodel voor een toegepaste ML-weboplossing.

## Opdracht

[Probeer een ander model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->