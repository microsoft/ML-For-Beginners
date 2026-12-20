# Byg en webapp, der bruger en ML-model

I denne lektion træner du en ML-model på et datasæt, der er helt ude af denne verden: _UFO-observationer gennem det seneste århundrede_, hentet fra NUFORC's database.

Du lærer:

- Hvordan man 'pickler' en trænet model
- Hvordan man bruger modellen i en Flask-app

Vi fortsætter med at bruge notebooks til at rense data og træne vores model, men du kan tage processen et skridt videre ved at undersøge, hvordan man bruger en model 'i praksis' så at sige: i en webapp.

For at gøre dette skal du bygge en webapp med Flask.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Byg en app

Der er flere måder at bygge webapps på, som bruger maskinlæringsmodeller. Din webarkitektur kan påvirke, hvordan din model trænes. Forestil dig, at du arbejder i en virksomhed, hvor datavidenskabsgruppen har trænet en model, som de vil have dig til at bruge i en app.

### Overvejelser

Der er mange spørgsmål, du skal stille:

- **Er det en webapp eller en mobilapp?** Hvis du bygger en mobilapp eller skal bruge modellen i en IoT-sammenhæng, kan du bruge [TensorFlow Lite](https://www.tensorflow.org/lite/) og bruge modellen i en Android- eller iOS-app.
- **Hvor skal modellen ligge?** I skyen eller lokalt?
- **Understøttelse af offlinebrug.** Skal appen kunne fungere offline?
- **Hvilken teknologi blev brugt til at træne modellen?** Den valgte teknologi kan påvirke, hvilke værktøjer du skal bruge.
    - **Brug af TensorFlow.** Hvis du for eksempel træner en model med TensorFlow, giver dette økosystem mulighed for at konvertere en TensorFlow-model, så den kan bruges i en webapp ved hjælp af [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Brug af PyTorch.** Hvis du bygger en model med et bibliotek som [PyTorch](https://pytorch.org/), har du mulighed for at eksportere den i [ONNX](https://onnx.ai/) (Open Neural Network Exchange) -formatet, så den kan bruges i JavaScript-webapps, der benytter [Onnx Runtime](https://www.onnxruntime.ai/). Denne mulighed udforskes i en senere lektion for en model, der er trænet med Scikit-learn.
    - **Brug af Lobe.ai eller Azure Custom Vision.** Hvis du bruger et ML-SaaS (Software som en tjeneste) system som [Lobe.ai](https://lobe.ai/) eller [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) til at træne en model, giver denne type software mulighed for at eksportere modellen til mange platforme, herunder at bygge en specialtilpasset API, som din onlineapplikation kan forespørge i skyen.

Du har også mulighed for at bygge en hel Flask-webapp, der kan træne modellen direkte i en webbrowser. Det kan også gøres med TensorFlow.js i en JavaScript-sammenhæng.

Til vores formål, hvor vi har arbejdet med Python-baserede notebooks, kan vi undersøge, hvilke trin du skal følge for at eksportere en trænet model fra sådan en notebook til et format, der kan læses af en webapp bygget med Python.

## Værktøjer

Til denne opgave skal du bruge to værktøjer: Flask og Pickle, som begge kører på Python.

✅ Hvad er [Flask](https://palletsprojects.com/p/flask/)? Flask, som skaberne beskriver som et 'mikroframework', tilbyder de grundlæggende funktioner fra webframeworks ved hjælp af Python og en skabelonmotor til at bygge websider. Se nærmere på [dette Learn-modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) for at øve dig i at bygge med Flask.

✅ Hvad er [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 er et Python-modul, der serialiserer og deserialiserer en Python-objektstruktur. Når du 'pickler' en model, serialiserer eller flader du dens struktur ud, så den kan bruges på nettet. Vær forsigtig: Pickle er ikke i sig selv sikkert, så vær forsigtig, hvis du bliver bedt om at 'un-pickle' en fil. En picklet fil har filtypen `.pkl`.

## Øvelse – rens dine data

I denne lektion bruger du data fra 80.000 UFO-observationer, indsamlet af [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Disse data indeholder nogle interessante beskrivelser af UFO-observationer, for eksempel:

- **Lang eksempelbeskrivelse.** "En mand kommer til syne fra en lysstråle, der skinner på en græsklædt mark om natten, og løber hen mod Texas Instruments' parkeringsplads".
- **Kort eksempelbeskrivelse.** "lysene fulgte efter os".

Regnearket [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) indeholder kolonner om `city`, `state` og `country` hvor observationen fandt sted, objektets `shape` og dets `latitude` og `longitude`.

I den tomme [notebook](notebook.ipynb) der følger med denne lektion:

1. importér `pandas`, `matplotlib`, og `numpy` som du gjorde i tidligere lektioner, og importér UFO-regnearket. Du kan se på et eksempel på et datasæt:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Konvertér UFO-dataene til en lille dataframe med nye kolonnenavne. Undersøg de unikke værdier i feltet `Country` felt.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nu kan du reducere mængden af data, vi skal håndtere, ved at fjerne alle null-værdier og kun importere observationer, der varer mellem 1 og 60 sekunder:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importér Scikit-learns `LabelEncoder` bibliotek for at konvertere tekstværdierne for lande til tal:

    ✅ LabelEncoder koder data alfabetisk

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dine data bør se sådan ud:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Øvelse – byg din model

Nu kan du gøre dig klar til at træne en model ved at opdele dataene i en træningsgruppe og en testgruppe.

1. Vælg de tre funktioner, du vil træne på, som din X-vektor, og y-vektoren bliver `Country`. Du vil kunne indtaste `Seconds`, `Latitude` og `Longitude` og få et lande-id returneret.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Træn din model med logistisk regression:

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

Nøjagtigheden er ikke dårlig **(omkring 95 %)**, hvilket ikke er overraskende, da `Country` og `Latitude/Longitude` korrelerer.

Den model, du har oprettet, er ikke særlig banebrydende, da du burde kunne udlede et `Country` ud fra dens `Latitude` og `Longitude`, men det er en god øvelse at prøve at træne en model ud fra rådata, som du har renset og eksporteret, og derefter bruge modellen i en webapp.

## Øvelse – 'pickle' din model

Nu er det tid til at _pickle_ din model! Det kan du gøre med få linjer kode. Når den er _picklet_, indlæser du din picklet model og tester den mod et eksempel på et dataarray med værdier for sekunder, breddegrad og længdegrad,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Modellen returnerer **'3'**, som er landekoden for Storbritannien. Vildt! 👽

Indlæs kun en pickle-fil, du selv har oprettet, eller som du har fået fra en kilde, du har tillid til: Indlæsning af en pickle-fil kan køre Python-kode. Træn og gem modellen i det samme Python-miljø, som du bruger til Flask, så biblioteksversionerne stemmer overens.

> **Brug dette som en lokal læringsdemo.** Appen indstiller `debug=False`, men Flask's indbyggede udviklingsserver er stadig beregnet til lokal øvelse, ikke til produktion. Gør den ikke tilgængelig som en offentlig tjeneste; følg [Flasks vejledning til produktionsmiljøer](https://flask.palletsprojects.com/en/stable/deploying/).

## Øvelse – byg en Flask-app

Nu kan du bygge en Flask-app, der kalder din model og returnerer lignende resultater, men på en mere visuelt indbydende måde.

1. Start med at oprette en mappe med navnet **web-app** ved siden af _notebook.ipynb_ -filen, hvor din _ufo-model.pkl_ -fil ligger.

1. Opret yderligere tre mapper i den mappe: **static**, med en mappe **css** i den, og **templates**. Du bør nu have følgende filer og mapper:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Se løsningsmappen for at få et overblik over den færdige app

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Den første fil, du skal oprette i mappen _web-app_ er **requirements.txt** -filen. Ligesom _package.json_ i en JavaScript-app viser denne fil de afhængigheder, appen kræver. Tilføj følgende linjer i **requirements.txt** :

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Kør nu denne fil ved at gå til _web-app_:

    ```bash
    cd web-app
    ```

1. Skriv i din terminal `pip install`for at installere bibliotekerne i _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Nu er du klar til at oprette yderligere tre filer for at færdiggøre appen:

    1. Opret **app.py** i rodmappen.
    2. Opret **index.html** i mappen _templates_ .
    3. Opret **styles.css** i mappen _static/css_ .

1. Udarbejd _styles.css_ -filen med nogle få typografiske regler:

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

1. Udarbejd derefter _index.html_ -filen:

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

    Se nærmere på skabelonerne i denne fil. Bemærk 'mustache'-syntaksen omkring variabler, som appen leverer, såsom forudsigelsesteksten: `{{}}`. Der er også en formular, som sender en forudsigelse til ruten `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. I `app.py` skal du tilføje:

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

    > 💡 Tip: Lad fejlsøgningstilstanden være slået fra i dette eksempel. Flasks indbyggede server er til lokal læring, ikke til produktionshosting.

Hvis du kører `python app.py` eller `python3 app.py` – starter din webserver lokalt, og du kan udfylde en kort formular for at få svar på dit brændende spørgsmål om, hvor UFO'er er blevet observeret!

Før du gør det, kan du se nærmere på delene af `app.py`:

1. Først indlæses afhængighederne, og appen startes.
1. Derefter importeres modellen.
1. Til sidst gengives index.html på startsideruten.

På `/predict` ruten sker der flere ting, når formularen indsendes:

1. Appen kontrollerer, at formularen indeholder præcis én værdi for hvert navngivet felt. Antallet af sekunder skal være mellem 1 og 60, så det svarer til træningsdataene; breddegraden skal være mellem -90 og 90 grader, og længdegraden mellem -180 og 180 grader. Decimaltal accepteres. Manglende, ekstra, gentagne, ikke-numeriske, ikke-endelige eller værdier uden for intervallet sender formularen tilbage med en forklaring og HTTP-statuskoden `400` (bad request).
1. Gyldige værdier placeres i en DataFrame med én række og de samme kolonnenavne og den samme rækkefølge som i træningsdataene: `Seconds`, `Latitude`, `Longitude`. Rækkefølgen af felterne i den indsendte formular ændrer ikke betydningen af funktionerne.
2. De lande, vi vil vise, gengives igen som læsbar tekst ud fra deres forudsagte landekode, og værdien sendes tilbage til index.html, så den kan gengives i skabelonen.

Det er forholdsvis enkelt at bruge en model på denne måde med Flask og en picklet model. Det sværeste er at forstå, hvilken form de data, der skal sendes til modellen for at få en forudsigelse, skal have. Det afhænger helt af, hvordan modellen blev trænet. Denne model kræver, at der indtastes tre datapunkter for at give en forudsigelse.

Kør `python -m unittest discover -s solution/web-app -p test_app.py -v` fra denne lektionsmappe for at kontrollere det færdige eksempel. Testene kører løsningsnotebookens Python-celler i en midlertidig kopi, genererer deres egen model og kontrollerer gyldige forudsigelser, feltrækkefølge, ugyldige input, modellens placering og fejlsøgningstilstanden. De overskriver hverken din model eller notebooken.

I en professionel sammenhæng kan du se, hvor vigtig god kommunikation er mellem dem, der træner modellen, og dem, der bruger den i en web- eller mobilapp. I vores tilfælde er det kun én person – dig!

---

## 🚀 Udfordring

I stedet for at arbejde i en notesbog og importere modellen til Flask-appen kunne du træne modellen direkte i Flask-appen! Prøv at konvertere din Python-kode i notesbogen, måske efter at dine data er renset, så modellen trænes fra appen på en rute kaldet `train`. Hvad er fordelene og ulemperne ved at gå frem på denne måde?

## [Quiz efter forelæsningen](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Gennemgang og selvstudium

Der er mange måder at bygge en webapp på, der bruger ML-modeller. Lav en liste over de måder, du kan bruge JavaScript eller Python til at bygge en webapp, der udnytter maskinlæring. Overvej arkitekturen: Skal modellen blive i appen eller ligge i skyen? Hvis det sidste er tilfældet, hvordan får du så adgang til den? Tegn en arkitekturmodel for en anvendt ML-web­løsning.

## Opgave

[Prøv en anden model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->