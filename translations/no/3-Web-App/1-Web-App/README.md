# Bygg en nettapp som bruker en ML-modell

I denne leksjonen skal du trene en ML-modell på et datasett som er helt utenomjordisk: _UFO-observasjoner fra det siste århundret_, hentet fra NUFORCs database.

Du skal lære:

- Hvordan du «pickler» en trent modell
- Hvordan du bruker modellen i en Flask-app

Vi fortsetter å bruke notatbøker til å rydde data og trene modellen, men du kan ta prosessen et steg videre ved å utforske hvordan du bruker en modell «i det fri», så å si: i en nettapp.

For å gjøre dette må du bygge en nettapp med Flask.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Bygg en app

Det finnes flere måter å bygge nettapper som bruker maskinlæringsmodeller på. Nettarkitekturen din kan påvirke hvordan modellen trenes. Tenk deg at du jobber i en bedrift der datavitenskapsgruppen har trent en modell som de vil at du skal bruke i en app.

### Vurderinger

Det er mange spørsmål du bør stille:

- **Er det en nettapp eller en mobilapp?** Hvis du bygger en mobilapp eller trenger å bruke modellen i en IoT-sammenheng, kan du bruke [TensorFlow Lite](https://www.tensorflow.org/lite/) og bruke modellen i en Android- eller iOS-app.
- **Hvor skal modellen ligge?** I skyen eller lokalt?
- **Støtte for frakoblet bruk.** Må appen fungere uten nettilkobling?
- **Hvilken teknologi ble brukt til å trene modellen?** Teknologivalget kan påvirke hvilke verktøy du må bruke.
    - **Bruke TensorFlow.** Hvis du for eksempel trener en modell med TensorFlow, gir dette økosystemet mulighet til å konvertere en TensorFlow-modell for bruk i en nettapp ved hjelp av [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Bruke PyTorch.** Hvis du bygger en modell med et bibliotek som [PyTorch](https://pytorch.org/), kan du eksportere den i [ONNX](https://onnx.ai/) (Open Neural Network Exchange) format for bruk i JavaScript-nettapper som kan bruke [Onnx Runtime](https://www.onnxruntime.ai/). Dette alternativet utforskes i en senere leksjon for en modell som er trent med Scikit-learn.
    - **Bruke Lobe.ai eller Azure Custom Vision.** Hvis du bruker en ML-SaaS (programvare som en tjeneste) -løsning som [Lobe.ai](https://lobe.ai/) eller [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) til å trene en modell, tilbyr denne typen programvare måter å eksportere modellen på til mange plattformer, blant annet ved å bygge et spesialtilpasset API som nettappen din kan sende forespørsler til i skyen.

Du kan også bygge en komplett Flask-nettapp som kan trene modellen i en nettleser. Dette kan også gjøres med TensorFlow.js i en JavaScript-sammenheng.

For vårt formål, siden vi har jobbet med Python-baserte notatbøker, skal vi utforske trinnene du må følge for å eksportere en trent modell fra en slik notatbok til et format som kan leses av en Python-bygget nettapp.

## Verktøy

Til denne oppgaven trenger du to verktøy: Flask og Pickle. Begge kjører på Python.

✅ Hva er [Flask](https://palletsprojects.com/p/flask/)? Skaperne beskriver Flask som et «mikrorammeverk». Det tilbyr grunnleggende funksjoner for nettverk i Python og en malmotor for å bygge nettsider. Ta en titt på [denne Learn-modulen](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) for å øve på å bygge med Flask.

✅ Hva er [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 er en Python-modul som serialiserer og deserialiserer strukturen til Python-objekter. Når du «pickler» en modell, serialiserer eller flater du ut strukturen slik at den kan brukes på nettet. Vær forsiktig: pickle er ikke innebygd sikkert, så vær varsom hvis du blir bedt om å «un-pickle» en fil. En picklet fil har filendelsen `.pkl`.

## Øvelse – rydd dataene dine

I denne leksjonen skal du bruke data fra 80 000 UFO-observasjoner, samlet inn av [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Disse dataene inneholder noen interessante beskrivelser av UFO-observasjoner, for eksempel:

- **Lang eksempelbeskrivelse.** «En mann kommer ut av en lysstråle som skinner på en gressplen om natten, og løper mot parkeringsplassen til Texas Instruments.»
- **Kort eksempelbeskrivelse.** «lysene forfulgte oss».

Regnearket [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) inneholder kolonner om `city`, `state` og `country` hvor observasjonen fant sted, objektets `shape` og `latitude` og `longitude`.

I den tomme [notatboken](notebook.ipynb) som følger med denne leksjonen:

1. importer `pandas`, `matplotlib`, og `numpy` som i tidligere leksjoner, og importer ufos-regnearket. Du kan ta en titt på et eksempel på et datasett:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Konverter ufos-dataene til en liten datafram med nye kolonnenavn. Sjekk de unike verdiene i `Country` -feltet.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nå kan du redusere mengden data vi må håndtere ved å fjerne alle manglende verdier og bare importere observasjoner som varer mellom 1 og 60 sekunder:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importer Scikit-learns `LabelEncoder` bibliotek for å konvertere tekstverdiene for land til tall:

    ✅ LabelEncoder koder data alfabetisk

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dataene dine skal se slik ut:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Øvelse – bygg modellen din

Nå kan du gjøre deg klar til å trene en modell ved å dele dataene inn i en treningsgruppe og en testgruppe.

1. Velg de tre funksjonene du vil trene modellen på, som X-vektoren. Y-vektoren blir `Country`. Du vil kunne oppgi `Seconds`, `Latitude` og `Longitude` og få en land-ID tilbake.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Tren modellen med logistisk regresjon:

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

Nøyaktigheten er ikke dårlig **(omtrent 95 %)**, , noe som ikke er overraskende, siden `Country` og `Latitude/Longitude` korrelerer.

Modellen du laget, er ikke særlig revolusjonerende, ettersom du burde kunne utlede en `Country` fra dens `Latitude` og `Longitude`, men det er en god øvelse å trene på rådata som du har ryddet og eksportert, og deretter bruke denne modellen i en nettapp.

## Øvelse – «pickle» modellen din

Nå er det på tide å _pickle_ modellen din! Dette kan du gjøre med noen få linjer kode. Når den er _picklet_, laster du den picklete modellen og tester den mot en eksempelmatrise med verdier for sekunder, breddegrad og lengdegrad,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Modellen returnerer **'3'**, som er landskoden for Storbritannia. Sprøtt! 👽

Last bare inn en pickle-fil du har laget selv eller fått fra en pålitelig kilde: innlasting av en pickle-fil kan kjøre Python-kode. Tren og lagre modellen i det samme Python-miljøet som du bruker for Flask, slik at bibliotekversjonene samsvarer.

> **Bruk dette som en lokal læringsdemo.** Appen setter `debug=False`, men Flask sin innebygde utviklingsserver er fortsatt ment for lokal øving, ikke produksjon. Ikke eksponer den som en offentlig tjeneste. Følg [Flasks veiledning for produksjonsmiljøer](https://flask.palletsprojects.com/en/stable/deploying/).

## Øvelse – bygg en Flask-app

Nå kan du bygge en Flask-app som kaller modellen din og returnerer lignende resultater, men på en mer visuelt tiltalende måte.

1. Begynn med å opprette en mappe som heter **web-app** ved siden av _notebook.ipynb_ -filen der _ufo-model.pkl_ -filen ligger.

1. Opprett tre mapper til i denne mappen: **static**, med en mappe **css** inni, og **templates**. Nå skal du ha følgende filer og mapper:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Se løsningsmappen for å få et inntrykk av den ferdige appen

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Den første filen du skal opprette i _web-app_ -mappen er **requirements.txt** -filen. Akkurat som _package.json_ i en JavaScript-app lister denne filen opp avhengighetene appen trenger. I **requirements.txt** legger du til linjene:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Kjør nå denne filen ved å navigere til _web-app_:

    ```bash
    cd web-app
    ```

1. Skriv `pip install`i terminalen for å installere bibliotekene som er oppført i _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Nå er du klar til å opprette tre filer til for å fullføre appen:

    1. Opprett **app.py** i rotmappen.
    2. Opprett **index.html** i _templates_ -mappen.
    3. Opprett **styles.css** i _static/css_ -mappen.

1. Fyll ut _styles.css_ -filen med noen stiler:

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

1. Deretter fyller du ut _index.html_ -filen:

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

    Ta en titt på malene i denne filen. Legg merke til «mustache»-syntaksen rundt variabler som appen oppgir, for eksempel prediksjonsteksten: `{{}}`. Det finnes også et skjema som sender en prediksjon til `/predict` -ruten.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. I `app.py` legger du til:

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

    > 💡 Tips: La feilsøkingsmodus være slått av i dette eksemplet. Flask sin innebygde server er for lokal læring, ikke produksjonsdrift.

Hvis du kjører `python app.py` eller `python3 app.py` – starter nettserveren lokalt, og du kan fylle ut et kort skjema for å få svar på det brennende spørsmålet ditt om hvor UFO-er er blitt observert!

Før du gjør det, kan du ta en titt på delene av `app.py`:

1. Først lastes avhengighetene inn, og appen startes.
1. Deretter importeres modellen.
1. Så gjengis index.html på hjemmesideruten.

På `/predict` -ruten skjer det flere ting når skjemaet sendes inn:

1. Appen kontrollerer at skjemaet inneholder nøyaktig én verdi for hvert navngitte felt. Antall sekunder må være mellom 1 og 60, i samsvar med treningsdataene. Breddegraden må være mellom −90 og 90 grader, og lengdegraden mellom −180 og 180 grader. Desimaltall godtas. Manglende, ekstra, gjentatte, ikke-numeriske eller ikke-endelige verdier, samt verdier utenfor tillatt område, fører til at skjemaet vises på nytt med en forklaring og HTTP-statusen `400` (bad request).
1. Gyldige verdier legges i en DataFrame med én rad og samme kolonnenavn og rekkefølge som treningsdataene: `Seconds`, `Latitude`, `Longitude`. Rekkefølgen på feltene i det innsendte skjemaet endrer ikke betydningen til funksjonene.
2. Landene vi vil vise, gjengis på nytt som lesbar tekst ut fra den predikerte landskoden, og verdien sendes tilbake til index.html for å gjengis i malen.

Det er forholdsvis enkelt å bruke en modell på denne måten, med Flask og en picklet modell. Det vanskeligste er å forstå hvilken form dataene som sendes til modellen, må ha for å få en prediksjon. Det avhenger helt av hvordan modellen ble trent. For denne modellen må tre datapunkter oppgis for å få en prediksjon.

Kjør `python -m unittest discover -s solution/web-app -p test_app.py -v` fra denne leksjonens mappe for å kontrollere det ferdige eksemplet. Testene kjører Python-cellene i løsningens notatbok i en midlertidig kopi, genererer sin egen modell og kontrollerer gyldige prediksjoner, feltenes rekkefølge, ugyldige inndata, modellens plassering og feilsøkingsinnstillingen. De overskriver ikke modellen eller notatboken din.

I en profesjonell sammenheng ser du hvor viktig god kommunikasjon er mellom dem som trener modellen, og dem som bruker den i en nett- eller mobilapp. I vårt tilfelle er det bare én person – deg!

---

## 🚀 Utfordring

I stedet for å jobbe i en notatbok og importere modellen til Flask-appen, kan du trene modellen direkte i Flask-appen! Prøv å konvertere Python-koden din i notatboken, kanskje etter at dataene er renset, slik at du kan trene modellen fra appen på en rute kalt `train`. Hva er fordelene og ulempene ved å gå fram på denne måten?

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Repetisjon og selvstudium

Det finnes mange måter å bygge en nettapp som bruker ML-modeller på. Lag en liste over måter du kan bruke JavaScript eller Python til å bygge en nettapp som utnytter maskinlæring. Tenk over arkitekturen: Bør modellen bli værende i appen eller ligge i skyen? Hvis den ligger i skyen, hvordan får du tilgang til den? Tegn en arkitekturmodell for en nettbasert løsning for anvendt maskinlæring.

## Oppgave

[Prøv en annen modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->