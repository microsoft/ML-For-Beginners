# Bygg en webbapp som använder en ML-modell

I den här lektionen tränar du en ML-modell på en datamängd som är utomjordisk: _UFO-observationer under det senaste århundradet_, hämtade från NUFORC:s databas.

Du får lära dig:

- Hur du kan ”pickla” en tränad modell
- Hur du använder modellen i en Flask-app

Vi fortsätter att använda notebooks för att rensa data och träna modellen, men du kan ta processen ett steg längre genom att utforska hur man använder en modell ”i verkligheten”, så att säga: i en webbapp.

För att göra det behöver du bygga en webbapp med Flask.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Bygga en app

Det finns flera sätt att bygga webbappar som använder maskininlärningsmodeller. Din webbarkitektur kan påverka hur modellen tränas. Föreställ dig att du arbetar på ett företag där datavetargruppen har tränat en modell som de vill att du ska använda i en app.

### Att tänka på

Det finns många frågor du behöver ställa:

- **Är det en webbapp eller en mobilapp?** Om du bygger en mobilapp eller behöver använda modellen i ett IoT-sammanhang kan du använda [TensorFlow Lite](https://www.tensorflow.org/lite/) och använda modellen i en Android- eller iOS-app.
- **Var ska modellen finnas?** I molnet eller lokalt?
- **Stöd för offlineanvändning.** Måste appen fungera offline?
- **Vilken teknik användes för att träna modellen?** Den valda tekniken kan påverka vilka verktyg du behöver använda.
    - **Använda TensorFlow.** Om du till exempel tränar en modell med TensorFlow kan du i det ekosystemet konvertera en TensorFlow-modell för användning i en webbapp med hjälp av [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Använda PyTorch.** Om du bygger en modell med ett bibliotek som [PyTorch](https://pytorch.org/)kan du exportera den i [ONNX](https://onnx.ai/) (Open Neural Network Exchange-) format för användning i JavaScript-webbappar som kan använda [Onnx Runtime](https://www.onnxruntime.ai/). Det här alternativet utforskas i en framtida lektion för en modell som tränats med Scikit-learn.
    - **Använda Lobe.ai eller Azure Custom Vision.** Om du använder ett ML-system av typen SaaS (Software as a Service) som [Lobe.ai](https://lobe.ai/) eller [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) för att träna en modell, erbjuder den här typen av programvara sätt att exportera modellen för många plattformar, bland annat genom att skapa ett anpassat API som din webbapplikation kan anropa i molnet.

Du kan också bygga en hel Flask-webbapp som kan träna modellen direkt i en webbläsare. Det går också att göra med TensorFlow.js i en JavaScript-miljö.

För vårt ändamål, eftersom vi har arbetat med Python-baserade notebooks, ska vi utforska stegen för att exportera en tränad modell från en sådan notebook till ett format som en Python-byggd webbapp kan läsa.

## Verktyg

För den här uppgiften behöver du två verktyg: Flask och Pickle, som båda körs i Python.

✅ Vad är [Flask](https://palletsprojects.com/p/flask/)? Flask beskrivs av sina skapare som ett ”mikroramverk” och innehåller grundläggande funktioner för webbramverk med Python och en mallmotor för att skapa webbsidor. Titta på [den här Learn-modulen](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) för att öva på att bygga med Flask.

✅ Vad är [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 är en Python-modul som serialiserar och deserialiserar en Python-objektstruktur. När du ”picklar” en modell serialiserar du eller plattar till dess struktur så att den kan användas på webben. Var försiktig: Pickle är inte säkert i sig, så var försiktig om du uppmanas att ”avpickla” en fil. En picklad fil har filändelsen `.pkl`.

## Övning – rensa dina data

I den här lektionen använder du data från 80 000 UFO-observationer, insamlade av [NUFORC](https://nuforc.org) (The National UFO Reporting Center). I dessa data finns några intressanta beskrivningar av UFO-observationer, till exempel:

- **Lång exempelbeskrivning.** ”En man kommer fram ur en ljusstråle som lyser över en gräsbevuxen åker på natten, och han springer mot Texas Instruments parkeringsplats.”
- **Kort exempelbeskrivning.** ”ljusen jagade oss”.

Kalkylbladet [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) innehåller kolumner om `city`, `state` och `country` var observationen ägde rum, objektets `shape` och dess `latitude` och `longitude`.

I den tomma [notebooken](notebook.ipynb) som ingår i den här lektionen:

1. importera `pandas`, `matplotlib`och `numpy` på samma sätt som i tidigare lektioner och importera UFO-kalkylbladet. Du kan titta på ett exempel på en datamängd:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Konvertera UFO-data till en liten dataframe med nya rubriker. Kontrollera de unika värdena i fältet `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nu kan du minska mängden data vi behöver hantera genom att ta bort alla null-värden och bara importera observationer som varar mellan 1 och 60 sekunder:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importera Scikit-learns `LabelEncoder` bibliotek för att omvandla textvärdena för länder till tal:

    ✅ LabelEncoder kodar data i alfabetisk ordning

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Dina data bör se ut så här:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Övning – bygg din modell

Nu kan du förbereda dig för att träna en modell genom att dela upp data i en träningsgrupp och en testgrupp.

1. Välj de tre egenskaper du vill träna på som din X-vektor. Y-vektorn blir `Country`. Du vill kunna mata in `Seconds`, `Latitude` och `Longitude` och få tillbaka ett lands-id.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Träna modellen med logistisk regression:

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

Noggrannheten är inte dålig **(ungefär 95 %)**, vilket inte är förvånande, eftersom `Country` och `Latitude/Longitude` korrelerar.

Modellen du skapade är inte särskilt revolutionerande, eftersom du bör kunna härleda ett `Country` utifrån dess `Latitude` och `Longitude`, men det är en bra övning i att träna på rådata som du har rensat och exporterat och sedan använda modellen i en webbapp.

## Övning – ”pickla” din modell

Nu är det dags att _pickla_ din modell! Det kan du göra med några få rader kod. När den väl är _picklad_, läser du in den picklade modellen och testar den mot en exempeldataarray med värden för sekunder, latitud och longitud,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Modellen returnerar **'3'**, vilket är landskoden för Storbritannien. Galet! 👽

Läs bara in en pickle-fil som du själv har skapat eller fått från en betrodd källa: inläsning av en pickle-fil kan köra Python-kod. Träna och spara modellen i samma Python-miljö som du använder för Flask, så att biblioteksversionerna stämmer överens.

> **Använd detta som en lokal inlärningsdemo.** Appen ställer in `debug=False`, men Flask inbyggda utvecklingsserver är fortfarande avsedd för lokal övning, inte för produktion. Gör den inte tillgänglig som en offentlig tjänst. Följ [Flasks riktlinjer för produktionsmiljöer](https://flask.palletsprojects.com/en/stable/deploying/).

## Övning – bygg en Flask-app

Nu kan du bygga en Flask-app som anropar modellen och returnerar liknande resultat, men på ett mer visuellt tilltalande sätt.

1. Börja med att skapa en mapp med namnet **web-app** bredvid _notebook.ipynb_ -filen där din _ufo-model.pkl_ -fil finns.

1. Skapa ytterligare tre mappar i den mappen: **static**, med en mapp **css** i den, och **templates**. Nu bör du ha följande filer och kataloger:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Se lösningsmappen för en bild av den färdiga appen

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Den första filen du ska skapa i _web-app_ -mappen är **requirements.txt** -filen. Precis som _package.json_ i en JavaScript-app listar den här filen appens beroenden. Lägg till följande rader i **requirements.txt** :

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Kör nu den här filen genom att gå till _web-app_:

    ```bash
    cd web-app
    ```

1. Skriv `pip install`i terminalen för att installera biblioteken som listas i _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Nu är du redo att skapa ytterligare tre filer för att färdigställa appen:

    1. Skapa **app.py** i roten.
    2. Skapa **index.html** i katalogen _templates_ .
    3. Skapa **styles.css** i katalogen _static/css_ .

1. Fyll på _styles.css_ -filen med några formatregler:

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

1. Fyll sedan på _index.html_ -filen:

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

    Titta på mallhanteringen i den här filen. Lägg märke till ”mustasch”-syntaxen runt variabler som tillhandahålls av appen, till exempel prediktionstexten: `{{}}`. Det finns också ett formulär som skickar en prediktion till `/predict` -rutten.

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. I `app.py` lägger du till:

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

    > 💡 Tips: ha felsökningsläget avstängt i det här exemplet. Flasks inbyggda server är avsedd för lokal inlärning, inte för produktionsdrift.

Om du kör `python app.py` eller `python3 app.py` startar webbservern lokalt, och du kan fylla i ett kort formulär för att få svar på din brännande fråga om var UFO:n har observerats!

Innan du gör det kan du titta på delarna av `app.py`:

1. Först läses beroendena in och appen startas.
1. Sedan importeras modellen.
1. Därefter renderas index.html på hemsidans rutt.

På `/predict` -rutten händer flera saker när formuläret skickas:

1. Appen kontrollerar att formuläret innehåller exakt ett värde för varje namngivet fält. Antalet sekunder måste vara mellan 1 och 60, i enlighet med träningsdata. Latituden måste vara mellan -90 och 90 grader och longituden mellan -180 och 180 grader. Decimaltal godtas. Saknade, extra, upprepade, icke-numeriska, icke-ändliga eller värden utanför intervallet gör att formuläret visas igen med en förklaring och HTTP-statusen `400` (bad request).
1. Giltiga värden placeras i en DataFrame med en rad och samma kolumnnamn och ordning som träningsdata: `Seconds`, `Latitude`, `Longitude`. Ordningen på de inskickade formulärfälten ändrar inte egenskapernas betydelse.
2. Länderna som vi vill visa återges som läsbar text utifrån deras predikterade landskod, och det värdet skickas tillbaka till index.html för att renderas i mallen.

Det är relativt enkelt att använda en modell på det här sättet med Flask och en picklad modell. Det svåraste är att förstå vilken form data måste ha för att skickas till modellen och ge en prediktion. Det beror helt på hur modellen tränades. För den här modellen måste tre datapunkter matas in för att få en prediktion.

Kör `python -m unittest discover -s solution/web-app -p test_app.py -v` från den här lektionskatalogen för att kontrollera det färdiga exemplet. Testerna kör Python-cellerna i lösningsnotebooken i en tillfällig kopia, skapar en egen modell och kontrollerar giltiga prediktioner, fältordning, ogiltiga indata, modellens plats och felsökningsinställningen. De skriver inte över din modell eller notebook.

I en professionell miljö märker du hur viktig god kommunikation är mellan dem som tränar modellen och dem som använder den i en webb- eller mobilapp. I vårt fall är det bara en person – du!

---

## 🚀 Utmaning

I stället för att arbeta i en anteckningsbok och importera modellen till Flask-appen kan du träna modellen direkt i Flask-appen! Prova att konvertera Python-koden i anteckningsboken, kanske efter att dina data har rensats, så att du kan träna modellen direkt i appen på en route som heter `train`. Vilka är för- och nackdelarna med att använda den här metoden?

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Repetition och självstudier

Det finns många sätt att bygga en webbapp som använder ML-modeller. Gör en lista över hur du skulle kunna använda JavaScript eller Python för att bygga en webbapp som utnyttjar maskininlärning. Fundera över arkitekturen: ska modellen finnas kvar i appen eller ligga i molnet? Om den ligger i molnet, hur skulle du komma åt den? Rita upp en arkitekturmodell för en webb lösning för tillämpad ML.

## Uppgift

[Prova en annan modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->