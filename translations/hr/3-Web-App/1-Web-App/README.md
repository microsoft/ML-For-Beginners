# Izradite web-aplikaciju za korištenje ML modela

U ovoj ćete lekciji trenirati ML model na skupu podataka koji je izvan ovog svijeta: _opažanjima NLO-a tijekom posljednjeg stoljeća_, preuzetima iz baze podataka NUFORC-a.

Naučit ćete:

- kako „ukiseliti” istrenirani model
- kako koristiti taj model u aplikaciji Flask

Nastavit ćemo koristiti bilježnice za čišćenje podataka i treniranje modela, no možete otići korak dalje i istražiti kako koristiti model „u divljini”, da tako kažemo: u web-aplikaciji.

Za to trebate izraditi web-aplikaciju koristeći Flask.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Izrada aplikacije

Postoji nekoliko načina za izradu web-aplikacija koje koriste modele strojnog učenja. Vaša web-arhitektura može utjecati na način treniranja modela. Zamislite da radite u tvrtki u kojoj je skupina za znanost o podacima istrenirala model koji želite koristiti u aplikaciji.

### Što treba uzeti u obzir

Trebate si postaviti mnoga pitanja:

- **Je li riječ o web-aplikaciji ili mobilnoj aplikaciji?** Ako izrađujete mobilnu aplikaciju ili model trebate koristiti u kontekstu IoT-a, možete upotrijebiti [TensorFlow Lite](https://www.tensorflow.org/lite/) i koristiti model u aplikaciji za Android ili iOS.
- **Gdje će se nalaziti model?** U oblaku ili lokalno?
- **Podrška za izvanmrežni rad.** Mora li aplikacija raditi izvan mreže?
- **Koja je tehnologija korištena za treniranje modela?** Odabrana tehnologija može utjecati na alate koje ćete trebati koristiti.
    - **Korištenje TensorFlowa.** Ako, primjerice, trenirate model koristeći TensorFlow, taj vam ekosustav omogućuje pretvorbu TensorFlow modela za korištenje u web-aplikaciji pomoću [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Korištenje PyTorcha.** Ako izrađujete model pomoću biblioteke kao što je [PyTorch](https://pytorch.org/), možete ga izvesti u formatu [ONNX](https://onnx.ai/) (Open Neural Network Exchange) za korištenje u JavaScript web-aplikacijama koje mogu upotrebljavati [Onnx Runtime](https://www.onnxruntime.ai/). Ta će se mogućnost obraditi u budućoj lekciji za model istreniran pomoću Scikit-learn.
    - **Korištenje alata Lobe.ai ili Azure Custom Vision.** Ako za treniranje modela koristite ML SaaS (softver kao uslugu) sustav kao što je [Lobe.ai](https://lobe.ai/) ili [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) , ta vrsta softvera nudi načine izvoza modela za mnoge platforme, uključujući izradu prilagođenog API-ja koji vaša mrežna aplikacija može pozivati u oblaku.

Možete izraditi i cijelu web-aplikaciju Flask koja bi mogla trenirati sam model u web-pregledniku. To se može učiniti i pomoću TensorFlow.js-a u JavaScript okruženju.

Budući da smo za svoje potrebe radili s bilježnicama temeljenima na Pythonu, istražimo korake potrebne za izvoz istreniranog modela iz takve bilježnice u format koji može čitati web-aplikacija izrađena u Pythonu.

## Alati

Za ovaj zadatak potrebna su vam dva alata: Flask i Pickle; oba rade u Pythonu.

✅ Što je [Flask](https://palletsprojects.com/p/flask/)? Flask, koji njegovi tvorci opisuju kao „mikro-okvir”, pruža osnovne značajke web-okvira koristeći Python i mehanizam za predloške za izradu web-stranica. Pogledajte [ovaj modul Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) kako biste vježbali izradu aplikacija pomoću Flaska.

✅ Što je [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 Pythonov je modul koji serijalizira i deserijalizira strukturu Pythonova objekta. Kad model „ukiselite”, serijalizirate ili spljoštite njegovu strukturu za korištenje na webu. Budite oprezni: pickle nije sam po sebi siguran, stoga pripazite ako se od vas zatraži da „odkiselite” datoteku. Datoteka pickle ima nastavak `.pkl`.

## Vježba – očistite podatke

U ovoj ćete lekciji koristiti podatke o 80 000 opažanja NLO-a koje je prikupio [NUFORC](https://nuforc.org) (Nacionalni centar za prijavu NLO-a). Ti podaci sadrže neke zanimljive opise opažanja NLO-a, primjerice:

- **Dugačak primjer opisa.** „Muškarac izlazi iz snopa svjetlosti koji obasjava travnato polje noću i trči prema parkiralištu tvrtke Texas Instruments.”
- **Kratak primjer opisa.** „Svjetla su nas pratila.”

Proračunska tablica [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) sadrži stupce o `city`, `state` te `country` mjestu opažanja, objektu `shape` i njegovu `latitude` i `longitude`.

U praznoj [bilježnici](notebook.ipynb) priloženoj uz ovu lekciju:

1. uvezite `pandas`, `matplotlib`, kao u prethodnim lekcijama, pa uvezite proračunsku tablicu ufos. Možete pogledati ogledni skup podataka: `numpy` kao što ste učinili u prethodnim lekcijama, pa uvezite proračunsku tablicu ufos. Možete pogledati ogledni skup podataka:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Pretvorite podatke ufos u mali okvir podataka s novim nazivima. Provjerite jedinstvene vrijednosti u polju `Country` polju.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Sada možete smanjiti količinu podataka koju trebamo obraditi tako da uklonite sve vrijednosti null i uvezete samo opažanja koja traju između 1 i 60 sekundi:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Uvezite `LabelEncoder` biblioteku Scikit-learn za pretvorbu tekstualnih vrijednosti država u brojeve:

    ✅ LabelEncoder kodira podatke abecednim redom

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Vaši bi podaci trebali izgledati ovako:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Vježba – izradite model

Sada se možete pripremiti za treniranje modela tako da podijelite podatke na skup za treniranje i skup za testiranje.

1. Odaberite tri značajke na kojima želite trenirati kao vektor X, a vektor y bit će `Country`. Želite moći unijeti `Seconds`, `Latitude` i `Longitude` te dobiti identifikator države kao rezultat.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Istrenirajte model koristeći logističku regresiju:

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

Točnost nije loša **(oko 95 %)**, , što nije iznenađujuće jer `Country` i `Latitude/Longitude` koreliraju.

Model koji ste izradili nije osobito revolucionaran jer biste trebali moći zaključiti `Country` na temelju njegova `Latitude` i `Longitude`, no ovo je dobra vježba za treniranje modela iz sirovih podataka koje ste očistili i izvezli te zatim za korištenje tog modela u web-aplikaciji.

## Vježba – „ukiselite” model

Sada je vrijeme da _ukiselite_ svoj model! To možete učiniti u nekoliko redaka koda. Nakon što ga _ukiselite_, učitajte svoj ukiseljeni model i testirajte ga na oglednom polju podataka koje sadrži vrijednosti za sekunde, geografsku širinu i geografsku dužinu,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model vraća **'3'**, što je kôd države za Ujedinjeno Kraljevstvo. Ludo! 👽

Učitajte samo pickle datoteku koju ste sami izradili ili dobili iz pouzdanog izvora: učitavanje pickle datoteke može izvršiti Pythonov kôd. Istrenirajte i spremite model u istom Python okruženju koje koristite za Flask kako bi se verzije biblioteka podudarale.

> **Neka ovo ostane lokalna demonstracija za učenje.** Aplikacija postavlja `debug=False`, no Flaskov ugrađeni razvojni poslužitelj namijenjen je i dalje lokalnom vježbanju, a ne produkciji. Nemojte ga izlagati kao javnu uslugu; za implementaciju slijedite [Flaskove smjernice za produkciju](https://flask.palletsprojects.com/en/stable/deploying/).

## Vježba – izradite aplikaciju Flask

Sada možete izraditi aplikaciju Flask koja poziva vaš model i vraća slične rezultate, ali na vizualno privlačniji način.

1. Započnite izradom mape pod nazivom **web-app** pokraj datoteke _notebook.ipynb_ u kojoj se nalazi datoteka _ufo-model.pkl_ .

1. U toj mapi izradite još tri mape: **static**, s mapom **css** unutar nje te mapom **templates**. Sada biste trebali imati sljedeće datoteke i direktorije:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Pogledajte mapu rješenja kako biste vidjeli dovršenu aplikaciju

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Prva datoteka koju treba izraditi u mapi _web-app_ jest **requirements.txt** . Kao i _package.json_ u JavaScript aplikaciji, ova datoteka navodi ovisnosti koje aplikacija zahtijeva. U datoteku **requirements.txt** dodajte retke:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Sada pokrenite ovu datoteku tako da prijeđete u mapu _web-app_:

    ```bash
    cd web-app
    ```

1. U terminal upišite `pip install`, kako biste instalirali biblioteke navedene u datoteci _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Sada ste spremni izraditi još tri datoteke kako biste dovršili aplikaciju:

    1. Izradite **app.py** u korijenskoj mapi.
    2. Izradite **index.html** u direktoriju _templates_ .
    3. Izradite **styles.css** u direktoriju _static/css_ .

1. Izradite sadržaj datoteke _styles.css_ s nekoliko stilova:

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

1. Zatim izradite sadržaj datoteke _index.html_ :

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

    Pogledajte predloške u ovoj datoteci. Obratite pozornost na sintaksu „mustache” oko varijabli koje će aplikacija pružiti, kao što je tekst predviđanja: `{{}}`. Tu je i obrazac koji šalje predviđanje na rutu `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. U datoteku `app.py` dodajte:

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

    > 💡 Savjet: za ovaj primjer isključite način rada za otklanjanje pogrešaka. Flaskov ugrađeni poslužitelj služi za lokalno učenje, a ne za produkcijsko udomljavanje.

Ako pokrenete `python app.py` ili `python3 app.py` – vaš će se web-poslužitelj pokrenuti lokalno i moći ćete ispuniti kratak obrazac kako biste dobili odgovor na goruće pitanje o tome gdje su opaženi NLO-i!

Prije toga pogledajte dijelove datoteke `app.py`:

1. Najprije se učitavaju ovisnosti i pokreće aplikacija.
1. Zatim se uvozi model.
1. Potom se na početnoj ruti prikazuje index.html.

Na ruti `/predict` nekoliko se stvari događa nakon slanja obrasca:

1. Aplikacija provjerava sadrži li obrazac točno jednu vrijednost za svako imenovano polje. Broj sekundi mora biti između 1 i 60, u skladu s podacima za treniranje; geografska širina mora biti između -90 i 90 stupnjeva, a geografska dužina između -180 i 180 stupnjeva. Decimalne su vrijednosti dopuštene. Ako vrijednosti nedostaju, ako ih ima previše ili su ponovljene, ako nisu numeričke ili konačne, ili su izvan dopuštenog raspona, obrazac se vraća uz objašnjenje i HTTP status `400` (neispravan zahtjev).
1. Valjane se vrijednosti smještaju u DataFrame s jednim retkom, s istim nazivima stupaca i istim redoslijedom kao u podacima za treniranje: `Seconds`, `Latitude`, `Longitude`. Redoslijed polja u poslanom obrascu ne mijenja značenje značajki.
2. Države koje želimo prikazati ponovno se prikazuju kao čitljiv tekst na temelju predviđenog koda države, a ta se vrijednost šalje natrag u index.html kako bi se prikazala u predlošku.

Korištenje modela na ovaj način, uz Flask i ukiseljeni model, prilično je jednostavno. Najteže je razumjeti kakav oblik podataka treba poslati modelu da bi se dobilo predviđanje. To u potpunosti ovisi o tome kako je model istreniran. Za ovaj model potrebno je unijeti tri podatkovne točke kako bi se dobilo predviđanje.

Da biste provjerili dovršeni primjer, pokrenite `python -m unittest discover -s solution/web-app -p test_app.py -v` iz direktorija ove lekcije. Testovi izvršavaju Pythonove ćelije bilježnice s rješenjem u privremenoj kopiji, generiraju vlastiti model i provjeravaju valjana predviđanja, redoslijed polja, nevaljane ulaze, lokaciju modela i postavku za otklanjanje pogrešaka. Neće prebrisati vaš model ni bilježnicu.

U profesionalnom okruženju možete vidjeti koliko je dobra komunikacija nužna između onih koji treniraju model i onih koji ga koriste u web- ili mobilnoj aplikaciji. U našem je slučaju riječ o jednoj osobi – vama!

---

## 🚀 Izazov

Umjesto da radite u bilježnici i uvozite model u aplikaciju Flask, mogli biste trenirati model izravno unutar aplikacije Flask! Pokušajte pretvoriti svoj Python kod u bilježnici, možda nakon što očistite podatke, kako biste trenirali model unutar aplikacije na ruti nazvanoj `train`. Koje su prednosti i nedostaci ovog pristupa?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ponavljanje i samostalno učenje

Postoji mnogo načina za izradu web-aplikacije koja koristi ML modele. Napravite popis načina na koje biste mogli upotrijebiti JavaScript ili Python za izradu web-aplikacije koja iskorištava strojno učenje. Razmotrite arhitekturu: treba li model ostati u aplikaciji ili se nalaziti u oblaku? Ako je potonje, kako biste mu pristupili? Nacrtajte arhitektonski model rješenja za web-aplikaciju koja primjenjuje strojno učenje.

## Zadatak

[Isprobajte drugi model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->