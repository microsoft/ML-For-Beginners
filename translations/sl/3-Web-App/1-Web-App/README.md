# Izdelajte spletno aplikacijo za uporabo modela ML

V tej lekciji boste model ML naučili na naboru podatkov, ki je res izven tega sveta: _opažanja NLP-jev v zadnjem stoletju_, iz zbirke podatkov NUFORC.

Naučili se boste:

- Kako serializirati naučeni model s »pickle«
- Kako uporabiti ta model v aplikaciji Flask

Še naprej bomo uporabljali zvezke za čiščenje podatkov in učenje modela, vendar lahko postopek nadgradite in raziščete uporabo modela »v resničnem svetu«, tako rekoč: v spletni aplikaciji.

Za to morate izdelati spletno aplikacijo s Flaskom.

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Izdelava aplikacije

Spletne aplikacije za uporabo modelov strojnega učenja lahko izdelate na več načinov. Spletna arhitektura lahko vpliva na način učenja modela. Predstavljajte si, da delate v podjetju, kjer je skupina za podatkovno znanost naučila model, ki ga želite uporabiti v aplikaciji.

### Premisleki

Zastaviti si morate veliko vprašanj:

- **Ali gre za spletno ali mobilno aplikacijo?** Če izdelujete mobilno aplikacijo ali morate model uporabiti v kontekstu interneta stvari, lahko uporabite [TensorFlow Lite](https://www.tensorflow.org/lite/) in model uporabite v aplikaciji za Android ali iOS.
- **Kje bo model?** v oblaku ali lokalno?
- **Podpora za delo brez povezave.** Ali mora aplikacija delovati brez povezave?
- **Katera tehnologija je bila uporabljena za učenje modela?** Izbrana tehnologija lahko vpliva na orodja, ki jih morate uporabiti.
    - **Uporaba TensorFlowa.** Če na primer model učite s TensorFlowom, ta ekosistem omogoča pretvorbo modela TensorFlow za uporabo v spletni aplikaciji z uporabo [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Uporaba PyTorcha.** Če izdelujete model z uporabo knjižnice, kot je [PyTorch](https://pytorch.org/), ga lahko izvozite v obliki [ONNX](https://onnx.ai/) (Open Neural Network Exchange) za uporabo v spletnih aplikacijah JavaScript, ki lahko uporabljajo [Onnx Runtime](https://www.onnxruntime.ai/). To možnost bomo obravnavali v prihodnji lekciji za model, naučen s Scikit-learn.
    - **Uporaba Lobe.ai ali Azure Custom Vision.** Če za učenje modela uporabljate sistem ML SaaS, (programsko opremo kot storitev,) kot je [Lobe.ai](https://lobe.ai/) ali [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) , ta vrsta programske opreme omogoča izvoz modela za številne platforme, vključno z izdelavo prilagojenega API-ja, ki ga lahko vaša spletna aplikacija poizveduje v oblaku.

Lahko izdelate tudi celotno spletno aplikacijo Flask, ki bi lahko sama naučila model v spletnem brskalniku. To lahko storite tudi s TensorFlow.js v okolju JavaScript.

Za naše namene bomo, ker smo delali z zvezki, ki temeljijo na Pythonu, raziskali korake za izvoz naučenega modela iz takega zvezka v obliko, ki jo lahko bere spletna aplikacija, izdelana v Pythonu.

## Orodja

Za to nalogo potrebujete dve orodji: Flask in Pickle; obe delujeta v Pythonu.

✅ Kaj je [Flask](https://palletsprojects.com/p/flask/)? Flask, ki so ga njegovi ustvarjalci opredelili kot »mikro ogrodje«, ponuja osnovne funkcije spletnih ogrodij z uporabo Pythona in mehanizma za predloge za izdelavo spletnih strani. Oglejte si [ta učni modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) in vadite izdelavo aplikacij s Flaskom.

✅ Kaj je [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 je modul Pythona za serializacijo in deserializacijo struktur objektov Python. Ko model serializirate s »pickle«, njegovo strukturo serializirate oziroma sploščite za uporabo v spletu. Bodite previdni: pickle sam po sebi ni varen, zato bodite previdni, če vas sistem pozove, da »odserializirate« datoteko. Datoteka, serializirana s pickle, ima pripono `.pkl`.

## Vaja – očistite podatke

V tej lekciji boste uporabili podatke o 80.000 opažanjih NLP-jev, ki jih je zbral [NUFORC](https://nuforc.org) (Nacionalni center za poročanje o NLP-jih). Ti podatki vsebujejo nekaj zanimivih opisov opažanj NLP-jev, na primer:

- **Dolg opis primera.** »Moški se pojavi iz žarka svetlobe, ki ponoči osvetljuje travnato polje, nato pa steče proti parkirišču podjetja Texas Instruments.«
- **Kratek opis primera.** »luči so nas zasledovale«.

Preglednica [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) vsebuje stolpce o `city`, `state` in `country` kraju opažanja, predmetovi `shape` in njegovi `latitude` ter `longitude`.

V praznem [zvezku](notebook.ipynb) iz te lekcije:

1. import `pandas`, `matplotlib`, in `numpy` kot v prejšnjih lekcijah, nato pa uvozite preglednico ufos. Ogledate si lahko vzorčni nabor podatkov:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Pretvorite podatke ufos v majhen podatkovni okvir z novimi naslovi stolpcev. Preverite enolične vrednosti v polju `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Zdaj lahko zmanjšate količino podatkov, ki jih moramo obdelati, tako da odstranite vse manjkajoče vrednosti in uvozite samo opažanja, dolga od 1 do 60 sekund:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Uvozite knjižnico `LabelEncoder` Scikit-learn za pretvorbo besedilnih vrednosti držav v števila:

    ✅ LabelEncoder kodira podatke po abecednem vrstnem redu

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Vaši podatki bi morali biti videti takole:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Vaja – izdelajte model

Zdaj se lahko pripravite na učenje modela, tako da podatke razdelite v učni in testni nabor.

1. Izberite tri značilke, na katerih želite učiti, kot vektor X, vektor y pa bo `Country`. Želite vnesti `Seconds`, `Latitude` in `Longitude` ter dobiti ID države kot rezultat.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Naučite model z logistično regresijo:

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

Natančnost ni slaba **(približno 95 %)**, , kar ni presenetljivo, saj `Country` in `Latitude/Longitude` korelirata.

Ustvarjeni model ni posebej revolucionaren, saj bi morali znati sklepati o `Country` na podlagi njegove `Latitude` in `Longitude`, vendar je to dobra vaja za učenje modela na neobdelanih podatkih, ki ste jih očistili in izvozili, nato pa uporabo tega modela v spletni aplikaciji.

## Vaja – serializirajte model s »pickle«

Zdaj je čas, da model _serializirate s pickle_ ;! To lahko storite z nekaj vrsticami kode. Ko je model _serializiran_, , naložite serializirani model in ga preizkusite na vzorčni matriki podatkov, ki vsebuje vrednosti za sekunde, zemljepisno širino in zemljepisno dolžino,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model vrne **'3'**, , kar je koda države za Združeno kraljestvo. Noro!! 👽

Naložite samo datoteko pickle, ki ste jo ustvarili sami ali jo pridobili iz zaupanja vrednega vira: nalaganje datoteke pickle lahko izvede kodo Python. Model naučite in shranite v istem okolju Python, v katerem uporabljate Flask, da se bodo različice knjižnic ujemale.

> **To naj ostane lokalni učni prikaz.** Aplikacija nastavi `debug=False`, vendar je Flaskov vgrajeni razvojni strežnik še vedno namenjen lokalni vadbi, ne produkcijski rabi. Ne izpostavljajte ga kot javno storitev; za uvajanje upoštevajte [navodila Flaska za produkcijsko uporabo](https://flask.palletsprojects.com/en/stable/deploying/).

## Vaja – izdelajte aplikacijo Flask

Zdaj lahko izdelate aplikacijo Flask, ki pokliče vaš model in vrne podobne rezultate, vendar na vizualno privlačnejši način.

1. Najprej ustvarite mapo z imenom **web-app** poleg datoteke _notebook.ipynb_ , v kateri je vaša datoteka _ufo-model.pkl_ .

1. V tej mapi ustvarite še tri mape: **static**, z mapo **css** v njej in mapo **templates**. . Zdaj bi morali imeti naslednje datoteke in imenike:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Oglejte si mapo z rešitvijo, da vidite dokončano aplikacijo

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Prva datoteka, ki jo morate ustvariti v mapi _web-app_ , je **requirements.txt** . Tako kot _package.json_ v aplikaciji JavaScript ta datoteka navaja odvisnosti, ki jih aplikacija potrebuje. V datoteko **requirements.txt** dodajte vrstice:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Zdaj zaženite to datoteko tako, da se premaknete v _web-app_:

    ```bash
    cd web-app
    ```

1. V terminal vnesite `pip install`, da namestite knjižnice, navedene v datoteki _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Zdaj ste pripravljeni ustvariti še tri datoteke za dokončanje aplikacije:

    1. Ustvarite **app.py** v korenski mapi.
    2. Ustvarite **index.html** v imeniku _templates_ .
    3. Ustvarite **styles.css** v imeniku _static/css_ .

1. Nato v datoteko _styles.css_ dodajte nekaj slogov:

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

1. Nato dopolnite datoteko _index.html_ :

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

    Oglejte si uporabo predlog v tej datoteki. Bodite pozorni na sintakso »mustache« okoli spremenljivk, ki jih bo posredovala aplikacija, na primer besedila napovedi: `{{}}`. Na voljo je tudi obrazec, ki pošlje napoved na pot `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. V datoteko `app.py` dodajte:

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

    > 💡 Namig: v tem primeru naj bo način za odpravljanje napak izklopljen. Flaskov vgrajeni strežnik je namenjen lokalnemu učenju, ne produkcijskemu gostovanju.

Če zaženete `python app.py` ali `python3 app.py` – vaš spletni strežnik se zažene lokalno, vi pa lahko izpolnite kratek obrazec in dobite odgovor na pereče vprašanje, kje so bili opaženi NLP-ji!

Preden to storite, si oglejte dele datoteke `app.py`:

1. Najprej se naložijo odvisnosti in zažene aplikacija.
1. Nato se uvozi model.
1. Nato se na domači poti upodobi index.html.

Na poti `/predict` se ob oddaji obrazca zgodi več stvari:

1. Aplikacija preveri, ali obrazec vsebuje natanko eno vrednost za vsako poimenovano polje. Vrednost sekund mora biti med 1 in 60, kar ustreza učnim podatkom; zemljepisna širina mora biti med -90 in 90 stopinjami, zemljepisna dolžina pa med -180 in 180 stopinjami. Decimalne vrednosti so dovoljene. Če vrednosti manjkajo, jih je preveč, se ponavljajo, niso številske, niso končne ali so zunaj dovoljenega območja, se obrazec vrne z razlago in stanjem HTTP `400` (bad request).
1. Veljavne vrednosti se shranijo v enovrstični DataFrame z enakimi imeni in vrstnim redom stolpcev kot v učnih podatkih: `Seconds`, `Latitude`, `Longitude`. Vrstni red polj v oddanem obrazcu ne spremeni pomena značilk.
2. Države, ki jih želimo prikazati, se znova upodobijo kot berljivo besedilo na podlagi napovedane kode države, ta vrednost pa se pošlje nazaj v index.html, da se upodobi v predlogi.

Uporaba modela na ta način, s Flaskom in modelom, serializiranim s pickle, je razmeroma preprosta. Najtežje je razumeti obliko podatkov, ki jih je treba poslati modelu za pridobitev napovedi. To je povsem odvisno od načina, kako je bil model naučen. V tem primeru je treba za pridobitev napovedi vnesti tri podatkovne točke.

Za preverjanje dokončanega primera zaženite `python -m unittest discover -s solution/web-app -p test_app.py -v` iz imenika te lekcije. Preizkusi izvedejo celice Python v zvezku z rešitvijo v začasni kopiji, ustvarijo svoj model ter preverijo veljavne napovedi, vrstni red polj, neveljavne vnose, mesto modela in nastavitev odpravljanja napak. Ne prepišejo vašega modela ali zvezka.

V poklicnem okolju lahko vidite, kako pomembna je dobra komunikacija med tistimi, ki učijo model, in tistimi, ki ga uporabljajo v spletni ali mobilni aplikaciji. V našem primeru gre samo za eno osebo – vas!

---

## 🚀 Izziv

Namesto da bi delali v zvezku in model uvozili v aplikacijo Flask, lahko model naučite kar znotraj aplikacije Flask! Poskusite pretvoriti svojo kodo Python v zvezku, morda potem ko očistite podatke, da boste model naučili znotraj aplikacije na poti z imenom `train`. Kakšne so prednosti in slabosti tega pristopa?

## [Kviz po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ponovitev in samostojno učenje

Spletno aplikacijo za uporabo modelov strojnega učenja lahko zgradite na več načinov. Naštejte načine, kako bi lahko uporabili JavaScript ali Python za izdelavo spletne aplikacije, ki izkorišča strojno učenje. Razmislite o arhitekturi: ali naj model ostane v aplikaciji ali naj deluje v oblaku? Če velja slednje, kako bi dostopali do njega? Narišite arhitekturni model spletne rešitve za praktično uporabo strojnega učenja.

## Naloga

[Preizkusite drug model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->