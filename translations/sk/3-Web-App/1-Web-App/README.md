# Vytvorenie webovej aplikácie na používanie modelu ML

V tejto lekcii natrénujete model ML na súbore údajov, ktorý je doslova z iného sveta: _pozorovania UFO za posledné storočie_, získané z databázy NUFORC.

Naučíte sa:

- Ako „serializovať“ natrénovaný model pomocou pickle
- Ako používať tento model v aplikácii Flask

Budeme naďalej používať notebooky na čistenie údajov a trénovanie modelu, no môžete posunúť tento proces o krok ďalej a preskúmať používanie modelu, takpovediac, „v teréne“: vo webovej aplikácii.

Na to budete potrebovať vytvoriť webovú aplikáciu pomocou Flasku.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Vytvorenie aplikácie

Existuje niekoľko spôsobov, ako vytvárať webové aplikácie využívajúce modely strojového učenia. Architektúra vašej webovej aplikácie môže ovplyvniť spôsob trénovania modelu. Predstavte si, že pracujete vo firme, kde skupina dátových vedcov natrénovala model, ktorý chcete používať v aplikácii.

### Čo treba zvážiť

Musíte si položiť mnoho otázok:

- **Ide o webovú aplikáciu alebo mobilnú aplikáciu?** Ak vytvárate mobilnú aplikáciu alebo potrebujete používať model v kontexte IoT, môžete použiť [TensorFlow Lite](https://www.tensorflow.org/lite/) a používať model v aplikácii pre Android alebo iOS.
- **Kde bude model uložený?** V cloude alebo lokálne?
- **Podpora offline režimu.** Musí aplikácia fungovať offline?
- **Aká technológia sa použila na trénovanie modelu?** Zvolená technológia môže ovplyvniť nástroje, ktoré budete potrebovať.
    - **Použitie TensorFlow.** Ak napríklad trénujete model pomocou TensorFlow, tento ekosystém umožňuje konvertovať model TensorFlow na použitie vo webovej aplikácii pomocou [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Použitie PyTorchu.** Ak vytvárate model pomocou knižnice, ako je [PyTorch](https://pytorch.org/), môžete ho exportovať vo formáte [ONNX](https://onnx.ai/) (Open Neural Network Exchange) na použitie vo webových aplikáciách JavaScriptu, ktoré môžu využívať [Onnx Runtime](https://www.onnxruntime.ai/). Túto možnosť si vyskúšame v budúcej lekcii pri modeli natrénovanom pomocou Scikit-learn.
    - **Použitie Lobe.ai alebo Azure Custom Vision.** Ak používate službu ML typu SaaS (Software as a Service) ako napríklad [Lobe.ai](https://lobe.ai/) alebo [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) na trénovanie modelu, tento typ softvéru poskytuje možnosti exportu modelu pre rôzne platformy vrátane vytvorenia vlastného rozhrania API, ktoré môže vaša online aplikácia dotazovať v cloude.

Môžete tiež vytvoriť celú webovú aplikáciu Flask, ktorá dokáže trénovať samotný model vo webovom prehliadači. Dá sa to urobiť aj pomocou TensorFlow.js v prostredí JavaScriptu.

V našom prípade sme pracovali s notebookmi založenými na Pythone, preto si ukážeme kroky potrebné na export natrénovaného modelu z takéhoto notebooku do formátu, ktorý dokáže čítať webová aplikácia vytvorená v Pythone.

## Nástroje

Na túto úlohu potrebujete dva nástroje: Flask a Pickle, ktoré oba fungujú v Pythone.

✅ Čo je [Flask](https://palletsprojects.com/p/flask/)? Flask jeho tvorcovia označujú za „mikroframework“. Poskytuje základné funkcie webových frameworkov v jazyku Python a šablónovací nástroj na tvorbu webových stránok. Pozrite si [tento vzdelávací modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) a precvičte si tvorbu aplikácií pomocou Flasku.

✅ Čo je [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 je modul Pythonu, ktorý serializuje a deserializuje štruktúru objektov Pythonu. Keď model „serializujete“ pomocou pickle, serializujete alebo sploštíte jeho štruktúru na použitie na webe. Buďte opatrní: pickle nie je zo svojej podstaty bezpečný, preto si dávajte pozor, ak sa zobrazí výzva na „deserializáciu“ súboru. Súbor serializovaný pomocou pickle má príponu `.pkl`.

## Cvičenie – vyčistite údaje

V tejto lekcii použijete údaje o 80 000 pozorovaniach UFO, ktoré zhromaždila organizácia [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Tieto údaje obsahujú zaujímavé opisy pozorovaní UFO, napríklad:

- **Dlhý ukážkový opis.** „Z lúča svetla, ktorý v noci osvetľuje trávnaté pole, vystúpi muž a rozbehne sa k parkovisku spoločnosti Texas Instruments.“
- **Krátky ukážkový opis.** „svetlá nás prenasledovali“

Tabuľka [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) obsahuje stĺpce o `city`, `state` a `country` a o tom, kde k pozorovaniu došlo, o `shape` a jeho `latitude` a `longitude`.

V prázdnom [notebooku](notebook.ipynb) priloženom k tejto lekcii:

1. importujte `pandas`, `matplotlib`a `numpy` rovnako ako v predchádzajúcich lekciách a importujte tabuľku ufos. Môžete si pozrieť ukážkový súbor údajov:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Preveďte údaje ufos na malý dátový rámec s novými názvami stĺpcov. Skontrolujte jedinečné hodnoty v poli `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Teraz môžete zmenšiť množstvo údajov, s ktorými musíme pracovať, odstránením všetkých hodnôt null a importovaním iba pozorovaní s trvaním od 1 do 60 sekúnd:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importujte knižnicu `LabelEncoder` z balíka Scikit-learn, ktorá prevedie textové hodnoty krajín na čísla:

    ✅ LabelEncoder kóduje údaje v abecednom poradí

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Vaše údaje by mali vyzerať takto:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Cvičenie – vytvorte model

Teraz sa môžete pripraviť na trénovanie modelu rozdelením údajov na tréningovú a testovaciu množinu.

1. Vyberte tri príznaky, na ktorých chcete trénovať, ako vektor X. Vektor y bude obsahovať `Country`. Chcete mať možnosť zadať `Seconds`, `Latitude` a `Longitude` a získať ako výsledok ID krajiny.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Natrénujte model pomocou logistickej regresie:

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

Presnosť nie je zlá **(približne 95 %)**, , čo nie je prekvapujúce, keďže `Country` a `Latitude/Longitude` korelujú.

Vytvorený model nie je nijako prevratný, pretože by ste mali vedieť odvodiť `Country` z jeho `Latitude` a `Longitude`, no je to dobré cvičenie na trénovanie modelu zo surových údajov, ktoré ste vyčistili a exportovali, a následné použitie tohto modelu vo webovej aplikácii.

## Cvičenie – „serializujte“ model pomocou pickle

Teraz je čas _serializovať pomocou pickle_ váš model! Môžete to urobiť v niekoľkých riadkoch kódu. Keď bude _serializovaný pomocou pickle_, načítajte serializovaný model a otestujte ho na ukážkovom poli údajov obsahujúcom hodnoty pre sekundy, zemepisnú šírku a zemepisnú dĺžku,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model vráti **'3'**, , čo je kód krajiny pre Spojené kráľovstvo. To je teda zvláštne! 👽! 👽

Načítavajte iba súbor pickle, ktorý ste vytvorili sami alebo získali z dôveryhodného zdroja: pri načítaní súboru pickle sa môže spustiť kód Pythonu. Model trénujte a ukladajte v rovnakom prostredí Pythonu, aké používate pre Flask, aby sa verzie knižníc zhodovali.

> **Ponechajte toto riešenie ako lokálnu ukážku na učenie.** Aplikácia nastavuje `debug=False`, no vstavaný vývojový server Flasku je stále určený na lokálne precvičovanie, nie na produkčné použitie. Nesprístupňujte ho ako verejnú službu; pri nasadzovaní postupujte podľa [pokynov Flasku pre produkčné prostredie](https://flask.palletsprojects.com/en/stable/deploying/).

## Cvičenie – vytvorte aplikáciu Flask

Teraz môžete vytvoriť aplikáciu Flask, ktorá zavolá váš model a vráti podobné výsledky, ale vizuálne príťažlivejším spôsobom.

1. Najprv vytvorte priečinok s názvom **web-app** vedľa súboru _notebook.ipynb_ , v ktorom sa nachádza súbor _ufo-model.pkl_ .

1. V tomto priečinku vytvorte ďalšie tri priečinky: **static**, s priečinkom **css** vo vnútri a priečinkom **templates**. Teraz by ste mali mať nasledujúce súbory a priečinky:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Pozrite si priečinok s riešením, kde nájdete hotovú aplikáciu

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Prvým súborom, ktorý vytvoríte v priečinku _web-app_ , je súbor **requirements.txt** . Podobne ako _package.json_ v aplikácii JavaScript, tento súbor obsahuje zoznam závislostí potrebných pre aplikáciu. Do súboru **requirements.txt** pridajte tieto riadky:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Teraz spustite tento súbor tak, že prejdete do priečinka _web-app_:

    ```bash
    cd web-app
    ```

1. V termináli zadajte `pip install`, aby sa nainštalovali knižnice uvedené v súbore _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Teraz ste pripravení vytvoriť ďalšie tri súbory a dokončiť aplikáciu:

    1. Vytvorte súbor **app.py** v koreňovom priečinku.
    2. Vytvorte súbor **index.html** v priečinku _templates_ .
    3. Vytvorte súbor **styles.css** v priečinku _static/css_ .

1. Doplňte súbor _styles.css_ niekoľkými štýlmi:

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

1. Ďalej doplňte súbor _index.html_ :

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

    Pozrite sa na šablónovanie v tomto súbore. Všimnite si syntax „mustache“ okolo premenných, ktoré poskytne aplikácia, napríklad textu predikcie: `{{}}`. Nachádza sa tu aj formulár, ktorý odošle predikciu na trasu `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Do súboru `app.py` pridajte:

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

    > 💡 Tip: V tomto príklade nechajte režim ladenia vypnutý. Vstavaný server Flasku slúži na lokálne učenie, nie na produkčné hostovanie.

Ak spustíte `python app.py` alebo `python3 app.py` – spustí sa váš webový server lokálne a budete môcť vyplniť krátky formulár, aby ste dostali odpoveď na pálčivú otázku, kde boli spozorované UFO!

Predtým sa pozrite na jednotlivé časti `app.py`:

1. Najprv sa načítajú závislosti a spustí sa aplikácia.
1. Potom sa importuje model.
1. Následne sa na domovskej trase vykreslí index.html.

Na trase `/predict` sa po odoslaní formulára udeje niekoľko vecí:

1. Aplikácia overí, či formulár obsahuje presne jednu hodnotu pre každé pomenované pole. Počet sekúnd musí byť v rozsahu 1 až 60, aby zodpovedal tréningovým údajom; zemepisná šírka musí byť v rozsahu od -90 do 90 stupňov a zemepisná dĺžka v rozsahu od -180 do 180 stupňov. Desatinné hodnoty sú povolené. Ak hodnoty chýbajú, sú nadbytočné, opakujú sa, nie sú číselné alebo konečné, prípadne sú mimo povoleného rozsahu, formulár sa vráti s vysvetlením a stavovým kódom HTTP `400` (bad request).
1. Platné hodnoty sa vložia do jednoradového DataFrame s rovnakými názvami a poradím stĺpcov, aké majú tréningové údaje: `Seconds`, `Latitude`, `Longitude`. Poradie polí vo formulári nemení význam príznakov.
2. Názvy krajín, ktoré chceme zobraziť, sa znova vykreslia ako čitateľný text podľa predikovaného kódu krajiny a táto hodnota sa odošle späť do súboru index.html, aby sa vykreslila v šablóne.

Použitie modelu týmto spôsobom, pomocou Flasku a modelu serializovaného pomocou pickle, je pomerne jednoduché. Najťažšie je pochopiť, aký tvar majú mať údaje odoslané modelu, aby získal predikciu. Všetko závisí od toho, ako bol model natrénovaný. V tomto prípade treba na získanie predikcie zadať tri dátové body.

Ak si chcete hotový príklad vyskúšať, spustite `python -m unittest discover -s solution/web-app -p test_app.py -v` z priečinka tejto lekcie. Testy spúšťajú bunky s kódom Pythonu v notebooku s riešením v dočasnej kópii, vytvoria vlastný model a skontrolujú platné predikcie, poradie polí, neplatné vstupy, umiestnenie modelu a nastavenie ladenia. Neprepíšu váš model ani notebook.

V profesionálnom prostredí si môžete všimnúť, aká dôležitá je dobrá komunikácia medzi ľuďmi, ktorí trénujú model, a tými, ktorí ho používajú vo webovej alebo mobilnej aplikácii. V našom prípade ide o jednu osobu – vás!

---

## 🚀 Výzva

Namiesto práce v notebooku a importovania modelu do aplikácie Flask môžete model natrénovať priamo v aplikácii Flask! Skúste upraviť svoj kód v Pythone v notebooku, napríklad po vyčistení údajov, a natrénovať model priamo v aplikácii na trase s názvom `train`. Aké sú výhody a nevýhody tohto prístupu?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Opakovanie a samoštúdium

Webovú aplikáciu využívajúcu modely strojového učenia možno vytvoriť mnohými spôsobmi. Spíšte, ako by ste mohli pomocou JavaScriptu alebo Pythonu vytvoriť webovú aplikáciu využívajúcu strojové učenie. Zvážte architektúru: má model zostať v aplikácii alebo byť v cloude? Ak má byť v cloude, ako by ste k nemu pristupovali? Nakreslite architektúru webového riešenia využívajúceho strojové učenie.

## Zadanie

[Vyskúšajte iný model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->