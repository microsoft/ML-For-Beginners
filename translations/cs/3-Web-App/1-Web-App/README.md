# Vytvoření webové aplikace pro využití modelu ML

V této lekci natrénujete model ML na datové sadě, která je opravdu z jiného světa: _pozorování UFO za poslední století_, získaná z databáze NUFORC.

Naučíte se:

- Jak „serializovat“ natrénovaný model pomocí pickle
- Jak tento model použít v aplikaci Flask

Budeme dál používat notebooky k čištění dat a trénování modelu, ale můžete tento proces posunout ještě o krok dál a vyzkoušet si použití modelu „v terénu“, tedy ve webové aplikaci.

K tomu je potřeba vytvořit webovou aplikaci pomocí Flasku.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Vytvoření aplikace

Existuje několik způsobů, jak vytvářet webové aplikace využívající modely strojového učení. Architektura webové aplikace může ovlivnit způsob trénování modelu. Představte si, že pracujete ve firmě, kde skupina datových vědců natrénovala model, který chcete použít v aplikaci.

### Co je třeba zvážit

Musíte si položit řadu otázek:

- **Jde o webovou, nebo mobilní aplikaci?** Pokud vytváříte mobilní aplikaci nebo potřebujete model používat v kontextu IoT, můžete využít [TensorFlow Lite](https://www.tensorflow.org/lite/) a použít model v aplikaci pro Android nebo iOS.
- **Kde bude model umístěn?** V cloudu, nebo lokálně?
- **Podpora offline režimu.** Musí aplikace fungovat offline?
- **Jaká technologie byla použita k trénování modelu?** Zvolená technologie může ovlivnit, jaké nástroje budete potřebovat.
    - **Použití TensorFlow.** Pokud například trénujete model pomocí TensorFlow, tento ekosystém umožňuje převést model TensorFlow pro použití ve webové aplikaci pomocí [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Použití PyTorch.** Pokud vytváříte model pomocí knihovny, jako je [PyTorch](https://pytorch.org/), můžete ho exportovat ve formátu [ONNX](https://onnx.ai/) (Open Neural Network Exchange) pro použití ve webových aplikacích JavaScriptu, které mohou využívat [Onnx Runtime](https://www.onnxruntime.ai/). Tuto možnost pro model natrénovaný pomocí Scikit-learn prozkoumáme v některé z dalších lekcí.
    - **Použití Lobe.ai nebo Azure Custom Vision.** Pokud k trénování modelu používáte systém ML SaaS (software jako služba) jako například [Lobe.ai](https://lobe.ai/) nebo [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) , tento typ softwaru nabízí možnosti exportu modelu pro různé platformy, včetně vytvoření vlastního API, které může vaše online aplikace volat v cloudu.

Můžete také vytvořit celou webovou aplikaci Flask, která dokáže model natrénovat přímo ve webovém prohlížeči. To lze provést také pomocí TensorFlow.js v prostředí JavaScriptu.

V našem případě jsme pracovali s notebooky založenými na Pythonu, proto si projdeme kroky potřebné k exportu natrénovaného modelu z takového notebooku do formátu, který dokáže číst webová aplikace vytvořená v Pythonu.

## Nástroje

K tomuto úkolu potřebujete dva nástroje: Flask a Pickle. Oba fungují v Pythonu.

✅ Co je [Flask](https://palletsprojects.com/p/flask/)? Flask jeho tvůrci označují jako „mikroframework“. Poskytuje základní funkce webových frameworků v Pythonu a šablonovací engine pro tvorbu webových stránek. Podívejte se na [tento výukový modul](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) a procvičte si tvorbu aplikací pomocí Flasku.

✅ Co je [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 je modul Pythonu, který serializuje a deserializuje strukturu objektů Pythonu. Když model „serializujete“ pomocí pickle, převedete jeho strukturu do podoby vhodné pro použití na webu. Buďte opatrní: pickle není ze své podstaty bezpečné, proto dávejte pozor, pokud budete vyzváni k „deserializaci“ souboru. Soubor serializovaný pomocí pickle má příponu `.pkl`.

## Cvičení – vyčistěte data

V této lekci budete pracovat s údaji o 80 000 pozorováních UFO, které shromáždila organizace [NUFORC](https://nuforc.org) (Národní centrum pro hlášení UFO). Tato data obsahují zajímavé popisy pozorování UFO, například:

- **Dlouhý příklad popisu.** „Muž vystoupí z paprsku světla, který v noci ozařuje travnaté pole, a rozběhne se k parkovišti společnosti Texas Instruments.“
- **Krátký příklad popisu.** „Světla nás pronásledovala.“

Tabulka [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) obsahuje sloupce s údaji o `city`, `state` a `country` místě pozorování, `shape` objektu `latitude` a `longitude`.

V prázdném [notebooku](notebook.ipynb) přiloženém k této lekci:

1. naimportujte `pandas`, `matplotlib`, jak jste to dělali v předchozích lekcích, a načtěte tabulku UFO. Můžete se podívat na ukázkovou datovou sadu: `numpy` stejně jako v předchozích lekcích a naimportujte tabulku UFO. Můžete si prohlédnout ukázkovou datovou sadu:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Převeďte data UFO na malý DataFrame s novými názvy sloupců. Zkontrolujte jedinečné hodnoty ve sloupci `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Nyní můžete zmenšit objem dat, se kterými budeme pracovat, odstraněním všech prázdných hodnot a načtením pouze pozorování trvajících 1–60 sekund:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Naimportujte knihovnu `LabelEncoder` Scikit-learn, která převede textové hodnoty zemí na čísla:

    ✅ LabelEncoder kóduje data v abecedním pořadí

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Vaše data by měla vypadat takto:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Cvičení – sestavte model

Nyní se můžete připravit na trénování modelu rozdělením dat na trénovací a testovací skupinu.

1. Vyberte tři příznaky, na kterých chcete model trénovat, jako vektor X. Vektor y bude obsahovat `Country`. Měli byste být schopni zadat `Seconds`, `Latitude` a `Longitude` a získat odpovídající ID země.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Natrénujte model pomocí logistické regrese:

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

Přesnost není špatná **(zhruba 95 %)**, což není překvapivé, protože `Country` a `Latitude/Longitude` spolu souvisejí.

Vytvořený model není nijak převratný, protože byste měli být schopni odvodit `Country` z jeho `Latitude` a `Longitude`, ale je to dobré cvičení, při kterém natrénujete model z nezpracovaných dat, která jste vyčistili a exportovali, a pak ho použijete ve webové aplikaci.

## Cvičení – serializujte model pomocí pickle

Nyní je čas _serializovat pomocí pickle_ váš model! Můžete to udělat pomocí několika řádků kódu. Jakmile bude _serializovaný pomocí pickle_, , načtěte serializovaný model a otestujte ho na ukázkovém poli dat obsahujícím hodnoty sekund, zeměpisné šířky a délky,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Model vrátí **'3'**, , což je kód země pro Spojené království. To je ale divočina! 👽

Načítejte pouze soubor pickle, který jste sami vytvořili nebo získali z důvěryhodného zdroje: při načtení souboru pickle se může spustit kód Pythonu. Model natrénujte a uložte ve stejném prostředí Pythonu, ve kterém používáte Flask, aby se verze knihoven shodovaly.

> **Považujte tuto aplikaci za místní ukázku pro výuku.** Aplikace nastavuje `debug=False`, ale vestavěný vývojový server Flasku je určen pouze k místnímu procvičování, nikoli k produkčnímu nasazení. Nezpřístupňujte ho jako veřejnou službu; při nasazování postupujte podle [pokynů Flasku pro produkční prostředí](https://flask.palletsprojects.com/en/stable/deploying/).

## Cvičení – vytvořte aplikaci Flask

Nyní můžete vytvořit aplikaci Flask, která zavolá váš model a vrátí podobné výsledky, ale vizuálně příjemnější formou.

1. Nejprve vytvořte složku s názvem **web-app** vedle souboru _notebook.ipynb_ , ve kterém se nachází váš soubor _ufo-model.pkl_ .

1. V této složce vytvořte další tři složky: **static**, a uvnitř ní složku **css** a také složku **templates**. Nyní byste měli mít následující soubory a adresáře:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Dokončenou aplikaci si můžete prohlédnout ve složce s řešením

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Prvním souborem, který vytvoříte ve složce _web-app_ , je soubor **requirements.txt** . Stejně jako _package.json_ v aplikaci JavaScriptu obsahuje tento soubor seznam závislostí, které aplikace potřebuje. Do souboru **requirements.txt** přidejte tyto řádky:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Nyní spusťte tento soubor tak, že přejdete do složky _web-app_:

    ```bash
    cd web-app
    ```

1. V terminálu zadejte `pip install`, čímž nainstalujete knihovny uvedené v souboru _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Nyní můžete vytvořit další tři soubory potřebné k dokončení aplikace:

    1. V kořenové složce vytvořte soubor **app.py** .
    2. Vytvořte soubor **index.html** ve složce _templates_ .
    3. Vytvořte soubor **styles.css** ve složce _static/css_ .

1. Doplňte soubor _styles.css_ několika styly:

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

1. Dále doplňte soubor _index.html_ :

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

    Podívejte se na šablonování v tomto souboru. Všimněte si syntaxe „mustache“ kolem proměnných, které dodá aplikace, například textu s předpovědí: `{{}}`. K dispozici je také formulář, který odešle předpověď na trasu `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Do souboru `app.py` přidejte:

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

    > 💡 Tip: V tomto příkladu nechte ladicí režim vypnutý. Vestavěný server Flasku je určen k místnímu procvičování, nikoli k produkčnímu hostování.

Pokud spustíte `python app.py` nebo `python3 app.py` – webový server se spustí místně a vy můžete vyplnit krátký formulář, abyste získali odpověď na palčivou otázku, kde byla spatřena UFO!

Než to uděláte, podívejte se na části souboru `app.py`:

1. Nejprve se načtou závislosti a spustí aplikace.
1. Poté se naimportuje model.
1. Nakonec se na domovské trase vykreslí soubor index.html.

Na trase `/predict` se po odeslání formuláře odehraje několik věcí:

1. Aplikace ověří, že formulář obsahuje právě jednu hodnotu pro každé pojmenované pole. Počet sekund musí být v rozmezí 1 až 60, stejně jako v trénovacích datech; zeměpisná šířka musí být v rozmezí −90 až 90 stupňů a zeměpisná délka v rozmezí −180 až 180 stupňů. Desetinné hodnoty jsou povolené. Pokud některá hodnota chybí, je navíc, opakuje se, není číselná, není konečná nebo je mimo povolený rozsah, formulář se vrátí s vysvětlením a stavovým kódem HTTP `400` (bad request).
1. Platné hodnoty se vloží do jednořádkového DataFrame se stejnými názvy a pořadím sloupců, jako mají trénovací data: `Seconds`, `Latitude`, `Longitude`. Pořadí polí odeslaného formuláře nemění význam příznaků.
2. Názvy zemí, které chceme zobrazit, se převedou z předpovězeného kódu země na čitelný text a tato hodnota se odešle zpět do souboru index.html, kde se vykreslí v šabloně.

Použití modelu tímto způsobem, tedy s Flaskem a modelem serializovaným pomocí pickle, je poměrně jednoduché. Nejtěžší je pochopit, jaký tvar mají mít data odesílaná modelu, aby vytvořil předpověď. To závisí na způsobu, jakým byl model natrénován. V tomto případě je třeba zadat tři datové body, aby bylo možné získat předpověď.

Dokončený příklad ověříte spuštěním `python -m unittest discover -s solution/web-app -p test_app.py -v` z adresáře této lekce. Testy spustí buňky Pythonu z notebooku s řešením v dočasné kopii, vygenerují vlastní model a ověří platné předpovědi, pořadí polí, neplatné vstupy, umístění modelu a nastavení ladění. Váš model ani notebook nepřepíší.

V profesionálním prostředí je vidět, jak důležitá je dobrá komunikace mezi lidmi, kteří model trénují, a těmi, kteří ho používají ve webové nebo mobilní aplikaci. V našem případě jde jen o jednu osobu: vás!

---

## 🚀 Výzva

Místo práce v notebooku a importování modelu do aplikace Flask můžete model natrénovat přímo v aplikaci Flask! Zkuste převést svůj kód v Pythonu z notebooku, třeba až po vyčištění dat, abyste model natrénovali přímo v aplikaci na trase s názvem `train`. Jaké jsou výhody a nevýhody tohoto přístupu?

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Opakování a samostudium

Webovou aplikaci využívající modely strojového učení lze vytvořit mnoha způsoby. Sepište, jakými způsoby byste mohli pomocí JavaScriptu nebo Pythonu vytvořit webovou aplikaci využívající strojové učení. Zvažte architekturu: měl by model zůstat v aplikaci, nebo běžet v cloudu? Pokud v cloudu, jak byste k němu přistupovali? Znázorněte architekturu webového řešení využívajícího strojové učení.

## Úkol

[Vyzkoušejte jiný model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->