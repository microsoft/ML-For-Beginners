# Creează o aplicație web pentru a utiliza un model de ML

În această lecție, vei antrena un model de ML pe un set de date ieșit din comun: _observații OZN din ultimul secol_, obținute din baza de date NUFORC.

Vei învăța:

- Cum să „pickle-ui” un model antrenat
- Cum să utilizezi acel model într-o aplicație Flask

Vom continua să folosim notebookuri pentru a curăța datele și a ne antrena modelul, dar poți duce procesul un pas mai departe explorând utilizarea unui model „în lumea reală”, ca să spunem așa: într-o aplicație web.

Pentru aceasta, trebuie să creezi o aplicație web folosind Flask.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Crearea unei aplicații

Există mai multe moduri de a crea aplicații web care utilizează modele de învățare automată. Arhitectura web poate influența modul în care este antrenat modelul. Imaginează-ți că lucrezi într-o companie în care grupul de știința datelor a antrenat un model pe care vrea să-l utilizezi într-o aplicație.

### Aspecte de luat în considerare

Trebuie să-ți pui multe întrebări:

- **Este o aplicație web sau mobilă?** Dacă dezvolți o aplicație mobilă sau trebuie să utilizezi modelul într-un context IoT, ai putea folosi [TensorFlow Lite](https://www.tensorflow.org/lite/) și să utilizezi modelul într-o aplicație Android sau iOS.
- **Unde va fi găzduit modelul?** În cloud sau local?
- **Asistență offline.** Trebuie ca aplicația să funcționeze offline?
- **Ce tehnologie a fost utilizată pentru a antrena modelul?** Tehnologia aleasă poate influența instrumentele pe care trebuie să le folosești.
    - **Utilizarea TensorFlow.** Dacă antrenezi un model folosind TensorFlow, de exemplu, acel ecosistem oferă posibilitatea de a converti un model TensorFlow pentru utilizarea într-o aplicație web, folosind [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Utilizarea PyTorch.** Dacă dezvolți un model folosind o bibliotecă precum [PyTorch](https://pytorch.org/), îl poți exporta în format [ONNX](https://onnx.ai/) (Open Neural Network Exchange) pentru utilizarea în aplicații web JavaScript care pot folosi [Onnx Runtime](https://www.onnxruntime.ai/). Această opțiune va fi explorată într-o lecție viitoare pentru un model antrenat cu Scikit-learn.
    - **Utilizarea Lobe.ai sau Azure Custom Vision.** Dacă folosești un sistem ML SaaS (Software as a Service) precum [Lobe.ai](https://lobe.ai/) sau [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) pentru a antrena un model, acest tip de software oferă modalități de a exporta modelul pentru numeroase platforme, inclusiv de a crea un API personalizat, interogat în cloud de aplicația ta online.

Ai și posibilitatea de a crea o aplicație web Flask completă, care să poată antrena modelul chiar într-un browser web. Acest lucru se poate face și folosind TensorFlow.js într-un context JavaScript.

În cazul nostru, deoarece am lucrat cu notebookuri bazate pe Python, să explorăm pașii necesari pentru a exporta un model antrenat dintr-un astfel de notebook într-un format lizibil de o aplicație web creată cu Python.

## Instrumente

Pentru această sarcină, ai nevoie de două instrumente: Flask și Pickle, ambele rulând în Python.

✅ Ce este [Flask](https://palletsprojects.com/p/flask/)? Creatorii îl descriu drept un „micro-framework”. Flask oferă funcțiile de bază ale cadrelor de lucru web folosind Python și un motor de șabloane pentru a crea pagini web. Consultă [acest modul Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) pentru a exersa dezvoltarea cu Flask.

✅ Ce este [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 este un modul Python care serializează și deserializă structura unui obiect Python. Când „pickle-uiești” un model, îi serializezi sau aplatizezi structura pentru a-l utiliza pe web. Atenție: pickle nu este sigur în mod intrinsec, așa că fii prudent dacă ți se cere să „de-pickle-uiești” un fișier. Un fișier pickle are extensia `.pkl`.

## Exercițiu - curăță datele

În această lecție vei folosi date despre 80.000 de observații OZN, colectate de [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Aceste date conțin descrieri interesante ale observațiilor OZN, de exemplu:

- **Descriere lungă, ca exemplu.** „Un bărbat iese dintr-un fascicul de lumină care luminează un câmp cu iarbă noaptea și aleargă spre parcarea Texas Instruments.”
- **Descriere scurtă, ca exemplu.** „Luminile ne-au urmărit.”

Foaia de calcul [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) include coloane despre `city`, `state` și `country` locul în care a avut loc observația, `shape` obiectului `latitude` și `longitude`.

În [notebookul](notebook.ipynb) gol inclus în această lecție:

1. import `pandas`, `matplotlib`, și `numpy` așa cum ai făcut în lecțiile anterioare, apoi importă foaia de calcul ufos. Poți consulta un set de date mostră:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Convertește datele ufos într-un mic dataframe cu titluri noi. Verifică valorile unice din câmpul `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Acum poți reduce volumul de date cu care trebuie să lucrăm, eliminând valorile nule și importând numai observațiile cu durata între 1 și 60 de secunde:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importă biblioteca `LabelEncoder` Scikit-learn pentru a converti valorile text ale țărilor în numere:

    ✅ LabelEncoder codifică datele în ordine alfabetică

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Datele tale ar trebui să arate astfel:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Exercițiu - construiește-ți modelul

Acum te poți pregăti să antrenezi un model, împărțind datele în grupurile de antrenare și testare.

1. Selectează cele trei caracteristici pe care vrei să le utilizezi pentru antrenare drept vectorul X, iar vectorul y va fi `Country`. Trebuie să poți introduce `Seconds`, `Latitude` și `Longitude` și să obții în rezultat un ID de țară.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Antrenează modelul folosind regresia logistică:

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

Acuratețea este destul de bună **(aproximativ 95%)**, ceea ce nu este surprinzător, deoarece `Country` și `Latitude/Longitude` sunt corelate.

Modelul pe care l-ai creat nu este tocmai revoluționar, deoarece ar trebui să poți deduce un `Country` din `Latitude` și `Longitude`, dar este un exercițiu bun de antrenare folosind date brute pe care le-ai curățat și exportat, apoi de utilizare a acestui model într-o aplicație web.

## Exercițiu - „pickle-uiește” modelul

Acum este timpul să _pickle-uiești_ modelul! Poți face acest lucru cu câteva linii de cod. După ce este _pickle-uit_, încarcă modelul pickle-uit și testează-l cu un tablou de date mostră care conține valori pentru secunde, latitudine și longitudine,

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Modelul returnează **'3'**, care este codul de țară pentru Regatul Unit. Uau! 👽

Încarcă numai un fișier pickle creat de tine sau obținut dintr-o sursă de încredere: încărcarea unui fișier pickle poate executa cod Python. Antrenează și salvează modelul în același mediu Python pe care îl folosești pentru Flask, astfel încât versiunile bibliotecilor să corespundă.

## Exercițiu - construiește o aplicație Flask

Acum poți crea o aplicație Flask care să apeleze modelul și să returneze rezultate similare, dar într-un mod mai plăcut vizual.

1. Începe prin a crea un dosar numit **web-app** lângă fișierul _notebook.ipynb_ în care se află fișierul _ufo-model.pkl_ .

1. În acel dosar creează încă trei dosare: **static**, cu un dosar **css** în interiorul său și **templates**. Ar trebui să ai acum următoarele fișiere și directoare:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Consultă dosarul cu soluția pentru a vedea aplicația finalizată

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Primul fișier pe care trebuie să-l creezi în dosarul _web-app_ este **requirements.txt** . La fel ca _package.json_ într-o aplicație JavaScript, acest fișier enumeră dependențele necesare aplicației. În **requirements.txt** adaugă liniile:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Acum execută acest fișier navigând la _web-app_:

    ```bash
    cd web-app
    ```

1. În terminal, tastează `pip install`, pentru a instala bibliotecile enumerate în _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Acum poți crea încă trei fișiere pentru a finaliza aplicația:

    1. Creează **app.py** în dosarul rădăcină.
    2. Creează **index.html** în directorul _templates_ .
    3. Creează **styles.css** în directorul _static/css_ .

1. Completează fișierul _styles.css_ cu câteva stiluri:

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

1. Apoi completează fișierul _index.html_ :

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

    Consultă șabloanele din acest fișier. Observă sintaxa „mustache” din jurul variabilelor furnizate de aplicație, cum ar fi textul predicției: `{{}}`. Există și un formular care trimite o predicție către ruta `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. În `app.py` adaugă:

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

    > 💡 Sfat: lasă modul de depanare dezactivat în acest exemplu. Serverul încorporat Flask este destinat învățării locale, nu găzduirii în producție.

Dacă rulezi `python app.py` sau `python3 app.py` - serverul tău web pornește local și poți completa un scurt formular pentru a obține răspuns la întrebarea arzătoare despre locurile în care au fost observate OZN-uri!

Înainte de a face acest lucru, consultă părțile din `app.py`:

1. Mai întâi, se încarcă dependențele și pornește aplicația.
1. Apoi, se importă modelul.
1. Apoi, index.html este redat pe ruta principală.

Pe ruta `/predict` , se întâmplă mai multe lucruri atunci când este trimis formularul:

1. Aplicația verifică dacă formularul conține exact o valoare pentru fiecare câmp numit. Secundele trebuie să fie între 1 și 60, conform datelor de antrenare; latitudinea trebuie să fie între -90 și 90 de grade, iar longitudinea între -180 și 180 de grade. Sunt acceptate valori zecimale. Valorile lipsă, suplimentare, repetate, nenumerice, nefinite sau în afara intervalului determină retrimiterea formularului împreună cu o explicație și cu starea HTTP `400` (cerere incorectă).
1. Valorile valide sunt plasate într-un DataFrame cu un singur rând, cu aceleași nume și aceeași ordine a coloanelor ca în datele de antrenare: `Seconds`, `Latitude`, `Longitude`. Ordinea câmpurilor trimise în formular nu schimbă semnificația caracteristicilor.
2. Țările pe care dorim să le afișăm sunt redate din nou ca text lizibil, pe baza codului de țară prezis, iar acea valoare este trimisă înapoi către index.html pentru a fi redată în șablon.

Utilizarea unui model în acest fel, cu Flask și un model pickle-uit, este relativ simplă. Cel mai dificil este să înțelegi forma datelor care trebuie trimise modelului pentru a obține o predicție. Totul depinde de modul în care a fost antrenat modelul. În acest caz, trebuie introduse trei valori pentru a obține o predicție.

Pentru a verifica exemplul finalizat, rulează `python -m unittest discover -s solution/web-app -p test_app.py -v` din dosarul acestei lecții. Testele execută celulele Python din notebookul soluției într-o copie temporară, generează propriul model și verifică predicțiile valide, ordinea câmpurilor, intrările nevalide, locația modelului și setarea de depanare. Acestea nu suprascriu modelul sau notebookul tău.

Într-un mediu profesional, poți vedea cât de importantă este comunicarea dintre persoanele care antrenează modelul și cele care îl utilizează într-o aplicație web sau mobilă. În cazul nostru, este vorba de o singură persoană: tu!

---

## 🚀 Provocare

În loc să lucrezi într-un notebook și să imporți modelul în aplicația Flask, ai putea antrena modelul chiar în aplicația Flask! Încearcă să convertești codul Python din notebook, poate după ce datele au fost curățate, astfel încât modelul să fie antrenat în aplicație, pe o rută numită `train`. Care sunt avantajele și dezavantajele acestei abordări?

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Recapitulare și studiu individual

Există multe modalități de a crea o aplicație web care să utilizeze modele ML. Fă o listă cu modurile în care ai putea folosi JavaScript sau Python pentru a crea o aplicație web care valorifică învățarea automată. Gândește-te la arhitectură: modelul ar trebui să rămână în aplicație sau să fie găzduit în cloud? Dacă alegi a doua variantă, cum ai accesa modelul? Desenează o arhitectură pentru o soluție web bazată pe ML.

## Temă

[Încearcă un alt model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->