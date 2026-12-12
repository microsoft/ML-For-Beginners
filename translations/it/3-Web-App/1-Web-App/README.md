# Crea un'app web per usare un modello di ML

In questa lezione addestrerai un modello di ML su un set di dati davvero fuori dal comune: _avvistamenti di UFO nell'ultimo secolo_, provenienti dal database del NUFORC.

Imparerai:

- Come serializzare un modello addestrato con «pickle»
- Come usare quel modello in un'app Flask

Continueremo a usare i notebook per pulire i dati e addestrare il nostro modello, ma puoi spingerti oltre esplorando l'uso di un modello «sul campo», per così dire: in un'app web.

Per farlo, devi creare un'app web usando Flask.

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Creare un'app

Esistono diversi modi per creare app web che utilizzano modelli di machine learning. La tua architettura web può influenzare il modo in cui viene addestrato il modello. Immagina di lavorare in un'azienda in cui il gruppo di data science ha addestrato un modello che vuole farti usare in un'app.

### Aspetti da considerare

Ci sono molte domande da porsi:

- **È un'app web o un'app per dispositivi mobili?** Se stai creando un'app per dispositivi mobili o devi usare il modello in un contesto IoT, potresti usare [TensorFlow Lite](https://www.tensorflow.org/lite/) e usare il modello in un'app Android o iOS.
- **Dove risiederà il modello?** Nel cloud o localmente?
- **Supporto offline.** L'app deve funzionare offline?
- **Quale tecnologia è stata usata per addestrare il modello?** La tecnologia scelta può influenzare gli strumenti da usare.
    - **Uso di TensorFlow.** Se, ad esempio, stai addestrando un modello con TensorFlow, quell'ecosistema consente di convertire un modello TensorFlow per usarlo in un'app web tramite [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Uso di PyTorch.** Se stai creando un modello usando una libreria come [PyTorch](https://pytorch.org/), puoi esportarlo in formato [ONNX](https://onnx.ai/) (Open Neural Network Exchange) per usarlo in app web JavaScript che possono utilizzare [Onnx Runtime](https://www.onnxruntime.ai/). Questa opzione sarà approfondita in una lezione futura, con un modello addestrato con Scikit-learn.
    - **Uso di Lobe.ai o Azure Custom Vision.** Se usi un servizio SaaS di ML (Software as a Service) come [Lobe.ai](https://lobe.ai/) o [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) per addestrare un modello, questo tipo di software offre modi per esportare il modello su molte piattaforme, inclusa la creazione di un'API personalizzata che la tua applicazione online può interrogare nel cloud.

Hai anche la possibilità di creare un'intera app web Flask in grado di addestrare il modello direttamente nel browser. Puoi farlo anche usando TensorFlow.js in un contesto JavaScript.

Ai fini di questa lezione, dato che abbiamo lavorato con notebook basati su Python, esploriamo i passaggi necessari per esportare da un notebook un modello addestrato in un formato leggibile da un'app web creata con Python.

## Strumenti

Per questa attività ti servono due strumenti: Flask e Pickle, entrambi eseguiti in Python.

✅ Che cos'è [Flask](https://palletsprojects.com/p/flask/)? Definito dai suoi creatori come un «micro-framework», Flask offre le funzionalità di base dei framework web usando Python e un motore di template per creare pagine web. Dai un'occhiata a [questo modulo Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) per fare pratica con Flask.

✅ Che cos'è [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 è un modulo Python che serializza e deserializza la struttura di un oggetto Python. Quando serializzi un modello con «pickle», ne serializzi, o appiattisci, la struttura per usarlo sul web. Fai attenzione: pickle non è intrinsecamente sicuro, quindi procedi con cautela se ti viene chiesto di deserializzare un file. Un file serializzato con pickle ha il suffisso `.pkl`.

## Esercizio: pulisci i dati

In questa lezione userai i dati relativi a 80.000 avvistamenti di UFO raccolti da [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Questi dati contengono alcune descrizioni interessanti degli avvistamenti di UFO, ad esempio:

- **Esempio di descrizione lunga.** «Un uomo emerge da un fascio di luce che illumina un prato di notte e corre verso il parcheggio della Texas Instruments».
- **Esempio di descrizione breve.** «Le luci ci hanno inseguiti».

Il file [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) include colonne relative a `city`, `state` e `country` e la sua `shape` e `latitude` Il foglio di calcolo include colonne relative a `longitude`.

Nel [notebook](notebook.ipynb) vuoto incluso in questa lezione:

1. import `pandas`, `matplotlib`, e `numpy` come hai fatto nelle lezioni precedenti e importa il foglio di calcolo ufos. Puoi dare un'occhiata a un esempio di set di dati:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Converti i dati sugli UFO in un piccolo dataframe con nuove intestazioni. Controlla i valori univoci nel campo `Country` campo.

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Ora puoi ridurre la quantità di dati da elaborare eliminando i valori nulli e importando solo gli avvistamenti di durata compresa tra 1 e 60 secondi:

    ```python
    ufos.dropna(inplace=True)
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importa la libreria `LabelEncoder` di Scikit-learn per convertire i valori testuali dei paesi in numeri:

    ✅ LabelEncoder codifica i dati in ordine alfabetico

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    I dati dovrebbero avere questo aspetto:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Esercizio: crea il tuo modello

Ora puoi prepararti ad addestrare un modello dividendo i dati in un gruppo di addestramento e uno di test.

1. Seleziona le tre caratteristiche su cui vuoi addestrare il modello come vettore X; il vettore y sarà `Country`. Dovrai poter inserire `Seconds`, `Latitude` e `Longitude` e ottenere in risposta l'ID di un paese.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Addestra il modello usando la regressione logistica:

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

La precisione non è male **(circa il 95%)**, il che non sorprende, dato che `Country` e `Latitude/Longitude` sono correlati.

Il modello che hai creato non è molto rivoluzionario, perché dovresti riuscire a dedurre un `Country` dalla sua `Latitude` e `Longitude`, ma è un buon esercizio per provare ad addestrare un modello partendo dai dati grezzi che hai pulito ed esportato, per poi usarlo in un'app web.

## Esercizio: serializza il modello con «pickle»

Ora è il momento di _serializzare con pickle_ il tuo modello! Puoi farlo con poche righe di codice. Una volta _serializzato con pickle_, carica il modello serializzato e provalo con un array di dati di esempio contenente valori per i secondi, la latitudine e la longitudine,

```python
import pickle
model_filename = 'ufo-model.pkl'
pickle.dump(model, open(model_filename,'wb'))

model = pickle.load(open('ufo-model.pkl','rb'))
print(model.predict([[50,44,-12]]))
```

Il modello restituisce **'3'**, che è il codice paese del Regno Unito. Incredibile! 👽

Carica solo file pickle che hai creato tu o che provengono da una fonte attendibile: il caricamento di un file pickle può eseguire codice Python. Addestra e salva il modello nello stesso ambiente Python che usi per Flask, così le versioni delle librerie coincidono.

## Esercizio: crea un'app Flask

Ora puoi creare un'app Flask che richiama il modello e restituisce risultati simili, ma in modo più gradevole alla vista.

1. Inizia creando una cartella chiamata **web-app** accanto al file _notebook.ipynb_ in cui si trova il file _ufo-model.pkl_ .

1. In quella cartella crea altre tre cartelle: **static**, con una cartella **css** al suo interno, e **templates**. Ora dovresti avere i seguenti file e cartelle:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Consulta la cartella della soluzione per vedere l'app completa

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. Il primo file da creare nella cartella _web-app_ è il file **requirements.txt** . Come _package.json_ in un'app JavaScript, questo file elenca le dipendenze necessarie all'app. In **requirements.txt** aggiungi queste righe:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Ora esegui questo file spostandoti nella cartella _web-app_:

    ```bash
    cd web-app
    ```

1. Nel terminale digita `pip install`, per installare le librerie elencate in _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Ora puoi creare altri tre file per completare l'app:

    1. Crea **app.py** nella cartella principale.
    2. Crea **index.html** nella cartella _templates_ .
    3. Crea **styles.css** nella cartella _static/css_ .

1. Aggiungi alcuni stili al file _styles.css_ :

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

1. Poi completa il file _index.html_ :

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

    Esamina i template in questo file. Nota la sintassi «mustache» attorno alle variabili fornite dall'app, come il testo della previsione: `{{}}`. C'è anche un modulo che invia una previsione alla route `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. In `app.py` aggiungi:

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

    > 💡 Suggerimento: per questo esempio, lascia disattivata la modalità di debug. Il server integrato di Flask è pensato per l'apprendimento in locale, non per l'hosting in produzione.

Se esegui `python app.py` o `python3 app.py` - il server web si avvia localmente e puoi compilare un breve modulo per ottenere una risposta alla tua domanda scottante su dove sono stati avvistati gli UFO!

Prima di farlo, dai un'occhiata alle parti di `app.py`:

1. Per prima cosa vengono caricate le dipendenze e avviata l'app.
1. Poi viene importato il modello.
1. Infine, index.html viene renderizzato nella route principale.

Nella route `/predict` , quando viene inviato il modulo accadono diverse cose:

1. L'app verifica che il modulo contenga esattamente un valore per ciascun campo denominato. I secondi devono essere compresi tra 1 e 60, in linea con i dati di addestramento; la latitudine deve essere compresa tra -90 e 90 gradi e la longitudine tra -180 e 180 gradi. Sono accettati valori decimali. Se i valori sono mancanti, aggiuntivi, ripetuti, non numerici, non finiti o fuori intervallo, il modulo viene restituito con una spiegazione e lo stato HTTP `400` (Bad Request).
1. I valori validi vengono inseriti in un DataFrame di una riga con gli stessi nomi e lo stesso ordine delle colonne dei dati di addestramento: `Seconds`, `Latitude`, `Longitude`. L'ordine dei campi inviati nel modulo non cambia il significato delle caratteristiche.
2. I Paesi che vogliamo mostrare vengono riformattati in testo leggibile a partire dal codice paese previsto, e tale valore viene rinviato a index.html per essere visualizzato nel template.

Usare un modello in questo modo, con Flask e un modello serializzato con pickle, è relativamente semplice. La parte più difficile è capire quale forma devono avere i dati da inviare al modello per ottenere una previsione. Dipende tutto da come è stato addestrato il modello. Per ottenere una previsione, in questo caso occorre inserire tre valori.

Per verificare l'esempio completo, esegui `python -m unittest discover -s solution/web-app -p test_app.py -v` dalla cartella della lezione. I test eseguono le celle Python del notebook della soluzione in una copia temporanea, generano un modello autonomamente e verificano le previsioni valide, l'ordine dei campi, gli input non validi, la posizione del modello e l'impostazione di debug. Non sovrascrivono il modello né il notebook.

In un contesto professionale, si capisce quanto sia necessaria una buona comunicazione tra chi addestra il modello e chi lo usa in un'app web o per dispositivi mobili. Nel nostro caso, si tratta di una sola persona: tu!

---

## 🚀 Sfida

Invece di lavorare in un notebook e importare il modello nell'app Flask, potresti addestrare il modello direttamente nell'app Flask! Prova a convertire il codice Python del notebook, magari dopo aver pulito i dati, per addestrare il modello nell'app tramite una route chiamata `train`. Quali sono i vantaggi e gli svantaggi di questo approccio?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ripasso e studio autonomo

Esistono molti modi per creare un'applicazione web che utilizzi modelli di machine learning. Fai un elenco dei modi in cui potresti usare JavaScript o Python per creare un'applicazione web che sfrutti il machine learning. Considera l'architettura: il modello dovrebbe rimanere nell'app o risiedere nel cloud? In quest'ultimo caso, come vi accederesti? Disegna un modello architetturale per una soluzione web di machine learning applicato.

## Compito

[Prova un modello diverso](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->