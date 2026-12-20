# Crea un'app Web per usare un modello di ML

In questa lezione addestrerai un modello di ML su un set di dati davvero fuori dal comune: _avvistamenti UFO dell'ultimo secolo_, provenienti dal database di NUFORC.

Imparerai:

- come eseguire il «pickle» di un modello addestrato
- come usare quel modello in un'app Flask

Continueremo a usare i notebook per pulire i dati e addestrare il nostro modello, ma puoi spingerti oltre ed esplorare come usare un modello «sul campo», per così dire: in un'app Web.

Per farlo, devi creare un'app Web usando Flask.

## [Quiz preliminare](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Creazione di un'app

Esistono diversi modi per creare app Web che utilizzano modelli di machine learning. L'architettura Web potrebbe influenzare il modo in cui viene addestrato il modello. Immagina di lavorare in un'azienda in cui il gruppo di data science ha addestrato un modello che vogliono farti usare in un'app.

### Aspetti da considerare

Ci sono molte domande da porsi:

- **Si tratta di un'app Web o di un'app per dispositivi mobili?** Se stai creando un'app per dispositivi mobili o devi usare il modello in un contesto IoT, potresti usare [TensorFlow Lite](https://www.tensorflow.org/lite/) e usare il modello in un'app per Android o iOS.
- **Dove risiederà il modello?** Nel cloud o localmente?
- **Supporto offline.** L'app deve funzionare offline?
- **Quale tecnologia è stata usata per addestrare il modello?** La tecnologia scelta potrebbe influenzare gli strumenti che dovrai usare.
    - **Usare TensorFlow.** Se, ad esempio, stai addestrando un modello con TensorFlow, questo ecosistema consente di convertire un modello TensorFlow per usarlo in un'app Web tramite [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Usare PyTorch.** Se stai creando un modello con una libreria come [PyTorch](https://pytorch.org/), puoi esportarlo nel formato [ONNX](https://onnx.ai/) (Open Neural Network Exchange) per usarlo nelle app Web JavaScript compatibili con [Onnx Runtime](https://www.onnxruntime.ai/). Questa opzione sarà esplorata in una lezione futura per un modello addestrato con Scikit-learn.
    - **Usare Lobe.ai o Azure Custom Vision.** Se usi un servizio SaaS di ML (Software as a Service) come [Lobe.ai](https://lobe.ai/) o [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) per addestrare un modello, questo tipo di software offre modalità per esportarlo su molte piattaforme, inclusa la creazione di un'API personalizzata a cui la tua applicazione online può inviare richieste nel cloud.

Hai anche la possibilità di creare un'intera app Web Flask in grado di addestrare il modello direttamente nel browser. Questo si può fare anche usando TensorFlow.js in un contesto JavaScript.

Per i nostri scopi, dato che abbiamo lavorato con notebook basati su Python, esploriamo i passaggi necessari per esportare un modello addestrato in un notebook in un formato leggibile da un'app Web realizzata con Python.

## Strumenti

Per questa attività ti servono due strumenti: Flask e Pickle, entrambi eseguibili con Python.

✅ Che cos'è [Flask](https://palletsprojects.com/p/flask/)? Definito dai suoi creatori un «micro-framework», Flask offre le funzionalità di base dei framework Web usando Python e un motore di template per creare pagine Web. Dai un'occhiata a [questo modulo Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) per fare pratica nella creazione di app con Flask.

✅ Che cos'è [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 è un modulo Python che serializza e deserializza la struttura di un oggetto Python. Quando esegui il «pickle» di un modello, ne serializzi o appiattisci la struttura per usarla sul Web. Fai attenzione: Pickle non è intrinsecamente sicuro, quindi presta attenzione se ti viene chiesto di deserializzare un file. Un file serializzato con pickle ha l'estensione `.pkl`.

## Esercizio: pulisci i dati

In questa lezione userai i dati di 80.000 avvistamenti UFO raccolti da [NUFORC](https://nuforc.org) (il National UFO Reporting Center). Questi dati contengono alcune descrizioni interessanti di avvistamenti UFO, ad esempio:

- **Descrizione lunga di esempio.** «Un uomo emerge da un fascio di luce che illumina un prato di notte e corre verso il parcheggio della Texas Instruments».
- **Descrizione breve di esempio.** «le luci ci hanno inseguiti».

Il file [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) contiene colonne relative a `city`, `state` e `country` il luogo dell'avvistamento, l'oggetto `shape` e il suo `latitude` e `longitude`.

Nel [notebook vuoto](notebook.ipynb) incluso in questa lezione:

1. importa `pandas`, `matplotlib`, e `numpy` come hai fatto nelle lezioni precedenti, quindi importa il foglio di calcolo ufos. Puoi dare un'occhiata a un campione di dati:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Converti i dati ufos in un piccolo dataframe con nuovi nomi di colonna. Controlla i valori univoci nel campo `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Ora puoi ridurre la quantità di dati da elaborare eliminando tutti i valori nulli e importando solo gli avvistamenti con una durata compresa tra 1 e 60 secondi:

    ```python
    ufos = ufos.dropna()
    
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

## Esercizio: crea il modello

Ora puoi prepararti ad addestrare un modello dividendo i dati in gruppi di training e test.

1. Seleziona le tre caratteristiche su cui vuoi addestrarti come vettore X; il vettore y sarà `Country`. Dovrai poter inserire `Seconds`, `Latitude` e `Longitude` e ottenere in risposta l'ID di un paese.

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
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

La precisione non è male **(circa il 95%)**, il che non sorprende, dato che `Country` e `Latitude/Longitude` sono correlati.

Il modello che hai creato non è particolarmente innovativo, perché dovresti riuscire a dedurre un `Country` dal suo `Latitude` e `Longitude`, ma è un buon esercizio provare ad addestrare un modello partendo da dati grezzi che hai pulito ed esportato, per poi usarlo in un'app Web.

## Esercizio: esegui il «pickle» del modello

Ora è il momento di _serializzare con pickle_ il modello! Puoi farlo con poche righe di codice. Una volta _serializzato con pickle_, carica il modello serializzato e provalo con un array di dati di esempio contenente valori di secondi, latitudine e longitudine,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

Il modello restituisce **'3'**, che è il codice del Regno Unito. Incredibile! 👽

Carica solo file pickle che hai creato tu o che provengono da una fonte attendibile: il caricamento di un file pickle può eseguire codice Python. Addestra e salva il modello nello stesso ambiente Python che userai con Flask, così le versioni delle librerie corrispondono.

> **Usalo solo come demo didattica locale.** L'app imposta `debug=False`, ma il server di sviluppo integrato di Flask è comunque destinato alla pratica in locale, non all'uso in produzione. Non esporlo come servizio pubblico; per la distribuzione, segui le [indicazioni di Flask per la produzione](https://flask.palletsprojects.com/en/stable/deploying/).

## Esercizio: crea un'app Flask

Ora puoi creare un'app Flask che richiama il modello e restituisce risultati simili, ma in modo più gradevole dal punto di vista visivo.

1. Inizia creando una cartella chiamata **web-app** accanto al _notebook.ipynb_ in cui si trova il file _ufo-model.pkl_ .

1. Crea altre tre cartelle al suo interno: **static**, con una cartella **css** al suo interno e **templates**. A questo punto dovresti avere i seguenti file e directory:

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

1. Il primo file da creare nella cartella _web-app_ è il file **requirements.txt** . Come _package.json_ in un'app JavaScript, questo file elenca le dipendenze necessarie all'app. In **requirements.txt** aggiungi le righe:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Ora esegui questo file spostandoti nella directory _web-app_:

    ```bash
    cd web-app
    ```

1. Nel terminale digita `pip install`, per installare le librerie elencate in _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Ora puoi creare altri tre file per completare l'app:

    1. Crea **app.py** nella cartella principale.
    2. Crea **index.html** nella directory _templates_ .
    3. Crea **styles.css** nella directory _static/css_ .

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

    Dai un'occhiata ai template di questo file. Nota la sintassi «mustache» attorno alle variabili fornite dall'app, come il testo della previsione: `{{}}`. È presente anche un modulo che invia una previsione alla route `/predict` .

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

    > 💡 Suggerimento: per questo esempio lascia disattivata la modalità di debug. Il server integrato di Flask serve per imparare in locale, non per ospitare applicazioni in produzione.

Se esegui `python app.py` o `python3 app.py` - il tuo server Web si avvia localmente e puoi compilare un breve modulo per ottenere una risposta alla tua domanda scottante: dove sono stati avvistati gli UFO!

Prima di farlo, dai un'occhiata alle parti di `app.py`:

1. Per prima cosa, vengono caricate le dipendenze e avviata l'app.
1. Poi viene importato il modello.
1. Infine, index.html viene renderizzato nella route home.

Nella route `/predict` , quando viene inviato il modulo succedono diverse cose:

1. L'app verifica che il modulo contenga esattamente un valore per ogni campo denominato. I secondi devono essere compresi tra 1 e 60, in linea con i dati di training; la latitudine deve essere compresa tra -90 e 90 gradi e la longitudine tra -180 e 180 gradi. Sono accettati valori decimali. Se i valori sono mancanti, aggiuntivi, ripetuti, non numerici, non finiti o fuori intervallo, viene restituito il modulo con una spiegazione e lo stato HTTP `400` (richiesta non valida).
1. I valori validi vengono inseriti in un DataFrame con una sola riga, con gli stessi nomi e lo stesso ordine delle colonne dei dati di training: `Seconds`, `Latitude`, `Longitude`. L'ordine dei campi inviati nel modulo non cambia il significato delle caratteristiche.
2. I paesi che vogliamo visualizzare vengono nuovamente convertiti dal codice del paese previsto in testo leggibile; questo valore viene poi inviato a index.html per il rendering nel template.

Usare un modello in questo modo, con Flask e un modello serializzato con pickle, è relativamente semplice. La parte più difficile è capire quale forma devono avere i dati da inviare al modello per ottenere una previsione. Tutto dipende da come è stato addestrato il modello. In questo caso, per ottenere una previsione è necessario inserire tre punti dati.

Per verificare l'esempio completo, esegui `python -m unittest discover -s solution/web-app -p test_app.py -v` dalla directory di questa lezione. I test eseguono le celle Python del notebook della soluzione in una copia temporanea, generano un modello autonomamente e verificano le previsioni valide, l'ordine dei campi, gli input non validi, la posizione del modello e l'impostazione di debug. Non sovrascrivono il tuo modello né il notebook.

In un contesto professionale, è facile capire quanto sia importante una buona comunicazione tra chi addestra il modello e chi lo usa in un'app Web o per dispositivi mobili. Nel nostro caso, si tratta di una sola persona: tu!

---

## 🚀 Sfida

Invece di lavorare in un notebook e importare il modello nell'app Flask, potresti addestrare il modello direttamente nell'app Flask! Prova a convertire il tuo codice Python nel notebook, magari dopo aver ripulito i dati, per addestrare il modello direttamente dall'interno dell'app su una route chiamata `train`. Quali sono i vantaggi e gli svantaggi di adottare questo metodo?

## [Quiz post-lezione](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Ripasso e studio autonomo

Esistono molti modi per creare un'app web che utilizzi modelli di ML. Fai un elenco dei modi in cui potresti usare JavaScript o Python per creare un'app web che sfrutti il machine learning. Considera l'architettura: il modello dovrebbe rimanere nell'app o risiedere nel cloud? In quest'ultimo caso, come potresti accedervi? Disegna un modello architetturale per una soluzione web di ML applicato.

## Compito

[Prova un modello diverso](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->