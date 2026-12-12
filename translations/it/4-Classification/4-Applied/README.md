# Crea un'app web per consigliare piatti

In questa lezione creerai un modello di classificazione usando alcune delle tecniche apprese nelle lezioni precedenti e il delizioso dataset di piatti usato in tutta questa serie. Inoltre, realizzerai una piccola app web che utilizza un modello salvato, sfruttando il runtime web di Onnx.

Uno degli usi pratici più utili del machine learning è la creazione di sistemi di raccomandazione, e oggi puoi fare il primo passo in questa direzione!

[![Ecco l'app web](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Fai clic sull'immagine qui sopra per guardare un video: Jen Looper crea un'app web usando dati classificati sui piatti

## [Quiz prima della lezione](https://ff-quizzes.netlify.app/en/ml/quiz/25)

In questa lezione imparerai:

- Come creare un modello e salvarlo come modello Onnx
- Come usare Netron per esaminare il modello
- Come usare il tuo modello in un'app web per eseguire inferenze

## Crea il tuo modello

La creazione di sistemi di ML applicato è una parte importante dello sfruttamento di queste tecnologie nei sistemi aziendali. Puoi usare i modelli nelle tue applicazioni web (e quindi usarli anche offline, se necessario) utilizzando Onnx.

In una [lezione precedente](../../3-Web-App/1-Web-App/README.md), hai creato un modello di regressione sugli avvistamenti di UFO, lo hai «serializzato» con pickle e lo hai usato in un'app Flask. Questa architettura è molto utile da conoscere, ma si tratta di un'app Python full-stack e i tuoi requisiti potrebbero prevedere l'uso di un'applicazione JavaScript. 

In questa lezione puoi creare un sistema di base basato su JavaScript per l'inferenza. Prima, però, devi addestrare un modello e convertirlo per usarlo con Onnx.

## Esercizio: addestra un modello di classificazione

Per prima cosa, addestra un modello di classificazione usando il dataset ripulito dei piatti che abbiamo usato. 

1. Inizia importando le librerie utili:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Ti serve '[skl2onnx](https://onnx.ai/sklearn-onnx/)' per convertire il tuo modello Scikit-learn nel formato Onnx.

1. Poi, lavora con i tuoi dati come hai fatto nelle lezioni precedenti, leggendo un file CSV con `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Rimuovi le prime due colonne non necessarie e salva i dati rimanenti come 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Salva le etichette come 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Avvia la procedura di addestramento

Useremo la libreria 'SVC', che offre una buona accuratezza.

1. Importa le librerie appropriate da Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Separa i set di addestramento e di test mantenendo le proporzioni delle classi, quindi bilancia solo il set di addestramento:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Applicare SMOTE prima della suddivisione può causare una fuga di informazioni e gonfiare i punteggi di valutazione. Lascia invariato il set di test: deve contenere solo ricette originali con la loro distribuzione naturale delle classi.

1. Crea un modello di classificazione SVC come hai fatto nella lezione precedente:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Ora verifica il tuo modello chiamando `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Stampa un rapporto di classificazione per verificare la qualità del modello:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Ecco un esempio di rapporto sui dati di test con le ricette originali (i risultati possono variare a seconda delle versioni delle librerie):

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

### Converti il modello in Onnx

Assicurati di eseguire la conversione con il numero corretto di tensori. Questo dataset contiene 380 ingredienti, quindi devi indicare questo numero in `FloatTensorType`:

1. Converti usando un numero di tensori pari a 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Crea l'onnx e salvalo in un file **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Nota: puoi passare [options](https://onnx.ai/sklearn-onnx/parameterized.html) nello script di conversione. In questo caso, abbiamo passato 'nocl' impostandolo su True e 'zipmap' su False. Poiché si tratta di un modello di classificazione, puoi rimuovere ZipMap, che genera un elenco di dizionari (non necessario). `nocl` indica che le informazioni sulle classi sono incluse nel modello. Riduci le dimensioni del modello impostando `nocl` su 'True'. 

Eseguendo l'intero notebook, creerai un modello Onnx e lo salverai in questa cartella.

## Visualizza il tuo modello

I modelli Onnx non sono molto facili da visualizzare in Visual Studio Code, ma esiste un ottimo software gratuito che molti ricercatori usano per visualizzare i modelli e verificare che siano stati creati correttamente. Scarica [Netron](https://github.com/lutzroeder/Netron) e apri il file model.onnx. Puoi visualizzare il tuo semplice modello, con i suoi 380 input e il classificatore:

![Visualizzazione in Netron](../../../../translated_images/it/netron.a05f39410211915e.webp)

Netron è uno strumento utile per visualizzare i modelli.

Ora sei pronto per usare questo pratico modello in un'app web. Creiamo un'app che ti tornerà utile quando aprirai il frigorifero e cercherai di capire quale combinazione degli ingredienti avanzati puoi usare per preparare un determinato piatto, secondo le previsioni del tuo modello.

## Crea un'applicazione web di raccomandazione

Puoi usare il tuo modello direttamente in un'app web. Questa architettura ti permette anche di eseguirlo localmente e persino offline, se necessario. Inizia creando un `index.html` nella stessa cartella in cui hai salvato il tuo `model.onnx` file.

1. In questo file _index.html_, aggiungi il seguente markup:

    ```html
    <!DOCTYPE html>
    <html>
        <header>
            <title>Cuisine Matcher</title>
        </header>
        <body>
            ...
        </body>
    </html>
    ```

1. Ora, all'interno dei tag `body` aggiungi un po' di markup per mostrare un elenco di caselle di controllo con alcuni ingredienti:

    ```html
    <h1>Check your refrigerator. What can you create?</h1>
            <div id="wrapper">
                <div class="boxCont">
                    <input type="checkbox" value="4" class="checkbox">
                    <label>apple</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="247" class="checkbox">
                    <label>pear</label>
                </div>
            
                <div class="boxCont">
                    <input type="checkbox" value="77" class="checkbox">
                    <label>cherry</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="126" class="checkbox">
                    <label>fenugreek</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="302" class="checkbox">
                    <label>sake</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="327" class="checkbox">
                    <label>soy sauce</label>
                </div>
    
                <div class="boxCont">
                    <input type="checkbox" value="112" class="checkbox">
                    <label>cumin</label>
                </div>
            </div>
            <div style="padding-top:10px">
                <button onClick="startInference()">What kind of cuisine can you make?</button>
            </div> 
    ```

    Nota che a ogni casella di controllo viene assegnato un valore. Corrisponde all'indice dell'ingrediente nel dataset. Per esempio, in questo elenco alfabetico la mela si trova nella quinta colonna, quindi il suo valore è '4', perché si inizia a contare da 0. Puoi consultare il [foglio di calcolo degli ingredienti](../../../../4-Classification/data/ingredient_indexes.csv) per trovare l'indice di un determinato ingrediente.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Per prima cosa, importa [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime permette di eseguire i tuoi modelli Onnx su un'ampia gamma di piattaforme hardware, con ottimizzazioni e un'API da usare.

1. Una volta configurato il Runtime, puoi chiamarlo:

    ```html
    <script>
        const ingredients = Array(380).fill(0);
        
        const checks = [...document.querySelectorAll('.checkbox')];
        
        checks.forEach(check => {
            check.addEventListener('change', function() {
                // toggle the state of the ingredient
                // based on the checkbox's value (1 or 0)
                ingredients[check.value] = check.checked ? 1 : 0;
            });
        });

        function testCheckboxes() {
            // validate if at least one checkbox is checked
            return checks.some(check => check.checked);
        }

        async function startInference() {

            let atLeastOneChecked = testCheckboxes()

            if (!atLeastOneChecked) {
                alert('Please select at least one ingredient.');
                return;
            }
            try {
                // create a new session and load the model.
                
                const session = await ort.InferenceSession.create('./model.onnx');

                const input = new ort.Tensor(new Float32Array(ingredients), [1, 380]);
                const feeds = { float_input: input };

                // feed inputs and run
                const results = await session.run(feeds);

                // read from results
                alert('You can enjoy ' + results.label.data[0] + ' cuisine today!')

            } catch (e) {
                console.log(`failed to inference ONNX model`);
                console.error(e);
            }
        }
               
    </script>
    ```

In questo codice succedono diverse cose:

1. Hai creato un array di 380 valori possibili (1 o 0) da impostare e inviare al modello per l'inferenza, a seconda che la casella di controllo di un ingrediente sia selezionata o meno.
2. Hai creato un array di caselle di controllo e un modo per determinare se sono selezionate, in una funzione `init` che viene chiamata all'avvio dell'applicazione. Quando una casella di controllo viene selezionata, l'array `ingredients` viene modificato per riflettere l'ingrediente scelto.
3. Hai creato una `testCheckboxes` funzione che verifica se è stata selezionata almeno una casella di controllo.
4. Usi la `startInference` funzione quando si preme il pulsante e, se è stata selezionata almeno una casella di controllo, avvii l'inferenza.
5. La procedura di inferenza include:
   1. Configurare il caricamento asincrono del modello
   2. Creare una struttura Tensor da inviare al modello
   3. Creare i «feeds» che riflettono l'input `float_input` che hai creato durante l'addestramento del modello (puoi usare Netron per verificare il nome)
   4. Inviare questi «feeds» al modello e attendere una risposta

## Prova la tua applicazione

Apri una sessione del terminale in Visual Studio Code nella cartella in cui si trova il tuo file index.html. Assicurati di aver installato [http-server](https://www.npmjs.com/package/http-server) a livello globale e digita `http-server` nel prompt. Si aprirà una pagina localhost, da cui potrai visualizzare la tua app web. Verifica quale piatto viene consigliato in base ai diversi ingredienti:

![App web degli ingredienti](../../../../translated_images/it/web-app.4c76450cabe20036.webp)

Complimenti, hai creato un'app web di «raccomandazione» con alcuni campi. Dedica un po' di tempo a sviluppare ulteriormente questo sistema!
## 🚀Sfida

La tua app web è molto essenziale, quindi continua a svilupparla usando gli ingredienti e i relativi indici nel [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dataset. Quali combinazioni di sapori si possono usare per preparare un determinato piatto nazionale?

## [Quiz dopo la lezione](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ripasso e studio autonomo

In questa lezione abbiamo solo accennato all'utilità di creare un sistema di raccomandazione per gli ingredienti dei piatti, ma questo ambito delle applicazioni di ML è ricco di esempi. Approfondisci come vengono creati questi sistemi:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Compito 

[Crea un nuovo sistema di raccomandazione](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->