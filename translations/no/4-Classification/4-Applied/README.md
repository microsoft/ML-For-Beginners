# Bygg en nettapp for kjøkkenanbefalinger

I denne leksjonen skal du bygge en klassifiseringsmodell ved hjelp av noen av teknikkene du har lært i tidligere leksjoner, og det deilige kjøkkendatasettet som er brukt gjennom hele denne serien. I tillegg skal du bygge en liten nettapp som bruker en lagret modell ved hjelp av Onnx sin kjøretid for nettlesere.

En av de mest nyttige praktiske bruksområdene for maskinlæring er å bygge anbefalingssystemer, og du kan ta det første steget i den retningen i dag!

[![Her er nettappen](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klikk på bildet ovenfor for å se en video: Jen Looper bygger en nettapp ved hjelp av klassifiserte kjøkkendata

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/25)

I denne leksjonen lærer du:

- Hvordan du bygger en modell og lagrer den som en Onnx-modell
- Hvordan du bruker Netron til å inspisere modellen
- Hvordan du bruker modellen i en nettapp til inferens

## Bygg modellen din

Å bygge systemer for anvendt maskinlæring er en viktig del av å ta i bruk disse teknologiene i virksomhetens systemer. Du kan bruke modeller i nettapplikasjonene dine (og dermed bruke dem i en frakoblet kontekst ved behov) ved å bruke Onnx.

I en [tidligere leksjon](../../3-Web-App/1-Web-App/README.md), bygde du en regresjonsmodell om UFO-observasjoner, «syltet» den og brukte den i en Flask-app. Selv om denne arkitekturen er svært nyttig å kjenne til, er den en fullstack Python-app, og kravene dine kan omfatte bruk av en JavaScript-applikasjon. 

I denne leksjonen kan du bygge et grunnleggende JavaScript-basert system for inferens. Først må du imidlertid trene en modell og konvertere den slik at den kan brukes med Onnx.

## Øvelse – tren en klassifiseringsmodell

Tren først en klassifiseringsmodell ved hjelp av det rensede kjøkkendatasettet vi brukte. 

1. Begynn med å importere nyttige biblioteker:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Du trenger «[skl2onnx](https://onnx.ai/sklearn-onnx/)» for å konvertere Scikit-learn-modellen din til Onnx-format.

1. Deretter behandler du dataene på samme måte som i tidligere leksjoner, ved å lese en CSV-fil med `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Fjern de to første unødvendige kolonnene, og lagre de gjenværende dataene som «X»:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Lagre etikettene som «y»:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Start treningsrutinen

Vi bruker «SVC»-biblioteket, som har god nøyaktighet.

1. Importer de riktige bibliotekene fra Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Del opp i trenings- og testsett, behold klasseproporsjonene, og balanser deretter bare treningssettet:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Å bruke SMOTE før oppdelingen kan føre til informasjonslekkasje og blåse opp evalueringsresultatene. La testsettet være uendret: Det skal bare inneholde opprinnelige oppskrifter med sin naturlige klassefordeling.

1. Bygg en SVC-klassifiseringsmodell slik du gjorde i forrige leksjon:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Test nå modellen ved å kalle `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Skriv ut en klassifiseringsrapport for å kontrollere kvaliteten på modellen:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Her er et eksempel på en rapport for de opprinnelige testoppskriftene (resultatene kan variere mellom bibliotekversjoner):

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

### Konverter modellen din til Onnx

Pass på at du utfører konverteringen med riktig antall tensorer. Dette datasettet har 380 oppførte ingredienser, så du må angi dette tallet i `FloatTensorType`:

1. Konverter med et tensorantall på 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Opprett onx, og lagre den som en fil **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Merk at du kan sende inn [options](https://onnx.ai/sklearn-onnx/parameterized.html) i konverteringsskriptet. I dette tilfellet sendte vi inn «nocl» som True og «zipmap» som False. Siden dette er en klassifiseringsmodell, kan du velge å fjerne ZipMap, som oppretter en liste med ordbøker (ikke nødvendig). `nocl` viser til at klasseinformasjon er inkludert i modellen. Reduser størrelsen på modellen ved å sette `nocl` til «True». 

Når du kjører hele notatboken, bygges det nå en Onnx-modell som lagres i denne mappen.

## Vis modellen din

Onnx-modeller er ikke særlig synlige i Visual Studio Code, men det finnes et svært godt gratisprogram som mange forskere bruker til å visualisere modellen og kontrollere at den er riktig bygget. Last ned [Netron](https://github.com/lutzroeder/Netron) og åpne model.onnx-filen. Du kan se en visualisering av den enkle modellen din, med de 380 inndataene og klassifikatoren:

![Visualisering i Netron](../../../../translated_images/no/netron.a05f39410211915e.webp)

Netron er et nyttig verktøy for å vise modellene dine.

Nå er du klar til å bruke denne smarte modellen i en nettapp. La oss bygge en app som kan være nyttig når du ser i kjøleskapet og prøver å finne ut hvilke kombinasjoner av rester du kan bruke til å lage en bestemt type mat, ifølge modellen din.

## Bygg en nettapplikasjon for anbefalinger

Du kan bruke modellen direkte i en nettapp. Denne arkitekturen lar deg også kjøre den lokalt og til og med frakoblet ved behov. Begynn med å opprette en `index.html` fil i samme mappe som du lagret `model.onnx` filen.

1. I denne filen _index.html_, legger du til følgende markering:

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

1. Nå legger du til litt markering mellom `body` -taggene for å vise en liste med avmerkingsbokser for noen ingredienser:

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

    Legg merke til at hver avmerkingsboks har en verdi. Denne viser til indeksen der ingrediensen finnes i datasettet. Eple ligger for eksempel i denne alfabetiske listen i den femte kolonnen, så verdien er «4» siden vi starter opptellingen på 0. Du kan bruke [regnearket med ingredienser](../../../../4-Classification/data/ingredient_indexes.csv) for å finne indeksen til en bestemt ingrediens.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Importer først [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime brukes til å gjøre det mulig å kjøre Onnx-modellene dine på et bredt utvalg av maskinvareplattformer, med blant annet optimaliseringer og et API du kan bruke.

1. Når kjøretiden er på plass, kan du kalle den:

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

I denne koden skjer det flere ting:

1. Du opprettet en matrise med 380 mulige verdier (1 eller 0) som skal angis og sendes til modellen for inferens, avhengig av om det er krysset av for en ingrediens.
2. Du opprettet en matrise med avmerkingsbokser og en måte å avgjøre om det var krysset av for dem i en `init` funksjon som kalles når applikasjonen starter. Når det krysses av for en avmerkingsboks, endres `ingredients` matrisen slik at den gjenspeiler den valgte ingrediensen.
3. Du opprettet en `testCheckboxes` funksjon som kontrollerer om det er krysset av for noen avmerkingsbokser.
4. Du bruker `startInference` -funksjonen når det trykkes på knappen, og hvis det er krysset av for en avmerkingsboks, starter du inferensen.
5. Inferensrutinen omfatter:
   1. Konfigurering av asynkron lasting av modellen
   2. Opprettelse av en Tensor-struktur som skal sendes til modellen
   3. Opprettelse av «feeds» som gjenspeiler `float_input` inndataene du opprettet da du trente modellen (du kan bruke Netron til å kontrollere navnet)
   4. Sending av disse «feedene» til modellen og venting på svar

## Test applikasjonen din

Åpne en terminaløkt i Visual Studio Code i mappen der index.html-filen ligger. Kontroller at du har [http-server](https://www.npmjs.com/package/http-server) installert globalt, og skriv `http-server` ved ledeteksten. Et localhost-vindu skal åpnes, og du kan se nettappen din. Se hvilken type mat som anbefales basert på ulike ingredienser:

![nettapp for ingredienser](../../../../translated_images/no/web-app.4c76450cabe20036.webp)

Gratulerer, du har laget en «anbefalingsapp» med noen få felt. Bruk litt tid på å videreutvikle dette systemet!
## 🚀Utfordring

Nettappen din er svært enkel, så fortsett å videreutvikle den ved å bruke ingredienser og indeksene deres fra [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dataene. Hvilke smakskombinasjoner passer til en bestemt nasjonalrett?

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Repetisjon og selvstudium

Denne leksjonen har bare så vidt berørt nytten av å lage et anbefalingssystem for matingredienser. Dette området innen maskinlæringsapplikasjoner er rikt på eksempler. Les mer om hvordan slike systemer bygges:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Oppgave 

[Bygg en ny anbefalingsapp](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->