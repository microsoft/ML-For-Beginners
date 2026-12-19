# Byg en webapp til anbefaling af køkkener

I denne lektion bygger du en klassifikationsmodel ved hjælp af nogle af de teknikker, du har lært i tidligere lektioner, og det lækre køkkendatasæt, der er brugt gennem hele denne serie. Derudover bygger du en lille webapp, der bruger en gemt model via Onnx' webruntime.

En af de mest nyttige praktiske anvendelser af maskinlæring er at bygge anbefalingssystemer, og du kan tage det første skridt i den retning i dag!

[![Præsentation af denne webapp](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klik på billedet ovenfor for at se en video: Jen Looper bygger en webapp ved hjælp af klassificerede køkkendata

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/25)

I denne lektion lærer du:

- Sådan bygger du en model og gemmer den som en Onnx-model
- Sådan bruger du Netron til at undersøge modellen
- Sådan bruger du din model til inferens i en webapp

## Byg din model

Opbygning af anvendte ML-systemer er en vigtig del af at udnytte disse teknologier i virksomhedens systemer. Du kan bruge modeller i dine webapplikationer (og dermed bruge dem offline, hvis det er nødvendigt) ved at bruge Onnx.

I en [tidligere lektion](../../3-Web-App/1-Web-App/README.md), byggede du en regressionsmodel om UFO-observationer, serialiserede den med pickle og brugte den i en Flask-app. Selvom denne arkitektur er meget nyttig at kende, er det en full-stack Python-app, og dine krav kan omfatte brugen af en JavaScript-applikation. 

I denne lektion kan du bygge et grundlæggende JavaScript-baseret system til inferens. Først skal du dog træne en model og konvertere den til brug med Onnx.

## Øvelse – træn en klassifikationsmodel

Træn først en klassifikationsmodel ved hjælp af det rensede køkkendatasæt, vi brugte. 

1. Start med at importere nyttige biblioteker:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Du skal bruge '[skl2onnx](https://onnx.ai/sklearn-onnx/)' for at hjælpe med at konvertere din Scikit-learn-model til Onnx-format.

1. Arbejd derefter med dine data på samme måde som i tidligere lektioner ved at læse en CSV-fil med `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Fjern de to første unødvendige kolonner, og gem de resterende data som 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Gem etiketterne som 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Start træningsrutinen

Vi bruger biblioteket 'SVC', som har god nøjagtighed.

1. Importér de relevante biblioteker fra Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Opdel i trænings- og testsæt, og bevar klassefordelingen. Balancér derefter kun træningssættet:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Hvis du anvender SMOTE før opdelingen, kan der opstå informationslækage, og evalueringsresultaterne kan blive kunstigt høje. Lad testsættet være uændret: det bør kun indeholde oprindelige opskrifter med deres naturlige klassefordeling.

1. Byg en SVC-klassifikationsmodel, som du gjorde i den foregående lektion:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Test nu din model ved at kalde `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Udskriv en klassifikationsrapport for at kontrollere modellens kvalitet:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Her er et eksempel på en rapport for de oprindelige testopskrifter (resultaterne kan variere med biblioteksversioner):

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

### Konvertér din model til Onnx

Sørg for at udføre konverteringen med det korrekte antal tensorværdier. Dette datasæt har 380 ingredienser, så du skal angive dette antal i `FloatTensorType`:

1. Konvertér med et tensorantal på 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Opret onx, og gem den som en fil **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Bemærk, at du kan angive [options](https://onnx.ai/sklearn-onnx/parameterized.html) i dit konverteringsscript. I dette tilfælde angav vi 'nocl' som True og 'zipmap' som False. Da dette er en klassifikationsmodel, kan du vælge at fjerne ZipMap, som opretter en liste over ordbøger (ikke nødvendigt). `nocl` henviser til, at klasseoplysninger er inkluderet i modellen. Reducer modellens størrelse ved at indstille `nocl` til 'True'. 

Når du kører hele notesbogen, oprettes der nu en Onnx-model, som gemmes i denne mappe.

## Se din model

Onnx-modeller er ikke særligt synlige i Visual Studio Code, men der findes et rigtig godt gratis program, som mange forskere bruger til at visualisere modellen og sikre, at den er korrekt opbygget. Download [Netron](https://github.com/lutzroeder/Netron) og åbn filen model.onnx. Du kan se en visualisering af din enkle model med dens 380 input og klassifikator:

![Netron-visualisering](../../../../translated_images/da/netron.a05f39410211915e.webp)

Netron er et nyttigt værktøj til at se dine modeller.

Nu er du klar til at bruge denne smarte model i en webapp. Lad os bygge en app, der kan være nyttig, når du kigger i køleskabet og prøver at finde ud af, hvilken kombination af dine resterende ingredienser du kan bruge til at tilberede en bestemt type køkken, som modellen har forudsagt.

## Byg en anbefalingswebapplikation

Du kan bruge din model direkte i en webapp. Denne arkitektur gør det også muligt at køre den lokalt og endda offline, hvis det er nødvendigt. Start med at oprette en `index.html` fil i samme mappe, hvor du gemte din `model.onnx` fil.

1. I denne fil _index.html_, skal du tilføje følgende markup:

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

1. Arbejd nu i `body` -taggene, og tilføj lidt markup, der viser en liste med afkrydsningsfelter for nogle ingredienser:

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

    Bemærk, at hvert afkrydsningsfelt har en værdi. Den angiver indekset for den ingrediens, der findes i datasættet. Apple står for eksempel som den femte kolonne på denne alfabetiske liste, så dens værdi er '4', fordi vi begynder at tælle fra 0. Du kan se i [regnearket med ingredienser](../../../../4-Classification/data/ingredient_indexes.csv) for at finde indekset for en bestemt ingrediens.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Importér først [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime bruges til at gøre det muligt at køre dine Onnx-modeller på en lang række hardwareplatforme. Det omfatter optimeringer og et API, du kan bruge.

1. Når Runtime er på plads, kan du kalde den:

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

I denne kode sker der flere ting:

1. Du oprettede et array med 380 mulige værdier (1 eller 0) der skal indstilles og sendes til modellen til inferens, afhængigt af om der er sat flueben i et afkrydsningsfelt for en ingrediens.
2. Du oprettede et array med afkrydsningsfelter og en måde at afgøre, om de var markeret, i en `init` funktion, der kaldes, når applikationen starter. Når et afkrydsningsfelt markeres, ændres `ingredients` arrayet, så det afspejler den valgte ingrediens.
3. Du oprettede en `testCheckboxes` funktion, der kontrollerer, om nogen afkrydsningsfelter er markeret.
4. Du bruger `startInference` funktionen, når der trykkes på knappen, og hvis et afkrydsningsfelt er markeret, starter du inferensen.
5. Inferensrutinen omfatter:
   1. Asynkron indlæsning af modellen
   2. Oprettelse af en tensorstruktur, der skal sendes til modellen
   3. Oprettelse af 'feeds', der afspejler det `float_input` input, du oprettede, da du trænede din model (du kan bruge Netron til at kontrollere navnet)
   4. Afsendelse af disse 'feeds' til modellen og afventning af et svar

## Test din applikation

Åbn en terminal i Visual Studio Code i den mappe, hvor din index.html-fil ligger. Sørg for, at du har [http-server](https://www.npmjs.com/package/http-server) installeret globalt, og skriv `http-server` ved kommandoprompten. Der bør åbne en localhost-side, hvor du kan se din webapp. Se, hvilket køkken der anbefales ud fra forskellige ingredienser:

![webapp til ingredienser](../../../../translated_images/da/web-app.4c76450cabe20036.webp)

Tillykke, du har oprettet en 'anbefalingswebapp' med nogle få felter. Brug lidt tid på at udbygge systemet!
## 🚀Udfordring

Din webapp er meget enkel, så fortsæt med at udbygge den ved hjælp af ingredienser og deres indekser fra [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) dataene. Hvilke smagskombinationer fungerer til at skabe en bestemt nationalret?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Gennemgang og selvstudium

I denne lektion har vi kun kort berørt, hvor nyttigt det er at oprette et anbefalingssystem for fødevareingredienser. Dette område inden for ML-anvendelser er rigt på eksempler. Læs mere om, hvordan disse systemer bygges:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Opgave 

[Byg en ny anbefalingsløsning](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->