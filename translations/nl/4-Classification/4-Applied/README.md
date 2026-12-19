# Een keukenrecommender-webapp bouwen

In deze les bouw je een classificatiemodel met technieken die je in eerdere lessen hebt geleerd en de heerlijke keukendataset die in deze reeks is gebruikt. Daarnaast bouw je een kleine webapp die een opgeslagen model gebruikt met de Onnx-web-runtime.

Een van de nuttigste praktische toepassingen van machine learning is het bouwen van aanbevelingssystemen, en vandaag kun je daarin je eerste stap zetten!

[![Deze webapp presenteren](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klik op de afbeelding hierboven voor een video: Jen Looper bouwt een webapp met geclassificeerde keukengegevens

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/25)

In deze les leer je:

- Hoe je een model bouwt en opslaat als een Onnx-model
- Hoe je Netron gebruikt om het model te inspecteren
- Hoe je je model in een webapp gebruikt voor inferentie

## Je model bouwen

Het bouwen van toegepaste ML-systemen is een belangrijk onderdeel van het benutten van deze technologieën voor je bedrijfssystemen. Je kunt modellen gebruiken in je webapplicaties (en ze zo indien nodig offline gebruiken) door Onnx te gebruiken.

In een [vorige les](../../3-Web-App/1-Web-App/README.md), bouwde je een regressiemodel over UFO-waarnemingen, 'picklede' je het en gebruikte je het in een Flask-app. Hoewel deze architectuur heel nuttig is om te kennen, gaat het om een full-stack Python-app, en mogelijk vereisen je behoeften het gebruik van een JavaScript-applicatie. 

In deze les kun je een eenvoudig op JavaScript gebaseerd systeem voor inferentie bouwen. Eerst moet je echter een model trainen en het converteren voor gebruik met Onnx.

## Oefening - classificatiemodel trainen

Train eerst een classificatiemodel met de opgeschoonde keukendataset die we eerder hebben gebruikt. 

1. Begin met het importeren van handige bibliotheken:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Je hebt '[skl2onnx](https://onnx.ai/sklearn-onnx/)' nodig om je Scikit-learn-model te converteren naar Onnx-indeling.

1. Werk vervolgens met je gegevens op dezelfde manier als in eerdere lessen, door een CSV-bestand in te lezen met `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Verwijder de eerste twee overbodige kolommen en sla de resterende gegevens op als 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Sla de labels op als 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Begin met de trainingsroutine

We gebruiken de bibliotheek 'SVC', die een goede nauwkeurigheid biedt.

1. Importeer de juiste bibliotheken uit Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Splits de gegevens in trainings- en testsets, met behoud van de klasseverhoudingen, en balanceer daarna alleen de trainingsset:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    SMOTE toepassen vóór het splitsen kan leiden tot datalekken en de evaluatiescores vertekenen. Laat de testset ongewijzigd: deze mag alleen originele recepten bevatten met hun natuurlijke klasseverdeling.

1. Bouw een SVC-classificatiemodel zoals je in de vorige les hebt gedaan:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Test nu je model door aan te roepen `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Druk een classificatierapport af om de kwaliteit van het model te controleren:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Hier is een voorbeeldrapport voor de oorspronkelijke testrecepten (de resultaten kunnen verschillen per bibliotheekversie):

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

### Je model converteren naar Onnx

Zorg ervoor dat je de conversie uitvoert met het juiste aantal tensoren. Deze dataset bevat 380 ingrediënten, dus je moet dat aantal opgeven in `FloatTensorType`:

1. Converteer met een aantal tensoren van 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Maak het onx-bestand aan en sla het op als **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Let op: je kunt [opties](https://onnx.ai/sklearn-onnx/parameterized.html) doorgeven in je conversiescript. In dit geval hebben we 'nocl' ingesteld op True en 'zipmap' op False. Omdat dit een classificatiemodel is, kun je ZipMap verwijderen, dat een lijst met woordenboeken oplevert (niet noodzakelijk). `nocl` verwijst naar het opnemen van klasse-informatie in het model. Verklein je model door in te stellen `nocl` op 'True'. 

Als je nu het volledige notebook uitvoert, wordt er een Onnx-model gemaakt en in deze map opgeslagen.

## Je model bekijken

Onnx-modellen zijn niet erg goed zichtbaar in Visual Studio Code, maar er is uitstekende gratis software die veel onderzoekers gebruiken om modellen te visualiseren en te controleren of ze correct zijn gebouwd. Download [Netron](https://github.com/lutzroeder/Netron) en open je model.onnx-bestand. Je kunt je eenvoudige model gevisualiseerd zien, met de 380 invoerwaarden en de classifier:

![Netron-visualisatie](../../../../translated_images/nl/netron.a05f39410211915e.webp)

Netron is een handig hulpmiddel om je modellen te bekijken.

Nu ben je klaar om dit handige model in een webapp te gebruiken. Laten we een app bouwen die van pas komt wanneer je in je koelkast kijkt en probeert te bepalen welke combinatie van restjes je kunt gebruiken om een bepaalde keuken te bereiden, zoals voorspeld door je model.

## Een aanbevelingswebapplicatie bouwen

Je kunt je model rechtstreeks in een webapp gebruiken. Met deze architectuur kun je het ook lokaal uitvoeren en indien nodig zelfs offline. Begin met het maken van een `index.html` bestand in dezelfde map waarin je je `model.onnx` bestand hebt opgeslagen.

1. Voeg in dit bestand _index.html_, de volgende markup toe:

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

1. Voeg nu binnen de `body` tags wat markup toe om een lijst met selectievakjes voor enkele ingrediënten weer te geven:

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

    Merk op dat elk selectievakje een waarde krijgt. Dit is de index van de plaats waar het ingrediënt in de dataset staat. Apple staat bijvoorbeeld op de vijfde kolom in deze alfabetische lijst, dus de waarde is '4', omdat we vanaf 0 tellen. Je kunt het [ingrediëntenwerkblad](../../../../4-Classification/data/ingredient_indexes.csv) raadplegen om de index van een bepaald ingrediënt te vinden.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Importeer eerst de [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime maakt het mogelijk om je Onnx-modellen op een breed scala aan hardwareplatforms uit te voeren, met inbegrip van optimalisaties en een API voor het gebruik ervan.

1. Zodra de Runtime klaarstaat, kun je deze aanroepen:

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

In deze code gebeuren verschillende dingen:

1. Je hebt een array gemaakt met 380 mogelijke waarden (1 of 0) die worden ingesteld en naar het model gestuurd voor inferentie, afhankelijk van of een selectievakje voor een ingrediënt is aangevinkt.
2. Je hebt een array met selectievakjes gemaakt en een manier om te bepalen of ze zijn aangevinkt in een `init` functie die wordt aangeroepen wanneer de applicatie start. Wanneer een selectievakje is aangevinkt, wordt de `ingredients` array aangepast aan het gekozen ingrediënt.
3. Je hebt een `testCheckboxes` functie gemaakt die controleert of er selectievakjes zijn aangevinkt.
4. Je gebruikt de `startInference` functie wanneer op de knop wordt gedrukt; als er selectievakjes zijn aangevinkt, start je de inferentie.
5. De inferentieroutine omvat:
   1. Asynchroon laden van het model instellen
   2. Een Tensor-structuur maken om naar het model te sturen
   3. 'feeds' maken die overeenkomen met de `float_input` invoer die je hebt gemaakt toen je je model trainde (je kunt Netron gebruiken om die naam te controleren)
   4. Deze 'feeds' naar het model sturen en op een antwoord wachten

## Je applicatie testen

Open een terminalsessie in Visual Studio Code in de map waarin je index.html-bestand staat. Controleer of je [http-server](https://www.npmjs.com/package/http-server) globaal hebt geïnstalleerd en typ `http-server` bij de prompt. Er zou een localhost moeten openen, waar je je webapp kunt bekijken. Controleer welke keuken wordt aanbevolen op basis van verschillende ingrediënten:

![webapp voor ingrediënten](../../../../translated_images/nl/web-app.4c76450cabe20036.webp)

Gefeliciteerd, je hebt een aanbevelingswebapp gemaakt met een paar velden. Neem de tijd om dit systeem verder uit te bouwen!
## 🚀Uitdaging

Je webapp is erg eenvoudig, dus bouw deze verder uit met ingrediënten en hun indexen uit de [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) gegevens. Welke smaakcombinaties zijn geschikt voor een bepaald nationaal gerecht?

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Herhaling en zelfstudie

Deze les heeft slechts kort de bruikbaarheid aangestipt van een aanbevelingssysteem voor voedingsingrediënten. Dit toepassingsgebied van ML is rijk aan voorbeelden. Lees meer over hoe deze systemen worden gebouwd:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Opdracht 

[Bouw een nieuwe recommender](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->