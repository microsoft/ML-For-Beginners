# Bygg en webbapp för att rekommendera maträtter

I den här lektionen bygger du en klassificeringsmodell med några av de tekniker du har lärt dig i tidigare lektioner och med den läckra matdataset som har använts under hela den här serien. Dessutom bygger du en liten webbapp som använder en sparad modell med hjälp av Onnx webbruntime.

En av de mest användbara praktiska tillämpningarna av maskininlärning är att bygga rekommendationssystem, och du kan ta det första steget i den riktningen redan i dag!

[![Här är webbappen](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Klicka på bilden ovan för att se en video: Jen Looper bygger en webbapp med klassificerade matdata

## [Frågesport före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/25)

I den här lektionen får du lära dig:

- Hur du bygger en modell och sparar den som en Onnx-modell
- Hur du använder Netron för att granska modellen
- Hur du använder modellen för inferens i en webbapp

## Bygg din modell

Att bygga system för praktisk maskininlärning är en viktig del av att dra nytta av den här tekniken i företagets system. Du kan använda modeller i dina webbapplikationer (och därmed även använda dem offline vid behov) genom att använda Onnx.

I en [tidigare lektion](../../3-Web-App/1-Web-App/README.md), byggde du en regressionsmodell om UFO-observationer, ”picklade” den och använde den i en Flask-app. Den här arkitekturen är mycket användbar att känna till, men det är en fullstackapp i Python, och dina behov kan innebära att du måste använda en JavaScript-applikation. 

I den här lektionen kan du bygga ett grundläggande JavaScript-baserat system för inferens. Men först måste du träna en modell och konvertera den så att den kan användas med Onnx.

## Övning – träna en klassificeringsmodell

Träna först en klassificeringsmodell med den rensade matdataset som vi använde. 

1. Börja med att importera användbara bibliotek:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Du behöver ”[skl2onnx](https://onnx.ai/sklearn-onnx/)” för att konvertera din Scikit-learn-modell till Onnx-format.

1. Arbeta sedan med dina data på samma sätt som i tidigare lektioner genom att läsa en CSV-fil med `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Ta bort de två första onödiga kolumnerna och spara återstående data som ”X”:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Spara etiketterna som ”y”:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Påbörja träningsrutinen

Vi använder biblioteket ”SVC”, som har god noggrannhet.

1. Importera lämpliga bibliotek från Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Dela upp data i tränings- och testuppsättningar samtidigt som klassernas proportioner bevaras, och balansera sedan endast träningsuppsättningen:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Om SMOTE används före uppdelningen kan information läcka och utvärderingspoängen bli för höga. Låt testuppsättningen vara oförändrad: den ska endast innehålla ursprungliga recept med sin naturliga klassfördelning.

1. Bygg en SVC-klassificeringsmodell på samma sätt som i föregående lektion:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Testa nu modellen genom att anropa `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Skriv ut en klassificeringsrapport för att kontrollera modellens kvalitet:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Här är ett exempel på en rapport för de ursprungliga testrecepten (resultaten kan variera mellan biblioteksversioner):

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

### Konvertera modellen till Onnx

Se till att konverteringen använder rätt antal Tensor-element. Den här dataset innehåller 380 listade ingredienser, så du måste ange det antalet i `FloatTensorType`:

1. Konvertera med ett Tensor-antal på 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Skapa onx och spara det som en fil **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Observera att du kan ange [alternativ](https://onnx.ai/sklearn-onnx/parameterized.html) i konverteringsskriptet. I det här fallet angav vi att ”nocl” skulle vara True och ”zipmap” False. Eftersom det här är en klassificeringsmodell kan du välja att ta bort ZipMap, som skapar en lista med dictionary-objekt (inte nödvändigt). `nocl` syftar på att klassinformation inkluderas i modellen. Minska modellens storlek genom att ställa in `nocl` till ”True”. 

Om du kör hela anteckningsboken skapas nu en Onnx-modell som sparas i den här mappen.

## Visa modellen

Onnx-modeller är inte särskilt lätta att se i Visual Studio Code, men det finns ett mycket bra kostnadsfritt program som många forskare använder för att visualisera modellen och kontrollera att den har byggts korrekt. Hämta [Netron](https://github.com/lutzroeder/Netron) och öppna filen model.onnx. Du kan se en visualisering av den enkla modellen, med dess 380 indata och klassificerare:

![Visualisering i Netron](../../../../translated_images/sv/netron.a05f39410211915e.webp)

Netron är ett användbart verktyg för att visa dina modeller.

Nu är du redo att använda den här fiffiga modellen i en webbapp. Låt oss bygga en app som kommer väl till pass när du tittar i kylskåpet och försöker lista ut vilken kombination av dina resterande ingredienser du kan använda för att laga en viss typ av mat, enligt modellen.

## Bygg en webbapplikation för rekommendationer

Du kan använda modellen direkt i en webbapp. Den här arkitekturen gör det också möjligt att köra den lokalt och till och med offline vid behov. Börja med att skapa en `index.html` fil i samma mapp där du sparade din `model.onnx` fil.

1. I den här filen _index.html_, lägger du till följande kod:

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

1. Arbeta nu i `body` taggarna och lägg till lite kod som visar en lista med kryssrutor för olika ingredienser:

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

    Observera att varje kryssruta har ett värde. Det motsvarar indexet där ingrediensen finns i datasetet. Apple ligger till exempel på den femte kolumnen i den här alfabetiska listan, så värdet är ”4” eftersom vi börjar räkna från 0. Du kan läsa i [kalkylbladet med ingredienser](../../../../4-Classification/data/ingredient_indexes.csv) för att hitta indexet för en viss ingrediens.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Importera först [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime gör det möjligt att köra Onnx-modeller på många olika maskinvaruplattformar och innehåller optimeringar och ett API som du kan använda.

1. När Runtime är på plats kan du anropa den:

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

I den här koden händer flera saker:

1. Du skapade en array med 380 möjliga värden (1 eller 0) som ska anges och skickas till modellen för inferens, beroende på om en kryssruta för en ingrediens är markerad.
2. Du skapade en array med kryssrutor och ett sätt att avgöra om de var markerade i en `init` funktion som anropas när applikationen startar. När en kryssruta markeras ändras `ingredients` arrayen så att den valda ingrediensen återspeglas.
3. Du skapade en `testCheckboxes` funktion som kontrollerar om någon kryssruta är markerad.
4. Du använder `startInference` funktionen när knappen trycks ned, och om någon kryssruta är markerad startar du inferensen.
5. Inferensrutinen omfattar:
   1. Konfigurera asynkron inläsning av modellen
   2. Skapa en Tensor-struktur att skicka till modellen
   3. Skapa ”feeds” som motsvarar den `float_input` indata som du skapade när du tränade modellen (du kan verifiera namnet med Netron)
   4. Skicka dessa ”feeds” till modellen och invänta ett svar

## Testa applikationen

Öppna en terminalsession i Visual Studio Code i mappen där filen index.html finns. Kontrollera att du har [http-server](https://www.npmjs.com/package/http-server) installerat globalt och skriv `http-server` vid kommandotolken. En localhost-sida bör öppnas så att du kan se webbappen. Kontrollera vilken maträtt som rekommenderas utifrån olika ingredienser:

![Webbapp för ingredienser](../../../../translated_images/sv/web-app.4c76450cabe20036.webp)

Grattis, du har skapat en webbapp för rekommendationer med några få fält. Ta dig tid att bygga ut systemet!
## 🚀Utmaning

Webbappen är mycket enkel, så fortsätt att bygga ut den med ingredienser och deras index från [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Vilka smakkombinationer passar för att skapa en viss nationalrätt?

## [Frågesport efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Repetition och självstudier

Den här lektionen har bara berört nyttan med att skapa ett rekommendationssystem för matingredienser, men det här området inom maskininlärning har många intressanta exempel. Läs mer om hur sådana system byggs:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Uppgift 

[Bygg en ny rekommendationstjänst](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->