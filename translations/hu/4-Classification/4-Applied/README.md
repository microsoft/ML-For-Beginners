# Építs konyhai ajánló webalkalmazást

Ebben a leckében egy osztályozási modellt építesz az előző leckékben tanult technikák némelyikének és a sorozatban végig használt ízletes konyhai adatkészletnek a felhasználásával. Emellett készítesz egy kis webalkalmazást is, amely egy mentett modellt használ az Onnx webes futtatókörnyezetének segítségével.

A gépi tanulás egyik leghasznosabb gyakorlati alkalmazása az ajánlórendszerek építése, és ma megteheted az első lépést ebbe az irányba!

[![Bemutatjuk ezt a webalkalmazást](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kattints a fenti képre a videó megtekintéséhez: Jen Looper osztályozott konyhai adatok felhasználásával épít webalkalmazást

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Ebben a leckében megtanulod:

- Hogyan építs modellt, és mentsd el Onnx-modellként
- Hogyan vizsgáld meg a modellt a Netronnal
- Hogyan használd a modelledet következtetésre egy webalkalmazásban

## Építsd meg a modelledet

Az alkalmazott gépi tanulási rendszerek építése fontos része annak, hogy ezeket a technológiákat üzleti rendszereidben hasznosítsd. Használhatsz modelleket a webalkalmazásaidban (és így szükség esetén offline környezetben is használhatod őket) az Onnx használatával.

Egy [korábbi leckében](../../3-Web-App/1-Web-App/README.md)regressziós modellt építettél az UFO-észlelésekről, „pickle”-fájlba mentetted, majd egy Flask-alkalmazásban használtad. Bár ezt az architektúrát hasznos ismerni, ez egy teljes veremű Python-alkalmazás, és előfordulhat, hogy JavaScript-alkalmazást kell használnod. 

Ebben a leckében egy egyszerű, JavaScript-alapú következtetési rendszert építhetsz. Először azonban be kell tanítanod egy modellt, majd át kell alakítanod, hogy az Onnx-szel használható legyen.

## Gyakorlat – osztályozási modell betanítása

Először taníts be egy osztályozási modellt az általunk használt, megtisztított konyhai adatkészlettel. 

1. Kezdd a hasznos könyvtárak importálásával:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    A „[skl2onnx](https://onnx.ai/sklearn-onnx/)” segít a Scikit-learn-modelled Onnx-formátumba alakításában.

1. Ezután az előző leckékhez hasonlóan dolgozz az adataiddal: olvass be egy CSV-fájlt a következő használatával: `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Távolítsd el az első két fölösleges oszlopot, majd mentsd a többi adatot „X” néven:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Mentsd a címkéket „y” néven:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Kezdd meg a betanítási folyamatot

Az „SVC” könyvtárat fogjuk használni, amely jó pontosságot biztosít.

1. Importáld a megfelelő könyvtárakat a Scikit-learnből:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Válaszd külön a tanító- és teszthalmazt úgy, hogy az osztályok aránya megmaradjon, majd csak a tanítóhalmazt egyensúlyozd ki:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Ha az SMOTE-ot a felosztás előtt alkalmazod, információszivárgás történhet, és a kiértékelési pontszámok mesterségesen magasabbak lehetnek. Hagyd változatlanul a teszthalmazt: csak eredeti recepteket tartalmazzon, azok természetes osztályeloszlásával.

1. Építs egy SVC osztályozási modellt az előző leckében tanultak szerint:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Most teszteld a modelledet a következő meghívásával: `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Írasd ki az osztályozási jelentést a modell minőségének ellenőrzéséhez:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Íme egy példa az eredeti tesztrecepteken kapott jelentésre (az eredmények a könyvtárverzióktól függően eltérhetnek):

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

### Alakítsd át a modelledet Onnx-formátumúvá

Ügyelj rá, hogy a konverziót a megfelelő tenzorszámmal végezd. Ez az adatkészlet 380 összetevőt sorol fel, ezért ezt a számot kell megadnod a `FloatTensorType`:

1. Alakítsd át 380-as tenzorszámmal.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Hozd létre az onx fájlt, és mentsd el **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Ne feledd, hogy a konverziós szkriptben megadhatsz [beállításokat](https://onnx.ai/sklearn-onnx/parameterized.html) . Ebben az esetben a „nocl” értékét True-ra, a „zipmap” értékét pedig False-ra állítottuk. Mivel ez osztályozási modell, eltávolíthatod a ZipMap-et, amely szótárak listáját állítja elő (nem szükséges). `nocl` azt jelenti, hogy az osztályinformáció is bekerül a modellbe. A modell méretének csökkentéséhez állítsd `nocl` értékét „True”-ra. 

A teljes jegyzetfüzet futtatásával létrejön egy Onnx-modell, és az ebbe a mappába kerül.

## Tekintsd meg a modelledet

Az Onnx-modellek nem túl jól láthatók a Visual Studio Code-ban, de létezik egy nagyon jó, ingyenes szoftver, amelyet sok kutató használ a modellek megjelenítésére és helyes felépítésük ellenőrzésére. Töltsd le a [Netron](https://github.com/lutzroeder/Netron) programot, majd nyisd meg vele a model.onnx fájlt. Megtekintheted az egyszerű modelled vizualizációját, a 380 bemenettel és a felsorolt osztályozóval:

![Netron-vizualizáció](../../../../translated_images/hu/netron.a05f39410211915e.webp)

A Netron hasznos eszköz a modellek megtekintésére.

Most már készen állsz arra, hogy ezt a remek modellt egy webalkalmazásban használd. Építsünk egy olyan alkalmazást, amely jól jöhet, amikor belenézel a hűtődbe, és megpróbálod kitalálni, hogy a maradék hozzávalóid milyen kombinációjából készíthetsz egy adott konyhára jellemző ételt a modelled ajánlása alapján.

## Építs ajánló webalkalmazást

A modelledet közvetlenül egy webalkalmazásban is használhatod. Ezzel az architektúrával helyben, sőt szükség esetén offline is futtathatod. Kezdd egy `index.html` fájl létrehozásával ugyanabban a mappában, ahol a `model.onnx` fájlt tároltad.

1. Ebben a fájlban _index.html_, add hozzá a következő jelölőkódot:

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

1. Ezután a `body` címkék között adj hozzá néhány jelölőkódot, amely egyes hozzávalókhoz tartozó jelölőnégyzetek listáját jeleníti meg:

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

    Figyeld meg, hogy minden jelölőnégyzethez érték tartozik. Ez azt az indexet jelöli, amelyen az adott hozzávaló az adatkészletben szerepel. Az ábécésorrendű listában például az Apple az ötödik oszlopban található, ezért az értéke „4”, mivel a számlálást 0-tól kezdjük. Az adott hozzávaló indexét az [összetevőket tartalmazó táblázatban](../../../../4-Classification/data/ingredient_indexes.csv) keresheted meg.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Először importáld az [Onnx Runtime-ot](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Az Onnx Runtime lehetővé teszi az Onnx-modellek futtatását különféle hardverplatformokon, optimalizálásokkal és egy használható API-val.

1. Ha már rendelkezésre áll a Runtime, meghívhatod:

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

Ebben a kódban több dolog is történik:

1. Létrehoztál egy 380 lehetséges értéket tartalmazó tömböt (1 vagy 0) értékkel, amelyet a hozzávalóhoz tartozó jelölőnégyzet bejelölésétől függően be kell állítani, majd következtetéshez el kell küldeni a modellnek.
2. Létrehoztál egy jelölőnégyzetekből álló tömböt, valamint egy módszert annak megállapítására, hogy be vannak-e jelölve; ezt a `init` függvényt az alkalmazás indításakor hívjuk meg. Ha bejelölnek egy jelölőnégyzetet, a `ingredients` tömb módosul, hogy tükrözze a kiválasztott hozzávalót.
3. Létrehoztál egy `testCheckboxes` függvényt, amely ellenőrzi, hogy be van-e jelölve valamelyik jelölőnégyzet.
4. A `startInference` függvényt használod a gomb megnyomásakor, és ha valamelyik jelölőnégyzet be van jelölve, elindítod a következtetést.
5. A következtetési folyamat lépései:
   1. A modell aszinkron betöltésének beállítása
   2. A modellnek elküldendő tenzorstruktúra létrehozása
   3. A modell betanításakor létrehozott `float_input` bemenetnek megfelelő „feeds” létrehozása (ennek a névnek az ellenőrzéséhez használhatod a Netron programot)
   4. Ezeknek a „feeds” értékeknek az elküldése a modellnek, majd a válasz megvárása

## Teszteld az alkalmazásodat

Nyiss terminált a Visual Studio Code-ban abban a mappában, ahol az index.html fájl található. Győződj meg róla, hogy globálisan telepítetted a [http-server](https://www.npmjs.com/package/http-server) csomagot, majd írd be a parancssorba a `http-server` parancsot. Meg kell nyílnia a localhostnak, ahol megtekintheted a webalkalmazásodat. Nézd meg, milyen konyhát ajánl a rendszer a különféle hozzávalók alapján:

![hozzávalókat használó webalkalmazás](../../../../translated_images/hu/web-app.4c76450cabe20036.webp)

Gratulálunk, létrehoztál egy egyszerű, néhány mezőt tartalmazó „ajánló” webalkalmazást. Szánj időt a rendszer továbbfejlesztésére!
## 🚀Kihívás

A webalkalmazásod még nagyon egyszerű, ezért bővítsd ki a [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) adatokból származó hozzávalókkal és azok indexeivel. Milyen ízkombinációkkal lehet elkészíteni egy adott nemzeti ételt?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ismétlés és önálló tanulás

Ebben a leckében csak röviden érintettük az élelmiszer-összetevőkhöz használható ajánlórendszerek létrehozásának lehetőségét; a gépi tanulás alkalmazásainak ez a területe azonban számos példát kínál. Olvass tovább arról, hogyan épülnek fel ezek a rendszerek:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Feladat 

[Építs egy új ajánlórendszert](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->