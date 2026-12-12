# Készíts konyhaajánló webalkalmazást

Ebben a leckében egy osztályozási modellt készítesz a korábbi leckékben tanult technikák és a sorozat során használt ízletes konyhai adatkészlet segítségével. Emellett egy kis webalkalmazást is készítesz, amely mentett modellt használ az Onnx webes futtatókörnyezetével.

A gépi tanulás egyik leghasznosabb gyakorlati alkalmazása az ajánlórendszerek létrehozása, és ma megteheted az első lépést ebbe az irányba!

[![Az alkalmazás bemutatása](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Videóért kattints a fenti képre: Jen Looper osztályozott konyhai adatok felhasználásával webalkalmazást készít

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Ebben a leckében megtanulod:

- Hogyan készíts modellt, és mentsd el Onnx-modellként
- Hogyan vizsgáld meg a modellt a Netronnal
- Hogyan használd a modelledet következtetésre egy webalkalmazásban

## Készítsd el a modelledet

Az alkalmazott gépi tanulási rendszerek létrehozása fontos része annak, hogy ezeket a technológiákat felhasználd az üzleti rendszereidben. A modelleket a webalkalmazásaidban is használhatod (és így szükség esetén offline környezetben is felhasználhatod őket) az Onnx használatával.

Egy [korábbi leckében](../../3-Web-App/1-Web-App/README.md)regressziós modellt készítettél az UFO-észlelésekről, „pickle”-formátumban mentetted, és egy Flask-alkalmazásban használtad. Bár ezt az architektúrát hasznos ismerni, teljes veremű Python-alkalmazásról van szó, az igényeid pedig JavaScript-alkalmazás használatát is magukban foglalhatják. 

Ebben a leckében létrehozhatsz egy alapvető, JavaScript-alapú rendszert következtetéshez. Ehhez azonban előbb be kell tanítanod egy modellt, és át kell alakítanod Onnx használatához.

## Gyakorlat – osztályozási modell betanítása

Először taníts be egy osztályozási modellt a korábban használt, megtisztított konyhai adatkészlettel. 

1. Kezdd a hasznos könyvtárak importálásával:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Szükséged lesz a(z) '[skl2onnx](https://onnx.ai/sklearn-onnx/)' könyvtárra, amely segít a Scikit-learn-modell Onnx-formátumba alakításában.

1. Ezután az adatokkal ugyanúgy dolgozz, mint a korábbi leckékben: olvass be egy CSV-fájlt a következővel: `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Távolítsd el az első két, szükségtelen oszlopot, és a fennmaradó adatokat mentsd el „X” néven:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Mentsd el a címkéket „y” néven:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Kezdd el a betanítási folyamatot

Az „SVC” könyvtárat fogjuk használni, amely jó pontosságot biztosít.

1. Importáld a megfelelő könyvtárakat a Scikit-learnből:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Válaszd szét a betanítási és teszthalmazt úgy, hogy megőrzöd az osztályok arányát, majd csak a betanítási halmazt egyensúlyozd ki:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Ha a felosztás előtt alkalmazod a SMOTE-ot, az adatszivárgáshoz és a kiértékelési pontszámok mesterséges növekedéséhez vezethet. Hagyd változatlanul a teszthalmazt: csak az eredeti recepteket tartalmazza, azok természetes osztályeloszlásával.

1. Készíts SVC-osztályozási modellt a korábbi leckében tanultak szerint:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Most teszteld a modelledet, meghívva a következőt: `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Írass ki egy osztályozási jelentést, hogy ellenőrizd a modell minőségét:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Íme egy példa az eredeti tesztreceptekre vonatkozó jelentésre (az eredmények a könyvtárverzióktól függően változhatnak):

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

### Alakítsd át a modelledet Onnx-formátumra

Ügyelj arra, hogy a megfelelő Tensor-számot add meg az átalakításkor. Ez az adatkészlet 380 összetevőt tartalmaz, ezért ezt a számot kell megadnod a(z) `FloatTensorType`:

1. Végezd el az átalakítást 380-as Tensor-számmal.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Hozd létre az onx fájlt, és mentsd el fájlként **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Vedd figyelembe, hogy a következő értékeket is átadhatod: [options](https://onnx.ai/sklearn-onnx/parameterized.html) az átalakító szkriptben. Ebben az esetben a „nocl” értékét True-ra, a „zipmap” értékét pedig False-ra állítottuk. Mivel ez egy osztályozási modell, eltávolíthatod a ZipMapet, amely szótárak listáját hozza létre (nem szükséges). `nocl` arra utal, hogy az osztályinformáció is bekerül a modellbe. Csökkentsd a modell méretét azzal, hogy ezt az értéket `nocl` „True”-ra állítod. 

A teljes jegyzetfüzet futtatásával létrejön egy Onnx-modell, és a rendszer elmenti ebbe a mappába.

## Tekintsd meg a modelledet

Az Onnx-modellek nem igazán láthatók a Visual Studio Code-ban, de létezik egy nagyon jó, ingyenes szoftver, amelyet sok kutató használ a modellek megjelenítésére és annak ellenőrzésére, hogy megfelelően készültek-e el. Töltsd le a következőt: [Netron](https://github.com/lutzroeder/Netron) majd nyisd meg a model.onnx fájlt. Megjelenítve láthatod az egyszerű modelledet, a 380 bemenettel és az osztályozóval:

![A Netron felülete](../../../../translated_images/hu/netron.a05f39410211915e.webp)

A Netron hasznos eszköz a modellek megtekintésére.

Most már készen állsz arra, hogy ezt a praktikus modellt egy webalkalmazásban használd. Készítsünk egy alkalmazást, amely hasznodra válik, amikor a hűtőszekrényedbe nézve megpróbálod kitalálni, hogy a megmaradt hozzávalóid mely kombinációjából készíthetsz egy adott konyha szerinti ételt, ahogyan azt a modelled meghatározza.

## Készíts ajánló webalkalmazást

A modelledet közvetlenül egy webalkalmazásban is használhatod. Ez az architektúra lehetővé teszi a helyi, sőt szükség esetén az offline futtatást is. Először hozz létre egy `index.html` fájlt ugyanabban a mappában, ahová a(z) `model.onnx` fájlt mentetted.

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

1. Ezután a(z) `body` címkék között adj hozzá egy kis jelölőkódot, amely megjelenít egy listát az összetevőknek megfelelő jelölőnégyzetekből:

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

    Figyeld meg, hogy minden jelölőnégyzethez tartozik egy érték. Ez az adatkészletben szereplő összetevő indexét jelöli. Az Apple például ebben az ábécérendű listában az ötödik oszlopban található, ezért az értéke „4”, mivel a számozást 0-val kezdjük. Az összetevő indexét a következőben keresheted meg: [összetevőket tartalmazó táblázat](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Először importáld a következőt: [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Az Onnx Runtime lehetővé teszi az Onnx-modellek futtatását számos hardverplatformon, optimalizációkkal és egy használható API-val együtt.

1. A Runtime beállítása után meghívhatod:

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

1. Létrehoztál egy 380 lehetséges értéket tartalmazó tömböt (1 vagy 0) értékekkel, amelyeket a rendszer a modellnek ad át következtetéshez attól függően, hogy be van-e jelölve egy összetevő jelölőnégyzete.
2. Létrehoztál egy jelölőnégyzetekből álló tömböt, valamint egy módszert annak megállapítására, hogy be vannak-e jelölve egy `init` függvényben, amely az alkalmazás indításakor fut le. Ha bejelölnek egy jelölőnégyzetet, a(z) `ingredients` tömb módosul, hogy tükrözze a kiválasztott összetevőt.
3. Létrehoztál egy `testCheckboxes` függvényt, amely ellenőrzi, hogy be van-e jelölve valamelyik jelölőnégyzet.
4. A következőt használod: `startInference` függvényt, amikor megnyomják a gombot, és ha valamelyik jelölőnégyzet be van jelölve, elindítod a következtetést.
5. A következtetési folyamat a következőket tartalmazza:
   1. A modell aszinkron betöltésének előkészítése
   2. Tensor-struktúra létrehozása a modellnek küldendő adatokhoz
   3. „feeds” létrehozása, amely tükrözi a(z) `float_input` bemenetet, amelyet a modell betanításakor hoztál létre (a név ellenőrzésére használhatod a Netron-t)
   4. Ezeknek a „feeds” adatoknak a modellhez küldése és a válasz megvárása

## Teszteld az alkalmazásodat

Nyiss terminálmunkamenetet a Visual Studio Code-ban abban a mappában, ahol az index.html fájl található. Ellenőrizd, hogy a(z) [http-server](https://www.npmjs.com/package/http-server) globálisan telepítve van-e, majd írd be a következőt `http-server` a parancssorba. Meg kell nyílnia egy localhost-oldalnak, ahol megtekintheted a webalkalmazásodat. Ellenőrizd, hogy milyen konyhát ajánl az alkalmazás a különböző összetevők alapján:

![Összetevőket használó webalkalmazás](../../../../translated_images/hu/web-app.4c76450cabe20036.webp)

Gratulálunk, létrehoztál egy „ajánló” webalkalmazást néhány mezővel. Szánj egy kis időt a rendszer továbbfejlesztésére!
## 🚀Kihívás

A webalkalmazásod nagyon egyszerű, ezért fejleszd tovább az összetevők és azok indexeinek felhasználásával a(z) [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) adatokból. Milyen ízkombinációkkal készíthető el egy adott nemzeti étel?

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Áttekintés és önálló tanulás

Ez a lecke csak röviden érintette az élelmiszer-összetevőkhöz kapcsolódó ajánlórendszerek hasznosságát, de a gépi tanulási alkalmazások ezen a területen rendkívül sok példát kínálnak. Olvass még arról, hogyan épülnek fel ezek a rendszerek:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Feladat 

[Készíts új ajánlórendszert](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->