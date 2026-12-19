# Loo köögi soovitamise veebirakendus

Selles õppetunnis lood klassifitseerimismudeli, kasutades mõningaid eelmistes õppetundides õpitud tehnikaid ja selles sarjas läbivalt kasutatud maitsvate roogade andmestikku. Lisaks lood väikese veebirakenduse, mis kasutab salvestatud mudelit Onnxi veebikäituskeskkonna abil.

Masinõppe üks kasulikumaid praktilisi rakendusi on soovitussüsteemide loomine ning täna saad astuda esimese sammu selles suunas!

[![Tutvustame seda veebirakendust](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Video vaatamiseks klõpsa ülaloleval pildil: Jen Looper loob klassifitseeritud köögiandmeid kasutava veebirakenduse

## [Loengu-eelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Selles õppetunnis õpid:

- Kuidas mudelit luua ja Onnxi mudelina salvestada
- Kuidas Netroni abil mudelit uurida
- Kuidas kasutada oma mudelit veebirakenduses järelduste tegemiseks

## Loo oma mudel

Rakendusliku masinõppe süsteemide loomine on oluline osa nende tehnoloogiate kasutamisest ärisüsteemides. Saad kasutada mudeleid oma veebirakendustes (ja seega vajaduse korral ka võrguühenduseta) Onnxi abil.

Ühes [eelmises õppetunnis](../../3-Web-App/1-Web-App/README.md)lõid UFO-vaatluste põhjal regressioonimudeli, „marineerisid” selle ja kasutasid Flaski rakenduses. Kuigi seda arhitektuuri on väga kasulik tunda, on tegemist tervikliku Pythoni rakendusega ning sinu vajadused võivad hõlmata JavaScripti rakenduse kasutamist. 

Selles õppetunnis saad luua lihtsa JavaScripti-põhise järeldussüsteemi. Kõigepealt pead aga mudeli treenima ja Onnxiga kasutamiseks teisendama.

## Harjutus – klassifitseerimismudeli treenimine

Kõigepealt treeni klassifitseerimismudel, kasutades puhastatud köökide andmestikku, mida varem kasutasime. 

1. Alusta vajalike teekide importimisega:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Vajad teeki '[skl2onnx](https://onnx.ai/sklearn-onnx/)' Scikit-learniga loodud mudeli Onnxi vormingusse teisendamiseks.

1. Seejärel töötle oma andmeid samamoodi nagu eelmistes õppetundides, lugedes CSV-faili funktsiooniga `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Eemalda kaks esimest mittevajalikku veergu ja salvesta ülejäänud andmed muutujasse 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Salvesta sildid muutujasse 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Alusta treeningprotsessi

Kasutame teeki 'SVC', mille täpsus on hea.

1. Impordi Scikit-learnist sobivad teegid:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Jaga andmed treening- ja testandmestikuks, säilitades klasside osakaalud, ning tasakaalusta seejärel ainult treeningandmestik:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    SMOTE rakendamine enne andmete jagamist võib põhjustada andmeleket ja tulemusi kunstlikult parandada. Jäta testandmestik muutmata: see peaks sisaldama ainult algseid retsepte nende loomulikus klassijaotuses.

1. Loo SVC klassifitseerimismudel, nagu tegid eelmises õppetunnis:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Nüüd testi oma mudelit, kutsudes välja funktsiooni `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Prindi klassifitseerimisraport, et kontrollida mudeli kvaliteeti:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Siin on näidisraport algsete testretseptide kohta (tulemused võivad teegi versioonist sõltuvalt erineda):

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

### Teisenda oma mudel Onnxi vormingusse

Veendu, et kasutad teisendamisel õiget tensori suurust. Selles andmestikus on loetletud 380 koostisosa, seega pead selle arvu määrama väärtuses `FloatTensorType`:

1. Teisenda, kasutades tensori suurust 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Loo onx ja salvesta see failina **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Pane tähele, et saad teisendusskriptis edastada [valikuid](https://onnx.ai/sklearn-onnx/parameterized.html) Sellisel juhul määrasime 'nocl' väärtuseks True ja 'zipmap' väärtuseks False. Kuna tegemist on klassifitseerimismudeliga, saad ZipMapi eemaldada. See loob sõnastike loendi (pole vajalik). `nocl` näitab, et mudel sisaldab klassiteavet. Vähenda mudeli suurust, määrates `nocl` väärtuseks 'True'. 

Kogu märkmiku käivitamisel luuakse nüüd Onnxi mudel ja salvestatakse see sellesse kausta.

## Vaata oma mudelit

Onnxi mudelid pole Visual Studio Code'is kuigi hästi vaadeldavad, kuid olemas on väga hea tasuta tarkvara, mida paljud teadlased mudeli visualiseerimiseks kasutavad, et veenduda selle korrektses loomises. Laadi alla [Netron](https://github.com/lutzroeder/Netron) ja ava oma fail model.onnx. Näed oma lihtsat mudelit visualiseerituna, koos selle 380 sisendi ja klassifikaatoriga:

![Netroni vaade](../../../../translated_images/et/netron.a05f39410211915e.webp)

Netron on kasulik tööriist mudelite vaatamiseks.

Nüüd oled valmis seda vahvat mudelit veebirakenduses kasutama. Loome rakenduse, mis on abiks külmkappi vaadates ja mõeldes, millise ülejäänud koostisosade kombinatsiooniga saaks valmistada mudeli määratud köögile omase roa.

## Loo soovitav veebirakendus

Saad oma mudelit kasutada otse veebirakenduses. See arhitektuur võimaldab seda käitada ka kohapeal ja vajaduse korral isegi võrguühenduseta. Alusta faili `index.html` loomisest samasse kausta, kuhu salvestasid oma `model.onnx` faili.

1. Selles failis _index.html_, lisa järgmine märgistus:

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

1. Nüüd lisa `body` siltide vahele veidi märgistust, et kuvada koostisosade loend märkeruutudena:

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

    Pane tähele, et igale märkeruudule on määratud väärtus. See näitab andmestiku veergu, kus koostisosa asub. Näiteks selles tähestikulises loendis asub õun viiendas veerus, seega on selle väärtus '4', sest loendamine algab nullist. Konkreetse koostisosa indeksi leidmiseks vaata [koostisosade tabelit](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Kõigepealt impordi [Onnxi käituskeskkond](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnxi käituskeskkond võimaldab käitada Onnxi mudeleid paljudel riistvaraplatvormidel ning pakub optimeerimisi ja kasutatavat API-t.

1. Kui käituskeskkond on lisatud, saad selle välja kutsuda:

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

Selles koodis toimub mitu asja:

1. Lõid massiivi 380 võimaliku väärtusega (1 või 0) mis määratakse ja saadetakse mudelile järelduste tegemiseks vastavalt sellele, kas koostisosa märkeruut on märgitud.
2. Lõid märkeruutude massiivi ja võimaluse kontrollida, kas need olid märgitud, kasutades `init` funktsiooni, mis kutsutakse välja rakenduse käivitamisel. Kui märkeruut märgitakse, muudetakse `ingredients` massiivi, et see kajastaks valitud koostisosa.
3. Lõid `testCheckboxes` funktsiooni, mis kontrollib, kas mõni märkeruut on märgitud.
4. Kasutad nupu vajutamisel funktsiooni `startInference` ning kui mõni märkeruut on märgitud, käivitad järelduste tegemise.
5. Järelduste tegemise protseduur hõlmab järgmist:
   1. Mudeli asünkroonse laadimise ettevalmistamine
   2. Mudelile saadetava Tensori struktuuri loomine
   3. Mudelile saadetavaid 'feeds'-väärtusi, mis kajastavad `float_input` sisendit, mille lõid mudelit treenides (selle nime saad Netroni abil kontrollida)
   4. Nende 'feeds'-väärtuste mudelile saatmine ja vastuse ootamine

## Testi oma rakendust

Ava Visual Studio Code'is terminal selle kausta jaoks, kus asub sinu fail index.html. Veendu, et [http-server](https://www.npmjs.com/package/http-server) on globaalselt installitud, ning sisesta käsuviibale `http-server` . Avanema peaks localhost, kus saad vaadata oma veebirakendust. Kontrolli, millist kööki erinevate koostisosade põhjal soovitatakse:

![koostisosade veebirakendus](../../../../translated_images/et/web-app.4c76450cabe20036.webp)

Palju õnne! Lõid mõne väljaga „soovitusrakenduse”. Võta aega selle süsteemi edasiarendamiseks!
## 🚀 Väljakutse

Sinu veebirakendus on väga lihtne, seega arenda seda edasi, kasutades koostisosi ja nende indekseid [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) . Millised maitsekombinatsioonid sobivad mingi rahvustoidu valmistamiseks?

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Kordamine ja iseseisev õppimine

Selles õppetunnis käsitleti vaid põgusalt toidu koostisosade soovitussüsteemi loomise võimalusi, kuid see masinõppe rakenduste valdkond pakub väga palju näiteid. Loe lähemalt, kuidas neid süsteeme luuakse:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Ülesanne 

[Loo uus soovitussüsteem](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->