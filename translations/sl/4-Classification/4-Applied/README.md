# Izdelajte spletno aplikacijo za priporočanje kulinarike

V tej lekciji boste izdelali klasifikacijski model z uporabo nekaterih tehnik, ki ste se jih naučili v prejšnjih lekcijah, ter podatkovnega nabora okusnih jedi, ki se uporablja v tej seriji. Poleg tega boste izdelali majhno spletno aplikacijo, ki bo uporabljala shranjeni model prek spletnega izvajalnega okolja Onnx.

Ena najuporabnejših praktičnih uporab strojnega učenja je izdelava priporočilnih sistemov, danes pa lahko naredite prvi korak v tej smeri!

[![Predstavitev te spletne aplikacije](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka: Jen Looper izdela spletno aplikacijo s klasificiranimi podatki o kulinariki

## [Preizkus pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/25)

V tej lekciji se boste naučili:

- Kako izdelati model in ga shraniti kot model Onnx
- Kako z orodjem Netron pregledati model
- Kako uporabiti svoj model za sklepanje v spletni aplikaciji

## Izdelajte svoj model

Izdelava sistemov strojnega učenja za praktično uporabo je pomemben del izkoriščanja teh tehnologij v poslovnih sistemih. Modele lahko uporabite v svojih spletnih aplikacijah (in jih tako po potrebi uporabljate tudi brez povezave) z uporabo Onnx.

V [prejšnji lekciji](../../3-Web-App/1-Web-App/README.md)ste izdelali regresijski model o opažanjih NLP, ga »vložili« in uporabili v aplikaciji Flask. Čeprav je to zelo uporabna arhitektura, gre za aplikacijo Python s celotnim skladom tehnologij, vaše zahteve pa lahko vključujejo uporabo aplikacije JavaScript. 

V tej lekciji lahko izdelate osnovni sistem za sklepanje, ki temelji na JavaScriptu. Najprej pa morate izuriti model in ga pretvoriti za uporabo z Onnxom.

## Vaja – izurite klasifikacijski model

Najprej izurite klasifikacijski model z očiščenim naborom podatkov o kulinariki, ki smo ga uporabili. 

1. Začnite z uvozom uporabnih knjižnic:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Potrebujete »[skl2onnx](https://onnx.ai/sklearn-onnx/)« za pretvorbo modela Scikit-learn v obliko Onnx.

1. Nato obdelajte podatke enako kot v prejšnjih lekcijah: preberite datoteko CSV z uporabo `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Odstranite prva dva nepotrebna stolpca in preostale podatke shranite kot »X«:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Oznake shranite kot »y«:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Začnite postopek učenja

Uporabili bomo knjižnico »SVC«, ki zagotavlja dobro natančnost.

1. Uvozite ustrezne knjižnice iz Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Ločite učne in testne množice ter ohranite deleže razredov, nato pa uravnotežite samo učno množico:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Uporaba SMOTE pred razdelitvijo lahko povzroči uhajanje informacij in napihne ocene vrednotenja. Testna množica naj ostane nespremenjena: vsebuje naj samo izvirne recepte z njihovo naravno porazdelitvijo razredov.

1. Izdelajte klasifikacijski model SVC, tako kot ste to storili v prejšnji lekciji:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Zdaj preizkusite svoj model tako, da pokličete `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Izpišite poročilo o klasifikaciji, da preverite kakovost modela:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Tukaj je primer poročila za izvirne testne recepte (rezultati se lahko razlikujejo glede na različice knjižnic):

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

### Pretvorite svoj model v Onnx

Poskrbite, da bo pretvorba izvedena z ustreznim številom elementov tenzorja. Ta nabor podatkov vsebuje 380 navedenih sestavin, zato morate to število navesti v `FloatTensorType`:

1. Pretvorbo izvedite z uporabo tenzorja s 380 elementi.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Ustvarite onx in ga shranite kot datoteko **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Upoštevajte, da lahko v skript za pretvorbo posredujete [možnosti](https://onnx.ai/sklearn-onnx/parameterized.html) V tem primeru smo nastavili »nocl« na True in »zipmap« na False. Ker gre za klasifikacijski model, lahko odstranite ZipMap, ki ustvari seznam slovarjev (ni potrebno). `nocl` se nanaša na vključitev informacij o razredih v model. Zmanjšajte velikost modela tako, da nastavite `nocl` na »True«. 

Če zdaj zaženete celoten zvezek, boste izdelali model Onnx in ga shranili v to mapo.

## Oglejte si svoj model

Modeli Onnx v Visual Studio Code niso dobro vidni, vendar obstaja zelo dobro brezplačno orodje, ki ga uporabljajo številni raziskovalci za vizualizacijo modela in preverjanje, ali je pravilno izdelan. Prenesite [Netron](https://github.com/lutzroeder/Netron) in odprite datoteko model.onnx. Ogledate si lahko vizualizacijo preprostega modela, na kateri je navedenih njegovih 380 vhodov in klasifikator:

![Vizualizacija v Netronu](../../../../translated_images/sl/netron.a05f39410211915e.webp)

Netron je uporabno orodje za ogled modelov.

Zdaj ste pripravljeni uporabiti ta priročni model v spletni aplikaciji. Izdelajmo aplikacijo, ki vam bo prišla prav, ko boste pogledali v hladilnik in poskušali ugotoviti, katero kombinacijo preostalih sestavin lahko uporabite za pripravo določene kulinarike, kot jo določa vaš model.

## Izdelajte spletno aplikacijo za priporočanje

Model lahko uporabite neposredno v spletni aplikaciji. Ta arhitektura omogoča tudi lokalno delovanje, po potrebi celo brez povezave. Začnite tako, da ustvarite `index.html` datoteko v isti mapi, v katero ste shranili datoteko `model.onnx` .

1. V tej datoteki _index.html_, dodajte naslednjo oznako:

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

1. Zdaj v oznake `body` dodajte nekaj oznak za prikaz seznama potrditvenih polj, ki predstavljajo nekatere sestavine:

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

    Upoštevajte, da ima vsako potrditveno polje določeno vrednost. Ta predstavlja indeks, na katerem je sestavina navedena v naboru podatkov. Jabolko je na primer na tem abecednem seznamu v petem stolpcu, zato je njegova vrednost »4«, saj začnemo šteti pri 0. Indeks določene sestavine lahko poiščete v [preglednici sestavin](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Najprej uvozite [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime omogoča izvajanje modelov Onnx na številnih različnih strojnoprogramskih platformah, vključno z optimizacijami in API-jem za njihovo uporabo.

1. Ko je izvajalno okolje pripravljeno, ga lahko pokličete:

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

V tej kodi se dogaja več stvari:

1. Ustvarili ste polje z 380 možnimi vrednostmi (1 ali 0) ki jih nastavite in pošljete modelu za sklepanje glede na to, ali je potrditveno polje za sestavino označeno.
2. Ustvarili ste polje potrditvenih polj in način ugotavljanja, ali so bila označena v `init` funkciji, ki se pokliče ob zagonu aplikacije. Ko označite potrditveno polje, se polje `ingredients` spremeni tako, da odraža izbrano sestavino.
3. Ustvarili ste `testCheckboxes` funkcijo, ki preveri, ali je označeno katero od potrditvenih polj.
4. Uporabite `startInference` funkcijo ob kliku gumba; če je označeno katero koli potrditveno polje, se začne sklepanje.
5. Postopek sklepanja vključuje:
   1. Nastavitev asinhronega nalaganja modela
   2. Ustvarjanje strukture Tensor za pošiljanje modelu
   3. Ustvarjanje »vhodov« (feeds), ki odražajo `float_input` vhod, ki ste ga ustvarili pri učenju modela (ime lahko preverite z orodjem Netron)
   4. Pošiljanje teh »vhodov« modelu in čakanje na odgovor

## Preizkusite svojo aplikacijo

V Visual Studio Code odprite terminalsko sejo v mapi, v kateri je datoteka index.html. Prepričajte se, da imate [http-server](https://www.npmjs.com/package/http-server) nameščen globalno, in v poziv vnesite `http-server` . Odpreti bi se morala stran localhost, kjer si lahko ogledate svojo spletno aplikacijo. Preverite, katera kulinarika je priporočena glede na različne sestavine:

![Spletna aplikacija za sestavine](../../../../translated_images/sl/web-app.4c76450cabe20036.webp)

Čestitamo, izdelali ste spletno aplikacijo za »priporočanje« z nekaj polji. Vzemite si čas in jo še nadgradite!
## 🚀Izziv

Vaša spletna aplikacija je zelo preprosta, zato jo še nadgradite z uporabo sestavin in njihovih indeksov iz [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) podatkov. Katere kombinacije okusov so primerne za pripravo določene nacionalne jedi?

## [Preizkus po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ponovitev in samostojno učenje

Ta lekcija je le na kratko predstavila uporabnost izdelave priporočilnega sistema za sestavine živil, vendar je na tem področju uporabe strojnega učenja veliko zanimivih primerov. Preberite več o tem, kako so ti sistemi izdelani:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Naloga 

[Izdelajte nov sistem za priporočanje](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->