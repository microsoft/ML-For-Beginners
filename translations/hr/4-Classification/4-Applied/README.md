# Izradite web-aplikaciju za preporuku jela

U ovoj ćete lekciji izraditi klasifikacijski model koristeći neke tehnike koje ste naučili u prethodnim lekcijama i ukusni skup podataka o jelima koji se upotrebljava u cijeloj ovoj seriji. Osim toga, izradit ćete malu web-aplikaciju koja upotrebljava spremljeni model koristeći Onnxovo web-izvršno okruženje.

Jedna od najkorisnijih praktičnih primjena strojnog učenja jest izrada sustava za preporuke, a danas možete napraviti prvi korak u tom smjeru!

[![Predstavljamo ovu web-aplikaciju](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kliknite gornju sliku za videozapis: Jen Looper izrađuje web-aplikaciju koristeći klasificirane podatke o jelima

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/25)

U ovoj ćete lekciji naučiti:

- Kako izraditi model i spremiti ga kao Onnx model
- Kako upotrebljavati Netron za pregled modela
- Kako upotrebljavati model u web-aplikaciji za izvođenje zaključivanja

## Izradite svoj model

Izrada sustava strojnog učenja za praktičnu primjenu važan je dio iskorištavanja ovih tehnologija u poslovnim sustavima. Modele možete upotrebljavati unutar svojih web-aplikacija (i tako ih po potrebi upotrebljavati i izvan mreže) koristeći Onnx.

U [prethodnoj lekciji](../../3-Web-App/1-Web-App/README.md)izradili ste regresijski model za opažanja NLO-a, „ukiselili” ga i upotrijebili u aplikaciji Flask. Iako je ova arhitektura vrlo korisna, riječ je o Pythonovoj aplikaciji s punim skupom tehnologija, a vaši zahtjevi mogu uključivati i JavaScript aplikaciju. 

U ovoj lekciji možete izraditi osnovni sustav za zaključivanje temeljen na JavaScriptu. No najprije morate trenirati model i pretvoriti ga za upotrebu s Onnxom.

## Vježba – treniranje klasifikacijskog modela

Najprije istrenirajte klasifikacijski model koristeći očišćeni skup podataka o jelima koji smo upotrijebili. 

1. Započnite uvozom korisnih biblioteka:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Trebat će vam „[skl2onnx](https://onnx.ai/sklearn-onnx/)” za pretvaranje modela Scikit-learn u format Onnx.

1. Zatim obradite svoje podatke na isti način kao u prethodnim lekcijama tako da pročitate CSV datoteku koristeći `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Uklonite prva dva nepotrebna stupca i preostale podatke spremite kao „X”:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Oznake spremite kao „y”:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Započnite postupak treniranja

Upotrijebit ćemo biblioteku „SVC”, koja ima dobru točnost.

1. Uvezite odgovarajuće biblioteke iz Scikit-learna:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Odvojite skupove za treniranje i testiranje uz očuvanje udjela klasa, a zatim uravnotežite samo skup za treniranje:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Primjena SMOTE-a prije razdvajanja može uzrokovati curenje podataka i napuhati rezultate evaluacije. Ostavite testni skup nepromijenjen: trebao bi sadržavati samo izvorne recepte s njihovom prirodnom raspodjelom klasa.

1. Izradite SVC klasifikacijski model kao u prethodnoj lekciji:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Sada testirajte svoj model pozivom funkcije `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Ispišite izvješće o klasifikaciji kako biste provjerili kvalitetu modela:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Evo primjera izvješća za izvorne testne recepte (rezultati se mogu razlikovati ovisno o verzijama biblioteka):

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

### Pretvorite svoj model u Onnx

Obavezno izvršite pretvorbu s ispravnim brojem tenzora. Ovaj skup podataka sadrži 380 navedenih sastojaka, pa taj broj morate navesti u `FloatTensorType`:

1. Pretvorite koristeći broj tenzora 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Stvorite onx i spremite ga kao datoteku **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Imajte na umu da u skripti za pretvorbu možete proslijediti [opcije](https://onnx.ai/sklearn-onnx/parameterized.html) U ovom smo slučaju postavili „nocl” na True, a „zipmap” na False. Budući da je riječ o klasifikacijskom modelu, možete ukloniti ZipMap, koji stvara popis rječnika (nije potrebno). `nocl` odnosi se na uključivanje informacija o klasama u model. Smanjite veličinu modela postavljanjem `nocl` na „True”. 

Pokretanjem cijele bilježnice sada ćete izraditi Onnx model i spremiti ga u ovu mapu.

## Pregledajte svoj model

Onnx modele nije lako pregledavati u Visual Studio Codeu, ali postoji vrlo dobar besplatan softver kojim se mnogi istraživači koriste za vizualizaciju modela i provjeru je li ispravno izrađen. Preuzmite [Netron](https://github.com/lutzroeder/Netron) i otvorite datoteku model.onnx. Možete vidjeti vizualizaciju jednostavnog modela s 380 ulaza i navedenim klasifikatorom:

![Prikaz u Netronu](../../../../translated_images/hr/netron.a05f39410211915e.webp)

Netron je koristan alat za pregled modela.

Sada ste spremni upotrijebiti ovaj zgodan model u web-aplikaciji. Izradimo aplikaciju koja će vam dobro doći kada pogledate u hladnjak i pokušate odgonetnuti koju kombinaciju preostalih sastojaka možete upotrijebiti za pripremu određenog jela, prema procjeni vašeg modela.

## Izradite web-aplikaciju za preporuke

Model možete upotrebljavati izravno u web-aplikaciji. Ova vam arhitektura omogućuje i lokalno pokretanje, pa čak i izvanmrežnu upotrebu ako je potrebno. Započnite izradom `index.html` datoteke u istoj mapi u koju ste spremili datoteku `model.onnx` .

1. U ovoj datoteci _index.html_, dodajte sljedeću oznaku:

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

1. Sada, unutar oznaka `body` , dodajte malo oznaka za prikaz popisa potvrdnih okvira koji predstavljaju neke sastojke:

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

    Primijetite da je svakom potvrdnom okviru dodijeljena vrijednost. Ona predstavlja indeks na kojem se sastojak nalazi u skupu podataka. Primjerice, u ovom abecednom popisu jabuka zauzima peti stupac, pa je njezina vrijednost „4”, jer brojanje počinjemo od 0. Možete pogledati [proračunsku tablicu sastojaka](../../../../4-Classification/data/ingredient_indexes.csv) kako biste pronašli indeks određenog sastojka.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Najprije uvezite [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime omogućuje pokretanje Onnx modela na širokom rasponu hardverskih platformi, uz optimizacije i API za njihovu upotrebu.

1. Kada je Runtime postavljen, možete ga pozvati:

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

U ovom se kodu događa nekoliko stvari:

1. Stvorili ste polje s 380 mogućih vrijednosti (1 ili 0) koje će se postaviti i poslati modelu radi izvođenja zaključivanja, ovisno o tome je li potvrdni okvir za neki sastojak označen.
2. Stvorili ste polje potvrdnih okvira i način utvrđivanja jesu li označeni u funkciji `init` koja se poziva pri pokretanju aplikacije. Kada se označi potvrdni okvir, polje `ingredients` mijenja se kako bi odražavalo odabrani sastojak.
3. Stvorili ste funkciju `testCheckboxes` koja provjerava je li označen neki potvrdni okvir.
4. Upotrebljavate funkciju `startInference` kada se pritisne gumb; ako je označen neki potvrdni okvir, pokrećete zaključivanje.
5. Postupak zaključivanja obuhvaća:
   1. Postavljanje asinkronog učitavanja modela
   2. Izradu strukture Tensor za slanje modelu
   3. Izradu „feeds” koji odražavaju `float_input` ulaz koji ste stvorili prilikom treniranja modela (naziv možete provjeriti u Netronu)
   4. Slanje tih „feeds” modelu i čekanje odgovora

## Testirajte svoju aplikaciju

Otvorite terminal u Visual Studio Codeu u mapi u kojoj se nalazi datoteka index.html. Provjerite jeste li globalno instalirali [http-server](https://www.npmjs.com/package/http-server) i upišite `http-server` u odzivnik. Trebala bi se otvoriti lokalna adresa, na kojoj možete pogledati svoju web-aplikaciju. Provjerite koja se jela preporučuju na temelju različitih sastojaka:

![web-aplikacija za sastojke](../../../../translated_images/hr/web-app.4c76450cabe20036.webp)

Čestitamo, izradili ste web-aplikaciju za „preporuke” s nekoliko polja. Odvojite malo vremena za nadogradnju ovog sustava!
## 🚀Izazov

Vaša je web-aplikacija vrlo jednostavna, stoga je nastavite nadograđivati koristeći sastojke i njihove indekse iz [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) podataka. Koje kombinacije okusa odgovaraju određenom nacionalnom jelu?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Ponavljanje i samostalno učenje

Iako smo se u ovoj lekciji samo dotaknuli korisnosti izrade sustava za preporuku sastojaka za jela, ovo područje primjene strojnog učenja obiluje primjerima. Pročitajte više o izradi takvih sustava:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Zadatak 

[Izradite novi sustav za preporuke](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->