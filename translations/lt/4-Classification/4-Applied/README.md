# Sukurkite kulinarijos rekomendavimo žiniatinklio programą

Šioje pamokoje sukursite klasifikavimo modelį, pasitelkę kai kuriuos ankstesnėse pamokose išmoktus metodus ir gardžių patiekalų duomenų rinkinį, naudotą visoje šioje pamokų serijoje. Be to, sukursite nedidelę žiniatinklio programą, kurioje bus naudojamas išsaugotas modelis, pasitelkiant Onnx žiniatinklio vykdymo aplinką.

Vienas iš naudingiausių praktinių mašininio mokymosi pritaikymo būdų yra rekomendavimo sistemų kūrimas, o šiandien galite žengti pirmąjį žingsnį šia kryptimi!

[![Pristatome šią žiniatinklio programą](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir peržiūrėkite vaizdo įrašą: Jen Looper kuria žiniatinklio programą, naudodama klasifikuotus patiekalų duomenis

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Šioje pamokoje sužinosite:

- Kaip sukurti modelį ir išsaugoti jį Onnx formatu
- Kaip naudoti Netron modeliui apžiūrėti
- Kaip naudoti modelį išvadoms žiniatinklio programoje gauti

## Sukurkite savo modelį

Taikomųjų mašininio mokymosi sistemų kūrimas yra svarbi šių technologijų pritaikymo verslo sistemose dalis. Modelius galite naudoti savo žiniatinklio programose (ir, jei reikia, naudoti juos neprisijungę prie interneto) pasitelkdami Onnx.

Ankstesnėje [pamokoje](../../3-Web-App/1-Web-App/README.md)sukūrėte regresijos modelį apie NSO stebėjimus, jį „užkonservavote“ ir panaudojote Flask programoje. Nors šią architektūrą naudinga išmanyti, tai yra visos grandinės Python programa, o jūsų poreikiams gali prireikti JavaScript programos. 

Šioje pamokoje galite sukurti paprastą JavaScript pagrįstą išvadų sistemą. Tačiau pirmiausia turite išmokyti modelį ir konvertuoti jį, kad jį būtų galima naudoti su Onnx.

## Pratimas – išmokykite klasifikavimo modelį

Pirmiausia išmokykite klasifikavimo modelį, naudodami išvalytą patiekalų duomenų rinkinį, kurį naudojome anksčiau. 

1. Pradėkite importuodami naudingas bibliotekas:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Jums reikia '[skl2onnx](https://onnx.ai/sklearn-onnx/)' , kad galėtumėte konvertuoti Scikit-learn modelį į Onnx formatą.

1. Tada dirbkite su duomenimis taip pat, kaip ankstesnėse pamokose, nuskaitydami CSV failą naudodami `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Pašalinkite pirmus du nereikalingus stulpelius, o likusius duomenis išsaugokite kaip „X“:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Išsaugokite žymas kaip „y“:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Pradėkite mokymo procedūrą

Naudosime „SVC“ biblioteką, kuri pasižymi geru tikslumu.

1. Importuokite atitinkamas bibliotekas iš Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Atskirkite mokymo ir testavimo rinkinius, išlaikydami klasių proporcijas, o tada subalansuokite tik mokymo rinkinį:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Taikant SMOTE prieš padalijimą, informacija gali nutekėti ir vertinimo balai gali būti dirbtinai padidinti. Testavimo rinkinio nekeiskite: jame turi būti tik originalūs receptai ir natūralus klasių pasiskirstymas.

1. Sukurkite SVC klasifikavimo modelį, kaip tai darėte ankstesnėje pamokoje:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Dabar išbandykite savo modelį, iškviesdami `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Atspausdinkite klasifikavimo ataskaitą ir patikrinkite modelio kokybę:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Štai pavyzdinė ataskaita apie pradinius testavimo receptus (rezultatai gali skirtis, priklausomai nuo bibliotekų versijų):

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

### Konvertuokite savo modelį į Onnx

Konvertuodami nurodykite tinkamą Tensor skaičių. Šiame duomenų rinkinyje išvardyta 380 ingredientų, todėl šį skaičių turite nurodyti `FloatTensorType`:

1. Konvertuokite nurodydami 380 Tensor skaičių.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Sukurkite onx ir išsaugokite jį kaip failą **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Atkreipkite dėmesį, kad galite perduoti [parinktis](https://onnx.ai/sklearn-onnx/parameterized.html) konvertavimo scenarijui. Šiuo atveju „nocl“ nustatėme į True, o „zipmap“ – į False. Kadangi tai klasifikavimo modelis, galite pašalinti ZipMap, kuris sukuria žodynų sąrašą (tai nebūtina). `nocl` nurodo, kad modelyje pateikiama informacija apie klases. Sumažinkite modelio dydį nustatydami `nocl` į „True“. 

Paleidus visą bloknotą, bus sukurtas Onnx modelis ir išsaugotas šiame aplanke.

## Peržiūrėkite savo modelį

Onnx modeliai Visual Studio Code aplinkoje nėra labai aiškiai matomi, tačiau yra puiki nemokama programinė įranga, kurią daugelis tyrėjų naudoja modeliams vizualizuoti ir įsitikinti, kad jie tinkamai sukurti. Atsisiųskite [Netron](https://github.com/lutzroeder/Netron) ir atidarykite failą model.onnx. Galėsite peržiūrėti paprastą modelį, kuriame pateikta 380 įvesčių ir klasifikatorius:

![Netron vizualizacija](../../../../translated_images/lt/netron.a05f39410211915e.webp)

Netron – patogus įrankis modeliams peržiūrėti.

Dabar galite panaudoti šį puikų modelį žiniatinklio programoje. Sukurkime programą, kuri pravers pasižvalgius šaldytuve ir bandant išsiaiškinti, kokį patiekalą galima pagaminti iš turimų ingredientų likučių derinio, kaip nustatė jūsų modelis.

## Sukurkite rekomendavimo žiniatinklio programą

Modelį galite naudoti tiesiogiai žiniatinklio programoje. Ši architektūra taip pat leidžia jį paleisti vietoje ir, jei reikia, net neprisijungus prie interneto. Pradėkite kurdami `index.html` failą tame pačiame aplanke, kuriame išsaugojote savo `model.onnx` failą.

1. Šiame faile _index.html_, pridėkite šį žymėjimą:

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

1. Dabar, dirbdami su `body` žymomis, pridėkite šiek tiek žymėjimo, kad būtų rodomas žymimųjų langelių, atitinkančių kai kuriuos ingredientus, sąrašas:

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

    Atkreipkite dėmesį, kad kiekvienam žymimajam langeliui priskirta reikšmė. Ji nurodo duomenų rinkinio vietą, kurioje randamas ingredientas. Pavyzdžiui, šiame abėcėliniame sąraše obuolys yra penktame stulpelyje, todėl jo reikšmė yra „4“, nes skaičiuoti pradedame nuo 0. Norėdami sužinoti konkretaus ingrediento indeksą, galite peržiūrėti [ingredientų skaičiuoklę](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Pirmiausia importuokite [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime leidžia paleisti Onnx modelius įvairiose aparatinės įrangos platformose, pasitelkiant optimizavimą ir naudojant tam skirtą API.

1. Įdiegę Runtime, galite ją iškviesti:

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

Šiame kode vyksta keli dalykai:

1. Sukūrėte 380 galimų reikšmių masyvą (1 arba 0) kurias reikia nustatyti ir perduoti modeliui išvadoms gauti, atsižvelgiant į tai, ar pažymėtas ingrediento žymimasis langelis.
2. Sukūrėte žymimųjų langelių masyvą ir būdą nustatyti, ar jie pažymėti, naudodami `init` funkciją, kuri iškviečiama paleidus programą. Kai pažymimas žymimasis langelis, `ingredients` masyvas pakeičiamas, kad jame atsispindėtų pasirinktas ingredientas.
3. Sukūrėte `testCheckboxes` funkciją, kuri patikrina, ar pažymėtas bent vienas žymimasis langelis.
4. Naudojate `startInference` funkciją, kai paspaudžiamas mygtukas, ir, jei pažymėtas bent vienas žymimasis langelis, pradedate gauti išvadas.
5. Išvadų gavimo procedūrą sudaro:
   1. Asinchroninio modelio įkėlimo nustatymas
   2. Tensor struktūros, kuri bus perduota modeliui, sukūrimas
   3. „feeds“ objektų, atitinkančių `float_input` įvestį, kurią sukūrėte mokydami modelį, sukūrimas (šį pavadinimą galite patikrinti naudodami Netron)
   4. Šių „feeds“ objektų perdavimas modeliui ir atsakymo laukimas

## Išbandykite savo programą

Atidarykite terminalą Visual Studio Code aplinkoje, aplanke, kuriame yra jūsų index.html failas. Įsitikinkite, kad [http-server](https://www.npmjs.com/package/http-server) įdiegta globaliai, ir įveskite `http-server` komandų eilutėje. Turėtų atsidaryti vietinis serveris, kuriame galėsite peržiūrėti savo žiniatinklio programą. Išbandykite, kokį patiekalą ji rekomenduoja pagal įvairius ingredientus:

![ingredientų žiniatinklio programa](../../../../translated_images/lt/web-app.4c76450cabe20036.webp)

Sveikiname sukūrus „rekomendavimo“ žiniatinklio programą su keliais laukais. Skirkite laiko šiai sistemai išplėsti!
## 🚀Iššūkis

Jūsų žiniatinklio programa labai paprasta, tad patobulinkite ją naudodami ingredientus ir jų indeksus iš [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) duomenų. Kokie skonių deriniai tinka konkrečiam nacionaliniam patiekalui?

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Apžvalga ir savarankiškas mokymasis

Šioje pamokoje tik trumpai aptarėme, kaip naudinga kurti maisto ingredientų rekomendavimo sistemą, tačiau šioje mašininio mokymosi taikymo srityje gausu pavyzdžių. Paskaitykite daugiau apie tai, kaip kuriamos tokios sistemos:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Užduotis 

[Sukurkite naują rekomendavimo sistemą](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->