# Vytvorte webovú aplikáciu na odporúčanie kuchýň

V tejto lekcii vytvoríte klasifikačný model pomocou niektorých techník, ktoré ste sa naučili v predchádzajúcich lekciách, a chutného súboru údajov o kuchyniach, ktorý sa používa v celej tejto sérii. Okrem toho vytvoríte malú webovú aplikáciu, ktorá bude používať uložený model s využitím webového runtime prostredia Onnx.

Jedným z najužitočnejších praktických využití strojového učenia je vytváranie systémov odporúčaní a dnes môžete urobiť prvý krok týmto smerom!

[![Ukážka tejto webovej aplikácie](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: Jen Looper vytvára webovú aplikáciu s použitím klasifikovaných údajov o kuchyniach

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/25)

V tejto lekcii sa naučíte:

- Ako vytvoriť model a uložiť ho vo formáte Onnx
- Ako pomocou nástroja Netron preskúmať model
- Ako použiť model na inferenciu vo webovej aplikácii

## Vytvorte svoj model

Vytváranie systémov strojového učenia pre praktické využitie je dôležitou súčasťou využívania týchto technológií vo vašich podnikových systémoch. Modely môžete používať vo svojich webových aplikáciách (a v prípade potreby ich tak používať aj offline) pomocou Onnx.

V [predchádzajúcej lekcii](../../3-Web-App/1-Web-App/README.md), ste vytvorili regresný model o pozorovaniach UFO, „serializovali“ ho a použili v aplikácii Flask. Táto architektúra je veľmi užitočná, no ide o full-stack aplikáciu v Pythone a vaše požiadavky môžu zahŕňať použitie aplikácie v JavaScripte. 

V tejto lekcii môžete vytvoriť základný systém na inferenciu založený na JavaScripte. Najskôr však musíte natrénovať model a skonvertovať ho na použitie s Onnx.

## Cvičenie – natrénujte klasifikačný model

Najskôr natrénujte klasifikačný model pomocou vyčisteného súboru údajov o kuchyniach, ktorý sme použili. 

1. Začnite importovaním užitočných knižníc:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Potrebujete '[skl2onnx](https://onnx.ai/sklearn-onnx/)' na konverziu modelu Scikit-learn do formátu Onnx.

1. Potom pracujte s údajmi rovnako ako v predchádzajúcich lekciách: načítajte súbor CSV pomocou `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Odstráňte prvé dva nepotrebné stĺpce a zvyšné údaje uložte ako „X“:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Uložte menovky ako „y“:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Začnite s tréningovou rutinou

Použijeme knižnicu „SVC“, ktorá dosahuje dobrú presnosť.

1. Importujte príslušné knižnice zo Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Rozdeľte údaje na tréningovú a testovaciu množinu so zachovaním pomerov tried a potom vyvážte iba tréningovú množinu:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Použitie SMOTE pred rozdelením môže viesť k úniku informácií a nadhodnoteniu skóre vyhodnotenia. Testovaciu množinu ponechajte nezmenenú: mala by obsahovať iba pôvodné recepty s ich prirodzeným rozdelením tried.

1. Vytvorte klasifikačný model SVC rovnako ako v predchádzajúcej lekcii:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Teraz model otestujte pomocou volania `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Vypíšte klasifikačnú správu a skontrolujte kvalitu modelu:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Tu je príklad správy pre pôvodné testovacie recepty (výsledky sa môžu líšiť v závislosti od verzií knižníc):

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

### Skonvertujte model do formátu Onnx

Konverziu vykonajte so správnym číslom tenzora. Tento súbor údajov obsahuje 380 uvedených ingrediencií, takže toto číslo musíte zadať v `FloatTensorType`:

1. Konvertujte pomocou čísla tenzora 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Vytvorte súbor onx a uložte ho ako **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Upozorňujeme, že pri konverzii môžete zadať [možnosti](https://onnx.ai/sklearn-onnx/parameterized.html) v skripte. V tomto prípade sme nastavili „nocl“ na hodnotu True a „zipmap“ na hodnotu False. Keďže ide o klasifikačný model, môžete odstrániť ZipMap, ktorý vytvára zoznam slovníkov (nie je potrebné). `nocl` označuje, že informácie o triedach sú zahrnuté v modeli. Zmenšite veľkosť modelu nastavením `nocl` na hodnotu „True“. 

Spustením celého notebooku teraz vytvoríte model Onnx a uložíte ho do tohto priečinka.

## Zobrazte si model

Modely Onnx nie sú v kóde Visual Studio dobre viditeľné, no existuje veľmi dobrý bezplatný softvér, ktorý mnohí výskumníci používajú na vizualizáciu modelu a overenie, či je správne vytvorený. Stiahnite si [Netron](https://github.com/lutzroeder/Netron) a otvorte súbor model.onnx. Uvidíte vizualizáciu svojho jednoduchého modelu s jeho 380 vstupmi a klasifikátorom:

![Vizualizácia v Netron](../../../../translated_images/sk/netron.a05f39410211915e.webp)

Netron je užitočný nástroj na zobrazovanie modelov.

Teraz môžete tento šikovný model použiť vo webovej aplikácii. Vytvorme aplikáciu, ktorá sa vám zíde, keď budete nazerať do chladničky a rozmýšľať, akú kombináciu zvyšných ingrediencií môžete použiť na prípravu určitej kuchyne podľa odporúčania vášho modelu.

## Vytvorte webovú aplikáciu na odporúčanie

Model môžete použiť priamo vo webovej aplikácii. Táto architektúra vám tiež umožní spúšťať ho lokálne, a v prípade potreby aj offline. Najskôr vytvorte `index.html` súbor v rovnakom priečinku, v ktorom máte uložený svoj `model.onnx` súbor.

1. Do tohto súboru _index.html_, pridajte nasledujúce značky:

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

1. Teraz v rámci značiek `body` pridajte trochu značkovacieho kódu, ktorý zobrazí zoznam začiarkavacích políčok s niekoľkými ingredienciami:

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

    Všimnite si, že každé začiarkavacie políčko má priradenú hodnotu. Tá označuje index, na ktorom sa ingrediencia nachádza podľa súboru údajov. Napríklad jablko je v tomto abecedne zoradenom zozname v piatom stĺpci, preto má hodnotu „4“, keďže počítame od 0. Index konkrétnej ingrediencie môžete zistiť v [tabuľke ingrediencií](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Najskôr importujte [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime umožňuje spúšťať modely Onnx na širokej škále hardvérových platforiem vrátane optimalizácií a rozhrania API na ich používanie.

1. Po pridaní Runtime ho môžete zavolať:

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

V tomto kóde sa deje niekoľko vecí:

1. Vytvorili ste pole 380 možných hodnôt (1 alebo 0) ktoré sa nastavia a odošlú modelu na inferenciu podľa toho, či je začiarkavacie políčko s danou ingredienciou začiarknuté.
2. Vytvorili ste pole začiarkavacích políčok a spôsob, ako zistiť, či boli začiarknuté, v rámci `init` funkcie, ktorá sa zavolá pri spustení aplikácie. Keď je začiarkavacie políčko začiarknuté, pole `ingredients` sa upraví tak, aby zodpovedalo vybranej ingrediencii.
3. Vytvorili ste `testCheckboxes` funkciu, ktorá kontroluje, či bolo začiarknuté niektoré z políčok.
4. Používate `startInference` funkciu po stlačení tlačidla; ak je začiarknuté niektoré políčko, spustíte inferenciu.
5. Rutinа inferencie zahŕňa:
   1. Asynchrónne načítanie modelu
   2. Vytvorenie štruktúry Tensor, ktorá sa odošle modelu
   3. Vytvorenie objektu „feeds“, ktorý zodpovedá `float_input` vstupu, ktorý ste vytvorili pri trénovaní modelu (názov môžete overiť v nástroji Netron)
   4. Odoslanie týchto objektov „feeds“ modelu a čakanie na odpoveď

## Otestujte svoju aplikáciu

Otvorte terminál v kóde Visual Studio v priečinku, v ktorom sa nachádza súbor index.html. Uistite sa, že máte [http-server](https://www.npmjs.com/package/http-server) nainštalovaný globálne, a zadajte `http-server` do príkazového riadka. Mal by sa otvoriť localhost a budete si môcť pozrieť svoju webovú aplikáciu. Skontrolujte, akú kuchyňu model odporúča na základe rôznych ingrediencií:

![webová aplikácia s ingredienciami](../../../../translated_images/sk/web-app.4c76450cabe20036.webp)

Gratulujeme, vytvorili ste webovú aplikáciu na „odporúčanie“ s niekoľkými poľami. Venujte chvíľu jej rozšíreniu!
## 🚀Výzva

Vaša webová aplikácia je veľmi jednoduchá, preto ju ďalej rozvíjajte pomocou ingrediencií a ich indexov z [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) údajov. Aké kombinácie chutí sa hodia na prípravu konkrétneho národného jedla?

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Opakovanie a samoštúdium

Táto lekcia sa iba stručne venovala užitočnosti vytvárania systému odporúčaní potravinových ingrediencií, no táto oblasť aplikácií strojového učenia ponúka množstvo zaujímavých príkladov. Prečítajte si viac o tom, ako sa tieto systémy vytvárajú:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Zadanie 

[Vytvorte nový systém odporúčaní](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->