# Vytvořte webovou aplikaci pro doporučování kuchyní

V této lekci vytvoříte klasifikační model pomocí některých technik, které jste se naučili v předchozích lekcích, a chutné datové sady kuchyní používané v celé této sérii. Kromě toho vytvoříte malou webovou aplikaci, která bude využívat uložený model prostřednictvím webového běhového prostředí Onnx.

Jedním z nejužitečnějších praktických využití strojového učení je vytváření doporučovacích systémů a dnes můžete udělat první krok tímto směrem!

[![Ukázka této webové aplikace](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Kliknutím na obrázek výše spustíte video: Jen Looper vytváří webovou aplikaci pomocí klasifikovaných údajů o kuchyních

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/25)

V této lekci se naučíte:

- Jak vytvořit model a uložit ho jako model Onnx
- Jak pomocí nástroje Netron prozkoumat model
- Jak použít model k odvozování ve webové aplikaci

## Vytvořte svůj model

Vytváření systémů strojového učení pro praktické využití je důležitou součástí zapojování těchto technologií do firemních systémů. Modely můžete používat ve svých webových aplikacích (a v případě potřeby je tak používat v offline prostředí) pomocí Onnx.

V [předchozí lekci](../../3-Web-App/1-Web-App/README.md)jste vytvořili regresní model o pozorováních UFO, „serializovali“ ho a použili ve Flaskové aplikaci. Tuto architekturu je užitečné znát, jde však o plnohodnotnou aplikaci v Pythonu a vaše požadavky mohou zahrnovat použití aplikace v JavaScriptu. 

V této lekci můžete vytvořit základní systém pro odvozování založený na JavaScriptu. Nejprve však musíte natrénovat model a převést ho pro použití s Onnx.

## Cvičení – natrénování klasifikačního modelu

Nejprve natrénujte klasifikační model pomocí vyčištěné datové sady kuchyní, kterou jsme použili. 

1. Začněte importem užitečných knihoven:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Budete potřebovat '[skl2onnx](https://onnx.ai/sklearn-onnx/)' pro převod modelu Scikit-learn do formátu Onnx.

1. Poté pracujte s daty stejně jako v předchozích lekcích: načtěte soubor CSV pomocí `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Odstraňte první dva nepotřebné sloupce a zbývající data uložte jako „X“:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Štítky uložte jako „y“:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Začněte s trénováním

Použijeme knihovnu „SVC“, která dosahuje dobré přesnosti.

1. Importujte příslušné knihovny ze Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Rozdělte data na trénovací a testovací sady se zachováním poměrného zastoupení tříd a vyvažte pouze trénovací sadu:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Použití SMOTE před rozdělením může způsobit únik informací a nadhodnotit skóre vyhodnocení. Testovací sadu ponechte beze změny: měla by obsahovat pouze původní recepty s jejich přirozeným rozložením tříd.

1. Vytvořte klasifikační model SVC stejně jako v předchozí lekci:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Nyní model otestujte voláním `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Vypište klasifikační přehled a ověřte kvalitu modelu:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Toto je ukázkový přehled výsledků pro původní testovací recepty (výsledky se mohou lišit podle verzí knihoven):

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

### Převeďte model do formátu Onnx

Převod proveďte se správným počtem prvků Tensoru. Tato datová sada obsahuje 380 uvedených ingrediencí, proto tento počet uveďte v `FloatTensorType`:

1. Proveďte převod s počtem prvků Tensoru 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Vytvořte onx a uložte ho jako soubor **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Všimněte si, že ve skriptu převodu můžete předat [volby](https://onnx.ai/sklearn-onnx/parameterized.html) V tomto případě jsme předali hodnotu True pro „nocl“ a hodnotu False pro „zipmap“. Protože jde o klasifikační model, můžete odebrat ZipMap, který vytváří seznam slovníků (není nutné). `nocl` označuje zahrnutí informací o třídách do modelu. Zmenšete model nastavením `nocl` na hodnotu „True“. 

Spuštěním celého notebooku nyní vytvoříte model Onnx a uložíte ho do této složky.

## Prohlédněte si svůj model

Modely Onnx nejsou ve Visual Studio Code příliš dobře viditelné, ale existuje velmi dobrý bezplatný software, který mnoho výzkumníků používá k vizualizaci modelu a ověření, že byl správně vytvořen. Stáhněte si [Netron](https://github.com/lutzroeder/Netron) a otevřete soubor model.onnx. Uvidíte vizualizaci jednoduchého modelu s 380 vstupy a uvedeným klasifikátorem:

![Vizualizace v Netronu](../../../../translated_images/cs/netron.a05f39410211915e.webp)

Netron je užitečný nástroj k prohlížení vašich modelů.

Nyní můžete tento šikovný model použít ve webové aplikaci. Pojďme vytvořit aplikaci, která se vám bude hodit, až se podíváte do lednice a budete chtít zjistit, jakou kombinaci zbylých ingrediencí můžete použít k přípravě dané kuchyně podle modelu.

## Vytvořte webovou aplikaci pro doporučování

Model můžete použít přímo ve webové aplikaci. Tato architektura vám také umožňuje spouštět ho místně, a v případě potřeby dokonce offline. Začněte vytvořením `index.html` souboru ve stejné složce, do které jste uložili svůj `model.onnx` soubor.

1. Do tohoto souboru _index.html_, přidejte následující značky:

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

1. Nyní v rámci značek `body` přidejte trochu značkovacího kódu, kterým zobrazíte seznam zaškrtávacích políček představujících některé ingredience:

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

    Všimněte si, že každé zaškrtávací políčko má přiřazenou hodnotu. Ta odpovídá indexu, na kterém se daná ingredience nachází v datové sadě. Například jablko je v tomto abecedním seznamu v pátém sloupci, takže jeho hodnota je „4“, protože počítáme od 0. Index dané ingredience můžete zjistit v [tabulce ingrediencí](../../../../4-Classification/data/ingredient_indexes.csv) .

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Nejprve importujte [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime umožňuje spouštět vaše modely Onnx na široké škále hardwarových platforem, včetně optimalizací a rozhraní API, které k tomu slouží.

1. Po nastavení běhového prostředí ho můžete zavolat:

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

V tomto kódu se děje několik věcí:

1. Vytvořili jste pole 380 možných hodnot (1 nebo 0) které se nastaví a odešlou modelu k odvozování podle toho, zda je zaškrtávací políčko dané ingredience zaškrtnuté.
2. Vytvořili jste pole zaškrtávacích políček a způsob, jak zjistit, zda byla zaškrtnuta, pomocí `init` funkce, která se zavolá při spuštění aplikace. Když je zaškrtnuté některé políčko, `ingredients` pole se upraví tak, aby odráželo zvolenou ingredienci.
3. Vytvořili jste `testCheckboxes` funkci, která kontroluje, zda bylo zaškrtnuto nějaké políčko.
4. Použijete funkci `startInference` po stisknutí tlačítka; pokud je zaškrtnuto nějaké políčko, spustíte odvozování.
5. Postup odvozování zahrnuje:
   1. Nastavení asynchronního načítání modelu
   2. Vytvoření struktury Tensor, která se odešle modelu
   3. Vytvoření položek „feeds“, které odpovídají `float_input` vstupu vytvořenému při trénování modelu (název můžete ověřit v nástroji Netron)
   4. Odeslání těchto položek „feeds“ modelu a čekání na odpověď

## Otestujte svou aplikaci

Otevřete ve Visual Studio Code terminál ve složce, ve které se nachází soubor index.html. Ujistěte se, že máte globálně nainstalovaný [http-server](https://www.npmjs.com/package/http-server) a do příkazového řádku zadejte `http-server` . Měla by se otevřít adresa localhost, na které si můžete zobrazit webovou aplikaci. Podle různých ingrediencí ověřte, jaká kuchyně bude doporučena:

![Webová aplikace s ingrediencemi](../../../../translated_images/cs/web-app.4c76450cabe20036.webp)

Gratulujeme, vytvořili jste webovou aplikaci pro „doporučování“ s několika poli. Věnujte nějaký čas jejímu dalšímu rozšiřování!
## 🚀Výzva

Vaše webová aplikace je velmi jednoduchá, proto ji dále rozšiřte pomocí ingrediencí a jejich indexů z [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) . Jaké kombinace chutí se hodí k přípravě konkrétního národního jídla?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Opakování a samostudium

Tato lekce se jen krátce věnovala užitečnosti vytváření systému pro doporučování potravinových ingrediencí, ale tato oblast aplikací strojového učení nabízí mnoho zajímavých příkladů. Přečtěte si více o tom, jak se tyto systémy vytvářejí:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Zadání 

[Vytvořte novou aplikaci pro doporučování](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->