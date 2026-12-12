# Jenga Programu ya Wavuti ya Kupendekeza Vyakula

Katika somo hili, utajenga modeli ya uainishaji ukitumia baadhi ya mbinu ulizojifunza katika masomo yaliyotangulia na seti ya data tamu ya vyakula iliyotumika katika mfululizo huu wote. Zaidi ya hayo, utajenga programu ndogo ya wavuti itakayotumia modeli iliyohifadhiwa, kwa kutumia mazingira ya uendeshaji ya wavuti ya Onnx.

Mojawapo ya matumizi ya vitendo yenye manufaa zaidi ya ujifunzaji wa mashine ni kujenga mifumo ya mapendekezo, na leo unaweza kupiga hatua ya kwanza kuelekea huko!

[![Tunakuletea programu hii ya wavuti](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 Bofya picha iliyo hapo juu kutazama video: Jen Looper anajenga programu ya wavuti kwa kutumia data ya vyakula iliyoainishwa

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Katika somo hili utajifunza:

- Jinsi ya kujenga modeli na kuihifadhi kama modeli ya Onnx
- Jinsi ya kutumia Netron kukagua modeli
- Jinsi ya kutumia modeli yako katika programu ya wavuti kufanya makisio

## Jenga modeli yako

Kujenga mifumo ya ML inayotumika ni sehemu muhimu ya kutumia teknolojia hizi katika mifumo ya biashara yako. Unaweza kutumia modeli ndani ya programu zako za wavuti (na hivyo kuzitumia katika mazingira yasiyo na muunganisho wa intaneti ikihitajika) kwa kutumia Onnx.

Katika [somo lililotangulia](../../3-Web-App/1-Web-App/README.md), ulijenga modeli ya Regression kuhusu kuonekana kwa UFO, ukaibadilisha kuwa faili ya "pickle", na kuitumia katika programu ya Flask. Ingawa usanifu huu ni muhimu sana kuufahamu, ni programu kamili ya Python inayojumuisha sehemu zote, na mahitaji yako yanaweza kujumuisha matumizi ya programu ya JavaScript. 

Katika somo hili, unaweza kujenga mfumo wa msingi wa makisio unaotumia JavaScript. Hata hivyo, kwanza unahitaji kufundisha modeli na kuibadilisha ili itumike na Onnx.

## Zoezi - fundisha modeli ya uainishaji

Kwanza, fundisha modeli ya uainishaji ukitumia seti ya data ya vyakula iliyosafishwa tuliyotumia. 

1. Anza kwa kuleta maktaba muhimu:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Unahitaji '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ili kusaidia kubadilisha modeli yako ya Scikit-learn kuwa umbizo la Onnx.

1. Kisha, shughulikia data yako kama ulivyofanya katika masomo yaliyotangulia, kwa kusoma faili ya CSV ukitumia `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Ondoa safu wima mbili za kwanza zisizohitajika na uhifadhi data iliyobaki kama 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. Hifadhi lebo kama 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Anza utaratibu wa mafunzo

Tutatumia maktaba ya 'SVC', ambayo ina usahihi mzuri.

1. Leta maktaba zinazofaa kutoka Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Gawa data katika seti za mafunzo na majaribio huku ukihifadhi uwiano wa madarasa, kisha sawazisha seti ya mafunzo pekee:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Kutumia SMOTE kabla ya kugawa data kunaweza kusababisha kuvuja kwa taarifa na kuongeza alama za tathmini kupita kiasi. Acha seti ya majaribio bila kuibadilisha: inapaswa kuwa na mapishi asilia pekee, yenye mgawanyo wake wa kawaida wa madarasa.

1. Jenga modeli ya Uainishaji ya SVC kama ulivyofanya katika somo lililotangulia:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Sasa, jaribu modeli yako kwa kuita `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. Chapisha ripoti ya uainishaji ili kukagua ubora wa modeli:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Huu hapa ni mfano wa ripoti kuhusu mapishi asilia ya majaribio (matokeo yanaweza kutofautiana kulingana na matoleo ya maktaba):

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

### Badilisha modeli yako kuwa Onnx

Hakikisha unafanya ubadilishaji kwa kutumia nambari sahihi ya Tensor. Seti hii ya data ina viungo 380 vilivyoorodheshwa, kwa hivyo unahitaji kubainisha nambari hiyo katika `FloatTensorType`:

1. Badilisha kwa kutumia nambari ya Tensor ya 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Unda onx na uihifadhi kama faili ya **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Kumbuka, unaweza kupitisha [chaguo](https://onnx.ai/sklearn-onnx/parameterized.html) katika hati yako ya ubadilishaji. Katika hali hii, tulipitisha 'nocl' kuwa True na 'zipmap' kuwa False. Kwa kuwa hii ni modeli ya uainishaji, unaweza kuchagua kuondoa ZipMap inayozalisha orodha ya kamusi (si lazima). `nocl` inahusu taarifa za darasa kujumuishwa kwenye modeli. Punguza ukubwa wa modeli yako kwa kuweka `nocl` kuwa 'True'. 

Kuendesha daftari lote sasa kutajenga modeli ya Onnx na kuihifadhi katika folda hii.

## Tazama modeli yako

Modeli za Onnx hazionekani vizuri katika Visual Studio Code, lakini kuna programu nzuri sana isiyolipishwa ambayo watafiti wengi huitumia kuonyesha modeli ili kuhakikisha imejengwa ipasavyo. Pakua [Netron](https://github.com/lutzroeder/Netron) na ufungue faili yako ya model.onnx. Unaweza kuona modeli yako rahisi ikiwa imeonyeshwa, pamoja na ingizo zake 380 na kiainishaji:

![Mwonekano wa Netron](../../../../translated_images/sw/netron.a05f39410211915e.webp)

Netron ni zana yenye manufaa ya kutazama modeli zako.

Sasa uko tayari kutumia modeli hii nzuri katika programu ya wavuti. Hebu tujenge programu itakayokusaidia unapochunguza ndani ya jokofu lako na kujaribu kubaini ni mchanganyiko gani wa viungo vilivyosalia unaoweza kutumia kupika aina fulani ya vyakula, kulingana na matokeo ya modeli yako.

## Jenga programu ya wavuti ya mapendekezo

Unaweza kutumia modeli yako moja kwa moja katika programu ya wavuti. Muundo huu pia hukuruhusu kuiendesha kwenye kifaa chako na hata bila muunganisho wa intaneti ikihitajika. Anza kwa kuunda `index.html` faili katika folda ileile uliyohifadhi `model.onnx` faili yako.

1. Katika faili hii _index.html_, ongeza alama zifuatazo:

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

1. Sasa, ndani ya lebo za `body` ongeza alama kidogo ili kuonyesha orodha ya visanduku vya kuteua vinavyoonyesha baadhi ya viungo:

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

    Ona kwamba kila kisanduku cha kuteua kimepewa thamani. Hii inaonyesha faharasa ya kiungo katika seti ya data. Kwa mfano, katika orodha hii ya alfabeti, Apple iko kwenye safu wima ya tano, kwa hiyo thamani yake ni '4' kwa kuwa tunaanza kuhesabu kutoka 0. Unaweza kuangalia [lahajedwali la viungo](../../../../4-Classification/data/ingredient_indexes.csv) ili kujua faharasa ya kiungo fulani.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Kwanza, leta [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime hutumika kuwezesha uendeshaji wa modeli zako za Onnx katika majukwaa mbalimbali ya maunzi, huku ikijumuisha maboresho ya utendaji na API ya matumizi.

1. Mara Runtime inapokuwa tayari, unaweza kuiita:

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

Katika msimbo huu, mambo kadhaa yanafanyika:

1. Umeunda safu ya thamani 380 zinazowezekana (1 au 0) zitakazowekwa na kutumwa kwa modeli ili kufanya makisio, kutegemea kama kisanduku cha kiungo kimeteuliwa.
2. Umeunda safu ya visanduku vya kuteua na njia ya kubaini kama viliteuliwa katika `init` kitendaji kinachoitwa programu inapoanza. Kisanduku cha kuteua kinapoteuliwa, safu ya `ingredients` hubadilishwa ili kuonyesha kiungo kilichochaguliwa.
3. Umeunda `testCheckboxes` kitendaji kinachoangalia kama kisanduku chochote cha kuteua kimeteuliwa.
4. Unatumia `startInference` kitendaji kitufe kinapobonyezwa na, ikiwa kisanduku chochote cha kuteua kimeteuliwa, unaanza kufanya makisio.
5. Utaratibu wa kufanya makisio unajumuisha:
   1. Kuweka upakiaji wa modeli unaotekelezwa bila kusubiri
   2. Kuunda muundo wa Tensor wa kutuma kwa modeli
   3. Kuunda 'feeds' zinazoakisi `float_input` ingizo ulilounda ulipokuwa ukifundisha modeli yako (unaweza kutumia Netron kuthibitisha jina hilo)
   4. Kutuma 'feeds' hizi kwa modeli na kusubiri jibu

## Jaribu programu yako

Fungua kipindi cha terminal katika Visual Studio Code, kwenye folda ilipo faili yako ya index.html. Hakikisha kwamba una [http-server](https://www.npmjs.com/package/http-server) imesakinishwa kote kwenye mfumo, kisha andika `http-server` kwenye kidokezo cha amri. Ukurasa wa localhost unapaswa kufunguka na utaweza kuona programu yako ya wavuti. Angalia ni aina gani ya vyakula inayopendekezwa kulingana na viungo mbalimbali:

![Programu ya wavuti ya viungo](../../../../translated_images/sw/web-app.4c76450cabe20036.webp)

Hongera, umeunda programu ya wavuti ya 'mapendekezo' yenye sehemu chache. Tumia muda kuipanua mifumo hii!
## 🚀Changamoto

Programu yako ya wavuti ni ya msingi sana, kwa hiyo endelea kuipanua kwa kutumia viungo na faharasa zake kutoka kwenye [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Ni michanganyiko gani ya ladha inayofaa kuunda chakula cha kitaifa fulani?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Mapitio na kujisomea

Ingawa somo hili limegusia tu manufaa ya kuunda mfumo wa mapendekezo ya viungo vya chakula, eneo hili la matumizi ya ML lina mifano mingi sana. Soma zaidi kuhusu jinsi mifumo hii inavyojengwa:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Kazi ya nyumbani 

[Jenga mfumo mpya wa mapendekezo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->