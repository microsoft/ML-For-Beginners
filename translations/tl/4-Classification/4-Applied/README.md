# Gumawa ng Web App na Tagapagrekomenda ng Lutuin

Sa araling ito, bubuo ka ng modelo ng klasipikasyon gamit ang ilan sa mga pamamaraang natutuhan mo sa mga nakaraang aralin at ang masasarap na pagkaing dataset na ginamit sa buong seryeng ito. Bukod dito, gagawa ka ng maliit na web app na gagamit ng naka-save na modelo, gamit ang web runtime ng Onnx.

Isa sa mga pinakakapaki-pakinabang na praktikal na gamit ng machine learning ay ang pagbuo ng mga sistema ng rekomendasyon, at maaari mong gawin ngayon ang unang hakbang tungo rito!

[![Ipinapakilala ang web app na ito](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 I-click ang larawan sa itaas para sa video: Gumagawa si Jen Looper ng web app gamit ang data ng mga naklasipikang lutuin

## [Pagsusulit bago ang leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/25)

Sa araling ito, matututuhan mo:

- Paano bumuo ng modelo at i-save ito bilang modelong Onnx
- Paano gamitin ang Netron para suriin ang modelo
- Paano gamitin ang iyong modelo sa isang web app para sa inference

## Buuin ang iyong modelo

Mahalagang bahagi ng paggamit ng mga teknolohiyang ito sa mga sistema ng negosyo ang pagbuo ng mga inilapat na ML system. Maaari kang gumamit ng mga modelo sa loob ng iyong mga web application (at sa gayon ay gamitin ang mga ito nang offline kung kinakailangan) sa pamamagitan ng paggamit ng Onnx.

Sa isang [nakaraang aralin](../../3-Web-App/1-Web-App/README.md), bumuo ka ng Regression model tungkol sa mga nakitang UFO, "pickle" mo ito, at ginamit sa isang Flask app. Napakakapaki-pakinabang malaman ang arkitekturang ito, ngunit isa itong full-stack na Python app, at maaaring bahagi ng iyong mga kinakailangan ang paggamit ng JavaScript application. 

Sa araling ito, maaari kang bumuo ng isang payak na sistemang nakabatay sa JavaScript para sa inference. Gayunman, kailangan mo munang magsanay ng modelo at i-convert ito para magamit sa Onnx.

## Ehersisyo - magsanay ng modelo ng klasipikasyon

Una, magsanay ng modelo ng klasipikasyon gamit ang nilinis na dataset ng mga lutuin na ginamit natin. 

1. Magsimula sa pag-import ng mga kapaki-pakinabang na library:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    Kailangan mo ang '[skl2onnx](https://onnx.ai/sklearn-onnx/)' para makatulong sa pag-convert ng iyong Scikit-learn model sa format na Onnx.

1. Pagkatapos, gamitin ang iyong data sa paraang ginawa mo sa mga nakaraang aralin, sa pamamagitan ng pagbasa ng CSV file gamit ang `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. Alisin ang unang dalawang hindi kinakailangang column at i-save ang natitirang data bilang 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. I-save ang mga label bilang 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### Simulan ang proseso ng pagsasanay

Gagamitin natin ang library na 'SVC', na may mahusay na accuracy.

1. I-import ang mga naaangkop na library mula sa Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. Paghiwalayin ang mga training at test set habang pinananatili ang mga proporsyon ng klase, pagkatapos ay balansehin lamang ang training set:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    Maaaring magdulot ng pagtagas ng impormasyon at magpalaki sa mga score ng pagsusuri ang paggamit ng SMOTE bago maghati. Huwag baguhin ang test set: dapat itong maglaman lamang ng mga orihinal na recipe na may likas na distribusyon ng mga klase.

1. Bumuo ng SVC Classification model gaya ng ginawa mo sa nakaraang aralin:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. Ngayon, subukan ang iyong modelo sa pamamagitan ng pagtawag sa `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. I-print ang ulat ng klasipikasyon para tingnan ang kalidad ng modelo:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    Narito ang isang halimbawa ng ulat para sa orihinal na mga recipe sa test set (maaaring mag-iba ang mga resulta depende sa mga bersiyon ng library):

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

### I-convert ang iyong modelo sa Onnx

Tiyaking ginagamit mo ang tamang bilang ng Tensor sa pag-convert. May nakalistang 380 sangkap sa dataset na ito, kaya kailangan mong ilagay ang bilang na iyon sa `FloatTensorType`:

1. Mag-convert gamit ang bilang na 380 para sa tensor.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. Gumawa ng onx at i-save ito bilang file **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > Pakitandaan, maaari kang magpasa ng [mga opsyon](https://onnx.ai/sklearn-onnx/parameterized.html) sa iyong conversion script. Sa kasong ito, ipinasa natin ang 'nocl' bilang True at ang 'zipmap' bilang False. Dahil modelo ito ng klasipikasyon, maaari mong alisin ang ZipMap na lumilikha ng listahan ng mga diksyunaryo (hindi kailangan). `nocl` tumutukoy sa pagsasama ng impormasyon ng klase sa modelo. Bawasan ang laki ng iyong modelo sa pamamagitan ng pagtatakda ng `nocl` sa 'True'. 

Kapag pinatakbo ang buong notebook, bubuuin nito ang isang Onnx model at ise-save ito sa folder na ito.

## Tingnan ang iyong modelo

Hindi gaanong nakikita ang mga Onnx model sa Visual Studio Code, pero may napakahusay at libreng software na ginagamit ng maraming mananaliksik para makita ang modelo at matiyak na tama ang pagkakabuo rito. I-download ang [Netron](https://github.com/lutzroeder/Netron) at buksan ang iyong model.onnx file. Makikita mo ang biswalisasyon ng payak mong modelo, kasama ang 380 input nito at ang classifier:

![Biswalisasyon sa Netron](../../../../translated_images/tl/netron.a05f39410211915e.webp)

Kapaki-pakinabang na tool ang Netron para tingnan ang iyong mga modelo.

Handa ka na ngayong gamitin ang maayos na modelong ito sa isang web app. Gumawa tayo ng app na magagamit mo kapag tiningnan mo ang laman ng iyong refrigerator at sinubukan mong alamin kung aling kombinasyon ng mga natirang sangkap ang maaari mong gamitin para magluto ng isang partikular na lutuin, ayon sa pagtukoy ng iyong modelo.

## Bumuo ng web application na tagapagrekomenda

Maaari mong gamitin ang iyong modelo nang direkta sa isang web app. Pinahihintulutan ka rin ng arkitekturang ito na patakbuhin ito nang lokal at maging offline kung kinakailangan. Magsimula sa paggawa ng `index.html` file sa parehong folder kung saan mo inimbak ang iyong `model.onnx` file.

1. Sa file na ito _index.html_, idagdag ang sumusunod na markup:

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

1. Ngayon, habang nasa loob ng mga `body` tag, magdagdag ng kaunting markup para magpakita ng listahan ng mga checkbox na kumakatawan sa ilang sangkap:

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

    Pansinin na may value ang bawat checkbox. Ipinapakita nito ang index kung saan matatagpuan ang sangkap ayon sa dataset. Halimbawa, nasa ikalimang column ang Apple sa alpabetikong listahang ito, kaya '4' ang value nito dahil nagsisimula tayong magbilang sa 0. Maaari mong tingnan ang [spreadsheet ng mga sangkap](../../../../4-Classification/data/ingredient_indexes.csv) para malaman ang index ng isang partikular na sangkap.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. Una, i-import ang [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Ginagamit ang Onnx Runtime para patakbuhin ang iyong mga Onnx model sa iba't ibang hardware platform, kasama ang mga optimization at API na magagamit.

1. Kapag nailagay na ang Runtime, maaari mo na itong tawagin:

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

May ilang nangyayari sa code na ito:

1. Gumawa ka ng array na may 380 posibleng value (1 o 0) na itatakda at ipapadala sa modelo para sa inference, depende kung may check ang checkbox ng isang sangkap.
2. Gumawa ka ng array ng mga checkbox at paraan para malaman kung nilagyan ng check ang mga ito sa isang `init` function na tinatawag sa pagsisimula ng application. Kapag nilagyan ng check ang isang checkbox, binabago ang `ingredients` array para ipakita ang piniling sangkap.
3. Gumawa ka ng `testCheckboxes` function na tumitingin kung may checkbox na nilagyan ng check.
4. Ginagamit mo ang `startInference` function kapag pinindot ang button, at kung may checkbox na nilagyan ng check, sisimulan mo ang inference.
5. Kasama sa proseso ng inference ang:
   1. Pagse-set up ng asynchronous na pag-load ng modelo
   2. Paglikha ng istrukturang Tensor na ipapadala sa modelo
   3. Paglikha ng mga 'feed' na kumakatawan sa `float_input` input na ginawa mo noong sinanay mo ang iyong modelo (maaari mong gamitin ang Netron para tiyakin ang pangalang iyon)
   4. Pagpapadala ng mga 'feed' na ito sa modelo at paghihintay ng tugon

## Subukan ang iyong application

Magbukas ng terminal session sa Visual Studio Code sa folder kung saan naroon ang iyong index.html file. Tiyaking naka-install sa buong system ang [http-server](https://www.npmjs.com/package/http-server) at i-type ang `http-server` sa prompt. Dapat bumukas ang localhost at makita mo ang iyong web app. Tingnan kung anong lutuin ang inirerekomenda batay sa iba't ibang sangkap:

![web app ng mga sangkap](../../../../translated_images/tl/web-app.4c76450cabe20036.webp)

Binabati kita, nakagawa ka na ng web app na 'tagapagrekomenda' na may ilang field. Maglaan ng panahon para palawakin pa ang sistemang ito!
## 🚀Hamon

Napakapayak ng iyong web app, kaya ipagpatuloy ang pagpapalawak dito gamit ang mga sangkap at ang mga index ng mga ito mula sa [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) data. Anong mga kombinasyon ng lasa ang angkop para makagawa ng isang partikular na pambansang putahe?

## [Pagsusulit pagkatapos ng leksiyon](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## Pagbabalik-aral at Sariling Pag-aaral

Bahagya lamang natalakay sa araling ito ang pakinabang ng paglikha ng sistema ng rekomendasyon para sa mga sangkap ng pagkain, ngunit napakaraming halimbawa sa larangang ito ng mga ML application. Magbasa pa tungkol sa kung paano binubuo ang mga sistemang ito:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## Takdang-aralin 

[Bumuo ng bagong tagapagrekomenda](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->