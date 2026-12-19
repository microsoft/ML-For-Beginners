# వంటకాల సిఫార్సు వెబ్ యాప్‌ను రూపొందించండి

ఈ పాఠంలో, మీరు మునుపటి పాఠాల్లో నేర్చుకున్న కొన్ని పద్ధతులను, ఈ సిరీస్ అంతటా ఉపయోగించిన రుచికరమైన వంటకాల డేటాసెట్‌ను ఉపయోగించి వర్గీకరణ మోడల్‌ను రూపొందిస్తారు. అదనంగా, సేవ్ చేసిన మోడల్‌ను ఉపయోగించడానికి Onnx వెబ్ రన్‌టైమ్‌ను ఉపయోగించి ఒక చిన్న వెబ్ యాప్‌ను రూపొందిస్తారు.

మెషిన్ లెర్నింగ్‌ను ఆచరణలో అత్యంత ఉపయోగకరంగా వినియోగించే మార్గాల్లో సిఫార్సు వ్యవస్థలను రూపొందించడం ఒకటి; ఆ దిశగా మీరు ఈరోజే మొదటి అడుగు వేయవచ్చు!

[![ఈ వెబ్ యాప్‌ను పరిచయం చేస్తున్నాం](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 వీడియోను చూడటానికి పై చిత్రంపై క్లిక్ చేయండి: వర్గీకరించిన వంటకాల డేటాను ఉపయోగించి Jen Looper వెబ్ యాప్‌ను రూపొందిస్తున్నారు

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ఈ పాఠంలో మీరు నేర్చుకునేవి:

- మోడల్‌ను రూపొందించి, దాన్ని Onnx మోడల్‌గా సేవ్ చేయడం
- మోడల్‌ను పరిశీలించడానికి Netronను ఉపయోగించడం
- అంచనా కోసం మీ మోడల్‌ను వెబ్ యాప్‌లో ఉపయోగించడం

## మీ మోడల్‌ను రూపొందించండి

మీ వ్యాపార వ్యవస్థల కోసం ఈ సాంకేతికతలను ఉపయోగించుకోవడంలో అప్లైడ్ ML వ్యవస్థలను రూపొందించడం ఒక ముఖ్యమైన భాగం. మీరు మీ వెబ్ అప్లికేషన్‌లలో మోడళ్లను ఉపయోగించవచ్చు (అవసరమైతే వాటిని ఆఫ్‌లైన్ సందర్భంలో కూడా ఉపయోగించవచ్చు) Onnxను ఉపయోగించడం ద్వారా.

ఒక [మునుపటి పాఠంలో](../../3-Web-App/1-Web-App/README.md), మీరు UFO దర్శనాల గురించి ఒక రిగ్రెషన్ మోడల్‌ను రూపొందించి, దాన్ని "పికిల్" చేసి, Flask యాప్‌లో ఉపయోగించారు. ఈ ఆర్కిటెక్చర్ గురించి తెలుసుకోవడం చాలా ఉపయోగకరమైనప్పటికీ, ఇది పూర్తి-స్టాక్ Python యాప్; మీ అవసరాల్లో JavaScript అప్లికేషన్‌ను ఉపయోగించడం కూడా ఉండవచ్చు. 

ఈ పాఠంలో, అంచనాల కోసం ప్రాథమిక JavaScript ఆధారిత వ్యవస్థను రూపొందించవచ్చు. అయితే ముందుగా, మీరు ఒక మోడల్‌కు శిక్షణనిచ్చి, Onnxతో ఉపయోగించేందుకు దాన్ని మార్చాలి.

## అభ్యాసం - వర్గీకరణ మోడల్‌కు శిక్షణ ఇవ్వండి

ముందుగా, మనం ఉపయోగించిన శుభ్రపరిచిన వంటకాల డేటాసెట్‌తో వర్గీకరణ మోడల్‌కు శిక్షణ ఇవ్వండి. 

1. ఉపయోగకరమైన లైబ్రరీలను దిగుమతి చేసుకోవడంతో ప్రారంభించండి:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    మీ Scikit-learn మోడల్‌ను Onnx ఫార్మాట్‌లోకి మార్చడంలో సహాయపడటానికి '[skl2onnx](https://onnx.ai/sklearn-onnx/)' అవసరం.

1. తర్వాత, మునుపటి పాఠాల్లో చేసినట్లుగానే, ఒక CSV ఫైల్‌ను చదవడం ద్వారా మీ డేటాతో పని చేయండి `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. అవసరం లేని మొదటి రెండు కాలమ్‌లను తీసివేసి, మిగిలిన డేటాను 'X'గా సేవ్ చేయండి:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. లేబుళ్లను 'y'గా సేవ్ చేయండి:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### శిక్షణ ప్రక్రియను ప్రారంభించండి

మంచి ఖచ్చితత్వం కలిగిన 'SVC' లైబ్రరీని ఉపయోగిస్తాం.

1. Scikit-learn నుంచి తగిన లైబ్రరీలను దిగుమతి చేసుకోండి:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. తరగతుల నిష్పత్తులను అలాగే ఉంచుతూ శిక్షణ, పరీక్ష సెట్‌లుగా విడగొట్టి, శిక్షణ సెట్‌ను మాత్రమే సమతుల్యం చేయండి:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    విడగొట్టడానికి ముందు SMOTEను వర్తింపజేస్తే సమాచారం లీక్ అయి, మూల్యాంకన స్కోర్లు పెరిగినట్లు కనిపించవచ్చు. పరీక్ష సెట్‌ను మార్చకుండా ఉంచండి: అందులో సహజ తరగతి పంపిణీతో కూడిన అసలు వంటకాలే ఉండాలి.

1. మునుపటి పాఠంలో చేసినట్లుగా SVC వర్గీకరణ మోడల్‌ను రూపొందించండి:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ఇప్పుడు, మీ మోడల్‌ను పరీక్షించడానికి `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. మోడల్ నాణ్యతను పరిశీలించేందుకు వర్గీకరణ నివేదికను ముద్రించండి:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    అసలు పరీక్ష వంటకాలపై వచ్చిన నివేదికకు ఇది ఒక ఉదాహరణ (లైబ్రరీ సంచికలను బట్టి ఫలితాలు మారవచ్చు):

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

### మీ మోడల్‌ను Onnxకు మార్చండి

సరైన Tensor సంఖ్యతో మార్పిడి చేయాలని నిర్ధారించుకోండి. ఈ డేటాసెట్‌లో 380 పదార్థాలు జాబితా చేయబడ్డాయి, కాబట్టి ఆ సంఖ్యను `FloatTensorType`:

1. 380 Tensor సంఖ్యతో మార్చండి.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onxను సృష్టించి, ఫైల్‌గా నిల్వ చేయండి **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > మీరు మార్పిడి స్క్రిప్ట్‌లో [ఎంపికలను](https://onnx.ai/sklearn-onnx/parameterized.html) పంపవచ్చు. ఈ సందర్భంలో, 'nocl'ను Trueగా, 'zipmap'ను Falseగా పంపించాం. ఇది వర్గీకరణ మోడల్ కాబట్టి, నిఘంటువుల జాబితాను రూపొందించే ZipMapను తీసివేసే ఎంపిక మీకు ఉంది (అవసరం లేదు). `nocl` మోడల్‌లో తరగతి సమాచారం చేర్చబడుతుందని సూచిస్తుంది. దీన్ని `nocl` 'True'గా సెట్ చేయడం ద్వారా మీ మోడల్ పరిమాణాన్ని తగ్గించండి. 

ఇప్పుడు మొత్తం నోట్‌బుక్‌ను రన్ చేస్తే Onnx మోడల్ రూపొందించి, ఈ ఫోల్డర్‌లో సేవ్ అవుతుంది.

## మీ మోడల్‌ను వీక్షించండి

Onnx మోడళ్లను Visual Studio Codeలో సులభంగా చూడలేం. అయితే మోడల్ సరిగ్గా రూపొందిందని నిర్ధారించుకోవడానికి దాన్ని దృశ్యరూపంలో చూసేందుకు చాలా మంది పరిశోధకులు ఉపయోగించే మంచి ఉచిత సాఫ్ట్‌వేర్ ఉంది. డౌన్‌లోడ్ చేయండి [Netron](https://github.com/lutzroeder/Netron) ఆపై మీ model.onnx ఫైల్‌ను తెరవండి. మీ సరళమైన మోడల్‌ను దృశ్యరూపంలో, దాని 380 ఇన్‌పుట్‌లు మరియు వర్గీకరణతో చూడవచ్చు:

![Netron దృశ్యం](../../../../translated_images/te/netron.a05f39410211915e.webp)

మీ మోడళ్లను వీక్షించడానికి Netron ఉపయోగకరమైన సాధనం.

ఇప్పుడు ఈ చక్కని మోడల్‌ను వెబ్ యాప్‌లో ఉపయోగించడానికి మీరు సిద్ధంగా ఉన్నారు. మీ రిఫ్రిజిరేటర్‌లో ఉన్న మిగిలిపోయిన పదార్థాల్లో ఏ కలయికతో ఒక నిర్దిష్ట వంటకాన్ని తయారు చేయవచ్చో తెలుసుకోవాలనుకున్నప్పుడు ఉపయోగపడే యాప్‌ను రూపొందిద్దాం; ఏ వంటకమో మీ మోడల్ నిర్ణయిస్తుంది.

## సిఫార్సు వెబ్ అప్లికేషన్‌ను రూపొందించండి

మీ మోడల్‌ను నేరుగా వెబ్ యాప్‌లో ఉపయోగించవచ్చు. ఈ ఆర్కిటెక్చర్ దాన్ని స్థానికంగా, అవసరమైతే ఆఫ్‌లైన్‌లో కూడా అమలు చేయడానికి వీలు కల్పిస్తుంది. మీరు సేవ్ చేసిన `index.html` ఫైల్ ఉన్న అదే ఫోల్డర్‌లో ఒక `model.onnx` ఫైల్‌ను సృష్టించడంతో ప్రారంభించండి.

1. ఈ ఫైల్‌లో _index.html_, కింది మార్కప్‌ను జోడించండి:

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

1. ఇప్పుడు, `body` ట్యాగ్‌లలో కొన్ని పదార్థాలను చూపించే చెక్‌బాక్స్‌ల జాబితా కోసం కొంత మార్కప్‌ను జోడించండి:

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

    ప్రతి చెక్‌బాక్స్‌కు ఒక విలువ ఇవ్వబడిందని గమనించండి. డేటాసెట్ ప్రకారం ఆ పదార్థం ఉన్న సూచికను ఇది సూచిస్తుంది. ఉదాహరణకు, ఈ అక్షర క్రమ జాబితాలో Apple ఐదవ కాలమ్‌లో ఉంటుంది; మనం 0 నుంచి లెక్కించడం ప్రారంభిస్తాం కాబట్టి దాని విలువ '4'. ఒక పదార్థం యొక్క సూచికను తెలుసుకోవడానికి మీరు [పదార్థాల స్ప్రెడ్‌షీట్‌ను](../../../../4-Classification/data/ingredient_indexes.csv) సంప్రదించవచ్చు.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ముందుగా, దిగుమతి చేసుకోండి [Onnx Runtimeను](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > మీ Onnx మోడళ్లను అనేక హార్డ్‌వేర్ ప్లాట్‌ఫారమ్‌లలో అమలు చేయడానికి, ఆప్టిమైజేషన్‌లు మరియు ఉపయోగించగల APIతో సహా, Onnx Runtime ఉపయోగపడుతుంది.

1. Runtime సిద్ధమైన తర్వాత, దాన్ని ఇలా పిలవవచ్చు:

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

ఈ కోడ్‌లో అనేక పనులు జరుగుతున్నాయి:

1. మీరు 380 సాధ్యమైన విలువలతో ఒక అర్రేను సృష్టించారు (1 లేదా 0) ఒక పదార్థం చెక్‌బాక్స్ ఎంచుకోబడిందా లేదా అనే దాని ఆధారంగా, అంచనా కోసం మోడల్‌కు పంపేలా సెట్ చేయాలి.
2. మీరు చెక్‌బాక్స్‌ల అర్రేను, అవి ఎంచుకోబడ్డాయో లేదో తెలుసుకునే మార్గాన్ని సృష్టించారు. అప్లికేషన్ ప్రారంభమైనప్పుడు పిలిచే ఒక `init` ఫంక్షన్‌లో, చెక్‌బాక్స్ ఎంచుకోబడితే `ingredients` ఎంచుకున్న పదార్థాన్ని ప్రతిబింబించేలా అర్రే మార్చబడుతుంది.
3. మీరు ఒక `testCheckboxes` ఫంక్షన్‌ను సృష్టించారు; అది ఏదైనా చెక్‌బాక్స్ ఎంచుకోబడిందో లేదో తనిఖీ చేస్తుంది.
4. మీరు `startInference` ఫంక్షన్‌ను బటన్ నొక్కినప్పుడు ఉపయోగిస్తారు; ఏదైనా చెక్‌బాక్స్ ఎంచుకోబడితే, అంచనా ప్రక్రియను ప్రారంభిస్తారు.
5. అంచనా ప్రక్రియలో ఇవి ఉంటాయి:
   1. మోడల్‌ను అసింక్రోనస్‌గా లోడ్ చేయడం
   2. మోడల్‌కు పంపేందుకు Tensor నిర్మాణాన్ని సృష్టించడం
   3. మీ మోడల్‌కు శిక్షణ ఇచ్చినప్పుడు సృష్టించిన `float_input` ఇన్‌పుట్‌ను ప్రతిబింబించే 'feeds'ను సృష్టించడం (ఆ పేరును ధృవీకరించడానికి Netronను ఉపయోగించవచ్చు)
   4. ఈ 'feeds'ను మోడల్‌కు పంపి, ప్రతిస్పందన కోసం వేచి ఉండటం

## మీ అప్లికేషన్‌ను పరీక్షించండి

మీ index.html ఫైల్ ఉన్న ఫోల్డర్‌లో Visual Studio Codeలో టెర్మినల్ సెషన్‌ను తెరవండి. మీకు [http-server](https://www.npmjs.com/package/http-server) గ్లోబల్‌గా ఇన్‌స్టాల్ అయిందని నిర్ధారించుకుని, ప్రాంప్ట్ వద్ద `http-server` అని టైప్ చేయండి. localhost తెరుచుకుంటుంది; అప్పుడు మీ వెబ్ యాప్‌ను చూడవచ్చు. వివిధ పదార్థాల ఆధారంగా ఏ వంటకాన్ని సిఫార్సు చేస్తున్నదో పరిశీలించండి:

![పదార్థాల వెబ్ యాప్](../../../../translated_images/te/web-app.4c76450cabe20036.webp)

అభినందనలు, మీరు కొన్ని ఫీల్డ్‌లతో కూడిన 'సిఫార్సు' వెబ్ యాప్‌ను రూపొందించారు. ఈ వ్యవస్థను మరింత అభివృద్ధి చేయడానికి కొంత సమయం కేటాయించండి!
## 🚀సవాలు

మీ వెబ్ యాప్ చాలా ప్రాథమికంగా ఉంది; కాబట్టి [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) డేటాలోని పదార్థాలు, వాటి సూచికలను ఉపయోగించి దాన్ని మరింత అభివృద్ధి చేయండి. ఒక నిర్దిష్ట జాతీయ వంటకాన్ని రూపొందించడానికి ఏ రుచుల కలయికలు సరిపోతాయి?

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## పునఃసమీక్ష మరియు స్వయంఅధ్యయనం

ఈ పాఠంలో ఆహార పదార్థాల కోసం సిఫార్సు వ్యవస్థను రూపొందించడంలోని ఉపయోగాన్ని మాత్రమే స్పృశించాం; అయితే ML అప్లికేషన్‌లలో ఈ రంగం చాలా ఉదాహరణలతో సమృద్ధిగా ఉంది. ఈ వ్యవస్థలను ఎలా రూపొందిస్తారనే దాని గురించి మరింత చదవండి:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## అసైన్‌మెంట్ 

[కొత్త సిఫార్సు వ్యవస్థను రూపొందించండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->