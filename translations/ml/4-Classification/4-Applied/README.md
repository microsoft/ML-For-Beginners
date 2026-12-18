# ഒരു പാചകവിഭവ ശുപാർശ വെബ് ആപ്പ് നിർമ്മിക്കുക

ഈ പാഠത്തിൽ, മുൻപത്തെ പാഠങ്ങളിൽ നിങ്ങൾ പഠിച്ച ചില സാങ്കേതികവിദ്യകളും ഈ പരമ്പരയിലുടനീളം ഉപയോഗിച്ച രുചികരമായ പാചകവിഭവങ്ങളുടെ ഡാറ്റാസെറ്റും ഉപയോഗിച്ച് ഒരു വർഗ്ഗീകരണ മോഡൽ നിർമ്മിക്കും. കൂടാതെ, സംരക്ഷിച്ച മോഡൽ ഉപയോഗിക്കുന്നതിനായി Onnx-ന്റെ വെബ് റൺടൈം പ്രയോജനപ്പെടുത്തി ഒരു ചെറിയ വെബ് ആപ്പും നിർമ്മിക്കും.

മെഷീൻ ലേണിങ്ങിന്റെ ഏറ്റവും പ്രയോജനകരമായ പ്രായോഗിക ഉപയോഗങ്ങളിലൊന്ന് ശുപാർശാ സംവിധാനങ്ങൾ നിർമ്മിക്കുന്നതാണ്; അതിലേക്കുള്ള ആദ്യ ചുവടുവെപ്പ് നിങ്ങൾക്ക് ഇന്ന് തന്നെ നടത്താം!

[![ഈ വെബ് ആപ്പിന്റെ അവതരണം](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 വീഡിയോ കാണാൻ മുകളിലെ ചിത്രത്തിൽ ക്ലിക്ക് ചെയ്യുക: Jen Looper വർഗ്ഗീകരിച്ച പാചകവിഭവ ഡാറ്റ ഉപയോഗിച്ച് ഒരു വെബ് ആപ്പ് നിർമ്മിക്കുന്നു

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ഈ പാഠത്തിൽ നിങ്ങൾ പഠിക്കുന്നത്:

- ഒരു മോഡൽ നിർമ്മിച്ച് Onnx മോഡലായി സംരക്ഷിക്കുന്നത് എങ്ങനെ
- മോഡൽ പരിശോധിക്കാൻ Netron ഉപയോഗിക്കുന്നത് എങ്ങനെ
- അനുമാനത്തിനായി നിങ്ങളുടെ മോഡൽ ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കുന്നത് എങ്ങനെ

## നിങ്ങളുടെ മോഡൽ നിർമ്മിക്കുക

നിങ്ങളുടെ ബിസിനസ് സംവിധാനങ്ങൾക്കായി ഈ സാങ്കേതികവിദ്യകൾ പ്രയോജനപ്പെടുത്തുന്നതിൽ പ്രായോഗിക ML സംവിധാനങ്ങൾ നിർമ്മിക്കുന്നത് ഒരു പ്രധാന ഭാഗമാണ്. നിങ്ങളുടെ വെബ് ആപ്ലിക്കേഷനുകളിൽ മോഡലുകൾ ഉപയോഗിക്കാം (അതുവഴി ആവശ്യമെങ്കിൽ ഓഫ്‌ലൈൻ സാഹചര്യത്തിലും അവ ഉപയോഗിക്കാം) Onnx ഉപയോഗിച്ച്.

ഒരു [മുൻപത്തെ പാഠത്തിൽ](../../3-Web-App/1-Web-App/README.md), നിങ്ങൾ UFO കാഴ്ചകളെക്കുറിച്ചുള്ള ഒരു Regression മോഡൽ നിർമ്മിച്ച്, അത് "pickled" ചെയ്ത്, ഒരു Flask ആപ്പിൽ ഉപയോഗിച്ചു. ഈ ആർക്കിടെക്ചർ അറിയുന്നത് വളരെ പ്രയോജനകരമാണെങ്കിലും, ഇത് പൂർണ്ണമായ ഒരു Python സ്റ്റാക്ക് ആപ്പാണ്; നിങ്ങളുടെ ആവശ്യങ്ങളിൽ JavaScript ആപ്ലിക്കേഷൻ ഉപയോഗിക്കേണ്ടതും ഉൾപ്പെട്ടേക്കാം. 

ഈ പാഠത്തിൽ, അനുമാനത്തിനായി അടിസ്ഥാന JavaScript അധിഷ്ഠിത സംവിധാനം നിർമ്മിക്കാം. എന്നാൽ ആദ്യം, ഒരു മോഡൽ പരിശീലിപ്പിച്ച് Onnx-ൽ ഉപയോഗിക്കാൻ കഴിയുന്ന രൂപത്തിലേക്ക് മാറ്റണം.

## പരിശീലനം - വർഗ്ഗീകരണ മോഡൽ

ആദ്യം, നാം ഉപയോഗിച്ച വൃത്തിയാക്കിയ പാചകവിഭവ ഡാറ്റാസെറ്റ് ഉപയോഗിച്ച് ഒരു വർഗ്ഗീകരണ മോഡൽ പരിശീലിപ്പിക്കുക. 

1. ഉപയോഗപ്രദമായ ലൈബ്രറികൾ ഇമ്പോർട്ട് ചെയ്തുകൊണ്ട് ആരംഭിക്കുക:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    നിങ്ങളുടെ Scikit-learn മോഡലിനെ Onnx ഫോർമാറ്റിലേക്ക് മാറ്റാൻ സഹായിക്കാൻ '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ആവശ്യമാണ്.

1. തുടർന്ന്, മുൻപത്തെ പാഠങ്ങളിലേതുപോലെ, ഒരു CSV ഫയൽ വായിച്ച് നിങ്ങളുടെ ഡാറ്റ ഉപയോഗിച്ച് പ്രവർത്തിക്കുക: `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. ആദ്യത്തെ ആവശ്യകതയില്ലാത്ത രണ്ട് നിരകൾ നീക്കം ചെയ്ത് ശേഷിക്കുന്ന ഡാറ്റയെ 'X' ആയി സംരക്ഷിക്കുക:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. ലേബലുകളെ 'y' ആയി സംരക്ഷിക്കുക:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### പരിശീലന നടപടിക്രമം ആരംഭിക്കുക

നല്ല കൃത്യതയുള്ള 'SVC' ലൈബ്രറിയാണ് നമ്മൾ ഉപയോഗിക്കുക.

1. Scikit-learn-ൽ നിന്ന് അനുയോജ്യമായ ലൈബ്രറികൾ ഇമ്പോർട്ട് ചെയ്യുക:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. ക്ലാസ് അനുപാതങ്ങൾ നിലനിർത്തിക്കൊണ്ട് പരിശീലനത്തിനും പരിശോധനയ്ക്കുമുള്ള സെറ്റുകൾ വേർതിരിക്കുക; തുടർന്ന് പരിശീലന സെറ്റ് മാത്രം സന്തുലിതമാക്കുക:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    വിഭജിക്കുന്നതിന് മുമ്പ് SMOTE പ്രയോഗിക്കുന്നത് വിവരചോർച്ചയ്ക്കും മൂല്യനിർണയ സ്കോറുകൾ കൃത്രിമമായി ഉയരുന്നതിനും ഇടയാക്കും. പരിശോധനാ സെറ്റ് മാറ്റമില്ലാതെ വയ്ക്കുക: അതിൽ സ്വാഭാവിക ക്ലാസ് വിതരണമുള്ള യഥാർത്ഥ പാചകവിധികൾ മാത്രം ഉണ്ടായിരിക്കണം.

1. മുൻപത്തെ പാഠത്തിൽ ചെയ്തതുപോലെ ഒരു SVC വർഗ്ഗീകരണ മോഡൽ നിർമ്മിക്കുക:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ഇപ്പോൾ, നിങ്ങളുടെ മോഡൽ പരീക്ഷിച്ച് `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. മോഡലിന്റെ ഗുണനിലവാരം പരിശോധിക്കാൻ ഒരു വർഗ്ഗീകരണ റിപ്പോർട്ട് പ്രിന്റ് ചെയ്യുക:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    യഥാർത്ഥ പരിശോധനാ പാചകവിധികളിൽ നിന്നുള്ള ഒരു ഉദാഹരണ റിപ്പോർട്ട് ഇതാ (ലൈബ്രറി പതിപ്പുകൾ അനുസരിച്ച് ഫലങ്ങളിൽ വ്യത്യാസമുണ്ടാകാം):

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

### നിങ്ങളുടെ മോഡലിനെ Onnx-ലേക്ക് മാറ്റുക

ശരിയായ Tensor സംഖ്യ ഉപയോഗിച്ചാണ് പരിവർത്തനം ചെയ്യുന്നതെന്ന് ഉറപ്പാക്കുക. ഈ ഡാറ്റാസെറ്റിൽ 380 ചേരുവകൾ പട്ടികപ്പെടുത്തിയിട്ടുണ്ട്; അതിനാൽ ആ സംഖ്യ രേഖപ്പെടുത്തണം `FloatTensorType`:

1. 380 എന്ന Tensor സംഖ്യ ഉപയോഗിച്ച് പരിവർത്തനം ചെയ്യുക.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx സൃഷ്ടിച്ച് ഒരു ഫയലായി സംരക്ഷിക്കുക **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ഇവ പാസാക്കാനാകുമെന്ന് ശ്രദ്ധിക്കുക: [options](https://onnx.ai/sklearn-onnx/parameterized.html) നിങ്ങളുടെ പരിവർത്തന സ്ക്രിപ്റ്റിൽ. ഈ സാഹചര്യത്തിൽ, 'nocl' True ആയും 'zipmap' False ആയും നൽകി. ഇതൊരു വർഗ്ഗീകരണ മോഡലായതിനാൽ, നിഘണ്ടുക്കളുടെ ഒരു പട്ടിക സൃഷ്ടിക്കുന്ന ZipMap നീക്കം ചെയ്യാനുള്ള ഓപ്ഷൻ നിങ്ങൾക്കുണ്ട് (ആവശ്യമില്ല). `nocl` ക്ലാസ് വിവരങ്ങൾ മോഡലിൽ ഉൾപ്പെടുത്തിയിട്ടുണ്ടെന്നാണ് സൂചിപ്പിക്കുന്നത്. ഇത് സജ്ജമാക്കി നിങ്ങളുടെ മോഡലിന്റെ വലുപ്പം കുറയ്ക്കുക `nocl` 'True' ആയി. 

ഇപ്പോൾ മുഴുവൻ നോട്ട്ബുക്കും പ്രവർത്തിപ്പിച്ചാൽ Onnx മോഡൽ നിർമ്മിച്ച് ഈ ഫോൾഡറിൽ സംരക്ഷിക്കും.

## നിങ്ങളുടെ മോഡൽ കാണുക

Onnx മോഡലുകൾ Visual Studio Code-ൽ വ്യക്തമായി കാണാൻ കഴിയില്ല; എന്നാൽ മോഡൽ ശരിയായി നിർമ്മിച്ചിട്ടുണ്ടെന്ന് ഉറപ്പാക്കാൻ പല ഗവേഷകരും ഉപയോഗിക്കുന്ന മികച്ച സൗജന്യ സോഫ്റ്റ്‌വെയർ ഉണ്ട്. ഡൗൺലോഡ് ചെയ്യുക [Netron](https://github.com/lutzroeder/Netron) നിങ്ങളുടെ model.onnx ഫയൽ തുറക്കുക. 380 ഇൻപുട്ടുകളും ക്ലാസിഫയറും സഹിതം നിങ്ങളുടെ ലളിതമായ മോഡൽ ദൃശ്യവൽക്കരിച്ചിരിക്കുന്നത് കാണാം:

![Netron ദൃശ്യരൂപം](../../../../translated_images/ml/netron.a05f39410211915e.webp)

നിങ്ങളുടെ മോഡലുകൾ കാണാൻ Netron സഹായകരമായ ഉപകരണമാണ്.

ഇപ്പോൾ ഈ മികച്ച മോഡൽ ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കാൻ നിങ്ങൾ തയ്യാറാണ്. നിങ്ങളുടെ ഫ്രിഡ്ജിൽ നോക്കി, ശേഷിച്ച ചേരുവകളുടെ ഏത് കൂട്ടായ്മ ഉപയോഗിച്ച് ഒരു നിശ്ചിത പാചകരീതി തയ്യാറാക്കാമെന്ന് കണ്ടെത്താൻ സഹായിക്കുന്ന ഒരു ആപ്പ് നിർമ്മിക്കാം; ഇത് നിങ്ങളുടെ മോഡൽ നിർണ്ണയിക്കുന്നതാണ്.

## ഒരു ശുപാർശാ വെബ് ആപ്ലിക്കേഷൻ നിർമ്മിക്കുക

നിങ്ങളുടെ മോഡൽ നേരിട്ട് ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കാം. ഈ ആർക്കിടെക്ചർ അത് പ്രാദേശികമായും ആവശ്യമെങ്കിൽ ഓഫ്‌ലൈനായും പ്രവർത്തിപ്പിക്കാൻ അനുവദിക്കുന്നു. ആദ്യം ഒരു `index.html` നിങ്ങളുടെ `model.onnx` ഫയൽ സൂക്ഷിച്ച അതേ ഫോൾഡറിലുള്ള ഫയൽ.

1. ഈ ഫയലിൽ _index.html_, താഴെക്കൊടുത്ത മാർക്കപ്പ് ചേർക്കുക:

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

1. ഇപ്പോൾ `body` ടാഗുകൾക്കുള്ളിൽ, ചില ചേരുവകൾ പ്രതിഫലിപ്പിക്കുന്ന ചെക്ക്ബോക്സുകളുടെ ഒരു പട്ടിക കാണിക്കാൻ കുറച്ച് മാർക്കപ്പ് ചേർക്കുക:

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

    ഓരോ ചെക്ക്ബോക്സിനും ഒരു മൂല്യം നൽകിയിട്ടുണ്ടെന്ന് ശ്രദ്ധിക്കുക. ഡാറ്റാസെറ്റിൽ ആ ചേരുവ ഏത് സൂചികയിലാണ് ഉള്ളതെന്ന് ഇത് സൂചിപ്പിക്കുന്നു. ഉദാഹരണത്തിന്, ഈ അക്ഷരമാലാക്രമത്തിലുള്ള പട്ടികയിൽ Apple അഞ്ചാമത്തെ നിരയിലാണ്; എണ്ണൽ 0-ൽ തുടങ്ങുന്നതിനാൽ അതിന്റെ മൂല്യം '4' ആണ്. ഒരു പ്രത്യേക ചേരുവയുടെ സൂചിക കണ്ടെത്താൻ [ചേരുവകളുടെ സ്പ്രെഡ്ഷീറ്റ്](../../../../4-Classification/data/ingredient_indexes.csv) പരിശോധിക്കാം.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ആദ്യം, ഇമ്പോർട്ട് ചെയ്യുക [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > നിങ്ങളുടെ Onnx മോഡലുകൾ ഒപ്റ്റിമൈസേഷനുകളും ഉപയോഗിക്കാനുള്ള API-യും ഉൾപ്പെടെ, വിവിധ ഹാർഡ്‌വെയർ പ്ലാറ്റ്‌ഫോമുകളിൽ പ്രവർത്തിപ്പിക്കാൻ Onnx Runtime സഹായിക്കുന്നു.

1. Runtime സജ്ജമായിക്കഴിഞ്ഞാൽ, അത് വിളിക്കാം:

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

ഈ കോഡിൽ നിരവധി കാര്യങ്ങൾ നടക്കുന്നു:

1. 380 സാധ്യതയുള്ള മൂല്യങ്ങളുള്ള ഒരു അറേ നിങ്ങൾ സൃഷ്ടിച്ചു (1 അല്ലെങ്കിൽ 0) ഒരു ചേരുവയുടെ ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്നതിനെ ആശ്രയിച്ച്, അനുമാനത്തിനായി മോഡലിലേക്ക് സജ്ജമാക്കി അയയ്ക്കാൻ.
2. ചെക്ക്ബോക്സുകളുടെ ഒരു അറേയും അവ തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്ന് നിർണ്ണയിക്കാനുള്ള മാർഗവും നിങ്ങൾ സൃഷ്ടിച്ചു `init` ആപ്ലിക്കേഷൻ ആരംഭിക്കുമ്പോൾ വിളിക്കുന്ന ഫംഗ്ഷനിൽ. ഒരു ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്താൽ, `ingredients` തിരഞ്ഞെടുത്ത ചേരുവ പ്രതിഫലിപ്പിക്കുന്നതിനായി അറേ മാറ്റപ്പെടുന്നു.
3. നിങ്ങൾ ഒരു `testCheckboxes` ഫംഗ്ഷൻ സൃഷ്ടിച്ചു; അത് ഏതെങ്കിലും ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്ന് പരിശോധിക്കുന്നു.
4. നിങ്ങൾ `startInference` ഫംഗ്ഷൻ ബട്ടൺ അമർത്തുമ്പോൾ ഉപയോഗിക്കുന്നു; ഏതെങ്കിലും ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടെങ്കിൽ, അനുമാന പ്രക്രിയ ആരംഭിക്കുന്നു.
5. അനുമാന നടപടിക്രമത്തിൽ ഉൾപ്പെടുന്നത്:
   1. മോഡൽ അസമകാലികമായി ലോഡ് ചെയ്യുന്നതിനുള്ള ക്രമീകരണം
   2. മോഡലിലേക്ക് അയയ്ക്കാൻ Tensor ഘടന സൃഷ്ടിക്കൽ
   3. നിങ്ങളുടെ മോഡൽ പരിശീലിപ്പിക്കുമ്പോൾ സൃഷ്ടിച്ച `float_input` ഇൻപുട്ടിനെ പ്രതിനിധീകരിക്കുന്ന 'feeds' സൃഷ്ടിക്കൽ (ആ പേര് സ്ഥിരീകരിക്കാൻ Netron ഉപയോഗിക്കാം)
   4. ഈ 'feeds' മോഡലിലേക്ക് അയച്ച് പ്രതികരണത്തിനായി കാത്തിരിക്കുക

## നിങ്ങളുടെ ആപ്ലിക്കേഷൻ പരീക്ഷിക്കുക

നിങ്ങളുടെ index.html ഫയൽ ഉള്ള ഫോൾഡറിൽ Visual Studio Code-ൽ ടെർമിനൽ സെഷൻ തുറക്കുക. നിങ്ങൾ [http-server](https://www.npmjs.com/package/http-server) ആഗോളമായി ഇൻസ്റ്റാൾ ചെയ്തിട്ടുണ്ടെന്ന് ഉറപ്പാക്കി, പ്രോംപ്റ്റിൽ `http-server` എന്ന് ടൈപ്പ് ചെയ്യുക. localhost തുറക്കും; അവിടെ നിങ്ങളുടെ വെബ് ആപ്പ് കാണാം. വിവിധ ചേരുവകളുടെ അടിസ്ഥാനത്തിൽ ഏത് പാചകരീതിയാണ് ശുപാർശ ചെയ്യുന്നതെന്ന് പരിശോധിക്കുക:

![ചേരുവകളുടെ വെബ് ആപ്പ്](../../../../translated_images/ml/web-app.4c76450cabe20036.webp)

അഭിനന്ദനങ്ങൾ, കുറച്ച് ഫീൽഡുകൾ ഉപയോഗിച്ച് നിങ്ങൾ ഒരു 'ശുപാർശാ' വെബ് ആപ്പ് നിർമ്മിച്ചു. ഈ സംവിധാനം വികസിപ്പിക്കാൻ കുറച്ച് സമയം ചെലവഴിക്കുക!
## 🚀വെല്ലുവിളി

നിങ്ങളുടെ വെബ് ആപ്പ് വളരെ ലളിതമാണ്; അതിനാൽ [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ഡാറ്റയിലെ ചേരുവകളും അവയുടെ സൂചികകളും ഉപയോഗിച്ച് അത് കൂടുതൽ വികസിപ്പിക്കുക. ഒരു പ്രത്യേക ദേശീയ വിഭവം തയ്യാറാക്കാൻ ഏത് രുചിക്കൂട്ടുകളാണ് അനുയോജ്യം?

## [പാഠത്തിന് ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## ആവർത്തനവും സ്വയംപഠനവും

ഈ പാഠം ഭക്ഷണച്ചേരുവകൾക്കായുള്ള ശുപാർശാ സംവിധാനം സൃഷ്ടിക്കുന്നതിന്റെ പ്രയോജനത്തെക്കുറിച്ച് ഒരു ചെറിയ പരിചയം മാത്രമാണ് നൽകിയത്. എന്നാൽ ML ആപ്ലിക്കേഷനുകളുടെ ഈ മേഖലയിൽ നിരവധി ഉദാഹരണങ്ങളുണ്ട്. ഇത്തരം സംവിധാനങ്ങൾ എങ്ങനെ നിർമ്മിക്കുന്നു എന്നതിനെക്കുറിച്ച് കൂടുതൽ വായിക്കുക:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## അസൈൻമെന്റ് 

[ഒരു പുതിയ ശുപാർശാ സംവിധാനം നിർമ്മിക്കുക](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**അറിയിപ്പ്**:
ഈ രേഖ AI പരിഭാഷാ സേവനം [Co-op Translator](https://github.com/Azure/co-op-translator) ഉപയോഗിച്ച് പരിഭാഷപ്പെടുത്തിയതാണ്. ഞങ്ങൾ കൃത്യതയ്ക്കായി ശ്രമിക്കുന്നുവെങ്കിലും, ഓട്ടോമേറ്റഡ് പരിഭാഷകളിൽ പിഴവുകൾ അല്ലെങ്കിൽ തെറ്റായ വിവരങ്ങൾ ഉണ്ടാകാൻ സാധ്യതയുണ്ട്. അതിന്റെ സ്വാഭാവിക ഭാഷയിലുള്ള അസൽ രേഖയാണ് പ്രാമാണികമായ ഉറവിടമായി പരിഗണിക്കേണ്ടത്. നിർണായകമായ വിവരങ്ങൾക്ക്, പ്രൊഫഷണൽ മനുഷ്യ പരിഭാഷ ശുപാർശ ചെയ്യുന്നു. ഈ പരിഭാഷ ഉപയോഗിച്ച് ഉണ്ടാകുന്ന തെറ്റിദ്ധാരണകൾ അല്ലെങ്കിൽ തെറ്റായ വ്യാഖ്യാനങ്ങൾക്കായി ഞങ്ങൾ ഉത്തരവാദികളല്ല.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->