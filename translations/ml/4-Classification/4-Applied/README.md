# ഒരു ഭക്ഷണവിഭവ ശുപാർശ വെബ് ആപ്പ് നിർമ്മിക്കുക

ഈ പാഠത്തിൽ, മുൻ പാഠങ്ങളിൽ നിങ്ങൾ പഠിച്ച ചില സാങ്കേതികവിദ്യകളും ഈ പരമ്പരയിലുടനീളം ഉപയോഗിച്ച രുചികരമായ ഭക്ഷണവിഭവങ്ങളുടെ ഡാറ്റാസെറ്റും ഉപയോഗിച്ച് നിങ്ങൾ ഒരു വർഗ്ഗീകരണ മാതൃക നിർമ്മിക്കും. കൂടാതെ, സംരക്ഷിച്ച മാതൃക ഉപയോഗിക്കുന്നതിനായി Onnx-ന്റെ വെബ് റൺടൈം പ്രയോജനപ്പെടുത്തി ഒരു ചെറിയ വെബ് ആപ്പും നിർമ്മിക്കും.

മെഷീൻ ലേണിംഗിന്റെ ഏറ്റവും പ്രയോജനകരമായ പ്രായോഗിക ഉപയോഗങ്ങളിൽ ഒന്നാണ് ശുപാർശാ സംവിധാനങ്ങൾ നിർമ്മിക്കുന്നത്; ഇന്ന് തന്നെ ആ ദിശയിലേക്ക് നിങ്ങൾക്ക് ആദ്യ ചുവടുവെക്കാം!

[![ഈ വെബ് ആപ്പിന്റെ അവതരണം](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 വീഡിയോ കാണാൻ മുകളിലെ ചിത്രത്തിൽ ക്ലിക്ക് ചെയ്യുക: വർഗ്ഗീകരിച്ച ഭക്ഷണവിഭവ ഡാറ്റ ഉപയോഗിച്ച് Jen Looper ഒരു വെബ് ആപ്പ് നിർമ്മിക്കുന്നു

## [പാഠത്തിന് മുമ്പുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ഈ പാഠത്തിൽ നിങ്ങൾ പഠിക്കുന്നത്:

- ഒരു മാതൃക നിർമ്മിച്ച് അത് Onnx മാതൃകയായി സംരക്ഷിക്കുന്ന വിധം
- മാതൃക പരിശോധിക്കാൻ Netron ഉപയോഗിക്കുന്ന വിധം
- അനുമാനത്തിനായി നിങ്ങളുടെ മാതൃക ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കുന്ന വിധം

## നിങ്ങളുടെ മാതൃക നിർമ്മിക്കുക

നിങ്ങളുടെ ബിസിനസ് സംവിധാനങ്ങളിൽ ഈ സാങ്കേതികവിദ്യകൾ പ്രയോജനപ്പെടുത്തുന്നതിൽ പ്രായോഗിക ML സംവിധാനങ്ങൾ നിർമ്മിക്കുന്നത് പ്രധാനപ്പെട്ട ഭാഗമാണ്. നിങ്ങളുടെ വെബ് ആപ്പുകളിൽ മാതൃകകൾ ഉപയോഗിക്കാം (അതുവഴി ആവശ്യമെങ്കിൽ ഓഫ്‌ലൈൻ സാഹചര്യത്തിലും അവ ഉപയോഗിക്കാം) Onnx ഉപയോഗിച്ച്.

ഒരു [മുൻ പാഠത്തിൽ](../../3-Web-App/1-Web-App/README.md)UFO കാഴ്ചകളെക്കുറിച്ച് നിങ്ങൾ ഒരു Regression മാതൃക നിർമ്മിക്കുകയും അത് "pickled" ചെയ്ത് Flask ആപ്പിൽ ഉപയോഗിക്കുകയും ചെയ്തു. ഈ ആർക്കിടെക്ചർ അറിയുന്നത് വളരെ പ്രയോജനകരമാണെങ്കിലും, ഇതൊരു പൂർണ്ണ-സ്റ്റാക്ക് Python ആപ്പാണ്; നിങ്ങളുടെ ആവശ്യങ്ങൾക്ക് JavaScript ആപ്ലിക്കേഷൻ ഉപയോഗിക്കേണ്ടിവരാം. 

ഈ പാഠത്തിൽ, അനുമാനത്തിനായി ഒരു അടിസ്ഥാന JavaScript അധിഷ്ഠിത സംവിധാനം നിങ്ങൾക്ക് നിർമ്മിക്കാം. എന്നാൽ ആദ്യം, ഒരു മാതൃക പരിശീലിപ്പിച്ച് Onnx-നൊപ്പം ഉപയോഗിക്കാനായി പരിവർത്തനം ചെയ്യണം.

## പരിശീലന അഭ്യാസം - വർഗ്ഗീകരണ മാതൃക

ആദ്യം, നമ്മൾ ഉപയോഗിച്ച ശുദ്ധീകരിച്ച ഭക്ഷണവിഭവ ഡാറ്റാസെറ്റ് ഉപയോഗിച്ച് ഒരു വർഗ്ഗീകരണ മാതൃക പരിശീലിപ്പിക്കുക. 

1. ആവശ്യമായ ലൈബ്രറികൾ ഇറക്കുമതി ചെയ്തുകൊണ്ട് തുടങ്ങുക:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    നിങ്ങൾക്ക് '[skl2onnx](https://onnx.ai/sklearn-onnx/)' നിങ്ങളുടെ Scikit-learn മാതൃക Onnx ഫോർമാറ്റിലേക്ക് പരിവർത്തനം ചെയ്യാൻ സഹായിക്കും.

1. തുടർന്ന്, മുൻ പാഠങ്ങളിൽ ചെയ്തതുപോലെ CSV ഫയൽ വായിച്ച് നിങ്ങളുടെ ഡാറ്റ കൈകാര്യം ചെയ്യുക `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. ആവശ്യമില്ലാത്ത ആദ്യത്തെ രണ്ട് നിരകൾ നീക്കം ചെയ്ത് ശേഷിക്കുന്ന ഡാറ്റ 'X' ആയി സംരക്ഷിക്കുക:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. ലേബലുകൾ 'y' ആയി സംരക്ഷിക്കുക:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### പരിശീലന നടപടിക്രമം ആരംഭിക്കുക

നല്ല കൃത്യതയുള്ള 'SVC' ലൈബ്രറി നാം ഉപയോഗിക്കും.

1. Scikit-learn-ൽ നിന്ന് അനുയോജ്യമായ ലൈബ്രറികൾ ഇറക്കുമതി ചെയ്യുക:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. പരിശീലനത്തിനും പരിശോധനയ്ക്കുമുള്ള സെറ്റുകൾ വേർതിരിക്കുക:

    ```python
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3)
    ```

1. മുൻ പാഠത്തിൽ ചെയ്തതുപോലെ ഒരു SVC വർഗ്ഗീകരണ മാതൃക നിർമ്മിക്കുക:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ഇപ്പോൾ, നിങ്ങളുടെ മാതൃകയെ വിളിച്ച് പരിശോധിക്കുക `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. മാതൃകയുടെ ഗുണനിലവാരം പരിശോധിക്കാൻ വർഗ്ഗീകരണ റിപ്പോർട്ട് പ്രദർശിപ്പിക്കുക:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    മുമ്പ് കണ്ടതുപോലെ, കൃത്യത മികച്ചതാണ്:

    ```output
                    precision    recall  f1-score   support
    
         chinese       0.72      0.69      0.70       257
          indian       0.91      0.87      0.89       243
        japanese       0.79      0.77      0.78       239
          korean       0.83      0.79      0.81       236
            thai       0.72      0.84      0.78       224
    
        accuracy                           0.79      1199
       macro avg       0.79      0.79      0.79      1199
    weighted avg       0.79      0.79      0.79      1199
    ```

### നിങ്ങളുടെ മാതൃക Onnx-ലേക്ക് പരിവർത്തനം ചെയ്യുക

ശരിയായ Tensor സംഖ്യ ഉപയോഗിച്ചാണ് പരിവർത്തനം ചെയ്യുന്നതെന്ന് ഉറപ്പാക്കുക. ഈ ഡാറ്റാസെറ്റിൽ 380 ചേരുവകൾ പട്ടികപ്പെടുത്തിയിട്ടുണ്ട്; അതിനാൽ ആ സംഖ്യ ഇവിടെ രേഖപ്പെടുത്തണം `FloatTensorType`:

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

    > നിങ്ങൾക്ക് [ഓപ്ഷനുകൾ](https://onnx.ai/sklearn-onnx/parameterized.html) നിങ്ങളുടെ പരിവർത്തന സ്ക്രിപ്റ്റിൽ നൽകാം. ഈ സാഹചര്യത്തിൽ, 'nocl' True ആയും 'zipmap' False ആയും നൽകി. ഇതൊരു വർഗ്ഗീകരണ മാതൃകയായതിനാൽ, നിഘണ്ടുക്കളുടെ ഒരു പട്ടിക സൃഷ്ടിക്കുന്ന ZipMap നീക്കം ചെയ്യാനുള്ള ഓപ്ഷൻ നിങ്ങൾക്കുണ്ട് (ആവശ്യമില്ല). `nocl` മാതൃകയിൽ ക്ലാസ് വിവരങ്ങൾ ഉൾപ്പെടുത്തിയിരിക്കുന്നതിനെ സൂചിപ്പിക്കുന്നു. ക്രമീകരിച്ച് മാതൃകയുടെ വലുപ്പം കുറയ്ക്കുക `nocl` 'True' ആയി. 

നോട്ട്ബുക്ക് മുഴുവനായി പ്രവർത്തിപ്പിച്ചാൽ ഇപ്പോൾ ഒരു Onnx മാതൃക നിർമ്മിച്ച് ഈ ഫോൾഡറിൽ സംരക്ഷിക്കും.

## നിങ്ങളുടെ മാതൃക കാണുക

Visual Studio Code-ൽ Onnx മാതൃകകൾ അത്ര വ്യക്തമായി കാണാൻ കഴിയില്ല. എന്നാൽ മാതൃക ശരിയായി നിർമ്മിച്ചിട്ടുണ്ടെന്ന് ഉറപ്പാക്കാൻ അത് ദൃശ്യവൽക്കരിക്കുന്ന, നിരവധി ഗവേഷകർ ഉപയോഗിക്കുന്ന വളരെ നല്ലൊരു സൗജന്യ സോഫ്റ്റ്‌വെയർ ഉണ്ട്. ഡൗൺലോഡ് ചെയ്യുക [Netron](https://github.com/lutzroeder/Netron) നിങ്ങളുടെ model.onnx ഫയൽ തുറക്കുക. 380 ഇൻപുട്ടുകളും വർഗ്ഗീകരണ ഘടകവും കാണിക്കുന്ന ലളിതമായ മാതൃകയുടെ ദൃശ്യരൂപം നിങ്ങൾക്ക് കാണാം:

![Netron ദൃശ്യരൂപം](../../../../translated_images/ml/netron.a05f39410211915e.webp)

നിങ്ങളുടെ മാതൃകകൾ കാണാൻ സഹായിക്കുന്ന ഉപകരണമാണ് Netron.

ഇപ്പോൾ ഈ മനോഹരമായ മാതൃക ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കാൻ നിങ്ങൾ തയ്യാറാണ്. ഫ്രിഡ്ജ് തുറന്ന് നോക്കുമ്പോൾ, ശേഷിച്ചിരിക്കുന്ന ചേരുവകളുടെ ഏത് കൂട്ടുകെട്ട് ഉപയോഗിച്ച് ഒരു പ്രത്യേക ഭക്ഷണവിഭവം പാകം ചെയ്യാമെന്ന് നിങ്ങളുടെ മാതൃകയുടെ നിർണ്ണയപ്രകാരം കണ്ടെത്താൻ സഹായിക്കുന്ന ഒരു ആപ്പ് നിർമ്മിക്കാം.

## ഒരു ശുപാർശാ വെബ് ആപ്ലിക്കേഷൻ നിർമ്മിക്കുക

നിങ്ങളുടെ മാതൃക നേരിട്ട് ഒരു വെബ് ആപ്പിൽ ഉപയോഗിക്കാം. ആവശ്യമെങ്കിൽ ഇത് പ്രാദേശികമായും ഓഫ്‌ലൈൻ ആയും പ്രവർത്തിപ്പിക്കാൻ ഈ ആർക്കിടെക്ചർ അനുവദിക്കുന്നു. ആദ്യം, ഇതേ ഫോൾഡറിൽ ഒരു ഫയൽ സൃഷ്ടിക്കുക `index.html` നിങ്ങളുടെ `model.onnx` ഫയൽ സൂക്ഷിച്ചിരിക്കുന്ന ഫോൾഡറിൽ.

1. ഈ ഫയലിൽ _index.html_, താഴെക്കൊടുത്തിരിക്കുന്ന മാർക്കപ്പ് ചേർക്കുക:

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

1. ഇപ്പോൾ, `body` ടാഗുകൾക്കുള്ളിൽ, ചില ചേരുവകളെ പ്രതിഫലിപ്പിക്കുന്ന ചെക്ക്ബോക്സുകളുടെ ഒരു പട്ടിക കാണിക്കാൻ കുറച്ച് മാർക്കപ്പ് ചേർക്കുക:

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

    ഓരോ ചെക്ക്ബോക്സിനും ഒരു മൂല്യം നൽകിയിട്ടുണ്ടെന്ന് ശ്രദ്ധിക്കുക. ഡാറ്റാസെറ്റിൽ ആ ചേരുവ കാണപ്പെടുന്ന സൂചികയാണത്. ഉദാഹരണത്തിന്, ഈ അക്ഷരമാലാക്രമത്തിലുള്ള പട്ടികയിൽ Apple അഞ്ചാമത്തെ നിരയിലാണ്; അതിനാൽ അതിന്റെ മൂല്യം '4' ആണ്, കാരണം എണ്ണൽ 0-ൽ നിന്നാണ് തുടങ്ങുന്നത്. നിങ്ങൾക്ക് പരിശോധിക്കാം [ചേരുവകളുടെ സ്പ്രെഡ്ഷീറ്റ്](../../../../4-Classification/data/ingredient_indexes.csv) ഒരു ചേരുവയുടെ സൂചിക കണ്ടെത്താൻ.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ആദ്യം, ഇറക്കുമതി ചെയ്യുക [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > നിങ്ങളുടെ Onnx മാതൃകകൾ വിവിധ ഹാർഡ്‌വെയർ പ്ലാറ്റ്‌ഫോമുകളിൽ പ്രവർത്തിപ്പിക്കാൻ Onnx Runtime സഹായിക്കുന്നു. ഇതിൽ ഒപ്റ്റിമൈസേഷനുകളും ഉപയോഗിക്കാനുള്ള ഒരു API-യും ഉൾപ്പെടുന്നു.

1. Runtime സജ്ജമായിക്കഴിഞ്ഞാൽ, നിങ്ങൾക്ക് അത് വിളിക്കാം:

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

1. 380 സാധ്യമായ മൂല്യങ്ങളുള്ള ഒരു നിര നിങ്ങൾ സൃഷ്ടിച്ചു (1 അല്ലെങ്കിൽ 0) ഒരു ചേരുവയുടെ ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്നതിനെ ആശ്രയിച്ച്, അനുമാനത്തിനായി സജ്ജമാക്കി മാതൃകയിലേക്ക് അയയ്ക്കാൻ.
2. ചെക്ക്ബോക്സുകളുടെ ഒരു നിരയും അവ തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്ന് നിർണ്ണയിക്കാനുള്ള മാർഗവും നിങ്ങൾ സൃഷ്ടിച്ചു; അത് `init` ആപ്ലിക്കേഷൻ ആരംഭിക്കുമ്പോൾ വിളിക്കുന്ന ഫംഗ്ഷനാണ്. ഒരു ചെക്ക്ബോക്സ് തിരഞ്ഞെടുക്കുമ്പോൾ, `ingredients` തിരഞ്ഞെടുത്ത ചേരുവയെ പ്രതിഫലിപ്പിക്കുന്ന വിധത്തിൽ നിര മാറുന്നു.
3. നിങ്ങൾ ഒരു `testCheckboxes` ഫംഗ്ഷൻ സൃഷ്ടിച്ചു; ഏതെങ്കിലും ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടോ എന്ന് അത് പരിശോധിക്കുന്നു.
4. നിങ്ങൾ `startInference` ബട്ടൺ അമർത്തുമ്പോൾ ഫംഗ്ഷൻ ഉപയോഗിക്കുന്നു; ഏതെങ്കിലും ചെക്ക്ബോക്സ് തിരഞ്ഞെടുത്തിട്ടുണ്ടെങ്കിൽ, അനുമാന പ്രക്രിയ ആരംഭിക്കുന്നു.
5. അനുമാന നടപടിക്രമത്തിൽ ഉൾപ്പെടുന്നത്:
   1. മാതൃക അസിങ്ക്രണസ് രീതിയിൽ ലോഡ് ചെയ്യുന്നതിനുള്ള ക്രമീകരണം
   2. മാതൃകയിലേക്ക് അയയ്ക്കാനുള്ള Tensor ഘടന സൃഷ്ടിക്കൽ
   3. പ്രതിഫലിപ്പിക്കുന്ന 'feeds' സൃഷ്ടിക്കൽ `float_input` മാതൃക പരിശീലിപ്പിക്കുമ്പോൾ നിങ്ങൾ സൃഷ്ടിച്ച ഇൻപുട്ട് (ആ പേര് പരിശോധിക്കാൻ Netron ഉപയോഗിക്കാം)
   4. ഈ 'feeds' മാതൃകയിലേക്ക് അയച്ച് മറുപടിക്കായി കാത്തിരിക്കുക

## നിങ്ങളുടെ ആപ്ലിക്കേഷൻ പരിശോധിക്കുക

നിങ്ങളുടെ index.html ഫയൽ ഉള്ള ഫോൾഡറിൽ Visual Studio Code-ൽ ഒരു ടെർമിനൽ സെഷൻ തുറക്കുക. നിങ്ങൾ [http-server](https://www.npmjs.com/package/http-server) ആഗോളമായി ഇൻസ്റ്റാൾ ചെയ്തിട്ടുണ്ടെന്ന് ഉറപ്പാക്കി, പ്രോംപ്റ്റിൽ ടൈപ്പ് ചെയ്യുക `http-server` . ഒരു localhost തുറക്കും; അവിടെ നിങ്ങളുടെ വെബ് ആപ്പ് കാണാം. വിവിധ ചേരുവകളെ അടിസ്ഥാനമാക്കി ഏത് ഭക്ഷണവിഭവമാണ് ശുപാർശ ചെയ്യുന്നതെന്ന് പരിശോധിക്കുക:

![ചേരുവകൾക്കായുള്ള വെബ് ആപ്പ്](../../../../translated_images/ml/web-app.4c76450cabe20036.webp)

അഭിനന്ദനങ്ങൾ, കുറച്ച് ഫീൽഡുകളുള്ള ഒരു 'ശുപാർശ' വെബ് ആപ്പ് നിങ്ങൾ നിർമ്മിച്ചു. ഈ സംവിധാനം വിപുലീകരിക്കാൻ കുറച്ച് സമയം ചെലവഴിക്കൂ!
## 🚀വെല്ലുവിളി

നിങ്ങളുടെ വെബ് ആപ്പ് വളരെ അടിസ്ഥാനപരമാണ്; അതിനാൽ [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ഡാറ്റയിൽ നിന്നുള്ള ചേരുവകളും അവയുടെ സൂചികകളും ഉപയോഗിച്ച് അത് കൂടുതൽ വികസിപ്പിക്കുക. ഒരു പ്രത്യേക ദേശീയ വിഭവം തയ്യാറാക്കാൻ ഏത് രുചിക്കൂട്ടുകളാണ് അനുയോജ്യം?

## [പാഠത്തിന് ശേഷമുള്ള ക്വിസ്](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## പുനരവലോകനവും സ്വയംപഠനവും

ഭക്ഷണ ചേരുവകൾക്കായുള്ള ശുപാർശാ സംവിധാനം സൃഷ്ടിക്കുന്നതിന്റെ പ്രയോജനത്തെക്കുറിച്ച് ഈ പാഠത്തിൽ അല്പം മാത്രമേ പരാമർശിച്ചിട്ടുള്ളൂവെങ്കിലും, ML ആപ്ലിക്കേഷനുകളുടെ ഈ മേഖല ഉദാഹരണങ്ങളാൽ സമ്പന്നമാണ്. ഈ സംവിധാനങ്ങൾ എങ്ങനെ നിർമ്മിക്കപ്പെടുന്നു എന്നതിനെക്കുറിച്ച് കൂടുതൽ വായിക്കുക:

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