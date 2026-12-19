# បង្កើតកម្មវិធីបណ្ដាញណែនាំម្ហូប

ក្នុងមេរៀននេះ អ្នកនឹងបង្កើតម៉ូដែលចាត់ថ្នាក់ ដោយប្រើបច្ចេកទេសមួយចំនួនដែលអ្នកបានរៀនក្នុងមេរៀនមុនៗ និងសំណុំទិន្នន័យម្ហូបឆ្ងាញ់ដែលបានប្រើពេញមួយស៊េរីនេះ។ លើសពីនេះ អ្នកនឹងបង្កើតកម្មវិធីបណ្ដាញខ្នាតតូចមួយ ដើម្បីប្រើម៉ូដែលដែលបានរក្សាទុក ដោយប្រើ runtime សម្រាប់បណ្ដាញរបស់ Onnx។

ការប្រើប្រាស់ជាក់ស្តែងដ៏មានប្រយោជន៍បំផុតមួយរបស់ machine learning គឺការបង្កើតប្រព័ន្ធណែនាំ ហើយថ្ងៃនេះអ្នកអាចចាប់ផ្តើមជំហានដំបូងឆ្ពោះទៅទិសដៅនោះបាន!

[![បង្ហាញកម្មវិធីបណ្ដាញនេះ](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 ចុចរូបភាពខាងលើដើម្បីមើលវីដេអូ៖ Jen Looper បង្កើតកម្មវិធីបណ្ដាញដោយប្រើទិន្នន័យម្ហូបដែលបានចាត់ថ្នាក់

## [សំណួរមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ក្នុងមេរៀននេះ អ្នកនឹងរៀន៖

- របៀបបង្កើតម៉ូដែល និងរក្សាទុកវាជាម៉ូដែល Onnx
- របៀបប្រើ Netron ដើម្បីពិនិត្យមើលម៉ូដែល
- របៀបប្រើម៉ូដែលរបស់អ្នកក្នុងកម្មវិធីបណ្ដាញសម្រាប់ការសន្និដ្ឋាន

## បង្កើតម៉ូដែលរបស់អ្នក

ការបង្កើតប្រព័ន្ធ ML ដែលអាចអនុវត្តបាន គឺជាផ្នែកសំខាន់មួយនៃការប្រើប្រាស់បច្ចេកវិទ្យាទាំងនេះសម្រាប់ប្រព័ន្ធអាជីវកម្មរបស់អ្នក។ អ្នកអាចប្រើម៉ូដែលនៅក្នុងកម្មវិធីបណ្ដាញរបស់អ្នក (ហើយប្រើវាក្នុងបរិបទក្រៅបណ្ដាញ ប្រសិនបើចាំបាច់) ដោយប្រើ Onnx។

ក្នុង [មេរៀនមុន](../../3-Web-App/1-Web-App/README.md)អ្នកបានបង្កើតម៉ូដែល Regression ស្តីពីការមើលឃើញ UFO ដោយបាន “pickle” វា ហើយប្រើវាក្នុងកម្មវិធី Flask។ ទោះបីជាស្ថាបត្យកម្មនេះមានប្រយោជន៍ខ្លាំងក្នុងការស្គាល់ក៏ដោយ វាជាកម្មវិធី Python ពេញលេញទាំង front-end និង back-end ហើយតម្រូវការរបស់អ្នកអាចរួមមានការប្រើកម្មវិធី JavaScript ផងដែរ។ 

ក្នុងមេរៀននេះ អ្នកអាចបង្កើតប្រព័ន្ធសាមញ្ញមួយដែលផ្អែកលើ JavaScript សម្រាប់ការសន្និដ្ឋាន។ ប៉ុន្តែជាដំបូង អ្នកត្រូវបង្វឹកម៉ូដែល ហើយបម្លែងវាដើម្បីប្រើជាមួយ Onnx។

## លំហាត់ - បង្វឹកម៉ូដែលចាត់ថ្នាក់

ជាដំបូង បង្វឹកម៉ូដែលចាត់ថ្នាក់ដោយប្រើសំណុំទិន្នន័យម្ហូបដែលបានសម្អាតដែលយើងបានប្រើ។ 

1. ចាប់ផ្តើមដោយនាំចូលបណ្ណាល័យដែលមានប្រយោជន៍៖

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    អ្នកត្រូវការ '[skl2onnx](https://onnx.ai/sklearn-onnx/)' ដើម្បីជួយបម្លែងម៉ូដែល Scikit-learn របស់អ្នកទៅជាទម្រង់ Onnx។

1. បន្ទាប់មក ធ្វើការជាមួយទិន្នន័យរបស់អ្នកតាមរបៀបដូចក្នុងមេរៀនមុនៗ ដោយអានឯកសារ CSV ដោយប្រើ `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. ដកជួរឈរពីរដំបូងដែលមិនចាំបាច់ចេញ ហើយរក្សាទុកទិន្នន័យដែលនៅសល់ជា 'X'៖

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. រក្សាទុកស្លាកជា 'y'៖

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### ចាប់ផ្តើមដំណើរការបង្វឹកម៉ូដែល

យើងនឹងប្រើបណ្ណាល័យ 'SVC' ដែលមានភាពត្រឹមត្រូវល្អ។

1. នាំចូលបណ្ណាល័យសមស្របពី Scikit-learn៖

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. បែងចែកសំណុំទិន្នន័យសម្រាប់បង្វឹក និងសាកល្បង ដោយរក្សាសមាមាត្រថ្នាក់ដដែល ហើយធ្វើឱ្យមានតុល្យភាពតែសំណុំបង្វឹកប៉ុណ្ណោះ៖

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    ការអនុវត្ត SMOTE មុនពេលបែងចែកអាចបណ្ដាលឱ្យមានការលេចធ្លាយព័ត៌មាន និងធ្វើឱ្យពិន្ទុវាយតម្លៃខ្ពស់ហួសកម្រិត។ ទុកសំណុំសាកល្បងឱ្យនៅដដែល៖ វាគួរមានតែរូបមន្តដើម ជាមួយនឹងការចែកចាយថ្នាក់តាមធម្មជាតិរបស់វាប៉ុណ្ណោះ។

1. បង្កើតម៉ូដែលចាត់ថ្នាក់ SVC ដូចដែលអ្នកបានធ្វើក្នុងមេរៀនមុន៖

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. ឥឡូវនេះ សាកល្បងម៉ូដែលរបស់អ្នក ដោយហៅ `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. បង្ហាញរបាយការណ៍ចាត់ថ្នាក់ ដើម្បីពិនិត្យគុណភាពម៉ូដែល៖

    ```python
    print(classification_report(y_test,y_pred))
    ```

    នេះជារបាយការណ៍ឧទាហរណ៍លើរូបមន្តដើមក្នុងសំណុំសាកល្បង (លទ្ធផលអាចខុសគ្នាតាមកំណែបណ្ណាល័យ):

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

### បម្លែងម៉ូដែលរបស់អ្នកទៅជា Onnx

ត្រូវប្រាកដថាបម្លែងដោយប្រើចំនួន Tensor ត្រឹមត្រូវ។ សំណុំទិន្នន័យនេះមានគ្រឿងផ្សំចំនួន 380 មុខ ដូច្នេះអ្នកត្រូវបញ្ជាក់ចំនួននេះនៅក្នុង `FloatTensorType`:

1. បម្លែងដោយប្រើចំនួន Tensor ស្មើនឹង 380។

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. បង្កើត onx ហើយរក្សាទុកជាឯកសារ **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > ចំណាំ អ្នកអាចបញ្ជូន [ជម្រើស](https://onnx.ai/sklearn-onnx/parameterized.html) នៅក្នុងស្គ្រីបបម្លែងរបស់អ្នក។ ក្នុងករណីនេះ យើងបានកំណត់ 'nocl' ជា True និង 'zipmap' ជា False។ ដោយសារនេះជាម៉ូដែលចាត់ថ្នាក់ អ្នកអាចជ្រើសរើសដក ZipMap ចេញ ដែលបង្កើតបញ្ជីនៃវចនានុក្រម (មិនចាំបាច់ទេ). `nocl` សំដៅលើការរួមបញ្ចូលព័ត៌មានថ្នាក់ក្នុងម៉ូដែល។ កាត់បន្ថយទំហំម៉ូដែលរបស់អ្នកដោយកំណត់ `nocl` ជា 'True'។ 

ឥឡូវនេះ ការដំណើរការ notebook ទាំងមូលនឹងបង្កើតម៉ូដែល Onnx ហើយរក្សាទុកវាទៅក្នុងថតនេះ។

## មើលម៉ូដែលរបស់អ្នក

ម៉ូដែល Onnx មើលមិនសូវឃើញច្បាស់នៅក្នុង Visual Studio Code ទេ ប៉ុន្តែមានកម្មវិធីឥតគិតថ្លៃដ៏ល្អមួយដែលអ្នកស្រាវជ្រាវជាច្រើនប្រើ ដើម្បីមើលឃើញម៉ូដែល និងធានាថាវាត្រូវបានបង្កើតត្រឹមត្រូវ។ ទាញយក [Netron](https://github.com/lutzroeder/Netron) ហើយបើកឯកសារ model.onnx របស់អ្នក។ អ្នកអាចមើលឃើញម៉ូដែលសាមញ្ញរបស់អ្នកជារូបភាព ដែលបង្ហាញធាតុបញ្ចូល 380 និងកម្មវិធីចាត់ថ្នាក់៖

![រូបភាព Netron](../../../../translated_images/km/netron.a05f39410211915e.webp)

Netron គឺជាឧបករណ៍មានប្រយោជន៍សម្រាប់មើលម៉ូដែលរបស់អ្នក។

ឥឡូវនេះ អ្នកត្រៀមខ្លួនរួចជាស្រេចដើម្បីប្រើម៉ូដែលដ៏ល្អនេះក្នុងកម្មវិធីបណ្ដាញហើយ។ តោះបង្កើតកម្មវិធីមួយដែលមានប្រយោជន៍ នៅពេលអ្នកមើលក្នុងទូទឹកកក ហើយព្យាយាមគិតថាតើគ្រឿងផ្សំដែលនៅសល់មួយចំនួនអាចផ្សំគ្នាធ្វើម្ហូបជាតិសាសន៍ណាមួយបានយ៉ាងដូចម្តេច ដោយផ្អែកលើការកំណត់របស់ម៉ូដែលអ្នក។

## បង្កើតកម្មវិធីបណ្ដាញណែនាំ

អ្នកអាចប្រើម៉ូដែលរបស់អ្នកដោយផ្ទាល់ក្នុងកម្មវិធីបណ្ដាញ។ ស្ថាបត្យកម្មនេះក៏អនុញ្ញាតឱ្យអ្នកដំណើរការវាក្នុងមូលដ្ឋាន ហើយសូម្បីតែក្រៅបណ្ដាញប្រសិនបើចាំបាច់។ ចាប់ផ្តើមដោយបង្កើតឯកសារ `index.html` នៅក្នុងថតដូចគ្នាដែលអ្នកបានរក្សាទុក `model.onnx` ឯកសាររបស់អ្នក។

1. ក្នុងឯកសារនេះ _index.html_, បន្ថែម markup ខាងក្រោម៖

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

1. ឥឡូវនេះ នៅក្នុង `body` ស្លាក បន្ថែម markup បន្តិចដើម្បីបង្ហាញបញ្ជីប្រអប់ធីកដែលតំណាងឱ្យគ្រឿងផ្សំមួយចំនួន៖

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

    សម្គាល់ថាប្រអប់ធីកនីមួយៗត្រូវបានផ្ដល់តម្លៃមួយ។ តម្លៃនេះតំណាងឱ្យលិបិក្រមដែលគ្រឿងផ្សំនោះស្ថិតនៅក្នុងសំណុំទិន្នន័យ។ ឧទាហរណ៍ Apple ស្ថិតនៅជួរឈរទីប្រាំក្នុងបញ្ជីតាមលំដាប់អក្ខរក្រមនេះ ដូច្នេះតម្លៃរបស់វាគឺ '4' ព្រោះយើងចាប់ផ្តើមរាប់ពី 0។ អ្នកអាចមើល [សៀវភៅបញ្ជីគ្រឿងផ្សំ](../../../../4-Classification/data/ingredient_indexes.csv) ដើម្បីរកលិបិក្រមរបស់គ្រឿងផ្សំណាមួយ។

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ជាដំបូង នាំចូល [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime ត្រូវបានប្រើដើម្បីអនុញ្ញាតឱ្យដំណើរការម៉ូដែល Onnx របស់អ្នកលើវេទិកាផ្នែករឹងជាច្រើន រួមទាំងការបង្កើនប្រសិទ្ធភាព និង API សម្រាប់ប្រើប្រាស់។

1. នៅពេល Runtime ត្រូវបានដំឡើងរួច អ្នកអាចហៅវាបាន៖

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

ក្នុងកូដនេះ មានកិច្ចការជាច្រើនកំពុងកើតឡើង៖

1. អ្នកបានបង្កើតអារេនៃតម្លៃដែលអាចមានចំនួន 380 (1 ឬ 0) ដែលត្រូវកំណត់ ហើយបញ្ជូនទៅម៉ូដែលសម្រាប់ការសន្និដ្ឋាន អាស្រ័យលើថាតើប្រអប់ធីកគ្រឿងផ្សំមួយត្រូវបានធីកឬអត់។
2. អ្នកបានបង្កើតអារេប្រអប់ធីក និងវិធីកំណត់ថាតើប្រអប់ទាំងនោះត្រូវបានធីកឬអត់ នៅក្នុង `init` មុខងារដែលត្រូវបានហៅនៅពេលកម្មវិធីចាប់ផ្តើម។ នៅពេលប្រអប់ធីកមួយត្រូវបានធីក អារេ `ingredients` ត្រូវបានកែប្រែដើម្បីឆ្លុះបញ្ចាំងពីគ្រឿងផ្សំដែលបានជ្រើសរើស។
3. អ្នកបានបង្កើតមុខងារ `testCheckboxes` ដែលពិនិត្យថាតើមានប្រអប់ធីកណាមួយត្រូវបានធីកឬអត់។
4. អ្នកប្រើមុខងារ `startInference` នៅពេលចុចប៊ូតុង ហើយប្រសិនបើមានប្រអប់ធីកណាមួយត្រូវបានធីក អ្នកចាប់ផ្តើមដំណើរការសន្និដ្ឋាន។
5. ដំណើរការសន្និដ្ឋានរួមមាន៖
   1. រៀបចំការផ្ទុកម៉ូដែលដោយអសមកាល
   2. បង្កើតរចនាសម្ព័ន្ធ Tensor ដើម្បីបញ្ជូនទៅម៉ូដែល
   3. បង្កើត 'feeds' ដែលឆ្លុះបញ្ចាំងពី `float_input` ធាតុបញ្ចូលដែលអ្នកបានបង្កើតនៅពេលបង្វឹកម៉ូដែលរបស់អ្នក (អ្នកអាចប្រើ Netron ដើម្បីផ្ទៀងផ្ទាត់ឈ្មោះនោះ)
   4. បញ្ជូន 'feeds' ទាំងនេះទៅម៉ូដែល ហើយរង់ចាំការឆ្លើយតប

## សាកល្បងកម្មវិធីរបស់អ្នក

បើកស្ថានីយក្នុង Visual Studio Code នៅក្នុងថតដែលមានឯកសារ index.html របស់អ្នក។ ត្រូវប្រាកដថាអ្នកបាន [http-server](https://www.npmjs.com/package/http-server) ដំឡើងជាសកលរួច ហើយវាយ `http-server` នៅប្រអប់បញ្ចូល។ localhost គួរតែបើកឡើង ហើយអ្នកអាចមើលកម្មវិធីបណ្ដាញរបស់អ្នកបាន។ សាកល្បងមើលថាតើម្ហូបណាត្រូវបានណែនាំ ដោយផ្អែកលើគ្រឿងផ្សំផ្សេងៗ៖

![កម្មវិធីបណ្ដាញគ្រឿងផ្សំ](../../../../translated_images/km/web-app.4c76450cabe20036.webp)

អបអរសាទរ! អ្នកបានបង្កើតកម្មវិធីបណ្ដាញ “ណែនាំ” មួយដែលមានវាលបញ្ចូលពីរបី។ ចំណាយពេលបន្ថែម ដើម្បីពង្រីកប្រព័ន្ធនេះ!
## 🚀បញ្ហាប្រឈម

កម្មវិធីបណ្ដាញរបស់អ្នកនៅមានលក្ខណៈសាមញ្ញណាស់ ដូច្នេះសូមបន្តពង្រីកវាដោយប្រើគ្រឿងផ្សំ និងលិបិក្រមរបស់វាពី [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ទិន្នន័យ។ តើការផ្សំរសជាតិបែបណាខ្លះអាចបង្កើតម្ហូបជាតិសាសន៍ណាមួយបាន?

## [សំណួរក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

ទោះបីជាមេរៀននេះបានលើកឡើងតែខ្លីៗអំពីអត្ថប្រយោជន៍នៃការបង្កើតប្រព័ន្ធណែនាំគ្រឿងផ្សំសម្រាប់ម្ហូបក៏ដោយ វិស័យកម្មវិធី ML នេះសម្បូរទៅដោយឧទាហរណ៍។ អានបន្ថែមអំពីរបៀបបង្កើតប្រព័ន្ធទាំងនេះ៖

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## កិច្ចការប្រគល់ 

[បង្កើតប្រព័ន្ធណែនាំថ្មីមួយ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->