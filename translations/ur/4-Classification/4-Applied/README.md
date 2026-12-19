# کھانوں کی تجویز دینے والی ویب ایپ بنائیں

اس سبق میں، آپ پچھلے اسباق میں سیکھی ہوئی کچھ تکنیکوں اور اس سیریز میں استعمال کیے گئے مزیدار کھانوں کے ڈیٹاسیٹ کی مدد سے درجہ بندی کا ماڈل بنائیں گے۔ اس کے علاوہ، آپ محفوظ کیے گئے ماڈل کو استعمال کرنے کے لیے ایک چھوٹی سی ویب ایپ بنائیں گے، جس میں Onnx کا ویب رن ٹائم استعمال ہوگا۔

مشین لرننگ کے سب سے مفید عملی استعمالات میں سے ایک سفارش کے نظام بنانا ہے، اور آج آپ اس سمت میں پہلا قدم اٹھا سکتے ہیں!

[![اس ویب ایپ کا تعارف](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 ویڈیو دیکھنے کے لیے اوپر دی گئی تصویر پر کلک کریں: Jen Looper درجہ بند کھانوں کے ڈیٹا کا استعمال کرتے ہوئے ویب ایپ بناتی ہیں

## [سبق سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/25)

اس سبق میں آپ سیکھیں گے:

- ماڈل بنانا اور اسے Onnx ماڈل کے طور پر محفوظ کرنا
- ماڈل کا معائنہ کرنے کے لیے Netron استعمال کرنا
- استنباط کے لیے ویب ایپ میں اپنا ماڈل استعمال کرنا

## اپنا ماڈل بنائیں

اپنے کاروباری نظاموں میں ان ٹیکنالوجیز سے فائدہ اٹھانے کے لیے اطلاقی ML نظام بنانا ایک اہم حصہ ہے۔ آپ اپنی ویب ایپلی کیشنز میں ماڈل استعمال کر سکتے ہیں (اور یوں ضرورت پڑنے پر انہیں آف لائن ماحول میں بھی استعمال کر سکتے ہیں) Onnx استعمال کرکے۔

ایک [پچھلے سبق میں](../../3-Web-App/1-Web-App/README.md)، آپ نے UFO کی مشاہدات کے بارے میں ایک Regression ماڈل بنایا، اسے "pickle" کیا اور Flask ایپ میں استعمال کیا۔ اگرچہ اس طرزِ تعمیر کو جاننا بہت مفید ہے، لیکن یہ Python کی ایک مکمل اسٹیک ایپ ہے، جبکہ آپ کی ضروریات میں JavaScript ایپلی کیشن کا استعمال شامل ہو سکتا ہے۔ 

اس سبق میں، آپ استنباط کے لیے JavaScript پر مبنی ایک بنیادی نظام بنا سکتے ہیں۔ تاہم، پہلے آپ کو ایک ماڈل تربیت دے کر اسے Onnx کے ساتھ استعمال کے لیے تبدیل کرنا ہوگا۔

## مشق - درجہ بندی کا ماڈل تربیت دیں

سب سے پہلے، صاف کیے گئے کھانوں کے ڈیٹاسیٹ کا استعمال کرتے ہوئے درجہ بندی کا ماڈل تربیت دیں، جسے ہم نے پہلے استعمال کیا تھا۔ 

1. مفید لائبریریاں درآمد کرکے آغاز کریں:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    آپ کو یہ درکار ہے '[skl2onnx](https://onnx.ai/sklearn-onnx/)' تاکہ آپ اپنے Scikit-learn ماڈل کو Onnx فارمیٹ میں تبدیل کر سکیں۔

1. اس کے بعد، اپنے ڈیٹا پر اسی طرح کام کریں جیسے آپ نے پچھلے اسباق میں کیا تھا، یعنی CSV فائل کو استعمال کرکے پڑھیں `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. پہلے دو غیر ضروری کالم ہٹا دیں اور باقی ڈیٹا کو 'X' کے طور پر محفوظ کریں:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. لیبلز کو 'y' کے طور پر محفوظ کریں:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### تربیت کا عمل شروع کریں

ہم 'SVC' لائبریری استعمال کریں گے، جس کی درستگی اچھی ہے۔

1. Scikit-learn سے مناسب لائبریریاں درآمد کریں:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. کلاسوں کے تناسب کو برقرار رکھتے ہوئے تربیتی اور آزمائشی سیٹ الگ کریں، پھر صرف تربیتی سیٹ کو متوازن کریں:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    تقسیم کرنے سے پہلے SMOTE لگانے سے معلومات افشا ہو سکتی ہیں اور جانچ کے اسکور مصنوعی طور پر بڑھ سکتے ہیں۔ آزمائشی سیٹ کو جوں کا توں چھوڑیں: اس میں صرف اصل ترکیبیں اور ان کی قدرتی کلاس تقسیم ہونی چاہیے۔

1. پچھلے سبق کی طرح SVC Classification ماڈل بنائیں:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. اب اپنے ماڈل کی جانچ کریں، اور اسے کال کریں `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. ماڈل کے معیار کو جانچنے کے لیے classification report پرنٹ کریں:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    اصل آزمائشی ترکیبوں پر ایک مثالی رپورٹ یہ ہے (لائبریری کے ورژنز کے لحاظ سے نتائج مختلف ہو سکتے ہیں):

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

### اپنے ماڈل کو Onnx میں تبدیل کریں

یقینی بنائیں کہ آپ تبدیلی کے لیے درست Tensor نمبر استعمال کریں۔ اس ڈیٹاسیٹ میں 380 اجزا درج ہیں، اس لیے آپ کو یہ تعداد درج کرنی ہوگی `FloatTensorType`:

1. 380 کے Tensor نمبر کے ساتھ تبدیل کریں۔

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx بنائیں اور اسے فائل کے طور پر محفوظ کریں **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > نوٹ کریں، آپ [options](https://onnx.ai/sklearn-onnx/parameterized.html) اپنی تبدیلی کی اسکرپٹ میں دے سکتے ہیں۔ اس صورت میں، ہم نے 'nocl' کو True اور 'zipmap' کو False دیا۔ چونکہ یہ درجہ بندی کا ماڈل ہے، اس لیے آپ ZipMap کو ہٹا سکتے ہیں، جو ڈکشنریوں کی فہرست بناتا ہے (جو ضروری نہیں). `nocl` اس سے مراد ماڈل میں کلاس کی معلومات شامل ہونا ہے۔ اسے سیٹ کرکے اپنے ماڈل کا حجم کم کریں `nocl` 'True' پر۔ 

اب پوری نوٹ بک چلانے سے Onnx ماڈل بنے گا اور اس فولڈر میں محفوظ ہو جائے گا۔

## اپنا ماڈل دیکھیں

Visual Studio Code میں Onnx ماڈل زیادہ واضح طور پر نظر نہیں آتے، لیکن ایک نہایت عمدہ مفت سافٹ ویئر موجود ہے جسے بہت سے محققین ماڈل دیکھنے اور اس بات کی تصدیق کے لیے استعمال کرتے ہیں کہ وہ درست طور پر بنا ہے۔ اسے ڈاؤن لوڈ کریں [Netron](https://github.com/lutzroeder/Netron) اور اپنی model.onnx فائل کھولیں۔ آپ اپنے سادہ ماڈل کا بصری خاکہ دیکھ سکتے ہیں، جس میں اس کے 380 اِن پٹس اور classifier درج ہیں:

![Netron کا بصری خاکہ](../../../../translated_images/ur/netron.a05f39410211915e.webp)

Netron اپنے ماڈلز دیکھنے کے لیے ایک مفید ٹول ہے۔

اب آپ اس عمدہ ماڈل کو ویب ایپ میں استعمال کرنے کے لیے تیار ہیں۔ آئیے ایک ایسی ایپ بناتے ہیں جو اس وقت کام آئے گی جب آپ فریج میں دیکھ کر یہ جاننے کی کوشش کریں گے کہ بچے ہوئے اجزا کے کون سے امتزاج سے کوئی خاص کھانا پکایا جا سکتا ہے، جیسا کہ آپ کے ماڈل نے تجویز کیا ہو۔

## تجویز دینے والی ویب ایپلی کیشن بنائیں

آپ اپنے ماڈل کو براہِ راست ویب ایپ میں استعمال کر سکتے ہیں۔ اس طرزِ تعمیر کی مدد سے آپ اسے مقامی طور پر، اور ضرورت پڑنے پر آف لائن بھی چلا سکتے ہیں۔ ایک `index.html` فائل اسی فولڈر میں بنائیں جہاں آپ نے اپنی `model.onnx` فائل محفوظ کی تھی۔

1. اس فائل میں _index.html_, درج ذیل مارک اپ شامل کریں:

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

1. اب، `body` ٹیگز کے اندر کام کرتے ہوئے، کچھ اجزا کی عکاسی کرنے والے چیک باکسز کی فہرست دکھانے کے لیے تھوڑا سا مارک اپ شامل کریں:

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

    غور کریں کہ ہر چیک باکس کو ایک قدر دی گئی ہے۔ یہ ڈیٹاسیٹ کے مطابق اس انڈیکس کو ظاہر کرتی ہے جہاں جزو موجود ہے۔ مثال کے طور پر، اس حروفِ تہجی کے مطابق فہرست میں Apple پانچویں کالم میں ہے، اس لیے اس کی قدر '4' ہے کیونکہ ہم گنتی 0 سے شروع کرتے ہیں۔ آپ [اجزا کی اسپریڈشیٹ](../../../../4-Classification/data/ingredient_indexes.csv) دیکھ کر کسی جزو کا انڈیکس معلوم کر سکتے ہیں۔

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. سب سے پہلے، درآمد کریں [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime آپ کے Onnx ماڈلز کو ہارڈویئر پلیٹ فارمز کی وسیع اقسام پر چلانے کے لیے استعمال ہوتا ہے؛ اس میں آپٹیمائزیشنز اور استعمال کے لیے ایک API بھی شامل ہے۔

1. Runtime شامل ہونے کے بعد، آپ اسے کال کر سکتے ہیں:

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

اس کوڈ میں کئی کام ہو رہے ہیں:

1. آپ نے 380 ممکنہ قدروں کی ایک صف بنائی (1 یا 0) یہ قدریں ماڈل کو استنباط کے لیے بھیجی جائیں گی، اس بات پر منحصر ہے کہ کسی جزو کا چیک باکس منتخب ہے یا نہیں۔
2. آپ نے چیک باکسز کی ایک صف اور یہ معلوم کرنے کا طریقہ بنایا کہ آیا انہیں منتخب کیا گیا تھا `init` ایک ایسے فنکشن میں جو ایپلی کیشن کے شروع ہونے پر کال ہوتا ہے۔ جب کوئی چیک باکس منتخب کیا جاتا ہے تو `ingredients` صف کو منتخب جزو کے مطابق تبدیل کیا جاتا ہے۔
3. آپ نے ایک `testCheckboxes` فنکشن بنایا جو جانچتا ہے کہ آیا کوئی چیک باکس منتخب کیا گیا ہے۔
4. آپ `startInference` فنکشن استعمال کرتے ہیں۔ بٹن دبانے پر، اگر کوئی چیک باکس منتخب ہو تو آپ استنباط شروع کرتے ہیں۔
5. استنباط کے عمل میں یہ شامل ہیں:
   1. ماڈل کو غیر ہم وقتی طور پر لوڈ کرنے کا انتظام کرنا
   2. ماڈل کو بھیجنے کے لیے Tensor ساخت بنانا
   3. ایسے 'feeds' بنانا جو آپ کے ماڈل کی تربیت کے وقت بنائے گئے `float_input` input کی عکاسی کریں (آپ اس نام کی تصدیق کے لیے Netron استعمال کر سکتے ہیں)
   4. یہ 'feeds' ماڈل کو بھیجنا اور جواب کا انتظار کرنا

## اپنی ایپلی کیشن کی جانچ کریں

Visual Studio Code میں اس فولڈر کے اندر ٹرمینل سیشن کھولیں جہاں آپ کی index.html فائل موجود ہے۔ یقینی بنائیں کہ آپ کے پاس [http-server](https://www.npmjs.com/package/http-server) عالمی سطح پر انسٹال ہے، اور کمانڈ پرامپٹ میں `http-server` لکھیں۔ localhost کھل جانا چاہیے اور آپ اپنی ویب ایپ دیکھ سکیں گے۔ مختلف اجزا کی بنیاد پر جانچیں کہ کون سا کھانا تجویز کیا جاتا ہے:

![اجزا کی ویب ایپ](../../../../translated_images/ur/web-app.4c76450cabe20036.webp)

مبارک ہو، آپ نے چند خانوں والی ایک 'تجویز' دینے والی ویب ایپ بنا لی ہے۔ اس نظام کو مزید بہتر بنانے کے لیے کچھ وقت نکالیں!
## 🚀چیلنج

آپ کی ویب ایپ بہت سادہ ہے، اس لیے [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ڈیٹا میں موجود اجزا اور ان کے انڈیکس استعمال کرکے اسے مزید بہتر بنائیں۔ کون سے ذائقوں کے امتزاج سے کوئی مخصوص قومی کھانا تیار ہو سکتا ہے؟

## [سبق کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## جائزہ اور خود مطالعہ

اس سبق میں کھانے کے اجزا کے لیے سفارش کا نظام بنانے کی افادیت کا صرف سرسری ذکر کیا گیا ہے، لیکن ML ایپلی کیشنز کا یہ شعبہ مثالوں سے بھرپور ہے۔ ان نظاموں کی تیاری کے بارے میں مزید پڑھیں:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## اسائنمنٹ 

[ایک نیا تجویز کنندہ بنائیں](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->