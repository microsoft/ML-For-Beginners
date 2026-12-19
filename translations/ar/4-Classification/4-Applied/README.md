# أنشئ تطبيق ويب للتوصية بالمأكولات

في هذا الدرس، ستنشئ نموذج تصنيف باستخدام بعض التقنيات التي تعلمتها في الدروس السابقة ومجموعة بيانات المأكولات الشهية المستخدمة طوال هذه السلسلة. بالإضافة إلى ذلك، ستنشئ تطبيق ويب صغيرًا يستخدم نموذجًا محفوظًا، مستفيدًا من بيئة تشغيل الويب الخاصة بـ Onnx.

من أكثر الاستخدامات العملية المفيدة للتعلم الآلي إنشاء أنظمة التوصية، ويمكنك اليوم اتخاذ الخطوة الأولى في هذا الاتجاه!

[![نقدم لكم تطبيق الويب هذا](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 انقر على الصورة أعلاه لمشاهدة فيديو: تبني Jen Looper تطبيق ويب باستخدام بيانات المأكولات المصنفة

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/25)

ستتعلم في هذا الدرس:

- كيفية إنشاء نموذج وحفظه بصيغة نموذج Onnx
- كيفية استخدام Netron لفحص النموذج
- كيفية استخدام نموذجك في تطبيق ويب للاستدلال

## أنشئ نموذجك

يُعد إنشاء أنظمة التعلم الآلي التطبيقي جزءًا مهمًا من الاستفادة من هذه التقنيات في أنظمة أعمالك. يمكنك استخدام النماذج ضمن تطبيقات الويب الخاصة بك (وبذلك تستخدمها في سياق غير متصل بالإنترنت عند الحاجة) باستخدام Onnx.

في [درس سابق](../../3-Web-App/1-Web-App/README.md)، أنشأت نموذج انحدار حول مشاهدات الأجسام الطائرة المجهولة، و"سلسلته"، واستخدمته في تطبيق Flask. هذه البنية مفيدة جدًا للتعرف عليها، لكنها تطبيق Python متكامل، وقد تتطلب احتياجاتك استخدام تطبيق JavaScript. 

في هذا الدرس، يمكنك إنشاء نظام أساسي للاستدلال قائم على JavaScript. لكن عليك أولًا تدريب نموذج وتحويله لاستخدامه مع Onnx.

## تمرين - تدريب نموذج تصنيف

أولًا، درّب نموذج تصنيف باستخدام مجموعة بيانات المأكولات المنقحة التي استخدمناها. 

1. ابدأ باستيراد المكتبات المفيدة:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    تحتاج إلى '[skl2onnx](https://onnx.ai/sklearn-onnx/)' للمساعدة في تحويل نموذج Scikit-learn إلى تنسيق Onnx.

1. بعد ذلك، تعامل مع بياناتك بالطريقة نفسها التي اتبعتها في الدروس السابقة، وذلك بقراءة ملف CSV باستخدام `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. أزل العمودين الأولين غير الضروريين واحفظ البيانات المتبقية باسم 'X':

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. احفظ التصنيفات باسم 'y':

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### ابدأ إجراءات التدريب

سنستخدم مكتبة 'SVC' التي تتميز بدقة جيدة.

1. استورد المكتبات المناسبة من Scikit-learn:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. افصل مجموعتي التدريب والاختبار مع الحفاظ على نسب الفئات، ثم وازن مجموعة التدريب فقط:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    قد يؤدي تطبيق SMOTE قبل التقسيم إلى تسرب المعلومات وتضخيم درجات التقييم. اترك مجموعة الاختبار دون تغيير: يجب أن تحتوي على وصفات أصلية فقط، بتوزيعها الطبيعي للفئات.

1. أنشئ نموذج تصنيف SVC كما فعلت في الدرس السابق:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. والآن، اختبر نموذجك باستدعاء `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. اطبع تقرير تصنيف للتحقق من جودة النموذج:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    فيما يلي مثال على تقرير لنتائج وصفات الاختبار الأصلية (قد تختلف النتائج باختلاف إصدارات المكتبات):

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

### حوّل نموذجك إلى Onnx

احرص على إجراء التحويل باستخدام رقم Tensor الصحيح. تحتوي مجموعة البيانات هذه على 380 مكونًا مدرجًا، لذا عليك تحديد هذا الرقم في `FloatTensorType`:

1. حوّل باستخدام رقم Tensor قدره 380.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. أنشئ onx واحفظه في ملف **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > لاحظ أنه يمكنك تمرير [الخيارات](https://onnx.ai/sklearn-onnx/parameterized.html) في نص التحويل البرمجي. في هذه الحالة، مررنا القيمة True إلى 'nocl' والقيمة False إلى 'zipmap'. وبما أن هذا نموذج تصنيف، فلديك خيار إزالة ZipMap الذي ينتج قائمة من القواميس (وهو أمر غير ضروري). `nocl` يشير إلى تضمين معلومات الفئات في النموذج. قلّل حجم نموذجك عن طريق تعيين `nocl` إلى 'True'. 

سيؤدي تشغيل دفتر الملاحظات بالكامل الآن إلى إنشاء نموذج Onnx وحفظه في هذا المجلد.

## اعرض نموذجك

لا تظهر نماذج Onnx بوضوح في Visual Studio Code، لكن هناك برنامجًا مجانيًا رائعًا يستخدمه كثير من الباحثين لتصور النموذج والتأكد من إنشائه على نحو صحيح. نزّل [Netron](https://github.com/lutzroeder/Netron) وافتح ملف model.onnx. يمكنك رؤية نموذجك البسيط معروضًا، ومدخلاته البالغ عددها 380 والمصنف مدرجين:

![تصور Netron](../../../../translated_images/ar/netron.a05f39410211915e.webp)

Netron أداة مفيدة لعرض نماذجك.

أنت الآن مستعد لاستخدام هذا النموذج الرائع في تطبيق ويب. لننشئ تطبيقًا سيكون مفيدًا عندما تنظر في ثلاجتك وتحاول معرفة مجموعات المكونات المتبقية التي يمكنك استخدامها لطهي طبق من مطبخ معين، وفقًا لما يحدده نموذجك.

## أنشئ تطبيق ويب للتوصية

يمكنك استخدام نموذجك مباشرةً في تطبيق ويب. تتيح لك هذه البنية أيضًا تشغيله محليًا، وحتى دون اتصال بالإنترنت عند الحاجة. ابدأ بإنشاء `index.html` في المجلد نفسه الذي حفظت فيه `model.onnx` ملف.

1. في هذا الملف _index.html_, أضف الترميز التالي:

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

1. والآن، ضمن وسوم `body` أضف بعض الترميز لإظهار قائمة من مربعات الاختيار التي تمثل بعض المكونات:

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

    لاحظ أن لكل مربع اختيار قيمة. وهي تمثل الفهرس الذي يظهر فيه المكون وفقًا لمجموعة البيانات. فعلى سبيل المثال، يحتل التفاح العمود الخامس في هذه القائمة الأبجدية، لذا تكون قيمته '4' لأن العد يبدأ من 0. يمكنك الرجوع إلى [جدول بيانات المكونات](../../../../4-Classification/data/ingredient_indexes.csv) لمعرفة فهرس أي مكون.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. أولًا، استورد [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > يُستخدم Onnx Runtime لتمكين تشغيل نماذج Onnx على نطاق واسع من الأنظمة الأساسية للأجهزة، مع توفير التحسينات وواجهة برمجية للاستخدام.

1. بعد إعداد Runtime، يمكنك استدعاءه:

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

تحدث عدة أمور في هذا الرمز:

1. أنشأت مصفوفة تحتوي على 380 قيمة ممكنة (1 أو 0) ليتم تعيينها وإرسالها إلى النموذج للاستدلال، حسب تحديد مربع اختيار المكون من عدمه.
2. أنشأت مصفوفة من مربعات الاختيار وطريقة لتحديد ما إذا كان قد تم تحديدها في `init` دالة تُستدعى عند بدء التطبيق. عند تحديد مربع اختيار، تتغير المصفوفة `ingredients` لتعكس المكون المختار.
3. أنشأت `testCheckboxes` دالة تتحقق مما إذا كان قد تم تحديد أي مربع اختيار.
4. تستخدم `startInference` دالة عند الضغط على الزر، وإذا تم تحديد أي مربع اختيار، تبدأ عملية الاستدلال.
5. يتضمن إجراء الاستدلال ما يلي:
   1. إعداد تحميل غير متزامن للنموذج
   2. إنشاء بنية Tensor لإرسالها إلى النموذج
   3. إنشاء «تغذيات» تعكس `float_input` المدخلات التي أنشأتها عند تدريب نموذجك (يمكنك استخدام Netron للتحقق من هذا الاسم)
   4. إرسال هذه «التغذيات» إلى النموذج وانتظار استجابة

## اختبر تطبيقك

افتح جلسة طرفية في Visual Studio Code ضمن المجلد الذي يوجد فيه ملف index.html. تأكد من أنك قد [http-server](https://www.npmjs.com/package/http-server) ثبتّه على مستوى النظام، ثم اكتب `http-server` في المحث. ينبغي أن تفتح صفحة localhost ويمكنك حينها عرض تطبيق الويب. تحقق من المطبخ الموصى به بناءً على مكونات مختلفة:

![تطبيق الويب للمكونات](../../../../translated_images/ar/web-app.4c76450cabe20036.webp)

تهانينا، لقد أنشأت تطبيق ويب «للتوصية» يضم بضعة حقول. خصص بعض الوقت لتطوير هذا النظام!
## 🚀تحدٍّ

تطبيق الويب بسيط جدًا، لذا واصل تطويره باستخدام المكونات وفهارسها من [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) البيانات. ما مجموعات النكهات التي تصلح لإعداد طبق وطني معين؟

## [اختبار ما بعد الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## مراجعة ودراسة ذاتية

تناول هذا الدرس بإيجاز فائدة إنشاء نظام للتوصية بمكونات الطعام، لكن هذا المجال من تطبيقات التعلم الآلي غني جدًا بالأمثلة. اقرأ المزيد عن كيفية إنشاء هذه الأنظمة:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## الواجب 

[أنشئ نظام توصية جديدًا](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->