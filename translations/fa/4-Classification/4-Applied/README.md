# ساخت یک برنامهٔ وب برای پیشنهاد غذا

در این درس، با استفاده از برخی تکنیک‌هایی که در درس‌های پیشین آموخته‌اید و مجموعه‌دادهٔ خوشمزهٔ غذاهایی که در سراسر این مجموعه استفاده شده است، یک مدل طبقه‌بندی می‌سازید. علاوه بر این، یک برنامهٔ وب کوچک می‌سازید تا از یک مدل ذخیره‌شده با استفاده از محیط اجرای وب Onnx بهره ببرید.

یکی از کاربردهای عملی و بسیار سودمند یادگیری ماشین، ساخت سیستم‌های پیشنهاددهنده است و امروز می‌توانید نخستین گام را در این مسیر بردارید!

[![معرفی این برنامهٔ وب](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 برای تماشای ویدئو روی تصویر بالا کلیک کنید: جن لوپر با استفاده از داده‌های طبقه‌بندی‌شدهٔ غذا، یک برنامهٔ وب می‌سازد

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/25)

در این درس یاد می‌گیرید:

- چگونه یک مدل بسازید و آن را به‌صورت مدل Onnx ذخیره کنید
- چگونه از Netron برای بررسی مدل استفاده کنید
- چگونه از مدل خود در یک برنامهٔ وب برای استنتاج استفاده کنید

## ساخت مدل

ساخت سیستم‌های یادگیری ماشین کاربردی، بخش مهمی از بهره‌گیری از این فناوری‌ها در سیستم‌های کسب‌وکار شماست. می‌توانید از مدل‌ها در برنامه‌های وب خود استفاده کنید (و در صورت نیاز، بدین‌ترتیب از آن‌ها به‌صورت آفلاین بهره ببرید) با استفاده از Onnx.

در یک [درس پیشین](../../3-Web-App/1-Web-App/README.md)، یک مدل رگرسیون دربارهٔ مشاهدهٔ بشقاب‌پرنده‌ها ساختید، آن را «ترشی‌گذاری» کردید و در یک برنامهٔ Flask به کار بردید. آشنایی با این معماری بسیار مفید است، اما این یک برنامهٔ تمام‌پشتهٔ Python است و ممکن است نیاز داشته باشید از یک برنامهٔ JavaScript استفاده کنید. 

در این درس می‌توانید یک سیستم پایهٔ مبتنی بر JavaScript برای استنتاج بسازید. اما ابتدا باید یک مدل آموزش دهید و آن را برای استفاده با Onnx تبدیل کنید.

## تمرین - آموزش مدل طبقه‌بندی

ابتدا با استفاده از مجموعه‌دادهٔ پاک‌سازی‌شدهٔ غذاهایی که به کار بردیم، یک مدل طبقه‌بندی آموزش دهید. 

1. کار را با واردکردن کتابخانه‌های مفید آغاز کنید:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    برای این کار به «[skl2onnx](https://onnx.ai/sklearn-onnx/)» نیاز دارید تا مدل Scikit-learn خود را به قالب Onnx تبدیل کنید.

1. سپس، داده‌های خود را همان‌طور که در درس‌های پیشین انجام دادید، با خواندن یک فایل CSV پردازش کنید؛ از `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. دو ستون غیرضروری نخست را حذف کنید و داده‌های باقی‌مانده را به‌صورت «X» ذخیره کنید:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. برچسب‌ها را به‌صورت «y» ذخیره کنید:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### آغاز روند آموزش

از کتابخانهٔ «SVC» استفاده می‌کنیم که دقت خوبی دارد.

1. کتابخانه‌های مناسب را از Scikit-learn وارد کنید:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. مجموعه‌های آموزش و آزمون را جدا کنید، نسبت کلاس‌ها را حفظ کنید و سپس فقط مجموعهٔ آموزش را متوازن کنید:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    اعمال SMOTE پیش از جداسازی می‌تواند باعث نشت اطلاعات و افزایش مصنوعی امتیازهای ارزیابی شود. مجموعهٔ آزمون را بدون تغییر نگه دارید: این مجموعه باید فقط شامل دستورهای غذایی اصلی و توزیع طبیعی کلاس‌های آن‌ها باشد.

1. همان‌طور که در درس پیشین انجام دادید، یک مدل طبقه‌بندی SVC بسازید:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. حالا مدل خود را با فراخوانیِ `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. یک گزارش طبقه‌بندی چاپ کنید تا کیفیت مدل را بررسی کنید:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    نمونه‌ای از گزارش برای دستورهای غذایی اصلی مجموعهٔ آزمون (نتایج ممکن است بسته به نسخهٔ کتابخانه‌ها متفاوت باشند):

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

### تبدیل مدل به Onnx

مطمئن شوید که تبدیل را با شمارهٔ Tensor مناسب انجام می‌دهید. این مجموعه‌داده ۳۸۰ مادهٔ اولیهٔ فهرست‌شده دارد، بنابراین باید این عدد را در `FloatTensorType`:

1. با شمارهٔ Tensor برابر با ۳۸۰ تبدیل کنید.

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx را بسازید و در فایلی ذخیره کنید **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > توجه داشته باشید که می‌توانید هنگام تبدیل، [گزینه‌ها](https://onnx.ai/sklearn-onnx/parameterized.html) را در اسکریپت تبدیل خود وارد کنید. در اینجا، مقدار «nocl» را True و مقدار «zipmap» را False قرار دادیم. از آنجا که این یک مدل طبقه‌بندی است، می‌توانید ZipMap را که فهرستی از دیکشنری‌ها تولید می‌کند حذف کنید (ضروری نیست). `nocl` به گنجاندن اطلاعات کلاس در مدل اشاره دارد. با تنظیم `nocl` روی «True»، اندازهٔ مدل را کاهش دهید. 

اجرای کل دفترچهٔ یادداشت، اکنون یک مدل Onnx می‌سازد و آن را در این پوشه ذخیره می‌کند.

## مشاهدهٔ مدل

مدل‌های Onnx در Visual Studio Code چندان قابل مشاهده نیستند، اما نرم‌افزار رایگان بسیار خوبی وجود دارد که پژوهشگران بسیاری برای نمایش مدل و اطمینان از ساخته‌شدن درست آن از آن استفاده می‌کنند. دانلود کنید [Netron](https://github.com/lutzroeder/Netron) و فایل model.onnx خود را باز کنید. می‌توانید مدل سادهٔ خود را به‌صورت تصویری ببینید که ۳۸۰ ورودی و یک طبقه‌بند را نشان می‌دهد:

![نمای Netron](../../../../translated_images/fa/netron.a05f39410211915e.webp)

Netron ابزار مفیدی برای مشاهدهٔ مدل‌های شماست.

حالا آماده‌اید تا از این مدل جالب در یک برنامهٔ وب استفاده کنید. بیایید برنامه‌ای بسازیم که هنگام جست‌وجو در یخچال و تلاش برای یافتن ترکیبی از مواد اولیهٔ باقی‌مانده برای پخت یک غذای مشخص، به کارتان بیاید؛ مدلی که مشخص می‌کند چه غذایی می‌توانید بپزید.

## ساخت یک برنامهٔ وب پیشنهاددهنده

می‌توانید مستقیماً در یک برنامهٔ وب از مدل خود استفاده کنید. این معماری همچنین امکان اجرای محلی و حتی آفلاین آن را در صورت نیاز فراهم می‌کند. ابتدا یک فایل `index.html` در همان پوشه‌ای ایجاد کنید که فایل `model.onnx` خود را در آن ذخیره کرده‌اید.

1. در این فایل، _index.html_, نشانه‌گذاری زیر را اضافه کنید:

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

1. حالا درون برچسب‌های `body` ، کمی نشانه‌گذاری اضافه کنید تا فهرستی از کادرهای انتخاب برای برخی مواد اولیه نمایش داده شود:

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

    دقت کنید که برای هر کادر انتخاب، یک مقدار تعیین شده است. این مقدار نشان‌دهندهٔ شاخصی است که مادهٔ اولیه در مجموعه‌داده دارد. برای مثال، سیب در این فهرست الفبایی در ستون پنجم قرار دارد، پس مقدار آن «4» است؛ زیرا شمارش را از 0 آغاز می‌کنیم. برای یافتن شاخص هر مادهٔ اولیه می‌توانید به [صفحه‌گستردهٔ مواد اولیه](../../../../4-Classification/data/ingredient_indexes.csv) مراجعه کنید.

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. ابتدا، [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > از Onnx Runtime برای اجرای مدل‌های Onnx روی طیف گسترده‌ای از پلتفرم‌های سخت‌افزاری استفاده می‌شود؛ این ابزار شامل بهینه‌سازی‌ها و یک API برای استفاده نیز هست.

1. پس از آماده‌شدن Runtime، می‌توانید آن را فراخوانی کنید:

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

در این کد، چند کار انجام می‌شود:

1. آرایه‌ای با ۳۸۰ مقدار ممکن ایجاد کردید (۱ یا ۰) تا بر اساس انتخاب‌شدن یا نشدن کادر انتخاب یک مادهٔ اولیه، تنظیم شود و برای استنتاج به مدل فرستاده شود.
2. آرایه‌ای از کادرهای انتخاب ایجاد کردید و راهی برای تشخیص انتخاب‌شدن آن‌ها در یک `init` تابع که هنگام آغاز برنامه فراخوانی می‌شود. وقتی کادری انتخاب می‌شود، آرایهٔ `ingredients` تغییر می‌کند تا مادهٔ اولیهٔ انتخاب‌شده را بازتاب دهد.
3. یک `testCheckboxes` تابع ایجاد کردید که بررسی می‌کند آیا کادری انتخاب شده است یا نه.
4. از تابع `startInference` هنگام فشردن دکمه استفاده می‌کنید و اگر کادری انتخاب شده باشد، استنتاج را آغاز می‌کنید.
5. روال استنتاج شامل این موارد است:
   1. تنظیم بارگذاری ناهمگام مدل
   2. ایجاد ساختار Tensor برای ارسال به مدل
   3. ایجاد «feeds» که بازتاب‌دهندهٔ `float_input` ورودی‌ای است که هنگام آموزش مدل خود ایجاد کردید (می‌توانید از Netron برای بررسی نام آن استفاده کنید)
   4. ارسال این «feeds» به مدل و انتظار برای دریافت پاسخ

## آزمایش برنامهٔ خود

یک نشست ترمینال در Visual Studio Code و در پوشه‌ای باز کنید که فایل index.html شما در آن قرار دارد. مطمئن شوید که [http-server](https://www.npmjs.com/package/http-server) به‌صورت سراسری نصب شده است، سپس در اعلان فرمان، `http-server` را وارد کنید. باید یک localhost باز شود و بتوانید برنامهٔ وب خود را ببینید. با مواد اولیهٔ گوناگون بررسی کنید که چه غذایی پیشنهاد می‌شود:

![برنامهٔ وب مواد اولیه](../../../../translated_images/fa/web-app.4c76450cabe20036.webp)

تبریک! یک برنامهٔ وب «پیشنهاددهنده» با چند فیلد ساخته‌اید. کمی وقت بگذارید و این سیستم را گسترش دهید!
## 🚀چالش

برنامهٔ وب شما بسیار ساده است، پس با استفاده از مواد اولیه و شاخص‌های آن‌ها در [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) داده‌ها، آن را گسترش دهید. چه ترکیب‌هایی از طعم‌ها برای تهیهٔ یک غذای ملی مشخص مناسب‌اند؟

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## مرور و مطالعهٔ بیشتر

در این درس فقط به کاربرد ساخت یک سیستم پیشنهاددهنده برای مواد اولیهٔ غذا پرداختیم، اما این حوزه از کاربردهای یادگیری ماشین سرشار از نمونه‌های گوناگون است. برای آشنایی بیشتر با چگونگی ساخت این سیستم‌ها، مطالب بیشتری بخوانید:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## تکلیف 

[یک پیشنهاددهندهٔ جدید بسازید](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->