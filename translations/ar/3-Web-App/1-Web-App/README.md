# إنشاء تطبيق ويب لاستخدام نموذج تعلّم آلي

في هذا الدرس، ستدرّب نموذج تعلّم آلي على مجموعة بيانات من عالم آخر: _مشاهدات الأجسام الطائرة المجهولة خلال القرن الماضي_, المستمدة من قاعدة بيانات NUFORC.

ستتعلّم:

- كيفية حفظ نموذج مدرّب باستخدام Pickle
- كيفية استخدام ذلك النموذج في تطبيق Flask

سنواصل استخدام دفاتر الملاحظات لتنظيف البيانات وتدريب نموذجنا، ولكن يمكنك المضي خطوة أبعد واستكشاف استخدام نموذج «في الميدان»، إن صحّ التعبير: في تطبيق ويب.

للقيام بذلك، ستحتاج إلى إنشاء تطبيق ويب باستخدام Flask.

## [اختبار ما قبل المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## إنشاء تطبيق

هناك عدة طرق لإنشاء تطبيقات ويب لاستخدام نماذج تعلّم الآلة. قد تؤثر بنية الويب لديك في طريقة تدريب النموذج. تخيّل أنك تعمل في شركة درّبت فيها مجموعة علوم البيانات نموذجًا تريد منك استخدامه في تطبيق.

### اعتبارات

هناك العديد من الأسئلة التي عليك طرحها:

- **هل هو تطبيق ويب أم تطبيق جوّال?** إذا كنت تنشئ تطبيقًا جوّالًا أو تحتاج إلى استخدام النموذج في سياق إنترنت الأشياء، فيمكنك استخدام [TensorFlow Lite](https://www.tensorflow.org/lite/) واستخدام النموذج في تطبيق Android أو iOS.
- **أين سيُستضاف النموذج?** في السحابة أم محليًا؟
- **دعم العمل دون اتصال.** هل يجب أن يعمل التطبيق دون اتصال؟
- **ما التقنية المستخدمة لتدريب النموذج?** قد تؤثر التقنية المختارة في الأدوات التي تحتاج إلى استخدامها.
    - **استخدام TensorFlow.** إذا كنت تدرّب نموذجًا باستخدام TensorFlow، على سبيل المثال، فإن منظومته تتيح تحويل نموذج TensorFlow لاستخدامه في تطبيق ويب عبر [TensorFlow.js](https://www.tensorflow.org/js/).
    - **استخدام PyTorch.** إذا كنت تنشئ نموذجًا باستخدام مكتبة مثل [PyTorch](https://pytorch.org/)، فلديك خيار تصديره بتنسيق [ONNX](https://onnx.ai/) (تبادل الشبكات العصبية المفتوح) لاستخدامه في تطبيقات ويب JavaScript التي يمكنها استخدام [Onnx Runtime](https://www.onnxruntime.ai/). سيُستكشف هذا الخيار في درس مستقبلي لنموذج مدرّب باستخدام Scikit-learn.
    - **استخدام Lobe.ai أو Azure Custom Vision.** إذا كنت تستخدم نظام تعلّم آلي برمجيًا كخدمة ((Software as a Service)) مثل [Lobe.ai](https://lobe.ai/) أو [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) لتدريب نموذج، فإن هذا النوع من البرامج يوفّر طرقًا لتصدير النموذج إلى منصات عديدة، بما في ذلك إنشاء واجهة API مخصصة يمكن لتطبيقك المتصل بالإنترنت الاستعلام عنها عبر السحابة.

يمكنك أيضًا إنشاء تطبيق ويب كامل باستخدام Flask، بحيث يكون قادرًا على تدريب النموذج نفسه في متصفح الويب. ويمكن القيام بذلك أيضًا باستخدام TensorFlow.js في سياق JavaScript.

لأغراضنا، وبما أننا عملنا باستخدام دفاتر ملاحظات مبنية على Python، فلنستكشف الخطوات اللازمة لتصدير نموذج مدرّب من دفتر كهذا إلى تنسيق يمكن لتطبيق ويب مبني بـPython قراءته.

## الأدوات

لهذه المهمة، تحتاج إلى أداتين: Flask وPickle، وكلتاهما تعملان على Python.

✅ ما هو [Flask](https://palletsprojects.com/p/flask/)؟ يوفّر Flask، الذي وصفه مطوّروه بأنه «إطار عمل مصغّر»، الميزات الأساسية لأطر عمل الويب باستخدام Python ومحرك قوالب لإنشاء صفحات الويب. ألقِ نظرة على [وحدة التعلّم هذه](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) للتدرّب على إنشاء التطبيقات باستخدام Flask.

✅ ما هو [Pickle](https://docs.python.org/3/library/pickle.html)؟ Pickle 🥒 وحدة في Python تقوم بتسلسل بنية كائنات Python وإلغاء تسلسلها. عندما تحفظ نموذجًا باستخدام Pickle، فإنك تسلسل بنيته أو تسطّحها لاستخدامها على الويب. توخَّ الحذر: Pickle ليس آمنًا بطبيعته، لذا كن حذرًا إذا طُلب منك إلغاء تسلسل ملف. امتداد الملف المحفوظ باستخدام Pickle هو `.pkl`.

## تمرين - تنظيف بياناتك

ستستخدم في هذا الدرس بيانات من 80,000 مشاهدة للأجسام الطائرة المجهولة، جمعتها [NUFORC](https://nuforc.org) (المركز الوطني للإبلاغ عن الأجسام الطائرة المجهولة). تتضمن هذه البيانات أوصافًا مثيرة للاهتمام لمشاهدات الأجسام الطائرة المجهولة، مثلًا:

- **وصف طويل كمثال.** «يخرج رجل من شعاع ضوء يسطع على حقل عشبي ليلًا، ثم يركض باتجاه موقف سيارات شركة Texas Instruments».
- **وصف قصير كمثال.** «طاردتنا الأضواء».

يتضمن جدول البيانات [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) أعمدةً عن `city`, `state` و `country` مكان حدوث المشاهدة، و `shape` الجسم، و `latitude` و `longitude`.

في دفتر الملاحظات الفارغ [notebook](notebook.ipynb) المضمّن في هذا الدرس:

1. import `pandas`, `matplotlib`، و `numpy` كما فعلت في الدروس السابقة، واستورد جدول بيانات الأجسام الطائرة المجهولة. يمكنك الاطلاع على عينة من مجموعة البيانات:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. حوّل بيانات الأجسام الطائرة المجهولة إلى إطار بيانات صغير بعناوين جديدة. تحقّق من القيم الفريدة في الحقل `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. يمكنك الآن تقليل كمية البيانات التي علينا التعامل معها بحذف أي قيم فارغة واستيراد المشاهدات التي تتراوح مدتها بين ثانية واحدة و60 ثانية فقط:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. استورد مكتبة `LabelEncoder` من Scikit-learn لتحويل القيم النصية الخاصة بالدول إلى أرقام:

    ✅ يرمّز LabelEncoder البيانات أبجديًا

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    ينبغي أن تبدو بياناتك كما يلي:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## تمرين - إنشاء نموذجك

يمكنك الآن الاستعداد لتدريب نموذج بتقسيم البيانات إلى مجموعتي التدريب والاختبار.

1. حدّد الميزات الثلاث التي تريد التدريب عليها بوصفها متجه X، وسيكون المتجه y هو `Country`. ستحتاج إلى إدخال `Seconds`, `Latitude` و `Longitude` لإرجاع معرّف الدولة.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. درّب نموذجك باستخدام الانحدار اللوجستي:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

الدقة ليست سيئة **((نحو 95%))**, وهو أمر غير مفاجئ، إذ إن `Country` و `Latitude/Longitude` مرتبطان.

النموذج الذي أنشأته ليس ثوريًا جدًا، إذ ينبغي أن تتمكن من استنتاج `Country` من `Latitude` و `Longitude`، لكنه تدريب جيد على استخدام بيانات خام نظّفتها وصدّرتها، ثم استخدام هذا النموذج في تطبيق ويب.

## تمرين - احفظ نموذجك باستخدام Pickle

حان الآن وقت _حفظ_ نموذجك باستخدام Pickle! يمكنك فعل ذلك ببضعة أسطر من التعليمات البرمجية. بعد _حفظه باستخدام Pickle_, حمّل النموذج المحفوظ باستخدام Pickle واختبره باستخدام مصفوفة بيانات نموذجية تتضمن قيمًا للثواني وخط العرض وخط الطول،

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

يعيد النموذج **'3'**, وهو رمز الدولة للمملكة المتحدة. يا للعجب! 👽

لا تحمّل إلا ملف Pickle أنشأته بنفسك أو حصلت عليه من مصدر موثوق: فقد يؤدي تحميل ملف Pickle إلى تنفيذ تعليمات Python البرمجية. درّب النموذج واحفظه في بيئة Python نفسها التي تستخدمها مع Flask حتى تتطابق إصدارات المكتبات.

> **اجعل هذا مثالًا تعليميًا محليًا.** يضبط التطبيق `debug=False`، لكن خادم التطوير المضمّن في Flask مخصّص للتدريب المحلي، وليس للإنتاج. لا تعرضه كخدمة عامة؛ وللنشر، اتبع [إرشادات Flask للإنتاج](https://flask.palletsprojects.com/en/stable/deploying/).

## تمرين - إنشاء تطبيق Flask

يمكنك الآن إنشاء تطبيق Flask لاستدعاء نموذجك وإرجاع نتائج مشابهة، ولكن بطريقة أجمل بصريًا.

1. ابدأ بإنشاء مجلد باسم **web-app** بجوار ملف _notebook.ipynb_ الذي يوجد فيه ملف _ufo-model.pkl_ .

1. أنشئ في ذلك المجلد ثلاثة مجلدات أخرى: **static**, وبداخله مجلد **css** ، وداخل هذا المجلد **templates**. ينبغي أن يكون لديك الآن الملفات والمجلدات التالية:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ راجع مجلد الحل للاطلاع على شكل التطبيق بعد اكتماله

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. أول ملف ينبغي إنشاؤه في مجلد _web-app_ هو ملف **requirements.txt** . وكما هو الحال مع _package.json_ في تطبيق JavaScript، يسرد هذا الملف التبعيات التي يحتاج إليها التطبيق. أضف الأسطر التالية إلى **requirements.txt** :

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. شغّل هذا الملف الآن بالانتقال إلى _web-app_:

    ```bash
    cd web-app
    ```

1. اكتب في الطرفية `pip install`لتثبيت المكتبات المدرجة في _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. أنت الآن جاهز لإنشاء ثلاثة ملفات أخرى لإكمال التطبيق:

    1. أنشئ **app.py** في المجلد الجذر.
    2. أنشئ **index.html** في مجلد _templates_ .
    3. أنشئ **styles.css** في مجلد _static/css_ .

1. أضف بعض التنسيقات إلى ملف _styles.css_ :

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. بعد ذلك، أكمِل ملف _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    ألقِ نظرة على استخدام القوالب في هذا الملف. لاحظ صياغة «الشوارب» حول المتغيرات التي سيوفّرها التطبيق، مثل نص التنبؤ: `{{}}`. ويوجد أيضًا نموذج يرسل تنبؤًا إلى المسار `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. في الملف `app.py` أضف:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 نصيحة: اترك وضع التصحيح معطّلًا في هذا المثال. خادم Flask المضمّن مخصّص للتعلّم المحلي، وليس للاستضافة الإنتاجية.

إذا شغّلت `python app.py` أو `python3 app.py` ، فسيبدأ خادم الويب محليًا، ويمكنك ملء نموذج قصير للحصول على إجابة عن سؤالك الملحّ حول الأماكن التي شوهدت فيها الأجسام الطائرة المجهولة!

قبل القيام بذلك، ألقِ نظرة على أجزاء `app.py`:

1. أولًا، تُحمّل التبعيات ويبدأ التطبيق.
1. ثم يُستورد النموذج.
1. بعد ذلك، يُعرض index.html على المسار الرئيسي.

على المسار `/predict` ، تحدث عدة أمور عند إرسال النموذج:

1. يتحقق التطبيق من أن النموذج يحتوي على قيمة واحدة بالضبط لكل حقل مسمّى. يجب أن تتراوح الثواني بين 1 و60، بما يتوافق مع بيانات التدريب؛ ويجب أن يتراوح خط العرض بين -90 و90 درجة، وخط الطول بين -180 و180 درجة. تُقبل القيم العشرية. أما القيم المفقودة أو الإضافية أو المكررة أو غير الرقمية أو غير المحدودة أو الخارجة عن النطاق، فتعيد النموذج مع توضيح وحالة HTTP `400` (طلب غير صالح).
1. تُدرج القيم الصحيحة في إطار بيانات من صف واحد، مع أسماء الأعمدة وترتيبها نفسيهما المستخدمين في بيانات التدريب: `Seconds`, `Latitude`, `Longitude`. لا يغيّر ترتيب الحقول المقدّمة في النموذج معنى الميزات.
2. تُعاد صياغة أسماء الدول التي نريد عرضها كنص مقروء اعتمادًا على رمز الدولة المتنبأ به، وتُرسل تلك القيمة إلى index.html لعرضها في القالب.

إن استخدام نموذج بهذه الطريقة، مع Flask ونموذج محفوظ باستخدام Pickle، أمر بسيط نسبيًا. وأصعب ما في الأمر هو فهم شكل البيانات التي ينبغي إرسالها إلى النموذج للحصول على تنبؤ. فذلك يعتمد كليًا على طريقة تدريب النموذج. يتطلب هذا النموذج إدخال ثلاث نقاط بيانات للحصول على تنبؤ.

للتحقق من المثال المكتمل، شغّل `python -m unittest discover -s solution/web-app -p test_app.py -v` من مجلد هذا الدرس. تنفّذ الاختبارات خلايا Python في دفتر الحل ضمن نسخة مؤقتة، وتنشئ نموذجًا خاصًا بها، وتتحقق من التنبؤات الصحيحة وترتيب الحقول والمدخلات غير الصالحة وموقع النموذج وإعداد التصحيح. وهي لا تستبدل نموذجك أو دفتر الملاحظات.

في بيئة مهنية، يمكنك أن ترى مدى أهمية التواصل الجيد بين من يدرّبون النموذج ومن يستخدمونه في تطبيق ويب أو تطبيق جوّال. أما في حالتنا، فالشخص واحد، وهو أنت!

---

## 🚀 التحدي

بدلاً من العمل في دفتر ملاحظات واستيراد النموذج إلى تطبيق Flask، يمكنك تدريب النموذج مباشرةً داخل تطبيق Flask! جرّب تحويل الشيفرة البرمجية بلغة Python في دفتر الملاحظات، ربما بعد تنظيف بياناتك، لتدريب النموذج من داخل التطبيق على مسار يُسمّى `train`. ما إيجابيات اتباع هذه الطريقة وسلبياته؟

## [اختبار ما بعد المحاضرة](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## المراجعة والتعلّم الذاتي

توجد طرق عديدة لبناء تطبيق ويب يستخدم نماذج تعلّم الآلة. أعدّ قائمة بالطرق التي يمكنك بها استخدام JavaScript أو Python لبناء تطبيق ويب يستفيد من تعلّم الآلة. فكّر في البنية: هل ينبغي أن يبقى النموذج داخل التطبيق أم يعمل في السحابة؟ وإذا كان الخيار الأخير، فكيف ستصل إليه؟ ارسم مخططًا معماريًا لحل ويب تطبيقي لتعلّم الآلة.

## الواجب

[جرّب نموذجًا مختلفًا](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->