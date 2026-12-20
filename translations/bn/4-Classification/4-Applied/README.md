# একটি কুইজিন রেকমেন্ডার ওয়েব অ্যাপ তৈরি করুন

এই পাঠে, আপনি আগের পাঠগুলোতে শেখা কিছু কৌশল এবং এই সিরিজে ব্যবহৃত সুস্বাদু খাবারের ডেটাসেট ব্যবহার করে একটি শ্রেণিবিন্যাস মডেল তৈরি করবেন। পাশাপাশি, সংরক্ষিত মডেলটি ব্যবহার করার জন্য Onnx-এর ওয়েব রানটাইম কাজে লাগিয়ে একটি ছোট ওয়েব অ্যাপ তৈরি করবেন।

মেশিন লার্নিংয়ের সবচেয়ে কার্যকর ব্যবহারগুলোর একটি হলো রেকমেন্ডেশন সিস্টেম তৈরি করা, আর আজই আপনি সেই পথে প্রথম পদক্ষেপ নিতে পারেন!

[![এই ওয়েব অ্যাপটি উপস্থাপন করা হচ্ছে](https://img.youtube.com/vi/17wdM9AHMfg/0.jpg)](https://youtu.be/17wdM9AHMfg "Applied ML")

> 🎥 ভিডিও দেখতে উপরের ছবিতে ক্লিক করুন: Jen Looper শ্রেণিবিন্যাস করা কুইজিন ডেটা ব্যবহার করে একটি ওয়েব অ্যাপ তৈরি করছেন

## [পাঠ-পূর্ব কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/25)

এই পাঠে আপনি শিখবেন:

- কীভাবে একটি মডেল তৈরি করে Onnx মডেল হিসেবে সংরক্ষণ করতে হয়
- মডেল পরীক্ষা করতে কীভাবে Netron ব্যবহার করতে হয়
- ইনফারেন্সের জন্য ওয়েব অ্যাপে কীভাবে আপনার মডেল ব্যবহার করতে হয়

## আপনার মডেল তৈরি করুন

আপনার ব্যবসায়িক সিস্টেমে এসব প্রযুক্তির সুবিধা কাজে লাগানোর একটি গুরুত্বপূর্ণ অংশ হলো ব্যবহারিক ML সিস্টেম তৈরি করা। আপনি আপনার ওয়েব অ্যাপ্লিকেশনের মধ্যে মডেল ব্যবহার করতে পারেন (এবং প্রয়োজন হলে এভাবে অফলাইন পরিবেশেও সেগুলো ব্যবহার করতে পারেন) Onnx ব্যবহার করে।

একটি [আগের পাঠে](../../3-Web-App/1-Web-App/README.md)আপনি UFO দেখার ঘটনা নিয়ে একটি Regression মডেল তৈরি করেছিলেন, সেটিকে "pickle" করেছিলেন এবং একটি Flask অ্যাপে ব্যবহার করেছিলেন। এই স্থাপত্য সম্পর্কে জানা খুবই কার্যকর, তবে এটি একটি পূর্ণাঙ্গ Python অ্যাপ; আর আপনার প্রয়োজনের মধ্যে JavaScript অ্যাপ্লিকেশন ব্যবহার করাও থাকতে পারে। 

এই পাঠে, আপনি ইনফারেন্সের জন্য একটি সাধারণ JavaScript-ভিত্তিক সিস্টেম তৈরি করতে পারেন। তবে প্রথমে আপনাকে একটি মডেল প্রশিক্ষণ দিয়ে Onnx-এর সঙ্গে ব্যবহারের জন্য রূপান্তর করতে হবে।

## অনুশীলন - শ্রেণিবিন্যাস মডেল প্রশিক্ষণ

প্রথমে, আমাদের ব্যবহৃত পরিষ্কার করা কুইজিন ডেটাসেট দিয়ে একটি শ্রেণিবিন্যাস মডেল প্রশিক্ষণ দিন। 

1. দরকারি লাইব্রেরিগুলো ইমপোর্ট করে শুরু করুন:

    ```python
    !pip install skl2onnx
    import pandas as pd 
    ```

    আপনার দরকার '[skl2onnx](https://onnx.ai/sklearn-onnx/)' যাতে আপনার Scikit-learn মডেলকে Onnx ফরম্যাটে রূপান্তর করা যায়।

1. এরপর, আগের পাঠগুলোর মতোই CSV ফাইল পড়ে আপনার ডেটা নিয়ে কাজ করুন `read_csv()`:

    ```python
    data = pd.read_csv('../data/cleaned_cuisines.csv')
    data.head()
    ```

1. প্রথম দুটি অপ্রয়োজনীয় কলাম সরিয়ে বাকি ডেটা 'X' হিসেবে সংরক্ষণ করুন:

    ```python
    X = data.iloc[:,2:]
    X.head()
    ```

1. লেবেলগুলো 'y' হিসেবে সংরক্ষণ করুন:

    ```python
    y = data[['cuisine']]
    y.head()
    
    ```

### প্রশিক্ষণ প্রক্রিয়া শুরু করুন

আমরা 'SVC' লাইব্রেরি ব্যবহার করব, যার নির্ভুলতা ভালো।

1. Scikit-learn থেকে উপযুক্ত লাইব্রেরিগুলো ইমপোর্ট করুন:

    ```python
    from sklearn.model_selection import train_test_split
    from sklearn.svm import SVC
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report
    ```

1. শ্রেণির অনুপাত অক্ষুণ্ণ রেখে প্রশিক্ষণ ও পরীক্ষার সেট আলাদা করুন, তারপর শুধু প্রশিক্ষণ সেটের ভারসাম্য ঠিক করুন:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

    বিভাজনের আগে SMOTE প্রয়োগ করলে তথ্য ফাঁস হতে পারে এবং মূল্যায়নের স্কোর কৃত্রিমভাবে বেড়ে যেতে পারে। পরীক্ষার সেট অপরিবর্তিত রাখুন: এতে স্বাভাবিক শ্রেণি-বণ্টনসহ শুধু আসল রেসিপিগুলো থাকা উচিত।

1. আগের পাঠের মতো একটি SVC শ্রেণিবিন্যাস মডেল তৈরি করুন:

    ```python
    model = SVC(kernel='linear', C=10, probability=True,random_state=0)
    model.fit(X_train,y_train.values.ravel())
    ```

1. এবার আপনার মডেল পরীক্ষা করুন, কল করুন `predict()`:

    ```python
    y_pred = model.predict(X_test)
    ```

1. মডেলের গুণমান যাচাই করতে একটি শ্রেণিবিন্যাস প্রতিবেদন প্রিন্ট করুন:

    ```python
    print(classification_report(y_test,y_pred))
    ```

    আসল পরীক্ষার রেসিপিগুলোর ওপর একটি নমুনা প্রতিবেদন এখানে দেওয়া হলো (লাইব্রেরির সংস্করণভেদে ফলাফল ভিন্ন হতে পারে):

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

### আপনার মডেলকে Onnx-এ রূপান্তর করুন

সঠিক Tensor সংখ্যা দিয়ে রূপান্তর করতে ভুলবেন না। এই ডেটাসেটে 380টি উপাদান তালিকাভুক্ত আছে, তাই আপনাকে সেই সংখ্যাটি উল্লেখ করতে হবে `FloatTensorType`:

1. 380 Tensor সংখ্যা ব্যবহার করে রূপান্তর করুন।

    ```python
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    
    initial_type = [('float_input', FloatTensorType([None, 380]))]
    options = {id(model): {'nocl': True, 'zipmap': False}}
    ```

1. onx তৈরি করে একটি ফাইল হিসেবে সংরক্ষণ করুন **model.onnx**:

    ```python
    onx = convert_sklearn(model, initial_types=initial_type, options=options)
    with open("./model.onnx", "wb") as f:
        f.write(onx.SerializeToString())
    ```

    > মনে রাখবেন, আপনি [options](https://onnx.ai/sklearn-onnx/parameterized.html) আপনার রূপান্তর স্ক্রিপ্টে দিতে পারেন। এ ক্ষেত্রে, আমরা 'nocl'-কে True এবং 'zipmap'-কে False দিয়েছি। এটি একটি শ্রেণিবিন্যাস মডেল হওয়ায়, অভিধানের তালিকা তৈরি করে এমন ZipMap সরিয়ে ফেলার বিকল্প আপনার আছে (যা প্রয়োজনীয় নয়). `nocl` এর মাধ্যমে মডেলে শ্রেণির তথ্য অন্তর্ভুক্ত করা বোঝায়। সেটিকে `nocl` 'True' করে আপনার মডেলের আকার কমান। 

এখন পুরো নোটবুক চালালে একটি Onnx মডেল তৈরি হবে এবং এই ফোল্ডারে সংরক্ষিত হবে।

## আপনার মডেল দেখুন

Visual Studio Code-এ Onnx মডেল খুব একটা দেখা যায় না, তবে মডেলটি সঠিকভাবে তৈরি হয়েছে কি না তা দেখার জন্য অনেক গবেষক একটি খুব ভালো বিনামূল্যের সফটওয়্যার ব্যবহার করেন। ডাউনলোড করুন [Netron](https://github.com/lutzroeder/Netron) এবং আপনার model.onnx ফাইলটি খুলুন। 380টি ইনপুট ও শ্রেণিবিন্যাসকারীসহ আপনার সাধারণ মডেলটি দৃশ্যমান হবে:

![Netron-এর দৃশ্য](../../../../translated_images/bn/netron.a05f39410211915e.webp)

আপনার মডেল দেখতে Netron একটি কার্যকর টুল।

এখন এই চমৎকার মডেলটি ওয়েব অ্যাপে ব্যবহার করার জন্য আপনি প্রস্তুত। এমন একটি অ্যাপ তৈরি করা যাক, যা ফ্রিজে থাকা অবশিষ্ট উপাদানগুলোর কোন সমন্বয় দিয়ে আপনার মডেল নির্ধারিত কোনো একটি কুইজিন রান্না করা যায়, তা বুঝতে কাজে আসবে।

## একটি রেকমেন্ডার ওয়েব অ্যাপ্লিকেশন তৈরি করুন

আপনি আপনার মডেল সরাসরি ওয়েব অ্যাপে ব্যবহার করতে পারেন। এই স্থাপত্যের সাহায্যে এটি স্থানীয়ভাবে, এমনকি প্রয়োজন হলে অফলাইনেও চালানো যায়। একই ফোল্ডারে একটি `index.html` ফাইল তৈরি করে শুরু করুন, যেখানে আপনি আপনার `model.onnx` ফাইলটি সংরক্ষণ করেছেন।

1. এই ফাইলে _index.html_, নিচের মার্কআপ যোগ করুন:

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

1. এবার `body` ট্যাগগুলোর মধ্যে কয়েকটি উপাদানের জন্য চেকবক্সের তালিকা দেখানোর সামান্য মার্কআপ যোগ করুন:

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

    লক্ষ্য করুন, প্রতিটি চেকবক্সে একটি মান দেওয়া হয়েছে। ডেটাসেট অনুযায়ী উপাদানটি যে সূচকে রয়েছে, সেটিই এই মানে বোঝানো হয়েছে। উদাহরণস্বরূপ, এই বর্ণানুক্রমিক তালিকায় Apple পঞ্চম কলামে রয়েছে, তাই এর মান '4', কারণ আমরা গণনা শুরু করি 0 থেকে। আপনি দেখতে পারেন [উপাদানের স্প্রেডশিট](../../../../4-Classification/data/ingredient_indexes.csv) কোনো নির্দিষ্ট উপাদানের সূচক জানতে।

    Continuing your work in the index.html file, add a script block where the model is called after the final closing `</div>`. 

1. প্রথমে, ইমপোর্ট করুন [Onnx Runtime](https://www.onnxruntime.ai/):

    ```html
    <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.9.0/dist/ort.min.js"></script> 
    ```

    > Onnx Runtime দিয়ে আপনার Onnx মডেলগুলোকে বিস্তৃত হার্ডওয়্যার প্ল্যাটফর্মে চালানো যায়; এতে অপ্টিমাইজেশন এবং ব্যবহারের জন্য একটি API-ও রয়েছে।

1. Runtime প্রস্তুত হলে, আপনি এটিকে কল করতে পারেন:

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

এই কোডে কয়েকটি কাজ হচ্ছে:

1. আপনি 380টি সম্ভাব্য মানের একটি অ্যারে তৈরি করেছেন (1 বা 0) কোনো উপাদানের চেকবক্সে টিক দেওয়া আছে কি না, তার ওপর নির্ভর করে সেট করা হবে এবং ইনফারেন্সের জন্য মডেলে পাঠানো হবে।
2. আপনি চেকবক্সের একটি অ্যারে এবং সেগুলোতে টিক দেওয়া হয়েছে কি না নির্ধারণের একটি উপায় তৈরি করেছেন, যা একটি `init` ফাংশনে থাকে; অ্যাপ্লিকেশন চালু হলে ফাংশনটি কল করা হয়। কোনো চেকবক্সে টিক দিলে, `ingredients` অ্যারে নির্বাচিত উপাদানটি প্রতিফলিত করার জন্য পরিবর্তিত হয়।
3. আপনি একটি `testCheckboxes` ফাংশন তৈরি করেছেন, যা কোনো চেকবক্সে টিক দেওয়া হয়েছে কি না পরীক্ষা করে।
4. আপনি `startInference` ফাংশনটি বোতামে চাপ দিলে ব্যবহার করেন; কোনো চেকবক্সে টিক দেওয়া থাকলে ইনফারেন্স শুরু হয়।
5. ইনফারেন্স প্রক্রিয়ায় রয়েছে:
   1. মডেলটি অ্যাসিঙ্ক্রোনাসভাবে লোড করার ব্যবস্থা করা
   2. মডেলে পাঠানোর জন্য একটি Tensor কাঠামো তৈরি করা
   3. আপনার মডেল প্রশিক্ষণের সময় তৈরি করা `float_input` ইনপুটকে প্রতিফলিত করে এমন 'feeds' তৈরি করা (নামটি যাচাই করতে আপনি Netron ব্যবহার করতে পারেন)
   4. এই 'feeds' মডেলে পাঠিয়ে উত্তরের জন্য অপেক্ষা করা

## আপনার অ্যাপ্লিকেশন পরীক্ষা করুন

আপনার index.html ফাইলটি যে ফোল্ডারে আছে, Visual Studio Code-এ সেই ফোল্ডারের একটি টার্মিনাল সেশন খুলুন। নিশ্চিত করুন যে [http-server](https://www.npmjs.com/package/http-server) বিশ্বব্যাপী ইনস্টল করা আছে, তারপর প্রম্পটে লিখুন `http-server` । একটি localhost খুলবে, যেখানে আপনি আপনার ওয়েব অ্যাপ দেখতে পারবেন। বিভিন্ন উপাদানের ভিত্তিতে কোন কুইজিনের সুপারিশ করা হয় তা পরীক্ষা করুন:

![উপাদানভিত্তিক ওয়েব অ্যাপ](../../../../translated_images/bn/web-app.4c76450cabe20036.webp)

অভিনন্দন, আপনি কয়েকটি ক্ষেত্রসহ একটি 'রেকমেন্ডেশন' ওয়েব অ্যাপ তৈরি করেছেন। এই সিস্টেমটি আরও সমৃদ্ধ করতে কিছুটা সময় দিন!
## 🚀চ্যালেঞ্জ

আপনার ওয়েব অ্যাপটি খুবই সাধারণ, তাই [ingredient_indexes](../../../../4-Classification/data/ingredient_indexes.csv) ডেটা থেকে উপাদান এবং সেগুলোর সূচক ব্যবহার করে এটিকে আরও উন্নত করুন। কোনো নির্দিষ্ট দেশের খাবার তৈরি করতে কোন স্বাদের সমন্বয়গুলো কাজ করে?

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/26)

## পুনরালোচনা ও স্ব-অধ্যয়ন

এই পাঠে খাবারের উপাদানের জন্য রেকমেন্ডেশন সিস্টেম তৈরির উপযোগিতা শুধু সংক্ষেপে তুলে ধরা হয়েছে, তবে ML অ্যাপ্লিকেশনের এই ক্ষেত্রটি উদাহরণে সমৃদ্ধ। এসব সিস্টেম কীভাবে তৈরি করা হয়, সে সম্পর্কে আরও পড়ুন:

- https://www.sciencedirect.com/topics/computer-science/recommendation-engine
- https://www.technologyreview.com/2014/08/25/171547/the-ultimate-challenge-for-recommendation-engines/
- https://www.technologyreview.com/2015/03/23/168831/everything-is-a-recommendation/

## অ্যাসাইনমেন্ট 

[একটি নতুন রেকমেন্ডার তৈরি করুন](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->