# রন্ধনশৈলীর শ্রেণিবিন্যাস ১

এই পাঠে, আপনি আগের পাঠে সংরক্ষণ করা পরিষ্কার, ভারসাম্যহীন রন্ধনশৈলীর ডেটাসেটটি ব্যবহার করবেন।

বিভিন্ন শ্রেণিবিন্যাসকারী ব্যবহার করে এই ডেটাসেট দিয়ে আপনি _উপাদানের একটি গোষ্ঠীর ভিত্তিতে কোনো জাতীয় রন্ধনশৈলী অনুমান করবেন_. এটি করতে গিয়ে, শ্রেণিবিন্যাসের কাজে অ্যালগরিদম কীভাবে কাজে লাগানো যায়, সে সম্পর্কে আরও জানবেন।

## [পাঠের আগের কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# প্রস্তুতি

আপনি যদি সম্পন্ন করে থাকেন [পাঠ ১](../1-Introduction/README.md), তাহলে নিশ্চিত করুন যে _cleaned_cuisines.csv_ ফাইলটি মূল `/data` ফোল্ডারে রয়েছে; এই চারটি পাঠের জন্য এটি দরকার।

## অনুশীলন - জাতীয় রন্ধনশৈলী অনুমান

1. এই পাঠের _notebook.ipynb_ ফোল্ডারে কাজ করার সময়, Pandas লাইব্রেরির সঙ্গে ওই ফাইলটি ইমপোর্ট করুন:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ডেটা দেখতে এমন:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. এবার আরও কয়েকটি লাইব্রেরি ইমপোর্ট করুন:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. প্রশিক্ষণের জন্য X ও y স্থানাঙ্ককে দুটি ডেটাফ্রেমে ভাগ করুন। `cuisine` লেবেলের ডেটাফ্রেম হতে পারে:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    এটি দেখতে এমন হবে:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. সেটি বাদ দিন `Unnamed: 0` কলামটি এবং `cuisine` কলামটি, নাম দিন `drop()`. বাকি ডেটা প্রশিক্ষণযোগ্য বৈশিষ্ট্য হিসেবে সংরক্ষণ করুন:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    আপনার বৈশিষ্ট্যগুলো দেখতে এমন:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

এখন আপনি আপনার মডেল প্রশিক্ষণের জন্য প্রস্তুত!

## শ্রেণিবিন্যাসকারী নির্বাচন

এখন আপনার ডেটা পরিষ্কার এবং প্রশিক্ষণের জন্য প্রস্তুত, তাই কাজটির জন্য কোন অ্যালগরিদম ব্যবহার করবেন তা ঠিক করতে হবে। 

Scikit-learn-এ শ্রেণিবিন্যাসকে তত্ত্বাবধানে শিক্ষণের অন্তর্ভুক্ত করা হয়েছে, আর এই বিভাগে শ্রেণিবিন্যাসের অনেক পদ্ধতি পাবেন। [বৈচিত্র্য](https://scikit-learn.org/stable/supervised_learning.html) প্রথম দেখায় বেশ বিভ্রান্তিকর। নিচের পদ্ধতিগুলোর প্রতিটিতেই শ্রেণিবিন্যাসের কৌশল রয়েছে:

- রৈখিক মডেল
- সাপোর্ট ভেক্টর মেশিন
- স্টোকাস্টিক গ্রেডিয়েন্ট ডিসেন্ট
- নিকটতম প্রতিবেশী
- গাউসীয় প্রক্রিয়া
- সিদ্ধান্ত গাছ
- এনসেম্বল পদ্ধতি (ভোটিং ক্লাসিফায়ার)
- বহুশ্রেণি ও বহুআউটপুট অ্যালগরিদম (বহুশ্রেণি ও বহু-লেবেল শ্রেণিবিন্যাস, বহুশ্রেণি-বহুআউটপুট শ্রেণিবিন্যাস)

> আপনি আরও ব্যবহার করতে পারেন [ডেটা শ্রেণিবিন্যাসের জন্য নিউরাল নেটওয়ার্ক](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), তবে সেটি এই পাঠের পরিধির বাইরে।

### কোন শ্রেণিবিন্যাসকারী বেছে নেবেন?

তাহলে, কোন শ্রেণিবিন্যাসকারী বেছে নেওয়া উচিত? প্রায়ই কয়েকটি চালিয়ে ভালো ফল খুঁজে দেখা পরীক্ষা করার একটি উপায়। Scikit-learn-এ তৈরি করা ডেটাসেটে [পাশাপাশি তুলনা](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) করার সুবিধা রয়েছে। এতে KNeighbors, SVC-এর দুটি ধরন, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB এবং QuadraticDiscrinationAnalysis-এর তুলনা করে ফলাফল দৃশ্যায়িত করা হয়েছে: 

![শ্রেণিবিন্যাসকারীদের তুলনা](../../../../translated_images/bn/comparison.edfab56193a85e7f.webp)
> Scikit-learn-এর নথিপত্রে তৈরি করা প্লট

> AutoML ক্লাউডে এই তুলনাগুলো চালিয়ে সমস্যাটির সহজ সমাধান করে, ফলে আপনি আপনার ডেটার জন্য সেরা অ্যালগরিদম বেছে নিতে পারেন। এটি চেষ্টা করুন [এখানে](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### আরও ভালো পদ্ধতি

তবে এলোমেলোভাবে অনুমান করার চেয়ে এই ডাউনলোডযোগ্য নির্দেশিকায় দেওয়া ধারণাগুলো অনুসরণ করা ভালো [ML চিট শিট](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)। এখানে আমরা দেখতে পাই, আমাদের বহুশ্রেণির সমস্যার জন্য কয়েকটি বিকল্প রয়েছে:

![বহুশ্রেণির সমস্যার চিট শিট](../../../../translated_images/bn/cheatsheet.07a475ea444d2223.webp)
> Microsoft-এর অ্যালগরিদম চিট শিটের একটি অংশ, যেখানে বহুশ্রেণি শ্রেণিবিন্যাসের বিকল্পগুলো দেখানো হয়েছে

✅ এই চিট শিটটি ডাউনলোড করুন, প্রিন্ট করুন এবং দেয়ালে টাঙিয়ে রাখুন!

### যুক্তি দিয়ে সিদ্ধান্ত

আমাদের সীমাবদ্ধতাগুলো বিবেচনা করে বিভিন্ন পদ্ধতি যুক্তি দিয়ে যাচাই করা যাক:

- **নিউরাল নেটওয়ার্ক অতিরিক্ত ভারী**. আমাদের পরিষ্কার কিন্তু ছোট ডেটাসেট এবং নোটবুকের মাধ্যমে স্থানীয়ভাবে প্রশিক্ষণ চালানোর বিষয়টি বিবেচনা করলে, এই কাজের জন্য নিউরাল নেটওয়ার্ক অতিরিক্ত ভারী।
- **দুই-শ্রেণির শ্রেণিবিন্যাসকারীর জন্য বহুশ্রেণির কৌশল দরকার**. প্রতিটি রন্ধনশৈলীর জন্য বাকি সবগুলোর বিপরীতে একটি বাইনারি শ্রেণিবিন্যাসকারী প্রশিক্ষণ দিতে আমরা one-vs-rest ব্যবহার করতে পারি।
- **সিদ্ধান্ত গাছ বা লজিস্টিক রিগ্রেশন কাজ করতে পারে**. একটি সিদ্ধান্ত গাছ কাজ করতে পারে, অথবা বহুশ্রেণির ডেটার জন্য লজিস্টিক রিগ্রেশন ব্যবহার করা যেতে পারে। 
- **বহুশ্রেণির বুস্টেড সিদ্ধান্ত গাছ ভিন্ন সমস্যার সমাধান করে**. বহুশ্রেণির বুস্টেড সিদ্ধান্ত গাছ নন-প্যারামেট্রিক কাজের জন্য সবচেয়ে উপযুক্ত, যেমন র‍্যাঙ্কিং তৈরির জন্য পরিকল্পিত কাজ; তাই এটি আমাদের জন্য উপযোগী নয়।

### Scikit-learn ব্যবহার 

আমরা ডেটা বিশ্লেষণ করতে Scikit-learn ব্যবহার করব। তবে Scikit-learn-এ লজিস্টিক রিগ্রেশন ব্যবহারের অনেক উপায় আছে। দেখে নিন, কী কী [প্যারামিটার দিতে হবে](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

আমাদের একটি বহুশ্রেণির কৌশল এবং একটি `solver` নির্বাচন করতে হবে, যখন আমরা Scikit-learn-কে লজিস্টিক রিগ্রেশন করতে বলি। সলভার নির্ধারণ করে মডেলটি ফিট করতে কোন অ্যালগরিদম ব্যবহার করা হবে। `multi_class` প্যারামিটারটি Scikit-learn 1.5-এ অবচিত করা হয়েছিল এবং পরে সরিয়ে ফেলা হয়েছে, তাই আমরা ব্যবহার করি `OneVsRestClassifier` one-vs-rest কৌশলটি স্পষ্টভাবে বেছে নিতে।

নথিপত্র অনুযায়ী, বহুশ্রেণির ক্ষেত্রে প্রশিক্ষণ অ্যালগরিদম:

- **one-vs-rest (OvR) পদ্ধতি ব্যবহার করে** যখন `LogisticRegression` মোড়ানো হয় [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)। এতে প্রতি শ্রেণির জন্য একটি করে বাইনারি শ্রেণিবিন্যাসকারী প্রশিক্ষিত হয় এবং আমরা `liblinear` সলভারটি ব্যবহার করতে পারি, যা কেবল বাইনারি শ্রেণিবিন্যাস সমর্থন করে।
- **বহুপদী ক্রস-এন্ট্রপি লস ব্যবহার করে** যখন `LogisticRegression` বহুশ্রেণির শ্রেণিবিন্যাস সমর্থন করে এমন সলভারের সঙ্গে সরাসরি ব্যবহার করা হয়, যেমন `lbfgs`, `sag`, `saga`, অথবা `newton-cg`.

> 🎓 এখানে 'scheme' বলতে 'ovr' (one-vs-rest) অথবা 'multinomial' বোঝানো হয়েছে। যেহেতু লজিস্টিক রিগ্রেশন মূলত বাইনারি শ্রেণিবিন্যাস সমর্থনের জন্য তৈরি, এই পদ্ধতিগুলো একে বহুশ্রেণির শ্রেণিবিন্যাসের কাজ আরও ভালোভাবে সামলাতে সাহায্য করে। [উৎস](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver' বলতে "অপ্টিমাইজেশন সমস্যায় ব্যবহার করার অ্যালগরিদম" বোঝায়। [উৎস](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

বিভিন্ন ধরনের ডেটা কাঠামোর বিভিন্ন চ্যালেঞ্জ সলভারগুলো কীভাবে সামলায়, তা বোঝাতে Scikit-learn এই সারণিটি দিয়েছে:

![সলভার](../../../../translated_images/bn/solvers.5fc648618529e627.webp)

## অনুশীলন - ডেটা ভাগ করুন

প্রথম প্রশিক্ষণ পরীক্ষার জন্য আমরা লজিস্টিক রিগ্রেশনে মনোযোগ দিতে পারি, কারণ আগের একটি পাঠে আপনি সম্প্রতি এটি শিখেছেন।
কল করে আপনার ডেটাকে প্রশিক্ষণ ও পরীক্ষার দলে ভাগ করুন `train_test_split()`, শ্রেণির অনুপাত অক্ষুণ্ণ রেখে `stratify`। এরপর SMOTE শুধু প্রশিক্ষণ ডেটায় প্রয়োগ করুন:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

পরীক্ষার সেটে কখনো পুনঃনমুনায়ন করবেন না: এতে স্বাভাবিক শ্রেণি-বণ্টনসহ কেবল মূল রেসিপিগুলো থাকা উচিত। ভাগ করার আগে SMOTE প্রয়োগ করলে প্রশিক্ষণ ও পরীক্ষা সেটের মধ্যে তথ্য ফাঁস হয় এবং মূল্যায়নের স্কোর কৃত্রিমভাবে বেড়ে যেতে পারে।

## অনুশীলন - লজিস্টিক রিগ্রেশন প্রয়োগ

যেহেতু আপনি বহুশ্রেণির ক্ষেত্রে কাজ করছেন, আপনাকে বেছে নিতে হবে কোন _পদ্ধতি_ ব্যবহার করবেন এবং কোন _সলভার_ নির্ধারণ করবেন। LogisticRegression-কে OneVsRestClassifier-এর মধ্যে মুড়ে ব্যবহার করুন **liblinear** সলভার দিয়ে প্রশিক্ষণ দিন।

1. সলভার হিসেবে সেট করে one-vs-rest লজিস্টিক রিগ্রেশন তৈরি করুন `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ভিন্ন কোনো সলভার চেষ্টা করুন, যেমন `lbfgs`, যা প্রায়ই ডিফল্ট হিসেবে সেট করা থাকে

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. ডেটার একটি সারি পরীক্ষা করে এই মডেলটি কীভাবে কাজ করে তা দেখতে পারেন (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ফলাফলটি প্রিন্ট করা হয়েছে:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ অন্য একটি সারির নম্বর চেষ্টা করুন এবং ফলাফল দেখুন

1. আরও গভীরে গিয়ে, এই পূর্বাভাসের নির্ভুলতা যাচাই করতে পারেন:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ফলাফলটি প্রিন্ট করা হয়েছে—কোরীয় খাবারই এর সেরা অনুমান, এবং সম্ভাবনাও ভালো:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. রিগ্রেশন পাঠে যেমন করেছিলেন, তেমনই একটি শ্রেণিবিন্যাস প্রতিবেদন প্রিন্ট করে আরও বিস্তারিত দেখুন:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | নির্ভুলতা | রিকল | F1-স্কোর | সমর্থন |
    | ------------ | --------- | ------ | -------- | ------- |
    | চীনা      | 0.72      | 0.71   | 0.72     | 133     |
    | ভারতীয়       | 0.92      | 0.95   | 0.94     | 179     |
    | জাপানি     | 0.62      | 0.68   | 0.65     | 96      |
    | কোরীয়       | 0.85      | 0.77   | 0.81     | 240     |
    | থাই         | 0.70      | 0.77   | 0.73     | 87      |
    | নির্ভুলতা     |           |        | 0.79     | 735     |
    | ম্যাক্রো গড়    | 0.76      | 0.78   | 0.77     | 735     |
    | ওজনযুক্ত গড় | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 চ্যালেঞ্জ

এই পাঠে, আপনি আপনার পরিষ্কার করা ডেটা ব্যবহার করে এমন একটি মেশিন লার্নিং মডেল তৈরি করেছেন, যা উপকরণের একটি তালিকার ভিত্তিতে কোনো দেশের খাবারের ধরন অনুমান করতে পারে। ডেটা শ্রেণিবদ্ধ করার জন্য Scikit-learn যে অনেক বিকল্প দেয়, সেগুলো পড়ে দেখার জন্য কিছুটা সময় নিন। পর্দার আড়ালে কী ঘটে তা বুঝতে ‘solver’ ধারণাটি আরও গভীরভাবে জানুন।

## [পাঠ-পরবর্তী কুইজ](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## পুনরালোচনা ও স্বশিক্ষণ

লজিস্টিক রিগ্রেশনের পেছনের গণিত সম্পর্কে আরও কিছুটা জানুন [এই পাঠে](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## অ্যাসাইনমেন্ট 

[solver-গুলো নিয়ে পড়ুন](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**অস্বীকৃতি**:
এই নথিটি AI অনুবাদ পরিষেবা [Co-op Translator](https://github.com/Azure/co-op-translator) ব্যবহার করে অনূদিত হয়েছে। যদিও আমরা শুদ্ধতার জন্য চেষ্টা করি, অনুগ্রহ করে মনে রাখবেন যে স্বয়ংক্রিয় অনুবাদে ত্রুটি বা অসঙ্গতি থাকতে পারে। মূল নথিটি তার স্বভাষায় কর্তৃত্বপূর্ণ উৎস হিসেবে বিবেচিত হওয়া উচিত। গুরুত্বপূর্ণ তথ্যের জন্য পেশাদার মানব অনুবাদ সুপারিশ করা হয়। এই অনুবাদের ব্যবহারে প্রয়োজনীয় ভুল বোঝাবুঝি বা ভুল ব্যাখ্যার জন্য আমরা দায়বদ্ধ নই।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->