# کھانوں کے کلاسیفائر 1

اس سبق میں، آپ پچھلے سبق میں محفوظ کیا گیا ڈیٹاسیٹ استعمال کریں گے، جس میں کھانوں کے بارے میں صاف، غیر متوازن ڈیٹا موجود ہے۔

آپ اس ڈیٹاسیٹ کو مختلف کلاسیفائرز کے ساتھ استعمال کریں گے تاکہ _اجزاء کے ایک مجموعے کی بنیاد پر کسی مخصوص قومی کھانے کی پیش گوئی کی جا سکے_. ایسا کرتے ہوئے، آپ درجہ بندی کے کاموں کے لیے الگورتھمز کو بروئے کار لانے کے کچھ طریقوں کے بارے میں مزید سیکھیں گے۔

## [سبق سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# تیاری

یہ فرض کرتے ہوئے کہ آپ نے [سبق 1](../1-Introduction/README.md), یقینی بنائیں کہ ایک _صاف کی ہوئی_cuisines.csv_ فائل ان چار اسباق کے `/data` روٹ فولڈر میں موجود ہے۔

## مشق - قومی کھانے کی پیش گوئی کریں

1. اس سبق کے _notebook.ipynb_ فولڈر میں کام کرتے ہوئے، اس فائل کو Pandas لائبریری کے ساتھ درآمد کریں:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ڈیٹا کچھ اس طرح دکھائی دیتا ہے:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. اب کئی مزید لائبریریاں درآمد کریں:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. تربیت کے لیے X اور y کوآرڈینیٹس کو دو ڈیٹا فریمز میں تقسیم کریں۔ `cuisine` لیبلز کا ڈیٹا فریم ہو سکتا ہے:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    یہ کچھ اس طرح دکھائی دے گا:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. اس `Unnamed: 0` کالم اور `cuisine` کالم کو حذف کریں، اور اسے `drop()`کا نام دیں۔ باقی ڈیٹا کو قابلِ تربیت خصوصیات کے طور پر محفوظ کریں:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    آپ کی خصوصیات کچھ اس طرح دکھائی دیں گی:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

اب آپ اپنا ماڈل تربیت دینے کے لیے تیار ہیں!

## اپنا کلاسیفائر منتخب کرنا

اب جب کہ آپ کا ڈیٹا صاف ہے اور تربیت کے لیے تیار ہے، آپ کو کام کے لیے الگورتھم منتخب کرنا ہوگا۔ 

Scikit-learn درجہ بندی کو زیرِ نگرانی سیکھنے کے زمرے میں رکھتا ہے، اور اس زمرے میں آپ کو درجہ بندی کے کئی طریقے ملیں گے۔ [یہ تنوع](https://scikit-learn.org/stable/supervised_learning.html) پہلی نظر میں خاصا الجھا دینے والا ہے۔ درج ذیل تمام طریقوں میں درجہ بندی کی تکنیکیں شامل ہیں:

- خطی ماڈلز
- سپورٹ ویکٹر مشینیں
- اسٹاکاسٹک گریڈینٹ ڈیسنٹ
- قریبی ترین پڑوسی
- گاوسی عمل
- فیصلہ جاتی درخت
- اینسمبل طریقے (ووٹنگ کلاسیفائر)
- کثیر جماعتی اور کثیر آؤٹ پٹ الگورتھمز (کثیر جماعتی اور کثیر لیبل درجہ بندی، کثیر جماعتی-کثیر آؤٹ پٹ درجہ بندی)

> آپ یہ بھی استعمال کر سکتے ہیں [ڈیٹا کی درجہ بندی کے لیے نیورل نیٹ ورکس](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)، لیکن یہ اس سبق کے دائرۂ کار سے باہر ہے۔

### کون سا کلاسیفائر منتخب کریں؟

تو آپ کو کون سا کلاسیفائر منتخب کرنا چاہیے؟ اکثر، کئی کلاسیفائرز آزما کر اور اچھا نتیجہ تلاش کر کے جانچ کرنا مفید ہوتا ہے۔ Scikit-learn ایک [باہم موازنہ](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) فراہم کرتا ہے، جو بنائے گئے ڈیٹاسیٹ پر KNeighbors، دو طریقوں سے SVC، GaussianProcessClassifier، DecisionTreeClassifier، RandomForestClassifier، MLPClassifier، AdaBoostClassifier، GaussianNB اور QuadraticDiscrinationAnalysis کا موازنہ کرتا ہے اور نتائج کو تصویری صورت میں دکھاتا ہے: 

![کلاسیفائرز کا موازنہ](../../../../translated_images/ur/comparison.edfab56193a85e7f.webp)
> Scikit-learn کی دستاویزات سے بنائے گئے گراف

> AutoML یہ موازنہ کلاؤڈ میں چلا کر اس مسئلے کو آسانی سے حل کرتا ہے، جس سے آپ اپنے ڈیٹا کے لیے بہترین الگورتھم منتخب کر سکتے ہیں۔ اسے آزمائیں [یہاں](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### ایک بہتر طریقہ

تاہم، اندازے سے انتخاب کرنے کے بجائے ایک بہتر طریقہ یہ ہے کہ اس قابلِ ڈاؤن لوڈ [ML چیٹ شیٹ](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)میں دیے گئے خیالات پر عمل کریں۔ اس میں ہم دیکھتے ہیں کہ ہمارے کثیر جماعتی مسئلے کے لیے چند انتخاب موجود ہیں:

![کثیر جماعتی مسائل کے لیے چیٹ شیٹ](../../../../translated_images/ur/cheatsheet.07a475ea444d2223.webp)
> مائیکروسافٹ کی الگورتھم چیٹ شیٹ کا ایک حصہ، جس میں کثیر جماعتی درجہ بندی کے اختیارات کی وضاحت کی گئی ہے

✅ یہ چیٹ شیٹ ڈاؤن لوڈ کریں، اسے پرنٹ کریں اور اپنی دیوار پر لگائیں!

### استدلال

آئیے دیکھتے ہیں کہ کیا ہم اپنی پابندیوں کو مدنظر رکھتے ہوئے مختلف طریقوں کے بارے میں استدلال کر سکتے ہیں:

- **نیورل نیٹ ورکس بہت بھاری ہیں**. ہمارے صاف مگر محدود ڈیٹاسیٹ اور اس حقیقت کو دیکھتے ہوئے کہ ہم نوٹ بکس کے ذریعے مقامی طور پر تربیت چلا رہے ہیں، نیورل نیٹ ورکس اس کام کے لیے بہت زیادہ وسائل استعمال کرتے ہیں۔
- **دو جماعتی کلاسیفائر کو کثیر جماعتی حکمتِ عملی درکار ہے**. ہم ہر کھانے کے لیے one-vs-rest طریقہ استعمال کر کے باقی تمام کھانوں کے مقابلے میں ایک بائنری کلاسیفائر کو تربیت دے سکتے ہیں۔
- **فیصلہ جاتی درخت یا لاجسٹک ریگریشن کام آ سکتے ہیں**. کثیر جماعتی ڈیٹا کے لیے فیصلہ جاتی درخت یا لاجسٹک ریگریشن کام آ سکتی ہے۔ 
- **کثیر جماعتی بوسٹڈ فیصلہ جاتی درخت ایک مختلف مسئلہ حل کرتے ہیں**. کثیر جماعتی بوسٹڈ فیصلہ جاتی درخت غیر پیرامیٹرک کاموں کے لیے زیادہ موزوں ہیں، مثلاً درجہ بندیاں بنانے کے لیے وضع کیے گئے کام؛ اس لیے یہ ہمارے لیے مفید نہیں۔

### Scikit-learn کا استعمال 

ہم اپنے ڈیٹا کا تجزیہ کرنے کے لیے Scikit-learn استعمال کریں گے۔ تاہم، Scikit-learn میں لاجسٹک ریگریشن استعمال کرنے کے کئی طریقے ہیں۔ ان [پیرامیٹرز پر ایک نظر ڈالیں جو فراہم کرنے ہیں](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

ہمیں کثیر جماعتی حکمتِ عملی اور ایک `solver` کا انتخاب کرنا ہوگا، جب ہم Scikit-learn سے لاجسٹک ریگریشن کرنے کو کہیں۔ solver یہ طے کرتا ہے کہ ماڈل فٹ کرنے کے لیے کون سا الگورتھم استعمال ہوگا۔ `multi_class` پیرامیٹر Scikit-learn 1.5 میں متروک قرار دیا گیا تھا اور اس کے بعد ہٹا دیا گیا، اس لیے ہم `OneVsRestClassifier` کو واضح طور پر منتخب کر کے one-vs-rest حکمتِ عملی استعمال کرتے ہیں۔

دستاویزات کے مطابق، کثیر جماعتی صورت میں تربیتی الگورتھم:

- **one-vs-rest (OvR) اسکیم استعمال کرتا ہے** جب `LogisticRegression` کو اس میں لپیٹا جاتا ہے [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)۔ اس سے ہر جماعت کے لیے ایک بائنری کلاسیفائر تربیت پاتا ہے اور ہم `liblinear` solver استعمال کر سکتے ہیں، جو صرف بائنری درجہ بندی کی معاونت کرتا ہے۔
- **کثیر اسمی کراس اینٹروپی نقصان استعمال کرتا ہے** جب `LogisticRegression` کو براہِ راست ایسے solver کے ساتھ استعمال کیا جائے جو کثیر جماعتی درجہ بندی کی معاونت کرتا ہو، مثلاً `lbfgs`, `sag`, `saga`، یا `newton-cg`.

> 🎓 یہاں 'اسکیم' یا تو 'ovr' ہو سکتی ہے (one-vs-rest) یا 'multinomial'۔ چونکہ لاجسٹک ریگریشن دراصل بائنری درجہ بندی کی معاونت کے لیے بنائی گئی ہے، اس لیے یہ اسکیمیں اسے کثیر جماعتی درجہ بندی کے کام بہتر طور پر سنبھالنے کے قابل بناتی ہیں۔ [ماخذ](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver' کی تعریف "اصلاح کے مسئلے میں استعمال ہونے والا الگورتھم" کے طور پر کی گئی ہے۔ [ماخذ](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn یہ جدول فراہم کرتا ہے تاکہ واضح ہو سکے کہ solvers مختلف قسم کے ڈیٹا ڈھانچوں سے پیدا ہونے والے مسائل کو کیسے سنبھالتے ہیں:

![solvers](../../../../translated_images/ur/solvers.5fc648618529e627.webp)

## مشق - ڈیٹا تقسیم کریں

ہم اپنی پہلی تربیتی آزمائش کے لیے لاجسٹک ریگریشن پر توجہ دے سکتے ہیں، کیونکہ آپ نے پچھلے سبق میں ابھی اس کے بارے میں سیکھا ہے۔
کو کال کر کے اپنے ڈیٹا کو تربیت اور جانچ کے گروپس میں تقسیم کریں `train_test_split()`، اور جماعتوں کے تناسب کو برقرار رکھیں `stratify`۔ پھر صرف تربیتی ڈیٹا پر SMOTE لاگو کریں:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

جانچ کے سیٹ کو کبھی دوبارہ نمونہ نہ بنائیں: اس میں صرف اصل ترکیبیں اور ان کی قدرتی جماعتی تقسیم ہونی چاہیے۔ تقسیم کرنے سے پہلے SMOTE لاگو کرنے سے تربیتی اور جانچ کے سیٹس کے درمیان معلومات افشا ہوتی ہیں اور جانچ کے اسکور مصنوعی طور پر بڑھ سکتے ہیں۔

## مشق - لاجسٹک ریگریشن لاگو کریں

چونکہ آپ کثیر جماعتی صورت استعمال کر رہے ہیں، آپ کو یہ منتخب کرنا ہوگا کہ کون سی _اسکیم_ استعمال کرنی ہے اور کون سا _solver_ مقرر کرنا ہے۔ LogisticRegression کو OneVsRestClassifier میں لپیٹیں اور **liblinear** solver استعمال کر کے تربیت دیں۔

1. solver کو مقرر کر کے one-vs-rest لاجسٹک ریگریشن بنائیں `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ کوئی دوسرا solver آزمائیں، مثلاً `lbfgs`، جو اکثر طے شدہ طور پر مقرر ہوتا ہے۔

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. آپ ڈیٹا کی ایک قطار آزما کر اس ماڈل کو کام کرتے ہوئے دیکھ سکتے ہیں (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    نتیجہ پرنٹ کیا جاتا ہے:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ قطار کا کوئی دوسرا نمبر آزمائیں اور نتائج دیکھیں

1. مزید باریک بینی سے جائزہ لیتے ہوئے، آپ اس پیش گوئی کی درستگی جانچ سکتے ہیں:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    نتیجہ پرنٹ کیا جاتا ہے — کوریائی کھانے اس کا بہترین اندازہ ہیں، اور اس کا امکان بھی اچھا ہے:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. درجہ بندی کی رپورٹ پرنٹ کرکے مزید تفصیل حاصل کریں، جیسا کہ آپ نے ریگریشن کے اسباق میں کیا تھا:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | صحت | یادآوری | ایف ۱ اسکور | تعداد |
    | ------------ | --------- | ------ | -------- | ------- |
    | چینی      | 0.72      | 0.71   | 0.72     | 133     |
    | بھارتی       | 0.92      | 0.95   | 0.94     | 179     |
    | جاپانی     | 0.62      | 0.68   | 0.65     | 96      |
    | کوریائی       | 0.85      | 0.77   | 0.81     | 240     |
    | تھائی         | 0.70      | 0.77   | 0.73     | 87      |
    | درستی     |           |        | 0.79     | 735     |
    | میکرو اوسط    | 0.76      | 0.78   | 0.77     | 735     |
    | وزنی اوسط | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 چیلنج

اس سبق میں، آپ نے اپنے صاف کیے گئے ڈیٹا کو استعمال کرتے ہوئے ایک ایسا مشین لرننگ ماڈل بنایا جو اجزا کی ایک فہرست کی بنیاد پر قومی کھانے کی قسم کی پیش گوئی کر سکتا ہے۔ ڈیٹا کی درجہ بندی کے لیے Scikit-learn کے فراہم کردہ بہت سے اختیارات کا جائزہ لینے کے لیے کچھ وقت نکالیں۔ 'solver' کے تصور کو مزید گہرائی سے سمجھیں تاکہ آپ جان سکیں کہ پسِ پردہ کیا ہوتا ہے۔

## [لیکچر کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## جائزہ اور خود مطالعہ

لوجسٹک ریگریشن کے پیچھے موجود ریاضی کے بارے میں مزید جانیں، [اس سبق میں](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## اسائنمنٹ 

[سولوَرز کا مطالعہ کریں](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->