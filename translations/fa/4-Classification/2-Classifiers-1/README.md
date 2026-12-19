# طبقه‌بندهای غذاهای ملی ۱

در این درس، از مجموعه‌داده‌ای استفاده می‌کنید که در درس قبلی ذخیره کرده‌اید؛ مجموعه‌داده‌ای تمیز و نامتوازن دربارهٔ غذاهای ملی.

از این مجموعه‌داده با انواع مختلفی از طبقه‌بندها استفاده می‌کنید تا _غذای ملیِ موردنظر را بر اساس گروهی از مواد اولیه پیش‌بینی کنید_. در این فرایند، با برخی از روش‌هایی آشنا می‌شوید که الگوریتم‌ها را می‌توان برای وظایف طبقه‌بندی به کار گرفت.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# آماده‌سازی

با فرض اینکه [درس ۱](../1-Introduction/README.md)را کامل کرده‌اید، مطمئن شوید که فایل _پاک‌سازی‌شدهٔ_cuisines.csv_ در پوشهٔ اصلی `/data` این چهار درس وجود دارد.

## تمرین - پیش‌بینی غذای ملی

1. در این درس، در پوشهٔ _notebook.ipynb_ آن فایل را همراه با کتابخانهٔ Pandas وارد کنید:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    داده‌ها به این شکل هستند:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. حالا چند کتابخانهٔ دیگر را وارد کنید:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. مختصات X و y را برای آموزش به دو دیتافریم تقسیم کنید. `cuisine` می‌تواند دیتافریم برچسب‌ها باشد:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    نتیجه به این شکل خواهد بود:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. آن `Unnamed: 0` ستون و `cuisine` ستون را حذف کنید و نام آن را `drop()`. بقیهٔ داده‌ها را به‌عنوان ویژگی‌های قابل‌آموزش ذخیره کنید:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    ویژگی‌های شما به این شکل هستند:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

حالا آماده‌اید تا مدل خود را آموزش دهید!

## انتخاب طبقه‌بند

حالا که داده‌هایتان تمیز و آمادهٔ آموزش هستند، باید تصمیم بگیرید از کدام الگوریتم استفاده کنید. 

Scikit-learn طبقه‌بندی را در دستهٔ یادگیری نظارت‌شده قرار می‌دهد و در این دسته روش‌های زیادی برای طبقه‌بندی پیدا می‌کنید. [تنوع](https://scikit-learn.org/stable/supervised_learning.html) در نگاه اول بسیار گیج‌کننده است. همهٔ روش‌های زیر شامل تکنیک‌های طبقه‌بندی می‌شوند:

- مدل‌های خطی
- ماشین‌های بردار پشتیبان
- نزول گرادیان تصادفی
- همسایه‌های نزدیک
- فرایندهای گاوسی
- درخت‌های تصمیم
- روش‌های تجمیعی (طبقه‌بند رأی‌گیری)
- الگوریتم‌های چندکلاسه و چندخروجی (طبقه‌بندی چندکلاسه و چندبرچسبی، طبقه‌بندی چندکلاسه‌ـ‌چندخروجی)

> همچنین می‌توانید از [شبکه‌های عصبی برای طبقه‌بندی داده‌ها استفاده کنید](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)، اما این موضوع خارج از محدودهٔ این درس است.

### کدام طبقه‌بند را انتخاب کنیم؟

پس کدام طبقه‌بند را باید انتخاب کنید؟ اغلب، اجرای چند مورد و جست‌وجوی نتیجهٔ مناسب راهی برای آزمودن آن‌هاست. Scikit-learn یک [مقایسهٔ کنارهم](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) روی مجموعه‌داده‌ای ایجادشده ارائه می‌دهد که در آن KNeighbors، دو نوع SVC، GaussianProcessClassifier، DecisionTreeClassifier، RandomForestClassifier، MLPClassifier، AdaBoostClassifier، GaussianNB و QuadraticDiscrinationAnalysis با هم مقایسه شده‌اند و نتایج به‌صورت تصویری نمایش داده می‌شوند: 

![مقایسهٔ طبقه‌بندها](../../../../translated_images/fa/comparison.edfab56193a85e7f.webp)
> نمودارهای تولیدشده در مستندات Scikit-learn

> AutoML این مسئله را به‌خوبی حل می‌کند: این ابزار مقایسه‌ها را در فضای ابری اجرا می‌کند و به شما امکان می‌دهد بهترین الگوریتم را برای داده‌هایتان انتخاب کنید. آن را امتحان کنید [اینجا](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### رویکردی بهتر

بااین‌حال، بهتر از حدس‌وگمان این است که از ایده‌های برگهٔ راهنمای قابل‌دانلود زیر پیروی کنید: [برگهٔ راهنمای یادگیری ماشین](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). در اینجا درمی‌یابیم که برای مسئلهٔ چندکلاسهٔ ما چند گزینه وجود دارد:

![برگهٔ راهنمای مسائل چندکلاسه](../../../../translated_images/fa/cheatsheet.07a475ea444d2223.webp)
> بخشی از برگهٔ راهنمای الگوریتم‌های مایکروسافت که گزینه‌های طبقه‌بندی چندکلاسه را توضیح می‌دهد

✅ این برگهٔ راهنما را دانلود و چاپ کنید و به دیوارتان بزنید!

### استدلال

بیایید ببینیم با توجه به محدودیت‌هایی که داریم، می‌توانیم رویکردهای مختلف را بررسی کنیم:

- **شبکه‌های عصبی بیش از حد سنگین هستند**. با توجه به مجموعه‌دادهٔ تمیز اما کوچکی که داریم و اینکه آموزش را به‌صورت محلی و از طریق نوت‌بوک‌ها اجرا می‌کنیم، شبکه‌های عصبی برای این کار بیش از حد سنگین هستند.
- **یک طبقه‌بند دودسته‌ای به راهبردی چندکلاسه نیاز دارد**. می‌توانیم با روش یک‌درمقابل‌بقیه، برای هر غذای ملی یک طبقه‌بند دودسته‌ای آموزش دهیم تا آن را در برابر همهٔ غذاهای دیگر تشخیص دهد.
- **درخت تصمیم یا رگرسیون لجستیک می‌تواند مناسب باشد**. درخت تصمیم می‌تواند مناسب باشد؛ رگرسیون لجستیک نیز برای داده‌های چندکلاسه گزینهٔ دیگری است. 
- **درخت‌های تصمیم تقویت‌شدهٔ چندکلاسه مسئلهٔ دیگری را حل می‌کنند**. درخت تصمیم تقویت‌شدهٔ چندکلاسه بیشتر برای کارهای ناپارامتری مناسب است؛ برای مثال، کارهایی که برای ساخت رتبه‌بندی طراحی شده‌اند، بنابراین برای ما مفید نیست.

### استفاده از Scikit-learn 

برای تحلیل داده‌هایمان از Scikit-learn استفاده می‌کنیم. بااین‌حال، روش‌های زیادی برای استفاده از رگرسیون لجستیک در Scikit-learn وجود دارد. نگاهی به [پارامترهایی که باید وارد کنید](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

هنگام درخواست از Scikit-learn برای اجرای رگرسیون لجستیک، باید یک راهبرد چندکلاسه و یک `solver` را انتخاب کنیم. حل‌گر تعیین می‌کند کدام الگوریتم برای برازش مدل به کار رود. پارامتر `multi_class` در Scikit-learn 1.5 منسوخ شد و از آن زمان حذف شده است؛ بنابراین از `OneVsRestClassifier` استفاده می‌کنیم تا راهبرد یک‌درمقابل‌بقیه را صریحاً انتخاب کنیم.

طبق مستندات، در حالت چندکلاسه، الگوریتم آموزش:

- **از روش یک‌درمقابل‌بقیه (OvR) استفاده می‌کند** وقتی `LogisticRegression` درون آن قرار می‌گیرد [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). با این روش، برای هر کلاس یک طبقه‌بند دودسته‌ای آموزش داده می‌شود و می‌توانیم از حل‌گر `liblinear` استفاده کنیم که فقط از طبقه‌بندی دودسته‌ای پشتیبانی می‌کند.
- **از تابع زیان آنتروپی متقاطع چندجمله‌ای** استفاده می‌کند `LogisticRegression` وقتی مستقیماً همراه با حل‌گری استفاده شود که از طبقه‌بندی چندکلاسه پشتیبانی می‌کند، مانند `lbfgs`, `sag`, `saga`، یا `newton-cg`.

> 🎓 «روش» در اینجا می‌تواند «ovr» (یک‌درمقابل‌بقیه) یا «multinomial» باشد. از آنجا که رگرسیون لجستیک اساساً برای پشتیبانی از طبقه‌بندی دودسته‌ای طراحی شده است، این روش‌ها کمک می‌کنند تا وظایف طبقه‌بندی چندکلاسه را بهتر مدیریت کند. [منبع](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 «حل‌گر» به‌عنوان «الگوریتمی که در مسئلهٔ بهینه‌سازی به کار می‌رود» تعریف می‌شود. [منبع](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn این جدول را برای توضیح نحوهٔ برخورد حل‌گرها با چالش‌های مختلفِ ساختارهای گوناگون داده ارائه می‌دهد:

![حل‌گرها](../../../../translated_images/fa/solvers.5fc648618529e627.webp)

## تمرین - تقسیم داده‌ها

برای نخستین آزمایش آموزش خود می‌توانیم روی رگرسیون لجستیک تمرکز کنیم، چون در درس قبلی به‌تازگی با آن آشنا شدید.
داده‌هایتان را با فراخوانی این مورد به گروه‌های آموزش و آزمون تقسیم کنید `train_test_split()`، و نسبت کلاس‌ها را با استفاده از این مورد حفظ کنید `stratify`. سپس SMOTE را فقط روی داده‌های آموزش اعمال کنید:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

هرگز مجموعهٔ آزمون را بازنمونه‌گیری نکنید: این مجموعه باید فقط شامل دستورهای غذایی اصلی با توزیع طبیعی کلاس‌هایشان باشد. اعمال SMOTE پیش از تقسیم، باعث نشت اطلاعات میان مجموعه‌های آموزش و آزمون می‌شود و می‌تواند امتیازهای ارزیابی را به‌طور مصنوعی افزایش دهد.

## تمرین - اعمال رگرسیون لجستیک

از آنجا که با حالت چندکلاسه سروکار دارید، باید انتخاب کنید از چه _راهبردی_ استفاده کنید و کدام _حل‌گر را_ تنظیم کنید. LogisticRegression را در OneVsRestClassifier قرار دهید و برای آموزش از حل‌گر **liblinear** استفاده کنید.

1. یک رگرسیون لجستیک یک‌درمقابل‌بقیه ایجاد کنید و حل‌گر آن را روی `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ حل‌گر دیگری مانند `lbfgs`را امتحان کنید؛ این حل‌گر اغلب به‌طور پیش‌فرض تنظیم می‌شود

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. با آزمودن یک ردیف از داده‌ها می‌توانید عملکرد این مدل را ببینید (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    نتیجه چاپ می‌شود:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ شمارهٔ ردیف دیگری را امتحان کنید و نتایج را بررسی کنید

1. برای بررسی دقیق‌تر، می‌توانید دقت این پیش‌بینی را بسنجید:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    نتیجه چاپ می‌شود؛ بهترین حدس مدل، با احتمال خوبی، غذای کره‌ای است:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. همان‌طور که در درس‌های رگرسیون انجام دادید، با چاپ گزارش طبقه‌بندی جزئیات بیشتری به دست آورید:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | دقت | یادآوری | امتیاز F1 | تعداد نمونه‌ها |
    | ------------ | --------- | ------ | -------- | ------- |
    | چینی      | 0.72      | 0.71   | 0.72     | 133     |
    | هندی       | 0.92      | 0.95   | 0.94     | 179     |
    | ژاپنی     | 0.62      | 0.68   | 0.65     | 96      |
    | کره‌ای       | 0.85      | 0.77   | 0.81     | 240     |
    | تایلندی         | 0.70      | 0.77   | 0.73     | 87      |
    | دقت     |           |        | 0.79     | 735     |
    | میانگین کلان    | 0.76      | 0.78   | 0.77     | 735     |
    | میانگین وزنی | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 چالش

در این درس، از داده‌های پاک‌سازی‌شدهٔ خود برای ساخت یک مدل یادگیری ماشین استفاده کردید که می‌تواند بر اساس مجموعه‌ای از مواد اولیه، غذای یک کشور را پیش‌بینی کند. زمانی را به مطالعهٔ گزینه‌های فراوانی اختصاص دهید که Scikit-learn برای طبقه‌بندی داده‌ها ارائه می‌کند. برای درک بهتر آنچه در پشت صحنه رخ می‌دهد، دربارهٔ مفهوم «solver» بیشتر بیاموزید.

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## مرور و مطالعهٔ خودآموز

کمی بیشتر دربارهٔ ریاضیات زیربنای رگرسیون لجستیک در [این درس](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## تکلیف 

[حل‌گرها را بررسی کنید](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->