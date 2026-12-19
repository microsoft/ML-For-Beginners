# طبقه‌بندهای غذاهای جهان ۲

در این درس دومِ طبقه‌بندی، روش‌های بیشتری برای دسته‌بندی داده‌های عددی بررسی می‌کنید. همچنین با پیامدهای انتخاب یک طبقه‌بند به‌جای طبقه‌بند دیگر آشنا می‌شوید.

## [آزمون پیش از درس](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### پیش‌نیاز

فرض می‌کنیم درس‌های قبلی را گذرانده‌اید و مجموعه‌داده‌ای پاک‌سازی‌شده در پوشهٔ `data` خود دارید که نام آن _cleaned_cuisines.csv_ است و در ریشهٔ این پوشهٔ ۴ درسی قرار دارد.

### آماده‌سازی

فایل _notebook.ipynb_ را با مجموعه‌دادهٔ پاک‌سازی‌شده بارگذاری کرده‌ایم و آن را به چارچوب‌های دادهٔ X و y تقسیم کرده‌ایم تا برای فرایند ساخت مدل آماده باشند.

## نقشهٔ طبقه‌بندی

پیش‌تر با گزینه‌های مختلف طبقه‌بندی داده‌ها با استفاده از برگهٔ تقلب Microsoft آشنا شدید. Scikit-learn برگهٔ تقلب مشابهی ارائه می‌کند که جزئیات بیشتری دارد و می‌تواند به محدودتر کردن گزینه‌های برآوردگرها کمک کند (اصطلاح دیگری برای طبقه‌بندها):

![نقشهٔ ML از Scikit-learn](../../../../translated_images/fa/map.e963a6a51349425a.webp)
> نکته: [این نقشه را به‌صورت آنلاین ببینید](https://scikit-learn.org/stable/tutorial/machine_learning_map/) و برای خواندن مستندات، مسیر را دنبال کنید.

### برنامه

وقتی درک روشنی از داده‌هایتان داشته باشید، این نقشه بسیار مفید است؛ می‌توانید مسیرهای آن را «دنبال کنید» تا به یک تصمیم برسید:

- ما داریم >۵۰ نمونه
- می‌خواهیم یک دسته را پیش‌بینی کنیم
- داده‌های برچسب‌گذاری‌شده داریم
- کمتر از ۱۰۰ هزار نمونه داریم
- ✨ می‌توانیم Linear SVC را انتخاب کنیم
- اگر جواب نداد، چون داده‌های عددی داریم
    - می‌توانیم ✨ طبقه‌بند KNeighbors را امتحان کنیم 
      - اگر جواب نداد، ✨ SVC و ✨ طبقه‌بندهای Ensemble را امتحان کنید

این مسیر بسیار مفیدی برای دنبال کردن است.

## تمرین - تقسیم داده‌ها

با دنبال کردن این مسیر، باید کار را با وارد کردن چند کتابخانه آغاز کنیم.

1. کتابخانه‌های موردنیاز را وارد کنید:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. داده‌های آموزشی و آزمایشی خود را تقسیم کنید:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

مجموعهٔ آزمایش را بدون بازنمونه‌گیری نگه دارید تا فقط شامل دستورهای اصلی با توزیع طبیعی کلاس‌هایشان باشد. برای جلوگیری از نشت اطلاعات به مرحلهٔ ارزیابی، SMOTE باید پس از تقسیم‌بندی و فقط روی داده‌های آموزشی اجرا شود. نتایج زیر نمونه هستند؛ امتیازها ممکن است بسته به نسخه‌های کتابخانه و تصادفی‌بودن طبقه‌بند متفاوت باشند.

## طبقه‌بند Linear SVC

خوشه‌بندی بردار پشتیبان (SVC) یکی از اعضای خانوادهٔ روش‌های یادگیری ماشینِ ماشین‌های بردار پشتیبان است (در ادامه بیشتر دربارهٔ آن بیاموزید). در این روش می‌توانید یک «هسته» انتخاب کنید تا نحوهٔ خوشه‌بندی برچسب‌ها را تعیین کنید. پارامتر «C» به «منظم‌سازی» اشاره دارد که تأثیر پارامترها را کنترل می‌کند. هسته می‌تواند یکی از [چندین گزینه](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)باشد؛ در اینجا آن را روی «linear» تنظیم می‌کنیم تا از Linear SVC استفاده کنیم. مقدار پیش‌فرض Probability برابر «false» است؛ در اینجا آن را روی «true» تنظیم می‌کنیم تا برآوردهای احتمال را به دست آوریم. مقدار حالت تصادفی را روی «0» تنظیم می‌کنیم تا داده‌ها برای به‌دست‌آوردن احتمال‌ها درهم‌ریخته شوند.

### تمرین - استفاده از Linear SVC

با ساختن آرایه‌ای از طبقه‌بندها شروع کنید. هنگام آزمایش، به‌تدریج مواردی به این آرایه اضافه خواهید کرد. 

1. با یک Linear SVC شروع کنید:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. مدل خود را با استفاده از Linear SVC آموزش دهید و گزارشی چاپ کنید:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    نتیجه نسبتاً خوب است:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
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

## طبقه‌بند K-Neighbors

K-Neighbors از خانوادهٔ روش‌های یادگیری ماشینِ «neighbors» است که هم برای یادگیری نظارت‌شده و هم برای یادگیری بدون نظارت کاربرد دارد. در این روش، تعداد ازپیش‌تعیین‌شده‌ای نقطه ایجاد می‌شود و داده‌ها پیرامون این نقاط گردآوری می‌شوند تا بتوان برچسب‌های تعمیم‌یافته را برای داده‌ها پیش‌بینی کرد.

### تمرین - استفاده از طبقه‌بند K-Neighbors

طبقه‌بند قبلی خوب بود و با داده‌ها عملکرد مناسبی داشت، اما شاید بتوانیم دقت بیشتری به دست آوریم. طبقه‌بند K-Neighbors را امتحان کنید.

1. یک خط به آرایهٔ طبقه‌بندها اضافه کنید (پس از مورد Linear SVC یک ویرگول بگذارید):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    نتیجه کمی بدتر است:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ دربارهٔ [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## طبقه‌بند بردار پشتیبان

طبقه‌بندهای بردار پشتیبان بخشی از خانوادهٔ [ماشین بردار پشتیبان](https://wikipedia.org/wiki/Support-vector_machine) از روش‌های یادگیری ماشین هستند که برای وظایف طبقه‌بندی و رگرسیون به‌کار می‌روند. SVMها «نمونه‌های آموزشی را به نقاطی در فضا نگاشت می‌کنند» تا فاصلهٔ میان دو دسته را به حداکثر برسانند. داده‌های بعدی نیز به این فضا نگاشت می‌شوند تا دستهٔ آن‌ها قابل پیش‌بینی باشد.

### تمرین - استفاده از طبقه‌بند بردار پشتیبان

بیایید با طبقه‌بند بردار پشتیبان، دقت را کمی بهتر کنیم.

1. پس از مورد K-Neighbors یک ویرگول بگذارید و سپس این خط را اضافه کنید:

    ```python
    'SVC': SVC(),
    ```

    نتیجه بسیار خوب است!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ دربارهٔ [بردارهای پشتیبان](https://scikit-learn.org/stable/modules/svm.html#svm)

## طبقه‌بندهای Ensemble

بیایید مسیر را تا انتها دنبال کنیم، هرچند آزمون قبلی نتیجهٔ بسیار خوبی داشت. بیایید چند «طبقه‌بند Ensemble» را امتحان کنیم، به‌ویژه Random Forest و AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

نتایج به ما امکان می‌دهند Random Forest و AdaBoost را روی همان دستورهای اصلیِ مجموعهٔ آزمایش مقایسه کنیم:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ دربارهٔ [طبقه‌بندهای Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

این روش یادگیری ماشین «پیش‌بینی‌های چند برآوردگر پایه را ترکیب می‌کند» تا کیفیت مدل را بهبود دهد. در مثال ما، از درخت‌های تصادفی و AdaBoost استفاده کردیم. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)، که روشی مبتنی بر میانگین‌گیری است، «جنگلی» از «درخت‌های تصمیم» می‌سازد و در آن‌ها تصادفی‌بودن به کار می‌گیرد تا از بیش‌برازش جلوگیری کند. پارامتر n_estimators روی تعداد درخت‌ها تنظیم می‌شود.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) یک طبقه‌بند را با مجموعه‌داده‌ای برازش می‌دهد و سپس نسخه‌هایی از همان طبقه‌بند را روی همان مجموعه‌داده برازش می‌دهد. این روش روی وزن مواردی که نادرست طبقه‌بندی شده‌اند تمرکز می‌کند و برازش را برای طبقه‌بند بعدی تنظیم می‌کند تا خطا را اصلاح کند.

---

## 🚀 چالش

هر یک از این روش‌ها پارامترهای زیادی دارد که می‌توانید تنظیمشان کنید. دربارهٔ مقادیر پیش‌فرض هرکدام تحقیق کنید و بیندیشید که تغییر این پارامترها چه تأثیری بر کیفیت مدل می‌گذارد.

## [آزمون پس از درس](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## مرور و مطالعهٔ مستقل

در این درس‌ها اصطلاحات تخصصی زیادی به‌کار رفته است؛ پس کمی وقت بگذارید و مرور کنید [این فهرست](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) از اصطلاحات کاربردی!

## تکلیف 

[بازی با پارامترها](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**سلب مسئولیت**:
این سند با استفاده از سرویس ترجمه هوش مصنوعی [Co-op Translator](https://github.com/Azure/co-op-translator) ترجمه شده است. در حالی که ما در تلاش برای دقت هستیم، لطفاً توجه داشته باشید که ترجمه‌های خودکار ممکن است شامل خطاها یا نادرستی‌هایی باشند. سند اصلی به زبان مادری خود باید به عنوان منبع معتبر در نظر گرفته شود. برای اطلاعات حیاتی، ترجمه حرفه‌ای انسانی توصیه می‌شود. ما در قبال هرگونه سوء تفاهم یا برداشت نادرست ناشی از استفاده از این ترجمه مسئولیتی نداریم.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->