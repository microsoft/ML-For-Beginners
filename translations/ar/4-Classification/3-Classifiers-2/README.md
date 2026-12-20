# تصنيفات المأكولات 2

في درس التصنيف الثاني هذا، ستستكشف مزيدًا من الطرق لتصنيف البيانات الرقمية. وستتعلم أيضًا عواقب اختيار مصنّف دون غيره.

## [اختبار ما قبل الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### المتطلبات الأساسية

نفترض أنك أكملت الدروس السابقة وأن لديك مجموعة بيانات منظّفة في المجلد `data` المسمّى _المنظّف_cuisines.csv_ في جذر هذا المجلد الذي يضم 4 دروس.

### التحضير

لقد حمّلنا ملفك _notebook.ipynb_ الذي يحتوي على مجموعة البيانات المنظّفة، وقسّمناها إلى إطاري بيانات X وy، لتكون جاهزة لعملية بناء النموذج.

## خريطة التصنيف

تعلمت سابقًا الخيارات المتنوعة المتاحة لك عند تصنيف البيانات باستخدام ورقة الغش من Microsoft. وتقدم Scikit-learn ورقة غش مشابهة، لكنها أكثر تفصيلًا، ويمكن أن تساعدك أكثر على تضييق نطاق المقدِّرات التي تختارها (وهو مصطلح آخر للمصنّفات):

![خريطة تعلم الآلة من Scikit-learn](../../../../translated_images/ar/map.e963a6a51349425a.webp)
> نصيحة: [زُر هذه الخريطة عبر الإنترنت](https://scikit-learn.org/stable/tutorial/machine_learning_map/) وانقر على المسار للاطلاع على الوثائق.

### الخطة

هذه الخريطة مفيدة جدًا عندما تفهم بياناتك بوضوح، إذ يمكنك «السير» على مساراتها للوصول إلى قرار:

- لدينا >50 عينة
- نريد التنبؤ بفئة
- لدينا بيانات معنونة
- لدينا أقل من 100 ألف عينة
- ✨ يمكننا اختيار Linear SVC
- إذا لم ينجح ذلك، فبما أن لدينا بيانات رقمية
    - يمكننا تجربة مصنّف ✨ KNeighbors 
      - إذا لم ينجح ذلك، فجرّب ✨ SVC ومصنّفات ✨ التجميع

هذا مسار مفيد جدًا لاتباعه.

## تمرين - تقسيم البيانات

باتباع هذا المسار، ينبغي أن نبدأ باستيراد بعض المكتبات لاستخدامها.

1. استورد المكتبات المطلوبة:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. قسّم بيانات التدريب والاختبار:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

أبقِ مجموعة الاختبار دون إعادة أخذ العينات حتى لا تحتوي إلا على الوصفات الأصلية وتوزيع فئاتها الطبيعي. يجب تشغيل SMOTE بعد التقسيم، على بيانات التدريب فقط، لتجنب تسرّب المعلومات إلى التقييم. النتائج أدناه أمثلة؛ وقد تختلف الدرجات باختلاف إصدارات المكتبات والعشوائية في المصنّف.

## مصنّف Linear SVC

تجميع متجهات الدعم (SVC) هو فرع من عائلة تقنيات تعلم الآلة المعروفة بآلات متجهات الدعم (تعرّف على المزيد عنها أدناه). في هذه الطريقة، يمكنك اختيار «نواة» لتحديد كيفية تجميع التسميات. وتشير المعلمة 'C' إلى «التنظيم»، الذي يضبط تأثير المعلمات. ويمكن أن تكون النواة واحدة من [عدة خيارات](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)؛ ونضبطها هنا على 'linear' لضمان الاستفادة من Linear SVC. تكون قيمة Probability افتراضيًا 'false'؛ ونضبطها هنا على 'true' للحصول على تقديرات احتمالية. ونضبط الحالة العشوائية على '0' لخلط البيانات والحصول على الاحتمالات.

### تمرين - تطبيق Linear SVC

ابدأ بإنشاء مصفوفة للمصنّفات. ستضيف إليها تدريجيًا أثناء الاختبار. 

1. ابدأ بـ Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. درّب نموذجك باستخدام Linear SVC واطبع تقريرًا:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    النتيجة جيدة جدًا:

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

## مصنّف K-Neighbors

ينتمي K-Neighbors إلى عائلة أساليب تعلم الآلة «الجيران»، التي يمكن استخدامها للتعلم الخاضع للإشراف وغير الخاضع له. في هذه الطريقة، يُنشأ عدد محدد مسبقًا من النقاط، وتُجمّع البيانات حول هذه النقاط بحيث يمكن التنبؤ بتسميات معممة للبيانات.

### تمرين - تطبيق مصنّف K-Neighbors

كان المصنّف السابق جيدًا وأدّى عمله جيدًا مع البيانات، لكن ربما يمكننا تحسين الدقة. جرّب مصنّف K-Neighbors.

1. أضف سطرًا إلى مصفوفة المصنّفات (أضف فاصلة بعد عنصر Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    النتيجة أسوأ قليلًا:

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

    ✅ تعرّف على [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## مصنّف متجهات الدعم

تنتمي مصنّفات متجهات الدعم إلى عائلة [آلات متجهات الدعم](https://wikipedia.org/wiki/Support-vector_machine) من أساليب تعلم الآلة المستخدمة لمهام التصنيف والانحدار. تقوم SVMs «بإسقاط أمثلة التدريب على نقاط في الفضاء» لزيادة المسافة بين فئتين إلى أقصى حد. ثم تُسقط البيانات اللاحقة في هذا الفضاء كي يمكن التنبؤ بفئتها.

### تمرين - تطبيق مصنّف متجهات الدعم

لنجرب تحسين الدقة قليلًا باستخدام مصنّف متجهات الدعم.

1. أضف فاصلة بعد عنصر K-Neighbors، ثم أضف هذا السطر:

    ```python
    'SVC': SVC(),
    ```

    النتيجة جيدة جدًا!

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

    ✅ تعرّف على [متجهات الدعم](https://scikit-learn.org/stable/modules/svm.html#svm)

## مصنّفات التجميع

لنتبع المسار حتى نهايته، رغم أن الاختبار السابق كان جيدًا جدًا. لنجرب بعض «مصنّفات التجميع»، وتحديدًا Random Forest وAdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

تتيح لنا النتائج مقارنة Random Forest وAdaBoost على وصفات الاختبار الأصلية نفسها:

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

✅ تعرّف على [مصنّفات التجميع](https://scikit-learn.org/stable/modules/ensemble.html)

تعمل طريقة تعلم الآلة هذه على «دمج تنبؤات عدة مقدِّرات أساسية» لتحسين جودة النموذج. في مثالنا، استخدمنا Random Trees وAdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)وهي طريقة تعتمد على المتوسط، تنشئ «غابة» من «أشجار القرار» الممزوجة بالعشوائية لتجنب فرط التكيّف. أما المعلمة n_estimators n_estimators

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) يلائم مصنّفًا لمجموعة بيانات، ثم يلائم نسخًا من ذلك المصنّف لمجموعة البيانات نفسها. ويركز على أوزان العناصر المصنّفة على نحو خاطئ، ويعدّل الملاءمة للمصنّف التالي كي يصححها.

---

## 🚀تحدٍ

لكل واحدة من هذه التقنيات عدد كبير من المعلمات التي يمكنك ضبطها. ابحث عن القيم الافتراضية لمعلمات كل تقنية، وفكّر فيما قد يعنيه ضبطها لجودة النموذج.

## [اختبار ما بعد الدرس](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## مراجعة ودراسة ذاتية

تتضمن هذه الدروس الكثير من المصطلحات المتخصصة، لذا خصص دقيقة لمراجعة [هذه القائمة](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) بالمصطلحات المفيدة!

## الواجب 

[التلاعب بالمعلمات](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**تنويه**:
تمت ترجمة هذا المستند باستخدام خدمة الترجمة بالذكاء الاصطناعي [Co-op Translator](https://github.com/Azure/co-op-translator). بينما نسعى للدقة، يرجى العلم أن الترجمات الآلية قد تحتوي على أخطاء أو عدم دقة. يجب اعتبار المستند الأصلي بلغته الأصلية المصدر الرسمي والمعتمد. للمعلومات الهامة، يُنصح بالاستعانة بترجمة بشرية محترفة. نحن غير مسؤولين عن أي سوء فهم أو تفسير ناتج عن استخدام هذه الترجمة.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->