# کھانوں کے درجہ بندکار 2

درجہ بندی کے اس دوسرے سبق میں، آپ عددی ڈیٹا کی درجہ بندی کرنے کے مزید طریقے دریافت کریں گے۔ آپ یہ بھی سیکھیں گے کہ ایک درجہ بندکار کو دوسرے پر ترجیح دینے کے کیا نتائج ہو سکتے ہیں۔

## [سبق سے پہلے کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### پیشگی تقاضا

ہم فرض کرتے ہیں کہ آپ نے پچھلے اسباق مکمل کر لیے ہیں اور آپ کے پاس صاف کیا ہوا ڈیٹا سیٹ موجود ہے، اپنے `data` فولڈر میں جس کا نام _صاف کیا ہوا_cuisines.csv_ اس چار اسباق والے فولڈر کی جڑ میں ہے۔

### تیاری

ہم نے آپ کی _notebook.ipynb_ فائل میں صاف کیا ہوا ڈیٹا سیٹ لوڈ کیا ہے اور اسے X اور y ڈیٹا فریمز میں تقسیم کیا ہے، جو ماڈل بنانے کے عمل کے لیے تیار ہیں۔

## درجہ بندی کا نقشہ

پہلے آپ نے Microsoft کی چیٹ شیٹ سے ڈیٹا کی درجہ بندی کرتے وقت دستیاب مختلف اختیارات کے بارے میں سیکھا۔ Scikit-learn بھی ایسی ہی، مگر زیادہ تفصیلی چیٹ شیٹ پیش کرتا ہے، جو آپ کے تخمینہ کاروں کے انتخاب کو مزید محدود کرنے میں مدد دے سکتی ہے (درجہ بندکاروں کے لیے ایک اور اصطلاح):

![Scikit-learn کا ML نقشہ](../../../../translated_images/ur/map.e963a6a51349425a.webp)
> مشورہ: [یہ نقشہ آن لائن دیکھیں](https://scikit-learn.org/stable/tutorial/machine_learning_map/) اور دستاویزات پڑھنے کے لیے راستے پر کلک کرتے جائیں۔

### منصوبہ

جب آپ کو اپنے ڈیٹا کی واضح سمجھ ہو تو یہ نقشہ بہت مددگار ثابت ہوتا ہے، کیونکہ آپ کسی فیصلے تک پہنچنے کے لیے اس کے راستوں پر چل سکتے ہیں:

- ہمارے پاس >50 نمونے ہیں
- ہم ایک زمرے کی پیش گوئی کرنا چاہتے ہیں
- ہمارے پاس لیبل لگا ہوا ڈیٹا ہے
- ہمارے پاس 100K سے کم نمونے ہیں
- ✨ ہم Linear SVC منتخب کر سکتے ہیں
- اگر یہ کام نہ کرے، تو چونکہ ہمارے پاس عددی ڈیٹا ہے
    - ہم ✨ KNeighbors Classifier آزما سکتے ہیں 
      - اگر یہ کام نہ کرے، تو ✨ SVC اور ✨ Ensemble Classifiers آزمائیں

یہ ایک بہت مددگار راستہ ہے جس پر عمل کیا جا سکتا ہے۔

## مشق - ڈیٹا تقسیم کریں

اس راستے پر چلتے ہوئے، ہمیں استعمال کے لیے کچھ لائبریریاں درآمد کرنے سے آغاز کرنا چاہیے۔

1. ضروری لائبریریاں درآمد کریں:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. اپنے تربیتی اور ٹیسٹ ڈیٹا کو تقسیم کریں:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

ٹیسٹ سیٹ کو دوبارہ نمونہ بندی کے بغیر رکھیں تاکہ اس میں صرف اصل ترکیبیں اور ان کی فطری کلاس تقسیم شامل ہو۔ تشخیص میں معلومات کے افشا سے بچنے کے لیے SMOTE کو تقسیم کے بعد صرف تربیتی ڈیٹا پر چلانا ضروری ہے۔ ذیل کے نتائج مثالیں ہیں؛ اسکور لائبریری کے ورژنز اور درجہ بندکار کی بے ترتیبی کے باعث مختلف ہو سکتے ہیں۔

## Linear SVC درجہ بندکار

Support-Vector کلسٹرنگ (SVC) ML تکنیکوں کے Support-Vector machines خاندان کی ذیلی قسم ہے (ان کے بارے میں نیچے مزید جانیں)۔ اس طریقے میں، آپ یہ طے کرنے کے لیے ایک 'kernel' منتخب کر سکتے ہیں کہ لیبلز کو کیسے کلسٹر کیا جائے۔ 'C' پیرامیٹر 'regularization' کو ظاہر کرتا ہے، جو پیرامیٹرز کے اثر کو منضبط کرتا ہے۔ kernel ان میں سے ایک ہو سکتا ہے [متعدد](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)؛ یہاں ہم 'linear' منتخب کرتے ہیں تاکہ Linear SVC سے فائدہ اٹھا سکیں۔ Probability کی ڈیفالٹ قدر 'false' ہے؛ یہاں ہم اسے 'true' کرتے ہیں تاکہ احتمالی تخمینے حاصل ہوں۔ احتمالات حاصل کرنے کے لیے ڈیٹا کو شفل کرنے کی خاطر ہم random state کو '0' پر سیٹ کرتے ہیں۔

### مشق - Linear SVC استعمال کریں

درجہ بندکاروں کی ایک فہرست بنا کر آغاز کریں۔ جانچ کے ساتھ ساتھ آپ اس فہرست میں بتدریج مزید شامل کریں گے۔ 

1. Linear SVC سے آغاز کریں:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC استعمال کرکے اپنے ماڈل کو تربیت دیں اور رپورٹ پرنٹ کریں:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    نتیجہ کافی اچھا ہے:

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

## K-Neighbors درجہ بندکار

K-Neighbors، ML طریقوں کے "neighbors" خاندان کا حصہ ہے، جسے زیرِ نگرانی اور غیر زیرِ نگرانی، دونوں طرح کی تعلیم کے لیے استعمال کیا جا سکتا ہے۔ اس طریقے میں، پہلے سے طے شدہ تعداد میں نقاط بنائے جاتے ہیں اور ان کے اردگرد ڈیٹا جمع کیا جاتا ہے، تاکہ ڈیٹا کے لیے عمومی لیبلز کی پیش گوئی کی جا سکے۔

### مشق - K-Neighbors درجہ بندکار استعمال کریں

پچھلا درجہ بندکار اچھا تھا اور ڈیٹا کے ساتھ بہتر کام کرتا تھا، لیکن شاید ہم زیادہ درستگی حاصل کر سکیں۔ K-Neighbors درجہ بندکار آزمائیں۔

1. اپنی درجہ بندکاروں کی فہرست میں ایک سطر شامل کریں (Linear SVC والے آئٹم کے بعد کوما لگائیں):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    نتیجہ قدرے خراب ہے:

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

    ✅ اس کے بارے میں جانیں [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector درجہ بندکار، [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ایم ایل طریقوں کے خاندان کا حصہ ہیں جو درجہ بندی اور ریگریشن کے کاموں کے لیے استعمال ہوتے ہیں۔ SVMs "تربیتی مثالوں کو خلا میں نقاط پر نقش کرتے ہیں" تاکہ دو زمروں کے درمیان فاصلہ زیادہ سے زیادہ ہو۔ بعد کے ڈیٹا کو بھی اس خلا میں نقش کیا جاتا ہے، تاکہ اس کے زمرے کی پیش گوئی کی جا سکے۔

### مشق - Support Vector Classifier استعمال کریں

آئیے Support Vector Classifier کے ذریعے کچھ بہتر درستگی حاصل کرنے کی کوشش کریں۔

1. K-Neighbors والے آئٹم کے بعد کوما لگائیں، پھر یہ سطر شامل کریں:

    ```python
    'SVC': SVC(),
    ```

    نتیجہ کافی اچھا ہے!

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

    ✅ اس کے بارے میں جانیں [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

آئیے پچھلا ٹیسٹ کافی اچھا ہونے کے باوجود، راستے کے بالکل آخر تک چلتے ہیں۔ آئیے کچھ 'Ensemble Classifiers' آزماتے ہیں، خاص طور پر Random Forest اور AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

نتائج ہمیں انہی اصل ٹیسٹ ترکیبوں پر Random Forest اور AdaBoost کا موازنہ کرنے دیتے ہیں:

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

✅ اس کے بارے میں جانیں [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

مشین لرننگ کا یہ طریقہ ماڈل کے معیار کو بہتر بنانے کے لیے "کئی بنیادی تخمینہ کاروں کی پیش گوئیوں کو یکجا کرتا ہے"۔ ہماری مثال میں، ہم نے Random Trees اور AdaBoost استعمال کیے۔ 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)، اوسط گیری کا ایک طریقہ ہے، جو زیادہ مطابقت سے بچنے کے لیے بے ترتیبی کے ساتھ 'فیصلہ جاتی درختوں' کا ایک 'جنگل' بناتا ہے۔ n_estimators پیرامیٹر درختوں کی تعداد پر سیٹ کیا جاتا ہے۔

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ڈیٹا سیٹ پر ایک درجہ بندکار فٹ کرتا ہے، پھر اسی ڈیٹا سیٹ پر اس درجہ بندکار کی نقول فٹ کرتا ہے۔ یہ غلط درجہ بند کی گئی اشیا کے وزن پر توجہ دیتا ہے اور اگلے درجہ بندکار کی فٹنگ کو درست کرنے کے لیے اسے ایڈجسٹ کرتا ہے۔

---

## 🚀 چیلنج

ان میں سے ہر تکنیک میں بڑی تعداد میں ایسے پیرامیٹرز ہیں جنہیں آپ تبدیل کر سکتے ہیں۔ ہر ایک کے ڈیفالٹ پیرامیٹرز پر تحقیق کریں اور غور کریں کہ ان پیرامیٹرز میں ردوبدل سے ماڈل کے معیار پر کیا اثر پڑے گا۔

## [سبق کے بعد کا کوئز](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## جائزہ اور خود مطالعہ

ان اسباق میں بہت سی اصطلاحات ہیں، اس لیے کچھ دیر نکال کر جائزہ لیں [اس فہرست کا](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) جس میں مفید اصطلاحات ہیں!

## اسائنمنٹ 

[پیرامیٹرز کے ساتھ تجربہ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ڈس کلیمر**:
یہ دستاویز AI ترجمہ سروس [Co-op Translator](https://github.com/Azure/co-op-translator) کے ذریعے ترجمہ کی گئی ہے۔ جبکہ ہم درستگی کے لیے کوشاں ہیں، براہ کرم اس بات سے آگاہ رہیں کہ خودکار ترجمے میں غلطیاں یا عدم درستیاں ہو سکتی ہیں۔ اصل دستاویز اپنے مادری زبان میں مستند ماخذ سمجھی جائے گی۔ حساس معلومات کے لیے پیشہ ور انسانی ترجمہ کی سفارش کی جاتی ہے۔ اس ترجمے کے استعمال سے پیدا ہونے والی کسی بھی غلط فہمی یا غلط تشریح کی ذمہ داری ہم قبول نہیں کرتے۔
<!-- CO-OP TRANSLATOR DISCLAIMER END -->