# មេរៀនទី ២៖ ឧបករណ៍ចាត់ថ្នាក់ម្ហូប

នៅក្នុងមេរៀនចាត់ថ្នាក់ទីពីរនេះ អ្នកនឹងស្វែងយល់ពីវិធីច្រើនទៀតក្នុងការចាត់ថ្នាក់ទិន្នន័យជាលេខ។ អ្នកក៏នឹងរៀនអំពីផលវិបាកនៃការជ្រើសរើសឧបករណ៍ចាត់ថ្នាក់មួយជំនួសឱ្យឧបករណ៍ចាត់ថ្នាក់មួយទៀត។

## [សំណួរខ្លីមុនមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### តម្រូវការជាមុន

យើងសន្មតថាអ្នកបានបញ្ចប់មេរៀនមុនៗ ហើយមានសំណុំទិន្នន័យដែលបានសម្អាតរួចនៅក្នុងថត `data` ដែលមានឈ្មោះថា _cleaned_cuisines.csv_ នៅថតដើមនៃថតមេរៀនទាំង ៤ នេះ។

### ការរៀបចំ

យើងបានផ្ទុកឯកសារ _notebook.ipynb_ របស់អ្នកជាមួយសំណុំទិន្នន័យដែលបានសម្អាតរួច ហើយបានបែងចែកវាទៅជា DataFrame X និង y រួចហើយ ដើម្បីត្រៀមសម្រាប់ដំណើរការបង្កើតម៉ូដែល។

## ផែនទីសម្រាប់ការចាត់ថ្នាក់

ពីមុន អ្នកបានសិក្សាអំពីជម្រើសផ្សេងៗដែលអ្នកមាននៅពេលចាត់ថ្នាក់ទិន្នន័យ ដោយប្រើសន្លឹកណែនាំរហ័សរបស់ Microsoft។ Scikit-learn ផ្តល់សន្លឹកណែនាំរហ័សស្រដៀងគ្នា ប៉ុន្តែមានលម្អិតច្រើនជាង ដែលអាចជួយបង្រួមជម្រើសរបស់អ្នកសម្រាប់ការប៉ាន់ស្មាន (ជាពាក្យមួយទៀតសម្រាប់ឧបករណ៍ចាត់ថ្នាក់):

![ផែនទី ML ពី Scikit-learn](../../../../translated_images/km/map.e963a6a51349425a.webp)
> គន្លឹះ៖ [ចូលមើលផែនទីនេះតាមអ៊ីនធឺណិត](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ហើយចុចតាមផ្លូវ ដើម្បីអានឯកសារណែនាំ។

### ផែនការ

ផែនទីនេះមានប្រយោជន៍ខ្លាំង នៅពេលអ្នកយល់ច្បាស់អំពីទិន្នន័យរបស់អ្នក ព្រោះអ្នកអាច «ដើរ» តាមផ្លូវនានា ដើម្បីសម្រេចចិត្ត៖

- យើងមាន >គំរូចំនួន ៥០
- យើងចង់ព្យាករណ៍ប្រភេទមួយ
- យើងមានទិន្នន័យដែលបានដាក់ស្លាក
- យើងមានគំរូតិចជាង ១០០K
- ✨ យើងអាចជ្រើសរើស Linear SVC
- ប្រសិនបើវាមិនដំណើរការ ដោយសារយើងមានទិន្នន័យជាលេខ
    - យើងអាចសាកល្បង ✨ KNeighbors Classifier 
      - ប្រសិនបើវាមិនដំណើរការ សាកល្បង ✨ SVC និង ✨ Ensemble Classifiers

នេះជាផ្លូវដែលមានប្រយោជន៍ខ្លាំងសម្រាប់ដើរតាម។

## លំហាត់ - បំបែកទិន្នន័យ

តាមផ្លូវនេះ យើងគួរចាប់ផ្តើមដោយនាំចូលបណ្ណាល័យមួយចំនួនដើម្បីប្រើ។

1. នាំចូលបណ្ណាល័យដែលត្រូវការ៖

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. បំបែកទិន្នន័យហ្វឹកហាត់ និងទិន្នន័យសាកល្បងរបស់អ្នក៖

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

រក្សាសំណុំទិន្នន័យសាកល្បងដោយមិនធ្វើការកែសមាមាត្រគំរូ ដើម្បីឱ្យវាមានតែរូបមន្តដើម និងការបែងចែកថ្នាក់តាមធម្មជាតិរបស់វាប៉ុណ្ណោះ។ ត្រូវដំណើរការ SMOTE បន្ទាប់ពីការបំបែក ហើយប្រើតែទិន្នន័យហ្វឹកហាត់ប៉ុណ្ណោះ ដើម្បីជៀសវាងការលេចធ្លាយព័ត៌មានទៅក្នុងការវាយតម្លៃ។ លទ្ធផលខាងក្រោមគ្រាន់តែជាឧទាហរណ៍ប៉ុណ្ណោះ ពិន្ទុអាចខុសគ្នាតាមកំណែបណ្ណាល័យ និងភាពចៃដន្យរបស់ឧបករណ៍ចាត់ថ្នាក់។

## ឧបករណ៍ចាត់ថ្នាក់ Linear SVC

ការចង្កោម Support-Vector (SVC) ជាផ្នែកមួយនៃគ្រួសារបច្ចេកទេស ML របស់ Support-Vector machines (ស្វែងយល់បន្ថែមអំពីទាំងនេះនៅខាងក្រោម)។ ក្នុងវិធីសាស្ត្រនេះ អ្នកអាចជ្រើសរើស «kernel» ដើម្បីកំណត់របៀបចង្កោមស្លាក។ ប៉ារ៉ាម៉ែត្រ «C» សំដៅលើ «regularization» ដែលគ្រប់គ្រងឥទ្ធិពលរបស់ប៉ារ៉ាម៉ែត្រ។ Kernel អាចជាមួយក្នុងចំណោម [ជម្រើសជាច្រើន](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); នៅទីនេះ យើងកំណត់វាទៅជា «linear» ដើម្បីប្រាកដថាយើងប្រើប្រាស់ Linear SVC។ តាមលំនាំដើម Probability កំណត់ជា «false»; នៅទីនេះ យើងកំណត់វាទៅជា «true» ដើម្បីប្រមូលការប៉ាន់ប្រមាណប្រូបាប៊ីលីតេ។ យើងកំណត់ random state ទៅជា «0» ដើម្បីសាប់ទិន្នន័យ និងទទួលបានប្រូបាប៊ីលីតេ។

### លំហាត់ - អនុវត្ត Linear SVC

ចាប់ផ្តើមដោយបង្កើតអារេឧបករណ៍ចាត់ថ្នាក់។ អ្នកនឹងបន្ថែមឧបករណ៍ចាត់ថ្នាក់បន្តិចម្តងៗទៅក្នុងអារេនេះ នៅពេលយើងធ្វើតេស្ត។ 

1. ចាប់ផ្តើមជាមួយ Linear SVC៖

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. ហ្វឹកហាត់ម៉ូដែលរបស់អ្នកដោយប្រើ Linear SVC ហើយបង្ហាញរបាយការណ៍៖

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    លទ្ធផលគឺល្អគួរសម៖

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

## ឧបករណ៍ចាត់ថ្នាក់ K-Neighbors

K-Neighbors ជាផ្នែកមួយនៃគ្រួសារ «neighbors» នៃវិធីសាស្ត្រ ML ដែលអាចប្រើសម្រាប់ការរៀនទាំងមានការត្រួតពិនិត្យ និងគ្មានការត្រួតពិនិត្យ។ ក្នុងវិធីសាស្ត្រនេះ ចំណុចចំនួនដែលបានកំណត់ជាមុនត្រូវបានបង្កើតឡើង ហើយទិន្នន័យត្រូវបានប្រមូលផ្តុំជុំវិញចំណុចទាំងនោះ ដើម្បីឱ្យអាចព្យាករណ៍ស្លាកទូទៅសម្រាប់ទិន្នន័យបាន។

### លំហាត់ - អនុវត្តឧបករណ៍ចាត់ថ្នាក់ K-Neighbors

ឧបករណ៍ចាត់ថ្នាក់មុនល្អ ហើយដំណើរការល្អជាមួយទិន្នន័យ ប៉ុន្តែប្រហែលជាយើងអាចទទួលបានភាពត្រឹមត្រូវកាន់តែប្រសើរ។ សាកល្បងឧបករណ៍ចាត់ថ្នាក់ K-Neighbors។

1. បន្ថែមបន្ទាត់មួយទៅក្នុងអារេឧបករណ៍ចាត់ថ្នាក់របស់អ្នក (បន្ថែមសញ្ញាក្បៀសបន្ទាប់ពីធាតុ Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    លទ្ធផលអន់បន្តិច៖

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

    ✅ ស្វែងយល់អំពី [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## ឧបករណ៍ចាត់ថ្នាក់ Support Vector

ឧបករណ៍ចាត់ថ្នាក់ Support-Vector ជាផ្នែកមួយនៃគ្រួសារ [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) នៃវិធីសាស្ត្រ ML ដែលប្រើសម្រាប់កិច្ចការចាត់ថ្នាក់ និងតំរែតំរង់។ SVM «ផ្គូផ្គងឧទាហរណ៍ហ្វឹកហាត់ទៅនឹងចំណុចក្នុងលំហ» ដើម្បីបង្កើនចម្ងាយរវាងប្រភេទពីរ។ ទិន្នន័យបន្ទាប់ត្រូវបានផ្គូផ្គងទៅក្នុងលំហនេះ ដើម្បីឱ្យអាចព្យាករណ៍ប្រភេទរបស់វាបាន។

### លំហាត់ - អនុវត្តឧបករណ៍ចាត់ថ្នាក់ Support Vector

តោះសាកល្បងបង្កើនភាពត្រឹមត្រូវបន្តិចដោយប្រើឧបករណ៍ចាត់ថ្នាក់ Support Vector។

1. បន្ថែមសញ្ញាក្បៀសបន្ទាប់ពីធាតុ K-Neighbors រួចបន្ថែមបន្ទាត់នេះ៖

    ```python
    'SVC': SVC(),
    ```

    លទ្ធផលគឺល្អណាស់!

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

    ✅ ស្វែងយល់អំពី [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## ឧបករណ៍ចាត់ថ្នាក់ Ensemble

តោះដើរតាមផ្លូវនេះរហូតដល់ទីបញ្ចប់ ទោះបីជាការសាកល្បងមុនល្អណាស់ក៏ដោយ។ តោះសាកល្បង «Ensemble Classifiers» មួយចំនួន ជាពិសេស Random Forest និង AdaBoost៖

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

លទ្ធផលអនុញ្ញាតឱ្យយើងប្រៀបធៀប Random Forest និង AdaBoost លើរូបមន្តសាកល្បងដើមដូចគ្នា៖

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

✅ ស្វែងយល់អំពី [ឧបករណ៍ចាត់ថ្នាក់ Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

វិធីសាស្ត្រ Machine Learning នេះ «រួមបញ្ចូលការព្យាករណ៍របស់ឧបករណ៍ប៉ាន់ស្មានមូលដ្ឋានជាច្រើន» ដើម្បីបង្កើនគុណភាពម៉ូដែល។ ក្នុងឧទាហរណ៍របស់យើង យើងបានប្រើ Random Trees និង AdaBoost។ 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)ដែលជាវិធីសាស្ត្រធ្វើមធ្យមភាគ បង្កើត «ព្រៃ» នៃ «មែកធាងសម្រេចចិត្ត» ដែលបញ្ចូលភាពចៃដន្យ ដើម្បីជៀសវាងការហ្វឹកហាត់ហួសកម្រិត។ ប៉ារ៉ាម៉ែត្រ n_estimators ត្រូវបានកំណត់ទៅតាមចំនួនមែកធាង។

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ហ្វឹកហាត់ឧបករណ៍ចាត់ថ្នាក់មួយលើសំណុំទិន្នន័យ រួចហ្វឹកហាត់ច្បាប់ចម្លងរបស់ឧបករណ៍ចាត់ថ្នាក់នោះលើសំណុំទិន្នន័យដដែល។ វាផ្តោតលើទម្ងន់របស់ធាតុដែលត្រូវបានចាត់ថ្នាក់ខុស ហើយកែសម្រួលការផ្គូផ្គងសម្រាប់ឧបករណ៍ចាត់ថ្នាក់បន្ទាប់ ដើម្បីកែតម្រូវកំហុស។

---

## 🚀 បញ្ហាប្រឈម

បច្ចេកទេសនីមួយៗទាំងនេះមានប៉ារ៉ាម៉ែត្រជាច្រើនដែលអ្នកអាចកែតម្រូវបាន។ ស្រាវជ្រាវប៉ារ៉ាម៉ែត្រលំនាំដើមរបស់បច្ចេកទេសនីមួយៗ ហើយពិចារណាថាការកែតម្រូវប៉ារ៉ាម៉ែត្រទាំងនេះមានន័យយ៉ាងណាចំពោះគុណភាពម៉ូដែល។

## [សំណួរខ្លីក្រោយមេរៀន](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## ពិនិត្យឡើងវិញ និងសិក្សាដោយខ្លួនឯង

មេរៀនទាំងនេះមានពាក្យបច្ចេកទេសច្រើន ដូច្នេះសូមចំណាយពេលបន្តិចពិនិត្យឡើងវិញនូវ [បញ្ជីនេះ](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) នៃពាក្យសព្ទមានប្រយោជន៍!

## កិច្ចការ 

[សាកល្បងជាមួយប៉ារ៉ាម៉ែត្រ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ការបដិសេធ**:
ឯកសារនេះត្រូវបានបម្លែងភាសា ដោយប្រើសេវាបម្លែងភាសា AI [Co-op Translator](https://github.com/Azure/co-op-translator)។ ទោះយើងខ្ញុំមានក្តីប្រាថ្នាឱ្យបានច្បាស់លាស់ តែសូមយល់ដឹងថាការបម្លែងដោយស្វ័យប្រវត្តិក៏អាចមានកំហុសឬភាពមិនត្រឹមត្រូវ។ ឯកសារដើមជាភាសាទីតាំងគួរត្រូវបានគេប្រើជាប្រភពច្បាស់លាស់។ សម្រាប់ព័ត៌មានសំខាន់ៗ សូមណែនាំឱ្យប្រើប្រាស់ការប្រែដោយមនុស្សជំនាញ។ យើងខ្ញុំមិនទទួលខុសត្រូវចំពោះការយល់ច្រឡំ ឬការបកស្រាយខុសបន្ទាប់ពីការប្រើប្រាស់ការបម្លែងនេះនោះទេ។
<!-- CO-OP TRANSLATOR DISCLAIMER END -->