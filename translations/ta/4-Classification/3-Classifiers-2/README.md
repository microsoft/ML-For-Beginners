# Cuisine classifiers 2

இந்த இரண்டாவது வகைப்பாட்டுப் பாடத்தில், எண் தரவுகளை வகைப்படுத்துவதற்கான மேலும் பல வழிகளை ஆராய்வீர்கள். ஒரு வகைப்பாட்டியை மற்றொன்றுக்குப் பதிலாகத் தேர்ந்தெடுப்பதால் ஏற்படும் விளைவுகளையும் கற்றுக்கொள்வீர்கள்.

## [பாடத்திற்கு முந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### முன்தேவைகள்

முந்தைய பாடங்களை முடித்துவிட்டு, சுத்தம் செய்யப்பட்ட தரவுத்தொகுப்பை உங்கள் `data` எனப் பெயரிடப்பட்ட கோப்புறையில் _சுத்தம் செய்யப்பட்ட_cuisines.csv_ இந்த 4 பாடங்கள் கொண்ட கோப்புறையின் மூலத்தில் வைத்திருப்பதாகக் கருதுகிறோம்.

### தயாரிப்பு

உங்கள் _notebook.ipynb_ கோப்பைச் சுத்தம் செய்யப்பட்ட தரவுத்தொகுப்புடன் ஏற்றி, மாதிரியை உருவாக்கும் செயல்முறைக்குத் தயாராக X மற்றும் y தரவுச்சட்டங்களாகப் பிரித்துள்ளோம்.

## வகைப்பாட்டு வரைபடம்

முன்பு, Microsoft-இன் ஏமாற்றுத் தாளைப் பயன்படுத்தி தரவை வகைப்படுத்தும்போது உங்களுக்குக் கிடைக்கும் பல்வேறு விருப்பங்களைப் பற்றி கற்றுக்கொண்டீர்கள். Scikit-learn இதேபோன்ற, ஆனால் இன்னும் விரிவான ஏமாற்றுத் தாளை வழங்குகிறது. இது உங்கள் மதிப்பீட்டாளர்களின் தேர்வைக் குறுக்க மேலும் உதவும் (வகைப்பாட்டிகளுக்கான மற்றொரு சொல்):

![Scikit-learn வழங்கும் ML வரைபடம்](../../../../translated_images/ta/map.e963a6a51349425a.webp)
> குறிப்பு: [இந்த வரைபடத்தை இணையத்தில் பார்வையிடுங்கள்](https://scikit-learn.org/stable/tutorial/machine_learning_map/) ஆவணங்களைப் படிக்க, பாதையில் உள்ள ஒவ்வொரு படியையும் சொடுக்குங்கள்.

### திட்டம்

உங்கள் தரவைத் தெளிவாகப் புரிந்துகொண்ட பிறகு இந்த வரைபடம் மிகவும் உதவியாக இருக்கும்; முடிவை எட்டுவதற்காக அதன் பாதைகளில் நீங்கள் 'நடந்து செல்லலாம்':

- எங்களிடம் உள்ளவை >50 மாதிரிகள்
- ஒரு வகையை முன்கணிக்க விரும்புகிறோம்
- எங்களிடம் பெயரிடப்பட்ட தரவு உள்ளது
- எங்களிடம் 100K-க்கும் குறைவான மாதிரிகள் உள்ளன
- ✨ Linear SVC-ஐத் தேர்ந்தெடுக்கலாம்
- அது வேலை செய்யாவிட்டால், எங்களிடம் எண் தரவு இருப்பதால்
    - ✨ KNeighbors Classifier-ஐ முயற்சிக்கலாம் 
      - அது வேலை செய்யாவிட்டால், ✨ SVC மற்றும் ✨ Ensemble Classifiers-ஐ முயற்சிக்கலாம்

பின்பற்றுவதற்கு இது மிகவும் உதவிகரமான பாதையாகும்.

## பயிற்சி - தரவைப் பிரித்தல்

இந்தப் பாதையைப் பின்பற்றி, பயன்படுத்த வேண்டிய சில நூலகங்களை இறக்குமதி செய்வதிலிருந்து தொடங்க வேண்டும்.

1. தேவையான நூலகங்களை இறக்குமதி செய்யுங்கள்:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. உங்கள் பயிற்சி மற்றும் சோதனைத் தரவைப் பிரியுங்கள்:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

சோதனைத் தொகுப்பை மறுமாதிரி செய்யாமல் வைத்திருங்கள்; அதில் இயல்பான வகுப்பு விகிதத்தைக் கொண்ட அசல் சமையல் குறிப்புகள் மட்டுமே இருக்க வேண்டும். மதிப்பீட்டுத் தகவல் கசிவதைத் தவிர்க்க, SMOTE-ஐ பிரித்த பிறகு பயிற்சித் தரவில் மட்டுமே இயக்க வேண்டும். கீழே உள்ள முடிவுகள் எடுத்துக்காட்டுகள்; நூலகப் பதிப்புகள் மற்றும் வகைப்பாட்டியின் சீரற்ற தன்மையைப் பொறுத்து மதிப்பெண்கள் மாறலாம்.

## Linear SVC வகைப்பாட்டி

ஆதரவு-வெக்டர் தொகுத்தல் (SVC) என்பது ML நுட்பங்களின் Support-Vector machines குடும்பத்தைச் சேர்ந்த ஒரு வகையாகும் (இவற்றைப் பற்றி மேலும் அறிய கீழே பார்க்கவும்). இந்த முறையில், லேபிள்களை எவ்வாறு தொகுக்க வேண்டும் என்பதைத் தீர்மானிக்க நீங்கள் ஒரு 'kernel'-ஐத் தேர்ந்தெடுக்கலாம். 'C' அளவுரு, அளவுருக்களின் தாக்கத்தைக் கட்டுப்படுத்தும் 'regularization'-ஐக் குறிக்கிறது. kernel பின்வருவனவற்றில் ஒன்றாக இருக்கலாம் [பலவற்றில் ஒன்று](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); இங்கே, நேரியல் SVC-ஐப் பயன்படுத்துவதை உறுதிசெய்ய அதை 'linear' என அமைக்கிறோம். Probability இயல்பாகவே 'false' ஆக இருக்கும்; நிகழ்தகவு மதிப்பீடுகளைப் பெற இங்கே அதை 'true' என அமைக்கிறோம். நிகழ்தகவுகளைப் பெற தரவை வரிசைமாற்ற, random state-ஐ '0' என அமைக்கிறோம்.

### பயிற்சி - நேரியல் SVC-ஐப் பயன்படுத்துதல்

வகைப்பாட்டிகளின் வரிசையை உருவாக்குவதில் தொடங்குங்கள். சோதிக்கும்போது இந்த வரிசையில் படிப்படியாக மேலும் வகைப்பாட்டிகளைச் சேர்ப்பீர்கள். 

1. Linear SVC-இல் தொடங்குங்கள்:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC-ஐப் பயன்படுத்தி உங்கள் மாதிரிக்குப் பயிற்சியளித்து, அறிக்கையை அச்சிடுங்கள்:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    முடிவு மிகவும் நன்றாக உள்ளது:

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

## K-Neighbors வகைப்பாட்டி

K-Neighbors என்பது "neighbors" எனப்படும் ML முறைகளின் குடும்பத்தைச் சேர்ந்தது; இது மேற்பார்வையுடனும் மேற்பார்வையற்றும் கற்றலுக்குப் பயன்படுத்தப்படலாம். இந்த முறையில், முன்கூட்டியே நிர்ணயிக்கப்பட்ட எண்ணிக்கையிலான புள்ளிகள் உருவாக்கப்பட்டு, அவற்றைச் சுற்றி தரவு திரட்டப்படுகிறது; இதன் மூலம் தரவுக்கான பொதுமைப்படுத்தப்பட்ட லேபிள்களை முன்கணிக்க முடியும்.

### பயிற்சி - K-Neighbors வகைப்பாட்டியைப் பயன்படுத்துதல்

முந்தைய வகைப்பாட்டி நன்றாகச் செயல்பட்டு, தரவுடனும் சிறப்பாகப் பொருந்தியது; ஆனால் இன்னும் துல்லியமாகச் செய்ய முடியுமா? K-Neighbors வகைப்பாட்டியை முயற்சிக்கவும்.

1. உங்கள் வகைப்பாட்டிகளின் வரிசையில் ஒரு வரியைச் சேர்க்கவும் (Linear SVC உருப்படிக்குப் பிறகு காற்புள்ளியைச் சேர்க்கவும்):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    முடிவு சற்றே மோசமாக உள்ளது:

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

    ✅ இதைப் பற்றி அறிக [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector வகைப்பாட்டிகள், ML முறைகளின் [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) குடும்பத்தைச் சேர்ந்தவை; இவை வகைப்பாடு மற்றும் பின்னடைவு பணிகளுக்குப் பயன்படுத்தப்படுகின்றன. SVM-கள், இரண்டு வகைகளுக்கிடையிலான தூரத்தை அதிகப்படுத்துவதற்காக "பயிற்சி எடுத்துக்காட்டுகளை வெளியில் உள்ள புள்ளிகளாக வரைபடமிடுகின்றன". பின்னர் வரும் தரவு இந்த வெளியில் வரைபடமிடப்படுவதால், அதன் வகையை முன்கணிக்க முடியும்.

### பயிற்சி - Support Vector Classifier-ஐப் பயன்படுத்துதல்

Support Vector Classifier மூலம் இன்னும் சிறந்த துல்லியத்தைப் பெற முயற்சிப்போம்.

1. K-Neighbors உருப்படிக்குப் பிறகு காற்புள்ளியைச் சேர்த்து, பின்னர் இந்த வரியைச் சேர்க்கவும்:

    ```python
    'SVC': SVC(),
    ```

    முடிவு மிகவும் நன்றாக உள்ளது!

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

    ✅ இதைப் பற்றி அறிக [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble வகைப்பாட்டிகள்

முந்தைய சோதனை மிகவும் நன்றாக இருந்தபோதிலும், பாதையின் இறுதிவரை செல்வோம். சில 'Ensemble Classifiers'-ஐ முயற்சிப்போம்; குறிப்பாக Random Forest மற்றும் AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

அசல் சோதனைச் சமையல் குறிப்புகளில் Random Forest மற்றும் AdaBoost ஆகியவற்றை ஒப்பிட முடிவுகள் உதவுகின்றன:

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

✅ இதைப் பற்றி அறிக [Ensemble வகைப்பாட்டிகள்](https://scikit-learn.org/stable/modules/ensemble.html)

இந்த Machine Learning முறையானது, மாதிரியின் தரத்தை மேம்படுத்துவதற்காக "பல அடிப்படை மதிப்பீட்டாளர்களின் முன்கணிப்புகளை ஒன்றிணைக்கிறது". எங்கள் எடுத்துக்காட்டில், Random Trees மற்றும் AdaBoost-ஐப் பயன்படுத்தினோம். 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), சராசரியைக் கணக்கிடும் முறையான இது, மிகையாகப் பொருந்துவதைத் தவிர்ப்பதற்காக சீரற்ற தன்மையுடன் கூடிய 'முடிவு மரங்களின்' 'காட்டை' உருவாக்குகிறது. n_estimators அளவுரு மரங்களின் எண்ணிக்கையாக அமைக்கப்படுகிறது.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ஒரு தரவுத்தொகுப்பில் வகைப்பாட்டிக்குப் பொருத்தம் செய்து, பின்னர் அதே தரவுத்தொகுப்பில் அந்த வகைப்பாட்டியின் நகல்களைப் பொருத்துகிறது. தவறாக வகைப்படுத்தப்பட்ட உருப்படிகளின் எடைகளில் கவனம் செலுத்தி, அடுத்த வகைப்பாட்டியின் பொருத்தத்தைச் சரிசெய்வதன் மூலம் அவற்றைத் திருத்துகிறது.

---

## 🚀சவால்

இந்த நுட்பங்கள் ஒவ்வொன்றிலும் மாற்றக்கூடிய பல அளவுருக்கள் உள்ளன. ஒவ்வொன்றின் இயல்புநிலை அளவுருக்களையும் ஆராய்ந்து, அவற்றை மாற்றுவது மாதிரியின் தரத்திற்கு என்ன பொருள் தரும் என்று சிந்தியுங்கள்.

## [பாடத்திற்குப் பிந்தைய வினாடி வினா](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## மீளாய்வு மற்றும் சுயபயிற்சி

இந்தப் பாடங்களில் நிறைய தொழில்நுட்பச் சொற்கள் உள்ளன; எனவே சிறிது நேரம் ஒதுக்கி [இந்தப் பட்டியலை](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) பயனுள்ள கலைச்சொற்களுடன் மீளாய்வு செய்யுங்கள்!

## பணி 

[அளவுருக்களுடன் விளையாடுதல்](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**மறுப்பு**:
இந்த ஆவணம் AI மொழிபெயர்ப்பு சேவை [Co-op Translator](https://github.com/Azure/co-op-translator) பயன்படுத்தி மொழிபெயர்க்கப்பட்டுள்ளது. நாங்கள் துல்லியத்திற்காக முயற்சி செய்துள்ளோம், ஆனால் தானாக செய்யப்படும் மொழிபெயர்ப்புகளில் பிழைகள் அல்லது தவறுகள் இருக்கலாம் என்பதை கவனத்தில் கொள்ளவும். அசல் ஆவணம் அதன் தாய்மொழியில் அதிகாரப்பூர்வ ஆதாரமாக கருதப்பட வேண்டும். முக்கியமான தகவல்களுக்கு, தொழில்நுட்பமான மனித மொழிபெயர்ப்பு பரிந்துரைக்கப்படுகிறது. இந்த மொழிபெயர்ப்பைப் பயன்படுத்துவதால் ஏற்படும் எந்த தவறான புரிதல்கள் அல்லது தவறான விளக்கத்திற்கும் நாங்கள் பொறுப்பில்வில்லை.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->