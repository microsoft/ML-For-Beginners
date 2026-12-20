# Cuisine classifiers 2

या दुसऱ्या वर्गीकरणाच्या धड्यात, संख्यात्मक डेटाचे वर्गीकरण करण्याचे आणखी मार्ग तुम्ही जाणून घ्याल. एका वर्गीकारकाऐवजी दुसरा निवडण्याचे परिणामही तुम्हाला समजतील.

## [धड्यापूर्वीची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### पूर्वअट

तुम्ही मागील धडे पूर्ण केले आहेत आणि तुमच्या `data` फोल्डरमध्ये _स्वच्छ केलेली_cuisines.csv_ या 4 धड्यांच्या फोल्डरच्या मूळ निर्देशिकेत आहे, असे आम्ही गृहीत धरतो.

### तयारी

आम्ही तुमची _notebook.ipynb_ फाइल स्वच्छ केलेल्या डेटासेटसह लोड केली आहे आणि मॉडेल तयार करण्याच्या प्रक्रियेसाठी तयार असलेल्या X आणि y डेटाफ्रेममध्ये तिचे विभाजन केले आहे.

## वर्गीकरणाचा नकाशा

याआधी, Microsoft च्या मार्गदर्शक पत्रकाचा वापर करून डेटाचे वर्गीकरण करताना उपलब्ध असलेल्या विविध पर्यायांबद्दल तुम्ही शिकलात. Scikit-learn मध्ये यासारखेच, पण अधिक तपशीलवार मार्गदर्शक पत्रक आहे, जे तुमचे एस्टिमेटर्सचे पर्याय आणखी कमी करण्यात मदत करू शकते (वर्गीकारकांसाठी वापरला जाणारा दुसरा शब्द):

![Scikit-learn कडून ML नकाशा](../../../../translated_images/mr/map.e963a6a51349425a.webp)
> सूचना: [हा नकाशा ऑनलाइन पाहा](https://scikit-learn.org/stable/tutorial/machine_learning_map/) आणि दस्तऐवज वाचण्यासाठी मार्गावरील पर्यायांवर क्लिक करा.

### योजना

तुमच्या डेटाची स्पष्ट समज झाल्यानंतर हा नकाशा खूप उपयुक्त ठरतो, कारण निर्णयापर्यंत पोहोचण्यासाठी तुम्ही त्याच्या मार्गांवरून पुढे जाऊ शकता:

- आपल्याकडे आहेत >50 नमुने
- आपल्याला एका श्रेणीचा अंदाज लावायचा आहे
- आपल्याकडे लेबल केलेला डेटा आहे
- आपल्याकडे 100K पेक्षा कमी नमुने आहेत
- ✨ आपण Linear SVC निवडू शकतो
- ते काम न केल्यास, आपल्याकडे संख्यात्मक डेटा असल्यामुळे
    - आपण ✨ KNeighbors Classifier वापरून पाहू शकतो 
      - ते काम न केल्यास, ✨ SVC आणि ✨ Ensemble Classifiers वापरून पाहा

अनुसरण करण्यासाठी हा एक अतिशय उपयुक्त मार्ग आहे.

## व्यायाम - डेटाचे विभाजन करा

या मार्गाचे अनुसरण करताना, वापरण्यासाठी काही लायब्ररी आयात करून सुरुवात करावी.

1. आवश्यक लायब्ररी आयात करा:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. तुमच्या प्रशिक्षण आणि चाचणी डेटाचे विभाजन करा:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

चाचणी संचाचे पुनर्नमुनीकरण करू नका, जेणेकरून त्यात नैसर्गिक वर्ग-वितरण असलेल्या केवळ मूळ पाककृती राहतील. मूल्यांकनात माहितीची गळती टाळण्यासाठी, SMOTE हे विभाजनानंतर केवळ प्रशिक्षण डेटावर चालवले पाहिजे. खालील परिणाम उदाहरणे आहेत; लायब्ररीच्या आवृत्त्या आणि वर्गीकारकातील यादृच्छिकतेनुसार गुण बदलू शकतात.

## Linear SVC वर्गीकारक

Support-Vector क्लस्टरिंग (SVC) ही ML तंत्रांच्या Support-Vector machines कुटुंबातील एक शाखा आहे (याबद्दल खाली अधिक जाणून घ्या). या पद्धतीत, लेबलांचे क्लस्टरिंग कसे करायचे हे ठरवण्यासाठी तुम्ही 'kernel' निवडू शकता. 'C' पॅरामीटर 'regularization' दर्शवतो, जे पॅरामीटर्सचा प्रभाव नियंत्रित करते. Kernel यांपैकी एक असू शकतो [काही पर्याय](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); येथे, रेखीय SVC चा लाभ घेता यावा म्हणून आम्ही तो 'linear' ठेवतो. Probability चे डीफॉल्ट मूल्य 'false' असते; संभाव्यतेचे अंदाज मिळवण्यासाठी येथे आम्ही ते 'true' ठेवतो. संभाव्यता मिळवण्यासाठी डेटा शफल करण्याकरिता random state आम्ही '0' ठेवतो.

### व्यायाम - linear SVC लागू करा

वर्गीकारकांचा एक अ‍ॅरे तयार करून सुरुवात करा. चाचण्या करताना तुम्ही या अ‍ॅरेमध्ये क्रमाक्रमाने भर घालाल. 

1. Linear SVC पासून सुरुवात करा:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC वापरून तुमचे मॉडेल प्रशिक्षित करा आणि अहवाल छापा:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    निकाल बऱ्यापैकी चांगला आहे:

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

## K-Neighbors वर्गीकारक

K-Neighbors ही ML पद्धतींच्या "neighbors" कुटुंबाचा भाग आहे; तिचा वापर पर्यवेक्षित आणि अनवेक्षित अशा दोन्ही प्रकारच्या शिक्षणासाठी करता येतो. या पद्धतीत, बिंदूंची पूर्वनिर्धारित संख्या तयार केली जाते आणि त्यांच्या आसपास डेटा गोळा केला जातो, ज्यामुळे डेटासाठी सर्वसाधारण लेबलांचा अंदाज लावता येतो.

### व्यायाम - K-Neighbors वर्गीकारक लागू करा

मागील वर्गीकारक चांगला होता आणि डेटासह नीट काम करत होता, पण कदाचित आपल्याला अधिक अचूकता मिळू शकेल. K-Neighbors वर्गीकारक वापरून पाहा.

1. तुमच्या वर्गीकारकांच्या अ‍ॅरेमध्ये एक ओळ जोडा (Linear SVC घटकानंतर स्वल्पविराम जोडा):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    निकाल थोडा खराब आहे:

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

    ✅ याबद्दल जाणून घ्या [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector वर्गीकारक हे [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) या ML पद्धतींच्या कुटुंबाचा भाग आहेत; या पद्धती वर्गीकरण आणि प्रतिगमनाच्या कामांसाठी वापरल्या जातात. SVMs "प्रशिक्षणाची उदाहरणे अवकाशातील बिंदूंवर नकाशित करतात", जेणेकरून दोन श्रेणींमधील अंतर वाढेल. त्यानंतरचा डेटा या अवकाशात नकाशित केला जातो, त्यामुळे त्याच्या श्रेणीचा अंदाज लावता येतो.

### व्यायाम - Support Vector Classifier लागू करा

Support Vector Classifier वापरून आणखी थोडी अचूकता मिळवण्याचा प्रयत्न करूया.

1. K-Neighbors घटकानंतर स्वल्पविराम जोडा आणि मग ही ओळ जोडा:

    ```python
    'SVC': SVC(),
    ```

    निकाल खूप चांगला आहे!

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

    ✅ याबद्दल जाणून घ्या [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

मागील चाचणीचा निकाल चांगला असूनही, शेवटपर्यंतच्या मार्गाचे अनुसरण करूया. काही 'Ensemble Classifiers' वापरून पाहूया—विशेषतः Random Forest आणि AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

निकालांमुळे आपण त्याच मूळ चाचणी पाककृतींवर Random Forest आणि AdaBoost यांची तुलना करू शकतो:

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

✅ याबद्दल जाणून घ्या [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

मॉडेलची गुणवत्ता सुधारण्यासाठी ही Machine Learning पद्धत "अनेक मूलभूत एस्टिमेटर्सच्या अंदाजांचे संयोजन करते". आपल्या उदाहरणात, आपण Random Trees आणि AdaBoost वापरले. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ही सरासरी काढण्याची पद्धत, अतिशय जुळवून घेणे टाळण्यासाठी यादृच्छिकता मिसळून 'निर्णय-वृक्षांचे' एक 'वन' तयार करते. हा n_estimators पॅरामीटर वृक्षांची संख्या ठरवतो.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) डेटासेटवर वर्गीकारक बसवते आणि नंतर त्याच डेटासेटवर त्या वर्गीकारकाच्या प्रती बसवते. चुकीचे वर्गीकृत केलेल्या घटकांच्या वजनांवर ती लक्ष केंद्रित करते आणि पुढील वर्गीकारकाकडून चुका दुरुस्त व्हाव्यात म्हणून जुळवणी समायोजित करते.

---

## 🚀आव्हान

या प्रत्येक तंत्रामध्ये बदलता येतील असे अनेक पॅरामीटर्स आहेत. प्रत्येक तंत्राच्या डीफॉल्ट पॅरामीटर्सचा अभ्यास करा आणि हे पॅरामीटर्स बदलल्याने मॉडेलच्या गुणवत्तेवर काय परिणाम होईल याचा विचार करा.

## [धड्यानंतरची प्रश्नमंजुषा](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## पुनरावलोकन आणि स्व-अभ्यास

या धड्यांमध्ये अनेक तांत्रिक संज्ञा आहेत, म्हणून थोडा वेळ काढून [ही यादी](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) उपयुक्त संज्ञांची!

## असाइनमेंट 

[पॅरामीटरशी खेळा](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
हा दस्तऐवज AI भाषांतर सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) चा वापर करून अनुवादित केला आहे. जरी आम्ही अचूकतेसाठी प्रयत्न करतो, तरी कृपया लक्षात घ्या की स्वयंचलित भाषांतरांमध्ये त्रुटी किंवा अचूकतेची कमतरता असू शकते. मूळ दस्तऐवज त्याच्या मूळ भाषेत अधिकृत स्रोत मानला पाहिजे. महत्त्वाची माहिती असल्यास, व्यावसायिक मानवी भाषांतराची शिफारस केली जाते. या भाषांतराच्या वापरामुळे उद्भवणाऱ्या कोणत्याही गैरसमज किंवा चुकीच्या अर्थलावणीसाठी आम्ही जबाबदार नाही.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->