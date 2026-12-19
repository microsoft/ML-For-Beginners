# खाना वर्गीकरण २

यस दोस्रो वर्गीकरण पाठमा, तपाईंले संख्यात्मक डेटालाई वर्गीकरण गर्ने थप तरिकाहरू अन्वेषण गर्नुहुनेछ। एउटा वर्गीकारकको सट्टा अर्को छान्दा पर्ने प्रभावहरूबारे पनि सिक्नुहुनेछ।

## [पाठअघिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### पूर्वापेक्षा

तपाईंले अघिल्ला पाठहरू पूरा गर्नुभएको छ र सफा गरिएको डेटासेट आफ्नो `data` फोल्डरमा राख्नुभएको छ भन्ने हामी मान्छौँ, जसको नाम _cleaned_cuisines.csv_ यस ४-पाठको फोल्डरको मूल निर्देशिकामा छ।

### तयारी

हामीले तपाईंको _notebook.ipynb_ फाइल सफा गरिएको डेटासेटसहित लोड गरेका छौँ र यसलाई X र y डेटा फ्रेमहरूमा विभाजन गरेका छौँ, जुन मोडेल निर्माण प्रक्रियाका लागि तयार छन्।

## वर्गीकरण नक्सा

यसअघि, तपाईंले Microsoft को चिटसिट प्रयोग गरेर डेटा वर्गीकरण गर्दा उपलब्ध विभिन्न विकल्पहरूबारे सिक्नुभयो। Scikit-learn ले पनि यस्तै, तर अझ विस्तृत चिटसिट प्रदान गर्छ, जसले तपाईंका अनुमानकहरूको छनोटलाई थप साँघुरो बनाउन मद्दत गर्न सक्छ (वर्गीकारकहरूको अर्को नाम):

![Scikit-learn को ML नक्सा](../../../../translated_images/ne/map.e963a6a51349425a.webp)
> सुझाव: [यो नक्सा अनलाइन हेर्नुहोस्](https://scikit-learn.org/stable/tutorial/machine_learning_map/) र दस्तावेज पढ्न बाटोमा भएका चरणहरूमा क्लिक गर्नुहोस्।

### योजना

आफ्नो डेटा स्पष्ट रूपमा बुझिसकेपछि यो नक्सा निकै उपयोगी हुन्छ, किनकि निर्णयमा पुग्न तपाईं यसका मार्गहरू हुँदै 'हिँड्न' सक्नुहुन्छ:

- हामीसँग >५० नमुना छन्
- हामी एउटा वर्गको पूर्वानुमान गर्न चाहन्छौँ
- हामीसँग लेबल गरिएको डेटा छ
- हामीसँग १०० हजारभन्दा कम नमुना छन्
- ✨ हामी Linear SVC छान्न सक्छौँ
- त्यसले काम नगरेमा, हामीसँग संख्यात्मक डेटा भएकाले
    - हामी ✨ KNeighbors Classifier प्रयोग गर्न सक्छौँ 
      - त्यसले काम नगरेमा, ✨ SVC र ✨ Ensemble Classifiers प्रयास गर्नुहोस्

अनुसरण गर्नका लागि यो निकै उपयोगी मार्ग हो।

## अभ्यास - डेटा विभाजन गर्नुहोस्

यो मार्ग पछ्याउँदै, हामीले प्रयोग गर्न केही पुस्तकालयहरू आयात गरेर सुरु गर्नुपर्छ।

1. आवश्यक पुस्तकालयहरू आयात गर्नुहोस्:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. आफ्नो प्रशिक्षण र परीक्षण डेटा विभाजन गर्नुहोस्:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

परीक्षण सेटलाई पुनःनमुनाकरण नगरी राख्नुहोस्, ताकि यसमा प्राकृतिक वर्ग वितरण भएका मूल रेसिपीहरू मात्र रहून्। मूल्याङ्कनमा जानकारी चुहावट हुन नदिन, SMOTE विभाजनपछि प्रशिक्षण डेटामा मात्र चलाउनुपर्छ। तलका नतिजाहरू उदाहरण मात्र हुन्; पुस्तकालयका संस्करण र वर्गीकारकको यादृच्छिकताअनुसार स्कोर फरक हुन सक्छन्।

## Linear SVC वर्गीकारक

Support-Vector क्लस्टरिङ (SVC) मेसिन लर्निङका Support-Vector machines प्रविधि परिवारको एउटा उपप्रकार हो (यीबारे तल थप जान्नुहोस्)। यस विधिमा, लेबलहरूलाई कसरी क्लस्टर गर्ने भन्ने निर्धारण गर्न तपाईंले एउटा 'कर्नेल' छान्न सक्नुहुन्छ। 'C' प्यारामिटरले प्यारामिटरहरूको प्रभावलाई नियमन गर्ने 'regularization' जनाउँछ। कर्नेल निम्नमध्ये एउटा हुन सक्छ [धेरै](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC)मध्ये; यहाँ हामी linear SVC को उपयोग सुनिश्चित गर्न यसलाई 'linear' मा सेट गर्छौँ। Probability को पूर्वनिर्धारित मान 'false' हुन्छ; यहाँ सम्भाव्यता अनुमानहरू प्राप्त गर्न यसलाई 'true' मा सेट गर्छौँ। सम्भाव्यताहरू प्राप्त गर्न डेटा सटफल गर्न हामी random state लाई '0' मा सेट गर्छौँ।

### अभ्यास - linear SVC लागू गर्नुहोस्

वर्गीकारकहरूको एउटा एरे बनाएर सुरु गर्नुहोस्। परीक्षण गर्दै जाँदा तपाईंले यस एरेमा क्रमशः थप्नुहुनेछ। 

1. Linear SVC बाट सुरु गर्नुहोस्:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC प्रयोग गरेर आफ्नो मोडेललाई प्रशिक्षण दिनुहोस् र रिपोर्ट प्रिन्ट गर्नुहोस्:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    नतिजा निकै राम्रो छ:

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

K-Neighbors, ML विधिहरूको "neighbors" परिवारको हिस्सा हो, जुन पर्यवेक्षित र गैर-पर्यवेक्षित दुवै प्रकारको सिकाइका लागि प्रयोग गर्न सकिन्छ। यस विधिमा, पूर्वनिर्धारित सङ्ख्यामा बिन्दुहरू सिर्जना गरिन्छन् र ती बिन्दुहरू वरिपरि डेटा सङ्कलन गरिन्छ, ताकि डेटाका लागि सामान्यीकृत लेबलहरूको पूर्वानुमान गर्न सकियोस्।

### अभ्यास - K-Neighbors वर्गीकारक लागू गर्नुहोस्

अघिल्लो वर्गीकारक राम्रो थियो र डेटासँग राम्ररी काम गर्‍यो, तर सायद हामी अझ राम्रो शुद्धता प्राप्त गर्न सक्छौँ। K-Neighbors वर्गीकारक प्रयास गर्नुहोस्।

1. आफ्नो वर्गीकारक एरेमा एउटा पङ्क्ति थप्नुहोस् (Linear SVC वस्तुपछि अल्पविराम थप्नुहोस्):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    नतिजा अलि खराब छ:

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

    ✅ यसबारे जान्नुहोस् [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector वर्गीकारक

Support-Vector वर्गीकारकहरू [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) परिवारका ML विधिहरूको हिस्सा हुन्, जुन वर्गीकरण र रिग्रेसन कार्यहरूका लागि प्रयोग गरिन्छन्। SVM ले दुई वर्गबीचको दूरी अधिकतम बनाउन "प्रशिक्षणका उदाहरणहरूलाई स्थानका बिन्दुहरूमा नक्साङ्कन गर्छन्"। त्यसपछि आउने डेटालाई यस स्थानमा नक्साङ्कन गरिन्छ, ताकि तिनको वर्गको पूर्वानुमान गर्न सकियोस्।

### अभ्यास - Support Vector वर्गीकारक लागू गर्नुहोस्

Support Vector वर्गीकारक प्रयोग गरेर अलि राम्रो शुद्धता प्राप्त गर्ने प्रयास गरौँ।

1. K-Neighbors वस्तुपछि अल्पविराम थप्नुहोस्, त्यसपछि यो पङ्क्ति थप्नुहोस्:

    ```python
    'SVC': SVC(),
    ```

    नतिजा निकै राम्रो छ!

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

    ✅ यसबारे जान्नुहोस् [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble वर्गीकारकहरू

अघिल्लो परीक्षण निकै राम्रो भए पनि, अन्त्यसम्मको मार्ग पछ्याऔँ। केही 'Ensemble Classifiers', विशेष गरी Random Forest र AdaBoost प्रयास गरौँ:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

नतिजाहरूले हामीलाई उही मूल परीक्षण रेसिपीहरूमा Random Forest र AdaBoost तुलना गर्न दिन्छन्:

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

✅ यसबारे जान्नुहोस् [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

मेसिन लर्निङको यस विधिले मोडेलको गुणस्तर सुधार्न "धेरै आधारभूत अनुमानकहरूका पूर्वानुमानहरू संयोजन गर्छ"। हाम्रो उदाहरणमा, हामीले Random Trees र AdaBoost प्रयोग गर्‍यौँ। 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), एक औसत निकाल्ने विधिले, अत्यधिक अनुकूलन रोक्न अनियमितता मिसाइएका 'निर्णय रूख'हरूको एउटा 'वन' बनाउँछ। n_estimators प्यारामिटर रूखहरूको सङ्ख्यामा सेट गरिएको छ।

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) ले डेटासेटमा वर्गीकारक फिट गर्छ र त्यसपछि त्यही डेटासेटमा त्यस वर्गीकारकका प्रतिलिपिहरू फिट गर्छ। यसले गलत वर्गीकृत वस्तुहरूको भारमा ध्यान दिन्छ र अर्को वर्गीकारकले सुधार गर्न सकोस् भनेर फिटलाई समायोजन गर्छ।

---

## 🚀 चुनौती

यी प्रत्येक प्रविधिमा समायोजन गर्न सकिने धेरै प्यारामिटरहरू छन्। प्रत्येकका पूर्वनिर्धारित प्यारामिटरहरूबारे खोज्नुहोस् र ती प्यारामिटरहरू समायोजन गर्दा मोडेलको गुणस्तरमा के अर्थ लाग्न सक्छ भनेर सोच्नुहोस्।

## [पाठपछिको क्विज](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## पुनरावलोकन र स्वअध्ययन

यी पाठहरूमा धेरै प्राविधिक शब्दावली छन्, त्यसैले केही समय निकालेर पुनरावलोकन गर्नुहोस् [यो सूची](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) उपयोगी शब्दावलीको!

## असाइनमेन्ट 

[प्यारामिटर चलखेल](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
यो दस्तावेज़ AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) प्रयोग गरेर अनुवाद गरिएको हो। हामी सही हुन प्रयास गर्छौं, तर कृपया जानकार हुनुस् कि स्वचालित अनुवादमा त्रुटिहरू वा अशुद्धताहरू हुन सक्छन्। मूल दस्तावेज़ यसको मूल भाषामा आधिकारिक स्रोत मानिनुपर्छ। महत्वपूर्ण जानकारीका लागि व्यावसायिक मानव अनुवाद सिफारिस गरिन्छ। यस अनुवादको प्रयोगबाट उत्पन्न कुनै पनि गलत बुझाइ वा त्रुटिको लागि हामी जिम्मेवार छैनौं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->