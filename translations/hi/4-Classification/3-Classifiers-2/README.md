# व्यंजन वर्गीकारक 2

इस दूसरे वर्गीकरण पाठ में, आप संख्यात्मक डेटा को वर्गीकृत करने के और तरीकों के बारे में जानेंगे। आप यह भी सीखेंगे कि एक वर्गीकारक के बजाय दूसरे को चुनने के क्या परिणाम होते हैं।

## [पाठ-पूर्व प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### पूर्वापेक्षा

हम मानते हैं कि आपने पिछले पाठ पूरे कर लिए हैं और आपके पास एक साफ़ किया हुआ डेटासेट है, आपके `data` फ़ोल्डर में, जिसका नाम _cleaned_cuisines.csv_ इस 4-पाठ वाले फ़ोल्डर की रूट डायरेक्टरी में।

### तैयारी

हमने आपकी _notebook.ipynb_ फ़ाइल में साफ़ किया हुआ डेटासेट लोड कर लिया है और उसे X तथा y डेटा फ़्रेम में बाँट दिया है, जो मॉडल बनाने की प्रक्रिया के लिए तैयार हैं।

## वर्गीकरण मानचित्र

पहले, आपने Microsoft की चीट शीट का उपयोग करके डेटा वर्गीकृत करते समय उपलब्ध विभिन्न विकल्पों के बारे में सीखा था। Scikit-learn भी ऐसी ही, लेकिन अधिक विस्तृत चीट शीट देता है, जो आपके अनुमानकों के विकल्पों को और सीमित करने में मदद कर सकती है (वर्गीकारकों के लिए एक अन्य शब्द):

![Scikit-learn का ML मानचित्र](../../../../translated_images/hi/map.e963a6a51349425a.webp)
> सुझाव: [इस मानचित्र को ऑनलाइन देखें](https://scikit-learn.org/stable/tutorial/machine_learning_map/) और दस्तावेज़ पढ़ने के लिए रास्ते पर आगे बढ़ते हुए क्लिक करें।

### योजना

जब आपको अपने डेटा की स्पष्ट समझ हो, तो यह मानचित्र बहुत उपयोगी होता है, क्योंकि आप किसी निर्णय तक पहुँचने के लिए इसके रास्तों पर आगे बढ़ सकते हैं:

- हमारे पास >50 नमूने
- हम किसी श्रेणी का अनुमान लगाना चाहते हैं
- हमारे पास लेबल वाला डेटा है
- हमारे पास 100K से कम नमूने हैं
- ✨ हम Linear SVC चुन सकते हैं
- अगर वह काम न करे, तो चूँकि हमारे पास संख्यात्मक डेटा है
    - हम ✨ KNeighbors Classifier आज़मा सकते हैं 
      - अगर वह काम न करे, तो ✨ SVC और ✨ Ensemble Classifiers आज़माएँ

इस उपयोगी रास्ते पर चलना बहुत मददगार है।

## अभ्यास - डेटा को बाँटें

इस रास्ते पर चलते हुए, हमें इस्तेमाल करने के लिए कुछ लाइब्रेरी आयात करके शुरुआत करनी चाहिए।

1. ज़रूरी लाइब्रेरी आयात करें:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. अपने प्रशिक्षण और परीक्षण डेटा को बाँटें:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

परीक्षण सेट को बिना री-सैंपल किए रखें, ताकि उसमें केवल मूल रेसिपी और उनका प्राकृतिक श्रेणी-वितरण हो। मूल्यांकन में जानकारी के रिसाव से बचने के लिए, SMOTE को विभाजन के बाद केवल प्रशिक्षण डेटा पर चलाएँ। नीचे दिए गए परिणाम उदाहरण हैं; स्कोर लाइब्रेरी संस्करणों और वर्गीकारक की यादृच्छिकता के अनुसार बदल सकते हैं।

## Linear SVC वर्गीकारक

सपोर्ट-वेक्टर क्लस्टरिंग (SVC) ML तकनीकों के Support-Vector machines परिवार का एक हिस्सा है (इनके बारे में नीचे और जानें)। इस विधि में, आप यह तय करने के लिए एक 'kernel' चुन सकते हैं कि लेबलों को किस तरह क्लस्टर किया जाए। 'C' पैरामीटर 'regularization' को दर्शाता है, जो पैरामीटरों के प्रभाव को नियंत्रित करता है। Kernel इनमें से एक हो सकता है [कई](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); यहाँ हमने इसे 'linear' पर सेट किया है, ताकि Linear SVC का उपयोग सुनिश्चित हो। Probability का डिफ़ॉल्ट मान 'false' होता है; यहाँ हमने probability अनुमान प्राप्त करने के लिए इसे 'true' पर सेट किया है। Probability पाने के लिए डेटा को फेरबदल करने हेतु हमने random state को '0' पर सेट किया है।

### अभ्यास - Linear SVC लागू करें

वर्गीकारकों की एक सरणी बनाकर शुरुआत करें। परीक्षण के दौरान आप इस सरणी में धीरे-धीरे और वर्गीकारक जोड़ेंगे। 

1. Linear SVC से शुरुआत करें:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVC का उपयोग करके अपने मॉडल को प्रशिक्षित करें और एक रिपोर्ट प्रिंट करें:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    परिणाम काफ़ी अच्छा है:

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

K-Neighbors, ML विधियों के "neighbors" परिवार का हिस्सा है, जिसका उपयोग पर्यवेक्षित और गैर-पर्यवेक्षित, दोनों तरह की शिक्षा के लिए किया जा सकता है। इस विधि में, बिंदुओं की एक पूर्वनिर्धारित संख्या बनाई जाती है और डेटा को इन बिंदुओं के आसपास एकत्र किया जाता है, ताकि डेटा के लिए सामान्यीकृत लेबलों का अनुमान लगाया जा सके।

### अभ्यास - K-Neighbors वर्गीकारक लागू करें

पिछला वर्गीकारक अच्छा था और डेटा के साथ अच्छी तरह काम करता था, लेकिन शायद हम सटीकता को और बेहतर कर सकते हैं। K-Neighbors वर्गीकारक आज़माएँ।

1. अपने वर्गीकारक सरणी में एक पंक्ति जोड़ें (Linear SVC आइटम के बाद अल्पविराम जोड़ें):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    परिणाम थोड़ा खराब है:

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

    ✅ इसके बारे में जानें [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector वर्गीकारक इसका हिस्सा हैं [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ML विधियों का परिवार, जिनका उपयोग वर्गीकरण और प्रतिगमन कार्यों के लिए किया जाता है। SVMs "प्रशिक्षण उदाहरणों को अंतरिक्ष में बिंदुओं पर मैप करते हैं", ताकि दो श्रेणियों के बीच की दूरी अधिकतम हो। बाद के डेटा को इस अंतरिक्ष में मैप किया जाता है, ताकि उसकी श्रेणी का अनुमान लगाया जा सके।

### अभ्यास - Support Vector Classifier लागू करें

आइए, Support Vector Classifier के साथ थोड़ी और बेहतर सटीकता पाने की कोशिश करें।

1. K-Neighbors आइटम के बाद अल्पविराम जोड़ें, फिर यह पंक्ति जोड़ें:

    ```python
    'SVC': SVC(),
    ```

    परिणाम काफ़ी अच्छा है!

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

    ✅ इसके बारे में जानें [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

आइए रास्ते के बिल्कुल अंत तक चलते हैं, भले ही पिछला परीक्षण काफ़ी अच्छा था। आइए कुछ 'Ensemble Classifiers' आज़माएँ, खास तौर पर Random Forest और AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

परिणामों से हम उन्हीं मूल परीक्षण रेसिपी पर Random Forest और AdaBoost की तुलना कर सकते हैं:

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

✅ इसके बारे में जानें [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

मशीन लर्निंग की यह विधि मॉडल की गुणवत्ता बेहतर करने के लिए "कई आधार अनुमानकों के पूर्वानुमानों को जोड़ती है"। हमारे उदाहरण में, हमने Random Trees और AdaBoost का उपयोग किया। 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), एक औसत निकालने वाली विधि, ओवरफ़िटिंग से बचने के लिए यादृच्छिकता से युक्त 'निर्णय वृक्षों' का एक 'वन' बनाती है। n_estimators पैरामीटर को वृक्षों की संख्या पर सेट किया जाता है।

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) किसी डेटासेट पर एक वर्गीकारक को फिट करता है और फिर उसी डेटासेट पर उस वर्गीकारक की प्रतियाँ फिट करता है। यह गलत वर्गीकृत आइटम के भार पर ध्यान केंद्रित करता है और अगले वर्गीकारक के लिए फिट को समायोजित करता है, ताकि गलती सुधारी जा सके।

---

## 🚀 चुनौती

इनमें से प्रत्येक तकनीक में कई पैरामीटर होते हैं, जिन्हें आप समायोजित कर सकते हैं। हर तकनीक के डिफ़ॉल्ट पैरामीटरों पर शोध करें और सोचें कि इन्हें समायोजित करने से मॉडल की गुणवत्ता पर क्या असर पड़ेगा।

## [पाठ-पश्चात प्रश्नोत्तरी](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## समीक्षा और स्व-अध्ययन

इन पाठों में बहुत सारे तकनीकी शब्द हैं, इसलिए कुछ समय निकालकर इसकी समीक्षा करें [इस सूची](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) में दिए गए उपयोगी शब्दों की!

## असाइनमेंट 

[पैरामीटरों के साथ प्रयोग](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**अस्वीकरण**:
इस दस्तावेज़ का अनुवाद AI अनुवाद सेवा [Co-op Translator](https://github.com/Azure/co-op-translator) का उपयोग करके किया गया है। जबकि हम सटीकता के लिए प्रयास करते हैं, कृपया ध्यान दें कि स्वचालित अनुवादों में त्रुटियाँ या अशुद्धियाँ हो सकती हैं। मूल दस्तावेज़ अपनी मूल भाषा में ही प्रामाणिक स्रोत माना जाना चाहिए। महत्वपूर्ण जानकारी के लिए, पेशेवर मानव अनुवाद की सिफारिश की जाती है। इस अनुवाद के उपयोग से उत्पन्न किसी भी गलतफहमी या गलत व्याख्या के लिए हम उत्तरदायी नहीं हैं।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->