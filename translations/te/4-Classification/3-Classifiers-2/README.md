# వంటకాల వర్గీకరణ 2

ఈ రెండవ వర్గీకరణ పాఠంలో, సంఖ్యాత్మక డేటాను వర్గీకరించడానికి మరిన్ని మార్గాలను మీరు అన్వేషిస్తారు. ఒక క్లాసిఫైయర్‌కు బదులుగా మరొకదాన్ని ఎంచుకోవడం వల్ల కలిగే పరిణామాల గురించి కూడా తెలుసుకుంటారు.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ముందస్తు అవసరం

మీరు మునుపటి పాఠాలను పూర్తి చేసి, ఈ 4-పాఠాల ఫోల్డర్ యొక్క రూట్‌లోని మీ `data` ఫోల్డర్‌లో _శుభ్రపరచిన_cuisines.csv_ డేటాసెట్ ఉందని మేము భావిస్తున్నాము.

### సిద్ధత

శుభ్రపరచిన డేటాసెట్‌తో కూడిన మీ _notebook.ipynb_ ఫైల్‌ను మేము లోడ్ చేసి, మోడల్ నిర్మాణ ప్రక్రియకు సిద్ధంగా ఉండేలా దానిని X మరియు y డేటాఫ్రేమ్‌లుగా విభజించాము.

## వర్గీకరణ మ్యాప్

గతంలో, Microsoft చీట్ షీట్‌ను ఉపయోగించి డేటాను వర్గీకరించేటప్పుడు మీకు ఉన్న వివిధ ఎంపికల గురించి మీరు నేర్చుకున్నారు. Scikit-learn ఇలాంటిదే, అయితే మరింత సూక్ష్మమైన చీట్ షీట్‌ను అందిస్తుంది; ఇది మీ ఎస్టిమేటర్ల ఎంపికలను మరింత కుదించడంలో సహాయపడుతుంది (క్లాసిఫైయర్‌లకు మరో పేరు):

![Scikit-learn నుండి ML మ్యాప్](../../../../translated_images/te/map.e963a6a51349425a.webp)
> చిట్కా: [ఈ మ్యాప్‌ను ఆన్‌లైన్‌లో చూడండి](https://scikit-learn.org/stable/tutorial/machine_learning_map/) మరియు డాక్యుమెంటేషన్ చదవడానికి దాని మార్గంలో ముందుకు సాగండి.

### ప్రణాళిక

మీ డేటాపై స్పష్టమైన అవగాహన ఉన్నప్పుడు ఈ మ్యాప్ చాలా ఉపయోగకరంగా ఉంటుంది; నిర్ణయానికి చేరుకోవడానికి మీరు దాని మార్గాల్లో 'నడవవచ్చు':

- మన వద్ద ఉన్నాయి >50 నమూనాలు
- మనం ఒక వర్గాన్ని అంచనా వేయాలనుకుంటున్నాము
- మన వద్ద లేబుల్ చేసిన డేటా ఉంది
- మన వద్ద 100K కంటే తక్కువ నమూనాలు ఉన్నాయి
- ✨ మనం Linear SVCని ఎంచుకోవచ్చు
- అది పని చేయకపోతే, మన వద్ద సంఖ్యాత్మక డేటా ఉంది కాబట్టి
    - మనం ✨ KNeighbors Classifierని ప్రయత్నించవచ్చు 
      - అది పని చేయకపోతే, ✨ SVC మరియు ✨ Ensemble Classifiersని ప్రయత్నించండి

అనుసరించడానికి ఇది చాలా ఉపయోగకరమైన మార్గం.

## వ్యాయామం - డేటాను విభజించండి

ఈ మార్గాన్ని అనుసరిస్తూ, ఉపయోగించడానికి కొన్ని లైబ్రరీలను దిగుమతి చేసుకోవడంతో ప్రారంభించాలి.

1. అవసరమైన లైబ్రరీలను దిగుమతి చేసుకోండి:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. మీ శిక్షణ మరియు పరీక్ష డేటాను విభజించండి:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

పరీక్ష సెట్‌ను మళ్లీ నమూనా చేయకుండా ఉంచండి, తద్వారా అందులో సహజమైన తరగతి పంపిణీతో కూడిన అసలు వంటకాలు మాత్రమే ఉంటాయి. మూల్యాంకనంలో సమాచార లీకేజీని నివారించడానికి, SMOTEను విభజన తర్వాత శిక్షణ డేటాపై మాత్రమే అమలు చేయాలి. దిగువ ఫలితాలు ఉదాహరణలు; లైబ్రరీ సంచికలు మరియు క్లాసిఫైయర్ యాదృచ్ఛికతను బట్టి స్కోర్‌లు మారవచ్చు.

## Linear SVC క్లాసిఫైయర్

సపోర్ట్-వెక్టర్ క్లస్టరింగ్ (SVC) అనేది ML సాంకేతికతల Support-Vector machines కుటుంబానికి చెందిన ఉపవర్గం (వీటి గురించి మరింత తెలుసుకోండి). ఈ పద్ధతిలో, లేబుళ్లను ఎలా క్లస్టర్ చేయాలో నిర్ణయించడానికి మీరు ఒక 'కెర్నల్'ను ఎంచుకోవచ్చు. 'C' పరామితి, పరామితుల ప్రభావాన్ని నియంత్రించే 'రెగ్యులరైజేషన్‌'ను సూచిస్తుంది. కెర్నల్ వీటిలో ఒకటి కావచ్చు [అనేకం](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ఇక్కడ Linear SVCని ఉపయోగించేలా దాన్ని 'linear'గా సెట్ చేస్తాము. Probability డిఫాల్ట్‌గా 'false'; సంభావ్యత అంచనాలను పొందడానికి ఇక్కడ దాన్ని 'true'గా సెట్ చేస్తాము. సంభావ్యతలను పొందడానికి డేటాను షఫుల్ చేయమని random stateను '0'గా సెట్ చేస్తాము.

### వ్యాయామం - Linear SVCని వర్తింపజేయండి

క్లాసిఫైయర్‌ల శ్రేణిని సృష్టించడంతో ప్రారంభించండి. పరీక్షలు చేస్తూ ఉండగా ఈ శ్రేణికి క్రమంగా మరిన్ని క్లాసిఫైయర్‌లను జోడిస్తారు. 

1. Linear SVCతో ప్రారంభించండి:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Linear SVCని ఉపయోగించి మీ మోడల్‌కు శిక్షణ ఇచ్చి, నివేదికను ప్రింట్ చేయండి:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ఫలితం చాలా బాగుంది:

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

## K-Neighbors క్లాసిఫైయర్

K-Neighbors అనేది ML పద్ధతుల "neighbors" కుటుంబంలో భాగం; దీనిని పర్యవేక్షిత మరియు పర్యవేక్షణ లేని అభ్యాసం రెండింటికీ ఉపయోగించవచ్చు. ఈ పద్ధతిలో, ముందుగా నిర్ణయించిన సంఖ్యలో బిందువులను సృష్టించి, వాటి చుట్టూ డేటాను సేకరిస్తారు; తద్వారా డేటాకు సాధారణీకరించిన లేబుళ్లను అంచనా వేయవచ్చు.

### వ్యాయామం - K-Neighbors క్లాసిఫైయర్‌ను వర్తింపజేయండి

మునుపటి క్లాసిఫైయర్ బాగుంది, డేటాతో చక్కగా పనిచేసింది; అయినా మనం మరింత మెరుగైన ఖచ్చితత్వాన్ని పొందగలమేమో. K-Neighbors క్లాసిఫైయర్‌ను ప్రయత్నించండి.

1. మీ క్లాసిఫైయర్ శ్రేణికి ఒక పంక్తిని జోడించండి (Linear SVC అంశం తర్వాత కామాను జోడించండి):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ఫలితం కొంచెం అధ్వాన్నంగా ఉంది:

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

    ✅ దీని గురించి తెలుసుకోండి [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector క్లాసిఫైయర్‌లు ఈ ML పద్ధతుల [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) కుటుంబంలో భాగం; వీటిని వర్గీకరణ మరియు రిగ్రెషన్ పనులకు ఉపయోగిస్తారు. రెండు వర్గాల మధ్య దూరాన్ని గరిష్ఠం చేయడానికి SVMలు "శిక్షణ ఉదాహరణలను స్థలంలోని బిందువులుగా మ్యాప్ చేస్తాయి". తరువాతి డేటాను ఈ స్థలంలోకి మ్యాప్ చేస్తారు, తద్వారా దాని వర్గాన్ని అంచనా వేయవచ్చు.

### వ్యాయామం - Support Vector Classifierని వర్తింపజేయండి

Support Vector Classifierతో కొంచెం మెరుగైన ఖచ్చితత్వాన్ని సాధించడానికి ప్రయత్నిద్దాం.

1. K-Neighbors అంశం తర్వాత కామాను జోడించి, ఆపై ఈ పంక్తిని జోడించండి:

    ```python
    'SVC': SVC(),
    ```

    ఫలితం చాలా బాగుంది!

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

    ✅ దీని గురించి తెలుసుకోండి [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

మునుపటి పరీక్ష చాలా బాగా పనిచేసినప్పటికీ, ఈ మార్గాన్ని చివరి వరకు అనుసరిద్దాం. కొన్ని 'Ensemble Classifiers'ను ప్రయత్నిద్దాం; ముఖ్యంగా Random Forest మరియు AdaBoostను:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ఫలితాలు, అదే అసలు పరీక్ష వంటకాలపై Random Forest మరియు AdaBoostలను పోల్చడానికి వీలు కల్పిస్తాయి:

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

✅ దీని గురించి తెలుసుకోండి [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

ఈ మెషిన్ లెర్నింగ్ పద్ధతి మోడల్ నాణ్యతను మెరుగుపరచడానికి "అనేక ప్రాథమిక ఎస్టిమేటర్ల అంచనాలను కలిపి ఉపయోగిస్తుంది". మా ఉదాహరణలో, Random Trees మరియు AdaBoostను ఉపయోగించాము. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), సగటు ఆధారిత పద్ధతి, ఓవర్‌ఫిట్టింగ్‌ను నివారించడానికి యాదృచ్ఛికతను చేర్చి 'నిర్ణయ వృక్షాల' 'అడవిని' నిర్మిస్తుంది. ఈ n_estimators పరామితిని వృక్షాల సంఖ్యగా సెట్ చేస్తారు.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) డేటాసెట్‌కు ఒక క్లాసిఫైయర్‌ను అమర్చి, ఆపై అదే డేటాసెట్‌కు ఆ క్లాసిఫైయర్ యొక్క ప్రతులను అమరుస్తుంది. ఇది తప్పుగా వర్గీకరించిన అంశాల బరువులపై దృష్టి పెట్టి, తదుపరి క్లాసిఫైయర్ వాటిని సరిచేసేలా అమరికను సర్దుబాటు చేస్తుంది.

---

## 🚀సవాలు

ఈ ప్రతి సాంకేతికతలో సర్దుబాటు చేయగల అనేక పరామితులు ఉన్నాయి. ప్రతి దాని డిఫాల్ట్ పరామితులను పరిశోధించి, వాటిని సర్దుబాటు చేయడం మోడల్ నాణ్యతకు ఏమి సూచిస్తుందో ఆలోచించండి.

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## పునఃసమీక్ష మరియు స్వయంఅధ్యయనం

ఈ పాఠాల్లో చాలా సాంకేతిక పదాలు ఉన్నాయి; కాబట్టి కాసేపు తీసుకుని సమీక్షించండి [ఈ జాబితాను](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ఉపయోగకరమైన పరిభాషలోని!

## అసైన్‌మెంట్ 

[పరామితులతో ప్రయోగాలు చేయండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->