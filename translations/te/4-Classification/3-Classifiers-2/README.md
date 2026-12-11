# వంటకాల వర్గీకరణ 2

ఈ రెండో వర్గీకరణ పాఠంలో, సంఖ్యా డేటాను వర్గీకరించడానికి మరిన్ని మార్గాలను మీరు అన్వేషిస్తారు. ఒక వర్గీకరణ పద్ధతికి బదులుగా మరొకదాన్ని ఎంచుకోవడం వల్ల కలిగే పరిణామాల గురించి కూడా నేర్చుకుంటారు.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### ముందస్తు అవసరాలు

మీరు మునుపటి పాఠాలను పూర్తి చేసి, శుభ్రపరిచిన డేటాసెట్‌ను మీ `data` ఫోల్డర్‌లో _శుభ్రపరిచిన_cuisines.csv_ ఈ 4-పాఠాల ఫోల్డర్ యొక్క రూట్‌లో కలిగి ఉన్నారని మేము భావిస్తున్నాము.

### సన్నాహం

మీ _notebook.ipynb_ ఫైల్‌ను శుభ్రపరిచిన డేటాసెట్‌తో లోడ్ చేసి, మోడల్ నిర్మాణ ప్రక్రియకు సిద్ధంగా ఉండేలా X మరియు y డేటాఫ్రేమ్‌లుగా విభజించాము.

## వర్గీకరణ పటం

మైక్రోసాఫ్ట్ చీట్ షీట్‌ను ఉపయోగించి డేటాను వర్గీకరించేటప్పుడు మీకు ఉన్న వివిధ ఎంపికల గురించి మీరు ఇంతకు ముందు నేర్చుకున్నారు. Scikit-learn అందించేది ఇలాంటిదే అయినా, మరింత వివరమైన చీట్ షీట్. ఇది మీ ఎస్టిమేటర్ల ఎంపికలను మరింత కుదించడంలో సహాయపడుతుంది (వర్గీకరణ పద్ధతులకు మరో పేరు):

![Scikit-learn నుండి ML పటం](../../../../translated_images/te/map.e963a6a51349425a.webp)
> చిట్కా: [ఈ పటాన్ని ఆన్‌లైన్‌లో సందర్శించి](https://scikit-learn.org/stable/tutorial/machine_learning_map/) డాక్యుమెంటేషన్ చదవడానికి మార్గంలోని అంశాలపై క్లిక్ చేయండి.

### ప్రణాళిక

మీ డేటా గురించి స్పష్టమైన అవగాహన ఉన్నప్పుడు ఈ పటం చాలా ఉపయోగకరంగా ఉంటుంది. నిర్ణయానికి చేరుకోవడానికి దాని మార్గాల్లో మీరు 'నడవవచ్చు':

- మన వద్ద >50 నమూనాలు ఉన్నాయి
- ఒక వర్గాన్ని అంచనా వేయాలనుకుంటున్నాము
- లేబుల్ చేసిన డేటా ఉంది
- 100K కంటే తక్కువ నమూనాలు ఉన్నాయి
- ✨ మనం Linear SVC ఎంచుకోవచ్చు
- అది పనిచేయకపోతే, మన వద్ద సంఖ్యా డేటా ఉంది కాబట్టి
    - ✨ KNeighbors Classifier ప్రయత్నించవచ్చు 
      - అది పనిచేయకపోతే, ✨ SVC మరియు ✨ Ensemble Classifiers ప్రయత్నించండి

అనుసరించడానికి ఇది చాలా ఉపయోగకరమైన మార్గం.

## వ్యాయామం - డేటాను విభజించండి

ఈ మార్గాన్ని అనుసరించి, ఉపయోగించడానికి కొన్ని లైబ్రరీలను దిగుమతి చేసుకోవడంతో ప్రారంభిద్దాం.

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
    X_train, X_test, y_train, y_test = train_test_split(cuisines_features_df, cuisines_label_df, test_size=0.3)
    ```

## Linear SVC వర్గీకరణ పద్ధతి

Support-Vector క్లస్టరింగ్ (SVC) ML సాంకేతికతల్లో Support-Vector machines కుటుంబానికి చెందినది (వీటి గురించి మరింత కింద తెలుసుకోండి). ఈ పద్ధతిలో, లేబుల్‌లను ఎలా క్లస్టర్ చేయాలో నిర్ణయించడానికి మీరు ఒక 'కెర్నల్'ను ఎంచుకోవచ్చు. 'C' పరామితి, పరామితుల ప్రభావాన్ని నియంత్రించే 'రెగ్యులరైజేషన్'ను సూచిస్తుంది. కెర్నల్ వీటిలో ఒకటి కావచ్చు [అనేక ఎంపికల్లో](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); ఇక్కడ Linear SVCని ఉపయోగించేందుకు 'linear'గా సెట్ చేశాము. Probability డిఫాల్ట్‌గా 'false'గా ఉంటుంది; సంభావ్యత అంచనాలను పొందేందుకు ఇక్కడ దాన్ని 'true'గా సెట్ చేశాము. సంభావ్యతలను పొందడానికి డేటాను షఫుల్ చేసేలా random stateను '0'గా సెట్ చేశాము.

### వ్యాయామం - Linear SVCని వర్తింపజేయండి

వర్గీకరణ పద్ధతుల శ్రేణిని సృష్టించడంతో ప్రారంభించండి. పరీక్షలు చేస్తూ ఉండగా ఈ శ్రేణికి క్రమంగా మరిన్ని పద్ధతులను జోడిస్తారు. 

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
        print("Accuracy (train) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    ఫలితం చాలా బాగుంది:

    ```output
    Accuracy (train) for Linear SVC: 78.6% 
                  precision    recall  f1-score   support
    
         chinese       0.71      0.67      0.69       242
          indian       0.88      0.86      0.87       234
        japanese       0.79      0.74      0.76       254
          korean       0.85      0.81      0.83       242
            thai       0.71      0.86      0.78       227
    
        accuracy                           0.79      1199
       macro avg       0.79      0.79      0.79      1199
    weighted avg       0.79      0.79      0.79      1199
    ```

## K-Neighbors వర్గీకరణ పద్ధతి

K-Neighbors అనేది ML పద్ధతుల్లో "neighbors" కుటుంబానికి చెందినది. దీనిని పర్యవేక్షిత, పర్యవేక్షణలేని అభ్యాసం రెండింటికీ ఉపయోగించవచ్చు. ఈ పద్ధతిలో, ముందే నిర్ణయించిన సంఖ్యలో బిందువులను సృష్టించి, వాటి చుట్టూ డేటాను సేకరిస్తారు. తద్వారా డేటాకు సాధారణీకరించిన లేబుల్‌లను అంచనా వేయవచ్చు.

### వ్యాయామం - K-Neighbors వర్గీకరణ పద్ధతిని వర్తింపజేయండి

మునుపటి వర్గీకరణ పద్ధతి బాగుంది, డేటాతో చక్కగా పనిచేసింది. అయితే, మనం ఇంకా మెరుగైన ఖచ్చితత్వాన్ని పొందవచ్చేమో. K-Neighbors వర్గీకరణ పద్ధతిని ప్రయత్నించండి.

1. మీ వర్గీకరణ పద్ధతుల శ్రేణికి ఒక పంక్తిని జోడించండి (Linear SVC అంశం తర్వాత కామా జోడించండి):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    ఫలితం కొంచెం తక్కువగా ఉంది:

    ```output
    Accuracy (train) for KNN classifier: 73.8% 
                  precision    recall  f1-score   support
    
         chinese       0.64      0.67      0.66       242
          indian       0.86      0.78      0.82       234
        japanese       0.66      0.83      0.74       254
          korean       0.94      0.58      0.72       242
            thai       0.71      0.82      0.76       227
    
        accuracy                           0.74      1199
       macro avg       0.76      0.74      0.74      1199
    weighted avg       0.76      0.74      0.74      1199
    ```

    ✅ దీని గురించి తెలుసుకోండి [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector వర్గీకరణ పద్ధతులు [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) వర్గీకరణ మరియు రిగ్రెషన్ పనుల కోసం ఉపయోగించే ML పద్ధతుల కుటుంబానికి చెందినవి. SVMలు "శిక్షణ ఉదాహరణలను స్థలంలోని బిందువులుగా మ్యాప్ చేసి", రెండు వర్గాల మధ్య దూరాన్ని గరిష్ఠం చేస్తాయి. ఆ తర్వాతి డేటాను ఈ స్థలంలోకి మ్యాప్ చేయడం వల్ల దాని వర్గాన్ని అంచనా వేయవచ్చు.

### వ్యాయామం - Support Vector Classifierని వర్తింపజేయండి

Support Vector Classifierతో కొంచెం మెరుగైన ఖచ్చితత్వాన్ని సాధించడానికి ప్రయత్నిద్దాం.

1. K-Neighbors అంశం తర్వాత కామా జోడించి, ఆపై ఈ పంక్తిని జోడించండి:

    ```python
    'SVC': SVC(),
    ```

    ఫలితం చాలా బాగుంది!

    ```output
    Accuracy (train) for SVC: 83.2% 
                  precision    recall  f1-score   support
    
         chinese       0.79      0.74      0.76       242
          indian       0.88      0.90      0.89       234
        japanese       0.87      0.81      0.84       254
          korean       0.91      0.82      0.86       242
            thai       0.74      0.90      0.81       227
    
        accuracy                           0.83      1199
       macro avg       0.84      0.83      0.83      1199
    weighted avg       0.84      0.83      0.83      1199
    ```

    ✅ దీని గురించి తెలుసుకోండి [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble వర్గీకరణ పద్ధతులు

మునుపటి పరీక్ష చాలా బాగా వచ్చినప్పటికీ, మార్గం చివరి వరకు వెళ్దాం. కొన్ని 'Ensemble Classifiers', ముఖ్యంగా Random Forest మరియు AdaBoost ప్రయత్నిద్దాం:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

ఫలితం చాలా బాగుంది, ముఖ్యంగా Random Forest కోసం:

```output
Accuracy (train) for RFST: 84.5% 
              precision    recall  f1-score   support

     chinese       0.80      0.77      0.78       242
      indian       0.89      0.92      0.90       234
    japanese       0.86      0.84      0.85       254
      korean       0.88      0.83      0.85       242
        thai       0.80      0.87      0.83       227

    accuracy                           0.84      1199
   macro avg       0.85      0.85      0.84      1199
weighted avg       0.85      0.84      0.84      1199

Accuracy (train) for ADA: 72.4% 
              precision    recall  f1-score   support

     chinese       0.64      0.49      0.56       242
      indian       0.91      0.83      0.87       234
    japanese       0.68      0.69      0.69       254
      korean       0.73      0.79      0.76       242
        thai       0.67      0.83      0.74       227

    accuracy                           0.72      1199
   macro avg       0.73      0.73      0.72      1199
weighted avg       0.73      0.72      0.72      1199
```

✅ దీని గురించి తెలుసుకోండి [Ensemble వర్గీకరణ పద్ధతులు](https://scikit-learn.org/stable/modules/ensemble.html)

ఈ మెషీన్ లెర్నింగ్ పద్ధతి మోడల్ నాణ్యతను మెరుగుపరచడానికి "అనేక ప్రాథమిక ఎస్టిమేటర్ల అంచనాలను కలుపుతుంది". మా ఉదాహరణలో, Random Trees మరియు AdaBoostను ఉపయోగించాము. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), సగటు ఆధారిత పద్ధతి, ఓవర్‌ఫిట్టింగ్‌ను నివారించడానికి యాదృచ్ఛికతను జోడించి 'నిర్ణయ వృక్షాల' 'అడవిని' నిర్మిస్తుంది. n_estimators పరామితిని వృక్షాల సంఖ్యకు సెట్ చేస్తారు.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) డేటాసెట్‌కు ఒక వర్గీకరణ పద్ధతిని అమర్చి, ఆపై అదే డేటాసెట్‌కు ఆ వర్గీకరణ పద్ధతి కాపీలను అమరుస్తుంది. తప్పుగా వర్గీకరించిన అంశాల వెయిట్‌లపై దృష్టి పెట్టి, తదుపరి వర్గీకరణ పద్ధతి వాటిని సరిచేసేలా అమరికను సర్దుబాటు చేస్తుంది.

---

## 🚀సవాలు

ఈ సాంకేతికతల్లో ప్రతిదానికి మీరు సర్దుబాటు చేయగల అనేక పరామితులు ఉన్నాయి. ప్రతి దాని డిఫాల్ట్ పరామితులను పరిశోధించి, వాటిని సర్దుబాటు చేయడం మోడల్ నాణ్యతపై ఎలాంటి ప్రభావం చూపుతుందో ఆలోచించండి.

## [పాఠం తర్వాత క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## పునశ్చరణ & స్వీయ అధ్యయనం

ఈ పాఠాల్లో సాంకేతిక పదాలు చాలా ఉన్నాయి, కాబట్టి కొంత సమయం తీసుకుని సమీక్షించండి [ఈ జాబితాను](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ఉపయోగకరమైన పదజాలం గురించి!

## అసైన్‌మెంట్ 

[పరామితులతో ప్రయోగం](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->