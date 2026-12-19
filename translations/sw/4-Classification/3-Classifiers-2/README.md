# Viklasifishaji vya vyakula 2

Katika somo hili la pili kuhusu uainishaji, utachunguza njia zaidi za kuainisha data za nambari. Pia utajifunza athari za kuchagua klasifishaji mmoja badala ya mwingine.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Masharti ya awali

Tunachukulia kuwa umekamilisha masomo yaliyotangulia na una seti ya data iliyosafishwa katika folda yako ya `data` inayoitwa _iliySasafishwa_cuisines.csv_ katika mzizi wa folda hii yenye masomo 4.

### Maandalizi

Tumepakia faili yako ya _notebook.ipynb_ pamoja na seti ya data iliyosafishwa na kuigawanya katika fremu za data za X na y, tayari kwa mchakato wa kujenga modeli.

## Ramani ya uainishaji

Hapo awali, ulijifunza kuhusu chaguo mbalimbali ulizonazo unapoweka data katika makundi kwa kutumia mwongozo wa haraka wa Microsoft. Scikit-learn ina mwongozo wa haraka unaofanana, lakini wenye maelezo zaidi, ambao unaweza kusaidia kupunguza chaguo za vikadiriaji vyako (neno jingine la klasifishaji):

![Ramani ya ML kutoka Scikit-learn](../../../../translated_images/sw/map.e963a6a51349425a.webp)
> Kidokezo: [tembelea ramani hii mtandaoni](https://scikit-learn.org/stable/tutorial/machine_learning_map/) na ubofye njia ili usome nyaraka.

### Mpango

Ramani hii inasaidia sana unapokuwa na ufahamu wazi wa data yako, kwa kuwa unaweza 'kufuata' njia zake hadi kwenye uamuzi:

- Tuna >sampuli 50
- Tunataka kutabiri kategoria
- Tuna data iliyo na lebo
- Tuna sampuli chini ya 100K
- ✨ Tunaweza kuchagua Linear SVC
- Ikiwa hiyo haitafanya kazi, kwa kuwa tuna data za nambari
    - Tunaweza kujaribu klasifishaji wa ✨ KNeighbors 
      - Ikiwa hiyo haitafanya kazi, jaribu ✨ SVC na ✨ viklasifishaji vya Ensemble

Hii ni njia nzuri sana ya kufuata.

## Zoezi - gawanya data

Kwa kufuata njia hii, tunapaswa kuanza kwa kuingiza baadhi ya maktaba za kutumia.

1. Ingiza maktaba zinazohitajika:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Gawanya data yako ya mafunzo na majaribio:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Weka seti ya majaribio bila kusawazishwa upya ili iwe na mapishi asilia pekee, pamoja na usambazaji wake wa kawaida wa makundi. SMOTE lazima iendeshwe baada ya mgawanyo, kwenye data ya mafunzo pekee, ili kuepuka kuvuja kwa taarifa kwenye tathmini. Matokeo yaliyo hapa chini ni mifano; alama zinaweza kutofautiana kulingana na matoleo ya maktaba na nasibu ya klasifishaji.

## Klasifishaji cha Linear SVC

Uchanganuzi wa Support-Vector (SVC) ni sehemu ya familia ya mbinu za ML za Support-Vector machines (jifunze zaidi kuhusu hizi hapa chini). Katika mbinu hii, unaweza kuchagua 'kernel' ili kuamua jinsi ya kuweka lebo katika makundi. Kigezo cha 'C' kinarejelea 'regularization', ambayo hudhibiti ushawishi wa vigezo. Kernel inaweza kuwa mojawapo ya [kadhaa](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); hapa tunaiweka kuwa 'linear' ili kuhakikisha tunatumia Linear SVC. Chaguo-msingi la probability ni 'false'; hapa tunaliweka kuwa 'true' ili kukusanya makadirio ya uwezekano. Tunaweka random state kuwa '0' ili kuchanganya data na kupata uwezekano.

### Zoezi - tumia Linear SVC

Anza kwa kuunda safu ya viklasifishaji. Utaongeza vipengee kwenye safu hii hatua kwa hatua tunapofanya majaribio. 

1. Anza na Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Funza modeli yako kwa kutumia Linear SVC na uchapishe ripoti:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Matokeo ni mazuri kiasi:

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

## Klasifishaji cha K-Neighbors

K-Neighbors ni sehemu ya familia ya mbinu za ML za "neighbors", ambazo zinaweza kutumika kwa ujifunzaji unaosimamiwa na usiosimamiwa. Katika mbinu hii, idadi iliyobainishwa mapema ya pointi huundwa na data hukusanywa kuzunguka pointi hizo ili lebo za jumla ziweze kutabiriwa kwa data.

### Zoezi - tumia klasifishaji cha K-Neighbors

Klasifishaji kilichotangulia kilikuwa kizuri na kilifanya kazi vizuri na data, lakini huenda tunaweza kupata usahihi bora zaidi. Jaribu klasifishaji cha K-Neighbors.

1. Ongeza mstari kwenye safu yako ya viklasifishaji (ongeza koma baada ya kipengee cha Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Matokeo ni mabaya kidogo:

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

    ✅ Jifunze kuhusu [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Klasifishaji cha Support Vector

Viklasifishaji vya Support-Vector ni sehemu ya familia ya [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ya mbinu za ML zinazotumika kwa kazi za uainishaji na urejeshaji. SVM "hupanga mifano ya mafunzo kuwa pointi katika nafasi" ili kuongeza umbali kati ya makundi mawili. Data inayofuata hupangwa katika nafasi hii ili kundi lake liweze kutabiriwa.

### Zoezi - tumia klasifishaji cha Support Vector

Hebu tujaribu kupata usahihi bora kidogo kwa kutumia klasifishaji cha Support Vector.

1. Ongeza koma baada ya kipengee cha K-Neighbors, kisha uongeze mstari huu:

    ```python
    'SVC': SVC(),
    ```

    Matokeo ni mazuri kabisa!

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

    ✅ Jifunze kuhusu [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Viklasifishaji vya Ensemble

Hebu tufuate njia hadi mwisho kabisa, ingawa jaribio lililotangulia lilikuwa zuri kabisa. Tujaribu baadhi ya 'viklasifishaji vya Ensemble', hasa Random Forest na AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Matokeo yanatuwezesha kulinganisha Random Forest na AdaBoost kwenye mapishi yale yale ya asili ya majaribio:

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

✅ Jifunze kuhusu [Viklasifishaji vya Ensemble](https://scikit-learn.org/stable/modules/ensemble.html)

Mbinu hii ya Machine Learning "huchanganya utabiri wa vikadiriaji kadhaa vya msingi" ili kuboresha ubora wa modeli. Katika mfano wetu, tulitumia Random Trees na AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), mbinu ya kukokotoa wastani, huunda 'msitu' wa 'miti ya maamuzi' iliyoongezewa nasibu ili kuzuia ulinganifu kupita kiasi. Kigezo cha n_estimators huwekwa kuwa idadi ya miti.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) hutosheleza klasifishaji kwenye seti ya data, kisha hutosheleza nakala za klasifishaji huyo kwenye seti hiyo hiyo ya data. Huzingatia uzani wa vipengee vilivyoainishwa kimakosa na kurekebisha usawazishaji kwa klasifishaji anayefuata ili kusahihisha hilo.

---

## 🚀Changamoto

Kila mojawapo ya mbinu hizi ina idadi kubwa ya vigezo unavyoweza kurekebisha. Chunguza vigezo chaguomsingi vya kila mbinu na ufikirie jinsi kuvirekebisha kungeathiri ubora wa modeli.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Mapitio na Kujisomea

Kuna istilahi nyingi katika masomo haya, kwa hiyo chukua dakika moja kupitia [orodha hii](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ya istilahi muhimu!

## Kazi ya nyumbani 

[Kucheza na vigezo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->