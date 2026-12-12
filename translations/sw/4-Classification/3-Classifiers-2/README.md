# Viainishaji vya vyakula 2

Katika somo hili la pili kuhusu uainishaji, utachunguza njia zaidi za kuainisha data za nambari. Pia utajifunza athari za kuchagua kiainishaji kimoja badala ya kingine.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Masharti ya awali

Tunadhania kuwa umekamilisha masomo yaliyotangulia na una seti ya data iliyosafishwa ndani ya folda yako ya `data` inayoitwa _iliyoboreshwa_cuisines.csv_ kwenye folda kuu ya folda hii yenye masomo 4.

### Maandalizi

Tumepakia faili lako la _notebook.ipynb_ lenye seti ya data iliyosafishwa na tumeigawa katika fremu za data za X na y, zikiwa tayari kwa mchakato wa kuunda modeli.

## Ramani ya uainishaji

Hapo awali, ulijifunza kuhusu chaguo mbalimbali ulizonazo unapoweka data katika makundi ukitumia kijitabu cha mwongozo cha Microsoft. Scikit-learn ina kijitabu cha mwongozo kinachofanana, lakini chenye maelezo zaidi, kinachoweza kusaidia kupunguza zaidi chaguo za vikadiriaji vyako (neno jingine la viainishaji):

![Ramani ya ML kutoka Scikit-learn](../../../../translated_images/sw/map.e963a6a51349425a.webp)
> Dokezo: [tembelea ramani hii mtandaoni](https://scikit-learn.org/stable/tutorial/machine_learning_map/) na ubofye njia ili kusoma nyaraka.

### Mpango

Ramani hii inasaidia sana baada ya kuelewa vizuri data yako, kwani unaweza 'kufuata' njia zake hadi ufikie uamuzi:

- Tuna >sampuli 50
- Tunataka kutabiri kategoria
- Tuna data iliyo na lebo
- Tuna sampuli zisizozidi 100K
- ✨ Tunaweza kuchagua Linear SVC
- Ikiwa hilo halitafanya kazi, kwa kuwa tuna data za nambari
    - Tunaweza kujaribu ✨ KNeighbors Classifier 
      - Ikiwa hilo halitafanya kazi, jaribu ✨ SVC na ✨ Ensemble Classifiers

Hii ni njia yenye manufaa sana ya kufuata.

## Zoezi - gawanya data

Tukifuata njia hii, tunapaswa kuanza kwa kuleta baadhi ya maktaba za kutumia.

1. Leta maktaba zinazohitajika:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Gawanya data yako ya mafunzo na ya majaribio:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Acha seti ya majaribio bila kufanya sampuli upya ili iwe na mapishi ya awali pekee, pamoja na mgawanyo wake wa kawaida wa madarasa. SMOTE lazima iendeshwe baada ya mgawanyo, kwenye data za mafunzo pekee, ili kuzuia taarifa kuvuja hadi kwenye tathmini. Matokeo yaliyo hapa chini ni mifano; alama zinaweza kutofautiana kulingana na matoleo ya maktaba na nasibu ya kiainishaji.

## Kiainishaji cha Linear SVC

Uchanganuzi wa vikundi wa Support-Vector (SVC) ni mojawapo ya mbinu za ML za familia ya Support-Vector machines (jifunze zaidi kuhusu hizi hapa chini). Katika mbinu hii, unaweza kuchagua 'kernel' ili kuamua jinsi ya kuweka lebo katika makundi. Kigezo cha 'C' kinarejelea 'regularization', inayodhibiti athari za vigezo. Kernel inaweza kuwa mojawapo ya [kadhaa](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); hapa tunaiweka kuwa 'linear' ili kuhakikisha tunatumia Linear SVC. Kwa chaguomsingi, Probability ni 'false'; hapa tunaiweka kuwa 'true' ili kupata makadirio ya uwezekano. Tunaweka random state kuwa '0' ili kuchanganya data na kupata uwezekano.

### Zoezi - tumia Linear SVC

Anza kwa kuunda safu ya viainishaji. Utaongeza vipengee kwenye safu hii hatua kwa hatua tunapofanya majaribio. 

1. Anza na Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Funza modeli yako kwa kutumia Linear SVC kisha uchapishe ripoti:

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

## Kiainishaji cha K-Neighbors

K-Neighbors ni sehemu ya familia ya mbinu za ML za "majirani", zinazoweza kutumika kwa ujifunzaji unaosimamiwa na usiosimamiwa. Katika mbinu hii, idadi iliyobainishwa mapema ya pointi huundwa na data hukusanywa kuzunguka pointi hizo ili lebo za jumla ziweze kutabiriwa kwa data.

### Zoezi - tumia kiainishaji cha K-Neighbors

Kiainishaji kilichotangulia kilikuwa kizuri na kilifanya kazi vizuri na data, lakini labda tunaweza kuboresha usahihi. Jaribu kiainishaji cha K-Neighbors.

1. Ongeza mstari kwenye safu yako ya viainishaji (ongeza koma baada ya kipengee cha Linear SVC):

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

## Kiainishaji cha Support Vector

Viainishaji vya Support-Vector ni sehemu ya familia ya [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) ya mbinu za ML zinazotumika kwa kazi za uainishaji na urejeshaji. SVMs "hupanga mifano ya mafunzo katika pointi kwenye nafasi" ili kuongeza umbali kati ya kategoria mbili. Data zinazofuata hupangwa katika nafasi hii ili kategoria zake ziweze kutabiriwa.

### Zoezi - tumia Kiainishaji cha Support Vector

Hebu tujaribu kuboresha kidogo usahihi kwa kutumia Kiainishaji cha Support Vector.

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

## Viainishaji vya Ensemble

Hebu tufuate njia hadi mwisho kabisa, ingawa jaribio lililotangulia lilikuwa zuri kabisa. Hebu tujaribu baadhi ya 'Ensemble Classifiers', hasa Random Forest na AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Matokeo yanatuwezesha kulinganisha Random Forest na AdaBoost kwenye mapishi yale yale ya awali ya majaribio:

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

✅ Jifunze kuhusu [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Mbinu hii ya ujifunzaji wa mashine "huunganisha utabiri wa vikadiriaji kadhaa vya msingi" ili kuboresha ubora wa modeli. Katika mfano wetu, tulitumia Random Trees na AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), ambayo ni mbinu ya wastani, huunda 'msitu' wa 'miti ya maamuzi' iliyo na nasibu ili kuzuia modeli kuendana kupita kiasi na data. Kigezo cha n_estimators huwekwa kuwa idadi ya miti.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) hufitisha kiainishaji kwenye seti ya data, kisha hufitisha nakala za kiainishaji hicho kwenye seti hiyo hiyo ya data. Huzingatia uzani wa vipengee vilivyoainishwa kimakosa na kurekebisha ufitingi kwa kiainishaji kinachofuata ili kusahihisha hilo.

---

## 🚀Changamoto

Kila mojawapo ya mbinu hizi ina idadi kubwa ya vigezo unavyoweza kurekebisha. Chunguza vigezo chaguomsingi vya kila mbinu na ufikirie maana ya kurekebisha vigezo hivyo kwa ubora wa modeli.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Kagua na ujifunze mwenyewe

Masomo haya yana istilahi nyingi za kiufundi, kwa hiyo chukua dakika moja kuzipitia [orodha hii](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ya istilahi muhimu!

## Kazi ya nyumbani 

[Jaribio la vigezo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->