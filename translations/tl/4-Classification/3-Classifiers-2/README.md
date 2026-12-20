# Mga classifier ng cuisine 2

Sa ikalawang araling ito tungkol sa pag-uuri, susuriin mo ang higit pang mga paraan ng pag-uuri ng numerikong datos. Malalaman mo rin ang mga implikasyon ng pagpili ng isang classifier sa halip na iba.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Mga paunang kinakailangan

Ipagpapalagay naming natapos mo na ang mga naunang aralin at mayroon ka nang nalinis na dataset sa iyong `data` folder na tinatawag na _cleaned_cuisines.csv_ sa root ng folder na ito na may 4 na aralin.

### Paghahanda

Na-load na namin ang iyong _notebook.ipynb_ file kasama ang nalinis na dataset at hinati na namin ito sa mga dataframe na X at y, na handa na para sa proseso ng pagbuo ng modelo.

## Mapa ng pag-uuri

Noong nakaraan, natutuhan mo ang iba't ibang opsyong mayroon ka sa pag-uuri ng datos gamit ang cheat sheet ng Microsoft. May katulad na cheat sheet ang Scikit-learn, ngunit mas detalyado ito at makakatulong pang higit na paliitin ang pagpipilian ng mga estimator mo (isa pang tawag sa mga classifier):

![Mapa ng ML mula sa Scikit-learn](../../../../translated_images/tl/map.e963a6a51349425a.webp)
> Tip: [bisitahin ang mapang ito online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) at mag-click sa mga landas para basahin ang dokumentasyon.

### Ang plano

Napakahalaga ng mapang ito kapag malinaw na sa iyo ang katangian ng datos mo, dahil maaari mong sundan ang mga landas nito hanggang sa makapagpasya:

- Mayroon tayong >50 sample
- Gusto nating hulaan ang isang kategorya
- Mayroon tayong may-label na datos
- Mas kaunti sa 100K ang mga sample natin
- ✨ Maaari tayong pumili ng Linear SVC
- Kung hindi iyon gagana, dahil numeriko ang datos natin
    - Maaari nating subukan ang ✨ KNeighbors Classifier 
      - Kung hindi iyon gagana, subukan ang ✨ SVC at ✨ Ensemble Classifiers

Napakakapaki-pakinabang na landas ito na sundan.

## Ehersisyo - hatiin ang datos

Kung susundan ang landas na ito, dapat magsimula tayo sa pag-import ng ilang library na gagamitin.

1. I-import ang mga kailangang library:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Hatiin ang datos mo para sa pagsasanay at pagsusuri:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Huwag baguhin ang sampling ng set ng pagsusuri upang maglaman lamang ito ng mga orihinal na recipe na may likas na distribusyon ng mga klase. Dapat patakbuhin ang SMOTE pagkatapos ng paghahati, sa datos ng pagsasanay lamang, upang maiwasan ang pagtagas ng impormasyon sa pagsusuri. Mga halimbawa ang mga resulta sa ibaba; maaaring mag-iba ang mga score depende sa bersyon ng mga library at sa pagiging random ng classifier.

## Linear SVC classifier

Pagkakumpol gamit ang Support Vector (SVC) ay kabilang sa pamilya ng mga teknik ng ML na Support-Vector machines (alamin pa ang tungkol sa mga ito sa ibaba). Sa paraang ito, maaari kang pumili ng 'kernel' upang pagpasiyahan kung paano pagsasama-samahin ang mga label. Tumutukoy ang parameter na 'C' sa 'regularization', na kumokontrol sa impluwensiya ng mga parameter. Maaaring isa sa mga sumusunod ang kernel: [ilan](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); dito, itinatakda natin ito sa 'linear' upang matiyak na magagamit natin ang linear SVC. 'false' ang default ng Probability; dito, itinatakda natin ito sa 'true' upang makakuha ng mga pagtataya ng posibilidad. Itinatakda natin sa '0' ang random state upang i-shuffle ang datos at makakuha ng mga posibilidad.

### Ehersisyo - gumamit ng linear SVC

Magsimula sa paggawa ng array ng mga classifier. Unti-unti kang magdaragdag dito habang sumusubok tayo. 

1. Magsimula sa Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Sanayin ang modelo mo gamit ang Linear SVC at mag-print ng ulat:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Maganda ang resulta:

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

## K-Neighbors classifier

Bahagi ang K-Neighbors ng pamilya ng mga paraang ML na "neighbors", na magagamit kapwa sa supervised at unsupervised learning. Sa paraang ito, gumagawa ng paunang itinakdang bilang ng mga punto at tinitipon ang datos sa paligid ng mga puntong ito upang mahulaan ang mga pangkalahatang label para sa datos.

### Ehersisyo - gumamit ng K-Neighbors classifier

Maganda ang naunang classifier at maayos itong gumana sa datos, pero baka mas mapahusay pa natin ang katumpakan. Subukan ang K-Neighbors classifier.

1. Magdagdag ng linya sa array ng mga classifier mo (magdagdag ng kuwit pagkatapos ng Linear SVC item):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Bahagyang mas masama ang resulta:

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

    ✅ Matuto tungkol sa [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Bahagi ang mga Support-Vector classifier ng pamilya ng mga paraang ML na [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) na ginagamit sa mga gawain sa pag-uuri at regression. "Inilalapat ng mga SVM ang mga halimbawa ng pagsasanay sa mga punto sa espasyo" upang mapalaki ang distansya sa pagitan ng dalawang kategorya. Inilalapat ang susunod na datos sa espasyong ito upang mahulaan ang kategorya nito.

### Ehersisyo - gumamit ng Support Vector Classifier

Subukan nating pagandahin pa nang kaunti ang katumpakan gamit ang Support Vector Classifier.

1. Magdagdag ng kuwit pagkatapos ng K-Neighbors item, at pagkatapos ay idagdag ang linyang ito:

    ```python
    'SVC': SVC(),
    ```

    Medyo maganda ang resulta!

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

    ✅ Matuto tungkol sa [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

Sundan natin ang landas hanggang sa pinakadulo, kahit medyo maganda ang resulta ng naunang pagsubok. Subukan natin ang ilang 'Ensemble Classifiers', partikular ang Random Forest at AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Nagbibigay-daan ang mga resulta na paghambingin ang Random Forest at AdaBoost gamit ang parehong orihinal na mga recipe sa pagsusuri:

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

✅ Matuto tungkol sa [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

"Pinagsasama ng paraang ito ng Machine Learning ang mga hula ng ilang batayang estimator" upang mapahusay ang kalidad ng modelo. Sa halimbawa natin, gumamit tayo ng Random Trees at AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), isang paraang gumagamit ng pag-a-average, ang bumubuo ng 'kagubatan' ng mga 'decision tree' na nilagyan ng pagiging random upang maiwasan ang overfitting. Itinatakda ang n_estimators parameter sa bilang ng mga puno.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) nag-aangkop ng classifier sa isang dataset at pagkatapos ay nag-aangkop ng mga kopya ng classifier na iyon sa parehong dataset. Binibigyang-pansin nito ang mga timbang ng mga item na maling nauri at inaayos ang pag-aangkop para maitama ito ng susunod na classifier.

---

## 🚀Hamon

Maraming parameter ang bawat isa sa mga teknik na ito na maaari mong baguhin. Magsaliksik tungkol sa mga default na parameter ng bawat isa at pag-isipan kung ano ang magiging epekto ng pagbabago sa mga parameter na ito sa kalidad ng modelo.

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Pagrepaso at sariling pag-aaral

Maraming jargon sa mga araling ito, kaya maglaan ng sandali upang repasuhin [ang listahang ito](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) ng mga kapaki-pakinabang na termino!

## Takdang-aralin 

[Pag-eksperimento sa mga parameter](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->