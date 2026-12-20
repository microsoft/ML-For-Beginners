# Класификатори кухиња 2

У овој другој лекцији о класификацији истражићете више начина за класификацију нумеричких података. Научићете и какве последице има избор једног класификатора уместо другог.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Предуслов

Претпостављамо да сте завршили претходне лекције и да имате очишћен скуп података у својој `data` фасцикли под називом _cleaned_cuisines.csv_ у корену ове фасцикле са 4 лекције.

### Припрема

Учитајте своју датотеку _notebook.ipynb_ са очишћеним скупом података и поделите га у оквире података X и y, спремне за процес изградње модела.

## Мапа класификације

Претходно сте научили о разним могућностима за класификацију података помоћу Мајкрософтовог подсетника. Scikit-learn нуди сличан, али детаљнији подсетник који може додатно да вам помогне да сузите избор процењивача (други назив за класификаторе):

![Мапа машинског учења из Scikit-learn-а](../../../../translated_images/sr/map.e963a6a51349425a.webp)
> Савет: [посетите ову мапу на мрежи](https://scikit-learn.org/stable/tutorial/machine_learning_map/) и кликћите дуж путање да бисте прочитали документацију.

### План

Ова мапа је веома корисна када јасно разумете своје податке, јер можете да „пратите“ њене путање до одлуке:

- Имамо >50 узорака
- Желимо да предвидимо категорију
- Имамо означене податке
- Имамо мање од 100 хиљада узорака
- ✨ Можемо да изаберемо Linear SVC
- Ако то не успе, пошто имамо нумеричке податке
    - Можемо да испробамо ✨ KNeighbors Classifier 
      - Ако ни то не успе, испробајте ✨ SVC и ✨ класификаторе ансамбла

Ово је веома корисна путања коју можете да пратите.

## Вежба — поделите податке

Пратећи ову путању, требало би да почнемо увозом неких библиотека које ћемо користити.

1. Увезите потребне библиотеке:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Поделите податке на скупове за обучавање и тестирање:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Оставите тестни скуп без поновног узорковања како би садржао само оригиналне рецепте са њиховом природном расподелом класа. SMOTE треба да се покрене тек после поделе, и то само над подацима за обучавање, како би се избегло цурење информација у евалуацију. Резултати у наставку су примери; оцене могу да се разликују у зависности од верзија библиотека и случајности класификатора.

## Класификатор Linear SVC

Груписање помоћу Support-Vector-а (SVC) је део породице техника машинског учења Support-Vector Machines (сазнајте више о њима у наставку). У овој методи можете да изаберете „кернел“ како бисте одредили начин груписања ознака. Параметар „C“ односи се на „регуларизацију“, којом се регулише утицај параметара. Кернел може бити један од [неколико](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); овде га постављамо на „linear“ како бисмо користили Linear SVC. Подразумевана вредност за вероватноћу је „false“; овде је постављамо на „true“ како бисмо добили процене вероватноће. Насумично стање постављамо на „0“ да бисмо измешали податке и добили вероватноће.

### Вежба — примените Linear SVC

Почните тако што ћете направити низ класификатора. Постепено ћете га проширивати док будемо тестирали. 

1. Почните са Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Обучите модел помоћу Linear SVC-а и прикажите извештај:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Резултат је прилично добар:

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

## Класификатор K-Neighbors

K-Neighbors је део породице метода машинског учења „neighbors“, које се могу користити и за надгледано и за ненадгледано учење. У овој методи унапред се одређује број тачака, а подаци се прикупљају око тих тачака како би се могле предвидети уопштене ознаке за податке.

### Вежба — примените класификатор K-Neighbors

Претходни класификатор је био добар и добро је радио са подацима, али можда можемо да постигнемо бољу тачност. Испробајте класификатор K-Neighbors.

1. Додајте линију у низ класификатора (додајте зарез после ставке Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Резултат је нешто лошији:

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

    ✅ Сазнајте више о [K-Neighbors-у](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Класификатор Support Vector

Класификатори Support-Vector део су породице [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) метода машинског учења које се користе за задатке класификације и регресије. SVM-ови „мапирају примере за обучавање у тачке у простору“ како би максимално повећали растојање између две категорије. Наредни подаци се мапирају у тај простор, па се њихова категорија може предвидети.

### Вежба — примените класификатор Support Vector

Покушајмо да постигнемо нешто бољу тачност помоћу класификатора Support Vector.

1. Додајте зарез после ставке K-Neighbors, а затим додајте ову линију:

    ```python
    'SVC': SVC(),
    ```

    Резултат је веома добар!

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

    ✅ Сазнајте више о [Support-Vector-има](https://scikit-learn.org/stable/modules/svm.html#svm)

## Класификатори ансамбла

Пратимо путању до самог краја, иако је претходни тест био веома добар. Испробајмо неке класификаторе ансамбла, конкретно Random Forest и AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Резултати нам омогућавају да упоредимо Random Forest и AdaBoost на истим оригиналним тестним рецептима:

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

✅ Сазнајте више о [класификаторима ансамбла](https://scikit-learn.org/stable/modules/ensemble.html)

Овај метод машинског учења „комбинује предвиђања више основних процењивача“ како би побољшао квалитет модела. У нашем примеру користили смо Random Trees и AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), метода усредњавања, гради „шуму“ „стабала одлучивања“ са унетом случајношћу како би се избегло прекомерно прилагођавање. Параметар n_estimators се поставља на број стабала.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) прилагођава класификатор скупу података, а затим обучава његове копије на истом скупу података. Усредсређује се на тежине погрешно класификованих ставки и прилагођава модел за следећи класификатор како би исправио грешке.

---

## 🚀Изазов

Свака од ових техника има велики број параметара које можете да подешавате. Истражите подразумеване параметре сваке технике и размислите о томе како би њихово подешавање утицало на квалитет модела.

## [Квиз после предавања](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Понављање и самостално учење

У овим лекцијама има много стручних израза, па одвојите тренутак да прегледате [ову листу](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) корисних термина!

## Задатак 

[Играње са параметрима](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->