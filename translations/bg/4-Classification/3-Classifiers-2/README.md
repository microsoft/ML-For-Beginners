# Класификатори за кухни 2

В този втори урок по класификация ще разгледате още начини за класифициране на числови данни. Ще научите и какви са последиците от избора на един класификатор вместо друг.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Предварителни изисквания

Предполагаме, че сте завършили предишните уроци и разполагате с почистен набор от данни във вашата `data` папка, наречена _cleaned_cuisines.csv_ в основната директория на тази папка с 4 урока.

### Подготовка

Заредихме във вашия _notebook.ipynb_ файл почистения набор от данни и го разделихме на рамки от данни X и y, готови за изграждането на модела.

## Карта на класификациите

По-рано научихте за различните възможности за класифициране на данни с помощта на помощния лист на Microsoft. Scikit-learn предлага подобен, но по-подробен помощен лист, който може допълнително да ви помогне да стесните избора на оценители (друг термин за класификатори):

![Карта на машинното обучение от Scikit-learn](../../../../translated_images/bg/map.e963a6a51349425a.webp)
> Съвет: [посетете тази карта онлайн](https://scikit-learn.org/stable/tutorial/machine_learning_map/) и щракнете по пътя, за да прочетете документацията.

### Планът

Тази карта е много полезна, когато вече познавате добре данните си, тъй като можете да „следвате“ пътищата ѝ до дадено решение:

- Разполагаме с >50 примера
- Искаме да предскажем категория
- Разполагаме с етикетирани данни
- Разполагаме с по-малко от 100K примера
- ✨ Можем да изберем Linear SVC
- Ако това не сработи, тъй като разполагаме с числови данни
    - Можем да опитаме ✨ KNeighbors Classifier 
      - Ако това не сработи, опитайте ✨ SVC и ✨ Ensemble Classifiers

Това е много полезен път, който си струва да следвате.

## Упражнение — разделяне на данните

Следвайки този път, трябва да започнем с импортирането на някои библиотеки, които ще използваме.

1. Импортирайте необходимите библиотеки:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Разделете данните на обучаващ и тестов набор:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Оставете тестовия набор без повторно семплиране, така че да съдържа само оригинални рецепти с естественото им разпределение по класове. SMOTE трябва да се изпълни след разделянето и само върху обучаващите данни, за да се избегне изтичане на информация към оценяването. Резултатите по-долу са примери; оценките може да варират в зависимост от версиите на библиотеките и случайността на класификатора.

## Класификатор Linear SVC

Клъстеризиране с опорни вектори (SVC) принадлежи към семейството на методите за машинно обучение „Машини с опорни вектори“ (ще научите повече за тях по-долу). При този метод можете да изберете „ядро“, което определя как да се групират етикетите. Параметърът „C“ се отнася до „регуляризацията“, която регулира влиянието на параметрите. Ядрото може да бъде едно от [няколкото](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); тук го задаваме като „linear“, за да използваме Linear SVC. По подразбиране стойността на Probability е „false“; тук я задаваме като „true“, за да получим оценки на вероятностите. Задаваме случайното състояние на „0“, за да разбъркаме данните и да получим вероятности.

### Упражнение — прилагане на Linear SVC

Започнете, като създадете масив от класификатори. Ще добавяте към него постепенно, докато тестваме. 

1. Започнете с Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Обучете модела си с помощта на Linear SVC и изведете отчет:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Резултатът е доста добър:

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

K-Neighbors принадлежи към семейството от методи за машинно обучение „съседи“, които могат да се използват както за контролирано, така и за неконтролирано обучение. При този метод се създава предварително зададен брой точки, около които се събират данните, така че да могат да се предсказват обобщени етикети за данните.

### Упражнение — прилагане на класификатора K-Neighbors

Предишният класификатор беше добър и работеше добре с данните, но може би можем да постигнем по-висока точност. Опитайте класификатора K-Neighbors.

1. Добавете ред към масива си от класификатори (добавете запетая след елемента Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Резултатът е малко по-лош:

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

    ✅ Научете повече за [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Класификатор с опорни вектори

Класификаторите с опорни вектори са част от семейството на [машините с опорни вектори](https://wikipedia.org/wiki/Support-vector_machine) — методи за машинно обучение, използвани за задачи по класификация и регресия. SVM „проектира обучаващите примери като точки в пространството“, за да увеличи максимално разстоянието между две категории. Следващите данни се проектират в това пространство, за да може да се предскаже категорията им.

### Упражнение — прилагане на класификатор с опорни вектори

Нека опитаме да постигнем малко по-висока точност с класификатор с опорни вектори.

1. Добавете запетая след елемента K-Neighbors, а след това добавете този ред:

    ```python
    'SVC': SVC(),
    ```

    Резултатът е доста добър!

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

    ✅ Научете повече за [опорните вектори](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ансамблови класификатори

Нека следваме пътя докрай, въпреки че предишният тест даде доста добър резултат. Нека опитаме някои ансамблови класификатори, по-конкретно Random Forest и AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Резултатите ни позволяват да сравним Random Forest и AdaBoost върху едни и същи оригинални тестови рецепти:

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

✅ Научете повече за [ансамбловите класификатори](https://scikit-learn.org/stable/modules/ensemble.html)

Този метод на машинно обучение „комбинира прогнозите на няколко базови оценителя“, за да подобри качеството на модела. В нашия пример използвахме Random Trees и AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), метод за осредняване, изгражда „гора“ от „дървета на решенията“, като въвежда случайност, за да избегне преобучаване. Параметърът n_estimators n_estimators се задава като брой на дърветата.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) напасва класификатор към набор от данни, а след това напасва негови копия към същия набор от данни. Той се съсредоточава върху теглата на неправилно класифицираните елементи и коригира напасването на следващия класификатор, за да ги класифицира правилно.

---

## 🚀 Предизвикателство

Всеки от тези методи има голям брой параметри, които можете да настройвате. Проучете параметрите по подразбиране на всеки от тях и помислете как настройването им би повлияло на качеството на модела.

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Преговор и самостоятелно учене

В тези уроци има много специализирани термини, затова отделете малко време, за да прегледате [този списък](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) с полезни термини!

## Задача 

[Експериментиране с параметрите](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->