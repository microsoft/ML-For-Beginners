# Класифікатори кухонь 2

У цьому другому уроці з класифікації ви розглянете більше способів класифікувати числові дані. Також ви дізнаєтеся про наслідки вибору одного класифікатора замість іншого.

## [Тест перед уроком](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Попередні вимоги

Ми припускаємо, що ви завершили попередні уроки й маєте очищений набір даних у своїй `data` папці під назвою _cleaned_cuisines.csv_ у кореневій папці цього курсу з 4 уроків.

### Підготовка

Ми завантажили ваш файл _notebook.ipynb_ з очищеним набором даних і розділили його на фрейми даних X та y, готові до побудови моделі.

## Карта класифікації

Раніше ви дізналися про різні варіанти класифікації даних із використанням шпаргалки Microsoft. Scikit-learn пропонує схожу, але детальнішу шпаргалку, яка може допомогти ще більше звузити вибір оцінювачів (інший термін для класифікаторів):

![Карта ML від Scikit-learn](../../../../translated_images/uk/map.e963a6a51349425a.webp)
> Порада: [перегляньте цю карту онлайн](https://scikit-learn.org/stable/tutorial/machine_learning_map/) і пройдіть шляхом, щоб прочитати документацію.

### План

Ця карта дуже корисна, коли ви добре розумієте свої дані, оскільки за її шляхами можна «пройти» до рішення:

- Маємо >50 зразків
- Хочемо передбачити категорію
- Маємо розмічені дані
- Маємо менше ніж 100 тис. зразків
- ✨ Можемо вибрати Linear SVC
- Якщо це не спрацює, оскільки маємо числові дані
    - можемо спробувати ✨ класифікатор KNeighbors 
      - Якщо це не спрацює, спробуйте ✨ SVC і ✨ ансамблеві класифікатори

Цим шляхом дуже корисно йти.

## Вправа — розділення даних

Рухаючись цим шляхом, спершу імпортуймо потрібні бібліотеки.

1. Імпортуйте потрібні бібліотеки:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Розділіть навчальні та тестові дані:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Залиште тестову вибірку без передискретизації, щоб вона містила лише оригінальні рецепти з природним розподілом класів. SMOTE потрібно запускати після розділення даних і застосовувати лише до навчальних даних, щоб уникнути витоку інформації в оцінювання. Наведені нижче результати є прикладами; оцінки можуть відрізнятися залежно від версій бібліотек і випадковості класифікатора.

## Класифікатор Linear SVC

Кластеризація опорних векторів (SVC) є підвидом сімейства методів машинного навчання «машини опорних векторів» (докладніше про них нижче). У цьому методі можна вибрати «ядро», яке визначатиме спосіб кластеризації міток. Параметр «C» стосується «регуляризації», яка регулює вплив параметрів. Ядро може бути одним із [кількох](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); тут ми вибираємо «linear», щоб скористатися лінійним SVC. За замовчуванням параметр імовірностей має значення «false»; тут ми встановлюємо його в «true», щоб отримати оцінки ймовірностей. Для перемішування даних і отримання ймовірностей ми встановлюємо стан генератора випадкових чисел у «0».

### Вправа — застосування Linear SVC

Спершу створіть масив класифікаторів. У міру тестування ви поступово додаватимете до нього елементи. 

1. Почніть із Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Навчіть модель за допомогою Linear SVC і виведіть звіт:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    Результат досить хороший:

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

## Класифікатор K-сусідів

K-сусіди належать до сімейства методів машинного навчання «сусіди», які можна використовувати як у навчанні з учителем, так і без нього. У цьому методі створюється заздалегідь визначена кількість точок, навколо яких збираються дані, щоб можна було передбачати узагальнені мітки для даних.

### Вправа — застосування класифікатора K-сусідів

Попередній класифікатор був хорошим і добре працював із даними, але, можливо, можна досягти кращої точності. Спробуйте класифікатор K-сусідів.

1. Додайте рядок до масиву класифікаторів (поставте кому після елемента Linear SVC):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    Результат трохи гірший:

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

    ✅ Дізнайтеся про [K-сусідів](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Класифікатор опорних векторів

Класифікатори опорних векторів належать до сімейства [машин опорних векторів](https://wikipedia.org/wiki/Support-vector_machine) — методів машинного навчання, які використовуються для класифікації та регресії. SVM «відображають навчальні приклади як точки у просторі», щоб максимізувати відстань між двома категоріями. Подальші дані відображаються в цьому просторі, щоб можна було передбачити їхню категорію.

### Вправа — застосування класифікатора опорних векторів

Спробуймо трохи підвищити точність за допомогою класифікатора опорних векторів.

1. Поставте кому після елемента K-сусідів, а потім додайте цей рядок:

    ```python
    'SVC': SVC(),
    ```

    Результат досить хороший!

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

    ✅ Дізнайтеся про [опорні вектори](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ансамблеві класифікатори

Пройдімо шлях до самого кінця, хоча попередній тест дав досить хороший результат. Спробуймо ансамблеві класифікатори, зокрема Random Forest і AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

Результати дають змогу порівняти Random Forest і AdaBoost на тій самій початковій тестовій вибірці рецептів:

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

✅ Дізнайтеся про [ансамблеві класифікатори](https://scikit-learn.org/stable/modules/ensemble.html)

Цей метод машинного навчання «поєднує прогнози кількох базових оцінювачів», щоб підвищити якість моделі. У нашому прикладі ми використовували Random Trees і AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), метод усереднення, створює «ліс» із «дерев рішень», додаючи випадковість, щоб уникнути перенавчання. Параметр n_estimators n_estimators встановлюється рівним кількості дерев.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) навчає класифікатор на наборі даних, а потім навчає його копії на тому самому наборі даних. Він зосереджується на вагах неправильно класифікованих елементів і коригує налаштування наступного класифікатора, щоб виправити помилки.

---

## 🚀Виклик

Кожен із цих методів має велику кількість параметрів, які можна налаштовувати. Дослідіть параметри за замовчуванням для кожного методу й поміркуйте, як їх налаштування вплине на якість моделі.

## [Тест після уроку](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Повторення й самостійне навчання

У цих уроках багато спеціальних термінів, тож приділіть хвилину, щоб переглянути [цей список](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) корисної термінології!

## Завдання 

[Налаштування параметрів](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->