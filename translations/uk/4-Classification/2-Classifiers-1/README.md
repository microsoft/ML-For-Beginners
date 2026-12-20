# Класифікатори кухонь 1

У цьому уроці ви скористаєтеся набором даних, збереженим у попередньому уроці: він містить чисті, незбалансовані дані про кухні.

Ви використаєте цей набір даних із різними класифікаторами, щоб _передбачити національну кухню за набором інгредієнтів_. Під час роботи ви дізнаєтеся більше про деякі способи застосування алгоритмів для задач класифікації.

## [Тест перед лекцією](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Підготовка

Якщо ви виконали [Урок 1](../1-Introduction/README.md), переконайтеся, що _очищений_cuisines.csv_ файл є в кореневій `/data` теці для цих чотирьох уроків.

## Вправа — передбачення національної кухні

1. Працюючи в теці _notebook.ipynb_ цього уроку, імпортуйте цей файл разом із бібліотекою Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Дані мають такий вигляд:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Тепер імпортуйте ще кілька бібліотек:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Розділіть координати X і y на два фрейми даних для навчання. `cuisine` може бути фреймом даних міток:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Результат матиме такий вигляд:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Видаліть цей `Unnamed: 0` стовпець і `cuisine` стовпець, назвавши результат `drop()`. Збережіть решту даних як ознаки для навчання:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Ваші ознаки мають такий вигляд:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Тепер ви готові навчити модель!

## Вибір класифікатора

Тепер, коли ваші дані очищено й підготовлено до навчання, потрібно вирішити, який алгоритм використати. 

Scikit-learn відносить класифікацію до контрольованого навчання, і в цій категорії ви знайдете багато способів класифікації. [Різноманіття](https://scikit-learn.org/stable/supervised_learning.html) на перший погляд може збити з пантелику. Усі наведені нижче методи містять прийоми класифікації:

- Лінійні моделі
- Метод опорних векторів
- Стохастичний градієнтний спуск
- Метод найближчих сусідів
- Гаусові процеси
- Дерева рішень
- Ансамблеві методи (Класифікатор голосування)
- Багатокласові алгоритми та алгоритми з кількома виходами (багатокласова класифікація та класифікація з кількома мітками, багатокласова класифікація з кількома виходами)

> Для класифікації даних також можна використовувати [нейронні мережі](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), але це виходить за межі цього уроку.

### Який класифікатор обрати?

Отже, який класифікатор варто обрати? Часто можна перевірити кілька варіантів і пошукати той, що дає найкращий результат. Scikit-learn пропонує [порівняння пліч-о-пліч](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) на створеному наборі даних із порівнянням KNeighbors, SVC у двох варіантах, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB і QuadraticDiscrinationAnalysis; результати показано у вигляді візуалізації: 

![порівняння класифікаторів](../../../../translated_images/uk/comparison.edfab56193a85e7f.webp)
> Графіки, створені на основі документації Scikit-learn

> AutoML елегантно розв’язує цю проблему, виконуючи такі порівняння у хмарі й даючи змогу вибрати найкращий алгоритм для ваших даних. Спробуйте [тут](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Кращий підхід

Однак замість навмання вгадувати краще скористатися рекомендаціями з цієї пам’ятки з машинного навчання, яку можна завантажити: [пам’ятка з машинного навчання](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Тут ми бачимо, що для нашої багатокласової задачі є кілька варіантів:

![пам’ятка для багатокласових задач](../../../../translated_images/uk/cheatsheet.07a475ea444d2223.webp)
> Фрагмент пам’ятки Microsoft з алгоритмів, у якому описано варіанти багатокласової класифікації

✅ Завантажте цю пам’ятку, роздрукуйте її та повісьте на стіну!

### Обґрунтування

Спробуймо обміркувати різні підходи з огляду на наявні обмеження:

- **Нейронні мережі надто ресурсоємні**. З огляду на те, що наш набір даних чистий, але невеликий, а навчання ми виконуємо локально в ноутбуках, нейронні мережі для цього завдання надто ресурсоємні.
- **Для двокласового класифікатора потрібна стратегія для багатокласової класифікації**. Можна скористатися стратегією «один проти решти» й навчити бінарний класифікатор для кожної кухні, порівнюючи її з усіма іншими.
- **Можна використати дерево рішень або логістичну регресію**. Для багатокласових даних може підійти дерево рішень або логістична регресія. 
- **Багатокласові бустингові дерева рішень розв’язують іншу задачу**. Багатокласове бустингове дерево рішень найкраще підходить для непараметричних задач, наприклад для побудови рейтингів, тож нам воно не підходить.

### Використання Scikit-learn 

Для аналізу даних ми використовуватимемо Scikit-learn. Однак у Scikit-learn є багато способів застосувати логістичну регресію. Перегляньте [параметри, які потрібно передати](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Потрібно вибрати стратегію для багатокласової класифікації та `solver` коли ми просимо Scikit-learn виконати логістичну регресію. Розв’язувач визначає, який алгоритм буде використано для підгонки моделі. Параметр `multi_class` був застарілим у Scikit-learn 1.5 і згодом його видалили, тож ми використовуємо `OneVsRestClassifier` щоб явно вибрати стратегію «один проти решти».

Згідно з документацією, у багатокласовому випадку алгоритм навчання:

- **використовує схему «один проти решти» (OvR) «один проти решти»** якщо `LogisticRegression` обгорнуто в [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Це навчає один бінарний класифікатор для кожного класу й дає змогу використовувати `liblinear` розв’язувач, який підтримує лише бінарну класифікацію.
- **використовує функцію втрат мультиноміальної перехресної ентропії** якщо `LogisticRegression` використовується безпосередньо з розв’язувачем, який підтримує багатокласову класифікацію, наприклад `lbfgs`, `sag`, `saga`, або `newton-cg`.

> 🎓 Тут «схемою» може бути «ovr» («один проти решти») або «multinomial». Оскільки логістична регресія насправді розроблена для бінарної класифікації, ці схеми дають їй змогу краще працювати із задачами багатокласової класифікації. [джерело](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 «Розв’язувач» визначається як «алгоритм, що використовується для задачі оптимізації». [джерело](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn пропонує цю таблицю, щоб пояснити, як розв’язувачі працюють із різними задачами, зумовленими різними типами структур даних:

![розв’язувачі](../../../../translated_images/uk/solvers.5fc648618529e627.webp)

## Вправа — розділення даних

Для першої спроби навчання можна зосередитися на логістичній регресії, адже нещодавно ви вивчали її на попередньому уроці.
Розділіть дані на навчальну й тестову групи за допомогою `train_test_split()`, зберігаючи пропорції класів за допомогою `stratify`. Потім застосуйте SMOTE лише до навчальних даних:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Ніколи не виконуйте повторне вибирання тестового набору: він має містити лише початкові рецепти з природним розподілом класів. Застосування SMOTE до розділення даних призводить до витоку інформації між навчальним і тестовим наборами та може завищити оцінки моделі.

## Вправа — застосування логістичної регресії

Оскільки ви працюєте з багатокласовим випадком, потрібно вибрати, яку _схему_ використати та який _розв’язувач_ задати. Обгорніть LogisticRegression у OneVsRestClassifier і використайте розв’язувач **liblinear** для навчання.

1. Створіть логістичну регресію за схемою «один проти решти» з розв’язувачем `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Спробуйте інший розв’язувач, наприклад `lbfgs`, який часто встановлено за замовчуванням

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Ви можете побачити цю модель у дії, протестувавши один рядок даних (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Результат виведено:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Спробуйте інший номер рядка та перевірте результати

1. Щоб розібратися глибше, можна перевірити точність цього прогнозу:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Результат виведено — модель найімовірніше визначила корейську кухню, причому з високою ймовірністю:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Отримайте докладнішу інформацію, вивівши звіт про класифікацію, як ви робили на уроках із регресії:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | точність | повнота | F1-міра | кількість |
    | ------------ | --------- | ------ | -------- | ------- |
    | китайська      | 0.72      | 0.71   | 0.72     | 133     |
    | індійська       | 0.92      | 0.95   | 0.94     | 179     |
    | японська     | 0.62      | 0.68   | 0.65     | 96      |
    | корейська       | 0.85      | 0.77   | 0.81     | 240     |
    | тайська         | 0.70      | 0.77   | 0.73     | 87      |
    | точність     |           |        | 0.79     | 735     |
    | макросереднє    | 0.76      | 0.78   | 0.77     | 735     |
    | зважене середнє | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Завдання

На цьому уроці ви використали очищені дані, щоб створити модель машинного навчання, яка може передбачати національну кухню за набором інгредієнтів. Приділіть час, щоб ознайомитися з численними можливостями Scikit-learn для класифікації даних. Глибше розберіться з поняттям «solver», щоб зрозуміти, що відбувається за лаштунками.

## [Тест після лекції](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Повторення та самостійне навчання

Дізнайтеся трохи більше про математику, що лежить в основі логістичної регресії, у [цьому уроці](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Завдання 

[Вивчіть розв’язувачі](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Відмова від відповідальності**:
Цей документ було перекладено за допомогою сервісу штучного інтелекту для перекладу [Co-op Translator](https://github.com/Azure/co-op-translator). Хоча ми прагнемо до точності, будь ласка, майте на увазі, що автоматичні переклади можуть містити помилки або неточності. Оригінальний документ рідною мовою слід вважати авторитетним джерелом. Для критично важливої інформації рекомендується професійний людський переклад. Ми не несемо відповідальності за будь-які непорозуміння або неправильні тлумачення, що виникли внаслідок використання цього перекладу.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->