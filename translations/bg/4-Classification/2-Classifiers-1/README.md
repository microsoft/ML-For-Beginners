# Класификатори за кухни 1

В този урок ще използвате набора от данни, който запазихте в предишния урок — пълен с чисти, небалансирани данни за кухни.

Ще използвате този набор от данни с различни класификатори, за да _предскажете национална кухня въз основа на група съставки_. Докато го правите, ще научите повече за някои от начините, по които алгоритмите могат да се използват за задачи по класификация.

## [Тест преди урока](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Подготовка

Ако сте завършили [Урок 1](../1-Introduction/README.md), уверете се, че файлът _почистеният_cuisines.csv_ съществува в основната `/data` папка за тези четири урока.

## Упражнение — предскажете национална кухня

1. В папката _notebook.ipynb_ за този урок импортирайте този файл заедно с библиотеката Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Данните изглеждат така:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Сега импортирайте още няколко библиотеки:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Разделете координатите X и y в два DataFrame-а за обучение. `cuisine` може да бъде DataFrame-ът с етикетите:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Той ще изглежда така:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Изтрийте този `Unnamed: 0` стълбец и `cuisine` стълбец, като го наречете `drop()`. Запазете останалите данни като характеристики за обучение:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Характеристиките ви изглеждат така:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Сега сте готови да обучите модела си!

## Избор на класификатор

След като данните ви са чисти и готови за обучение, трябва да решите кой алгоритъм да използвате за задачата. 

Scikit-learn групира класификацията в категорията „Обучение с учител“, където ще намерите много начини за класифициране. [Разнообразието](https://scikit-learn.org/stable/supervised_learning.html) на пръв поглед е доста смайващо. Всички изброени по-долу методи включват техники за класификация:

- Линейни модели
- Методи на опорните вектори
- Стохастичен градиентен спуск
- Най-близки съседи
- Гаусови процеси
- Дървета на решенията
- Ансамблови методи (Класификатор с гласуване)
- Многокласови алгоритми и алгоритми с множество изходи (многокласова и многомаркерна класификация, многокласова класификация с множество изходи)

> Можете също да използвате [невронни мрежи за класифициране на данни](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), но това е извън обхвата на този урок.

### Кой класификатор да изберете?

И така, кой класификатор трябва да изберете? Често добър начин за проверка е да изпробвате няколко и да потърсите добър резултат. Scikit-learn предлага [сравнение едно до друго](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) върху създаден набор от данни, сравняващо KNeighbors, SVC по два начина, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB и QuadraticDiscrinationAnalysis, като резултатите са визуализирани: 

![сравнение на класификатори](../../../../translated_images/bg/comparison.edfab56193a85e7f.webp)
> Графики, генерирани от документацията на Scikit-learn

> AutoML решава този проблем по елегантен начин, като извършва тези сравнения в облака и ви позволява да изберете най-добрия алгоритъм за данните си. Опитайте [тук](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### По-добър подход

По-добър подход от произволното гадаене е да следвате идеите в този лист с подсказки за ML, който можете да изтеглите [Лист с подсказки за ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Тук ще видите, че за нашия многокласов проблем имаме няколко възможности:

![лист с подсказки за многокласови проблеми](../../../../translated_images/bg/cheatsheet.07a475ea444d2223.webp)
> Раздел от листа с подсказки за алгоритми на Microsoft, описващ възможностите за многокласова класификация

✅ Изтеглете този лист с подсказки, разпечатайте го и го закачете на стената си!

### Обосновка

Нека разгледаме дали можем да изберем подходящ подход, като вземем предвид ограниченията си:

- **Невронните мрежи са твърде тежки**. Предвид чистия, но малък набор от данни и факта, че обучението се изпълнява локално чрез notebooks, невронните мрежи са твърде ресурсоемки за тази задача.
- **Класификаторът за два класа изисква стратегия за многокласова класификация**. Можем да използваме подхода „един срещу останалите“, за да обучим двоичен класификатор за всяка кухня срещу всички останали.
- **Дърво на решенията или логистична регресия биха свършили работа**. Може да използваме дърво на решенията или логистична регресия за многокласови данни. 
- **Подсилените дървета на решенията за многокласови задачи решават друг проблем**. Подсиленото дърво на решенията за многокласови задачи е най-подходящо за непараметрични задачи, например такива, предназначени за създаване на класации, така че не е полезно за нас.

### Използване на Scikit-learn 

Ще използваме Scikit-learn, за да анализираме данните си. В Scikit-learn обаче има много начини за използване на логистична регресия. Разгледайте [параметрите, които трябва да подадете](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Трябва да изберем стратегия за многокласова класификация и параметър `solver` когато поискаме от Scikit-learn да извърши логистична регресия. Решателят определя кой алгоритъм се използва за напасване на модела. Параметърът `multi_class` беше отхвърлен в Scikit-learn 1.5 и впоследствие премахнат, затова използваме `OneVsRestClassifier` за изрично задаване на стратегията „един срещу останалите“.

Според документацията, в многокласовия случай алгоритъмът за обучение:

- **Използва схемата „един срещу останалите“ (OvR) схема** когато `LogisticRegression` е обвита в [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Така се обучава по един двоичен класификатор за всеки клас и можем да използваме решателя `liblinear` , който поддържа само двоична класификация.
- **Използва функцията на загуба за многомерна кръстосана ентропия** когато `LogisticRegression` се използва директно с решател, който поддържа многокласова класификация, например `lbfgs`, `sag`, `saga`или `newton-cg`.

> 🎓 Тук „схемата“ може да бъде „ovr“ (един срещу останалите) или „multinomial“. Тъй като логистичната регресия всъщност е предназначена за двоична класификация, тези схеми ѝ позволяват да се справя по-добре със задачи за многокласова класификация. [източник](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Решателят“ се определя като „алгоритъмът, който да се използва в задачата по оптимизация“. [източник](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn предлага тази таблица, за да обясни как решателите се справят с различните предизвикателства, породени от различните типове структури на данните:

![решатели](../../../../translated_images/bg/solvers.5fc648618529e627.webp)

## Упражнение — разделяне на данните

За първия опит с обучението можем да се съсредоточим върху логистичната регресия, тъй като наскоро научихте за нея в предишен урок.
Разделете данните си на групи за обучение и тестване, като извикате `train_test_split()`, като запазите пропорциите на класовете чрез `stratify`. След това приложете SMOTE само към данните за обучение:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Никога не правете повторно семплиране на тестовия набор: той трябва да съдържа само оригинални рецепти с естественото им разпределение по класове. Прилагането на SMOTE преди разделянето води до изтичане на информация между наборите за обучение и тестване и може да завиши оценките на модела.

## Упражнение — прилагане на логистична регресия

Тъй като работите с многокласовия случай, трябва да изберете коя _схема_ да използвате и кой _решател_ да зададете. Обвийте LogisticRegression в OneVsRestClassifier и използвайте решателя **liblinear** за обучение.

1. Създайте логистична регресия „един срещу останалите“ с решателя, зададен на `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Опитайте друг решател, например `lbfgs`, който често е зададен по подразбиране

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Можете да видите модела в действие, като тествате един ред с данни (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Резултатът се отпечатва:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Опитайте с друг номер на ред и проверете резултатите

1. За да навлезете по-надълбоко, можете да проверите точността на тази прогноза:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Резултатът се отпечатва — най-добрата му догадка е корейска кухня, с висока вероятност:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Получете повече подробности, като отпечатате отчет за класификацията, както направихте в уроците за регресия:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | прецизност | пълнота | F1-мярка | брой |
    | ------------ | --------- | ------ | -------- | ------- |
    | китайска      | 0.72      | 0.71   | 0.72     | 133     |
    | индийска       | 0.92      | 0.95   | 0.94     | 179     |
    | японска     | 0.62      | 0.68   | 0.65     | 96      |
    | корейска       | 0.85      | 0.77   | 0.81     | 240     |
    | тайландска         | 0.70      | 0.77   | 0.73     | 87      |
    | точност     |           |        | 0.79     | 735     |
    | средна стойност по макросредно    | 0.76      | 0.78   | 0.77     | 735     |
    | претеглена средна стойност | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Предизвикателство

В този урок използвахте почистените си данни, за да създадете модел за машинно обучение, който може да предсказва национална кухня въз основа на набор от съставки. Отделете време, за да разгледате множеството възможности, които Scikit-learn предлага за класифициране на данни. Проучете по-задълбочено понятието „решаващ алгоритъм“, за да разберете какво се случва зад кулисите.

## [Тест след урока](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Преговор и самостоятелно учене

Научете малко повече за математиката зад логистичната регресия в [този урок](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Задание 

[Проучете решаващите алгоритми](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Отказ от отговорност**:
Този документ е преведен с помощта на AI преводачески услуга [Co-op Translator](https://github.com/Azure/co-op-translator). Въпреки че се стремим към точност, моля имайте предвид, че автоматизираните преводи могат да съдържат грешки или неточности. Оригиналният документ на неговия роден език трябва да се счита за авторитетен източник. За критична информация се препоръчва професионален човешки превод. Ние не носим отговорност за каквито и да е недоразумения или неправилни тълкувания, произтичащи от използването на този превод.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->