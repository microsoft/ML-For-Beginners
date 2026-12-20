# Класификатори кухиња 1

У овој лекцији користићете скуп података који сте сачували у претходној лекцији, а који садржи чисте, неуравнотежене податке о кухињама.

Користићете овај скуп података са разним класификаторима да бисте _предвидели националну кухињу на основу групе састојака_. Током рада научићете више о неким начинима на које се алгоритми могу користити за задатке класификације.

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Припрема

Под претпоставком да сте завршили [Лекцију 1](../1-Introduction/README.md), проверите да ли _очишћена_cuisines.csv_ датотека постоји у основној `/data` фасцикли за ове четири лекције.

## Вежба — предвиђање националне кухиње

1. Радећи у фасцикли _notebook.ipynb_ ове лекције, увезите ту датотеку заједно са библиотеком Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Подаци изгледају овако:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Сада увезите још неколико библиотека:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Поделите координате X и y у два оквира података за обуку. `cuisine` може бити оквир података са ознакама:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Изгледаће овако:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Избаците ту `Unnamed: 0` колону и `cuisine` колону, називајући је `drop()`. Сачувајте остатак података као карактеристике за обуку:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Ваше карактеристике изгледају овако:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Сада сте спремни да обучите модел!

## Избор класификатора

Сада када су ваши подаци чисти и спремни за обуку, треба да одлучите који алгоритам ћете користити за овај задатак. 

Scikit-learn сврстава класификацију у надгледано учење, а у тој категорији наћи ћете много начина за класификацију. [Разноврсност](https://scikit-learn.org/stable/supervised_learning.html) на први поглед делује прилично збуњујуће. Све следеће методе обухватају технике класификације:

- Линеарни модели
- Машине потпорних вектора
- Стохастички градијентни спуст
- Најближи суседи
- Гаусови процеси
- Стабла одлучивања
- Ансамбл методе (Гласачки класификатор)
- Алгоритми за вишекласну класификацију и више излаза (вишекласна и вишеналепничка класификација, вишекласна класификација са више излаза)

> За класификацију података можете користити и [неуронске мреже](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), али то је ван оквира ове лекције.

### Који класификатор изабрати?

Дакле, који класификатор треба да изаберете? Често је добар начин за тестирање то да испробате неколико класификатора и потражите добар резултат. Scikit-learn нуди [поређење један поред другог](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) на генерисаном скупу података, у ком се пореде KNeighbors, SVC на два начина, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB и QuadraticDiscrinationAnalysis, а резултати су приказани визуелно: 

![поређење класификатора](../../../../translated_images/sr/comparison.edfab56193a85e7f.webp)
> Графикони генерисани на основу документације за Scikit-learn

> AutoML уредно решава овај проблем тако што покреће ова поређења у облаку и омогућава вам да изаберете најбољи алгоритам за своје податке. Испробајте га [овде](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Бољи приступ

Међутим, боље је да уместо насумичног погађања следите смернице на овом листу за брзи преглед [ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Овде сазнајемо да за наш вишекласни проблем имамо неколико могућности:

![листа за брзи преглед за вишекласне проблеме](../../../../translated_images/sr/cheatsheet.07a475ea444d2223.webp)
> Део Мајкрософтовог листа за брзи преглед алгоритама који приказује могућности за вишекласну класификацију

✅ Преузмите овај лист за брзи преглед, одштампајте га и окачите на зид!

### Образложење

Погледајмо можемо ли да образложимо различите приступе узимајући у обзир ограничења која имамо:

- **Неуронске мреже су превише захтевне**. С обзиром на то да је наш скуп података чист, али мали, као и на чињеницу да обуку покрећемо локално преко бележница, неуронске мреже су превише захтевне за овај задатак.
- **Двокласном класификатору је потребна стратегија за више класа**. Можемо да користимо приступ један-против-осталих да обучимо бинарни класификатор за сваку кухињу у односу на све остале.
- **Стабло одлучивања или логистичка регресија могу да послуже**. Стабло одлучивања би могло да послужи, као и логистичка регресија за вишекласне податке. 
- **Побољшана стабла одлучивања за више класа решавају другачији проблем**. Побољшано стабло одлучивања за више класа најпогодније је за непараметарске задатке, на пример задатке осмишљене за прављење рангирања, па нам није корисно.

### Коришћење Scikit-learn-а 

Користићемо Scikit-learn за анализу података. Међутим, постоји много начина да се у Scikit-learn-у користи логистичка регресија. Погледајте [параметре које треба проследити](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Треба да изаберемо стратегију за више класа и `solver` када затражимо од Scikit-learn-а да изврши логистичку регресију. Решавач одређује који се алгоритам користи за уклапање модела. Параметар `multi_class` застарео је у Scikit-learn-у 1.5 и од тада је уклоњен, па користимо `OneVsRestClassifier` да бисмо изричито изабрали стратегију један-против-осталих.

Према документацији, у случају више класа, алгоритам за обуку:

- **Користи приступ један-против-осталих (OvR) шему** када је `LogisticRegression` обухваћен са [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Овим се обучава по један бинарни класификатор за сваку класу и омогућава нам се коришћење `liblinear` решавача, који подржава само бинарну класификацију.
- **Користи губитак унакрсне ентропије за више класа** када се `LogisticRegression` користи директно са решавачем који подржава класификацију са више класа, као што су `lbfgs`, `sag`, `saga`, или `newton-cg`.

> 🎓 „Шема“ овде може бити или „ovr“ (један-против-осталих) или „multinomial“. Пошто је логистичка регресија заправо осмишљена да подржи бинарну класификацију, ове шеме јој омогућавају да боље обрађује вишекласне задатке класификације. [извор](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Решавач“ је дефинисан као „алгоритам који се користи у проблему оптимизације“. [извор](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn нуди ову табелу да би објаснио како се решавачи носе са различитим изазовима које постављају различите врсте структура података:

![решавачи](../../../../translated_images/sr/solvers.5fc648618529e627.webp)

## Вежба — подела података

За први покушај обуке можемо да се усредсредимо на логистичку регресију, пошто сте о њој недавно учили у претходној лекцији.
Поделите податке на скупове за обуку и тестирање тако што ћете позвати `train_test_split()`, уз очување пропорција класа помоћу `stratify`. Затим примените SMOTE само на податке за обуку:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Никада немојте поново узорковати тестни скуп: он треба да садржи само оригиналне рецепте са њиховом природном расподелом класа. Примена SMOTE-а пре поделе доводи до цурења информација између скупова за обуку и тестирање и може да увећа оцене евалуације.

## Вежба — примена логистичке регресије

Пошто користите случај са више класа, треба да изаберете коју _шему_ ћете користити и који _решавач_ ћете поставити. Умотајте LogisticRegression у OneVsRestClassifier и користите решавач **liblinear** за обуку.

1. Направите логистичку регресију један-против-осталих са решавачем подешеним на `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Испробајте други решавач, на пример `lbfgs`, који је често подразумевана вредност

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Можете да видите овај модел на делу тако што ћете тестирати један ред података (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Резултат се исписује:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Пробајте други број реда и проверите резултате

1. Ако желите да сазнате више, можете да проверите тачност овог предвиђања:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Резултат се исписује — корејска кухиња је најбоља претпоставка модела, са великом вероватноћом:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Прикажите детаљније информације исписивањем извештаја о класификацији, као што сте радили у лекцијама о регресији:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | прецизност | одзив | f1-оцена | број примера |
    | ------------ | --------- | ------ | -------- | ------- |
    | кинеска      | 0.72      | 0.71   | 0.72     | 133     |
    | индијска       | 0.92      | 0.95   | 0.94     | 179     |
    | јапанска     | 0.62      | 0.68   | 0.65     | 96      |
    | корејска       | 0.85      | 0.77   | 0.81     | 240     |
    | тајландска         | 0.70      | 0.77   | 0.73     | 87      |
    | тачност     |           |        | 0.79     | 735     |
    | макро просек    | 0.76      | 0.78   | 0.77     | 735     |
    | пондерисани просек | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Изазов

У овој лекцији сте искористили очишћене податке да направите модел машинског учења који може да предвиди националну кухињу на основу скупа састојака. Одвојите мало времена да прочитате о многим опцијама које Scikit-learn нуди за класификацију података. Детаљније проучите концепт „solver“ да бисте разумели шта се дешава у позадини.

## [Квиз после лекције](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Понављање и самостално учење

Сазнајте нешто више о математици која стоји иза логистичке регресије у [овој лекцији](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Задатак 

[Проучите решаваче](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->