# Virtuvės klasifikatoriai 1

Šioje pamokoje naudosite duomenų rinkinį, išsaugotą ankstesnėje pamokoje. Jame pateikti švarūs, nesubalansuoti duomenys apie virtuves.

Šį duomenų rinkinį naudosite su įvairiais klasifikatoriais, kad _pagal ingredientų grupę nuspėtumėte konkrečios šalies virtuvę_. Tai darydami daugiau sužinosite apie kai kuriuos būdus, kaip algoritmus galima pritaikyti klasifikavimo užduotims.

## [Testas prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Pasiruošimas

Jei atlikote [1 pamoką](../1-Introduction/README.md), įsitikinkite, kad _išvalytas_cuisines.csv_ failas yra šių keturių pamokų šakniniame `/data` aplanke.

## Pratimas – nuspėkite šalies virtuvę

1. Dirbdami šios pamokos _notebook.ipynb_ aplanke, importuokite tą failą kartu su Pandas biblioteka:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Duomenys atrodo taip:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Dabar importuokite dar kelias bibliotekas:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Padalykite X ir y reikšmes į du duomenų rėmelius, skirtus mokymui. `cuisine` gali būti žymų duomenų rėmelis:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Jis atrodys taip:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Pašalinkite `Unnamed: 0` stulpelį ir `cuisine` stulpelį, iškviesdami `drop()`. Likusius duomenis išsaugokite kaip mokymui skirtas ypatybes:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Jūsų ypatybės atrodo taip:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Dabar galite mokyti savo modelį!

## Klasifikatoriaus pasirinkimas

Dabar, kai jūsų duomenys švarūs ir paruošti mokymui, turite nuspręsti, kurį algoritmą naudoti. 

Scikit-learn klasifikavimą priskiria prižiūrimajam mokymuisi. Šioje kategorijoje rasite daug klasifikavimo būdų. [Įvairovė](https://scikit-learn.org/stable/supervised_learning.html) iš pirmo žvilgsnio gali gluminti. Visi toliau išvardyti metodai apima klasifikavimo būdus:

- Tiesiniai modeliai
- Atraminio vektoriaus mašinos
- Stochastinis gradiento nusileidimas
- Artimiausi kaimynai
- Gauso procesai
- Sprendimų medžiai
- Ansamblio metodai (Balsavimo klasifikatorius)
- Daugiaklasės ir kelių išvesčių algoritmai (daugiaklasis ir daugiažymenis klasifikavimas, daugiaklasis kelių išvesčių klasifikavimas)

> Taip pat galite naudoti [neuroninius tinklus duomenims klasifikuoti](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), tačiau tai nepatenka į šios pamokos temą.

### Kurį klasifikatorių pasirinkti?

Taigi, kurį klasifikatorių pasirinkti? Dažnai verta išbandyti kelis ir pažiūrėti, kuris duoda gerą rezultatą. Scikit-learn pateikia [palyginimą greta](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) sugeneruotame duomenų rinkinyje, kuriame lyginami KNeighbors, dviejų tipų SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB ir QuadraticDiscrinationAnalysis, o rezultatai pateikiami grafiškai: 

![klasifikatorių palyginimas](../../../../translated_images/lt/comparison.edfab56193a85e7f.webp)
> Grafikai sugeneruoti pagal Scikit-learn dokumentaciją

> AutoML šią problemą išsprendžia patogiai: debesyje atlieka šiuos palyginimus ir leidžia pasirinkti jūsų duomenims tinkamiausią algoritmą. Išbandykite [čia](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Geresnis būdas

Tačiau už spėliojimą geriau vadovautis šiame atsisiunčiamame leidinyje pateiktomis rekomendacijomis: [ML atmintinė](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Joje matyti, kad mūsų daugiaklasei problemai galime rinktis iš kelių variantų:

![daugiaklasių problemų atmintinė](../../../../translated_images/lt/cheatsheet.07a475ea444d2223.webp)
> „Microsoft“ algoritmų atmintinės skyrius, kuriame išsamiai aprašytos daugiaklasio klasifikavimo galimybės

✅ Atsisiųskite šią atmintinę, atsispausdinkite ir pasikabinkite ant sienos!

### Priežasčių analizė

Pažiūrėkime, ar galime, atsižvelgdami į turimus apribojimus, nuosekliai įvertinti skirtingus būdus:

- **Neuroniniai tinklai yra pernelyg sudėtingi**. Atsižvelgiant į tai, kad mūsų duomenų rinkinys švarus, bet nedidelis, o mokymą vykdome vietoje per bloknotus, neuroniniai tinklai šiai užduočiai yra pernelyg sudėtingi.
- **Dvejetainiam klasifikatoriui reikia daugiaklasės strategijos**. Galime taikyti strategiją „vienas prieš likusias“ ir kiekvienai virtuvei apmokyti dvejetainį klasifikatorių, lyginant ją su visomis kitomis.
- **Galėtų tikti sprendimų medis arba logistinė regresija**. Galėtų tikti sprendimų medis arba logistinė regresija, skirta daugiaklasiams duomenims. 
- **Daugiaklasiai sustiprinti sprendimų medžiai sprendžia kitą problemą**. Daugiaklasis sustiprintas sprendimų medis labiausiai tinka neparametrinėms užduotims, pavyzdžiui, reitingams sudaryti, todėl mums jis netinka.

### Scikit-learn naudojimas 

Duomenims analizuoti naudosime Scikit-learn. Tačiau Scikit-learn yra daug būdų taikyti logistinę regresiją. Peržiūrėkite [perduodamus parametrus](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Turime pasirinkti daugiaklasę strategiją ir `solver` kai prašome Scikit-learn atlikti logistinę regresiją. Sprendiklis nustato, kuris algoritmas naudojamas modeliui pritaikyti. Parametras `multi_class` Scikit-learn 1.5 versijoje buvo paskelbtas nebenaudojamu ir vėliau pašalintas, todėl naudojame `OneVsRestClassifier` norėdami aiškiai pasirinkti strategiją „vienas prieš likusias“.

Dokumentacijoje nurodoma, kad daugiaklasės klasifikacijos atveju mokymo algoritmas:

- **taiko strategiją „vienas prieš likusias“ (OvR) schemą** kai `LogisticRegression` apgaubiamas [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Taip kiekvienai klasei apmokomas atskiras dvejetainis klasifikatorius, todėl galime naudoti `liblinear` sprendiklį, kuris palaiko tik dvejetainį klasifikavimą.
- **taiko daugianarės kryžminės entropijos nuostolių funkciją** kai `LogisticRegression` naudojamas tiesiogiai su daugiaklasį klasifikavimą palaikančiu sprendikliu, pavyzdžiui, `lbfgs`, `sag`, `saga`arba `newton-cg`.

> 🎓 „schema“ čia gali būti „ovr“ („vienas prieš likusias“) arba „multinomial“. Kadangi logistinė regresija iš tiesų skirta dvejetainiam klasifikavimui, šios schemos leidžia jai geriau apdoroti daugiaklasio klasifikavimo užduotis. [šaltinis](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Sprendiklis“ apibrėžiamas kaip „optimizavimo uždavinyje naudojamas algoritmas“. [šaltinis](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn pateikia šią lentelę, kurioje paaiškinama, kaip sprendikliai sprendžia skirtingų duomenų struktūrų keliamus iššūkius:

![sprendikliai](../../../../translated_images/lt/solvers.5fc648618529e627.webp)

## Pratimas – padalykite duomenis

Pirmajam mokymo bandymui galime pasirinkti logistinę regresiją, nes apie ją neseniai mokėtės ankstesnėje pamokoje.
Padalykite duomenis į mokymo ir testavimo grupes iškviesdami `train_test_split()`, išsaugodami klasių proporcijas naudodami `stratify`. Tada SMOTE taikykite tik mokymo duomenims:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Niekada neperimkite testavimo rinkinio: jame turi būti tik originalūs receptai, išlaikantys natūralų klasių pasiskirstymą. Taikant SMOTE prieš padalijimą, informacija nuteka tarp mokymo ir testavimo rinkinių, todėl vertinimo balai gali būti dirbtinai padidinti.

## Pratimas – taikykite logistinę regresiją

Kadangi sprendžiate daugiaklasę užduotį, turite pasirinkti, kurią _schemą_ naudoti ir kurį _sprendiklį_ nustatyti. Apgaubkite LogisticRegression klasę su OneVsRestClassifier ir naudokite **liblinear** sprendiklį mokymui.

1. Sukurkite „vienas prieš likusias“ logistinę regresiją ir nustatykite sprendiklį į `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Išbandykite kitą sprendiklį, pavyzdžiui, `lbfgs`, kuris dažnai nustatomas kaip numatytasis

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Galite pamatyti šį modelį veikiant, išbandę vieną duomenų eilutę (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Rezultatas išvedamas:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Išbandykite kitą eilutės numerį ir patikrinkite rezultatus

1. Panagrinėję išsamiau, galite patikrinti šios prognozės tikslumą:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Rezultatas išvedamas – geriausias modelio spėjimas yra korėjietiška virtuvė, ir tikimybė gana didelė:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Daugiau informacijos gausite išvedę klasifikavimo ataskaitą, kaip tai darėte regresijos pamokose:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precizija | išsamumas | F1 įvertis | palaikymas |
    | ------------ | --------- | ------ | -------- | ------- |
    | kinų      | 0.72      | 0.71   | 0.72     | 133     |
    | indų       | 0.92      | 0.95   | 0.94     | 179     |
    | japonų     | 0.62      | 0.68   | 0.65     | 96      |
    | korėjiečių       | 0.85      | 0.77   | 0.81     | 240     |
    | tajų         | 0.70      | 0.77   | 0.73     | 87      |
    | tikslumas     |           |        | 0.79     | 735     |
    | makrovidurkis    | 0.76      | 0.78   | 0.77     | 735     |
    | svertinis vidurkis | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Iššūkis

Šioje pamokoje išvalytus duomenis panaudojote mašininio mokymosi modeliui sukurti. Jis gali nuspėti nacionalinę virtuvę pagal ingredientų rinkinį. Skirkite laiko susipažinti su daugybe „Scikit-learn“ siūlomų duomenų klasifikavimo parinkčių. Išsamiau panagrinėkite sąvoką „solver“ ir sužinokite, kas vyksta užkulisiuose.

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Apžvalga ir savarankiškas mokymasis

Šiek tiek daugiau sužinokite apie logistinę regresiją pagrindžiančią matematiką [šioje pamokoje](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Užduotis 

[Išnagrinėkite sprendiklius](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->