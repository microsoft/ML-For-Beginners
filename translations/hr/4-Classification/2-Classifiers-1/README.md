# Klasifikatori kuhinja 1

U ovoj ćete lekciji upotrijebiti skup podataka koji ste spremili u prethodnoj lekciji, a koji sadrži čiste, neuravnotežene podatke o kuhinjama.

Upotrijebit ćete ovaj skup podataka s različitim klasifikatorima kako biste _predvidjeli nacionalnu kuhinju na temelju skupine sastojaka_. Pritom ćete saznati više o nekim načinima na koje se algoritmi mogu iskoristiti za zadatke klasifikacije.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Priprema

Ako ste dovršili [Lekciju 1](../1-Introduction/README.md), provjerite postoji li datoteka _očišćena_cuisines.csv_ u korijenskoj `/data` mapi za ove četiri lekcije.

## Vježba – predviđanje nacionalne kuhinje

1. U mapi _notebook.ipynb_ ove lekcije uvezite tu datoteku i biblioteku Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Podaci izgledaju ovako:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Sada uvezite još nekoliko biblioteka:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Podijelite koordinate X i y u dva podatkovna okvira za treniranje. `cuisine` može biti podatkovni okvir s oznakama:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Izgledat će ovako:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Uklonite taj `Unnamed: 0` stupac i `cuisine` stupac, nazvavši ga `drop()`. Ostatak podataka spremite kao značajke za treniranje:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Značajke izgledaju ovako:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Sada ste spremni istrenirati model!

## Odabir klasifikatora

Sada kada su vaši podaci čisti i spremni za treniranje, trebate odlučiti koji algoritam upotrijebiti. 

Scikit-learn svrstava klasifikaciju u nadzirano učenje, a u toj kategoriji možete pronaći mnoge načine klasifikacije. [Raznolikost](https://scikit-learn.org/stable/supervised_learning.html) na prvi pogled može djelovati prilično zbunjujuće. Sve sljedeće metode uključuju tehnike klasifikacije:

- Linearni modeli
- Metode potpornih vektora
- Stohastički gradijentni spust
- Metode najbližih susjeda
- Gaussovi procesi
- Stabla odlučivanja
- Metode ansambla (klasifikator glasovanja)
- Višeklasni algoritmi i algoritmi s više izlaza (višeklasna klasifikacija i klasifikacija s više oznaka, višeklasna klasifikacija s više izlaza)

> Za klasifikaciju podataka možete upotrijebiti i [neuronske mreže](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), no to nadilazi opseg ove lekcije.

### Koji klasifikator odabrati?

Dakle, koji biste klasifikator trebali odabrati? Često je dobar način provjere pokrenuti nekoliko njih i potražiti dobar rezultat. Scikit-learn nudi [usporedbu usporedno](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na generiranom skupu podataka, u kojoj se uspoređuju KNeighbors, SVC na dva načina, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB i QuadraticDiscrinationAnalysis, a rezultati su prikazani vizualno: 

![usporedba klasifikatora](../../../../translated_images/hr/comparison.edfab56193a85e7f.webp)
> Grafikoni generirani u dokumentaciji Scikit-learna

> AutoML uredno rješava taj problem tako što pokreće te usporedbe u oblaku, pa možete odabrati najbolji algoritam za svoje podatke. Isprobajte ga [ovdje](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Bolji pristup

Međutim, umjesto nasumičnog pogađanja, bolje je slijediti smjernice u ovom dokumentu za preuzimanje [sažetak ML-a](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Ovdje vidimo da za naš višeklasni problem imamo nekoliko mogućnosti:

![sažetak za višeklasne probleme](../../../../translated_images/hr/cheatsheet.07a475ea444d2223.webp)
> Odjeljak Microsoftova sažetka algoritama koji prikazuje mogućnosti višeklasne klasifikacije

✅ Preuzmite ovaj sažetak, ispišite ga i objesite na zid!

### Obrazloženje

Pokušajmo razmotriti različite pristupe s obzirom na ograničenja koja imamo:

- **Neuronske mreže prezahtjevne su**. S obzirom na to da je naš skup podataka čist, ali malen, te da treniranje lokalno provodimo u bilježnicama, neuronske su mreže prezahtjevne za ovaj zadatak.
- **Za dvoklasni klasifikator potrebna je višeklasna strategija**. Možemo upotrijebiti strategiju jedan naspram svih kako bismo istrenirali binarni klasifikator za svaku kuhinju u odnosu na sve ostale.
- **Stablo odlučivanja ili logistička regresija mogli bi poslužiti**. Moglo bi poslužiti stablo odlučivanja ili logistička regresija za višeklasne podatke. 
- **Višeklasna stabla odlučivanja s pojačanjem rješavaju drukčiji problem**. Višeklasno stablo odlučivanja s pojačanjem najprikladnije je za neparametarske zadatke, primjerice zadatke osmišljene za izradu rangiranja, pa nam nije korisno.

### Upotreba Scikit-learna 

Za analizu podataka upotrijebit ćemo Scikit-learn. Međutim, logističku regresiju u Scikit-learnu možete upotrijebiti na mnogo načina. Pogledajte [parametre koje treba proslijediti](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Moramo odabrati višeklasnu strategiju i `solver` kada zatražimo od Scikit-learna da provede logističku regresiju. Rješavač određuje koji se algoritam upotrebljava za prilagodbu modela. Parametar `multi_class` zastarjelim je proglašen u Scikit-learnu 1.5 i od tada je uklonjen, pa upotrebljavamo `OneVsRestClassifier` kako bismo izričito odabrali strategiju jedan naspram svih.

Prema dokumentaciji, u višeklasnom slučaju algoritam treniranja:

- **Upotrebljava shemu jedan naspram svih (OvR) kada je** obavijen omotačem `LogisticRegression` Ovo trenira jedan binarni klasifikator po klasi i omogućuje nam upotrebu [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)rješavača, koji podržava samo binarnu klasifikaciju. `liblinear` Upotrebljava gubitak multinomijalne unakrsne entropije
- **kada se** izravno upotrebljava s rješavačem koji podržava višeklasnu klasifikaciju, kao što su `LogisticRegression` , ili `lbfgs`, `sag`, `saga`🎓 Ovdje shema može biti „ovr” `newton-cg`.

> jedan naspram svih (ili „multinomial”. Budući da je logistička regresija zapravo osmišljena za podršku binarnoj klasifikaciji, te joj sheme omogućuju bolju obradu višeklasnih zadataka klasifikacije.) izvor [🎓 „Rješavač” se definira kao „algoritam koji se upotrebljava u optimizacijskom problemu”.](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> izvor [Scikit-learn nudi ovu tablicu koja objašnjava kako rješavači obrađuju različite izazove koje predstavljaju različite vrste struktura podataka:](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

rješavači

![Vježba – podjela podataka](../../../../translated_images/hr/solvers.5fc648618529e627.webp)

## Za prvi pokušaj treniranja možemo se usredotočiti na logističku regresiju jer ste je nedavno upoznali u prethodnoj lekciji.

Podijelite podatke na skupove za treniranje i testiranje pozivom funkcije
, uz očuvanje udjela klasa pomoću `train_test_split()`. Zatim primijenite SMOTE samo na podatke za treniranje: `stratify`Nikada nemojte ponovno uzorkovati testni skup: on treba sadržavati samo izvorne recepte s njihovom prirodnom raspodjelom klasa. Primjena SMOTE-a prije podjele uzrokuje curenje informacija između skupova za treniranje i testiranje te može napuhati evaluacijske rezultate.

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Vježba – primjena logističke regresije

## Budući da se radi o višeklasnom slučaju, trebate odabrati koju

shemu _ćete upotrijebiti i koji ćete_ rješavač _postaviti. Omotajte LogisticRegression u OneVsRestClassifier i upotrijebite rješavač_ liblinear **za treniranje.** Izradite logističku regresiju jedan naspram svih s rješavačem postavljenim na

1. ✅ Isprobajte neki drugi rješavač, primjerice `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    , koji je često zadana vrijednost `lbfgs`, koja je često zadana vrijednost

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Ovaj model možete vidjeti na djelu tako da testirate jedan redak podataka (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Rezultat se ispisuje:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Isprobajte drugi broj retka i provjerite rezultate

1. Ako želite saznati više, možete provjeriti točnost ovog predviđanja:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Rezultat se ispisuje – korejska kuhinja najbolja je pretpostavka modela, uz visoku vjerojatnost:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Prikažite više pojedinosti ispisivanjem izvješća o klasifikaciji, kao što ste učinili u lekcijama o regresiji:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | preciznost | odziv | f1-mjera | broj uzoraka |
    | ------------ | --------- | ------ | -------- | ------- |
    | kineska      | 0.72      | 0.71   | 0.72     | 133     |
    | indijska       | 0.92      | 0.95   | 0.94     | 179     |
    | japanska     | 0.62      | 0.68   | 0.65     | 96      |
    | korejska       | 0.85      | 0.77   | 0.81     | 240     |
    | tajlandska         | 0.70      | 0.77   | 0.73     | 87      |
    | točnost     |           |        | 0.79     | 735     |
    | makro prosjek    | 0.76      | 0.78   | 0.77     | 735     |
    | ponderirani prosjek | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Izazov

U ovoj ste lekciji upotrijebili očišćene podatke za izradu modela strojnog učenja koji može predvidjeti nacionalnu kuhinju na temelju niza sastojaka. Odvojite malo vremena za pregled brojnih mogućnosti koje Scikit-learn nudi za klasifikaciju podataka. Istražite pobliže pojam „solver” kako biste razumjeli što se događa u pozadini.

## [Kviz nakon lekcije](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ponavljanje i samostalno učenje

Pobliže istražite matematiku koja stoji iza logističke regresije u [ovoj lekciji](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Zadatak 

[Proučite algoritme solvera](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->