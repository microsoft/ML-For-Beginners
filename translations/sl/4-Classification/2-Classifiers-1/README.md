# Klasifikatorji kuhinj 1

V tej lekciji boste uporabili nabor podatkov, ki ste ga shranili v prejšnji lekciji; vsebuje čiste, neuravnotežene podatke o kuhinjah.

Ta nabor podatkov boste uporabili z različnimi klasifikatorji za _napovedovanje narodne kuhinje na podlagi skupine sestavin_. Pri tem boste izvedeli več o nekaterih načinih uporabe algoritmov za klasifikacijske naloge.

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Priprava

Če ste dokončali [Lekcijo 1](../1-Introduction/README.md), se prepričajte, da datoteka _očiščena_cuisines.csv_ obstaja v korenski `/data` mapi za te štiri lekcije.

## Vaja – napovedovanje narodne kuhinje

1. V mapi _notebook.ipynb_ za to lekcijo uvozite to datoteko in knjižnico Pandas:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Podatki so videti takole:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Zdaj uvozite še nekaj knjižnic:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Razdelite koordinati X in y v dva podatkovna okvira za učenje. `cuisine` je lahko podatkovni okvir z oznakami:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Videti bo takole:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Odstranite `Unnamed: 0` stolpec in `cuisine` stolpec ter ga poimenujte `drop()`. Preostale podatke shranite kot učne značilke:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Vaše značilke so videti takole:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Zdaj ste pripravljeni na učenje modela!

## Izbira klasifikatorja

Zdaj, ko so vaši podatki čisti in pripravljeni za učenje, se morate odločiti, kateri algoritem boste uporabili. 

Scikit-learn uvršča klasifikacijo med nadzorovano učenje, v tej kategoriji pa boste našli veliko načinov klasifikacije. [Raznolikost](https://scikit-learn.org/stable/supervised_learning.html) je na prvi pogled precej osupljiva. Vse naslednje metode vključujejo tehnike klasifikacije:

- Linearni modeli
- Podporni vektorji
- Stohastični gradientni spust
- Najbližji sosedi
- Gaussovi procesi
- Odločitvena drevesa
- Ansambelske metode (klasifikator z glasovanjem)
- Večrazredni algoritmi in algoritmi z več izhodi (večrazredna klasifikacija in klasifikacija z več oznakami, večrazredna klasifikacija z več izhodi)

> Uporabite lahko tudi [nevronske mreže za klasifikacijo podatkov](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), vendar to presega obseg te lekcije.

### Kateri klasifikator izbrati?

Torej, kateri klasifikator izbrati? Pogosto je smiselno preizkusiti več klasifikatorjev in poiskati dobrega. Scikit-learn ponuja [primerjavo vzporedno](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) na ustvarjenem naboru podatkov, pri kateri primerja KNeighbors, SVC na dva načina, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB in QuadraticDiscrinationAnalysis ter prikaže vizualizirane rezultate: 

![primerjava klasifikatorjev](../../../../translated_images/sl/comparison.edfab56193a85e7f.webp)
> Grafi, ustvarjeni na podlagi dokumentacije Scikit-learn

> AutoML to težavo elegantno reši tako, da te primerjave izvede v oblaku, kar vam omogoča, da izberete najprimernejši algoritem za svoje podatke. Preizkusite ga [tukaj](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Boljši pristop

Boljši pristop od naključnega ugibanja pa je, da upoštevate zamisli na tem listu za pomoč pri ML, ki ga lahko prenesete [Plonk listek za ML](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). Tako ugotovimo, da imamo za naš večrazredni problem na voljo nekaj možnosti:

![plonk listek za večrazredne probleme](../../../../translated_images/sl/cheatsheet.07a475ea444d2223.webp)
> Razdelek Microsoftovega plonk listka z algoritmi, ki podrobno opisuje možnosti večrazredne klasifikacije

✅ Prenesite ta plonk listek, ga natisnite in obesite na steno!

### Utemeljitev

Poglejmo, ali lahko glede na omejitve razmislimo o različnih pristopih:

- **Nevronske mreže so prezahtevne**. Glede na naš čist, a majhen nabor podatkov in dejstvo, da učenje izvajamo lokalno v zvezkih, so nevronske mreže za to nalogo prezahtevne.
- **Dvorazredni klasifikator potrebuje strategijo za večrazredno klasifikacijo**. Z metodo ena-proti-ostalim lahko za vsako kuhinjo naučimo binarni klasifikator, ki jo primerja z vsemi drugimi.
- **Odločitveno drevo ali logistična regresija bi lahko delovala**. Za večrazredne podatke bi lahko delovalo odločitveno drevo ali logistična regresija. 
- **Večrazredna izboljšana odločitvena drevesa rešujejo drug problem**. Večrazredno izboljšano odločitveno drevo je najprimernejše za neparametrične naloge, na primer za naloge, namenjene ustvarjanju razvrstitev, zato nam ne koristi.

### Uporaba Scikit-learn 

Za analizo podatkov bomo uporabili Scikit-learn. Vendar je v Scikit-learn logistično regresijo mogoče uporabiti na več načinov. Oglejte si [parametre, ki jih je treba podati](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Izbrati moramo večrazredno strategijo in `solver` ko od Scikit-learn zahtevamo izvedbo logistične regresije. Reševalnik določa, kateri algoritem se uporabi za prileganje modela. Parameter `multi_class` je bil v Scikit-learn 1.5 opuščen in je bil pozneje odstranjen, zato uporabimo `OneVsRestClassifier` za izrecno izbiro strategije ena-proti-ostalim.

Glede na dokumentacijo učni algoritem v večrazrednem primeru:

- **uporabi pristop ena-proti-ostalim (OvR) ,** ko je `LogisticRegression` ovit v [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). S tem se nauči po en binarni klasifikator za vsak razred, kar nam omogoča uporabo `liblinear` reševalnika, ki podpira samo dvorazredno klasifikacijo.
- **uporabi izgubo multinomske navzkrižne entropije** ko se `LogisticRegression` uporablja neposredno z reševalnikom, ki podpira večrazredno klasifikacijo, na primer z `lbfgs`, `sag`, `saga`ali `newton-cg`.

> 🎓 »Shema« je lahko »ovr« (ena-proti-ostalim) ali »multinomial«. Ker je logistična regresija v resnici zasnovana za podporo dvorazredni klasifikaciji, ji ti shemi omogočata boljše obvladovanje večrazrednih klasifikacijskih nalog. [vir](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 »Reševalnik« je opredeljen kot »algoritem, ki se uporabi pri optimizacijskem problemu«. [vir](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn ponuja to tabelo, ki pojasnjuje, kako se reševalniki spopadajo z različnimi izzivi, ki jih predstavljajo različne vrste podatkovnih struktur:

![reševalniki](../../../../translated_images/sl/solvers.5fc648618529e627.webp)

## Vaja – razdelitev podatkov

Za prvi poskus učenja se lahko osredotočimo na logistično regresijo, saj ste se z njo seznanili v prejšnji lekciji.
Podatke razdelite na učne in testne skupine tako, da pokličete `train_test_split()`, pri čemer z `stratify`ohranite deleže razredov. Nato SMOTE uporabite samo za učne podatke:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Testnega nabora nikoli ne prevzorčite: vsebovati mora samo izvirne recepte z njihovo naravno porazdelitvijo razredov. Uporaba SMOTE pred razdelitvijo povzroči uhajanje informacij med učnim in testnim naborom ter lahko napihne rezultate vrednotenja.

## Vaja – uporaba logistične regresije

Ker uporabljate večrazredni primer, morate izbrati, katero _shemo_ boste uporabili in kateri _reševalnik_ boste nastavili. LogisticRegression ovijte v OneVsRestClassifier in za učenje uporabite reševalnik **liblinear** .

1. Ustvarite logistično regresijo ena-proti-ostalim, pri kateri je reševalnik nastavljen na `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Preizkusite drug reševalnik, na primer `lbfgs`, ki je pogosto privzeta nastavitev

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Ta model lahko preizkusite v praksi tako, da uporabite eno vrstico podatkov (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Izpiše se rezultat:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Poskusite z drugo številko vrstice in preverite rezultate

1. Če želite podrobneje preveriti, kako natančna je ta napoved:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Izpiše se rezultat – najboljša ugibana možnost je korejska kuhinja, z visoko verjetnostjo:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Več podrobnosti dobite tako, da izpišete poročilo o klasifikaciji, kot ste to storili pri lekcijah o regresiji:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | natančnost | priklic | ocena f1 | število primerov |
    | ------------ | --------- | ------ | -------- | ------- |
    | kitajska      | 0.72      | 0.71   | 0.72     | 133     |
    | indijska       | 0.92      | 0.95   | 0.94     | 179     |
    | japonska     | 0.62      | 0.68   | 0.65     | 96      |
    | korejska       | 0.85      | 0.77   | 0.81     | 240     |
    | tajska         | 0.70      | 0.77   | 0.73     | 87      |
    | točnost     |           |        | 0.79     | 735     |
    | makro povprečje    | 0.76      | 0.78   | 0.77     | 735     |
    | uteženo povprečje | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Izziv

V tej lekciji ste uporabili očiščene podatke za izdelavo modela strojnega učenja, ki lahko na podlagi nabora sestavin napove nacionalno kuhinjo. Vzemite si nekaj časa in preglejte številne možnosti, ki jih Scikit-learn ponuja za klasifikacijo podatkov. Poglobite se v koncept »solverja«, da boste razumeli, kaj se dogaja v ozadju.

## [Preverjanje znanja po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ponavljanje in samostojno učenje

Podrobneje raziščite matematiko v ozadju logistične regresije v [tej lekciji](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Naloga 

[Preučite solverje](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->