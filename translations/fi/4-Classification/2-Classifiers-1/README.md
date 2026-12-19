# Ruokakulttuurien luokittimet 1

Tässä oppitunnissa käytät edellisellä oppitunnilla tallentamaasi aineistoa, joka sisältää runsaasti puhdasta ja tasapainottamatonta ruokakulttuureihin liittyvää dataa.

Käytät tätä aineistoa useiden erilaisten luokittimien kanssa _ennustamaan tietyn maan keittiön ainesosaryhmän perusteella_. Samalla opit lisää tavoista, joilla algoritmeja voidaan hyödyntää luokittelutehtävissä.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Valmistautuminen

Jos suoritit [Oppitunnin 1](../1-Introduction/README.md), varmista, että _siivottu_cuisines.csv_ tiedosto sijaitsee `/data` näiden neljän oppitunnin juurikansiossa.

## Harjoitus – ennusta maan keittiö

1. Työskentele tämän oppitunnin _notebook.ipynb_ kansiossa ja tuo tämä tiedosto sekä Pandas-kirjasto:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Data näyttää tältä:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Tuo seuraavaksi vielä muutama kirjasto:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Jaa X- ja y-koordinaatit kahteen DataFrameen koulutusta varten. `cuisine` voi olla luokkien DataFrame:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    Se näyttää tältä:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Poista `Unnamed: 0` sarake ja `cuisine` sarake ja nimeä `drop()`. Tallenna loput tiedoista koulutettaviksi piirteiksi:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Piirteesi näyttävät tältä:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nyt olet valmis kouluttamaan mallisi!

## Luokittimen valitseminen

Nyt kun tietosi ovat puhtaita ja valmiita koulutukseen, sinun on päätettävä, mitä algoritmia käytät. 

Scikit-learn sijoittaa luokittelun ohjattuun oppimiseen, ja tässä kategoriassa on monia tapoja luokitella. [Valikoima](https://scikit-learn.org/stable/supervised_learning.html) voi ensi silmäyksellä tuntua varsin hämmentävältä. Kaikki seuraavat menetelmät sisältävät luokittelutekniikoita:

- Lineaariset mallit
- Tukivektorikoneet
- Stokastinen gradienttilaskeutuminen
- Lähimmät naapurit
- Gaussiset prosessit
- Päätöspuut
- Ensemble-menetelmät (Äänestysluokitin)
- Moniluokkaiset ja moniulostuloiset algoritmit (moniluokkainen ja monilaputettu luokittelu, moniluokkainen moniulostuloluokittelu)

> Voit käyttää myös [neuroverkkoja datan luokitteluun](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), mutta se ei kuulu tämän oppitunnin aihepiiriin.

### Mikä luokitin kannattaa valita?

Minkä luokittimen siis valitsisit? Usein kannattaa kokeilla useita ja etsiä hyvää tulosta. Scikit-learn tarjoaa [rinnakkaisvertailun](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) luodulla aineistolla. Siinä vertaillaan KNeighbors-, SVC-luokittimia kahdella tavalla, GaussianProcessClassifier-, DecisionTreeClassifier-, RandomForestClassifier-, MLPClassifier-, AdaBoostClassifier- ja GaussianNB-luokittimia sekä QuadraticDiscrinationAnalysis-menetelmää, ja tulokset esitetään visuaalisesti: 

![luokittimien vertailu](../../../../translated_images/fi/comparison.edfab56193a85e7f.webp)
> Scikit-learnin dokumentaatiosta luotuja kaavioita

> AutoML ratkaisee tämän ongelman kätevästi suorittamalla vertailut pilvessä, jolloin voit valita aineistollesi parhaiten sopivan algoritmin. Kokeile [tätä](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Parempi lähestymistapa

Sen sijaan, että arvailisit summittaisesti, kannattaa seurata ladattavan [koneoppimisen muistilistan](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ohjeita. Näemme siitä, että moniluokkaiseen ongelmaamme on muutamia vaihtoehtoja:

![muistilista moniluokkaisiin ongelmiin](../../../../translated_images/fi/cheatsheet.07a475ea444d2223.webp)
> Ote Microsoftin algoritmien muistilistasta, jossa käsitellään moniluokkaisen luokittelun vaihtoehtoja

✅ Lataa tämä muistilista, tulosta se ja ripusta seinällesi!

### Päättely

Katsotaan, voimmeko päätellä, mitkä lähestymistavat sopivat asettamiimme rajoituksiin:

- **Neuroverkot ovat liian raskaita**. Aineistomme on puhdas mutta pieni, ja koulutamme mallia paikallisesti muistikirjoissa, joten neuroverkot ovat tähän tehtävään liian raskaita.
- **Kaksiluokkainen luokitin tarvitsee moniluokkaisen strategian**. Voimme käyttää one-vs-rest-menetelmää ja kouluttaa jokaiselle keittiölle binääriluokittimen, joka erottaa sen kaikista muista.
- **Päätöspuu tai logistinen regressio voisi toimia**. Päätöspuu voisi toimia, samoin logistinen regressio moniluokkaiselle datalle. 
- **Moniluokkaiset tehostetut päätöspuut ratkaisevat eri ongelman**. Moniluokkainen tehostettu päätöspuu soveltuu parhaiten epäparametrisiin tehtäviin, kuten järjestyksien muodostamiseen suunniteltuihin tehtäviin, joten siitä ei ole meille hyötyä.

### Scikit-learnin käyttäminen 

Käytämme Scikit-learnia aineistomme analysointiin. Logistista regressiota voi kuitenkin käyttää Scikit-learnissa monin eri tavoin. Tutustu [annettaviin parametreihin](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Meidän on valittava moniluokkainen strategia ja `solver` kun pyydämme Scikit-learnia suorittamaan logistisen regression. Parametri `multi_class` poistettiin käytöstä Scikit-learnin versiossa 1.5 ja on sittemmin poistettu, joten käytämme asetusta `OneVsRestClassifier` one-vs-rest-strategian valitsemiseen eksplisiittisesti.

Dokumentaation mukaan koulutusalgoritmi toimii moniluokkaisessa tapauksessa näin:

- **Käyttää one-vs-rest- (OvR) menetelmää** kun `LogisticRegression` kääritään luokkaan [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Näin koulutetaan yksi binääriluokitin luokkaa kohden, ja voimme käyttää `liblinear` ratkaisinta, joka tukee vain binääriluokittelua.
- **Käyttää multinomiaalista ristientropiahäviötä** kun `LogisticRegression` käytetään suoraan moniluokkaista luokittelua tukevan ratkaisimen kanssa, kuten `lbfgs`, `sag`, `saga`tai `newton-cg`.

> 🎓 Tässä mainittu menetelmä voi olla joko 'ovr' (one-vs-rest) tai 'multinomial'. Koska logistinen regressio on alun perin suunniteltu binääriluokitteluun, näiden menetelmien avulla se pystyy käsittelemään paremmin moniluokkaisia luokittelutehtäviä. [lähde](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 Ratkaisin määritellään optimointiongelmassa käytettäväksi algoritmiksi. [lähde](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn tarjoaa tämän taulukon, joka selittää, miten ratkaisimet käsittelevät erityyppisten tietorakenteiden asettamia haasteita:

![ratkaisimet](../../../../translated_images/fi/solvers.5fc648618529e627.webp)

## Harjoitus – jaa data

Voimme keskittyä ensimmäisessä koulutuskokeilussamme logistiseen regressioon, sillä opit siitä hiljattain edellisessä oppitunnissa.
Jaa aineistosi koulutus- ja testiryhmiin kutsumalla `train_test_split()`, säilyttäen luokkien osuudet käyttämällä `stratify`. Käytä sitten SMOTEa vain koulutusdatassa:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Älä koskaan tasapainota testijoukkoa uudelleen: sen tulee sisältää vain alkuperäisiä reseptejä niiden luonnollisessa luokkajakaumassa. SMOTEn käyttäminen ennen jakoa vuotaa tietoa koulutus- ja testijoukkojen välillä ja voi kasvattaa arviointituloksia keinotekoisesti.

## Harjoitus – käytä logistista regressiota

Koska kyseessä on moniluokkainen tapaus, sinun on valittava, mitä _menetelmää_ käytät ja minkä _ratkaisimen_ asetat. Kääri LogisticRegression OneVsRestClassifier-luokkaan ja käytä **liblinear** ratkaisinta koulutukseen.

1. Luo one-vs-rest-logistinen regressiomalli ja aseta ratkaisimeksi `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Kokeile toista ratkaisinta, kuten `lbfgs`, joka on usein oletusarvo.

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Näet mallin toiminnassa testaamalla yhden datarivin (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Tulos tulostetaan:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Kokeile toista rivinumeroa ja tarkista tulokset

1. Voit perehtyä tarkemmin tarkistamalla tämän ennusteen tarkkuuden:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Tulos tulostetaan – korean keittiö on mallin paras arvaus, ja todennäköisyys on suuri:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Saat lisätietoja tulostamalla luokitteluraportin, kuten teit regressio-opinnoissa:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | täsmällisyys | saanti | F1-pistemäärä | havaintojen määrä |
    | ------------ | --------- | ------ | -------- | ------- |
    | kiinalainen      | 0.72      | 0.71   | 0.72     | 133     |
    | intialainen       | 0.92      | 0.95   | 0.94     | 179     |
    | japanilainen     | 0.62      | 0.68   | 0.65     | 96      |
    | korealainen       | 0.85      | 0.77   | 0.81     | 240     |
    | thaimaalainen         | 0.70      | 0.77   | 0.73     | 87      |
    | tarkkuus     |           |        | 0.79     | 735     |
    | makrokeskiarvo    | 0.76      | 0.78   | 0.77     | 735     |
    | painotettu keskiarvo | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Haaste

Tässä oppitunnissa käytit siivottua dataasi koneoppimismallin rakentamiseen. Malli pystyy ennustamaan kansallisen keittiön ainesosien perusteella. Tutustu rauhassa Scikit-learnin tarjoamiin moniin vaihtoehtoihin datan luokitteluun. Perehdy tarkemmin ”ratkaisijan” käsitteeseen, jotta ymmärrät, mitä konepellin alla tapahtuu.

## [Oppitunnin jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Kertaus ja itsenäinen opiskelu

Tutustu hieman tarkemmin logistisen regression taustalla olevaan matematiikkaan [tässä oppitunnissa](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Tehtävä 

[Tutustu ratkaisijoihin](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->