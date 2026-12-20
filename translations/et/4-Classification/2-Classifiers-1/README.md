# Rahvusköökide klassifitseerimine 1

Selles õppetunnis kasutad eelmises õppetunnis salvestatud andmestikku, mis sisaldab puhastamata ja tasakaalustamata andmeid köökide kohta.

Kasutad seda andmestikku mitmesuguste klassifitseerijatega, et _ennustada koostisosade rühma põhjal, millise riigi köögiga on tegu_. Seda tehes õpid veel mõnda viisi, kuidas algoritme klassifitseerimisülesannete lahendamiseks kasutada.

## [Loengueelne test](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Ettevalmistus

Kui oled lõpetanud [1. õppetunni](../1-Introduction/README.md), veendu, et _puhastatud_cuisines.csv_ fail asuks nende nelja õppetunni `/data` juurkaustas.

## Harjutus – ennusta rahvuskööki

1. Töötades selle õppetunni _notebook.ipynb_ kaustas, impordi see fail koos Pandase teegiga:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Andmed näevad välja järgmised:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Nüüd impordi veel mõned teegid:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Jaga X- ja y-koordinaadid treenimiseks kaheks andmeraamistikuks. `cuisine` võib olla siltide andmeraamistik:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    See näeb välja järgmine:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Eemalda see `Unnamed: 0` veerg ja `cuisine` veerg, nimetades `drop()`. Salvesta ülejäänud andmed treenitavateks tunnusteks:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Sinu tunnused näevad välja järgmised:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Nüüd oled valmis mudelit treenima!

## Klassifitseerija valimine

Nüüd, kui andmed on puhtad ja treenimiseks valmis, pead otsustama, millist algoritmi selle ülesande jaoks kasutada. 

Scikit-learn liigitab klassifitseerimise juhendatud õppe alla ning selles kategoorias leiad palju võimalusi klassifitseerimiseks. [Valik](https://scikit-learn.org/stable/supervised_learning.html) võib esmapilgul olla üsna segadusttekitav. Kõik järgnevad meetodid hõlmavad klassifitseerimistehnikaid:

- Lineaarsed mudelid
- Tugivektormasinad
- Stohhastiline gradiendilangus
- Lähimad naabrid
- Gaussi protsessid
- Otsustuspuud
- Ansamblimeetodid (hääletav klassifitseerija)
- Mitmeklassilised ja mitme väljundiga algoritmid (mitmeklassiline ja mitmesildiline klassifitseerimine, mitmeklassiline mitme väljundiga klassifitseerimine)

> Andmete klassifitseerimiseks saab kasutada ka [närvivõrke](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), kuid see jääb selle õppetunni käsitlusalast välja.

### Milline klassifitseerija valida?

Millise klassifitseerija peaksid siis valima? Sageli saab seda proovida, käivitades mitu klassifitseerijat ja otsides head tulemust. Scikit-learn pakub loodud andmestiku põhjal [kõrvutavat võrdlust](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) , kus võrreldakse KNeighborsi, SVC-d kahel viisil, GaussianProcessClassifierit, DecisionTreeClassifierit, RandomForestClassifierit, MLPClassifierit, AdaBoostClassifierit, GaussianNB-d ja QuadraticDiscrinationAnalysist ning kuvatakse tulemused visualiseeritult: 

![klassifitseerijate võrdlus](../../../../translated_images/et/comparison.edfab56193a85e7f.webp)
> Scikit-learni dokumentatsiooni põhjal koostatud graafikud

> AutoML lahendab selle probleemi elegantselt, tehes need võrdlused pilves ja võimaldades sul valida oma andmete jaoks parima algoritmi. Proovi seda [siin](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### Parem lähenemine

Pimesi oletamisest parem on aga järgida allalaaditava [masinõppe spikri](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)juhiseid. Nii saame teada, et meie mitmeklassilise probleemi lahendamiseks on mitu võimalust:

![mitmeklassiliste probleemide spikker](../../../../translated_images/et/cheatsheet.07a475ea444d2223.webp)
> Microsofti algoritmispikri osa, kus kirjeldatakse mitmeklassilise klassifitseerimise võimalusi

✅ Laadi see spikker alla, prindi välja ja riputa seinale!

### Arutluskäik

Vaatame, kas suudame olemasolevaid piiranguid arvesse võttes eri lähenemised läbi mõelda:

- **Närvivõrgud on liiga ressursimahukad**. Arvestades meie puhast, kuid väikest andmestikku ning asjaolu, et treenime kohapeal märkmikufailide abil, on närvivõrgud selle ülesande jaoks liiga ressursimahukad.
- **Kahe klassiga klassifitseerija vajab mitmeklassilist strateegiat**. Saame kasutada üks-ülejäänud-vastu-meetodit, et treenida iga köögi jaoks binaarklassifitseerija, mis eristab seda kõigist ülejäänutest.
- **Otsustuspuu või logistiline regressioon võib sobida**. Sobida võib otsustuspuu või mitmeklassiliste andmete korral logistiline regressioon. 
- **Mitmeklassilised võimendatud otsustuspuud lahendavad teistsugust probleemi**. Mitmeklassiline võimendatud otsustuspuu sobib kõige paremini mitteparameetriliste ülesannete jaoks, näiteks järjestuste koostamiseks mõeldud ülesannete jaoks, mistõttu pole sellest meile kasu.

### Scikit-learni kasutamine 

Kasutame oma andmete analüüsimiseks Scikit-learni. Scikit-learnis saab logistilist regressiooni kasutada aga mitmel moel. Vaata [edasiantavaid parameetreid](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

Peame valima mitmeklassilise strateegia ja ühe `solver` , kui palume Scikit-learnil teha logistilist regressiooni. Lahendaja määrab, millist algoritmi mudeli sobitamiseks kasutatakse. Parameeter `multi_class` aegus Scikit-learn 1.5 versioonis ja on sellest ajast alates eemaldatud, seega kasutame `OneVsRestClassifier` üks-ülejäänud-vastu-strateegia selgesõnaliseks valimiseks.

Dokumentatsiooni järgi kasutab treeningalgoritm mitmeklassilisel juhul järgmist:

- **Kasutab üks-ülejäänud-vastu (OvR-) skeemi** siis, `LogisticRegression` kui see on pakitud objekti [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html)sisse. Nii treenitakse iga klassi jaoks üks binaarklassifitseerija ning saame kasutada `liblinear` lahendajat, mis toetab ainult binaarklassifitseerimist.
- **Kasutab multinomiaalset ristentroopia kadu** siis, `LogisticRegression` kui seda kasutatakse otse lahendajaga, mis toetab mitmeklassilist klassifitseerimist, näiteks `lbfgs`, `sag`, `saga`või `newton-cg`.

> 🎓 Siinne „skeem“ võib olla kas „ovr“ (üks-ülejäänud-vastu) või „multinomial“. Kuna logistiline regressioon on tegelikult mõeldud binaarklassifitseerimise toetamiseks, aitavad need skeemid sel mitmeklassiliste klassifitseerimisülesannetega paremini toime tulla. [allikas](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 „Lahendaja“ on määratletud kui „optimeerimisülesandes kasutatav algoritm“. [allikas](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn pakub seda tabelit, et selgitada, kuidas lahendajad käsitlevad eri andmestruktuuridega kaasnevaid probleeme:

![lahendajad](../../../../translated_images/et/solvers.5fc648618529e627.webp)

## Harjutus – jaga andmed osadeks

Esimeses treeningkatses võime keskenduda logistilisele regressioonile, sest õppisid selle kohta hiljuti ühes varasemas õppetunnis.
Jaga andmed treening- ja testrühmadesse, kutsudes välja `train_test_split()`, säilitades klasside proportsioonid parameetriga `stratify`. Seejärel rakenda SMOTE-i ainult treeningandmetele:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

Ära tasakaalusta testandmestikku uuesti: see peaks sisaldama ainult algupäraseid retsepte nende loomuliku klassijaotusega. SMOTE-i rakendamine enne andmete jagamist lekitab teavet treening- ja testandmestiku vahel ning võib hindamistulemusi kunstlikult suurendada.

## Harjutus – rakenda logistilist regressiooni

Kuna kasutad mitmeklassilist lähenemist, pead valima, millist _skeemi_ kasutada ja millise _lahendaja_ määrata. Paki LogisticRegression klassi OneVsRestClassifier sisse ja kasuta treenimiseks **liblinear-** lahendajat.

1. Loo üks-ülejäänud-vastu-logistiline regressioon, mille lahendajaks on määratud `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Proovi mõnda teist lahendajat, näiteks `lbfgs`, mis on sageli vaikimisi määratud

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. Seda mudelit saad tegevuses näha, kui testid üht andmerida (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Tulemus väljastatakse:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Proovi mõnda teist rea numbrit ja vaata tulemusi

1. Süvenedes saad kontrollida selle ennustuse täpsust:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Tulemus väljastatakse – mudeli parim oletus on Korea köök, üsna suure tõenäosusega:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. Lisateabe saamiseks väljasta klassifitseerimisraport, nagu tegid regressiooni õppetundides:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | täpsus | saagis | F1-skoor | tugi |
    | ------------ | --------- | ------ | -------- | ------- |
    | hiina      | 0.72      | 0.71   | 0.72     | 133     |
    | india       | 0.92      | 0.95   | 0.94     | 179     |
    | jaapani     | 0.62      | 0.68   | 0.65     | 96      |
    | korea       | 0.85      | 0.77   | 0.81     | 240     |
    | tai         | 0.70      | 0.77   | 0.73     | 87      |
    | täpsus     |           |        | 0.79     | 735     |
    | makrokeskmine    | 0.76      | 0.78   | 0.77     | 735     |
    | kaalutud keskmine | 0.80      | 0.79   | 0.79     | 735     |

## 🚀 Väljakutse

Selles õppetunnis kasutasid puhastatud andmeid masinõppemudeli loomiseks, mis suudab koostisosade loendi põhjal ennustada rahvuskööki. Võta aega, et tutvuda paljude võimalustega, mida Scikit-learn andmete klassifitseerimiseks pakub. Uuri põhjalikumalt mõistet „lahendaja“, et mõista, mis kulisside taga toimub.

## [Loengujärgne test](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Ülevaade ja iseseisev õpe

Uuri logistilise regressiooni matemaatilist tausta veidi põhjalikumalt [selles õppetunnis](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Ülesanne 

[Tutvu lahendajatega](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->