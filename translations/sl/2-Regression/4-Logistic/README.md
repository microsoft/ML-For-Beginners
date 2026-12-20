# Logistična regresija za napovedovanje kategorij

![Infografika o logistični in linearni regresiji](../../../../translated_images/sl/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ta lekcija je na voljo v R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Uvod

V tej zadnji lekciji o regresiji si bomo ogledali eno od osnovnih _klasičnih_ tehnik strojnega učenja: logistično regresijo. S to tehniko odkrivamo vzorce za napovedovanje binarnih kategorij. Je ta sladkarija čokoladna ali ne? Je ta bolezen nalezljiva ali ne? Bo ta stranka izbrala ta izdelek ali ne? 

V tej lekciji se boste naučili:

- Nove knjižnice za vizualizacijo podatkov
- Tehnik logistične regresije

✅ Poglobite svoje razumevanje dela s to vrsto regresije v tem [učnem modulu](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Predpogoji

Po delu s podatki o bučah jih že dovolj dobro poznamo, da lahko ugotovimo, da obstaja ena binarna kategorija, s katero lahko delamo: `Color`.

Zgradimo model logistične regresije, ki bo na podlagi nekaterih spremenljivk napovedal, _kakšne barve bo verjetno posamezna buča_ (oranžna 🎃 ali bela 👻).

> Zakaj v lekciji o regresiji govorimo o binarni klasifikaciji? Zgolj zaradi jezikovne priročnosti, saj je logistična regresija [v resnici metoda klasifikacije](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), čeprav temelji na linearni metodi. V naslednjem sklopu lekcij boste spoznali še druge načine klasifikacije podatkov.

## Opredelite vprašanje

Za naše potrebe bomo to izrazili binarno: »bela« ali »ni bela«. V našem naboru podatkov je tudi kategorija »črtasta«, vendar je primerov te kategorije malo, zato je ne bomo uporabili. Ko iz nabora podatkov odstranimo ničelne vrednosti, tako ali tako izgine.

> 🎃 Zanimivost: bele buče včasih imenujemo tudi »duhove buče«. Ni jih prav lahko izrezovati, zato niso tako priljubljene kot oranžne, so pa zelo prikupne! Vprašanje bi torej lahko zastavili tudi takole: »duh« ali »ni duh«. 👻

## O logistični regresiji

Logistična regresija se v nekaj pomembnih pogledih razlikuje od linearne regresije, ki ste se je naučili prej.

[![Strojno učenje za začetnike – Razumevanje logistične regresije za klasifikacijo v strojnem učenju](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Kliknite zgornjo sliko za kratek videopregled logistične regresije.

### Binarna klasifikacija

Logistična regresija nima enakih lastnosti kot linearna regresija. Prva napoveduje binarno kategorijo (»bela ali ni bela«) medtem ko lahko druga napoveduje zvezne vrednosti; na primer, koliko se bo zvišala cena buče glede na njen izvor in čas obiranja, _za koliko se bo zvišala njena cena_.

![Model klasifikacije buč](../../../../translated_images/sl/pumpkin-classifier.562771f104ad5436.webp)
> Infografika: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Druge klasifikacije

Obstajajo tudi druge vrste logistične regresije, vključno z multinomsko in ordinalno:

- **Multinomska**, ki vključuje več kot eno kategorijo – »oranžna, bela in črtasta«.
- **Ordinalna**, ki vključuje urejene kategorije. Uporabna je, če želimo izide razvrstiti logično, na primer naše buče, ki so razvrščene v končno število velikosti (mini, sm, med, lg, xl, xxl).

![Multinomska in ordinalna regresija](../../../../translated_images/sl/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Spremenljivke NE potrebujejo korelacije

Se spomnite, da je linearna regresija delovala bolje, kadar so bile spremenljivke bolj korelirane? Pri logistični regresiji je ravno obratno – spremenljivk ni treba uskladiti. To ustreza tem podatkom, ki imajo dokaj šibke korelacije.

### Potrebujete veliko čistih podatkov

Logistična regresija daje natančnejše rezultate, če uporabite več podatkov. Naš majhen nabor podatkov za to nalogo ni optimalen, zato to upoštevajte.

[![Strojno učenje za začetnike – Analiza in priprava podatkov za logistično regresijo](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Kliknite zgornjo sliko za kratek videopregled priprave podatkov za linearno regresijo

✅ Razmislite, katere vrste podatkov bi bile primerne za logistično regresijo

## Vaja – uredite podatke

Najprej nekoliko očistimo podatke: odstranimo ničelne vrednosti in izberemo samo nekaj stolpcev:

1. Dodajte naslednjo kodo:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Vedno si lahko ogledate svoj novi podatkovni okvir:

    ```python
    pumpkins.info
    ```

### Vizualizacija – kategorični graf

Do zdaj ste že naložili [začetni zvezek](./notebook.ipynb) s podatki o bučah in ga znova očistili, tako da smo ohranili nabor podatkov z nekaj spremenljivkami, vključno s `Color`. Podatkovni okvir si oglejmo v zvezku z uporabo druge knjižnice: [Seaborn](https://seaborn.pydata.org/index.html), ki temelji na Matplotlibu, ki smo ga uporabili prej. 

Seaborn ponuja nekaj priročnih načinov za vizualizacijo podatkov. Lahko na primer primerjate porazdelitve podatkov za vsak `Variety` in `Color` v kategoričnem grafu.

1. Tak graf ustvarite z uporabo funkcije `catplot` in podatkov o naših bučah `pumpkins`, pri čemer določite preslikavo barv za vsako kategorijo buč (oranžno ali belo):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Mreža vizualiziranih podatkov](../../../../translated_images/sl/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Predobdelava podatkov: kodiranje značilk in oznak
Vsi stolpci v našem naboru podatkov o bučah vsebujejo besedilne vrednosti. Delo s kategoričnimi podatki je ljudem intuitivno, strojem pa ne. Algoritmi strojnega učenja dobro delujejo s števili. Zato je kodiranje zelo pomemben korak v fazi predobdelave podatkov, saj nam omogoča pretvorbo kategoričnih podatkov v številske, ne da bi pri tem izgubili informacije. Dobro kodiranje pripomore k izdelavi dobrega modela.

Za kodiranje značilk obstajata dve glavni vrsti kodirnikov:

1. Ordinalni kodirnik: primeren je za ordinalne spremenljivke, torej kategorične spremenljivke, katerih podatki sledijo logičnemu vrstnemu redu, kot je stolpec `Item Size` v našem naboru podatkov. Ustvari preslikavo, v kateri je vsaka kategorija predstavljena s številom, ki ustreza njenemu vrstnemu mestu v stolpcu.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorični kodirnik: primeren je za nominalne spremenljivke, torej kategorične spremenljivke, katerih podatki ne sledijo logičnemu vrstnemu redu, kot vse značilke razen `Item Size` v našem naboru podatkov. Gre za enkratno kodiranje (one-hot encoding), pri katerem je vsaka kategorija predstavljena z binarnim stolpcem: kodirana spremenljivka ima vrednost 1, če buča spada v to sorto, sicer pa 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Nato `ColumnTransformer` uporabimo za združitev več kodirnikov v en sam korak in njihovo uporabo na ustreznih stolpcih.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Za kodiranje oznake pa uporabimo razred scikit-learn `LabelEncoder` ; ta pomožni razred pomaga normalizirati oznake, tako da vsebujejo samo vrednosti od 0 do n_classes-1 (v tem primeru 0 in 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Ko kodiramo značilke in oznako, jih lahko združimo v nov podatkovni okvir `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Katere so prednosti uporabe ordinalnega kodirnika za stolpec `Item Size` ?

### Analizirajte odnose med spremenljivkami

Zdaj, ko smo podatke predobdelali, lahko analiziramo odnose med značilkami in oznako ter ocenimo, kako dobro bo model lahko napovedal oznako na podlagi značilk.
To vrsto analize je najbolje izvesti z izrisom podatkov. Znova bomo uporabili Seabornovo funkcijo `catplot` za vizualizacijo odnosov med `Item Size`,  `Variety` in `Color` v kategoričnem grafu. Za boljši prikaz podatkov bomo uporabili kodirani stolpec `Item Size` in nekodirani stolpec `Variety` .

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Kategorični graf z vizualiziranimi podatki](../../../../translated_images/sl/pumpkins_catplot_2.87a354447880b388.webp)

### Uporabite rojni graf

Ker je barva binarna kategorija (bela ali ne), potrebuje » [poseben pristop](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) k vizualizaciji«. Obstajajo tudi drugi načini za prikaz odnosa te kategorije z drugimi spremenljivkami. 

Spremenljivke lahko prikažete drugo ob drugi z grafi Seaborn.

1. Poskusite z rojnim grafom prikazati porazdelitev vrednosti:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Roj vizualiziranih podatkov](../../../../translated_images/sl/swarm_2.efeacfca536c2b57.webp)

**Pozor**: zgornja koda lahko sproži opozorilo, saj Seaborn ne more prikazati tolikšne količine podatkovnih točk na rojnem grafu. Možna rešitev je zmanjšanje velikosti oznake s parametrom »size«. Vendar upoštevajte, da to vpliva na berljivost grafa.


> **🧮 Pokažimo matematiko**
>
> Logistična regresija temelji na konceptu »največjega verjetja« in uporablja [sigmoidne funkcije](https://wikipedia.org/wiki/Sigmoid_function). Graf sigmoidne funkcije je videti kot črka »S«. Vzame vrednost in jo preslika na vrednost med 0 in 1. Njena krivulja se imenuje tudi logistična krivulja. Njena formula je videti takole:
>
> ![logistična funkcija](../../../../translated_images/sl/sigmoid.8b7ba9d095c789cf.webp)
>
> Pri tem je središče sigmoidne krivulje pri vrednosti x = 0, L je največja vrednost krivulje, k pa njena strmina. Če je rezultat funkcije večji od 0,5, se obravnavani oznaki dodeli razred »1« binarne izbire. Sicer se razvrsti v razred »0«.

## Zgradite svoj model

Izdelava modela za iskanje teh binarnih klasifikacij je v Scikit-learnu presenetljivo preprosta.

[![Strojno učenje za začetnike – Logistična regresija za klasifikacijo podatkov](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Kliknite zgornjo sliko za kratek videopregled izdelave modela linearne regresije

1. Izberite spremenljivke, ki jih želite uporabiti v klasifikacijskem modelu, ter razdelite podatke na učni in testni nabor tako, da pokličete `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Zdaj lahko naučite model tako, da pokličete `fit()` z učnimi podatki in izpišete rezultat:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Oglejte si preglednico rezultatov svojega modela. Glede na to, da imate samo približno 1000 vrstic podatkov, rezultat ni slab:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Boljše razumevanje s pomočjo matrike zamenjav

Poročilo s preglednico rezultatov lahko dobite tako, da izpišete zgornje elemente [izrazi](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) vendar boste model morda lažje razumeli z uporabo [matrike zamenjav](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) ki nam pomaga razumeti, kako uspešen je model.

> 🎓 »[matrika zamenjav](https://wikipedia.org/wiki/Confusion_matrix)' (ali »matrika napak«) je tabela, ki prikazuje pravilne in napačne pozitivne ter negativne napovedi vašega modela ter tako meri natančnost napovedi.

1. Za uporabo metrike zamenjav pokličite `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Oglejte si matriko zamenjav svojega modela:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

V Scikit-learnu vrstice matrike zamenjav (osi 0) predstavljajo dejanske oznake, stolpci pa (os 1) predstavljajo napovedane oznake.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Kaj se tukaj dogaja? Recimo, da mora naš model buče razvrstiti v eno od dveh binarnih kategorij: »bela« in »ni bela«.

- Če model bučo napove kot nebelo in ta v resnici spada v kategorijo »ni bela«, to imenujemo pravilno negativno napoved; prikazana je z zgornjo levo številko.
- Če model bučo napove kot belo, ta pa v resnici spada v kategorijo »ni bela«, to imenujemo napačno negativno napoved; prikazana je s spodnjo levo številko. 
- Če model bučo napove kot nebelo, ta pa v resnici spada v kategorijo »bela«, to imenujemo napačno pozitivno napoved; prikazana je z zgornjo desno številko. 
- Če model bučo napove kot belo in ta v resnici spada v kategorijo »bela«, to imenujemo pravilno pozitivno napoved; prikazana je s spodnjo desno številko.

Kot ste morda uganili, je bolje imeti več pravilno pozitivnih in pravilno negativnih napovedi ter manj napačno pozitivnih in napačno negativnih napovedi, kar pomeni, da model deluje bolje.

Kako je matrika zamenjav povezana z natančnostjo in priklicem? Spomnite se, da je zgoraj izpisano poročilo o klasifikaciji prikazalo natančnost (0.85) in priklic (0.67).

Natančnost = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Priklic = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ V: Kako se je model odrezal glede na matriko zmede? O: Kar dobro; veliko je resničnih negativnih primerov, nekaj pa tudi lažno negativnih. 

Ponovno si oglejmo izraze, ki smo jih videli prej, s pomočjo prikaza TP/TN in FP/FN:

🎓 Preciznost: TP/(TP + FP) Delež relevantnih primerov med pridobljenimi primeri (npr. kateri razredi so bili pravilno označeni)

🎓 Priklic: TP/(TP + FN) Delež relevantnih primerov, ki so bili pridobljeni, ne glede na to, ali so bili pravilno označeni ali ne

🎓 F1-mera: (2 * preciznost * priklic)/(preciznost + priklic) Uteženo povprečje preciznosti in priklica; najboljša vrednost je 1, najslabša pa 0

🎓 Podpora: število pojavitev posameznega pridobljenega razreda

🎓 Točnost: (TP + TN)/(TP + TN + FP + FN) Odstotek oznak, ki so bile za vzorec pravilno napovedane.

🎓 Makro povprečje: izračun neuteženega povprečja metrik za vsak razred, pri čemer se ne upošteva neuravnoteženost razredov.

🎓 Uteženo povprečje: izračun povprečja metrik za vsak razred, pri čemer se upošteva neuravnoteženost razredov tako, da se metrike utežijo glede na podporo (število resničnih primerov za vsak razred).

✅ Ali lahko ugotoviš, katero metriko moraš spremljati, če želiš, da model zmanjša število lažno negativnih primerov?

## Prikažimo krivuljo ROC tega modela

[![Strojno učenje za začetnike – analiza delovanja logistične regresije s krivuljami ROC](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klikni zgornjo sliko za kratek pregled krivulj ROC

Narišimo še en graf, da si ogledamo tako imenovano krivuljo »ROC«:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Z uporabo Matplotlib narišite modelovo [karakteristiko delovanja sprejemnika](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) oziroma ROC. Krivulje ROC se pogosto uporabljajo za prikaz izhoda klasifikatorja glede na število resnično pozitivnih in lažno pozitivnih primerov. »Krivulje ROC običajno prikazujejo stopnjo resnično pozitivnih primerov na osi Y in stopnjo lažno pozitivnih primerov na osi X.« Pomembna sta torej strmina krivulje in prostor med sredinsko črto in krivuljo: želimo, da se krivulja hitro dvigne in preseže črto. V našem primeru se najprej pojavijo lažno pozitivni primeri, nato pa se črta pravilno dvigne in preseže sredinsko črto:

![ROC](../../../../translated_images/sl/ROC_2.777f20cdfc4988ca.webp)

Na koncu uporabite Scikit-learnov [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) za izračun dejanske »površine pod krivuljo« (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Rezultat je `0.9749908725812341`. Ker se vrednost AUC giblje od 0 do 1, si želimo čim višje vrednosti, saj bo imel model, ki svoje napovedi poda s 100-odstotno pravilnostjo, AUC 1; v tem primeru je model _kar dober_. 

V prihodnjih lekcijah o klasifikaciji se boste naučili, kako izboljšati rezultate modela s ponavljanjem postopka. Za zdaj pa čestitke! Zaključili ste te lekcije o regresiji!

---
## 🚀Izziv

O logistični regresiji je mogoče povedati še veliko več! Najbolje pa se jo naučite tako, da preizkušate. Poiščite nabor podatkov, ki je primeren za tovrstno analizo, in z njim zgradite model. Kaj ugotovite? Namig: poskusite s [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) za iskanje zanimivih naborov podatkov.

## [Preverjanje znanja po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Pregled in samostojno učenje

Preberite prvih nekaj strani [tega članka s Stanforda](https://web.stanford.edu/~jurafsky/slp3/5.pdf) o nekaterih praktičnih uporabah logistične regresije. Razmislite, katere naloge so primernejše za eno ali drugo vrsto regresijskih nalog, ki smo jih do zdaj obravnavali. Kaj bi delovalo najbolje?

## Naloga 

[Ponovni poskus te regresije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->