# Logistinen regressio kategorioiden ennustamiseen

![Logistinen vs. lineaarinen regressio – infografiikka](../../../../translated_images/fi/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Tämä oppitunti on saatavilla R-kielellä!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Johdanto

Tässä Regression viimeisessä oppitunnissa käsittelemme yhtä perus- _klassista_ koneoppimistekniikkaa: logistista regressiota. Tämän tekniikan avulla voit löytää malleja binääristen kategorioiden ennustamiseen. Onko tämä karkki suklaata vai ei? Onko tämä sairaus tarttuva vai ei? Valitseeko tämä asiakas tämän tuotteen vai ei? 

Tässä oppitunnissa opit:

- Uuden kirjaston visualisointiin
- Logistisen regression tekniikoita

✅ Syvennä ymmärrystäsi tämäntyyppisestä regressiosta tässä [oppimismoduulissa](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Edellytykset

Kun olemme työskennelleet kurpitsadata-aineiston parissa, tunnemme sen jo riittävän hyvin ja tiedämme, että siinä on yksi binäärinen kategoria, jota voimme käsitellä: `Color`.

Rakennetaan logistisen regression malli ennustamaan muuttujien perusteella, _minkä värinen kurpitsa todennäköisesti on_ (oranssi 🎃 vai valkoinen 👻).

> Miksi binääristä luokittelua käsitellään regressiota käsittelevässä oppituntikokonaisuudessa? Vain kielellisen mukavuuden vuoksi, sillä logistinen regressio on [itse asiassa luokittelumenetelmä](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), vaikkakin lineaariseen malliin perustuva. Seuraavassa oppituntikokonaisuudessa tutustut muihin tapoihin luokitella dataa.

## Määrittele kysymys

Tarkoituksiamme varten esitämme tämän binäärisenä valintana: ”Valkoinen” tai ”Ei valkoinen”. Aineistossamme on myös ”raidallinen”-kategoria, mutta siitä on vain muutamia havaintoja, joten emme käytä sitä. Se katoaa joka tapauksessa, kun poistamme aineistosta puuttuvat arvot.

> 🎃 Hauska fakta: valkoisia kurpitsoja kutsutaan joskus ”aavekurpitsoiksi”. Niitä ei ole kovin helppo kaivertaa, joten ne eivät ole yhtä suosittuja kuin oranssit, mutta ne näyttävät hienoilta! Voisimme siis muotoilla kysymyksemme myös näin: ”Aave” vai ”Ei aave”. 👻

## Tietoa logistisesta regressiosta

Logistinen regressio eroaa muutamalla tärkeällä tavalla aiemmin käsittelemästäsi lineaarisesta regressiosta.

[![Koneoppimista aloittelijoille – Logistisen regression ymmärtäminen koneoppimisen luokittelua varten](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Napsauta yllä olevaa kuvaa nähdäksesi lyhyen yleiskatsausvideon logistisesta regressiosta.

### Binäärinen luokittelu

Logistinen regressio ei tarjoa samoja ominaisuuksia kuin lineaarinen regressio. Ensin mainitulla voidaan ennustaa binäärinen kategoria (”valkoinen vai ei valkoinen”) kun taas jälkimmäisellä voidaan ennustaa jatkuvia arvoja, esimerkiksi kurpitsan alkuperän ja sadonkorjuuajan perusteella, _kuinka paljon sen hinta nousee_.

![Kurpitsojen luokittelumalli](../../../../translated_images/fi/pumpkin-classifier.562771f104ad5436.webp)
> Infografiikan tekijä: [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Muita luokittelutyyppejä

Logistisesta regressiosta on myös muita tyyppejä, kuten multinomiaalinen ja ordinaalinen regressio:

- **Multinomiaalinen regressio**, jossa kategorioita on useampia kuin yksi – ”oranssi, valkoinen ja raidallinen”.
- **Ordinaalinen regressio**, jossa kategoriat ovat järjestyksessä. Se on hyödyllinen, jos haluamme järjestää tulokset loogisesti, kuten kurpitsat, jotka on jaoteltu rajalliseen määrään kokoluokkia (mini, pieni, keskikokoinen, suuri, erittäin suuri, jättikokoinen).

![Multinomiaalinen ja ordinaalinen regressio](../../../../translated_images/fi/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Muuttujien EI tarvitse korreloida

Muistatko, miten lineaarinen regressio toimi paremmin, kun muuttujat korreloivat vahvemmin? Logistinen regressio toimii päinvastoin – muuttujien ei tarvitse olla yhteydessä toisiinsa. Tämä sopii aineistoomme, jossa korrelaatiot ovat melko heikkoja.

### Tarvitset paljon puhdasta dataa

Logistinen regressio antaa tarkempia tuloksia, kun käytät enemmän dataa. Pieni aineistomme ei ole tähän tehtävään ihanteellinen, joten pidä tämä mielessä.

[![Koneoppimista aloittelijoille – Datan analysointi ja valmistelu logistista regressiota varten](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Napsauta yllä olevaa kuvaa nähdäksesi lyhyen yleiskatsausvideon datan valmistelusta lineaarista regressiota varten

✅ Mieti, millainen data sopisi hyvin logistiseen regressioon

## Harjoitus – siisti data

Siivoa ensin dataa hieman poistamalla puuttuvat arvot ja valitsemalla vain osa sarakkeista:

1. Lisää seuraava koodi:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Voit aina vilkaista uutta datakehystäsi:

    ```python
    pumpkins.info
    ```

### Visualisointi – kategorinen kuvaaja

Olet jo ladannut [aloitusmuistikirjan](./notebook.ipynb) kurpitsadataa varten uudelleen ja siistinyt aineiston säilyttäen muutaman muuttujan sisältävän datajoukon, johon kuuluu myös `Color`. Visualisoidaan datakehys muistikirjassa eri kirjastoa käyttäen: [Seaborn](https://seaborn.pydata.org/index.html), joka perustuu Matplotlibiin, jota käytimme aiemmin. 

Seaborn tarjoaa näppäriä tapoja datan visualisointiin. Voit esimerkiksi verrata kunkin `Variety` ja `Color` arvojen jakaumia kategorisessa kuvaajassa.

1. Luo tällainen kuvaaja käyttämällä `catplot` funktiota kurpitsadatamme kanssa `pumpkins`ja määrittämällä värikartoituksen kullekin kurpitsakategorialle (oranssi tai valkoinen):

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

    ![Visualisoidun datan ruudukko](../../../../translated_images/fi/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Datan esikäsittely: ominaisuuksien ja luokkien koodaus
Kurpitsa-aineistomme kaikki sarakkeet sisältävät merkkijonoarvoja. Kategorisen datan käsittely on ihmisille intuitiivista, mutta koneille ei. Koneoppimisalgoritmit toimivat hyvin numeroiden kanssa. Siksi koodaus on erittäin tärkeä vaihe datan esikäsittelyssä: sen avulla kategorinen data voidaan muuntaa numeeriseksi menettämättä tietoa. Hyvä koodaus auttaa rakentamaan hyvän mallin.

Ominaisuuksien koodaukseen on kaksi pääasiallista koodaustyyppiä:

1. Ordinaalinen kooderi: sopii hyvin ordinaalisille muuttujille eli kategorisille muuttujille, joiden arvot noudattavat loogista järjestystä, kuten aineistomme `Item Size` sarake. Se muodostaa vastaavuuden, jossa kutakin kategoriaa edustaa numero, joka ilmaisee kategorian järjestyksen sarakkeessa.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorinen kooderi: sopii hyvin nominaalisille muuttujille eli kategorisille muuttujille, joiden arvot eivät noudata loogista järjestystä, kuten kaikille muille aineistomme ominaisuuksille kuin `Item Size` -sarakkeelle. Koodaus on one-hot-koodausta, jossa kutakin kategoriaa edustaa binäärinen sarake: koodatun muuttujan arvo on 1, jos kurpitsa kuuluu kyseiseen Variety-luokkaan, ja muutoin 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Sen jälkeen `ColumnTransformer` yhdistää useita koodereita yhdeksi vaiheeksi ja soveltaa niitä oikeisiin sarakkeisiin.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Luokan koodaamiseen käytämme puolestaan scikit-learnin `LabelEncoder` luokkaa, joka on apuluokka luokkien arvojen normalisointiin niin, että ne sisältävät vain arvoja välillä 0– n_classes-1 (tässä tapauksessa 0 ja 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Kun olemme koodanneet ominaisuudet ja luokan, voimme yhdistää ne uuteen datakehykseen `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Mitä etuja ordinaalisen kooderin käyttämisestä on `Item Size` sarakkeelle?

### Muuttujien välisten suhteiden analysointi

Nyt kun olemme esikäsitelleet datamme, voimme analysoida ominaisuuksien ja luokan välisiä suhteita saadaksemme käsityksen siitä, kuinka hyvin malli pystyy ennustamaan luokan ominaisuuksien perusteella.
Tällainen analyysi kannattaa tehdä piirtämällä data. Käytämme jälleen Seabornin `catplot` funktiota visualisoidaksemme muuttujien `Item Size`,  `Variety` ja `Color` välisiä suhteita kategorisessa kuvaajassa. Datan kuvaamiseen paremmin käytämme koodattua `Item Size` saraketta ja koodaamatonta `Variety` saraketta.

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
![Visualisoidun datan catplot-kaavio](../../../../translated_images/fi/pumpkins_catplot_2.87a354447880b388.webp)

### Käytä parvikuvaajaa

Koska Color on binäärinen kategoria (Valkoinen tai ei), sen visualisointiin tarvitaan ” [erityinen lähestymistapa](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) ”. Tämän kategorian ja muiden muuttujien välistä suhdetta voi visualisoida myös muilla tavoilla. 

Voit visualisoida muuttujia rinnakkain Seabornin kuvaajilla.

1. Kokeile parvikuvaajaa arvojen jakauman esittämiseen:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Visualisoidun datan parvi](../../../../translated_images/fi/swarm_2.efeacfca536c2b57.webp)

**Huomio**: yllä oleva koodi saattaa antaa varoituksen, koska seaborn ei pysty esittämään näin suurta määrää datapisteitä parvikuvaajassa. Yksi mahdollinen ratkaisu on pienentää merkkiä käyttämällä size-parametria. Huomaa kuitenkin, että tämä vaikuttaa kuvaajan luettavuuteen.


> **🧮 Matikkaa käytännössä**
>
> Logistinen regressio perustuu ”suurimman uskottavuuden” käsitteeseen, jossa käytetään [sigmoidifunktioita](https://wikipedia.org/wiki/Sigmoid_function). Kuvaajassa sigmoidifunktio näyttää S-kirjaimen muotoiselta. Se ottaa arvon ja muuntaa sen joksikin välillä 0–1. Sen käyrää kutsutaan myös logistiseksi käyräksi. Sen kaava näyttää tältä:
>
> ![logistinen funktio](../../../../translated_images/fi/sigmoid.8b7ba9d095c789cf.webp)
>
> Sigmoidin keskipiste on kohdassa x = 0, L on käyrän enimmäisarvo ja k kuvaa käyrän jyrkkyyttä. Jos funktion tulos on suurempi kuin 0,5, kyseinen luokka saa binäärisessä valinnassa arvon ”1”. Muussa tapauksessa sen arvoksi luokitellaan ”0”.

## Rakenna mallisi

Mallin rakentaminen näiden binääriluokkien löytämiseksi on yllättävän helppoa Scikit-learnin avulla.

[![Koneoppimista aloittelijoille – Logistinen regressio datan luokitteluun](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Napsauta yllä olevaa kuvaa nähdäksesi lyhyen yleiskatsausvideon lineaarisen regressiomallin rakentamisesta

1. Valitse luokittelumallissa käytettävät muuttujat ja jaa data opetus- ja testijoukkoihin kutsumalla `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nyt voit opettaa mallisi kutsumalla `fit()` opetusdatallasi ja tulostamalla tuloksen:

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

    Tutustu mallisi tulostaulukkoon. Se ei ole huono, kun ottaa huomioon, että dataa on vain noin 1 000 riviä:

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

## Parempi ymmärrys sekaannusmatriisin avulla

Voit tulostaa tulostaulukon raportin [termit](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) yllä olevilla komennoilla, mutta mallia voi olla helpompi ymmärtää käyttämällä [sekaannusmatriisia](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) mallin toiminnan ymmärtämiseen.

> 🎓 ”[sekaannusmatriisi](https://wikipedia.org/wiki/Confusion_matrix)' (eli ”virhematriisi”) on taulukko, joka esittää mallin oikeat ja väärät positiiviset ja negatiiviset tulokset ja auttaa näin arvioimaan ennusteiden tarkkuutta.

1. Käytä sekaannusmatriisia kutsumalla `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Tutustu mallisi sekaannusmatriisiin:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learnissä sekaannusmatriisin rivit (akselilla 0) ovat todellisia luokkia ja sarakkeet (akselilla 1) ovat ennustettuja luokkia.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Mitä tässä tapahtuu? Oletetaan, että malliamme pyydetään luokittelemaan kurpitsat kahteen binääriseen kategoriaan: ”valkoinen” ja ”ei valkoinen”.

- Jos mallisi ennustaa kurpitsan olevan ei-valkoinen ja se todellisuudessa kuuluu luokkaan ”ei valkoinen”, kyseessä on oikea negatiivinen tulos, jota kuvaa vasemman yläkulman luku.
- Jos mallisi ennustaa kurpitsan olevan valkoinen, vaikka se todellisuudessa kuuluu luokkaan ”ei valkoinen”, kyseessä on väärä negatiivinen tulos, jota kuvaa vasemman alakulman luku. 
- Jos mallisi ennustaa kurpitsan olevan ei-valkoinen, vaikka se todellisuudessa kuuluu luokkaan ”valkoinen”, kyseessä on väärä positiivinen tulos, jota kuvaa oikean yläkulman luku. 
- Jos mallisi ennustaa kurpitsan olevan valkoinen ja se todellisuudessa kuuluu luokkaan ”valkoinen”, kyseessä on oikea positiivinen tulos, jota kuvaa oikean alakulman luku.

Kuten ehkä arvasit, oikeita positiivisia ja negatiivisia tuloksia on hyvä olla paljon ja vääriä positiivisia ja negatiivisia tuloksia vähän. Tämä kertoo mallin paremmasta suorituskyvystä.

Miten sekaannusmatriisi liittyy tarkkuuteen ja saantiin? Muista, että yllä tulostetussa luokitteluraportissa tarkkuus oli (0.85) ja saanti (0.67).

Tarkkuus = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Saanti = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ K: Miten malli suoriutui sekaannusmatriisin perusteella? V: Ei huonosti; todellisia negatiivisia tapauksia on mukavasti, mutta myös muutamia vääriä negatiivisia. 

Palataan aiemmin näkemiimme termeihin sekaannusmatriisin TP/TN ja FP/FN-luokituksen avulla:

🎓 Tarkkuus: TP/(TP + FP) Relevanttien tapausten osuus haetuista tapauksista (esim. mitkä luokat luokiteltiin oikein)

🎓 Saanti: TP/(TP + FN) Niiden relevanttien tapausten osuus, jotka haettiin, riippumatta siitä, luokiteltiinko ne oikein vai ei

🎓 F1-pistemäärä: (2 * tarkkuus * saanti)/(tarkkuus + saanti) Tarkkuuden ja saannin painotettu keskiarvo; paras arvo on 1 ja huonoin 0

🎓 Tuki: kunkin haetun luokan esiintymien määrä

🎓 Oikeellisuus: (TP + TN)/(TP + TN + FP + FN) Oikein ennustettujen luokkien prosenttiosuus otoksessa.

🎓 Makrokeskiarvo: kunkin luokan mittareiden painottamaton keskiarvo, jossa luokkien epätasapainoa ei huomioida.

🎓 Painotettu keskiarvo: kunkin luokan mittareiden keskiarvo, jossa luokkien epätasapaino huomioidaan painottamalla niitä tuen mukaan (todellisten tapausten määrä kussakin luokassa).

✅ Osaatko päätellä, mitä mittaria sinun kannattaa tarkkailla, jos haluat mallisi vähentävän väärien negatiivisten määrää?

## Havainnollista tämän mallin ROC-käyrää

[![Koneoppimisen alkeet – logistisen regression suorituskyvyn analysointi ROC-käyrien avulla](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Katso yllä olevaa kuvaa napsauttamalla lyhyt videoesittely ROC-käyristä

Tehdään vielä yksi visualisointi, jolla nähdään niin sanottu ROC-käyrä:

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

Piirretään Matplotlibin avulla mallin [vastaanottimen toimintaominaisuuskäyrä](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) eli ROC-käyrä. ROC-käyriä käytetään usein luokittelijan tulosten tarkasteluun todellisten ja väärien positiivisten tapausten näkökulmasta. ”ROC-käyrissä todellisten positiivisten osuus on yleensä Y-akselilla ja väärien positiivisten osuus X-akselilla.” Siksi käyrän jyrkkyydellä ja sen ja keskipisteen kautta kulkevan suoran välisellä alueella on merkitystä: käyrän pitäisi nousta nopeasti suoran yläpuolelle. Meidän tapauksessamme aluksi esiintyy vääriä positiivisia tapauksia, minkä jälkeen käyrä nousee asianmukaisesti suoran yläpuolelle:

![ROC-käyrä](../../../../translated_images/fi/ROC_2.777f20cdfc4988ca.webp)

Laske lopuksi Scikit-learnin [`roc_auc_score` ohjelmointirajapinnan](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) avulla varsinainen ”käyrän alapuolinen pinta-ala” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Tulos on `0.9749908725812341`. Koska AUC-arvo vaihtelee välillä 0–1, haluamme sen olevan suuri: täydellisen oikein ennustavan mallin AUC-arvo on 1. Tässä tapauksessa malli on _melko hyvä_. 

Luokittelua käsittelevillä tulevilla oppitunneilla opit, miten voit iteroida mallisi pistemäärien parantamiseksi. Mutta nyt onnittelut! Olet suorittanut nämä regressio-oppitunnit!

---
## 🚀 Haaste

Logistisesta regressiosta löytyy vielä paljon muutakin tutkittavaa! Mutta paras tapa oppia on kokeilla. Etsi tällaiseen analyysiin sopiva tietojoukko ja rakenna sen avulla malli. Mitä opit? Vinkki: kokeile [Kagglea](https://www.kaggle.com/search?q=logistic+regression+datasets) ja etsi kiinnostavia tietojoukkoja.

## [Luentoa seuraava tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Kertaus ja itsenäinen opiskelu

Lue ensimmäiset sivut [tästä Stanfordin artikkelista](https://web.stanford.edu/~jurafsky/slp3/5.pdf) logistisen regression käytännön sovelluksista. Pohdi, millaiset tehtävät sopivat paremmin jompaankumpaan tähän mennessä käsittelemäämme regressiotyyppiin. Kumpi toimisi parhaiten?

## Tehtävä 

[Kertaa tämä regressio-osio](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->