# Logistinė regresija kategorijoms prognozuoti

![Logistinės ir tiesinės regresijos infografika](../../../../translated_images/lt/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Ši pamoka prieinama R kalba!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Įvadas

Šioje paskutinėje regresijos pamokoje apžvelgsime vieną iš pagrindinių _klasikinių_ ML metodų – logistinę regresiją. Šį metodą naudotumėte norėdami aptikti dėsningumus ir prognozuoti dvejetaines kategorijas. Ar šis saldainis yra šokoladinis, ar ne? Ar ši liga užkrečiama, ar ne? Ar šis klientas pasirinks šį produktą, ar ne? 

Šioje pamokoje išmoksite:

- Naują duomenų vizualizavimo biblioteką
- Logistinės regresijos metodus

✅ Pagilinkite savo žinias apie šio tipo regresiją šiame [Mokymosi modulyje](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Būtinos žinios

Išanalizavę moliūgų duomenis, jau pakankamai gerai juos pažįstame, kad suprastume, jog galime dirbti su viena dvejetaine kategorija: `Color`.

Sukurkime logistinės regresijos modelį, kuris, remdamasis tam tikrais kintamaisiais, prognozuotų, _kokios spalvos galėtų būti moliūgas_ (oranžinis 🎃 ar baltas 👻).

> Kodėl kalbame apie dvejetainę klasifikaciją regresijai skirtoje pamokų grupėje? Tik dėl kalbinio patogumo, nes logistinė regresija iš tiesų yra [klasifikavimo metodas](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), nors ir pagrįstas tiesine funkcija. Apie kitus duomenų klasifikavimo būdus sužinosite kitoje pamokų grupėje.

## Apibrėžkite klausimą

Savo tikslams tai išreikšime kaip dvejetainį pasirinkimą: „Baltas“ arba „Nebaltas“. Mūsų duomenų rinkinyje taip pat yra kategorija „dryžuotas“, tačiau jos atvejų nedaug, todėl jos nenaudosime. Be to, pašalinus trūkstamas reikšmes, ji vis tiek išnyksta.

> 🎃 Įdomus faktas: baltuosius moliūgus kartais vadiname „vaiduoklių“ moliūgais. Juos ne itin lengva išskaptuoti, todėl jie nėra tokie populiarūs kaip oranžiniai, bet atrodo šauniai! Taigi galėtume savo klausimą suformuluoti ir taip: „Vaiduoklis“ arba „Ne vaiduoklis“. 👻

## Apie logistinę regresiją

Logistinė regresija keliais svarbiais aspektais skiriasi nuo tiesinės regresijos, apie kurią sužinojote anksčiau.

[![ML pradedantiesiems – mašininio mokymosi klasifikavimo logistinės regresijos supratimas](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite trumpą logistinės regresijos apžvalgos vaizdo įrašą.

### Dvejetainė klasifikacija

Logistinė regresija neturi tų pačių savybių kaip tiesinė regresija. Pirmoji prognozuoja dvejetainę kategoriją, („baltas ar nebaltas“,) o antroji gali prognozuoti tęstines reikšmes, pavyzdžiui, pagal moliūgo kilmę ir derliaus nuėmimo laiką prognozuoti, _kiek pakils jo kaina_.

![Moliūgų klasifikavimo modelis](../../../../translated_images/lt/pumpkin-classifier.562771f104ad5436.webp)
> Infografikos autorius – [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Kitos klasifikacijos

Yra ir kitų logistinės regresijos tipų, įskaitant daugianarę ir ranginę regresiją:

- **Daugianarė**, kai yra daugiau nei viena kategorija – „oranžinis, baltas ir dryžuotas“.
- **Ranginė**, kai kategorijos yra išrikiuotos. Ji naudinga, jei norėtume logiškai išrikiuoti rezultatus, pavyzdžiui, mūsų moliūgus, suskirstytus pagal ribotą dydžių skaičių (mini, sm, med, lg, xl, xxl).

![Daugianarė ir ranginė regresija](../../../../translated_images/lt/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Kintamieji NEPRIVALO koreliuoti

Prisiminkite, kad tiesinė regresija veikė geriau, kai kintamieji buvo labiau koreliuojantys. Logistinė regresija veikia priešingai – kintamieji neprivalo būti susiję. Tai tinka šiems duomenims, kurių koreliacijos gana silpnos.

### Reikia daug švarių duomenų

Logistinė regresija pateiks tikslesnius rezultatus, jei naudosite daugiau duomenų. Mūsų nedidelis duomenų rinkinys šiai užduočiai nėra optimalus, tad turėkite tai omenyje.

[![ML pradedantiesiems – duomenų analizė ir paruošimas logistinei regresijai](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite trumpą vaizdo įrašą apie duomenų paruošimą tiesinei regresijai

✅ Pagalvokite, kokių tipų duomenys tiktų logistinei regresijai

## Praktinė užduotis – sutvarkykite duomenis

Pirmiausia šiek tiek sutvarkykite duomenis: pašalinkite trūkstamas reikšmes ir pasirinkite tik kelis stulpelius:

1. Pridėkite šį kodą:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Visada galite peržvelgti naują duomenų lentelę:

    ```python
    pumpkins.info
    ```

### Vizualizavimas – kategorijų diagrama

Iki šiol jau įkėlėte [pradinį užrašų knygelės failą](./notebook.ipynb) su moliūgų duomenimis ir vėl juos sutvarkėte, kad išsaugotumėte duomenų rinkinį, kuriame yra keli kintamieji, įskaitant `Color`. Vizualizuokime duomenų lentelę užrašų knygelėje naudodami kitą biblioteką: [Seaborn](https://seaborn.pydata.org/index.html), kuri sukurta naudojant Matplotlib, kurią naudojome anksčiau. 

Seaborn siūlo patogių būdų duomenims vizualizuoti. Pavyzdžiui, kategorijų diagramoje galite palyginti kiekvienos `Variety` ir `Color` duomenų pasiskirstymą.

1. Sukurkite tokią diagramą naudodami `catplot` funkciją su mūsų moliūgų duomenimis `pumpkins`ir nurodydami kiekvienai moliūgų kategorijai spalvų atvaizdavimą (oranžinis arba baltas):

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

    ![Vizualizuotų duomenų tinklelis](../../../../translated_images/lt/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Duomenų pirminis apdorojimas: požymių ir žymų kodavimas
Mūsų moliūgų duomenų rinkinio visų stulpelių reikšmės yra tekstinės. Žmonėms intuityvu dirbti su kategoriniais duomenimis, tačiau mašinoms – ne. Mašininio mokymosi algoritmai gerai veikia su skaičiais. Todėl kodavimas yra labai svarbus duomenų pirminio apdorojimo etapas: jis leidžia kategorinius duomenis paversti skaitiniais neprarandant informacijos. Tinkamas kodavimas padeda sukurti gerą modelį.

Požymiams koduoti naudojami du pagrindiniai koduotuvų tipai:

1. Ranginis koduotuvas: jis tinka ranginiams kintamiesiems – kategoriniams kintamiesiems, kurių duomenys išdėstyti logine tvarka, kaip mūsų duomenų rinkinio `Item Size` stulpelis. Jis sudaro atvaizdavimą, pagal kurį kiekviena kategorija žymima skaičiumi, nurodančiu kategorijos vietą stulpelyje.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorinis koduotuvas: jis tinka nominaliesiems kintamiesiems – kategoriniams kintamiesiems, kurių duomenys neturi loginės tvarkos, kaip visi požymiai, išskyrus `Item Size` mūsų duomenų rinkinyje. Tai vieno karštojo kodavimo būdas: kiekviena kategorija atvaizduojama dvejetainiu stulpeliu. Užkoduoto kintamojo reikšmė yra 1, jei moliūgas priklauso tai „Variety“ kategorijai, ir 0 kitu atveju.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Tada `ColumnTransformer` naudojamas keliems koduotuvams sujungti į vieną veiksmą ir pritaikyti juos atitinkamiems stulpeliams.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Kita vertus, žymai užkoduoti naudojame scikit-learn `LabelEncoder` klasę – pagalbinę klasę, kuri normalizuoja žymas taip, kad jų reikšmės būtų tik nuo 0 iki n_classes-1 (čia – 0 ir 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Užkodavę požymius ir žymą, galime juos sujungti į naują duomenų lentelę `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Kokie yra ranginio koduotuvo naudojimo pranašumai `Item Size` stulpeliui?

### Išanalizuokite kintamųjų sąryšius

Dabar, kai iš anksto apdorojome duomenis, galime analizuoti požymių ir žymos sąryšius ir susidaryti vaizdą, kaip gerai modelis galės prognozuoti žymą pagal požymius.
Geriausias būdas atlikti tokią analizę – nubraižyti duomenis. Vėl naudosime Seaborn `catplot` funkciją sąryšiams tarp `Item Size`,  `Variety` ir `Color` vizualizuoti kategorijų diagramoje. Kad duomenys būtų pavaizduoti geriau, naudosime užkoduotą `Item Size` stulpelį ir neužkoduotą `Variety` stulpelį.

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
![Vizualizuotų duomenų catplot diagrama](../../../../translated_images/lt/pumpkins_catplot_2.87a354447880b388.webp)

### Naudokite taškinę juostinę diagramą

Kadangi Color yra dvejetainė kategorija („Baltas“ arba „Nebaltas“), jai reikia „ [specializuoto būdo](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) vizualizuoti“. Yra ir kitų būdų pavaizduoti šios kategorijos sąryšį su kitais kintamaisiais. 

Kintamuosius galite vizualizuoti greta vieną kito naudodami Seaborn diagramas.

1. Išbandykite „swarm“ diagramą reikšmių pasiskirstymui pavaizduoti:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Vizualizuotų duomenų spiečius](../../../../translated_images/lt/swarm_2.efeacfca536c2b57.webp)

**Dėmesio**: aukščiau pateiktas kodas gali sukelti įspėjimą, nes seaborn nepavyksta pavaizduoti tiek duomenų taškų swarm diagramoje. Galimas sprendimas – sumažinti žymeklio dydį naudojant parametrą „size“. Tačiau atminkite, kad tai turi įtakos diagramos įskaitomumui.


> **🧮 Matematika iš arčiau**
>
> Logistinė regresija pagrįsta „didžiausio tikėtinumo“ sąvoka, naudojant [sigmoidines funkcijas](https://wikipedia.org/wiki/Sigmoid_function). Grafike „sigmoidinė funkcija“ atrodo kaip raidė „S“. Ji paima reikšmę ir susieja ją su reikšme nuo 0 iki 1. Jos kreivė dar vadinama logistine kreive. Jos formulė atrodo taip:
>
> ![logistinė funkcija](../../../../translated_images/lt/sigmoid.8b7ba9d095c789cf.webp)
>
> sigmoidės vidurio taškas yra ties x = 0, L yra didžiausia kreivės reikšmė, o k nurodo kreivės statumą. Jei funkcijos rezultatas didesnis nei 0,5, atitinkamai žymai priskiriama dvejetainio pasirinkimo klasė „1“. Priešingu atveju jai priskiriama klasė „0“.

## Sukurkite modelį

Sukurti modelį šiai dvejetainei klasifikacijai atlikti Scikit-learn aplinkoje stebėtinai paprasta.

[![ML pradedantiesiems – duomenų klasifikavimas naudojant logistinę regresiją](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite trumpą vaizdo įrašą apie tiesinės regresijos modelio kūrimą

1. Pasirinkite kintamuosius, kuriuos norite naudoti klasifikavimo modelyje, ir padalykite mokymo bei testavimo rinkinius iškviesdami `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Dabar galite išmokyti modelį iškviesdami `fit()` su mokymo duomenimis ir išvesti rezultatą:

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

    Peržiūrėkite savo modelio įvertinimų lentelę. Atsižvelgiant į tai, kad turite tik apie 1000 duomenų eilučių, ji visai nebloga:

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

## Geresnis supratimas naudojant klaidų matricą

Nors įvertinimų ataskaitą galite gauti [terminus](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) išvesdami aukščiau pateiktus elementus, modelį galbūt lengviau suprasite naudodami [klaidų matricą](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) kuri padės suprasti, kaip veikia modelis.

> 🎓 „[Klaidų matrica](https://wikipedia.org/wiki/Confusion_matrix)' (arba „paklaidų matrica“) yra lentelė, kurioje pateikiami tikrieji ir klaidingi teigiami bei neigiami modelio rezultatai, taip įvertinant prognozių tikslumą.

1. Norėdami naudoti klaidų metrikas, iškvieskite `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Peržiūrėkite modelio klaidų matricą:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

Scikit-learn klaidų matricose eilutės (0 ašyje) yra tikrosios žymos, o stulpeliai (1 ašyje) yra prognozuotos žymos.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Kas čia vyksta? Tarkime, modelio prašoma suskirstyti moliūgus į dvi dvejetaines kategorijas: „baltas“ ir „nebaltas“.

- Jei modelis prognozuoja, kad moliūgas yra nebaltas, ir iš tikrųjų jis priklauso kategorijai „nebaltas“, tai vadiname tikrai neigiama prognoze. Ji pavaizduota viršutiniame kairiajame langelyje.
- Jei modelis prognozuoja, kad moliūgas yra baltas, nors iš tikrųjų jis priklauso kategorijai „nebaltas“, tai vadiname klaidingai neigiama prognoze. Ji pavaizduota apatiniame kairiajame langelyje. 
- Jei modelis prognozuoja, kad moliūgas yra nebaltas, nors iš tikrųjų jis priklauso kategorijai „baltas“, tai vadiname klaidingai teigiama prognoze. Ji pavaizduota viršutiniame dešiniajame langelyje. 
- Jei modelis prognozuoja, kad moliūgas yra baltas, ir iš tikrųjų jis priklauso kategorijai „baltas“, tai vadiname tikrai teigiama prognoze. Ji pavaizduota apatiniame dešiniajame langelyje.

Kaip tikriausiai jau supratote, geriau, kai tikrai teigiamų ir tikrai neigiamų prognozių yra daugiau, o klaidingai teigiamų ir klaidingai neigiamų – mažiau. Tai reiškia, kad modelis veikia geriau.

Kaip klaidų matrica susijusi su tikslumu ir atkūrimu? Prisiminkite, kad aukščiau išvestoje klasifikavimo ataskaitoje pateikti tikslumo rodikliai (0.85) ir atkūrimo rodikliai (0.67).

Tikslumas = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Atkūrimas = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ K: Kaip modeliui sekėsi pagal painiojimo matricą? A: Neblogai; yra nemažai tikrųjų neigiamų rezultatų, bet taip pat ir keletas klaidingai neigiamų rezultatų. 

Dar kartą aptarkime anksčiau matytus terminus, pasitelkdami painiojimo matricos TP/TN ir FP/FN:

🎓 Tikslumas: TP/(TP + FP) Atitinkamų egzempliorių dalis tarp gautų egzempliorių (pvz., kurios žymos buvo pažymėtos teisingai)

🎓 Išsamumas: TP/(TP + FN) Atitinkamų egzempliorių, kurie buvo gauti, dalis, neatsižvelgiant į tai, ar jie pažymėti teisingai

🎓 f1 įvertis: (2 * tikslumas * išsamumas)/(tikslumas + išsamumas) Svertinis tikslumo ir išsamumo vidurkis; geriausias rezultatas yra 1, o prasčiausias – 0

🎓 Palaikymas: kiekvienos gautos žymos pasikartojimų skaičius

🎓 Tikslumas: (TP + TN)/(TP + TN + FP + FN) Tiksliai nuspėtų žymų procentinė dalis imtyje.

🎓 Makro vidurkis: kiekvienos žymos metrikų nesvertinio vidurkio apskaičiavimas, neatsižvelgiant į žymų disbalansą.

🎓 Svertinis vidurkis: kiekvienos žymos metrikų vidurkio apskaičiavimas, atsižvelgiant į žymų disbalansą ir pritaikant svorius pagal jų palaikymą (tikrųjų egzempliorių skaičius kiekvienai žymai).

✅ Ar galite nuspręsti, kurią metriką reikėtų stebėti, jei norite, kad modelis sumažintų klaidingai neigiamų rezultatų skaičių?

## Vizualizuokite šio modelio ROC kreivę

[![Mašininis mokymasis pradedantiesiems – logistinė regresija ir jos veikimo analizė naudojant ROC kreives](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį, kad peržiūrėtumėte trumpą ROC kreivių apžvalgą vaizdo įraše

Sukurkime dar vieną vizualizaciją ir peržiūrėkime vadinamąją ROC kreivę:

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

Naudodami Matplotlib nubraižykite modelio [veikimo charakteristikų kreivę](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) arba ROC. ROC kreivės dažnai naudojamos klasifikatoriaus rezultatams pavaizduoti, lyginant tikruosius ir klaidingus teigiamus rezultatus. „ROC kreivėse Y ašyje paprastai vaizduojamas tikrųjų teigiamų rezultatų dažnis, o X ašyje – klaidingų teigiamų rezultatų dažnis.“ Todėl svarbus kreivės statumas ir tarpas tarp vidurio linijos bei kreivės: norite, kad kreivė greitai pakiltų virš linijos. Mūsų atveju iš pradžių yra klaidingų teigiamų rezultatų, o tada linija tinkamai pakyla virš jos:

![ROC](../../../../translated_images/lt/ROC_2.777f20cdfc4988ca.webp)

Galiausiai naudokite Scikit-learn [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) kad apskaičiuotumėte tikrąjį plotą po kreive (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Rezultatas yra `0.9749908725812341`. Kadangi AUC reikšmės svyruoja nuo 0 iki 1, norite gauti aukštą įvertį, nes 100 % teisingai prognozuojančio modelio AUC būtų lygus 1; šiuo atveju modelis yra _gana geras_. 

Vėlesnėse klasifikavimo pamokose sužinosite, kaip kartoti procesą ir gerinti modelio įverčius. O kol kas sveikiname! Baigėte šias regresijos pamokas!

---
## 🚀Iššūkis

Logistinėje regresijoje dar galima aptarti daugybę dalykų! Tačiau geriausias būdas mokytis – eksperimentuoti. Raskite duomenų rinkinį, tinkamą tokio tipo analizei, ir sukurkite pagal jį modelį. Ką sužinojote? Patarimas: išbandykite [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) platformoje ir ieškokite įdomių duomenų rinkinių.

## [Paskaitos pabaigos testas](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Apžvalga ir savarankiškas mokymasis

Perskaitykite pirmuosius kelis puslapius iš [šio Stanfordo straipsnio](https://web.stanford.edu/~jurafsky/slp3/5.pdf) apie kai kuriuos praktinius logistinės regresijos taikymo būdus. Pagalvokite, kokioms užduotims labiau tiktų viena ar kita iš iki šiol nagrinėtų regresijos rūšių. Kuri būtų tinkamiausia?

## Užduotis 

[Pakartokite šią regresijos pamoką](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->