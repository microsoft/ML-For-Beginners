# Logistisk regression til at forudsige kategorier

![Infografik om logistisk og lineær regression](../../../../translated_images/da/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Denne lektion er tilgængelig i R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduktion

I denne sidste lektion om regression gennemgår vi en af de grundlæggende _klassiske_ ML-teknikker: logistisk regression. Du kan bruge denne teknik til at finde mønstre, der kan forudsige binære kategorier. Er dette slik med eller uden chokolade? Er denne sygdom smitsom eller ej? Vil denne kunde vælge dette produkt eller ej? 

I denne lektion lærer du om:

- Et nyt bibliotek til datavisualisering
- Teknikker til logistisk regression

✅ Uddyb din forståelse af, hvordan du arbejder med denne type regression, i dette [læringsmodul](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Forudsætninger

Efter at have arbejdet med græskardataene kender vi dem nu godt nok til at se, at der er én binær kategori, vi kan arbejde med: `Color`.

Lad os opbygge en logistisk regressionsmodel, der forudsiger, ud fra nogle variabler, _hvilken farve et givent græskar sandsynligvis har_ (orange 🎃 eller hvidt 👻).

> Hvorfor taler vi om binær klassifikation i en lektion i en gruppe om regression? Kun af sproglige hensyn, for logistisk regression er [reelt en klassifikationsmetode](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), om end den er lineærbaseret. I den næste lektionsgruppe kan du lære om andre måder at klassificere data på.

## Afgræns spørgsmålet

Til vores formål udtrykker vi det binært: »Hvid« eller »Ikke hvid«. Der findes også en kategori for »stribet« i datasættet, men der er kun få forekomster af den, så vi bruger den ikke. Den forsvinder alligevel, når vi fjerner null-værdier fra datasættet.

> 🎃 Sjovt faktum: Hvide græskar kaldes nogle gange »spøgelsesgræskar«. De er ikke så nemme at udskære, så de er ikke lige så populære som de orange, men de ser seje ud! Så vi kunne også omformulere spørgsmålet til: »Spøgelse« eller »Ikke spøgelse«. 👻

## Om logistisk regression

Logistisk regression adskiller sig på nogle vigtige måder fra lineær regression, som du tidligere har lært om.

[![ML for begyndere – Forstå logistisk regression til maskinlæringsklassifikation](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klik på billedet ovenfor for at se en kort introduktionsvideo om logistisk regression.

### Binær klassifikation

Logistisk regression har ikke de samme egenskaber som lineær regression. Førstnævnte forudsiger en binær kategori (»hvid eller ikke hvid«) hvorimod sidstnævnte kan forudsige kontinuerlige værdier, for eksempel hvor meget prisen på et græskar stiger ud fra dets oprindelse og høsttidspunkt, _hvor meget prisen stiger_.

![Model til klassifikation af græskar](../../../../translated_images/da/pumpkin-classifier.562771f104ad5436.webp)
> Infografik af [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Andre klassifikationer

Der findes også andre typer logistisk regression, blandt andet multinomial og ordinal:

- **Multinomial**, som omfatter mere end én kategori – »Orange, hvid og stribet«.
- **Ordinal**, som omfatter ordnede kategorier. Det er nyttigt, hvis vi vil ordne resultaterne logisk, ligesom græskarrene, der er ordnet efter et begrænset antal størrelser (mini,sm,med,lg,xl,xxl).

![Multinomial kontra ordinal regression](../../../../translated_images/da/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variabler behøver IKKE at være korrelerede

Kan du huske, at lineær regression fungerede bedre med mere korrelerede variabler? Logistisk regression er det modsatte – variablerne behøver ikke at hænge sammen. Det passer godt til disse data, som har forholdsvis svage korrelationer.

### Du skal bruge mange rene data

Logistisk regression giver mere præcise resultater, hvis du bruger flere data. Vores lille datasæt er ikke optimalt til denne opgave, så husk det.

[![ML for begyndere – Dataanalyse og -forberedelse til logistisk regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klik på billedet ovenfor for at se en kort introduktionsvideo om forberedelse af data til lineær regression

✅ Overvej, hvilke typer data der egner sig godt til logistisk regression

## Øvelse – klargør dataene

Først renser vi dataene lidt ved at fjerne null-værdier og kun vælge nogle af kolonnerne:

1. Tilføj følgende kode:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Du kan altid tage et kig på din nye dataframe:

    ```python
    pumpkins.info
    ```

### Visualisering – kategorisk diagram

Nu har du indlæst [start-notesbogen](./notebook.ipynb) med græskardataene igen og renset dem, så datasættet indeholder nogle få variabler, herunder `Color`. Lad os visualisere dataframe i notesbogen ved hjælp af et andet bibliotek: [Seaborn](https://seaborn.pydata.org/index.html), som bygger på Matplotlib, som vi brugte tidligere. 

Seaborn byder på nogle smarte måder at visualisere dine data på. Du kan for eksempel sammenligne fordelingen af data for hver `Variety` og `Color` i et kategorisk diagram.

1. Opret et sådant diagram ved hjælp af `catplot` funktionen med vores græskardata `pumpkins`og angiv en farvetilknytning for hver græskarkategori (orange eller hvid):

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

    ![Et gitter med visualiserede data](../../../../translated_images/da/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Forbehandling af data: kodning af egenskaber og etiketter
Alle kolonner i vores græskardatasæt indeholder strengværdier. Det er intuitivt for mennesker at arbejde med kategoriske data, men ikke for maskiner. Maskinlæringsalgoritmer fungerer godt med tal. Derfor er kodning et meget vigtigt trin i forbehandlingen af data, fordi den gør det muligt at omdanne kategoriske data til numeriske data uden at miste oplysninger. God kodning er med til at skabe en god model.

Der findes to hovedtyper af kodere til kodning af egenskaber:

1. Ordinal koder: De egner sig godt til ordinale variabler, som er kategoriske variabler, hvor dataene følger en logisk rækkefølge, ligesom kolonnen `Item Size` i vores datasæt. Den opretter en tilknytning, hvor hver kategori repræsenteres af et tal, som angiver kategoriens rækkefølge i kolonnen.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorisk koder: Den egner sig godt til nominale variabler, som er kategoriske variabler, hvor dataene ikke følger en logisk rækkefølge, ligesom alle egenskaberne bortset fra `Item Size` i vores datasæt. Det er en one-hot-kodning, hvilket betyder, at hver kategori repræsenteres af en binær kolonne: Den kodede variabel er lig med 1, hvis græskarret tilhører den pågældende Variety, og ellers 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Derefter `ColumnTransformer` bruges til at kombinere flere kodere i ét trin og anvende dem på de relevante kolonner.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Til gengæld bruger vi scikit-learns `LabelEncoder` klasse til kodning af etiketten. Det er en hjælpeklasse, der normaliserer etiketter, så de kun indeholder værdier mellem 0 og n_classes-1 (her, 0 og 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Når vi har kodet egenskaberne og etiketten, kan vi samle dem i en ny dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Hvilke fordele er der ved at bruge en ordinal koder til kolonnen `Item Size` ?

### Analyser relationerne mellem variablerne

Nu, hvor vi har forbehandlet dataene, kan vi analysere relationerne mellem egenskaberne og etiketten for at få en idé om, hvor godt modellen vil kunne forudsige etiketten ud fra egenskaberne.
Den bedste måde at udføre denne type analyse på er at afbilde dataene. Vi bruger igen Seaborns `catplot` funktion til at visualisere relationerne mellem `Item Size`,  `Variety` og `Color` i et kategorisk diagram. For at afbilde dataene bedre bruger vi den kodede `Item Size` kolonne og den ukodede `Variety` kolonne.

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
![Et catplot med visualiserede data](../../../../translated_images/da/pumpkins_catplot_2.87a354447880b388.webp)

### Brug et swarmplot

Da Color er en binær kategori (Hvid eller ikke), kræver den en [særlig tilgang](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) til visualisering«. Der findes andre måder at visualisere denne kategoris relation til andre variabler på. 

Du kan visualisere variabler side om side med Seaborn-diagrammer.

1. Prøv et swarmplot for at vise værdiernes fordeling:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![En sværm af visualiserede data](../../../../translated_images/da/swarm_2.efeacfca536c2b57.webp)

**Vær opmærksom**: Koden ovenfor kan udløse en advarsel, fordi seaborn ikke kan vise så mange datapunkter i et swarmplot. En mulig løsning er at gøre markørerne mindre ved at bruge parameteren 'size'. Vær dog opmærksom på, at det gør diagrammet sværere at læse.


> **🧮 Vis mig matematikken**
>
> Logistisk regression bygger på begrebet »maksimal sandsynlighed« ved hjælp af [sigmoidfunktioner](https://wikipedia.org/wiki/Sigmoid_function). En »sigmoidfunktion« ser ud som et »S«, når den afbildes. Den tager en værdi og afbilder den et sted mellem 0 og 1. Kurven kaldes også en »logistisk kurve«. Formlen ser sådan ud:
>
> ![logistisk funktion](../../../../translated_images/da/sigmoid.8b7ba9d095c789cf.webp)
>
> Sigmoidfunktionens midtpunkt ligger ved x = 0, L er kurvens maksimale værdi, og k angiver, hvor stejl kurven er. Hvis funktionens resultat er større end 0,5, får den pågældende etiket klassen »1« i det binære valg. Ellers klassificeres den som »0«.

## Byg din model

Det er overraskende ligetil at bygge en model til binær klassifikation i Scikit-learn.

[![ML for begyndere – Logistisk regression til klassifikation af data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klik på billedet ovenfor for at se en kort introduktionsvideo om opbygning af en lineær regressionsmodel

1. Vælg de variabler, du vil bruge i klassifikationsmodellen, og opdel trænings- og testsættene ved at kalde `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nu kan du træne modellen ved at kalde `fit()` med dine træningsdata og udskrive resultatet:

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

    Tag et kig på modellens resultattavle. Det er ikke så dårligt, når man tager i betragtning, at du kun har omkring 1.000 rækker data:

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

## Bedre forståelse med en forvekslingsmatrix

Du kan få en resultattavle med en rapport [termer](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ved at udskrive elementerne ovenfor, men måske er det lettere at forstå modellen ved hjælp af en [forvekslingsmatrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) til at forstå, hvordan modellen klarer sig.

> 🎓 En »[forvekslingsmatrix](https://wikipedia.org/wiki/Confusion_matrix)' (eller »fejlmatrix«) er en tabel, der viser modellens sande og falske positiver og negativer og dermed måler forudsigelsernes nøjagtighed.

1. For at bruge en forvekslingsmatrix skal du kalde `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Tag et kig på modellens forvekslingsmatrix:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

I Scikit-learn viser rækkerne i forvekslingsmatricen (akse 0) de faktiske etiketter, og kolonnerne (akse 1) viser de forudsagte etiketter.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Hvad foregår der her? Lad os sige, at modellen skal klassificere græskar i to binære kategorier: »hvid« og »ikke hvid«.

- Hvis modellen forudsiger, at et græskar ikke er hvidt, og det faktisk tilhører kategorien »ikke hvid«, kalder vi det en sand negativ, vist med tallet øverst til venstre.
- Hvis modellen forudsiger, at et græskar er hvidt, men det faktisk tilhører kategorien »ikke hvid«, kalder vi det en falsk negativ, vist med tallet nederst til venstre. 
- Hvis modellen forudsiger, at et græskar ikke er hvidt, men det faktisk tilhører kategorien »hvid«, kalder vi det en falsk positiv, vist med tallet øverst til højre. 
- Hvis modellen forudsiger, at et græskar er hvidt, og det faktisk tilhører kategorien »hvid«, kalder vi det en sand positiv, vist med tallet nederst til højre.

Som du måske har gættet, er det bedst at have flere sande positiver og sande negativer og færre falske positiver og falske negativer, hvilket betyder, at modellen klarer sig bedre.

Hvordan hænger forvekslingsmatricen sammen med præcision og genfinding? Husk, at klassifikationsrapporten ovenfor viste præcision (0.85) og genfinding (0.67).

Præcision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Genfinding = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q: Hvordan klarede modellen sig ifølge forvekslingsmatricen? A: Ikke dårligt; der er mange sande negative, men også nogle få falske negative. 

Lad os genbesøge begreberne fra tidligere ved hjælp af forvekslingsmatricens visning af TP/TN og FP/FN:

🎓 Præcision: TP/(TP + FP) Andelen af relevante instanser blandt de fundne instanser (f.eks. hvilke etiketter der var korrekt mærket)

🎓 Recall: TP/(TP + FN) Andelen af relevante instanser, der blev fundet, uanset om de var korrekt mærket eller ej

🎓 F1-score: (2 * præcision * recall)/(præcision + recall) Et vægtet gennemsnit af præcision og recall, hvor det bedste er 1 og det dårligste er 0

🎓 Support: Antallet af forekomster af hver fundet etiket

🎓 Nøjagtighed: (TP + TN)/(TP + TN + FP + FN) Procentdelen af etiketter, der blev forudsagt korrekt for en stikprøve.

🎓 Makrogennemsnit: Beregningen af de uvægtede gennemsnitsmål for hver etiket uden at tage højde for ubalance mellem etiketterne.

🎓 Vægtet gennemsnit: Beregningen af gennemsnitsmålene for hver etiket, hvor der tages højde for ubalance mellem etiketterne ved at vægte dem efter deres support (antallet af sande instanser for hver etiket).

✅ Kan du komme i tanke om, hvilket mål du bør holde øje med, hvis du vil have din model til at reducere antallet af falske negative?

## Visualisér ROC-kurven for denne model

[![ML for begyndere – analyse af logistisk regressions ydeevne med ROC-kurver](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klik på billedet ovenfor for at se en kort videooversigt over ROC-kurver

Lad os lave endnu en visualisering for at se den såkaldte »ROC«-kurve:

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

Brug Matplotlib til at plotte modellens [Receiver Operating Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) eller ROC. ROC-kurver bruges ofte til at få et overblik over en klassifikators output i form af dens sande og falske positiver. »ROC-kurver viser typisk den sande positive rate på Y-aksen og den falske positive rate på X-aksen.« Derfor er kurvens stejlhed og afstanden mellem midterlinjen og kurven vigtig: Du ønsker en kurve, der hurtigt bevæger sig op over linjen. I vores tilfælde er der først falske positiver, hvorefter linjen bevæger sig ordentligt op over linjen:

![ROC](../../../../translated_images/da/ROC_2.777f20cdfc4988ca.webp)

Brug til sidst Scikit-learns [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) til at beregne den faktiske »Area Under the Curve« (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Resultatet er `0.9749908725812341`. Da AUC går fra 0 til 1, ønsker du en høj score, eftersom en model, der er 100 % korrekt i sine forudsigelser, har en AUC på 1; i dette tilfælde er modellen _ret god_. 

I de kommende lektioner om klassifikation lærer du, hvordan du kan gentage processen for at forbedre din models scorer. Men indtil videre: Tillykke! Du har gennemført disse lektioner om regression!

---
## 🚀Udfordring

Der er meget mere at udforske inden for logistisk regression! Men den bedste måde at lære på er at eksperimentere. Find et datasæt, der egner sig til denne type analyse, og byg en model med det. Hvad lærer du? Tip: Prøv [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) for at finde interessante datasæt.

## [Quiz efter forelæsningen](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Gennemgang og selvstudium

Læs de første par sider af [denne artikel fra Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) om nogle praktiske anvendelser af logistisk regression. Tænk over, hvilke opgaver der egner sig bedst til den ene eller den anden type regressionsopgave, vi har studeret indtil nu. Hvad ville fungere bedst?

## Opgave 

[Prøv denne regression igen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->