# Logistisk regresjon for å forutsi kategorier

![Infografikk om logistisk kontra lineær regresjon](../../../../translated_images/no/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Denne leksjonen er tilgjengelig i R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Innledning

I denne siste leksjonen om regresjon skal vi se nærmere på en av de grunnleggende _klassiske_ ML-teknikkene: logistisk regresjon. Denne teknikken brukes til å oppdage mønstre for å forutsi binære kategorier. Er dette godteriet sjokolade eller ikke? Er denne sykdommen smittsom eller ikke? Kommer denne kunden til å velge dette produktet eller ikke? 

I denne leksjonen lærer du:

- Et nytt bibliotek for datavisualisering
- Teknikker for logistisk regresjon

✅ Få en dypere forståelse av hvordan du arbeider med denne typen regresjon i denne [Læringsmodulen](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Forutsetninger

Etter å ha arbeidet med gresskardataene kjenner vi dem nå godt nok til å se at det finnes én binær kategori vi kan bruke: `Color`.

La oss bygge en logistisk regresjonsmodell for å forutsi, gitt noen variabler, _hvilken farge et gitt gresskar sannsynligvis har_ (oransje 🎃 eller hvitt 👻).

> Hvorfor snakker vi om binær klassifisering i en leksjonsgruppe om regresjon? Bare av språklige bekvemmelighetshensyn, ettersom logistisk regresjon [egentlig er en klassifiseringsmetode](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), selv om den er lineærbasert. Lær om andre måter å klassifisere data på i den neste leksjonsgruppen.

## Formuler spørsmålet

For vårt formål uttrykker vi dette binært: «White» eller «Not White». Datasettet vårt har også en kategori for «Striped», men det finnes få forekomster av den, så vi bruker den ikke. Den forsvinner uansett når vi fjerner nullverdier fra datasettet.

> 🎃 Morsomt faktum: Hvite gresskar kalles noen ganger «spøkelsesgresskar». De er ikke så enkle å skjære ut, så de er ikke like populære som de oransje, men de ser kule ut! Vi kan altså også omformulere spørsmålet slik: «Ghost» eller «Not Ghost». 👻

## Om logistisk regresjon

Logistisk regresjon skiller seg fra lineær regresjon, som du lærte om tidligere, på noen viktige måter.

[![ML for nybegynnere – Forstå logistisk regresjon for maskinlæringsklassifisering](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klikk på bildet over for en kort videooversikt over logistisk regresjon.

### Binær klassifisering

Logistisk regresjon har ikke de samme egenskapene som lineær regresjon. Førstnevnte gir en prediksjon om en binær kategori («white eller not white») mens sistnevnte kan forutsi kontinuerlige verdier, for eksempel hvor mye prisen på et gresskar vil stige, gitt gresskarets opprinnelse og innhøstingstidspunkt, _hvor mye prisen vil stige_.

![Modell for klassifisering av gresskar](../../../../translated_images/no/pumpkin-classifier.562771f104ad5436.webp)
> Infografikk av [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Andre klassifiseringer

Det finnes andre typer logistisk regresjon, blant annet multinomisk og ordinal:

- **Multinomisk**, som innebærer at det finnes mer enn én kategori – «Orange, White, and Striped».
- **Ordinal**, som innebærer ordnede kategorier. Dette er nyttig hvis vi vil ordne resultatene logisk, for eksempel gresskarene våre, som er ordnet etter et begrenset antall størrelser (mini,sm,med,lg,xl,xxl).

![Multinomisk kontra ordinal regresjon](../../../../translated_images/no/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variablene TRENGER IKKE å korrelere

Husk hvordan lineær regresjon fungerte bedre med variabler som korrelerte sterkere? Logistisk regresjon er motsatt – variablene trenger ikke å henge sammen. Det passer for disse dataene, som har nokså svake korrelasjoner.

### Du trenger mye rene data

Logistisk regresjon gir mer nøyaktige resultater hvis du bruker mer data. Det lille datasettet vårt er ikke optimalt for denne oppgaven, så ha det i bakhodet.

[![ML for nybegynnere – Dataanalyse og klargjøring for logistisk regresjon](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klikk på bildet over for en kort videooversikt over klargjøring av data for lineær regresjon

✅ Tenk over hvilke typer data som egner seg godt for logistisk regresjon

## Øvelse – rydd opp i dataene

Rydd først litt opp i dataene ved å fjerne nullverdier og bare velge noen av kolonnene:

1. Legg til følgende kode:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Du kan alltid ta en titt på den nye datarammen din:

    ```python
    pumpkins.info
    ```

### Visualisering – kategoriplott

Nå har du lastet inn [startnotatblokken](./notebook.ipynb) med gresskardata på nytt og ryddet i den slik at datasettet inneholder noen få variabler, blant annet `Color`. La oss visualisere datarammen i notatblokken ved hjelp av et annet bibliotek: [Seaborn](https://seaborn.pydata.org/index.html), som bygger på Matplotlib, som vi brukte tidligere. 

Seaborn har noen smarte måter å visualisere dataene på. Du kan for eksempel sammenligne fordelingen av dataene for hver `Variety` og `Color` i et kategoriplott.

1. Lag et slikt plott ved å bruke `catplot` funksjonen med gresskardataene våre `pumpkins`, og angi en fargetilordning for hver gresskarkategori (oransje eller hvit):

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

    ![Et rutenett med visualiserte data](../../../../translated_images/no/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Forbehandling av data: koding av egenskaper og etiketter
Gresskardatasettet vårt inneholder strengverdier i alle kolonnene. Det er intuitivt for mennesker å arbeide med kategoriske data, men ikke for maskiner. Maskinlæringsalgoritmer fungerer godt med tall. Derfor er koding et svært viktig trinn i forbehandlingen av data, siden det gjør det mulig å gjøre kategoriske data om til numeriske data uten å miste informasjon. God koding bidrar til å bygge en god modell.

Det finnes to hovedtyper kodere for koding av egenskaper:

1. Ordinal koder: egner seg godt for ordinale variabler, som er kategoriske variabler der dataene følger en logisk rekkefølge, slik som `Item Size` kolonnen i datasettet vårt. Den lager en tilordning der hver kategori representeres av et tall, som angir kategoriens rekkefølge i kolonnen.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorisk koder: egner seg godt for nominale variabler, som er kategoriske variabler der dataene ikke følger en logisk rekkefølge, slik som alle egenskapene som er forskjellige fra `Item Size` i datasettet vårt. Dette er en én-av-N-koding, som betyr at hver kategori representeres av en binær kolonne: Den kodede variabelen er lik 1 hvis gresskaret tilhører denne Variety-kategorien, og ellers 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Deretter `ColumnTransformer` brukes til å kombinere flere kodere i ett enkelt trinn og bruke dem på de aktuelle kolonnene.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
For å kode etiketten bruker vi derimot scikit-learn-klassen `LabelEncoder` som er en verktøyklasse for å normalisere etiketter, slik at de bare inneholder verdier mellom 0 og n_classes-1 (her: 0 og 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Når vi har kodet egenskapene og etiketten, kan vi slå dem sammen til en ny dataramme `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Hvilke fordeler er det ved å bruke en ordinal koder for `Item Size` kolonnen?

### Analyser forholdet mellom variabler

Nå som vi har forbehandlet dataene våre, kan vi analysere forholdet mellom egenskapene og etiketten for å få en idé om hvor godt modellen vil kunne forutsi etiketten ut fra egenskapene.
Den beste måten å utføre denne typen analyse på er å plotte dataene. Vi bruker igjen Seaborn-funksjonen `catplot` for å visualisere forholdet mellom `Item Size`,  `Variety` og `Color` i et kategoriplott. For å plotte dataene bedre bruker vi den kodede `Item Size` kolonnen og den ukodede `Variety` kolonnen.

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
![Et catplot av visualiserte data](../../../../translated_images/no/pumpkins_catplot_2.87a354447880b388.webp)

### Bruk et svermdiagram

Siden Color er en binær kategori (White eller Not), krever den en [spesialisert tilnærming](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) til visualisering. Det finnes andre måter å visualisere forholdet mellom denne kategorien og andre variabler på. 

Du kan visualisere variabler side om side med Seaborn-plott.

1. Prøv et «swarm»-plott for å vise verdiers fordeling:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![En sverm av visualiserte data](../../../../translated_images/no/swarm_2.efeacfca536c2b57.webp)

**Vær oppmerksom**: Koden over kan generere en advarsel, siden seaborn ikke klarer å vise så mange datapunkter i et swarm-plott. En mulig løsning er å redusere størrelsen på markøren ved å bruke parameteren «size». Vær imidlertid oppmerksom på at dette påvirker hvor lett plottet er å lese.


> **🧮 Vis meg matematikken**
>
> Logistisk regresjon bygger på konseptet «maksimal sannsynlighet» ved hjelp av [sigmoidfunksjoner](https://wikipedia.org/wiki/Sigmoid_function). En «sigmoidfunksjon» ser ut som en S når den tegnes i et plott. Den tar en verdi og avbilder den til et sted mellom 0 og 1. Kurven kalles også en «logistisk kurve». Formelen ser slik ut:
>
> ![logistisk funksjon](../../../../translated_images/no/sigmoid.8b7ba9d095c789cf.webp)
>
> der sigmoidfunksjonens midtpunkt ligger ved x = 0, L er kurvens maksimale verdi, og k er kurvens bratthet. Hvis funksjonens resultat er større enn 0,5, får den aktuelle etiketten klasse «1» i det binære valget. Hvis ikke klassifiseres den som «0».

## Bygg modellen

Det er overraskende enkelt å bygge en modell for denne binære klassifiseringen i Scikit-learn.

[![ML for nybegynnere – Logistisk regresjon for klassifisering av data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klikk på bildet over for en kort videooversikt over hvordan du bygger en lineær regresjonsmodell

1. Velg variablene du vil bruke i klassifiseringsmodellen, og del opp trenings- og testsettene ved å kalle `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nå kan du trene modellen ved å kalle `fit()` med treningsdataene dine, og skrive ut resultatet:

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

    Ta en titt på resultattavlen til modellen. Den er ikke verst, med tanke på at du bare har rundt 1000 datarader:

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

## Bedre forståelse med en forvekslingsmatrise

Du kan få en rapport med resultater [termer](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) ved å skrive ut elementene over, men du forstår kanskje modellen bedre ved å bruke en [forvekslingsmatrise](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) for å forstå hvordan modellen presterer.

> 🎓 En «[forvekslingsmatrise](https://wikipedia.org/wiki/Confusion_matrix)' (eller «feilmatrise») er en tabell som viser modellens sanne og falske positive og negative resultater, og dermed måler hvor nøyaktige prediksjonene er.

1. For å bruke forvekslingsmatrisen kaller du `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Ta en titt på forvekslingsmatrisen til modellen:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

I Scikit-learn viser radene i forvekslingsmatrisen (akse 0) de faktiske etikettene, og kolonnene viser (akse 1) de predikerte etikettene.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Hva skjer her? La oss si at modellen vår blir bedt om å klassifisere gresskar i to binære kategorier: kategorien «white» og kategorien «not-white».

- Hvis modellen predikerer at et gresskar ikke er hvitt, og det faktisk tilhører kategorien «not-white», kaller vi det en sann negativ prediksjon, vist med tallet øverst til venstre.
- Hvis modellen predikerer at et gresskar er hvitt, og det faktisk tilhører kategorien «not-white», kaller vi det en falsk negativ prediksjon, vist med tallet nederst til venstre. 
- Hvis modellen predikerer at et gresskar ikke er hvitt, og det faktisk tilhører kategorien «white», kaller vi det en falsk positiv prediksjon, vist med tallet øverst til høyre. 
- Hvis modellen predikerer at et gresskar er hvitt, og det faktisk tilhører kategorien «white», kaller vi det en sann positiv prediksjon, vist med tallet nederst til høyre.

Som du kanskje har gjettet, er det best å ha et høyt antall sanne positive og sanne negative prediksjoner, og et lavt antall falske positive og falske negative prediksjoner. Det betyr at modellen presterer bedre.

Hvordan henger forvekslingsmatrisen sammen med presisjon og gjenfinning? Husk at klassifiseringsrapporten som ble skrevet ut over, viste presisjon (0.85) og gjenfinning (0.67).

Presisjon = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Gjenfinning = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ S: Ifølge forvirringsmatrisen, hvordan gjorde modellen det? S: Ikke verst; det er mange sanne negative, men også noen falske negative. 

La oss gå tilbake til begrepene vi så tidligere, ved hjelp av forvirringsmatrisens oversikt over TP/TN og FP/FN:

🎓 Presisjon: TP/(TP + FP) Andelen relevante forekomster blant de hentede forekomstene (f.eks. hvilke etiketter som ble merket riktig)

🎓 Gjenfinning: TP/(TP + FN) Andelen relevante forekomster som ble hentet, uavhengig av om de var merket riktig eller ikke

🎓 F1-poengsum: (2 * presisjon * gjenfinning)/(presisjon + gjenfinning) Et vektet gjennomsnitt av presisjon og gjenfinning, der best er 1 og verst er 0

🎓 Støtte: Antallet forekomster av hver hentede etikett

🎓 Nøyaktighet: (TP + TN)/(TP + TN + FP + FN) Prosentandelen etiketter som ble predikert korrekt for et utvalg.

🎓 Makrogjennomsnitt: Beregningen av gjennomsnittet av måleverdiene for hver etikett uten vekting, uten å ta hensyn til ubalanse mellom etikettene.

🎓 Vektet gjennomsnitt: Beregningen av gjennomsnittet av måleverdiene for hver etikett, der det tas hensyn til ubalanse mellom etikettene ved å vekte dem etter støtteverdien (antallet sanne forekomster for hver etikett).

✅ Kan du tenke deg hvilken måleverdi du bør følge med på hvis du vil at modellen skal redusere antallet falske negative?

## Visualiser ROC-kurven til denne modellen

[![ML for nybegynnere – analyse av logistisk regresjons ytelse med ROC-kurver](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klikk på bildet ovenfor for en kort videooversikt over ROC-kurver

La oss lage enda en visualisering for å se den såkalte «ROC»-kurven:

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

Bruk Matplotlib til å plotte modellens [Receiver Operating Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) eller ROC. ROC-kurver brukes ofte til å få et bilde av klassifikatorens resultater når det gjelder sanne kontra falske positive. «ROC-kurver viser vanligvis sann positiv-rate på Y-aksen og falsk positiv-rate på X-aksen.» Derfor er kurvens bratthet og avstanden mellom midtlinjen og kurven viktig: Du ønsker en kurve som raskt stiger opp og over linjen. I vårt tilfelle er det noen falske positive fra starten av, og deretter stiger linjen ordentlig opp og over:

![ROC](../../../../translated_images/no/ROC_2.777f20cdfc4988ca.webp)

Til slutt bruker du Scikit-learns [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) til å beregne den faktiske «arealet under kurven» (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Resultatet er `0.9749908725812341`. Siden AUC varierer fra 0 til 1, ønsker du en høy poengsum. En modell som predikerer 100 % riktig, vil ha en AUC på 1; i dette tilfellet er modellen _ganske god_. 

I kommende leksjoner om klassifisering lærer du hvordan du kan iterere for å forbedre modellens poengsummer. Men foreløpig: gratulerer! Du har fullført disse leksjonene om regresjon!

---
## 🚀Utfordring

Det er mye mer å utforske når det gjelder logistisk regresjon! Men den beste måten å lære på er å eksperimentere. Finn et datasett som passer for denne typen analyse, og bygg en modell med det. Hva lærer du? Tips: prøv [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) for å finne interessante datasett.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Repetisjon og selvstudium

Les de første sidene av [denne artikkelen fra Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) om noen praktiske bruksområder for logistisk regresjon. Tenk over hvilke oppgaver som passer best for den ene eller den andre typen regresjonsoppgaver vi har studert så langt. Hva vil fungere best?

## Oppgave 

[Prøv denne regresjonsoppgaven på nytt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->