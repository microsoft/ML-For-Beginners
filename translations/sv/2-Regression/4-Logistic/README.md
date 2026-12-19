# Logistisk regression för att förutsäga kategorier

![Infografik om logistisk kontra linjär regression](../../../../translated_images/sv/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Den här lektionen finns tillgänglig på R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduktion

I den här sista lektionen om regression, en av de grundläggande _klassiska_ ML-teknikerna ska vi titta närmare på logistisk regression. Du kan använda den här tekniken för att upptäcka mönster och förutsäga binära kategorier. Är det här godiset choklad eller inte? Är den här sjukdomen smittsam eller inte? Kommer den här kunden att välja den här produkten eller inte? 

I den här lektionen får du lära dig:

- Ett nytt bibliotek för datavisualisering
- Tekniker för logistisk regression

✅ Fördjupa dina kunskaper om hur den här typen av regression används i den här [Lärmodulen](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Förkunskaper

Efter att ha arbetat med pumpadatan känner vi den nu tillräckligt väl för att se att det finns en binär kategori som vi kan arbeta med: `Color`.

Låt oss skapa en logistisk regressionsmodell för att förutsäga, utifrån vissa variabler, _vilken färg en viss pumpa sannolikt har_ (orange 🎃 eller vit 👻).

> Varför pratar vi om binär klassificering i en lektionsgrupp om regression? Bara av språkliga bekvämlighetsskäl, eftersom logistisk regression [egentligen är en klassificeringsmetod](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), om än en linjär sådan. I nästa lektionsgrupp får du lära dig om andra sätt att klassificera data.

## Formulera frågan

För våra syften uttrycker vi detta binärt: ”Vit” eller ”Inte vit”. I vår datamängd finns också kategorin ”randig”, men det finns så få förekomster av den att vi inte kommer att använda den. Den försvinner ändå när vi tar bort null-värden från datamängden.

> 🎃 Kul fakta: vita pumpor kallas ibland för ”spökpumpor”. De är inte särskilt lätta att karva i, så de är inte lika populära som de orange, men de ser häftiga ut! Så vi skulle också kunna formulera om frågan till: ”Spöke” eller ”Inte spöke”. 👻

## Om logistisk regression

Logistisk regression skiljer sig från linjär regression, som du har lärt dig om tidigare, på några viktiga sätt.

[![ML för nybörjare – förstå logistisk regression för klassificering med maskininlärning](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av logistisk regression.

### Binär klassificering

Logistisk regression erbjuder inte samma funktioner som linjär regression. Den förstnämnda förutsäger en binär kategori (”vit eller inte vit”) medan den sistnämnda kan förutsäga kontinuerliga värden, till exempel, givet pumpans ursprung och skördetidpunkten, _hur mycket priset kommer att öka_.

![Pumpaklassificeringsmodell](../../../../translated_images/sv/pumpkin-classifier.562771f104ad5436.webp)
> Infografik av [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Andra klassificeringar

Det finns andra typer av logistisk regression, bland annat multinomial och ordinal:

- **Multinomial**, innebär att det finns fler än en kategori – ”orange, vit och randig”.
- **Ordinal**, innebär ordnade kategorier och är användbar om vi vill ordna våra utfall logiskt, som pumporna som är ordnade efter ett begränsat antal storlekar (mini, sm, med, lg, xl, xxl).

![Multinomial kontra ordinal regression](../../../../translated_images/sv/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variabler behöver INTE korrelera

Minns du att linjär regression fungerade bättre med mer korrelerade variabler? För logistisk regression är det tvärtom – variablerna behöver inte stämma överens. Det fungerar bra för de här data som har ganska svaga korrelationer.

### Du behöver mycket ren data

Logistisk regression ger mer exakta resultat om du använder mer data. Vår lilla datamängd är inte optimal för den här uppgiften, så tänk på det.

[![ML för nybörjare – dataanalys och förberedelse för logistisk regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av hur data förbereds för linjär regression

✅ Fundera över vilka typer av data som lämpar sig väl för logistisk regression

## Övning – städa upp data

Rensa först data lite genom att ta bort null-värden och bara välja ut några av kolumnerna:

1. Lägg till följande kod:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Du kan alltid ta en titt på din nya DataFrame:

    ```python
    pumpkins.info
    ```

### Visualisering – kategoriplott

Vid det här laget har du läst in [startanteckningsboken](./notebook.ipynb) med pumpadata igen och rensat den så att en datamängd med några variabler bevaras, bland annat `Color`. Låt oss visualisera DataFrame-objektet i anteckningsboken med ett annat bibliotek: [Seaborn](https://seaborn.pydata.org/index.html), som bygger på Matplotlib, som vi använde tidigare. 

Seaborn erbjuder några smidiga sätt att visualisera data. Du kan till exempel jämföra datafördelningarna för varje `Variety` och `Color` i en kategoriplott.

1. Skapa en sådan plott med hjälp av `catplot` funktionen och våra pumpadata `pumpkins`, och ange en färgmappning för varje pumpakategori (orange eller vit):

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

    ![Ett rutnät med visualiserade data](../../../../translated_images/sv/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Förbehandling av data: kodning av egenskaper och etiketter
Vår pumpadataset innehåller strängvärden i alla kolumner. Människor har lätt att förstå kategoriska data, men det har inte maskiner. Maskininlärningsalgoritmer fungerar bra med tal. Därför är kodning ett mycket viktigt steg i förbehandlingen av data, eftersom den gör det möjligt att omvandla kategoriska data till numeriska data utan att förlora information. Bra kodning leder till en bra modell.

Det finns två huvudsakliga typer av kodare för kodning av egenskaper:

1. Ordinal kodare: passar bra för ordinala variabler, det vill säga kategoriska variabler där data följer en logisk ordning, som `Item Size` kolumnen i vår datamängd. Den skapar en mappning där varje kategori representeras av ett tal som anger kategorins ordning i kolumnen.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Kategorisk kodare: passar bra för nominala variabler, det vill säga kategoriska variabler där data inte följer en logisk ordning, som alla egenskaper utom `Item Size` i vår datamängd. Det är en one-hot-kodning, vilket innebär att varje kategori representeras av en binär kolumn: den kodade variabeln är lika med 1 om pumpan tillhör den sorten och annars 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Därefter `ColumnTransformer` används för att kombinera flera kodare i ett enda steg och tillämpa dem på lämpliga kolumner.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Å andra sidan använder vi scikit-learns `LabelEncoder` klass för att koda etiketten. Det är en hjälparklass som normaliserar etiketter så att de bara innehåller värden mellan 0 och n_classes-1 (här 0 och 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
När vi har kodat egenskaperna och etiketten kan vi slå samman dem till en ny DataFrame `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Vilka är fördelarna med att använda en ordinal kodare för `Item Size` kolumnen?

### Analysera relationer mellan variabler

Nu när vi har förbehandlat data kan vi analysera relationerna mellan egenskaperna och etiketten för att få en uppfattning om hur väl modellen kommer att kunna förutsäga etiketten utifrån egenskaperna.
Det bästa sättet att göra den här typen av analys är att plotta data. Vi använder återigen Seaborns `catplot` funktion för att visualisera relationerna mellan `Item Size`,  `Variety` och `Color` i en kategoriplott. För att plotta data tydligare använder vi den kodade `Item Size` kolumnen och den okodade `Variety` kolumnen.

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
![En catplot med visualiserade data](../../../../translated_images/sv/pumpkins_catplot_2.87a354447880b388.webp)

### Använd en swarm-plot

Eftersom Color är en binär kategori (vit eller inte vit), kräver den ”en [specialiserad metod](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) för visualisering”. Det finns andra sätt att visualisera relationen mellan den här kategorin och andra variabler. 

Du kan visualisera variabler sida vid sida med Seaborn-plotter.

1. Prova en swarm-plot för att visa värdenas fördelning:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![En svärm av visualiserade data](../../../../translated_images/sv/swarm_2.efeacfca536c2b57.webp)

**Se upp**: koden ovan kan ge en varning eftersom Seaborn inte kan visa så många datapunkter i en swarm-plot. En möjlig lösning är att minska markörens storlek med parametern ”size”. Tänk dock på att detta påverkar plottens läsbarhet.


> **🧮 Visa mig matematiken**
>
> Logistisk regression bygger på begreppet ”maximum likelihood” och använder [sigmoidfunktioner](https://wikipedia.org/wiki/Sigmoid_function). En ”sigmoidfunktion” ser ut som ett S i en plott. Den tar ett värde och mappar det till någonstans mellan 0 och 1. Kurvan kallas också logistisk kurva. Formeln ser ut så här:
>
> ![logistisk funktion](../../../../translated_images/sv/sigmoid.8b7ba9d095c789cf.webp)
>
> där sigmoidefunktionens mittpunkt ligger vid x = 0, L är kurvans maximala värde och k anger hur brant kurvan är. Om funktionens utfall är större än 0,5 får den aktuella etiketten klassen ”1” i det binära valet. Annars klassificeras den som ”0”.

## Bygg din modell

Det är förvånansvärt enkelt att bygga en modell för den här typen av binär klassificering i Scikit-learn.

[![ML för nybörjare – logistisk regression för klassificering av data](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klicka på bilden ovan för en kort videogenomgång av hur man bygger en linjär regressionsmodell

1. Välj variablerna som du vill använda i klassificeringsmodellen och dela upp tränings- och testmängderna genom att anropa `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Nu kan du träna modellen genom att anropa `fit()` med träningsdata och skriva ut resultatet:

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

    Ta en titt på modellens resultattavla. Det är inte illa, med tanke på att du bara har omkring 1 000 rader data:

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

## Bättre förståelse med en förväxlingsmatris

Du kan få en resultattavla [med termer](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) genom att skriva ut objekten ovan, men det kan vara lättare att förstå modellen om du använder en [förväxlingsmatris](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) som hjälper oss att förstå hur modellen presterar.

> 🎓 En ”[förväxlingsmatris](https://wikipedia.org/wiki/Confusion_matrix)' (eller ”felmatris”) är en tabell som visar modellens sant respektive falskt positiva och negativa resultat och därmed mäter hur exakta förutsägelserna är.

1. Anropa följande för att använda en förväxlingsmatris: `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Ta en titt på modellens förväxlingsmatris:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

I Scikit-learn är raderna i förväxlingsmatrisen (axel 0) de faktiska etiketterna och kolumnerna (axel 1) de förutsagda etiketterna.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Vad händer här? Säg att vår modell ombeds klassificera pumpor i två binära kategorier: kategorin ”vit” och kategorin ”inte vit”.

- Om modellen förutsäger att en pumpa inte är vit och den i verkligheten tillhör kategorin ”inte vit”, kallar vi det en sann negativ, vilket visas av talet uppe till vänster.
- Om modellen förutsäger att en pumpa är vit och den i verkligheten tillhör kategorin ”inte vit”, kallar vi det en falsk negativ, vilket visas av talet nere till vänster. 
- Om modellen förutsäger att en pumpa inte är vit och den i verkligheten tillhör kategorin ”vit”, kallar vi det en falsk positiv, vilket visas av talet uppe till höger. 
- Om modellen förutsäger att en pumpa är vit och den i verkligheten tillhör kategorin ”vit”, kallar vi det en sann positiv, vilket visas av talet nere till höger.

Som du kanske har gissat är det bättre att ha fler sanna positiva och sanna negativa resultat och färre falska positiva och falska negativa resultat, eftersom det innebär att modellen presterar bättre.

Hur hänger förväxlingsmatrisen ihop med precision och återkallning? Kom ihåg att klassificeringsrapporten ovan visade precision (0.85) och återkallning (0.67).

Precision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Återkallning = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ F: Hur gick det för modellen enligt förväxlingsmatrisen? S: Inte så illa; det finns ett stort antal sant negativa, men också några falskt negativa. 

Låt oss gå tillbaka till termerna vi såg tidigare med hjälp av förväxlingsmatrisens koppling mellan TP,/TN och FP/FN:

🎓 Precision: TP/(TP + FP) Andelen relevanta instanser bland de hämtade instanserna (t.ex. vilka etiketter som klassificerades korrekt)

🎓 Recall: TP/(TP + FN) Andelen relevanta instanser som hämtades, oavsett om de klassificerades korrekt eller inte

🎓 f1-poäng: (2 * precision * recall)/(precision + recall) Ett viktat medelvärde av precision och recall, där 1 är bäst och 0 är sämst

🎓 Support: Antalet förekomster av varje hämtad etikett

🎓 Träffsäkerhet: (TP + TN)/(TP + TN + FP + FN) Andelen etiketter som förutsades korrekt för ett prov.

🎓 Makro medelvärde: Beräkningen av det oviktade medelvärdet av måtten för varje etikett, utan att ta hänsyn till obalans mellan etiketterna.

🎓 Viktat medelvärde: Beräkningen av medelvärdet av måtten för varje etikett, där hänsyn tas till obalans mellan etiketterna genom att vikta dem efter deras support (antalet sanna instanser för varje etikett).

✅ Kan du komma på vilket mått du bör hålla koll på om du vill att modellen ska minska antalet falskt negativa?

## Visualisera ROC-kurvan för den här modellen

[![ML för nybörjare – Analysera logistisk regressions prestanda med ROC-kurvor](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klicka på bilden ovan för en kort videoöversikt av ROC-kurvor

Låt oss göra ytterligare en visualisering för att se den så kallade ”ROC”-kurvan:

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

Rita upp modellens [Receiving Operating Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) eller ROC. ROC-kurvor används ofta för att få en bild av en klassificerares resultat vad gäller sant respektive falskt positiva. ”ROC-kurvor visar vanligtvis sann positiv frekvens på Y-axeln och falsk positiv frekvens på X-axeln.” Därför spelar kurvans branthet och avståndet mellan mittlinjen och kurvan roll: du vill ha en kurva som snabbt går upp och över linjen. I vårt fall finns det falskt positiva till att börja med, och sedan går linjen ordentligt upp och över:

![ROC](../../../../translated_images/sv/ROC_2.777f20cdfc4988ca.webp)

Använd till sist Scikit-learns [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) för att beräkna det faktiska ”Area Under the Curve” (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Resultatet är `0.9749908725812341`. Eftersom AUC varierar från 0 till 1 vill du ha ett högt resultat, eftersom en modell som gör 100 % korrekta förutsägelser får en AUC på 1; i det här fallet är modellen _ganska bra_. 

I kommande lektioner om klassificering får du lära dig hur du kan iterera för att förbättra modellens resultat. Men än så länge, grattis! Du har slutfört de här lektionerna om regression!

---
## 🚀Utmaning

Det finns mycket mer att utforska när det gäller logistisk regression! Men det bästa sättet att lära sig är att experimentera. Hitta en datamängd som lämpar sig för den här typen av analys och bygg en modell med den. Vad lär du dig? Tips: prova [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) för intressanta datamängder.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Repetition och självstudier

Läs de första sidorna i [den här artikeln från Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) om några praktiska användningsområden för logistisk regression. Fundera på vilka uppgifter som passar bättre för den ena eller den andra typen av regression som vi har studerat hittills. Vad skulle fungera bäst?

## Uppgift 

[Gör om den här regressionen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->