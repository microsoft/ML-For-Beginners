# Logistische regressie om categorieën te voorspellen

![Infographic over logistische versus lineaire regressie](../../../../translated_images/nl/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Deze les is beschikbaar in R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Inleiding

In deze laatste les over regressie bekijken we een van de elementaire _klassieke_ ML-technieken: logistische regressie. Je gebruikt deze techniek om patronen te ontdekken en binaire categorieën te voorspellen. Is dit snoepje chocolade of niet? Is deze ziekte besmettelijk of niet? Kiest deze klant voor dit product of niet? 

In deze les leer je:

- Een nieuwe bibliotheek voor datavisualisatie
- Technieken voor logistische regressie

✅ Verdiep je inzicht in het werken met dit type regressie in deze [leermodule](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Vereiste voorkennis

Nu we met de pompoengegevens hebben gewerkt, kennen we ze goed genoeg om te beseffen dat er één binaire categorie is waarmee we aan de slag kunnen: `Color`.

Laten we een logistisch regressiemodel bouwen om op basis van enkele variabelen te voorspellen _welke kleur een bepaalde pompoen waarschijnlijk heeft_ (oranje 🎃 of wit 👻).

> Waarom hebben we het in een lesgroep over regressie over binaire classificatie? Alleen vanwege het taalgebruik: logistische regressie is [eigenlijk een classificatiemethode](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), zij het een lineair gebaseerde methode. In de volgende lesgroep leer je over andere manieren om gegevens te classificeren.

## De vraag formuleren

Voor onze doeleinden formuleren we dit als een binaire categorie: 'Wit' of 'Niet wit'. Onze dataset bevat ook een categorie 'gestreept', maar daar zijn maar weinig exemplaren van, dus die gebruiken we niet. Die categorie verdwijnt sowieso zodra we de null-waarden uit de dataset verwijderen.

> 🎃 Leuk weetje: witte pompoenen worden soms 'spookpompoenen' genoemd. Ze zijn niet zo makkelijk uit te hollen, dus ze zijn minder populair dan de oranje pompoenen, maar ze zien er wel cool uit! We zouden onze vraag dus ook anders kunnen formuleren: 'Spook' of 'Geen spook'. 👻

## Over logistische regressie

Logistische regressie verschilt op een paar belangrijke punten van lineaire regressie, waarover je eerder hebt geleerd.

[![ML voor beginners - Inzicht in logistische regressie voor machinelearningclassificatie](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Klik op de afbeelding hierboven voor een korte video over logistische regressie.

### Binaire classificatie

Logistische regressie biedt niet dezelfde mogelijkheden als lineaire regressie. De eerste voorspelt een binaire categorie ("wit of niet wit") terwijl de tweede doorlopende waarden kan voorspellen, bijvoorbeeld hoeveel de prijs van een pompoen stijgt op basis van de herkomst en het oogstmoment _hoeveel de prijs ervan zal stijgen_.

![Model voor pompoenclassificatie](../../../../translated_images/nl/pumpkin-classifier.562771f104ad5436.webp)
> Infographic van [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Andere classificaties

Er zijn andere soorten logistische regressie, waaronder multinomiale en ordinale regressie:

- **Multinomiaal**, waarbij er meer dan één categorie is: "Oranje, wit en gestreept".
- **Ordinaal**, waarbij de categorieën geordend zijn. Dit is nuttig als we onze uitkomsten logisch willen rangschikken, zoals onze pompoenen die zijn ingedeeld in een eindig aantal formaten (mini, sm, med, lg, xl, xxl).

![Multinomiale versus ordinale regressie](../../../../translated_images/nl/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variabelen hoeven NIET te correleren

Weet je nog dat lineaire regressie beter werkte met sterker gecorreleerde variabelen? Bij logistische regressie is het omgekeerd: de variabelen hoeven niet op elkaar afgestemd te zijn. Dat komt goed uit voor deze gegevens, die enigszins zwakke correlaties vertonen.

### Je hebt veel schone gegevens nodig

Logistische regressie levert nauwkeurigere resultaten op als je meer gegevens gebruikt. Onze kleine dataset is niet ideaal voor deze taak, dus houd daar rekening mee.

[![ML voor beginners - Gegevensanalyse en -voorbereiding voor logistische regressie](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Klik op de afbeelding hierboven voor een korte video over het voorbereiden van gegevens voor lineaire regressie

✅ Denk na over de soorten gegevens die goed geschikt zouden zijn voor logistische regressie

## Oefening - gegevens opschonen

Maak de gegevens eerst een beetje schoon door null-waarden te verwijderen en slechts enkele kolommen te selecteren:

1. Voeg de volgende code toe:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    Je kunt altijd even naar je nieuwe dataframe kijken:

    ```python
    pumpkins.info
    ```

### Visualisatie - categorische plot

Je hebt inmiddels de [starternotebook](./notebook.ipynb) met pompoengegevens opnieuw geladen en opgeschoond, zodat een dataset met enkele variabelen behouden blijft, waaronder `Color`. Laten we het dataframe in de notebook visualiseren met een andere bibliotheek: [Seaborn](https://seaborn.pydata.org/index.html), gebouwd op Matplotlib, dat we eerder hebben gebruikt. 

Seaborn biedt handige manieren om je gegevens te visualiseren. Je kunt bijvoorbeeld de verdelingen van de gegevens vergelijken voor elke `Variety` en `Color` in een categorische plot.

1. Maak zo'n plot met de `catplot` functie en onze pompoengegevens `pumpkins`, en geef voor elke pompoencategorie een kleurtoewijzing op (oranje of wit):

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

    ![Een raster met gevisualiseerde gegevens](../../../../translated_images/nl/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Gegevens vooraf verwerken: kenmerken en labels coderen
Onze pompoendataset bevat tekenreekswaarden in alle kolommen. Werken met categorische gegevens is intuïtief voor mensen, maar niet voor machines. Machinelearningalgoritmen werken goed met getallen. Daarom is coderen een zeer belangrijke stap in de fase van gegevensvoorbewerking: zo kunnen we categorische gegevens omzetten in numerieke gegevens zonder informatie te verliezen. Met goede codering bouw je een goed model.

Er zijn twee hoofdtypen encoders voor het coderen van kenmerken:

1. Ordinale encoder: deze is geschikt voor ordinale variabelen, oftewel categorische variabelen waarvan de gegevens een logische volgorde hebben, zoals de kolom `Item Size` in onze dataset. Er wordt een toewijzing gemaakt waarbij elke categorie wordt weergegeven door een getal dat overeenkomt met de positie van de categorie in de kolom.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Categorische encoder: deze is geschikt voor nominale variabelen, oftewel categorische variabelen waarvan de gegevens geen logische volgorde hebben, zoals alle kenmerken behalve `Item Size` in onze dataset. Dit is een one-hotcodering, wat betekent dat elke categorie wordt weergegeven door een binaire kolom: de gecodeerde variabele is gelijk aan 1 als de pompoen tot die Variety behoort, en anders aan 0.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
Vervolgens wordt `ColumnTransformer` gebruikt om meerdere encoders in één stap te combineren en ze op de juiste kolommen toe te passen.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
Voor het coderen van het label gebruiken we daarentegen de scikit-learn-klasse `LabelEncoder` ; dit is een hulpprogrammaklasse die labels normaliseert, zodat ze alleen waarden tussen 0 en n_classes-1 (hier: 0 en 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
bevatten. Zodra we de kenmerken en het label hebben gecodeerd, kunnen we ze samenvoegen in een nieuw dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Wat zijn de voordelen van een ordinale encoder voor de kolom `Item Size` ?

### Relaties tussen variabelen analyseren

Nu we onze gegevens vooraf hebben verwerkt, kunnen we de relaties tussen de kenmerken en het label analyseren om een idee te krijgen van hoe goed het model het label kan voorspellen op basis van de kenmerken.
De beste manier om dit soort analyses uit te voeren, is door de gegevens te plotten. We gebruiken opnieuw de Seaborn-functie `catplot` om de relaties tussen `Item Size`,  `Variety` en `Color` in een categorische plot te visualiseren. Om de gegevens beter weer te geven, gebruiken we de gecodeerde kolom `Item Size` en de niet-gecodeerde kolom `Variety` .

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
![Een catplot van gevisualiseerde gegevens](../../../../translated_images/nl/pumpkins_catplot_2.87a354447880b388.webp)

### Gebruik een swarmplot

Omdat Color een binaire categorie is (Wit of niet), is er een ' [gespecialiseerde aanpak](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) voor visualisatie' nodig. Er zijn andere manieren om de relatie tussen deze categorie en andere variabelen te visualiseren. 

Met Seaborn-plots kun je variabelen naast elkaar visualiseren.

1. Probeer een 'swarmplot' om de verdeling van waarden weer te geven:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Een zwerm gevisualiseerde gegevens](../../../../translated_images/nl/swarm_2.efeacfca536c2b57.webp)

**Let op**: de bovenstaande code kan een waarschuwing geven, omdat seaborn zo veel datapunten niet in een swarmplot kan weergeven. Een mogelijke oplossing is om de markergrootte te verkleinen met de parameter 'size'. Houd er wel rekening mee dat dit de leesbaarheid van de plot beïnvloedt.


> **🧮 Laat de wiskunde zien**
>
> Logistische regressie berust op het concept van 'maximale aannemelijkheid' met behulp van [sigmoïdefuncties](https://wikipedia.org/wiki/Sigmoid_function). Een 'sigmoïdefunctie' ziet er in een plot uit als een 'S'. De functie neemt een waarde en zet deze om in een waarde tussen 0 en 1. De curve wordt ook wel een 'logistische curve' genoemd. De formule ziet er als volgt uit:
>
> ![logistische functie](../../../../translated_images/nl/sigmoid.8b7ba9d095c789cf.webp)
>
> waarbij het middelpunt van de sigmoïde zich op x = 0 bevindt, L de maximale waarde van de curve is en k de steilheid van de curve aangeeft. Als de uitkomst van de functie groter is dan 0,5, krijgt het betreffende label klasse '1' van de binaire keuze. Zo niet, dan wordt het geclassificeerd als '0'.

## Bouw je model

In Scikit-learn is het verrassend eenvoudig om een model te bouwen voor deze binaire classificatie.

[![ML voor beginners - Logistische regressie voor gegevensclassificatie](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Klik op de afbeelding hierboven voor een korte video over het bouwen van een lineair regressiemodel

1. Selecteer de variabelen die je in je classificatiemodel wilt gebruiken en splits de trainings- en testsets met `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Je kunt nu je model trainen door `fit()` aan te roepen met je trainingsgegevens en het resultaat af te drukken:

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

    Bekijk het overzicht van je model. Niet slecht, als je bedenkt dat je maar ongeveer 1000 rijen gegevens hebt:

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

## Beter inzicht met een verwarringsmatrix

Je kunt een overzichtsrapport met [termen](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) uit de bovenstaande items afdrukken, maar wellicht begrijp je je model makkelijker met behulp van een [verwarringsmatrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) om te zien hoe goed het model presteert.

> 🎓 Een '[verwarringsmatrix](https://wikipedia.org/wiki/Confusion_matrix)' (of 'foutenmatrix') is een tabel die de juiste en onjuiste positieve en negatieve voorspellingen van je model weergeeft en zo de nauwkeurigheid van de voorspellingen meet.

1. Roep het volgende aan om een verwarringsmatrix te gebruiken `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Bekijk de verwarringsmatrix van je model:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

In Scikit-learn bevatten de rijen van verwarringsmatrices (as 0) de werkelijke labels en de kolommen (as 1) de voorspelde labels.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Wat gebeurt hier? Stel dat ons model pompoenen moet classificeren in twee binaire categorieën: 'wit' en 'niet wit'.

- Als je model een pompoen als niet wit voorspelt en deze in werkelijkheid tot de categorie 'niet wit' behoort, noemen we dat een echt-negatieve voorspelling. Die wordt weergegeven door het getal linksboven.
- Als je model een pompoen als wit voorspelt en deze in werkelijkheid tot de categorie 'niet wit' behoort, noemen we dat een fout-negatieve voorspelling. Die wordt weergegeven door het getal linksonder. 
- Als je model een pompoen als niet wit voorspelt en deze in werkelijkheid tot de categorie 'wit' behoort, noemen we dat een fout-positieve voorspelling. Die wordt weergegeven door het getal rechtsboven. 
- Als je model een pompoen als wit voorspelt en deze in werkelijkheid tot de categorie 'wit' behoort, noemen we dat een echt-positieve voorspelling. Die wordt weergegeven door het getal rechtsonder.

Zoals je misschien al vermoedde, is het beter om meer echt-positieve en echt-negatieve voorspellingen te hebben en minder fout-positieve en fout-negatieve voorspellingen. Dat betekent dat het model beter presteert.

Hoe hangt de verwarringsmatrix samen met precisie en recall? Weet je nog dat het hierboven afgedrukte classificatierapport precisie (0.85) en recall (0.67).

Precisie = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ V: Hoe deed het model het volgens de verwarringsmatrix? A: Niet slecht; er zijn behoorlijk wat echte negatieven, maar ook een paar fout-negatieven. 

Laten we de termen die we eerder zagen nog eens bekijken aan de hand van de weergave in de verwarringsmatrix van TP/TN en FP/FN:

🎓 Precisie: TP/(TP + FP) Het aandeel relevante instanties onder de opgehaalde instanties (bijvoorbeeld welke labels correct waren gelabeld)

🎓 Recall: TP/(TP + FN) Het aandeel relevante instanties dat is opgehaald, ongeacht of het correct was gelabeld

🎓 F1-score: (2 * precisie * recall)/(precisie + recall) Een gewogen gemiddelde van precisie en recall; de beste score is 1 en de slechtste 0

🎓 Ondersteuning: het aantal opgehaalde voorkomens van elk label

🎓 Nauwkeurigheid: (TP + TN)/(TP + TN + FP + FN) Het percentage labels dat voor een steekproef correct is voorspeld.

🎓 Macro-gemiddelde: de berekening van het ongewogen gemiddelde van de meetwaarden voor elk label, zonder rekening te houden met de onbalans tussen labels.

🎓 Gewogen gemiddelde: de berekening van het gemiddelde van de meetwaarden voor elk label, waarbij rekening wordt gehouden met de onbalans tussen labels door ze te wegen op basis van hun ondersteuning (het aantal echte instanties voor elk label).

✅ Kun je bedenken op welke meetwaarde je moet letten als je wilt dat je model het aantal fout-negatieven verlaagt?

## Visualiseer de ROC-curve van dit model

[![ML voor beginners - De prestaties van logistische regressie analyseren met ROC-curven](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Klik op de afbeelding hierboven voor een korte video-uitleg van ROC-curven

Laten we nog een visualisatie maken om de zogenaamde 'ROC'-curve te bekijken:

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

Teken met Matplotlib de [Receiver Operating Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) van het model, oftewel de ROC-curve. ROC-curven worden vaak gebruikt om de uitvoer van een classifier te bekijken in termen van echte versus foutieve positieven. "ROC-curven tonen doorgaans het percentage echte positieven op de Y-as en het percentage foutieve positieven op de X-as." Daarom zijn de steilheid van de curve en de ruimte tussen de middellijn en de curve van belang: je wilt een curve die snel omhooggaat en boven de lijn uitkomt. In ons geval zijn er aanvankelijk foutieve positieven, waarna de lijn netjes omhooggaat en boven de lijn uitkomt:

![ROC](../../../../translated_images/nl/ROC_2.777f20cdfc4988ca.webp)

Gebruik ten slotte de [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) van Scikit-learn om de daadwerkelijke 'Area Under the Curve' te berekenen (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
Het resultaat is `0.9749908725812341`. Aangezien de AUC varieert van 0 tot 1, wil je een hoge score, want een model dat 100% correct voorspelt, heeft een AUC van 1; in dit geval is het model _behoorlijk goed_. 

In toekomstige lessen over classificatie leer je hoe je iteratief de scores van je model kunt verbeteren. Maar voor nu: gefeliciteerd! Je hebt deze lessen over regressie afgerond!

---
## 🚀Uitdaging

Er valt nog veel meer te ontdekken over logistische regressie! Maar experimenteren is de beste manier om te leren. Zoek een dataset die geschikt is voor dit type analyse en bouw er een model mee. Wat leer je ervan? Tip: probeer [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) voor interessante datasets.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Herhaling en zelfstudie

Lees de eerste paar pagina's van [dit artikel van Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) over enkele praktische toepassingen van logistische regressie. Denk na over welke taken beter geschikt zijn voor het ene of het andere type regressietaak dat we tot nu toe hebben bestudeerd. Wat zou het beste werken?

## Opdracht 

[Deze regressie opnieuw proberen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->