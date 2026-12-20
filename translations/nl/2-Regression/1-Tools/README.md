# Aan de slag met Python en Scikit-learn voor regressiemodellen

![Samenvatting van regressies in een sketchnote](../../../../translated_images/nl/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote door [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Deze les is beschikbaar in R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Inleiding

In deze vier lessen ontdek je hoe je regressiemodellen bouwt. We bespreken straks waarvoor deze modellen dienen. Maar voordat je aan de slag gaat, moet je ervoor zorgen dat je de juiste tools klaar hebt staan!

In deze les leer je hoe je:

- Je computer configureert voor lokale machine learning-taken.
- Met Jupyter Notebooks werkt.
- Scikit-learn gebruikt, inclusief de installatie ervan.
- Lineaire regressie verkent met een praktische oefening.

## Installatie en configuratie

[![ML voor beginners - Stel je tools in om Machine Learning-modellen te bouwen](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klik op de afbeelding hierboven voor een korte video waarin je ziet hoe je je computer configureert voor ML.

1. **Python installeren**. Zorg ervoor dat [Python](https://www.python.org/downloads/) op je computer is geïnstalleerd. Je gebruikt Python voor veel data science- en machine learning-taken. Op de meeste computersystemen is Python al geïnstalleerd. Volg voor een stapsgewijze installatie de [Python-tutorial voor Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Voor sommige toepassingen van Python is echter een bepaalde versie van de software nodig, terwijl andere toepassingen een andere versie vereisen. Daarom is het handig om in een [virtuele omgeving](https://docs.python.org/3/library/venv.html).

2. **Visual Studio Code installeren**. Zorg ervoor dat Visual Studio Code op je computer is geïnstalleerd. Volg deze instructies om [Visual Studio Code te installeren](https://code.visualstudio.com/) voor de basisinstallatie. In deze cursus gebruik je Python in Visual Studio Code, dus misschien wil je leren hoe je [Python gebruikt in Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Raak vertrouwd met Python door deze verzameling [leermodules](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Python instellen met Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klik op de afbeelding hierboven voor een video over het gebruik van Python in VS Code.

3. **Scikit-learn installeren**, door [deze instructies](https://scikit-learn.org/stable/install.html)te volgen. Omdat je Python 3 moet gebruiken, raden we aan een virtuele omgeving te gebruiken. Let op: als je deze bibliotheek op een M1 Mac installeert, vind je op de hierboven gelinkte pagina speciale instructies.

1. **Jupyter Notebook installeren**. Je moet het [Jupyter-pakket installeren](https://pypi.org/project/jupyter/).

## Je ML-ontwikkelomgeving

Je gaat **notebooks** gebruiken om je Python-code te ontwikkelen en machine learning-modellen te maken. Dit bestandstype is een veelgebruikt hulpmiddel voor datawetenschappers en is te herkennen aan de bestandsextensie `.ipynb`.

Notebooks zijn een interactieve omgeving waarin ontwikkelaars niet alleen kunnen programmeren, maar ook aantekeningen en documentatie bij de code kunnen schrijven. Dat is erg handig voor experimentele of onderzoeksgerichte projecten.

[![ML voor beginners - Jupyter Notebooks instellen om regressiemodellen te gaan bouwen](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klik op de afbeelding hierboven voor een korte video waarin deze oefening wordt uitgelegd.

### Oefening - werken met een notebook

In deze map vind je het bestand _notebook.ipynb_.

1. Open _notebook.ipynb_ in Visual Studio Code.

   Er wordt een Jupyter-server gestart met Python 3 of hoger. In het notebook vind je gedeelten die je kunt `run`, codefragmenten. Je kunt een codeblok uitvoeren door het pictogram te selecteren dat eruitziet als een afspeelknop.

1. Selecteer het `md` pictogram en voeg wat Markdown toe met de volgende tekst **# Welkom bij je notebook**.

   Voeg vervolgens wat Python-code toe.

1. Typ **print('hello notebook')** in het codeblok.
1. Selecteer de pijl om de code uit te voeren.

   Je zou de afgedrukte tekst moeten zien:

    ```output
    hello notebook
    ```

![VS Code met een geopend notebook](../../../../translated_images/nl/notebook.4a3ee31f396b8832.webp)

Je kunt opmerkingen toevoegen aan je code om het notebook van documentatie te voorzien.

✅ Denk eens na over hoe de werkomgeving van een webontwikkelaar verschilt van die van een datawetenschapper.

## Aan de slag met Scikit-learn

Nu Python is ingesteld in je lokale omgeving en je vertrouwd bent met Jupyter Notebooks, gaan we ook vertrouwd raken met Scikit-learn (spreek het uit als `sci` zoals in `science`). Scikit-learn biedt een [uitgebreide API](https://scikit-learn.org/stable/modules/classes.html#api-ref) waarmee je ML-taken kunt uitvoeren.

Volgens hun [website](https://scikit-learn.org/stable/getting_started.html): "Scikit-learn is een open-source machine learning-bibliotheek die begeleid en onbegeleid leren ondersteunt. De bibliotheek biedt ook verschillende tools voor het aanpassen van modellen, gegevensvoorbewerking, modelselectie en -evaluatie, en allerlei andere hulpprogramma's."

In deze cursus gebruik je Scikit-learn en andere tools om machine learning-modellen te bouwen voor taken die we 'traditionele machine learning' noemen. We hebben neurale netwerken en deep learning bewust buiten beschouwing gelaten, omdat die beter aan bod komen in ons binnenkort te verschijnen lesprogramma 'AI voor beginners'.

Met Scikit-learn kun je eenvoudig modellen bouwen en evalueren voor gebruik. De bibliotheek is voornamelijk gericht op het gebruik van numerieke gegevens en bevat verschillende kant-en-klare datasets die je als leermateriaal kunt gebruiken. Ook zijn er vooraf gebouwde modellen waarmee studenten kunnen oefenen. Laten we eens kijken hoe je vooraf verpakte gegevens laadt en een ingebouwde schatter gebruikt om met Scikit-learn je eerste ML-model te maken op basis van enkele eenvoudige gegevens.

## Oefening - je eerste Scikit-learn-notebook

> Deze tutorial is geïnspireerd op het [voorbeeld van lineaire regressie](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) op de website van Scikit-learn.


[![ML voor beginners - Je eerste lineaire-regressieproject in Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klik op de afbeelding hierboven voor een korte video waarin deze oefening wordt uitgelegd.

In het _notebook.ipynb_ bestand bij deze les verwijder je alle cellen door op het pictogram van de prullenbak te klikken.

In dit gedeelte werk je met een kleine dataset over diabetes die in Scikit-learn is opgenomen voor leerdoeleinden. Stel dat je een behandeling voor patiënten met diabetes wilt testen. Machine learning-modellen kunnen je helpen bepalen welke patiënten waarschijnlijk beter op de behandeling reageren, op basis van combinaties van variabelen. Zelfs een heel eenvoudig regressiemodel kan, wanneer je het visualiseert, informatie laten zien over variabelen die je kunnen helpen bij het organiseren van theoretische klinische onderzoeken.

✅ Er zijn veel soorten regressiemethoden. Welke je kiest, hangt af van het antwoord dat je zoekt. Als je de waarschijnlijke lengte wilt voorspellen van iemand van een bepaalde leeftijd, gebruik je lineaire regressie, omdat je op zoek bent naar een **numerieke waarde**. Als je wilt ontdekken of een bepaald type keuken als veganistisch moet worden beschouwd, zoek je naar een **categorie-indeling** en gebruik je dus logistische regressie. Later leer je meer over logistische regressie. Denk eens na over vragen die je aan gegevens kunt stellen en over welke van deze methoden daarvoor het meest geschikt is.

Laten we aan de slag gaan met deze taak.

### Bibliotheken importeren

Voor deze taak importeren we enkele bibliotheken:

- **matplotlib**. Dit is een handig [hulpmiddel om grafieken te maken](https://matplotlib.org/) en we gebruiken het om een lijngrafiek te maken.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) is een handige bibliotheek voor het verwerken van numerieke gegevens in Python.
- **sklearn**. Dit is de [Scikit-learn-](https://scikit-learn.org/stable/user_guide.html) bibliotheek.

Importeer enkele bibliotheken die je bij je taken helpen.

1. Voeg de imports toe door de volgende code te typen:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Hierboven importeer je `matplotlib`, `numpy` en importeer je `datasets`, `linear_model` en `model_selection` uit `sklearn`. `model_selection` wordt gebruikt om gegevens op te splitsen in trainings- en testsets.

### De diabetesdataset

De ingebouwde [diabetesdataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) bevat 442 diabetesgerelateerde gegevensvoorbeelden met 10 kenmerkvariabelen, waaronder:

- age: leeftijd in jaren
- bmi: body mass index
- bp: gemiddelde bloeddruk
- s1 tc: T-cellen (een type witte bloedcellen)

✅ Deze dataset bevat 'sex' als kenmerkvariabele, wat belangrijk is voor onderzoek naar diabetes. Veel medische datasets bevatten dit soort binaire classificatie. Denk eens na over hoe dergelijke indelingen bepaalde delen van de bevolking van behandelingen kunnen uitsluiten.

Laad nu de gegevens X en y.

> 🎓 Onthoud dat dit begeleid leren is en dat we een benoemd doel, 'y', nodig hebben.

Laad de diabetesdataset in een nieuwe codecel door `load_diabetes()`aan te roepen. De invoer `return_X_y=True` geeft aan dat `X` een gegevensmatrix is en dat `y` het regressiedoel is.

1. Voeg enkele printopdrachten toe om de vorm van de gegevensmatrix en het eerste element ervan weer te geven:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    De respons die je terugkrijgt, is een tuple. Je wijst de eerste twee waarden van de tuple toe aan `X` en `y` respectievelijk. Lees meer [over tuples](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Denk eens na over de relatie tussen de gegevens en het regressiedoel. Lineaire regressie voorspelt verbanden tussen kenmerk X en doelvariabele y. Kun je het [doel](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) voor de diabetesdataset in de documentatie vinden? Wat laat deze dataset zien, gezien dat doel?

2. Selecteer vervolgens een deel van deze dataset om weer te geven door de derde kolom van de dataset te selecteren. Dit doe je met de `:` operator om alle rijen te selecteren, en vervolgens selecteer je de derde kolom met de index (2). Je kunt de gegevens ook omvormen tot een 2D-array, zoals vereist voor het weergeven, met `reshape(n_rows, n_columns)`. Als een van de parameters -1 is, wordt de bijbehorende dimensie automatisch berekend.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Geef de gegevens op elk gewenst moment weer om de vorm ervan te controleren.

3. Nu je de gegevens klaar hebt om weer te geven, kun je nagaan of een machine kan helpen een logische scheiding tussen de getallen in deze dataset te bepalen. Hiervoor moet je zowel de gegevens (X) als het doel (y) opsplitsen in test- en trainingssets. Scikit-learn biedt hiervoor een eenvoudige methode; je kunt je testgegevens op een bepaald punt opsplitsen.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nu ben je klaar om je model te trainen! Laad het lineaire-regressiemodel en train het met je trainingssets X en y, met behulp van `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` is een functie die je in veel ML-bibliotheken tegenkomt, zoals TensorFlow

5. Maak vervolgens een voorspelling met de testgegevens, met behulp van de functie `predict()`. Hiermee teken je de lijn tussen de gegevensgroepen

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nu is het tijd om de gegevens in een grafiek weer te geven. Matplotlib is hiervoor een heel handig hulpmiddel. Maak een spreidingsdiagram van alle testgegevens X en y en gebruik de voorspelling om op de meest geschikte plek een lijn te tekenen tussen de gegevensgroepen van het model.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![een spreidingsdiagram met gegevenspunten over diabetes](../../../../translated_images/nl/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Denk eens na over wat hier gebeurt. Er loopt een rechte lijn door veel kleine gegevenspunten, maar wat doet die precies? Zie je hoe je deze lijn kunt gebruiken om te voorspellen waar een nieuw, nog niet waargenomen gegevenspunt ten opzichte van de y-as in de grafiek terechtkomt? Probeer in woorden uit te leggen waarvoor dit model in de praktijk kan worden gebruikt.

Gefeliciteerd, je hebt je eerste lineaire-regressiemodel gebouwd, er een voorspelling mee gemaakt en die in een grafiek weergegeven!

---
## 🚀Uitdaging

Geef een andere variabele uit deze dataset weer. Hint: pas deze regel aan: `X = X[:,2]`. Wat kun je, gezien het doel van deze dataset, ontdekken over het verloop van diabetes als ziekte?
## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Herhaling en zelfstudie

In deze tutorial heb je met eenvoudige lineaire regressie gewerkt, in plaats van met univariate of meervoudige lineaire regressie. Lees iets over de verschillen tussen deze methoden of bekijk [deze video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Lees meer over het concept regressie en bedenk wat voor soort vragen met deze techniek kunnen worden beantwoord. Volg deze [handleiding](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) om je begrip te verdiepen.

## Opdracht

[Een andere dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->