# Kom godt i gang med Python og Scikit-learn til regressionsmodeller

![Oversigt over regressioner i en sketchnote](../../../../translated_images/da/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote af [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Denne lektion er tilgængelig i R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduktion

I disse fire lektioner lærer du at bygge regressionsmodeller. Vi taler snart om, hvad de bruges til. Men inden du går i gang, skal du sikre dig, at du har de rette værktøjer til at begynde processen!

I denne lektion lærer du at:

- Konfigurere din computer til lokale maskinlæringsopgaver.
- Arbejde med Jupyter Notebooks.
- Bruge Scikit-learn, herunder installere det.
- Udforske lineær regression med en praktisk øvelse.

## Installationer og konfigurationer

[![ML for begyndere - Gør dine værktøjer klar til at bygge maskinlæringsmodeller](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klik på billedet ovenfor for at se en kort video, der gennemgår konfigurationen af din computer til ML.

1. **Installér Python**. Sørg for, at [Python](https://www.python.org/downloads/) er installeret på din computer. Du kommer til at bruge Python til mange opgaver inden for datavidenskab og maskinlæring. De fleste computersystemer har allerede Python installeret. Følg [Python-vejledningen til Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Nogle anvendelser af Python kræver dog én version af softwaren, mens andre kræver en anden version. Derfor er det nyttigt at arbejde i et [virtuelt miljø](https://docs.python.org/3/library/venv.html).

2. **Installér Visual Studio Code**. Sørg for, at Visual Studio Code er installeret på din computer. Følg denne vejledning for at [installere Visual Studio Code](https://code.visualstudio.com/) med grundinstallationen. Du skal bruge Python i Visual Studio Code på dette kursus, så du kan med fordel lære, hvordan du [bruger Python i Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Bliv fortrolig med Python ved at gennemgå denne samling af [læringsmoduler](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Konfigurér Python med Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klik på billedet ovenfor for at se en video om brug af Python i VS Code.

3. **Installér Scikit-learn**, ved at følge [disse instruktioner](https://scikit-learn.org/stable/install.html). Da du skal sikre dig, at du bruger Python 3, anbefales det, at du bruger et virtuelt miljø. Bemærk: Hvis du installerer dette bibliotek på en M1 Mac, finder du særlige instruktioner på den side, der er linket til ovenfor.

1. **Installér Jupyter Notebook**. Du skal [installere Jupyter-pakken](https://pypi.org/project/jupyter/).

## Dit ML-udviklingsmiljø

Du skal bruge **notesbøger** til at udvikle din Python-kode og oprette maskinlæringsmodeller. Denne type fil er et almindeligt værktøj for dataloger, og filerne kan genkendes på deres suffiks eller filtypenavn `.ipynb`.

Notesbøger er et interaktivt miljø, hvor udvikleren både kan skrive kode og tilføje noter og dokumentation omkring koden, hvilket er ganske nyttigt til eksperimentelle eller forskningsorienterede projekter.

[![ML for begyndere - Konfigurér Jupyter Notebooks, så du kan begynde at bygge regressionsmodeller](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klik på billedet ovenfor for at se en kort video, der gennemgår denne øvelse.

### Øvelse - arbejd med en notesbog

I denne mappe finder du filen _notebook.ipynb_.

1. Åbn _notebook.ipynb_ i Visual Studio Code.

   En Jupyter-server starter med Python 3+ kørende. I notesbogen finder du områder, der kan være `run`, kodestykker. Du kan køre en kodeblok ved at vælge ikonet, der ligner en afspilningsknap.

1. Vælg `md` ikonet, og tilføj lidt Markdown og følgende tekst **# Velkommen til din notesbog**.

   Tilføj derefter noget Python-kode.

1. Skriv **print('hello notebook')** i kodeblokken.
1. Vælg pilen for at køre koden.

   Du bør se den udskrevne tekst:

    ```output
    hello notebook
    ```

![VS Code med en åben notesbog](../../../../translated_images/da/notebook.4a3ee31f396b8832.webp)

Du kan flette kommentarer ind mellem koden for at dokumentere notesbogen.

✅ Tænk et øjeblik over, hvor forskelligt en webudviklers arbejdsmiljø er fra en datalogers.

## Kom godt i gang med Scikit-learn

Nu hvor Python er sat op i dit lokale miljø, og du er fortrolig med Jupyter Notebooks, kan vi blive lige så fortrolige med Scikit-learn (udtales `sci` som `science`). Scikit-learn har et [omfattende API](https://scikit-learn.org/stable/modules/classes.html#api-ref) til at hjælpe dig med at udføre ML-opgaver.

Ifølge deres [websted](https://scikit-learn.org/stable/getting_started.html), »Scikit-learn er et open source-bibliotek til maskinlæring, der understøtter både superviseret og usuperviseret læring. Det indeholder også forskellige værktøjer til modeltilpasning, forbehandling af data, modeludvælgelse og -evaluering samt mange andre hjælpefunktioner.«

På dette kursus bruger du Scikit-learn og andre værktøjer til at bygge maskinlæringsmodeller, der udfører det, vi kalder »traditionelle maskinlæringsopgaver«. Vi har bevidst undgået neurale netværk og deep learning, da de dækkes bedre i vores kommende pensum »AI for begyndere«.

Scikit-learn gør det nemt at bygge modeller og evaluere dem med henblik på brug. Biblioteket fokuserer primært på brug af numeriske data og indeholder flere færdige datasæt, der kan bruges som læringsværktøjer. Det indeholder også præbyggede modeller, som studerende kan afprøve. Lad os udforske processen med at indlæse færdigpakkede data og bruge en indbygget estimator til at oprette din første ML-model med Scikit-learn og nogle grundlæggende data.

## Øvelse - din første Scikit-learn-notesbog

> Denne vejledning er inspireret af [eksemplet på lineær regression](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) på Scikit-learns websted.


[![ML for begyndere - Dit første projekt med lineær regression i Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klik på billedet ovenfor for at se en kort video, der gennemgår denne øvelse.

I den _notebook.ipynb_ fil, der hører til denne lektion, skal du rydde alle celler ved at trykke på ikonet med »papirkurven«.

I dette afsnit arbejder du med et lille datasæt om diabetes, der er indbygget i Scikit-learn til læringsformål. Forestil dig, at du vil teste en behandling for diabetespatienter. Maskinlæringsmodeller kan måske hjælpe dig med at finde ud af, hvilke patienter der ville reagere bedre på behandlingen ud fra kombinationer af variabler. Selv en helt grundlæggende regressionsmodel kan, når den visualiseres, vise oplysninger om variabler, som kan hjælpe dig med at tilrettelægge dine teoretiske kliniske forsøg.

✅ Der findes mange typer regressionsmetoder, og hvilken du vælger, afhænger af det svar, du leder efter. Hvis du vil forudsige den sandsynlige højde for en person med en bestemt alder, skal du bruge lineær regression, da du søger efter en **numerisk værdi**. Hvis du vil finde ud af, om en type køkken bør betragtes som vegansk eller ej, leder du efter en **kategoritildeling** og skal derfor bruge logistisk regression. Du lærer mere om logistisk regression senere. Tænk lidt over nogle spørgsmål, du kan stille til data, og hvilke af disse metoder der ville være mest passende.

Lad os komme i gang med opgaven.

### Importér biblioteker

Til denne opgave importerer vi nogle biblioteker:

- **matplotlib**. Det er et nyttigt [værktøj til diagrammer](https://matplotlib.org/) som vi bruger til at oprette et linjediagram.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) er et nyttigt bibliotek til håndtering af numeriske data i Python.
- **sklearn**. Dette er [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) -biblioteket.

Importér nogle biblioteker, der kan hjælpe dig med opgaverne.

1. Tilføj importer ved at skrive følgende kode:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ovenfor importerer du `matplotlib`, `numpy` og du importerer `datasets`, `linear_model` og `model_selection` fra `sklearn`. `model_selection` bruges til at opdele data i trænings- og testsæt.

### Diabetesdatasættet

Det indbyggede [diabetesdatasæt](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) indeholder 442 datapunkter om diabetes med 10 egenskabsvariabler, hvoraf nogle er:

- age: alder i år
- bmi: kropsmasseindeks
- bp: gennemsnitligt blodtryk
- s1 tc: T-celler (en type hvide blodlegemer)

✅ Dette datasæt indeholder begrebet »køn« som en egenskabsvariabel, der er vigtig i forskning om diabetes. Mange medicinske datasæt indeholder denne type binære klassifikation. Tænk lidt over, hvordan kategoriseringer som denne kan udelukke visse dele af befolkningen fra behandlinger.

Indlæs nu X- og y-dataene.

> 🎓 Husk, at dette er superviseret læring, og at vi skal have et navngivet »y«-mål.

Indlæs diabetesdatasættet i en ny kodecelle ved at kalde `load_diabetes()`. Inputtet `return_X_y=True` angiver, at `X` vil være en datamatrix, og at `y` vil være regressionsmålet.

1. Tilføj nogle print-kommandoer for at vise datamatrixens form og dens første element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Det, du får tilbage som svar, er en tuple. Du tildeler de to første værdier fra tuplen til `X` og `y` henholdsvis. Læs mere [om tupler](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Tænk lidt over forholdet mellem dataene og regressionsmålet. Lineær regression forudsiger relationer mellem egenskabsvariablen X og målvariablen y. Kan du finde [målet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) for diabetesdatasættet i dokumentationen? Hvad viser dette datasæt, når man ser på dette mål?

2. Vælg derefter en del af datasættet, der skal afbildes, ved at vælge datasættets tredje kolonne. Det kan du gøre ved at bruge `:` operatoren til at vælge alle rækker og derefter vælge den tredje kolonne med indekset (2). Du kan også omforme dataene til et 2D-array - som krævet til afbildning - ved at bruge `reshape(n_rows, n_columns)`. Hvis en af parametrene er -1, beregnes den tilsvarende dimension automatisk.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Udskriv dataene når som helst for at kontrollere deres form.

3. Nu hvor du har data klar til at blive afbildet, kan du se, om en maskine kan hjælpe med at finde en logisk opdeling af tallene i dette datasæt. Det gør du ved at opdele både dataene (X) og målet (y) i test- og træningssæt. Scikit-learn har en enkel måde at gøre dette på; du kan opdele dine testdata ved et bestemt punkt.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nu er du klar til at træne din model! Indlæs den lineære regressionsmodel, og træn den med dine X- og y-træningssæt ved hjælp af `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` er en funktion, du vil se i mange ML-biblioteker som TensorFlow

5. Opret derefter en forudsigelse ved hjælp af testdata og funktionen `predict()`. Den bruges til at tegne linjen mellem datagrupperne

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nu er det tid til at vise dataene i et diagram. Matplotlib er et meget nyttigt værktøj til denne opgave. Opret et punktdiagram med alle X- og y-testdataene, og brug forudsigelsen til at tegne en linje på det mest passende sted mellem modellens datagrupper.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![et punktdiagram, der viser datapunkter om diabetes](../../../../translated_images/da/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Tænk lidt over, hvad der foregår her. En lige linje går gennem mange små datapunkter, men hvad gør den egentlig? Kan du se, hvordan du kan bruge denne linje til at forudsige, hvor et nyt, ukendt datapunkt bør placeres i forhold til diagrammets y-akse? Prøv at sætte ord på modellens praktiske anvendelse.

Tillykke, du har bygget din første lineære regressionsmodel, lavet en forudsigelse med den og vist den i et diagram!

---
## 🚀Udfordring

Afbild en anden variabel fra dette datasæt. Tip: Redigér denne linje: `X = X[:,2]`. Hvad kan du udlede om udviklingen af diabetes som sygdom ud fra målet for dette datasæt?
## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Gennemgang og selvstudium

I denne vejledning arbejdede du med simpel lineær regression frem for univariat eller multipel lineær regression. Læs lidt om forskellene mellem disse metoder, eller se [denne video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Læs mere om begrebet regression, og tænk over, hvilke typer spørgsmål der kan besvares med denne teknik. Tag denne [vejledning](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) for at uddybe din forståelse.

## Opgave

[Et andet datasæt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->