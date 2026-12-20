# Kom i gang med Python og Scikit-learn for regresjonsmodeller

![Sammendrag av regresjoner i et skissenotat](../../../../translated_images/no/ml-regression.4e4f70e3b3ed446e.webp)

> Skissenotat av [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Denne leksjonen er tilgjengelig i R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduksjon

I disse fire leksjonene lærer du hvordan du bygger regresjonsmodeller. Vi skal snart snakke om hva de brukes til. Men før du gjør noe annet, må du sørge for at du har de riktige verktøyene på plass for å komme i gang!

I denne leksjonen lærer du hvordan du kan:

- Konfigurere datamaskinen for lokale maskinlæringsoppgaver.
- Jobbe med Jupyter Notebooks.
- Bruke Scikit-learn, inkludert installasjon.
- Utforske lineær regresjon med en praktisk øvelse.

## Installasjoner og konfigurasjoner

[![Maskinlæring for nybegynnere – konfigurer verktøyene dine slik at du er klar til å bygge maskinlæringsmodeller](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klikk på bildet ovenfor for å se en kort video som viser hvordan du konfigurerer datamaskinen for maskinlæring.

1. **Installer Python**. Sørg for at [Python](https://www.python.org/downloads/) er installert på datamaskinen din. Du kommer til å bruke Python til mange oppgaver innen datavitenskap og maskinlæring. De fleste datasystemer har allerede Python installert. Følg [Python-veiledningen for Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Noen bruksområder for Python krever imidlertid én versjon av programvaren, mens andre krever en annen versjon. Derfor er det nyttig å jobbe i et [virtuelt miljø](https://docs.python.org/3/library/venv.html).

2. **Installer Visual Studio Code**. Sørg for at Visual Studio Code er installert på datamaskinen din. Følg disse instruksjonene for å [installere Visual Studio Code](https://code.visualstudio.com/) med grunnleggende installasjon. I dette kurset skal du bruke Python i Visual Studio Code, så du vil kanskje lære hvordan du kan [bruke Python i Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Bli trygg på Python ved å gå gjennom denne samlingen av [læringsmoduler](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Konfigurer Python med Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klikk på bildet ovenfor for å se en video om bruk av Python i VS Code.

3. **Installer Scikit-learn**, ved å følge [disse instruksjonene](https://scikit-learn.org/stable/install.html). Siden du må sørge for å bruke Python 3, anbefales det at du bruker et virtuelt miljø. Merk at hvis du installerer dette biblioteket på en M1 Mac, finner du egne instruksjoner på siden det er lenket til ovenfor.

1. **Installer Jupyter Notebook**. Du må [installere Jupyter-pakken](https://pypi.org/project/jupyter/).

## Utviklingsmiljøet ditt for maskinlæring

Du skal bruke **notatbøker** til å utvikle Python-koden din og lage maskinlæringsmodeller. Denne filtypen er et vanlig verktøy for dataforskere, og filene kan gjenkjennes på suffikset eller filtypen `.ipynb`.

Notatbøker er et interaktivt miljø der utvikleren både kan skrive kode, legge til notater og dokumentere koden. Dette er svært nyttig for prosjekter som er eksperimentelle eller forskningsorienterte.

[![Maskinlæring for nybegynnere – konfigurer Jupyter Notebooks for å begynne å bygge regresjonsmodeller](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klikk på bildet ovenfor for å se en kort video som går gjennom denne øvelsen.

### Øvelse – jobb med en notatbok

I denne mappen finner du filen _notebook.ipynb_.

1. Åpne _notebook.ipynb_ i Visual Studio Code.

   En Jupyter-server starter med Python 3+ kjørende. I notatboken finner du områder som kan `run`, kodebiter. Du kan kjøre en kodeblokk ved å velge ikonet som ser ut som en avspillingsknapp.

1. Velg `md` ikonet, og legg til litt Markdown samt følgende tekst **# Velkommen til notatboken din**.

   Legg deretter til litt Python-kode.

1. Skriv **print('hello notebook')** i kodeblokken.
1. Velg pilen for å kjøre koden.

   Du skal se den utskrevne teksten:

    ```output
    hello notebook
    ```

![VS Code med en åpen notatbok](../../../../translated_images/no/notebook.4a3ee31f396b8832.webp)

Du kan flette inn kommentarer i koden for å dokumentere notatboken underveis.

✅ Tenk litt over hvor forskjellig arbeidsmiljøet til en webutvikler er fra arbeidsmiljøet til en dataforsker.

## Kom i gang med Scikit-learn

Nå som Python er konfigurert i ditt lokale miljø, og du er komfortabel med Jupyter Notebooks, skal vi bli like godt kjent med Scikit-learn (uttales `sci` som `science`). Scikit-learn tilbyr et [omfattende API](https://scikit-learn.org/stable/modules/classes.html#api-ref) som hjelper deg med å utføre maskinlæringsoppgaver.

Ifølge [nettstedet deres](https://scikit-learn.org/stable/getting_started.html), «Scikit-learn er et åpen kildekode-bibliotek for maskinlæring som støtter veiledet og ikke-veiledet læring. Det tilbyr også ulike verktøy for tilpasning av modeller, forhåndsbehandling av data, modellvalg og evaluering, samt mange andre hjelpemidler.»

I dette kurset skal du bruke Scikit-learn og andre verktøy til å bygge maskinlæringsmodeller for oppgaver vi kaller «tradisjonell maskinlæring». Vi har bevisst utelatt nevrale nettverk og dyp læring, ettersom disse dekkes bedre i det kommende læreplanopplegget vårt «AI for Beginners».

Scikit-learn gjør det enkelt å bygge modeller og evaluere dem for bruk. Biblioteket fokuserer først og fremst på bruk av numeriske data og inneholder flere ferdiglagde datasett som kan brukes som læringsverktøy. Det har også forhåndsbygde modeller som studenter kan prøve. La oss utforske hvordan du laster inn ferdigpakkede data og bruker en innebygd estimator til å lage din første maskinlæringsmodell med Scikit-learn og noen enkle data.

## Øvelse – din første Scikit-learn-notatbok

> Denne veiledningen er inspirert av [eksempelet på lineær regresjon](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) på Scikit-learns nettsted.


[![Maskinlæring for nybegynnere – ditt første prosjekt med lineær regresjon i Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klikk på bildet ovenfor for å se en kort video som går gjennom denne øvelsen.

I _notebook.ipynb_ filen som hører til denne leksjonen, fjerner du alle cellene ved å trykke på søppelbøtteikonet.

I denne delen skal du jobbe med et lite datasett om diabetes som er innebygd i Scikit-learn for læringsformål. Tenk deg at du ønsker å teste en behandling for diabetikere. Maskinlæringsmodeller kan hjelpe deg med å finne ut hvilke pasienter som vil ha best effekt av behandlingen, basert på kombinasjoner av variabler. Selv en helt enkel regresjonsmodell kan, når den visualiseres, vise informasjon om variabler som kan hjelpe deg med å organisere teoretiske kliniske forsøk.

✅ Det finnes mange typer regresjonsmetoder, og hvilken du velger, avhenger av hva du ønsker å finne ut. Hvis du vil forutsi sannsynlig høyde for en person med en gitt alder, bruker du lineær regresjon, siden du prøver å finne en **numerisk verdi**. Hvis du vil finne ut om en type mat bør regnes som vegansk eller ikke, er du ute etter en **kategoritildeling** og da bruker du logistisk regresjon. Du lærer mer om logistisk regresjon senere. Tenk litt over hvilke spørsmål du kan stille til dataene, og hvilken av disse metodene som passer best.

La oss komme i gang med denne oppgaven.

### Importer biblioteker

I denne oppgaven skal vi importere noen biblioteker:

- **matplotlib**. Det er et nyttig [verktøy for plotting](https://matplotlib.org/) som vi skal bruke til å lage et linjediagram.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) er et nyttig bibliotek for håndtering av numeriske data i Python.
- **sklearn**. Dette er [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) biblioteket.

Importer noen biblioteker som kan hjelpe deg med oppgavene.

1. Legg til importene ved å skrive følgende kode:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ovenfor importerer du `matplotlib`, `numpy` og du importerer `datasets`, `linear_model` og `model_selection` fra `sklearn`. `model_selection` brukes til å dele data inn i trenings- og testsett.

### Diabetesdatasettet

Det innebygde [diabetesdatasettet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) inneholder 442 datapunkter om diabetes med 10 variabler, deriblant:

- age: alder i år
- bmi: kroppsmasseindeks
- bp: gjennomsnittlig blodtrykk
- s1 tc: T-celler (en type hvite blodceller)

✅ Dette datasettet bruker «sex» (kjønn) som en variabel som er viktig for forskning på diabetes. Mange medisinske datasett inkluderer denne typen binær klassifisering. Tenk litt over hvordan kategoriseringer som dette kan føre til at enkelte deler av befolkningen blir utelatt fra behandlinger.

Last nå inn X- og y-dataene.

> 🎓 Husk at dette er veiledet læring, og at vi trenger et navngitt mål «y».

I en ny kodecelle laster du inn diabetesdatasettet ved å kalle `load_diabetes()`. Inndataene `return_X_y=True` angir at `X` skal være en datamatrise, og `y` skal være regresjonsmålet.

1. Legg til noen utskriftskommandoer for å vise formen på datamatrisen og det første elementet:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Svaret du får tilbake, er en tuppel. Du tilordner de to første verdiene i tuppelen til `X` og `y` henholdsvis. Finn ut mer [om tupler](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Tenk litt over forholdet mellom dataene og regresjonsmålet. Lineær regresjon forutsier sammenhenger mellom egenskapen X og målvariabelen y. Kan du finne [målet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) for diabetesdatasettet i dokumentasjonen? Hva viser dette datasettet, gitt dette målet?

2. Velg deretter en del av dette datasettet som skal plottes, ved å velge den tredje kolonnen. Dette kan du gjøre ved å bruke `:` operatoren for å velge alle radene, og deretter velge den tredje kolonnen med indeksen (2). Du kan også omforme dataene til en todimensjonal matrise – slik det kreves for plotting – ved å bruke `reshape(n_rows, n_columns)`. Hvis en av parameterne er -1, beregnes den tilsvarende dimensjonen automatisk.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Skriv ut dataene når som helst for å kontrollere formen deres.

3. Nå som du har data som er klare til å plottes, kan du undersøke om en maskin kan bidra til å finne et logisk skille mellom tallene i dette datasettet. For å gjøre dette må du dele både dataene (X) og målet (y) inn i test- og treningssett. Scikit-learn tilbyr en enkel måte å gjøre dette på; du kan dele testdataene ved et gitt punkt.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nå er du klar til å trene modellen! Last inn den lineære regresjonsmodellen og tren den med treningssettene dine for X og y ved hjelp av `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` er en funksjon du vil finne i mange maskinlæringsbiblioteker, for eksempel TensorFlow

5. Opprett deretter en prediksjon ved hjelp av testdataene og funksjonen `predict()`. Dette skal brukes til å tegne linjen mellom datagruppene

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nå er det på tide å vise dataene i et plott. Matplotlib er et svært nyttig verktøy til denne oppgaven. Lag et spredningsdiagram av alle testdataene for X og y, og bruk prediksjonen til å tegne en linje på det mest passende stedet, mellom modellens datagrupper.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![et spredningsdiagram som viser datapunkter om diabetes](../../../../translated_images/no/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Tenk litt over hva som skjer her. En rett linje går gjennom mange små datapunkter, men hva gjør den egentlig? Ser du hvordan du kan bruke denne linjen til å forutsi hvor et nytt, ukjent datapunkt bør plasseres i forhold til plottets y-akse? Prøv å beskrive den praktiske bruken av denne modellen med egne ord.

Gratulerer! Du har bygd din første lineære regresjonsmodell, laget en prediksjon med den og vist den i et plott!

---
## 🚀Utfordring

Plott en annen variabel fra dette datasettet. Tips: rediger denne linjen: `X = X[:,2]`. Gitt målet for dette datasettet, hva kan du finne ut om utviklingen av diabetes som sykdom?
## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Repetisjon og selvstudium

I denne veiledningen jobbet du med enkel lineær regresjon, ikke univariat eller multippel lineær regresjon. Les litt om forskjellene mellom disse metodene, eller se på [denne videoen](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Les mer om regresjonsbegrepet, og tenk over hvilke typer spørsmål denne teknikken kan brukes til å besvare. Ta denne [opplæringen](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) for å få en dypere forståelse.

## Oppgave

[Et annet datasett](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->