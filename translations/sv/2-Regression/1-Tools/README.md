# Kom igång med Python och Scikit-learn för regressionsmodeller

![Sammanfattning av regressioner i en sketchnot](../../../../translated_images/sv/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnot av [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Förhandsquiz](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Den här lektionen finns tillgänglig i R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduktion

I de här fyra lektionerna får du upptäcka hur du bygger regressionsmodeller. Vi ska strax prata om vad de används till. Men innan du gör något behöver du se till att du har rätt verktyg på plats för att komma igång!

I den här lektionen får du lära dig att:

- Konfigurera datorn för lokala maskininlärningsuppgifter.
- Arbeta med Jupyter Notebooks.
- Använda Scikit-learn, inklusive installation.
- Utforska linjär regression med en praktisk övning.

## Installation och konfiguration

[![ML för nybörjare – förbered dina verktyg för att bygga maskininlärningsmodeller](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Klicka på bilden ovan för en kort video som går igenom hur du konfigurerar datorn för ML.

1. **Installera Python**. Se till att [Python](https://www.python.org/downloads/) är installerat på datorn. Du kommer att använda Python för många uppgifter inom datavetenskap och maskininlärning. De flesta datorsystem har redan Python installerat. Följ den här guiden för att få hjälp med installationen: [Python-handledning för Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Vissa användningsområden för Python kräver dock en viss version av programvaran, medan andra kräver en annan version. Därför är det praktiskt att arbeta i en [virtuell miljö](https://docs.python.org/3/library/venv.html).

2. **Installera Visual Studio Code**. Se till att Visual Studio Code är installerat på datorn. Följ de här anvisningarna för att [installera Visual Studio Code](https://code.visualstudio.com/) med grundinställningarna. I den här kursen ska du använda Python i Visual Studio Code, så du kanske vill lära dig att [använda Python i Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Bekanta dig med Python genom att gå igenom den här samlingen av [utbildningsmoduler](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Konfigurera Python med Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Klicka på bilden ovan för en video om hur du använder Python i VS Code.

3. **Installera Scikit-learn**, genom att följa [de här anvisningarna](https://scikit-learn.org/stable/install.html). Eftersom du behöver använda Python 3 rekommenderar vi att du använder en virtuell miljö. Observera att det finns särskilda anvisningar på sidan ovan om du installerar det här biblioteket på en M1 Mac.

1. **Installera Jupyter Notebook**. Du behöver [installera Jupyter-paketet](https://pypi.org/project/jupyter/).

## Din ML-utvecklingsmiljö

Du kommer att använda **anteckningsböcker** för att utveckla Python-kod och skapa maskininlärningsmodeller. Den här typen av fil är ett vanligt verktyg för dataforskare och känns igen på sitt suffix eller filnamnstillägg `.ipynb`.

Anteckningsböcker är en interaktiv miljö där utvecklaren både kan skriva kod och lägga till anteckningar och dokumentation kring koden, vilket är till stor hjälp i experimentella projekt och forskningsprojekt.

[![ML för nybörjare – konfigurera Jupyter Notebooks för att börja bygga regressionsmodeller](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Klicka på bilden ovan för en kort video som går igenom den här övningen.

### Övning – arbeta med en anteckningsbok

I den här mappen hittar du filen _notebook.ipynb_.

1. Öppna _notebook.ipynb_ i Visual Studio Code.

   En Jupyter-server startas med Python 3 eller senare. I anteckningsboken finns områden som kan vara `run`, kodstycken. Du kan köra ett kodblock genom att välja ikonen som ser ut som en uppspelningsknapp.

1. Välj `md` ikonen och lägg till lite Markdown och sedan följande text **# Välkommen till din anteckningsbok**.

   Lägg sedan till lite Python-kod.

1. Skriv **print('hello notebook')** i kodblocket.
1. Välj pilen för att köra koden.

   Du bör se den utskrivna texten:

    ```output
    hello notebook
    ```

![VS Code med en öppen anteckningsbok](../../../../translated_images/sv/notebook.4a3ee31f396b8832.webp)

Du kan varva koden med kommentarer för att dokumentera anteckningsboken.

✅ Fundera en stund på hur en webbutvecklares arbetsmiljö skiljer sig från en dataforskares.

## Kom igång med Scikit-learn

Nu när Python är installerat i din lokala miljö och du känner dig bekväm med Jupyter Notebooks är det dags att bekanta dig lika väl med Scikit-learn (uttalas `sci` som `science`). Scikit-learn tillhandahåller ett [omfattande API](https://scikit-learn.org/stable/modules/classes.html#api-ref) som hjälper dig att utföra ML-uppgifter.

Enligt deras [webbplats](https://scikit-learn.org/stable/getting_started.html): ”Scikit-learn är ett bibliotek för maskininlärning med öppen källkod som stöder både övervakad och oövervakad inlärning. Det tillhandahåller också olika verktyg för modellpassning, förbehandling av data, modellval och utvärdering samt många andra verktyg.”

I den här kursen använder du Scikit-learn och andra verktyg för att bygga maskininlärningsmodeller för uppgifter inom det vi kallar ”traditionell maskininlärning”. Vi har medvetet valt bort neurala nätverk och djupinlärning, eftersom de passar bättre i vår kommande kursplan ”AI för nybörjare”.

Med Scikit-learn är det enkelt att bygga modeller och utvärdera dem inför användning. Biblioteket fokuserar främst på användning av numeriska data och innehåller flera färdiga datamängder som kan användas som läromedel. Det innehåller också förbyggda modeller som studenter kan prova. Låt oss utforska hur man läser in paketerade data och använder en inbyggd estimator för att skapa din första ML-modell med Scikit-learn och några enkla data.

## Övning – din första Scikit-learn-anteckningsbok

> Den här handledningen inspirerades av [exemplet på linjär regression](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) på Scikit-learns webbplats.


[![ML för nybörjare – ditt första projekt med linjär regression i Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Klicka på bilden ovan för en kort video som går igenom den här övningen.

I filen _notebook.ipynb_ som hör till den här lektionen tar du bort alla celler genom att klicka på ikonen med papperskorgen.

I det här avsnittet arbetar du med en liten datamängd om diabetes som ingår i Scikit-learn i utbildningssyfte. Tänk dig att du vill testa en behandling för patienter med diabetes. Maskininlärningsmodeller kan hjälpa dig att avgöra vilka patienter som skulle svara bättre på behandlingen, utifrån olika kombinationer av variabler. Även en mycket enkel regressionsmodell kan, när den visualiseras, visa information om variabler som skulle hjälpa dig att planera dina teoretiska kliniska prövningar.

✅ Det finns många typer av regressionsmetoder, och vilken du väljer beror på vilket svar du söker. Om du vill förutsäga den sannolika längden hos en person i en viss ålder använder du linjär regression, eftersom du söker efter ett **numeriskt värde**. Om du vill ta reda på om en viss typ av maträtt ska betraktas som vegansk eller inte letar du efter en **kategoritilldelning** och då använder du logistisk regression. Du får lära dig mer om logistisk regression senare. Fundera lite på vilka frågor du kan ställa om data och vilken av de här metoderna som skulle passa bäst.

Nu sätter vi igång med uppgiften.

### Importera bibliotek

För den här uppgiften importerar vi några bibliotek:

- **matplotlib**. Det är ett användbart [verktyg för diagram](https://matplotlib.org/) som vi använder för att skapa ett linjediagram.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) är ett användbart bibliotek för hantering av numeriska data i Python.
- **sklearn**. Det här är [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) -biblioteket.

Importera några bibliotek som hjälper dig med uppgifterna.

1. Lägg till importer genom att skriva följande kod:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Ovan importerar du `matplotlib`, `numpy` och du importerar `datasets`, `linear_model` och `model_selection` från `sklearn`. `model_selection` används för att dela upp data i tränings- och testuppsättningar.

### Diabetesdatamängden

Den inbyggda [diabetesdatamängden](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) innehåller 442 dataexempel om diabetes med 10 egenskapsvariabler, däribland:

- age: ålder i år
- bmi: kroppsmasseindex
- bp: genomsnittligt blodtryck
- s1 tc: T-celler (en typ av vita blodkroppar)

✅ Den här datamängden innehåller ”kön” som en egenskapsvariabel som är viktig för diabetesforskning. Många medicinska datamängder innehåller den här typen av binär klassificering. Fundera på hur sådana kategoriseringar kan utesluta vissa delar av befolkningen från behandlingar.

Läs nu in data för X och y.

> 🎓 Kom ihåg att det här är övervakad inlärning och att vi behöver ett namngivet mål, ”y”.

Läs in diabetesdatamängden i en ny kodcell genom att anropa `load_diabetes()`. Indata `return_X_y=True` anger att `X` är en datamatris och att `y` är regressionsmålet.

1. Lägg till några utskriftskommandon för att visa datamatrisens form och dess första element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Det du får tillbaka är en tupel. Du tilldelar de två första värdena i tupeln till `X` respektive `y` . Läs mer [om tupler](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Fundera lite på sambandet mellan data och regressionsmålet. Linjär regression förutsäger samband mellan egenskapen X och målvariabeln y. Kan du hitta [målet](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) för diabetesdatamängden i dokumentationen? Vad visar den här datamängden med tanke på det målet?

2. Välj sedan en del av den här datamängden att rita upp genom att välja datamängdens tredje kolumn. Det kan du göra med hjälp av `:` operatorn för att välja alla rader och sedan välja den tredje kolumnen med indexet (2). Du kan också omforma data till en 2D-matris – vilket krävs för att rita upp dem – med hjälp av `reshape(n_rows, n_columns)`. Om en av parametrarna är -1 beräknas motsvarande dimension automatiskt.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Skriv ut data när som helst för att kontrollera dess form.

3. Nu när du har data som kan ritas upp kan du se om en maskin kan hjälpa till att hitta en logisk uppdelning mellan talen i datamängden. För att göra det behöver du dela upp både (X) och målet (y) i test- och träningsuppsättningar. Scikit-learn har ett enkelt sätt att göra det på; du kan dela upp testdata vid en angiven punkt.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Nu är du redo att träna modellen! Läs in den linjära regressionsmodellen och träna den med dina X- och y-träningsuppsättningar med hjälp av `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` är en funktion som du hittar i många ML-bibliotek, till exempel TensorFlow

5. Skapa sedan en förutsägelse med testdata med hjälp av funktionen `predict()`. Den används för att rita linjen mellan datagrupperna

    ```python
    y_pred = model.predict(X_test)
    ```

6. Nu är det dags att visa data i ett diagram. Matplotlib är ett mycket användbart verktyg för den här uppgiften. Skapa ett spridningsdiagram med alla X- och y-testdata och använd förutsägelsen för att rita en linje på den lämpligaste platsen mellan modellens datagrupper.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![ett spridningsdiagram med datapunkter om diabetes](../../../../translated_images/sv/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Fundera lite på vad som händer här. En rak linje går genom många små datapunkter, men vad gör den egentligen? Ser du hur du kan använda linjen för att förutsäga var en ny, tidigare osedd datapunkt bör hamna i förhållande till diagrammets y-axel? Försök att beskriva den praktiska nyttan med den här modellen med egna ord.

Grattis! Du har byggt din första linjära regressionsmodell, skapat en förutsägelse med den och visat resultatet i ett diagram!

---
## 🚀Utmaning

Rita upp en annan variabel från den här datamängden. Tips: redigera den här raden: `X = X[:,2]`. Vad kan du upptäcka om hur diabetes utvecklas som sjukdom utifrån målet för den här datamängden?
## [Efterhandsquiz](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Repetition och självstudier

I den här handledningen arbetade du med enkel linjär regression i stället för univariat eller multipel linjär regression. Läs lite om skillnaderna mellan de här metoderna eller titta på [den här videon](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Läs mer om begreppet regression och fundera på vilka typer av frågor som kan besvaras med den här tekniken. Ta den här [handledning](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) för att fördjupa din förståelse.

## Uppgift

[En annan datauppsättning](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->