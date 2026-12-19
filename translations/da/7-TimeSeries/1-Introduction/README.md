# Introduktion til tidsserieprognoser

![Opsummering af tidsserier i en sketchnote](../../../../translated_images/da/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote af [Tomomi Imura](https://www.twitter.com/girlie_mac)

I denne lektion og den næste lærer du lidt om tidsserieprognoser, et interessant og værdifuldt område i en ML-forskers værktøjskasse, som er lidt mindre kendt end andre emner. Tidsserieprognoser er en slags »krystalkugle«: På baggrund af en variabels tidligere udvikling, f.eks. en pris, kan du forudsige dens mulige fremtidige værdi.

[![Introduktion til tidsserieprognoser](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klik på billedet ovenfor for at se en video om tidsserieprognoser

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Det er et nyttigt og interessant felt med reel værdi for virksomheder, fordi det kan anvendes direkte på problemer med prissætning, lagerbeholdning og forsyningskæder. Selvom deep learning-teknikker er begyndt at blive brugt til at få mere indsigt og dermed forbedre forudsigelser af fremtidige resultater, bygger tidsserieprognoser stadig i høj grad på klassiske ML-teknikker.

> Penn States nyttige pensum om tidsserier findes [her](https://online.stat.psu.edu/stat510/Lesson01)

## Introduktion

Forestil dig, at du administrerer en række smarte parkeringsmålere, der leverer data om, hvor ofte og hvor længe de bruges over tid.

> Hvad nu, hvis du på baggrund af målerens tidligere udvikling kunne forudsige dens fremtidige værdi i henhold til lovene om udbud og efterspørgsel?

Det er en udfordring at forudsige præcist, hvornår man skal handle for at nå sit mål, og tidsserieprognoser kan hjælpe med at løse den. Folk bliver næppe glade for at skulle betale mere i travle perioder, når de leder efter en parkeringsplads, men det ville være en sikker måde at skabe indtægter til rengøring af gaderne på!

Lad os udforske nogle typer tidsseriealgoritmer og starte en notesbog, hvor vi kan rense og klargøre data. De data, du skal analysere, stammer fra prognosekonkurrencen GEFCom2014. De består af tre års værdier for elforbrug og temperatur pr. time fra 2012 til 2014. Ud fra de historiske mønstre for elforbrug og temperatur kan du forudsige fremtidige værdier for elforbruget.

I denne lektion afbilder du det historiske elforbrug i stedet for at lave en prognose. Til en simpel prognose én time frem kunne du bruge denne times elforbrug som forudsigelse for den næste time. Det giver dig en **referenceprognose**: en enkel prognose, som du kan sammenligne en model med.

## Nogle definitioner

Når du støder på begrebet »tidsserie«, skal du forstå, hvordan det bruges i flere forskellige sammenhænge.

🎓 **Tidsserie**

I matematik er »en tidsserie en række datapunkter indekseret (eller opført eller afbildet) i tidsrækkefølge. En tidsserie er oftest en sekvens, der er indsamlet på fortløbende, jævnt fordelte tidspunkter.« Et eksempel på en tidsserie er den daglige lukkekurs for [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Tidsserieplot og statistisk modellering bruges ofte inden for signalbehandling, vejrudsigt, jordskælvsforudsigelse og andre områder, hvor hændelser finder sted, og datapunkter kan afbildes over tid.

🎓 **Tidsserieanalyse**

Tidsserieanalyse er analyse af de ovennævnte tidsseriedata. Tidsseriedata kan have forskellige former, herunder »afbrudte tidsserier«, der registrerer mønstre i en tidsseries udvikling før og efter en afbrydende hændelse. Den nødvendige analysetype afhænger af tidsseriedataenes karakter. Tidsseriedata kan bestå af talrækker eller tegnrækker.

Analysen udføres ved hjælp af en række forskellige metoder, herunder frekvensdomæne- og tidsdomænemetoder samt lineære og ikke-lineære metoder. [Læs mere](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) om de mange måder at analysere denne type data på.

🎓 **Tidsserieprognoser**

Tidsserieprognoser bruger en model til at forudsige fremtidige værdier ud fra mønstre i data, der tidligere er indsamlet over tid. Det er muligt at bruge regressionsmodeller til at udforske tidsseriedata med tidsindeks som x-variabler i et plot, men den slags data analyseres bedst med særlige typer modeller.

Tidsseriedata er en liste over ordnede observationer, i modsætning til data, der kan analyseres med lineær regression. Den mest almindelige model er ARIMA, en forkortelse for »Autoregressive Integrated Moving Average«.

[ARIMA-modeller](https://online.stat.psu.edu/stat510/Lesson01) »relaterer en series aktuelle værdi til tidligere værdier og tidligere prognosefejl.« De egner sig bedst til analyse af tidsdomænedata, hvor dataene er ordnet over tid.

> Der findes flere typer ARIMA-modeller, som du kan læse om [her](https://people.duke.edu/~rnau/411arim.htm) og som du vil se nærmere på i næste lektion.

I næste lektion bygger du en ARIMA-model ved hjælp af [univariat tidsserie](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), som fokuserer på én variabel, der ændrer værdi over tid. Et eksempel på denne type data er [dette datasæt](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , der registrerer den månedlige CO2-koncentration ved Mauna Loa-observatoriet:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Identificér den variabel, der ændrer sig over tid i dette datasæt

## Egenskaber ved tidsseriedata, du bør tage højde for

Når du ser på tidsseriedata, vil du måske bemærke, at de har [visse egenskaber](https://online.stat.psu.edu/stat510/Lesson01) som du skal tage højde for og håndtere for bedre at forstå mønstrene. Hvis du betragter tidsseriedata som et muligt »signal«, du vil analysere, kan disse egenskaber opfattes som »støj«. Ofte er du nødt til at reducere denne »støj« ved at kompensere for nogle af egenskaberne ved hjælp af statistiske teknikker.

Her er nogle begreber, du bør kende for at kunne arbejde med tidsserier:

🎓 **Tendenser**

Tendenser defineres som målbare stigninger og fald over tid. [Læs mere](https://machinelearningmastery.com/time-series-trends-in-python). I forbindelse med tidsserier handler det om, hvordan man håndterer og om nødvendigt fjerner tendenser fra tidsserien.

🎓 **[Sæsonudsving](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sæsonudsving defineres som periodiske udsving, f.eks. travlhed i højtider, der kan påvirke salget. [Se nærmere](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) på, hvordan forskellige typer plot viser sæsonudsving i data.

🎓 **Afvigende værdier**

Afvigende værdier ligger langt fra den normale variation i dataene.

🎓 **Langsigtet cyklus**

Uafhængigt af sæsonudsving kan data vise en langsigtet cyklus, f.eks. en økonomisk nedgang, der varer længere end et år.

🎓 **Konstant varians**

Nogle data viser konstante udsving over tid, f.eks. energiforbrug om dagen og om natten.

🎓 **Pludselige ændringer**

Dataene kan vise en pludselig ændring, som kræver nærmere analyse. Nedlukningen af virksomheder på grund af COVID forårsagede f.eks. ændringer i dataene.

✅ Her er et [eksempel på et tidsserieplot](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) der viser forbruget af valuta i et spil pr. dag over nogle år. Kan du identificere nogle af egenskaberne ovenfor i disse data?

![Forbrug af valuta i spillet](../../../../translated_images/da/currency.e7429812bfc8c608.webp)

## Øvelse – kom godt i gang med data om elforbrug

Lad os se efter mønstre i tidligere elforbrug, som kan hjælpe os med at forudsige fremtidigt forbrug.

> Dataene i dette eksempel stammer fra prognosekonkurrencen GEFCom2014. De består af tre års værdier for elforbrug og temperatur pr. time fra 2012 til 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli og Rob J. Hyndman, »Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond«, International Journal of Forecasting, vol. 32, nr. 3, s. 896-913, juli-september 2016.

1. Åbn `working` mappen til denne lektion, og åbn _notebook.ipynb_ filen. Start med at tilføje biblioteker, som kan hjælpe dig med at indlæse og visualisere data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Bemærk, at du bruger filerne fra den medfølgende `common` mappe, som opsætter dit miljø og håndterer download af dataene.

2. Undersøg derefter dataene som en dataframe ved at kalde `load_data()` og `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Du kan se, at der er to kolonner, som repræsenterer dato og elforbrug:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Afbild nu dataene ved at kalde `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![plot over energiforbrug](../../../../translated_images/da/energy-plot.5fdac3f397a910bc.webp)

4. Afbild nu den første uge i juli 2014 ved at angive den som input til `energy` i `[from date]: [to date]` formatet:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juli](../../../../translated_images/da/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

I næste lektion opretter du en ARIMA-model for at lave prognoser.

---

## 🚀Udfordring

Lav en liste over alle de brancher og undersøgelsesområder, du kan komme i tanke om, som kunne have gavn af tidsserieprognoser. Kan du komme i tanke om anvendelser af disse teknikker inden for kunst? Økonometri? Økologi? Detailhandel? Industri? Finans? Hvor ellers?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Gennemgang og selvstudium

Selvom vi ikke gennemgår dem her, bruges neurale netværk nogle gange til at forbedre klassiske metoder til tidsserieprognoser. Læs mere om dem [i denne artikel](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Opgave

[Visualisér flere tidsserier](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->