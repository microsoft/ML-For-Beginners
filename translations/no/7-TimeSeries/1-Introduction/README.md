# Introduksjon til tidsserieprognoser

![Sammendrag av tidsserier i en sketchnote](../../../../translated_images/no/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

I denne leksjonen og den neste lærer du litt om tidsserieprognoser, en interessant og verdifull del av en ML-forskers verktøykasse som er litt mindre kjent enn andre emner. Tidsserieprognoser er en slags «krystallkule»: Basert på tidligere utvikling for en variabel, for eksempel pris, kan du forutsi dens mulige verdi i framtiden.

[![Introduksjon til tidsserieprognoser](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klikk på bildet ovenfor for å se en video om tidsserieprognoser

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Dette er et nyttig og interessant fagfelt med reell verdi for næringslivet, gitt den direkte anvendelsen på problemer knyttet til prissetting, lagerbeholdning og forsyningskjeder. Selv om dyplæringsteknikker har begynt å bli brukt for å få bedre innsikt og forutsi framtidig utvikling mer presist, er tidsserieprognoser fortsatt et fagfelt som i stor grad bygger på klassiske ML-teknikker.

> Penn States nyttige pensum om tidsserier finner du [her](https://online.stat.psu.edu/stat510/Lesson01)

## Introduksjon

Tenk deg at du drifter en rekke smarte parkeringsmålere som gir data om hvor ofte de brukes, og hvor lenge, over tid.

> Hva om du, basert på målerens tidligere utvikling, kunne forutsi dens framtidige verdi ut fra tilbud og etterspørsel?

Det er en utfordring å forutsi nøyaktig når du bør handle for å nå målet ditt, og den kan løses med tidsserieprognoser. Folk blir neppe glade for å bli belastet mer i travle perioder når de leter etter en parkeringsplass, men det ville være en sikker måte å skape inntekter til rengjøring av gatene på!

La oss utforske noen typer tidsseriealgoritmer og starte en notatbok for å rense og klargjøre data. Dataene du skal analysere, er hentet fra prognosekonkurransen GEFCom2014. De består av tre års verdier for strømforbruk og temperatur per time, fra 2012 til 2014. Basert på historiske mønstre i strømforbruk og temperatur kan du forutsi framtidige verdier for strømforbruk.

I denne leksjonen skal du tegne en graf over historisk strømforbruk i stedet for å lage en prognose. For en enkel prognose én time fram i tid kan du bruke strømforbruket denne timen som prediksjon for neste time. Dette gir deg en **referanseverdi**: en enkel prognose å sammenligne en modell med.

## Noen definisjoner

Når du møter begrepet «tidsserie», må du forstå hvordan det brukes i flere ulike sammenhenger.

🎓 **Tidsserie**

I matematikk er «en tidsserie en serie datapunkter som er indeksert (eller oppført eller vist grafisk) i kronologisk rekkefølge. Vanligvis er en tidsserie en sekvens som er hentet ved påfølgende, jevnt fordelte tidspunkter.» Et eksempel på en tidsserie er den daglige sluttverdien til [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Bruk av tidsseriegrafer og statistisk modellering forekommer ofte innen signalbehandling, værvarsling, jordskjelvprognoser og andre fagområder der hendelser inntreffer og datapunkter kan plottes over tid.

🎓 **Tidsserieanalyse**

Tidsserieanalyse er analyse av tidsseriedataene nevnt ovenfor. Tidsseriedata kan ha ulike former, blant annet «avbrutte tidsserier», som avdekker mønstre i utviklingen til en tidsserie før og etter en avbrytende hendelse. Hvilken type analyse som trengs for tidsserien, avhenger av dataenes natur. Tidsseriedata kan bestå av tallserier eller tegnserier.

Analysen som skal utføres, bruker en rekke metoder, blant annet frekvensdomene- og tidsdomeneanalyse samt lineære og ikke-lineære metoder. [Les mer](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) om de mange måtene å analysere denne typen data på.

🎓 **Tidsserieprognoser**

Tidsserieprognoser innebærer å bruke en modell til å forutsi framtidige verdier basert på mønstre i tidligere innsamlede data. Selv om regresjonsmodeller kan brukes til å utforske tidsseriedata, med tidsindekser som x-variabler i et plott, analyseres slike data best med spesialiserte modelltyper.

Tidsseriedata er en liste med ordnede observasjoner, i motsetning til data som kan analyseres med lineær regresjon. Den vanligste metoden er ARIMA, et akronym for «Autoregressive Integrated Moving Average».

[ARIMA-modeller](https://online.stat.psu.edu/stat510/Lesson01) «knytter nåverdien til en serie sammen med tidligere verdier og tidligere prediksjonsfeil». De egner seg best til å analysere data i tidsdomenet, der dataene er ordnet over tid.

> Det finnes flere typer ARIMA-modeller. Du kan lese om dem [her](https://people.duke.edu/~rnau/411arim.htm) og du skal arbeide litt med dem i neste leksjon.

I neste leksjon skal du bygge en ARIMA-modell ved hjelp av [univariat tidsserie](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), som fokuserer på én variabel som endrer verdi over tid. Et eksempel på denne typen data er [dette datasettet](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) som registrerer den månedlige CO2-konsentrasjonen ved Mauna Loa-observatoriet:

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

✅ Identifiser variabelen som endrer seg over tid i dette datasettet

## Egenskaper ved tidsseriedata du bør ta hensyn til

Når du ser på tidsseriedata, legger du kanskje merke til at de har [visse egenskaper](https://online.stat.psu.edu/stat510/Lesson01) som du må ta hensyn til og håndtere for å forstå mønstrene bedre. Hvis du tenker på tidsseriedata som et mulig «signal» du vil analysere, kan disse egenskapene betraktes som «støy». Ofte må du redusere denne «støyen» ved å motvirke noen av egenskapene ved hjelp av statistiske teknikker.

Her er noen begreper du bør kjenne til for å kunne arbeide med tidsserier:

🎓 **Trender**

Trender defineres som målbare økninger og reduksjoner over tid. [Les mer](https://machinelearningmastery.com/time-series-trends-in-python). I forbindelse med tidsserier handler det om hvordan du kan bruke trender og om nødvendig fjerne dem fra tidsserien din.

🎓 **[Sesongvariasjon](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sesongvariasjon defineres som periodiske svingninger, for eksempel økt pågang i høytider som kan påvirke salget. [Ta en titt](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) på hvordan ulike typer plott viser sesongvariasjon i data.

🎓 **Avvikere**

Avvikere ligger langt utenfor den vanlige variasjonen i dataene.

🎓 **Langsiktig syklus**

Uavhengig av sesongvariasjon kan data vise en langsiktig syklus, for eksempel en økonomisk nedgang som varer i mer enn ett år.

🎓 **Konstant varians**

Noen data viser konstante svingninger over tid, for eksempel energiforbruket på dagtid og om natten.

🎓 **Brå endringer**

Dataene kan vise en brå endring som krever nærmere analyse. Nedstengningen av virksomheter som følge av covid, for eksempel, førte til endringer i dataene.

✅ Her er et [eksempel på et tidsserieplott](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) som viser daglig forbruk av valuta i et spill over noen år. Kan du identifisere noen av egenskapene nevnt ovenfor i disse dataene?

![Forbruk av valuta i spillet](../../../../translated_images/no/currency.e7429812bfc8c608.webp)

## Øvelse – kom i gang med data om strømforbruk

La oss se etter mønstre i tidligere strømforbruk som kan hjelpe oss med å forutsi framtidig forbruk.

> Dataene i dette eksemplet er hentet fra prognosekonkurransen GEFCom2014. De består av tre års verdier for strømforbruk og temperatur per time, fra 2012 til 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli og Rob J. Hyndman, «Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond», International Journal of Forecasting, vol.32, nr.3, s. 896–913, juli–september 2016.

1. Gå til `working` mappen for denne leksjonen, og åpne _notebook.ipynb_ filen. Begynn med å legge til biblioteker som hjelper deg med å laste inn og visualisere data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Merk at du bruker filene i den inkluderte `common` mappen, som konfigurerer miljøet og håndterer nedlastingen av dataene.

2. Deretter undersøker du dataene som en dataframe ved å kalle `load_data()` og `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Du kan se at det er to kolonner som viser dato og forbruk:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Tegn nå et plott av dataene ved å kalle `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiplott](../../../../translated_images/no/energy-plot.5fdac3f397a910bc.webp)

4. Tegn nå et plott av den første uken i juli 2014 ved å angi den som inndata til `energy` i `[from date]: [to date]` mønsteret:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juli](../../../../translated_images/no/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

I neste leksjon skal du lage en ARIMA-modell for å utarbeide prognoser.

---

## 🚀Utfordring

Lag en liste over alle bransjene og fagområdene du kommer på som kan ha nytte av tidsserieprognoser. Kan du komme på en anvendelse av disse teknikkene innen kunst? Økonometri? Økologi? Detaljhandel? Industri? Finans? Hvor ellers?

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Repetisjon og selvstudium

Selv om vi ikke går gjennom det her, brukes nevrale nettverk noen ganger til å forbedre klassiske metoder for tidsserieprognoser. Les mer om dem [i denne artikkelen](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Oppgave

[Visualiser flere tidsserier](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->