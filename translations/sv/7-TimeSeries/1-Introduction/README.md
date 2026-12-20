# Introduktion till prognostisering av tidsserier

![Sammanfattning av tidsserier i en sketchnote](../../../../translated_images/sv/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

I den här lektionen och nästa får du lära dig lite om prognostisering av tidsserier, en intressant och värdefull del av en ML-forskares verktygslåda som är mindre känd än andra ämnen. Prognostisering av tidsserier är ett slags ”kristallkula”: utifrån en variabels tidigare värden, till exempel priset, kan du förutsäga dess framtida möjliga värde.

[![Introduktion till prognostisering av tidsserier](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klicka på bilden ovan för att se en video om prognostisering av tidsserier

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Det är ett användbart och intressant område med verkligt värde för företag, eftersom det direkt kan tillämpas på problem som prissättning, lagerhållning och leveranskedjor. Även om man har börjat använda metoder för djupinlärning för att få fler insikter och bättre kunna förutsäga framtida värden, bygger prognostisering av tidsserier fortfarande i hög grad på klassiska ML-metoder.

> Penn States användbara läroplan för tidsserier finns [här](https://online.stat.psu.edu/stat510/Lesson01)

## Introduktion

Anta att du ansvarar för en uppsättning smarta parkeringsautomater som samlar in uppgifter om hur ofta och hur länge de används över tid.

> Tänk om du utifrån mätarens tidigare värden kunde förutsäga dess framtida värde enligt utbudets och efterfrågans lagar?

Att förutsäga när man ska agera för att nå sitt mål är en utmaning som prognostisering av tidsserier kan hjälpa till att lösa. Folk skulle inte uppskatta att behöva betala mer när det är mycket folk ute och de letar efter en parkeringsplats, men det vore ett säkert sätt att få in pengar till gatustädning!

Låt oss utforska några typer av algoritmer för tidsserier och börja arbeta i en anteckningsbok för att rensa och förbereda data. Datauppgifterna du ska analysera kommer från prognostävlingen GEFCom2014. De består av tre års timvisa värden för elförbrukning och temperatur från 2012 till 2014. Med hjälp av historiska mönster i elförbrukning och temperatur kan du förutsäga framtida värden för elförbrukningen.

I den här lektionen ritar du upp historisk förbrukning i stället för att göra en prognos. För en enkel prognos en timme framåt kan du använda förbrukningen den här timmen som prognos för nästa timme. Det ger dig en **baslinje**: en enkel prognos att jämföra en modell med.

## Några definitioner

När du stöter på termen ”tidsserie” behöver du förstå hur den används i flera olika sammanhang.

🎓 **Tidsserie**

Inom matematiken är ”en tidsserie en serie datapunkter som indexeras (eller listas eller ritas upp) i tidsordning. Vanligast är att en tidsserie är en sekvens som samlats in vid på varandra följande, jämnt fördelade tidpunkter.” Ett exempel på en tidsserie är det dagliga stängningsvärdet för [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Tidsseriediagram och statistisk modellering används ofta inom signalbehandling, väderprognoser, jordbävningsprognoser och andra områden där händelser inträffar och datapunkter kan ritas upp över tid.

🎓 **Tidsserieanalys**

Tidsserieanalys är analysen av de ovan nämnda tidsseriedata. Tidsseriedata kan ha olika former, bland annat ”avbrutna tidsserier”, som identifierar mönster i en tidsseries utveckling före och efter en händelse som avbryter den. Vilken typ av analys som behövs beror på tidsseriens data. Tidsseriedata kan i sig bestå av talserier eller teckenserier.

Analysen använder en mängd olika metoder, bland annat frekvensdomäns- och tidsdomänsmetoder samt linjära och icke-linjära metoder. [Läs mer](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) om de många sätten att analysera den här typen av data.

🎓 **Prognostisering av tidsserier**

Prognostisering av tidsserier innebär att man använder en modell för att förutsäga framtida värden utifrån mönster i data som samlats in tidigare. Det går att använda regressionsmodeller för att utforska tidsseriedata genom att använda tidsindex som x-variabler i ett diagram, men sådana data analyseras bäst med särskilda typer av modeller.

Tidsseriedata är en lista över ordnade observationer, till skillnad från data som kan analyseras med linjär regression. Den vanligaste metoden är ARIMA, en förkortning av ”Autoregressive Integrated Moving Average”.

[ARIMA-modeller](https://online.stat.psu.edu/stat510/Lesson01) ”relaterar seriens aktuella värde till tidigare värden och tidigare prognosfel”. De lämpar sig bäst för analys av data i tidsdomänen, där data är ordnade över tid.

> Det finns flera typer av ARIMA-modeller som du kan läsa om [här](https://people.duke.edu/~rnau/411arim.htm) och som du kommer att bekanta dig med i nästa lektion.

I nästa lektion bygger du en ARIMA-modell med hjälp av [univariat tidsserie](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), som fokuserar på en variabel vars värde förändras över tid. Ett exempel på den här typen av data är [den här datamängden](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) som registrerar den månatliga C02-koncentrationen vid Mauna Loa-observatoriet:

|  CO2   | ÅrMånad | År  | Månad |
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

✅ Identifiera variabeln som förändras över tid i den här datamängden

## Egenskaper hos tidsseriedata att ta hänsyn till

När du tittar på tidsseriedata kanske du märker att de har [vissa egenskaper](https://online.stat.psu.edu/stat510/Lesson01) som du behöver ta hänsyn till och hantera för att bättre förstå mönstren. Om du betraktar tidsseriedata som en möjlig ”signal” som du vill analysera kan de här egenskaperna ses som ”brus”. Ofta behöver du minska det här ”bruset” genom att kompensera för några av egenskaperna med statistiska metoder.

Här är några begrepp du bör känna till för att kunna arbeta med tidsserier:

🎓 **Trender**

Trender definieras som mätbara ökningar och minskningar över tid. [Läs mer](https://machinelearningmastery.com/time-series-trends-in-python). I samband med tidsserier handlar det om hur man använder och, vid behov, tar bort trender från tidsserien.

🎓 **[Säsongsvariation](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Säsongsvariation definieras som periodiska svängningar, till exempel högtider som kan påverka försäljningen. [Ta en titt](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) på hur olika typer av diagram visar säsongsvariationer i data.

🎓 **Avvikande värden**

Avvikande värden ligger långt utanför den normala variationen i data.

🎓 **Långsiktig cykel**

Oberoende av säsongsvariationer kan data uppvisa en långsiktig cykel, till exempel en ekonomisk nedgång som varar längre än ett år.

🎓 **Konstant varians**

Vissa data uppvisar konstanta svängningar över tid, till exempel energiförbrukningen dagtid och nattetid.

🎓 **Plötsliga förändringar**

Data kan uppvisa plötsliga förändringar som kan behöva analyseras närmare. Den plötsliga nedstängningen av företag på grund av covid orsakade till exempel förändringar i data.

✅ Här är ett [exempel på ett tidsseriediagram](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) som visar hur mycket spelvaluta som spenderats dagligen under några år. Kan du identifiera några av egenskaperna ovan i de här uppgifterna?

![Spenderad spelvaluta](../../../../translated_images/sv/currency.e7429812bfc8c608.webp)

## Övning – komma igång med data om elförbrukning

Låt oss leta efter mönster i tidigare elförbrukning som kan hjälpa oss att förutsäga framtida förbrukning.

> Datauppgifterna i det här exemplet kommer från prognostävlingen GEFCom2014. De består av tre års timvisa värden för elförbrukning och temperatur från 2012 till 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli och Rob J. Hyndman, ”Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, vol. 32, nr 3, s. 896–913, juli–september 2016.

1. I `working` mappen för den här lektionen öppnar du filen _notebook.ipynb_ . Börja med att lägga till bibliotek som hjälper dig att läsa in och visualisera data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Observera att du använder filerna i den medföljande `common` mappen, som konfigurerar din miljö och hanterar nedladdningen av data.

2. Undersök sedan data som en dataram genom att anropa `load_data()` och `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Du kan se att det finns två kolumner som representerar datum och förbrukning:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Rita nu upp data genom att anropa `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energidata](../../../../translated_images/sv/energy-plot.5fdac3f397a910bc.webp)

4. Rita nu upp den första veckan i juli 2014 genom att skicka den som indata till `energy` i `[from date]: [to date]` mönstret:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juli](../../../../translated_images/sv/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

I nästa lektion skapar du en ARIMA-modell för att göra prognoser.

---

## 🚀Utmaning

Gör en lista över alla branscher och undersökningsområden du kan komma på som skulle ha nytta av prognostisering av tidsserier. Kan du komma på något sätt att tillämpa de här metoderna inom konst? Ekonometri? Ekologi? Detaljhandel? Industri? Finans? Var annars?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Repetition och självstudier

Även om vi inte går igenom dem här används neurala nätverk ibland för att förbättra klassiska metoder för prognostisering av tidsserier. Läs mer om dem [i den här artikeln](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Uppgift

[Visualisera några fler tidsserier](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->