# Inleiding tot tijdreeksvoorspellingen

![Samenvatting van tijdreeksen in een sketchnote](../../../../translated_images/nl/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote door [Tomomi Imura](https://www.twitter.com/girlie_mac)

In deze les en de volgende leer je iets over tijdreeksvoorspellingen, een interessant en waardevol onderdeel van het repertoire van een ML-wetenschapper dat wat minder bekend is dan andere onderwerpen. Tijdreeksvoorspellingen zijn een soort 'glazen bol': op basis van eerdere prestaties van een variabele, zoals de prijs, kun je de toekomstige mogelijke waarde voorspellen.

[![Inleiding tot tijdreeksvoorspellingen](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klik op de afbeelding hierboven voor een video over tijdreeksvoorspellingen

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Het is een nuttig en interessant vakgebied dat bedrijven veel oplevert, gezien de directe toepassing ervan op problemen met prijsstelling, voorraad en de toeleveringsketen. Hoewel deeplearningtechnieken worden ingezet om meer inzichten te verkrijgen en toekomstige prestaties beter te voorspellen, blijft tijdreeksvoorspelling een vakgebied dat sterk steunt op klassieke ML-technieken.

> Het nuttige curriculum over tijdreeksen van Penn State vind je [hier](https://online.stat.psu.edu/stat510/Lesson01)

## Inleiding

Stel dat je een reeks slimme parkeermeters beheert die gegevens leveren over hoe vaak en hoe lang ze in de loop der tijd worden gebruikt.

> Wat als je op basis van de eerdere prestaties van de meter de toekomstige waarde ervan zou kunnen voorspellen volgens de wetten van vraag en aanbod?

Nauwkeurig voorspellen wanneer je moet ingrijpen om je doel te bereiken is een uitdaging die met tijdreeksvoorspellingen kan worden aangepakt. Mensen zullen het niet prettig vinden om op drukke momenten meer te betalen wanneer ze een parkeerplek zoeken, maar het zou een gegarandeerde manier zijn om inkomsten te genereren voor het schoonmaken van de straten!

Laten we enkele soorten tijdreeksalgoritmen verkennen en een notebook starten om gegevens op te schonen en voor te bereiden. De gegevens die je gaat analyseren, zijn afkomstig van de voorspellingswedstrijd GEFCom2014. Ze bestaan uit 3 jaar aan uurwaarden voor elektriciteitsbelasting en temperatuur tussen 2012 en 2014. Op basis van de historische patronen van elektriciteitsbelasting en temperatuur kun je toekomstige waarden voor de elektriciteitsbelasting voorspellen.

In deze les breng je de historische belasting in een grafiek in plaats van een voorspelling te maken. Voor een eenvoudige voorspelling één uur vooruit zou je de belasting van dit uur kunnen gebruiken als voorspelling voor het volgende uur. Dit geeft je een **basislijn**: een eenvoudige voorspelling waarmee je een model kunt vergelijken.

## Enkele definities

Als je de term 'tijdreeks' tegenkomt, moet je begrijpen hoe die in verschillende contexten wordt gebruikt.

🎓 **Tijdreeks**

In de wiskunde is "een tijdreeks een reeks datapunten die zijn geïndexeerd (of gerangschikt of weergegeven) in tijdsvolgorde. Meestal is een tijdreeks een reeks die bestaat uit opeenvolgende, gelijkmatig verdeelde tijdstippen." Een voorbeeld van een tijdreeks is de dagelijkse slotwaarde van de [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Het gebruik van tijdreeksdiagrammen en statistische modellering komt vaak voor bij signaalverwerking, weersvoorspellingen, aardbevingsvoorspellingen en andere vakgebieden waarin gebeurtenissen plaatsvinden en datapunten in de tijd kunnen worden weergegeven.

🎓 **Tijdreeksanalyse**

Tijdreeksanalyse is de analyse van de hierboven genoemde tijdreeksgegevens. Tijdreeksgegevens kunnen verschillende vormen aannemen, waaronder 'onderbroken tijdreeksen', die patronen in de ontwikkeling van een tijdreeks vóór en na een onderbrekende gebeurtenis in kaart brengen. Het type analyse dat nodig is voor de tijdreeks hangt af van de aard van de gegevens. Tijdreeksgegevens zelf kunnen bestaan uit reeksen cijfers of tekens.

De uit te voeren analyse maakt gebruik van verschillende methoden, waaronder methoden in het frequentiedomein en tijddomein, lineaire en niet-lineaire methoden en meer. [Lees meer](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) over de vele manieren om dit type gegevens te analyseren.

🎓 **Tijdreeksvoorspellingen**

Bij tijdreeksvoorspellingen wordt een model gebruikt om toekomstige waarden te voorspellen op basis van patronen in gegevens die in het verleden zijn verzameld. Hoewel je regressiemodellen kunt gebruiken om tijdreeksgegevens te verkennen, met tijdsindices als x-variabelen in een grafiek, kun je zulke gegevens het best analyseren met speciale soorten modellen.

Tijdreeksgegevens zijn een geordende lijst met waarnemingen, in tegenstelling tot gegevens die met lineaire regressie kunnen worden geanalyseerd. De meestgebruikte methode is ARIMA, een acroniem voor "Autoregressive Integrated Moving Average".

[ARIMA-modellen](https://online.stat.psu.edu/stat510/Lesson01) "brengen de huidige waarde van een reeks in verband met eerdere waarden en eerdere voorspellingsfouten." Ze zijn het meest geschikt voor het analyseren van gegevens in het tijddomein, waarbij de gegevens in de tijd zijn geordend.

> Er zijn verschillende soorten ARIMA-modellen. Je kunt er [hier](https://people.duke.edu/~rnau/411arim.htm) meer over lezen; in de volgende les maak je er kennis mee.

In de volgende les bouw je een ARIMA-model met behulp van [univariate tijdreeksen](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), waarbij één variabele centraal staat die in de loop der tijd van waarde verandert. Een voorbeeld van dit soort gegevens is [deze dataset](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) waarin de maandelijkse CO2-concentratie bij het Mauna Loa-observatorium wordt bijgehouden:

|  CO2   | JaarMaand | Jaar  | Maand |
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

✅ Bepaal welke variabele in deze dataset in de loop der tijd verandert

## Kenmerken van tijdreeksgegevens om rekening mee te houden

Wanneer je naar tijdreeksgegevens kijkt, merk je misschien dat ze [bepaalde kenmerken](https://online.stat.psu.edu/stat510/Lesson01) hebben waarmee je rekening moet houden en die je moet ondervangen om de patronen beter te begrijpen. Als je tijdreeksgegevens beschouwt als een mogelijk 'signaal' dat je wilt analyseren, kun je deze kenmerken zien als 'ruis'. Vaak moet je deze 'ruis' verminderen door sommige van deze kenmerken met behulp van statistische technieken te corrigeren.

Hier zijn enkele begrippen die je moet kennen om met tijdreeksen te kunnen werken:

🎓 **Trends**

Trends zijn meetbare toenames en afnames in de loop der tijd. [Lees meer](https://machinelearningmastery.com/time-series-trends-in-python)over hoe je trends in tijdreeksen kunt gebruiken en, indien nodig, verwijderen.

🎓 **[Seizoensinvloeden](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Seizoensinvloeden zijn periodieke schommelingen, zoals de drukte rond feestdagen die bijvoorbeeld de verkoop kan beïnvloeden. [Bekijk](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) hoe verschillende soorten grafieken seizoensinvloeden in gegevens weergeven.

🎓 **Uitschieters**

Uitschieters liggen ver buiten de normale variatie in de gegevens.

🎓 **Langetermijncyclus**

Los van seizoensinvloeden kunnen gegevens een langetermijncyclus vertonen, zoals een economische neergang die langer dan een jaar duurt.

🎓 **Constante variantie**

Sommige gegevens vertonen in de loop der tijd constante schommelingen, zoals het energieverbruik overdag en 's nachts.

🎓 **Plotselinge veranderingen**

De gegevens kunnen een plotselinge verandering vertonen die nader onderzoek vereist. De plotselinge sluiting van bedrijven als gevolg van COVID veroorzaakte bijvoorbeeld veranderingen in de gegevens.

✅ Hier is een [voorbeeld van een tijdreeksdiagram](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) met de dagelijkse uitgaven aan in-gamevaluta over een periode van enkele jaren. Kun je in deze gegevens kenmerken herkennen die hierboven zijn genoemd?

![Uitgaven aan in-gamevaluta](../../../../translated_images/nl/currency.e7429812bfc8c608.webp)

## Oefening - aan de slag met gegevens over energieverbruik

Laten we zoeken naar patronen in het energieverbruik in het verleden die ons kunnen helpen het toekomstige verbruik te voorspellen.

> De gegevens in dit voorbeeld zijn afkomstig van de voorspellingswedstrijd GEFCom2014. Ze bestaan uit 3 jaar aan uurwaarden voor elektriciteitsbelasting en temperatuur tussen 2012 en 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli en Rob J. Hyndman, "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond", International Journal of Forecasting, vol. 32, nr. 3, pp. 896-913, juli-september 2016.

1. Open in de `working` map van deze les het _notebook.ipynb_ bestand. Begin met het toevoegen van bibliotheken waarmee je gegevens kunt laden en visualiseren

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Let op: je gebruikt de bestanden uit de meegeleverde `common` map, die je omgeving instelt en het downloaden van de gegevens afhandelt.

2. Bekijk vervolgens de gegevens als een dataframe met `load_data()` en `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Je ziet twee kolommen die de datum en de belasting weergeven:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Breng nu de gegevens in een grafiek in met `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![energiegrafiek](../../../../translated_images/nl/energy-plot.5fdac3f397a910bc.webp)

4. Breng nu de eerste week van juli 2014 in een grafiek door deze als invoer mee te geven aan de `energy` in het `[from date]: [to date]` patroon:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![juli](../../../../translated_images/nl/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

In de volgende les maak je een ARIMA-model om voorspellingen te genereren.

---

## 🚀 Uitdaging

Maak een lijst van alle sectoren en onderzoeksgebieden die volgens jou baat kunnen hebben bij tijdreeksvoorspellingen. Kun je een toepassing van deze technieken in de kunst bedenken? In de econometrie? Ecologie? Detailhandel? Industrie? Financiën? Waar nog meer?

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Herhaling en zelfstudie

Hoewel we ze hier niet behandelen, worden neurale netwerken soms gebruikt om klassieke methoden voor tijdreeksvoorspellingen te verbeteren. Lees er meer over [in dit artikel](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Opdracht

[Visualiseer nog enkele tijdreeksen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->