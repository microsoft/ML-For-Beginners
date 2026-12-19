# Teknikker innen maskinlæring

Prosessen med å bygge, bruke og vedlikeholde maskinlæringsmodeller og dataene de bruker, er svært forskjellig fra mange andre utviklingsarbeidsflyter. I denne leksjonen skal vi avmystifisere prosessen og skissere de viktigste teknikkene du trenger å kjenne til. Du vil:

- Forstå prosessene som ligger til grunn for maskinlæring, på et overordnet nivå.
- Utforske grunnleggende begreper som «modeller», «prediksjoner» og «treningsdata».

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![Maskinlæring for nybegynnere – teknikker innen maskinlæring](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klikk på bildet ovenfor for å se en kort video som går gjennom denne leksjonen.

## Introduksjon

På et overordnet nivå består arbeidet med å lage maskinlærings (ML) prosesser av en rekke trinn:

1. **Bestem hvilket spørsmål du vil stille**. De fleste ML-prosesser begynner med et spørsmål som ikke kan besvares av et enkelt program med betingelser eller en regelbasert motor. Disse spørsmålene dreier seg ofte om prediksjoner basert på en samling data.
2. **Samle inn og klargjør data**. For å kunne besvare spørsmålet trenger du data. Kvaliteten og noen ganger mengden av dataene dine avgjør hvor godt du kan besvare det opprinnelige spørsmålet. Visualisering av data er et viktig aspekt ved denne fasen. Fasen omfatter også å dele dataene inn i et treningssett og et testsett for å bygge en modell.
3. **Velg en treningsmetode**. Avhengig av spørsmålet og hva slags data du har, må du velge hvordan du vil trene en modell slik at den gjenspeiler dataene best mulig og gir nøyaktige prediksjoner basert på dem. Dette er delen av ML-prosessen som krever særskilt ekspertise og ofte betydelig eksperimentering.
4. **Tren modellen**. Med treningsdataene dine bruker du ulike algoritmer til å trene en modell til å gjenkjenne mønstre i dataene. Modellen kan benytte interne vekter som kan justeres for å prioritere enkelte deler av dataene fremfor andre, slik at modellen blir bedre.
5. **Evaluer modellen**. Du bruker data som modellen aldri har sett før (testdataene dine) fra det innsamlede datasettet for å se hvordan modellen fungerer.
6. **Justering av parametere**. Basert på hvordan modellen fungerer, kan du gjenta prosessen med andre parametere eller variabler som styrer hvordan algoritmene som brukes til å trene modellen, oppfører seg.
7. **Prediker**. Bruk nye inndata for å teste hvor nøyaktig modellen er.

## Hvilket spørsmål skal du stille?

Datamaskiner er spesielt gode til å oppdage skjulte mønstre i data. Denne egenskapen er svært nyttig for forskere som har spørsmål innen et bestemt fagområde som ikke enkelt kan besvares ved å lage en regelmotor basert på betingelser. I en aktuaroppgave kan en dataforsker for eksempel lage regler for hånd om dødeligheten blant røykere sammenlignet med ikke-røykere.

Når mange andre variabler tas med i beregningen, kan en ML-modell imidlertid være mer effektiv til å predikere framtidige dødelighetsrater basert på tidligere helsehistorikk. Et mer oppløftende eksempel kan være å lage værprediksjoner for april måned på et bestemt sted, basert på data som omfatter breddegrad, lengdegrad, klimaendringer, avstand til havet, jetstrømmens mønstre og mer.

✅ Denne [lysbildepresentasjonen](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) om værmodeller gir et historisk perspektiv på bruken av ML i væranalyse.  

## Oppgaver før byggingen

Før du begynner å bygge modellen, er det flere oppgaver du må fullføre. For å teste spørsmålet ditt og formulere en hypotese basert på modellens prediksjoner må du identifisere og konfigurere flere elementer.

### Data

For å kunne besvare spørsmålet ditt med en viss sikkerhet trenger du en god mengde data av riktig type. På dette stadiet må du gjøre to ting:

- **Samle inn data**. Ha den forrige leksjonen om rettferdighet i dataanalyse i mente, og samle inn dataene med omhu. Vær oppmerksom på kildene til dataene, eventuelle innebygde skjevheter og dokumenter hvor de kommer fra.
- **Klargjør data**. Det er flere trinn i prosessen med å klargjøre data. Du må kanskje samle dataene og normalisere dem hvis de kommer fra ulike kilder. Du kan forbedre kvaliteten og mengden på dataene med ulike metoder, for eksempel ved å konvertere strenger til tall (slik vi gjør i [Klyngedannelse](../../5-Clustering/1-Visualize/README.md)). Du kan også generere nye data basert på de opprinnelige (slik vi gjør i [Klassifisering](../../4-Classification/1-Introduction/README.md)). Du kan rense og redigere dataene (slik vi gjør før [Web App](../../3-Web-App/README.md) -leksjonen). Til slutt må du kanskje også gjøre dataene tilfeldige og stokke dem om, avhengig av treningsteknikkene dine.

✅ Når du har samlet inn og behandlet dataene, bør du undersøke om strukturen gjør det mulig å besvare spørsmålet du har tenkt å stille. Det kan hende at dataene ikke egner seg godt til oppgaven din, slik vi oppdager i leksjonene våre om [Klyngedannelse](../../5-Clustering/1-Visualize/README.md) leksjoner!

### Egenskaper og målvariabel

En [egenskap](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) er en målbar egenskap ved dataene dine. I mange datasett uttrykkes den som en kolonneoverskrift, for eksempel «dato», «størrelse» eller «farge». Egenskapsvariabelen din, vanligvis representert som `X` i kode,

En målvariabel er det du prøver å predikere. Målvariabelen, vanligvis representert som `y` i kode, er svaret på spørsmålet du prøver å stille om dataene dine: I desember, hvilken **farge** på gresskar vil være billigst? I San Francisco, hvilke nabolag vil ha de beste eiendoms **prisene**? Noen ganger omtales målvariabelen også som en etikettattributt.

### Velge egenskapsvariabel

🎓 **Valg og utvinning av egenskaper** Hvordan vet du hvilken variabel du skal velge når du bygger en modell? Du går sannsynligvis gjennom en prosess for valg eller utvinning av egenskaper for å finne de riktige variablene til modellen som gir best ytelse. Dette er imidlertid ikke det samme: «Utvinning av egenskaper lager nye egenskaper fra funksjoner av de opprinnelige egenskapene, mens valg av egenskaper returnerer et delsett av egenskapene.» ([kilde](https://wikipedia.org/wiki/Feature_selection))

### Visualiser dataene dine

En viktig del av verktøykassen til en dataforsker er muligheten til å visualisere data ved hjelp av flere utmerkede biblioteker, for eksempel Seaborn eller MatPlotLib. Når du viser dataene visuelt, kan du avdekke skjulte korrelasjoner som du kan dra nytte av. Visualiseringene kan også hjelpe deg med å oppdage skjevheter eller ubalanserte data (slik vi oppdager i [Klassifisering](../../4-Classification/2-Classifiers-1/README.md)).

### Del opp datasettet

Før du trener modellen, må du dele datasettet inn i to eller flere deler av ulik størrelse som likevel gjenspeiler dataene godt.

- **Trening**. Denne delen av datasettet tilpasses modellen for å trene den. Dette settet utgjør størstedelen av det opprinnelige datasettet.
- **Testing**. Et testdatasett er en uavhengig gruppe med data, ofte hentet fra de opprinnelige dataene, som du bruker til å bekrefte hvor godt den ferdige modellen fungerer.
- **Validering**. Et valideringssett er en mindre, uavhengig gruppe eksempler som du bruker til å justere modellens hyperparametere eller arkitektur for å forbedre modellen. Avhengig av størrelsen på dataene dine og spørsmålet du stiller, trenger du kanskje ikke å lage dette tredje settet (slik vi nevner i [Tidsserieprognoser](../../7-TimeSeries/1-Introduction/README.md)).

## Bygge en modell

Målet ditt er å bruke treningsdataene til å bygge en modell, eller en statistisk representasjon av dataene dine, ved hjelp av ulike algoritmer for å **trene** den. Når du trener en modell, eksponeres den for data, slik at den kan gjøre antakelser om mønstre den oppfatter, oppdager, validerer og godtar eller avviser.

### Bestem treningsmetode

Avhengig av spørsmålet og hva slags data du har, velger du en metode for å trene modellen. Når du går gjennom [Scikit-learns dokumentasjon](https://scikit-learn.org/stable/user_guide.html) – som vi bruker i dette kurset – kan du utforske mange måter å trene en modell på. Avhengig av erfaringen din må du kanskje prøve flere ulike metoder for å bygge den beste modellen. Du vil sannsynligvis gå gjennom en prosess der dataforskere evaluerer modellens ytelse ved å mate den med data den ikke har sett før, undersøke nøyaktighet, skjevheter og andre forhold som svekker kvaliteten, og velge den mest hensiktsmessige treningsmetoden for oppgaven.

### Tren en modell

Når du har treningsdataene klare, kan du «tilpasse» dem for å lage en modell. Du vil se at mange ML-biblioteker har koden «model.fit» – det er da du sender inn egenskapsvariabelen som en matrise med verdier (vanligvis «X») og en målvariabel (vanligvis «y»).

### Evaluer modellen

Når treningsprosessen er fullført (kan det kreve mange iterasjoner, eller «epoker», å trene en stor modell), kan du evaluere modellens kvalitet ved å bruke testdata til å måle ytelsen. Dette er et delsett av de opprinnelige dataene som modellen ikke har analysert tidligere. Du kan skrive ut en tabell med måltall for modellens kvalitet.

🎓 **Modelltilpasning**

Innen maskinlæring viser modelltilpasning til hvor nøyaktig modellens underliggende funksjon er når den prøver å analysere data den ikke kjenner fra før.

🎓 **Undertilpasning** og **overtilpasning** er vanlige problemer som svekker modellens kvalitet. Modellen kan enten passe for dårlig eller for godt. Dette gjør at modellens prediksjoner enten ligger for nært eller for langt unna treningsdataene. En overtilpasset modell predikerer treningsdataene for godt fordi den har lært detaljene og støyen i dataene altfor godt. En undertilpasset modell er unøyaktig fordi den verken kan analysere treningsdataene eller data den ikke har «sett» før, på en nøyaktig måte.

![overtilpasset modell](../../../../translated_images/no/overfitting.1c132d92bfd93cb6.webp)
> Infografikk av [Jen Looper](https://twitter.com/jenlooper)

## Justering av parametere

Når den innledende treningen er fullført, bør du undersøke modellens kvalitet og vurdere å forbedre den ved å justere «hyperparameterne». Les mer om prosessen [i dokumentasjonen](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prediksjon

Nå kan du bruke helt nye data til å teste hvor nøyaktig modellen er. I en «anvendt» ML-situasjon, der du bygger nettressurser som skal bruke modellen i produksjon, kan denne prosessen innebære å samle inn brukerinndata (for eksempel et knappetrykk) for å angi en variabel og sende den til modellen for inferens eller evaluering.

I disse leksjonene vil du lære hvordan du bruker disse trinnene til å klargjøre, bygge, teste, evaluere og predikere – alt en dataforsker gjør, og mer til – etter hvert som du nærmer deg målet om å bli ML-ingeniør med fullstack-kompetanse.

---

## 🚀 Utfordring

Tegn et flytskjema som viser trinnene en som jobber med maskinlæring, går gjennom. Hvor i prosessen befinner du deg nå? Hvor tror du det blir vanskelig? Hva virker enkelt for deg?

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Repetisjon og selvstudium

Søk på nettet etter intervjuer med dataforskere som forteller om arbeidshverdagen sin. Her er [ett](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Oppgave

[Intervju en dataforsker](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->