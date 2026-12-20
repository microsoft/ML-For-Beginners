# Maskinlæringsteknikker

Processen med at udvikle, bruge og vedligeholde maskinlæringsmodeller og de data, de bruger, adskiller sig markant fra mange andre udviklingsarbejdsgange. I denne lektion afmystificerer vi processen og gennemgår de vigtigste teknikker, du skal kende. Du vil:

- Få en grundlæggende forståelse af processerne bag maskinlæring.
- Udforske grundbegreber som 'modeller', 'forudsigelser' og 'træningsdata'.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML for begyndere – maskinlæringsteknikker](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klik på billedet ovenfor for at se en kort video, der gennemgår denne lektion.

## Introduktion

På et overordnet plan består håndværket i at skabe maskinlæringsprocesser ((ML)) af en række trin:

1. **Beslut, hvilket spørgsmål du vil stille**. De fleste ML-processer starter med et spørgsmål, der ikke kan besvares med et simpelt program med betingelser eller en regelbaseret motor. Disse spørgsmål handler ofte om forudsigelser baseret på en samling data.
2. **Indsaml og klargør data**. For at kunne besvare dit spørgsmål skal du bruge data. Kvaliteten og nogle gange mængden af dine data afgør, hvor godt du kan besvare dit oprindelige spørgsmål. Visualisering af data er en vigtig del af denne fase. Fasen omfatter også opdeling af dataene i en træningsgruppe og en testgruppe, som bruges til at bygge en model.
3. **Vælg en træningsmetode**. Afhængigt af dit spørgsmål og dine datas karakter skal du vælge, hvordan du vil træne en model, så den bedst muligt afspejler dine data og kan lave præcise forudsigelser ud fra dem. Dette er den del af din ML-proces, der kræver særlig ekspertise og ofte en betydelig mængde eksperimentering.
4. **Træn modellen**. Med dine træningsdata bruger du forskellige algoritmer til at træne en model i at genkende mønstre i dataene. Modellen kan udnytte interne vægte, der kan justeres, så bestemte dele af dataene vægtes højere end andre, hvilket bidrager til at skabe en bedre model.
5. **Evaluer modellen**. Du bruger data, modellen aldrig har set før (dine testdata) fra den indsamlede datamængde for at se, hvordan modellen klarer sig.
6. **Justering af parametre**. Ud fra modellens ydeevne kan du gentage processen med forskellige parametre eller variabler, der styrer, hvordan algoritmerne, som bruges til at træne modellen, opfører sig.
7. **Lav forudsigelser**. Brug nye input til at teste modellens nøjagtighed.

## Hvilket spørgsmål skal du stille?

Computere er særligt gode til at finde skjulte mønstre i data. Denne evne er meget nyttig for forskere, der har spørgsmål om et bestemt område, som ikke nemt kan besvares ved at oprette en regelmotor baseret på betingelser. En dataforsker kunne for eksempel ud fra en aktuarmæssig opgave udarbejde regler for dødeligheden blandt rygere sammenlignet med ikke-rygere.

Når mange andre variabler inddrages, kan en ML-model imidlertid vise sig at være mere effektiv til at forudsige fremtidige dødelighedsrater på grundlag af tidligere helbredsoplysninger. Et mere muntert eksempel kunne være at forudsige vejret for april måned et bestemt sted ud fra data om breddegrad, længdegrad, klimaforandringer, afstand til havet, jetstrømmens mønstre med mere.

✅ Dette [diasæt](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) om vejrmodeller giver et historisk perspektiv på brugen af ML i vejranalyse.  

## Opgaver før modelbygningen

Før du begynder at bygge din model, er der flere opgaver, du skal udføre. For at teste dit spørgsmål og opstille en hypotese baseret på en models forudsigelser skal du identificere og konfigurere flere elementer.

### Data

For at kunne besvare dit spørgsmål med en vis sikkerhed skal du bruge en tilstrækkelig mængde data af den rette type. På dette trin skal du gøre to ting:

- **Indsaml data**. Husk den foregående lektion om retfærdighed i dataanalyse, og indsaml dine data omhyggeligt. Vær opmærksom på datakilderne, eventuelle iboende skævheder, og dokumentér dataenes oprindelse.
- **Klargør data**. Der er flere trin i processen med at klargøre data. Du skal måske samle dataene og normalisere dem, hvis de kommer fra forskellige kilder. Du kan forbedre dataenes kvalitet og mængde på forskellige måder, f.eks. ved at konvertere strenge til tal (som vi gør i [Klyngedannelse](../../5-Clustering/1-Visualize/README.md)). Du kan også generere nye data på grundlag af de oprindelige (som vi gør i [Klassifikation](../../4-Classification/1-Introduction/README.md)). Du kan rense og redigere dataene (som vi gør inden [Webappen](../../3-Web-App/README.md) -lektionen). Afhængigt af dine træningsteknikker skal du måske også gøre dataene tilfældige og blande dem.

✅ Når du har indsamlet og behandlet dine data, så brug et øjeblik på at undersøge, om deres struktur gør det muligt at besvare det tilsigtede spørgsmål. Det kan vise sig, at dataene ikke egner sig godt til den pågældende opgave, som vi opdager i vores [Klyngedannelse](../../5-Clustering/1-Visualize/README.md) -lektioner!

### Egenskaber og målvariabel

En [egenskab](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) er en målbar egenskab ved dine data. I mange datasæt vises den som en kolonneoverskrift, f.eks. 'dato', 'størrelse' eller 'farve'. Din egenskabsvariabel, som normalt repræsenteres som `X` i kode, er den inputvariabel, der bruges til at træne en model.

En målvariabel er det, du forsøger at forudsige. Målvariablen, som normalt repræsenteres som `y` i kode, angiver svaret på det spørgsmål, du forsøger at stille til dine data: Hvilke græskar bliver billigst i december? Hvilke kvarterer i San Francisco får de bedste ejendoms- **pris** er? **pris**? Nogle gange kaldes målvariablen også en labelattribut.

### Valg af egenskabsvariabel

🎓 **Valg og udtræk af egenskaber** Hvordan ved du, hvilken variabel du skal vælge, når du bygger en model? Du vil sandsynligvis gennemgå en proces med valg eller udtræk af egenskaber for at finde de rette variabler til den bedst mulige model. Det er dog ikke det samme: "Udtræk af egenskaber skaber nye egenskaber ud fra funktioner af de oprindelige egenskaber, mens valg af egenskaber returnerer et delmængde af egenskaberne." ([kilde](https://wikipedia.org/wiki/Feature_selection))

### Visualisér dine data

En vigtig del af en dataforskers værktøjskasse er muligheden for at visualisere data ved hjælp af flere fremragende biblioteker, såsom Seaborn eller MatPlotLib. En visuel fremstilling af dine data kan hjælpe dig med at finde skjulte korrelationer, som du kan udnytte. Visualiseringerne kan også hjælpe dig med at opdage skævheder eller ubalancerede data (som vi opdager i [Klassifikation](../../4-Classification/2-Classifiers-1/README.md)).

### Opdel dit datasæt

Før træningen skal du opdele datasættet i to eller flere dele af forskellig størrelse, som stadig repræsenterer dataene godt.

- **Træning**. Denne del af datasættet tilpasses modellen for at træne den. Dette sæt udgør størstedelen af det oprindelige datasæt.
- **Test**. Et testdatasæt er en uafhængig gruppe data, ofte indsamlet fra de oprindelige data, som du bruger til at bekræfte den byggede models ydeevne.
- **Validering**. Et valideringssæt er en mindre, uafhængig gruppe eksempler, som du bruger til at justere modellens hyperparametre eller arkitektur for at forbedre modellen. Afhængigt af dine datas størrelse og det spørgsmål, du stiller, behøver du måske ikke at oprette dette tredje sæt (som vi bemærker i [Tidsserieprognoser](../../7-TimeSeries/1-Introduction/README.md)).

## Byg en model

Ved hjælp af dine træningsdata er målet at bygge en model, eller en statistisk repræsentation af dine data, med forskellige algoritmer for at **træne** den. Når en model trænes, eksponeres den for data, så den kan danne antagelser om de mønstre, den ser ud til at finde, validere dem og acceptere eller afvise dem.

### Vælg en træningsmetode

Afhængigt af dit spørgsmål og dine datas karakter vælger du en metode til at træne modellen. Ved at gennemgå [Scikit-learns dokumentation](https://scikit-learn.org/stable/user_guide.html) – som vi bruger på dette kursus – kan du udforske mange måder at træne en model på. Afhængigt af din erfaring skal du måske prøve flere forskellige metoder for at bygge den bedste model. Du vil sandsynligvis gennemgå en proces, hvor dataforskere vurderer en models ydeevne ved at tilføre den data, den ikke har set før, kontrollere nøjagtighed, skævhed og andre problemer, der forringer kvaliteten, og vælge den mest passende træningsmetode til opgaven.

### Træn en model

Når du har dine træningsdata, er du klar til at 'tilpasse' dem for at skabe en model. Du vil bemærke, at mange ML-biblioteker indeholder koden 'model.fit' – det er på dette tidspunkt, du sender din egenskabsvariabel ind som en matrix af værdier (normalt 'X') og en målvariabel (normalt 'y').

### Evaluer modellen

Når træningsprocessen er fuldført (det kan kræve mange gentagelser eller 'epoker' at træne en stor model), kan du evaluere modellens kvalitet ved at bruge testdata til at måle dens ydeevne. Disse data er en delmængde af de oprindelige data, som modellen ikke tidligere har analyseret. Du kan udskrive en tabel med målinger af modellens kvalitet.

🎓 **Tilpasning af modellen**

Inden for maskinlæring henviser tilpasning af en model til, hvor præcist modellens underliggende funktion analyserer data, den ikke kender.

🎓 **Undertilpasning** og **overtilpasning** er almindelige problemer, der forringer modellens kvalitet, fordi modellen enten tilpasses for lidt eller for meget. Det får modellen til at lave forudsigelser, der enten ligger for tæt på eller for langt fra træningsdataene. En overtilpasset model forudsiger træningsdataene alt for godt, fordi den har lært dataenes detaljer og støj for godt. En undertilpasset model er upræcis, fordi den hverken kan analysere træningsdataene eller data, den endnu ikke har 'set', nøjagtigt.

![overtilpasset model](../../../../translated_images/da/overfitting.1c132d92bfd93cb6.webp)
> Infografik af [Jen Looper](https://twitter.com/jenlooper)

## Justering af parametre

Når den indledende træning er fuldført, skal du undersøge modellens kvalitet og overveje at forbedre den ved at justere dens 'hyperparametre'. Læs mere om processen [i dokumentationen](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Forudsigelse

Nu kan du bruge helt nye data til at teste modellens nøjagtighed. I en 'anvendt' ML-sammenhæng, hvor du bygger webelementer, der bruger modellen i produktion, kan processen indebære indsamling af brugerinput (f.eks. et tryk på en knap) for at angive en variabel og sende den til modellen til inferens eller evaluering.

I disse lektioner lærer du at bruge disse trin til at klargøre, bygge, teste, evaluere og lave forudsigelser – alle en dataforskers arbejdsopgaver og mere til – mens du fortsætter din rejse mod at blive ML-ingeniør med kompetencer inden for hele stakken.

---

## 🚀Udfordring

Tegn et rutediagram, der viser trinene i en ML-praktikers arbejde. Hvor i processen befinder du dig lige nu? Hvor tror du, du vil støde på vanskeligheder? Hvad virker nemt for dig?

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Gennemgang og selvstudium

Søg online efter interviews med dataforskere, der fortæller om deres daglige arbejde. Her er [ét](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Opgave

[Interview en dataforsker](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->