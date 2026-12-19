# Tekniker för maskininlärning

Processen för att bygga, använda och underhålla maskininlärningsmodeller och de data de använder skiljer sig mycket från många andra utvecklingsflöden. I den här lektionen ska vi avmystifiera processen och beskriva de viktigaste teknikerna du behöver känna till. Du kommer att:

- Förstå processerna bakom maskininlärning på en övergripande nivå.
- Utforska grundläggande begrepp som ”modeller”, ”förutsägelser” och ”träningsdata”.

## [Förkunskapstest](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML för nybörjare – tekniker för maskininlärning](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klicka på bilden ovan för en kort video som går igenom den här lektionen.

## Introduktion

På en övergripande nivå består arbetet med att skapa maskininlärnings (ML) processer av ett antal steg:

1. **Bestäm vilken fråga du vill ställa**. De flesta ML-processer börjar med en fråga som inte kan besvaras med ett enkelt villkorsbaserat program eller en regelbaserad motor. Frågorna handlar ofta om förutsägelser baserade på en samling data.
2. **Samla in och förbered data**. För att kunna besvara frågan behöver du data. Kvaliteten och ibland mängden data avgör hur väl du kan besvara den ursprungliga frågan. Att visualisera data är en viktig del av den här fasen. Den omfattar också att dela upp data i en träningsgrupp och en testgrupp för att bygga en modell.
3. **Välj en träningsmetod**. Beroende på frågan och dina datas beskaffenhet behöver du välja hur du vill träna en modell så att den återspeglar dina data på bästa sätt och kan göra korrekta förutsägelser utifrån dem. Det här är den del av ML-processen som kräver särskild expertis och ofta en hel del experimenterande.
4. **Träna modellen**. Med hjälp av träningsdata använder du olika algoritmer för att träna en modell att känna igen mönster i data. Modellen kan använda interna vikter som går att justera för att ge vissa delar av data större vikt än andra, så att en bättre modell kan byggas.
5. **Utvärdera modellen**. Du använder data som modellen aldrig tidigare har sett (dina testdata) från den insamlade datamängden för att se hur modellen presterar.
6. **Justera parametrar**. Utifrån modellens prestanda kan du göra om processen med andra parametrar, eller variabler, som styr beteendet hos algoritmerna som används för att träna modellen.
7. **Gör förutsägelser**. Använd nya indata för att testa hur korrekta modellens förutsägelser är.

## Vilken fråga ska ställas?

Datorer är särskilt bra på att upptäcka dolda mönster i data. Den här förmågan är mycket användbar för forskare som har frågor om ett visst område som inte enkelt kan besvaras genom att skapa en villkorsbaserad regelmotor. Inom aktuariearbete kan en datavetare till exempel skapa manuella regler kring dödligheten bland rökare jämfört med icke-rökare.

När många andra variabler tas med i beräkningen kan dock en ML-modell visa sig vara effektivare för att förutsäga framtida dödlighet utifrån tidigare sjukdomshistorik. Ett gladare exempel kan vara att göra väderprognoser för april månad på en viss plats, utifrån data som omfattar latitud, longitud, klimatförändringar, närhet till havet, jetströmmens mönster med mera.

✅ Den här [bildpresentationen](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) om vädermodeller ger ett historiskt perspektiv på hur ML används inom väderanalys.  

## Förberedande uppgifter

Innan du börjar bygga modellen behöver du slutföra flera uppgifter. För att testa frågan och formulera en hypotes utifrån modellens förutsägelser behöver du identifiera och konfigurera flera delar.

### Data

För att kunna besvara frågan med någon grad av säkerhet behöver du en rejäl mängd data av rätt typ. I det här skedet behöver du göra två saker:

- **Samla in data**. Tänk på den föregående lektionen om rättvisa i dataanalys och samla in data med omsorg. Var medveten om varifrån data kommer och vilka inneboende skevheter den kan ha, och dokumentera dess ursprung.
- **Förbered data**. Det finns flera steg i processen för att förbereda data. Du kan behöva sammanställa data och normalisera den om den kommer från olika källor. Du kan förbättra datans kvalitet och mängd med olika metoder, till exempel genom att omvandla strängar till tal (som vi gör i [Klustring](../../5-Clustering/1-Visualize/README.md)). Du kan också skapa nya data utifrån originaldata (som vi gör i [Klassificering](../../4-Classification/1-Introduction/README.md)). Du kan rensa och redigera data (som vi gör inför [webbapp](../../3-Web-App/README.md) -lektionen). Slutligen kan du också behöva slumpa om och blanda data, beroende på dina träningstekniker.

✅ När du har samlat in och bearbetat dina data bör du fundera på om deras struktur gör det möjligt att besvara frågan du tänkt dig. Det kan hända att data inte fungerar särskilt bra för den uppgift du har, vilket vi upptäcker i våra [klustrings](../../5-Clustering/1-Visualize/README.md) lektioner!

### Egenskaper och målvariabel

En [egenskap](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) är en mätbar egenskap hos dina data. I många datamängder uttrycks den som en kolumnrubrik, till exempel ”datum”, ”storlek” eller ”färg”. Egenskapsvariabeln, som vanligtvis representeras som `X` i kod, står för den indata som används för att träna en modell.

Ett mål är något du försöker förutsäga. Målvariabeln, som vanligtvis representeras som `y` i kod, är svaret på frågan du försöker ställa om dina data: i december, vilken **färg på** pumpor blir billigast? I San Francisco, vilka områden kommer att ha de bästa fastighets **priserna**? Ibland kallas målvariabeln också för en etikettattribut.

### Välj din egenskapsvariabel

🎓 **Urval och extraktion av egenskaper** Hur vet du vilken variabel du ska välja när du bygger en modell? Du går förmodligen igenom en process för urval eller extraktion av egenskaper för att välja rätt variabler till den modell som presterar bäst. De är dock inte samma sak: ”Extraktion av egenskaper skapar nya egenskaper utifrån funktioner av de ursprungliga egenskaperna, medan urval av egenskaper väljer ut en delmängd av egenskaperna.” ([källa](https://wikipedia.org/wiki/Feature_selection))

### Visualisera dina data

En viktig del av en datavetares verktygslåda är möjligheten att visualisera data med hjälp av flera utmärkta bibliotek, som Seaborn eller MatPlotLib. En visuell representation av dina data kan hjälpa dig att upptäcka dolda samband som du kan dra nytta av. Visualiseringarna kan också hjälpa dig att upptäcka skevheter eller obalanserade data (som vi upptäcker i [Klassificering](../../4-Classification/2-Classifiers-1/README.md)).

### Dela upp datamängden

Innan träningen behöver du dela upp datamängden i två eller flera delar av olika storlek, som ändå representerar data väl.

- **Träning**. Den här delen av datamängden anpassas till modellen för att träna den. Den utgör majoriteten av den ursprungliga datamängden.
- **Testning**. En testdatamängd är en oberoende grupp data, ofta hämtad från originaldata, som du använder för att kontrollera den färdigbyggda modellens prestanda.
- **Validering**. En valideringsmängd är en mindre, oberoende grupp exempel som du använder för att finjustera modellens hyperparametrar eller arkitektur och förbättra modellen. Beroende på datamängdens storlek och frågan du ställer kanske du inte behöver skapa den här tredje uppsättningen (som vi nämner i [Tidsserieprognoser](../../7-TimeSeries/1-Introduction/README.md)).

## Bygga en modell

Med hjälp av träningsdata är målet att bygga en modell, eller en statistisk representation av dina data, med olika algoritmer för att **träna** den. När du tränar en modell får den ta del av data, vilket låter den göra antaganden om upplevda mönster som den upptäcker, validerar och sedan godtar eller förkastar.

### Bestäm träningsmetod

Beroende på frågan och dina datas beskaffenhet väljer du en metod för att träna modellen. Genom att gå igenom [Scikit-learns dokumentation](https://scikit-learn.org/stable/user_guide.html) – som vi använder i den här kursen – kan du utforska många sätt att träna en modell. Beroende på din erfarenhet kan du behöva prova flera olika metoder för att bygga den bästa modellen. Du kommer sannolikt att gå igenom en process där datavetare utvärderar en modells prestanda genom att mata den med data som den inte har sett, kontrollera noggrannhet, skevhet och andra problem som försämrar kvaliteten samt välja den träningsmetod som passar bäst för uppgiften.

### Träna en modell

Med träningsdata till hands är du redo att ”anpassa” modellen för att skapa en modell. Du kommer att märka att det i många ML-bibliotek finns kod som heter ”model.fit” – det är då du skickar in egenskapsvariabeln som en matris med värden (vanligtvis ”X”) och en målvariabel (vanligtvis ”y”).

### Utvärdera modellen

När träningsprocessen är klar (det kan krävas många iterationer, eller ”epoker”, för att träna en stor modell), kan du utvärdera modellens kvalitet genom att använda testdata för att bedöma dess prestanda. Dessa data är en delmängd av originaldata som modellen inte tidigare har analyserat. Du kan skriva ut en tabell med mått på modellens kvalitet.

🎓 **Modellanpassning**

Inom maskininlärning syftar modellanpassning på hur väl modellens underliggande funktion fungerar när den försöker analysera data som den inte känner till.

🎓 **Underanpassning** och **överanpassning** är vanliga problem som försämrar modellens kvalitet, eftersom modellen anpassas antingen för dåligt eller för bra. Det leder till att modellen gör förutsägelser som ligger antingen för nära eller för långt från träningsdata. En överanpassad modell förutsäger träningsdata alltför väl eftersom den har lärt sig detaljerna och bruset i data alltför väl. En underanpassad modell är inte korrekt, eftersom den varken kan analysera träningsdata eller data som den ännu inte har ”sett” på ett tillförlitligt sätt.

![överanpassad modell](../../../../translated_images/sv/overfitting.1c132d92bfd93cb6.webp)
> Infografik av [Jen Looper](https://twitter.com/jenlooper)

## Justera parametrar

När den första träningen är klar kan du granska modellens kvalitet och fundera på om du kan förbättra den genom att justera dess ”hyperparametrar”. Läs mer om processen [i dokumentationen](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Förutsägelse

Nu kan du använda helt nya data för att testa hur korrekta modellens förutsägelser är. I ett ”tillämpat” ML-sammanhang, där du bygger webbresurser som ska använda modellen i produktion, kan processen innebära att samla in användarindata (till exempel ett knapptryck) för att ange en variabel och skicka den till modellen för inferens eller utvärdering.

I de här lektionerna får du lära dig hur du använder stegen för att förbereda, bygga, testa, utvärdera och göra förutsägelser – alla de moment som ingår i en datavetares arbete och mer därtill, medan du fortsätter din resa mot att bli ML-ingenjör med ”full stack”-kompetens.

---

## 🚀Utmaning

Rita ett flödesschema som visar stegen i en ML-utövares arbete. Var befinner du dig i processen just nu? Var tror du att du kommer att stöta på svårigheter? Vad verkar enkelt för dig?

## [Kunskapstest](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Repetition och självstudier

Sök på nätet efter intervjuer med datavetare som berättar om sitt dagliga arbete. Här är [en](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Uppgift

[Intervjua en datavetare](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->