# Granskning av repositoryts hälsa

Granskningsdatum: **9 december 2026**. Ursprunglig baslinje: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Senare korrigeringar och kandidatvalideringar använde de separat identifierade grenar som beskrivs nedan; detta är **inte** en enda fullständig certifiering efter korrigering av alla handledningar.

Granskningen följde `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, och `TROUBLESHOOTING.md`. Sparse checkout uteslöt genererade `translations/` och `translated_images/`. Korrigeringarna gäller endast engelska källor; genererade översättningar av kursmaterialet måste synkroniseras igen via Co-op Translator. Befintliga författare, tack, licensiering och platshållare för övningar för elever har bevarats.

## 1. Sammanfattning

**Övergripande hälsa: 5/10, preliminärt.** Detta är en bedömning från en underhållsansvarig, inte ett statistiskt kvalitetsmått. Körning, teknisk korrekthet, länkar, säkerhetsvalidering och underhållsautomatisering får vardera 1/2: väsentliga förbättringar har verifierats, men inget av dessa områden är helt avklarat. Poängen ska inte tolkas som ett godkännande för release.

Den första körningsloggen innehåller **51 notebooks: 20 godkända, 22 misslyckade och 9 blockerade eftersom R inte var tillgängligt**. Av 42 Python-notebooks slutfördes 20 inledningsvis; tomma övningar ingår i dessa råa antal. Riktade omkörningar verifierade senare reparerade lösningar, återställd startstruktur, faktiska Flask-prediktioner, ONNX-inferens, quizapplikationen och Docsify-navigering. En tom startfil som går igenom är bara ett parsertest/av körningen, inte ett bevis på att lektionen är genomförd.

Nio riktade korrigerings-PR:er öppnades. GitHub rapporterade senare att alla nio hade slagits samman; sammanslagningarna skedde utanför den här sessionens merge-kommandon. Alla 25 redan öppna PR:er granskades med skydd mot ändrad HEAD; två körningsgranskningar uppdaterades efter att deras långa körningar hade slutförts. De sju ursprungliga ärendena är fortfarande öppna, med åtgärdsbeslut och utkast till kommentarer nedan.

### De 10 främsta kvarstående riskerna och besluten

1. **Läckage i utvärderingen:** klassificeringsdata omsamplas före uppdelningen i tränings-/och testdata i den ursprungliga källan. #1069 är den grundläggande korrigeringen; dess kombinerade Python-validering med #1070 godkändes, men den behöver fortfarande granskas av en underhållsansvarig.
2. **Ofullständig kvalificering mellan språk:** nio R-notebooks och nio Rmd-källor kördes inte/renderades. Kompatibilitet med R-paket och HTML genererad av R kan inte certifieras utifrån Python-körningar.
3. **Föråldrade reinforcement-API:er:** #Gymnasium-lösningen i 1087 körs, men migreringen är fortfarande en befintlig funktions-PR som behöver granskas. En stokastisk körning gav ett genomsnitt på 190.17 i belöning; det visade inte att CartPole-v1 hade lösts.
4. **Olöst säkerhetseftersläpning:** baslinjen innehöll 26 Dependabot-aviseringar och 60 aviseringar från kodskanning. Lokala rena granskningar av utvalda miljöer avskriver inte dessa aviseringar och fastställer inte heller säkerheten för hela repot.
5. **Genererad R-HTML:** 57 aviseringar från kodskanning gäller genererad R-HTML/innehåll från leverantörer. Generera på nytt med en R-verktygskedja som stöds och kör skanningen igen; redigera inte manuellt paketerade/minifierade bibliotek.
6. **Externa dataförutsättningar:** Lösningarna för hotellrecensioner kräver Kaggle-datauppsättningen och härledda filer, som hämtas separat. Inga krav på autentisering, licensiering eller nedladdning av datauppsättningar har kringgåtts.
7. **ARIMA-semantik:** timvis/tensor-kompatibilitet är reparerad, men README-horisontens/axelkorrigeringar i #1072 är fortfarande ett separat granskningsbeslut. Slå inte samman tabellen med extra mål i #1065.
8. **Kvarstående länkproblem:** 29 unika externa mål gav inledningsvis 404/410, och 32 kunde inte verifieras. Elva utgångna R-quizlänkar ersattes, men den fullständiga länkkontrollen kördes inte om på en enda slutlig kombinerad revision.
9. **Ofullständiga automatiserade grindar:** nuvarande byggarbetsflöden kvalificerar inte varje Python-/och R-lösning, dataförutsättning och länk vid varje PR. Repo:s automatiska sammanslagning är inaktiverad; den har inte kringgåtts.
10. **Releaseursprung använder fortfarande mallartefakter:** SLSA-utdatakopplingen är reparerad, men arbetsflödet skapar fortfarande platshållarartefakter. En underhållsansvarig måste välja verkliga releaseobjekt eller ta bort den oanvända mallen.

### Miljö och täckning

| Område | Uppmätt resultat |
|---|---|
| Python | Isolerad Python 3.11.14-miljö; källkörning i tillfälliga kopior |
| Testad kärnstack | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Andra testade körmiljöer | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` inte tillgängligt; Dockers Linux-motor var inte tillgänglig. Inget påstående om en R 4.x- eller devcontainer-byggnad |
| Quizintegritet | 52 engelska quiz-ID:n, 156 frågor, exakt en svarsnyckel per fråga |
| Länkinventering | 1 409 extraherade länkomnämnanden; 570 unika externa URL:er: 509 fungerade, 29 gav HTTP 404/410, 32 blockerade/overifierade; fyra interna mål saknades faktiskt |
| Docsify | Version 4.13.1 renderades; rotens sidofält hade 19 länkar; navigeringen till lektionen om regressionstester renderades med 15 sidofältslänkar och quiz-ID:n 9/10 |
| Innehållsgranskning | Riktad teknisk granskning av fel, API:er, utvärderingsordning, prognossemantik och quiz; inte en uttömmande oberoende verifiering av varje textpåstående, diagram eller författarangivelse |

Beroende/importinventeringen omfattar Python-hjälpfunktioner och notebook-celler, Python-kravmanifestet, båda npm-manifesten/låsningfiler och R-biblioteksdeklarationer. Antal och föråldrade API:er nedan är mer tillförlitliga än att anta att varje deklarerat beroende är separat låst eller testat.

## 2. Resultat per lektion

Tabellen skiljer mellan en körd lösning och en startfil som innehåller övningar. **R blockerad** innebär att varken R-notebooken eller motsvarande Rmd kvalificerades. **N/A** betyder att lektionen saknar motsvarande notebook, inte att texten har certifierats oberoende.

Kolumnen med trasiga länkar räknar unika externa mål som returnerade 404/410 i den ursprungliga ögonblicksbilden inom lektionsträdet. Noll utesluter inte blockerade förfrågningar, innehåll som ger soft-404, generiska länkar till quizstartsidor eller saknade interna mål. Alla 26 granskade par av engelska lektions-README:er och quiz korrigerades och kontrollerades mot de aktuella titlarna i #1097.

| Lektion | Körningar (Py/R) | Korrekthetsproblem / begränsningar | Föråldrade API:er | Trasiga länkar, baslinje | Åtgärd |
|---|---|---|---|---:|---|
| 1. Introduktion till ML | N/A / N/A | Tre quizbegrepp behövde snävare formulering; inget påstående om att all ML simulerar en hjärna | Inget fastställt vid riktad textgranskning | 0 | #1104 ändrar fyra engelska quizsträngar |
| 2. ML:s historia | N/A / N/A | Inget riktat tekniskt fel fastställt; historiska påståenden har inte kontrollerats uttömmande mot källor | N/A | 0 | Quizlänkar korrigerade; behåll uppföljningen av innehållsgranskningen |
| 3. Rättvisa | N/A / N/A | Ersättningar för resurser om ansvarsfull AI löste länkarna oberoende | Utgångna resursdestinationer | 0 | #1046 granskades; automatisk sammanslagning avvisades av repots policy |
| 4. ML-tekniker | N/A / N/A | Inget riktat fel fastställt; ingen fullständig korrekthetscertifiering | N/A | 0 | Quizlänkar korrigerade |
| 5. Regressionsverktyg | Lösningen godkändes; tom startfil godkändes i röktest efter återställning / R blockerad | Tom startfil ska förbli en övning, inte en kopierad lösning | Inget som blockerar Python-lösningen | 1 | #1096 sammanslagen; R-validering krävs fortfarande |
| 6. Regressionsdata | Python-startfilens/lösning godkändes / R blockerad | Inget nytt körningsfel fastställt | Inget blockerande Python-API hittades | 0 | Behåll skillnaden mellan lösningsutdata och nybörjarövning |
| 7. Linjär / polynomregression | Python godkändes / R blockerad | Föreslagen ersättning i #1057 pekar på ett avsnitt om logtransformering | Resurslänk, inte modell-API | 3 | Förslag om ankarlänk till polynom infogat; #1048 omfattar flera R-länkar/bilder |
| 8. Logistisk regression | Python godkändes / R blockerad | Inget nytt körningsfel fastställt | Borttaget mål i pandas-dokumentationen behöver en korrekt matchad ersättning | 1 | Bevara modellsemantiken; slutför R-/och länkkvalificeringen |
| 9. UFO-webbapp | Lösningen godkändes; startfilen klarade röktestet / N/A | Test av verklig prediktion/och egenskapernas ordning godkändes efter/validerings- och installationskorrigeringar; inget korrekthetspåstående | Varningar kvarstår i oförändrad träningsnotebook | 0 | #1096 och #1100 sammanslagna |
| 10. Introduktion till klassificering | Lösningen godkändes; kördes även om med kandidatfixar / R blockerad | SMOTE måste användas efter uppdelning av originaldata; den gamla balanserade CSV-filen måste genereras på nytt | Korrigering av utvärderingsordning, inte bara syntax | 2 | #1069 granskades; fyra kombinerade Python-körningar av lösningen godkändes |
| 11. Första klassificerarna | Baslinjen misslyckades; kandidatlösningen godkändes / R blockerad | Bevara den uttryckliga avsikten med OvR och ta samtidigt bort det föråldrade argumentet | Borttaget `multi_class` | 3 | #1070 + #Den kombinerade körningen med 1069 godkändes; inte oberoende CI för PR-head |
| 12. Fler klassificerare | Lösningen godkändes; omkörningen av kandidaten godkändes / R blockerad | Ärver problemet med/utvärderingsordningen för klassificeringsdata | Inget separat blockerande API fastställt | 2 | #1069; R och källänkar behöver fortfarande kvalificeras |
| 13. Tillämpad klassificering | Lösningen godkändes; inbyggd ONNX-inferens och inferens i webbläsaren godkändes / N/A | Samma oro för dataläckage; inferensröktest är inte en korrekthetsvalidering | Den befintliga CDN-körtiden i webbläsaren läste också in modellen | 0 | #1069 granskades; sojasåsvärden gavs `japanese` i båda körmiljöerna |
| 14. Visualisering av klustring | Baslinjen misslyckades; den fullständiga reparerade lösningen godkändes / R blockerad | Begränsa korrelationen till numeriska egenskaper | `corr` blandade typer; seaborn `FacetGrid(size=...)` | 3 | #1098 sammanslagen; numeriska/diagraminvarianter godkändes |
| 15. K-means | Baslinjen misslyckades; den fullständiga reparerade lösningen godkändes / R blockerad | Testernotebooken klassificerar felaktigt ett kontinuerligt mål; har avsiktligt inte omarbetats | Positionell seaborn `lineplot`; cell med prosa märkt som Python | 2 | #1098 sammanslagen; kontroller av armbåge/och kluster godkändes; testernotebooken behöver ett modelleringsbeslut |
| 16. Introduktion till NLP | N/A / N/A | NLTK-resurser måste installeras utöver Python-paketen | Korpus/resursförutsättningar | 0 | Behandla inte paketinstallation som installation av korpus |
| 17. NLP-uppgifter | N/A / N/A | Inget riktat körningspåstående om exempel som enbart består av prosa | Utgången extern korpus-/resursdestination | 1 | Välj och granska en ersättningsresurs |
| 18. Översättning av / sentiment | Baslinjen saknade lokal text; alla sex lösningsceller godkändes senare när förutsättningarna uppfyllts / N/A | Bok i public domain + `punkt_tab` krävdes; ersättningstjänsten för översättning begränsade antalet förfrågningar | Borttaget `TextBlob.translate()` i prosan | 0 | #1071/#1062 granskades; godkännande av beroende är olöst och hanteras privat |
| 19. Hotellrecensioner 1 | Startfilen klarade röktestet; lösningen blockerades av en förutsättning / N/A | Kaggle-datauppsättning krävs; hela lösningen kvalificerades inte | Ingen slutsats om API utöver datablockeringen | 0 | #1096 sammanslagen; skaffa en tillåten datauppsättning och kör igen |
| 20. Hotellrecensioner 2 | Startfilen klarade röktestet; tre lösningar blockerades av förutsättningar / N/A | Källfiltrerade/hotelluppgifter krävs; utdataresultatets korrekthet har inte verifierats | Ingen slutsats om API utöver datablockeringen | 0 | #1096 sammanslagen; kör alla steg efter tillåten dataförberedelse |
| 21. Introduktion till tidsserier | Baslinjen misslyckades; den fullständiga reparerade lösningen godkändes på 46.25s / N/A | Exakt bevarande av indata med 26 304 rader verifierades | Frekvens med versaler | 0 | #1101 sammanslagen; alla kopior av hjälpfiler omfattades |
| 22. ARIMA | Baslinjen misslyckades; den fullständiga kompatibilitetslösningen godkändes på 581.67s / N/A | Horisont-/och prosa-/axelproblemet kvarstår separat; rapporterat MAPE beror på körningen | `H` frekvens, borttagen `as_matrix` | 0 | #1101 sammanslagen; #1072 granskad, #1065 ändringar begärda |
| 23. SVR | Baslinjen misslyckades; lösningen godkändes på 45.81s / N/A | Fungerande notebook avslutas avsiktligt vid `x_train, y_train = None`; inte ett fel i en färdig lösning | Borttaget `as_matrix`, timvisa standardvärden | 0 | #1101 sammanslagen; varning om egenskapsnamn kvarstår |
| 24. Q-learning | Baslinjen misslyckades; båda kandidatlösningarna godkändes / N/A | Huvudkörning 78.5s, uppgift 156.9s; stokastiska tider och utdata är inga deterministiska garantier | Borttagen `np.float`; indrag i README | 0 | #1088 granskad med slutliga belägg från fullständig körning |
| 25. Gym | Baslinjen misslyckades; den fullständiga kandidatlösningen godkändes på 1,207.9s / N/A | 100 000 träningsavsnitt; genomsnittlig utvärderingsbelöning 190.17/100 avsnitt, inte ett påstående om att uppgiften lösts | Gym till Gymnasium; reset-/och step-/render-API:er | 1 | #1087 granskad; konsolidera #1082; skrivbordsgränssnitt ej kontrollerat |
| 26. Tillämpningar i verkligheten | N/A / N/A | Inget riktat tekniskt fel fastställt | Utgångna distributions-/och segmenteringsresurser | 2 | Quizlänkar korrigerade; resursurval återstår |
| Extra efterord om felsökning | N/A / N/A | Inget definierat engelskt quizpar; hitta inte på eller återanvänd orelaterade bedömnings-ID:n | N/A | 0 | Kursansvarig måste besluta om detta ska vara en bedömd lektion eller ett obetygsatt efterord |
| Tillägg: grunderna i PyTorch | Hela notebook-filen kördes igenom på 18,6 s / N/A | Körning är inte en fullständig pedagogisk/innehållscertifiering | Inga blockerande API:er i testad PyTorch | Se rotinventeringen | Behåll separat från de 26 bedömningarna i klassisk maskininlärning |

Alla 27 lektions-/README-filer för efterord hade uppgifts-,/utmanings-,/gransknings- eller kunskapskontrollmarkörer. Den här strukturella kontrollen bevisar inte kvaliteten eller fullständigheten hos varje övning. Rotnavigeringen listar 25 numrerade lektioner och två efterord, medan arkivet beskriver 26 bedömda lektioner; förtydliga presentationen utan att ändra författarerkännanden eller hitta på bedömningar.

### Applikationskontroller

Flask-reparationen har tio fokuserade tester som använder en modell tränad från den faktiska lösningsnotebook-filen i ett tillfälligt dataträd. De täcker giltiga/omordnade/decimala egenskaper, exakt kardinalitet, saknade/extra/duplicerade/icke-numeriska/icke-ändliga/indata utanför giltigt intervall, inklusiva gränser, modellplats från en främmande arbetskatalog, vägledning när modellen saknas och direktstart utan felsökningsläge. Den gamla spårade pickle-filen ersattes inte och presenterades inte som en portabel modell.

Den använda ONNX-modellen för klassificering lästes in i ONNX Runtime 1.32.0 och returnerade `thai` för ett float32-nollvektortest med formen `(1, 380)`. Den faktiska webbläsarapplikationen läste också in sin CDN-runtime/modell: när sojasås valdes gav den `japanese`, vilket överensstämmer med inbyggd inferens med egenskap 327 satt. Tomt val gav det förväntade valideringsmeddelandet, utan registrerade inferensfel. Det här är kontroller av inläsning,/indata,/utdata och gränssnitt, inte validering av noggrannhet eller alla indatakombinationer.

## 3. Ärendebedömning

Alla sju öppna ärenden hämtades med `gh issue list --state open --limit 500` samt strukturerade fält. Alla sju är giltiga vid den relevanta ursprungliga utgångspunkten; inget stängdes tyst som inaktuellt eller betecknades som åtgärdat enbart för att en kandidat-PR finns.

Följande kommentarer är utkast, inte publicerade ärendekommentarer. Etiketter är rekommendationer, inte påståenden om att etiketter har tillämpats. Ingen sårbarhetsinformation hör hemma i dessa offentliga ärendekommentarer.

| # | Titel | Kategori | Reproducering / status | Rekommenderad åtgärd |
|---|---|---|---|---|
| #1084 | Länken till uppgiftens dataset fungerar inte (Poetic license / Emily Dickinson) | Trasig länk / databeroende | Giltigt; PoetryDB:s ersättningsslutpunkt returnerade 446 diktrekord och ett lokalt sentimenttest lyckades | Länk #1085; granskares godkännande och stäng sedan när den slagits samman/bekräftad |
| #1081 | 8-Förstärkningsinlärning/2-Gym inaktuell | Fel / beroende | Giltigt fel i äldre API; #kandidat 1087 körs igenom helt | Samordna med #1087/#1082; slå inte automatiskt samman migreringen |
| #1063 | 7-Tidsserier/2-ARIMA-fel | Innehåll / prognosens korrekthet | Giltigt problem med horisont/och diagrammet, oberoende av den reparerade pandas-kompatibiliteten | Granska #1072; föredra framför #1065; håll öppet tills den semantiska lösningen har verifierats |
| #1061 | funktionen translate hittas inte i textblob | Fel / borttaget API | Giltigt med aktuell TextBlob; föreslagen ersättning begränsades av anropsfrekvens | Samordna med #1071/#1062; beroendebeslutet förblir privat |
| #1059 | multi_class som används i handledningen är föråldrad i sklearn 1.5 | Fel / borttaget API | Den aktuella lösningen misslyckades; den uttryckliga OvR-kandidaten fungerade | Granska #1070 med #1069; föredra framför #1060 |
| #1056 | Länken till polynomregressionsexemplet är inaktuell | Trasig länk | Giltigt; den föreslagna nya sidan fungerar, men undersidan är fel | Tillämpa förslaget direkt i #1057; lämplig liten dokumentationsuppgift, har redan en aktiv PR |
| #1055 | SMOTE före train_test_split förvanskar utvärderingen | Innehåll / utvärderingens korrekthet | Giltigt; syntetiska exempel får inte ingå i testfördelningen | Granska #1069, återskapa data och granska mätvärden; ingen lämplig modelleringsändring för en nybörjaruppgift |

**Utkast till #1084:** ”Tack för att du rapporterade detta. Länken till uppgiftens korpus behöver ersättas. Jag kontrollerade PoetryDB-slutpunkten som föreslås i #1085: JSON-filen innehåller titlar och diktrader, och det sparade exemplet för/TextBlob-sentiment fungerar. Granska gärna den avgränsade ersättningen; ärendet bör förbli öppet tills uppdateringen av uppgiften har slagits samman och bekräftats.”

**Utkast till #1081:** ”Bekräftat med aktuella beroenden. Den fullständiga lösningen i #1087 körs nu med Gymnasium, inklusive dess 100 000 träningsavsnitt och GIF-utdata i en huvudlös miljö. Detta bekräftar körbarhet, inte ett löst uppgiftsresultat eller skrivbordsrendering. Samordna de överlappande #ändringarna i 1082 och stäng detta först när migreringen har granskats och slagits samman.”

**Utkast till #1063:** ”Bekräftat. Kompatibilitetsreparationerna i #1101 löser inte i sig semantiken för prognosmålet och diagrammet i README-filen. #1072 hanterar de problemen; #1065 lägger i stället till ett extra mål för en trestegshorisont. Verifiera horisonterna 1 och 3 och se till att README-filen och lösningen stämmer överens innan ärendet stängs.”

**Utkast till #1061:** ”Bekräftat: aktuell TextBlob har inte längre translate(). #1071 erbjuder ett separat översättningsberoende, medan #1062 gör det gamla anropet icke-körbart. Förfrågan om den aktiva ersättningen hastighetsbegränsades under granskningen, så den rapporteras inte som fullständigt kvalificerad. Bestäm ett stödd tillvägagångssätt för den valfria tjänsten innan ärendet stängs.”

**Utkast till #1059:** ”Bekräftat i den aktuella scikit-learn-miljön. Med #1070 och den separata korrigeringen av utvärderingsordningen i #1069 tillämpade tillsammans körs alla fyra Python-klassificeringslösningar. Detta är evidens från en kombinerad patch, inte oberoende CI för PR-huvudet. Granska den uttryckliga ändringen till OneVsRestClassifier i stället för att behålla det föråldrade primära anropet.”

**Utkast till #1056:** ”Bekräftat. Den föreslagna ersättningssidan i #1057 finns, men dess utdrag leder till logaritmisk transformation snarare än polynomexempel. Ett infogat förslag pekar nu på den aktuella sektionen med polynomregressionsexempel. Tillämpa gärna den riktade korrigeringen och låt genererade översättningar synkroniseras på nytt från engelskan.”

**Utkast till #1055:** ”Bekräftat. Uppdelning efter omsampling försämrar utvärderingsfördelningen. #1069 flyttar omsampling till träningsdata; alla fyra Python-lösningsnotebook-filer körs med den och #1070. Återskapa den ursprungliga obalanserade rensade CSV-filen i stället för att återanvända en redan balanserad artefakt, och granska de resulterande mätvärdena för den undanhållna datan innan ärendet stängs.”

## 4. Granskning av pull-förfrågningar

Den ursprungliga inventeringen använde `gh pr list --state open --limit 200`. Alla 25 befintliga PR:er granskades med avseende på omfattning, huvudrevision, kontroller, CLA, konflikter,/sammanslagningsstatus, genererade översättningar och ålder. Granskningar publicerades först efter att det bekräftats att PR:en fortfarande var öppen vid den granskade versionen; den felaktiga polynomankarlänken fick ett faktiskt infogat GitHub-förslag.

CI-kolumnen nedan innehåller de kontroller som GitHub rapporterade i den registrerade ögonblicksbilden. En godkänd CLA- eller CodeQL-kontroll innebär inte att en notebook-fil har körts. Ursprungliga metadata för sammanslagning angav att den gick att slå samman men blockerades av/granskning krävs; senare listsvar returnerade ibland `UNKNOWN`, vilket inte visar att en konflikt eller granskningsspärr hade försvunnit.

Ålder och inaktivitet är skillnaden i kalenderdagar enligt UTC fram till 9 december 2026, beräknad med tidpunkterna för skapande/och uppdatering som registrerades innan dessa granskningar publicerades. De är inte mått i förflutna timmar eller skäl att automatiskt stänga en i övrigt giltig lösning.

<!-- PR_TABLE -->

| # | Titel | Ålder / inaktiva dagar | CI-ögonblicksbild | Risk | Beslut / faktisk granskning |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Åtgärda borttaget np.float och indenteringsfel i 1-QLearning | 8 / 8 | licens/cla: SUCCESS | Funktionell lektionsändring | Hela kandidaten godkänd; mänsklig granskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrera Gym-lektionen 2 från äldre Gym till Gymnasium | 8 / 8 | licens/cla: SUCCESS | Funktionell migrering; icke-deterministiskt lärande | Hela kandidaten godkänd; samordna med #1082; mänsklig granskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Åtgärda inläsning av timdata i pandas 3 | 8 / 8 | licens/cla: SUCCESS | Delvis kompatibilitetstäckning | Rekommenderar stängning; ersatt av sammanslagen #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Återställ en nedladdningsbar diktsamling för NLP-uppgiften i sentimentanalys | 13 / 13 | licens/cla: SUCCESS | Liten ändring av dataresursens dokumentation | Slutpunkt/lokalt sentiment kontrollerat; beslut av ansvarig; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Uppdatering av klustringens README-kod | 19 / 19 | licens/cla: SUCCESS | Blandad arbetsflödesomfattning; ogiltig notebook-fil | Ändringar begärda; dela upp och/ta bort ersatta ändringar; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrera Gym-exempel till Gymnasium | 31 / 18 | licens/cla: QUEUED | Överlappande funktionell migrering | Samordna med #1087; separat huvudversion har inte körts; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | underhåll(i18n): synkronisera översättningar med de senaste källändringarna | 33 / 32 | Analysera (åtgärder): SUCCESS; analysera (javascript-typescript): SUCCESS; analysera (python): SUCCESS; licens/cla: QUEUED; CodeQL: SUCCESS | Genererade översättningar; utanför redigeringsomfattningen | Granskning av översättningsansvarig; ingen automatisk sammanslagning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Korrigera ARIMA-prognosmål och diagramaxlar | 33 / 0 | Analysera (åtgärder): SUCCESS; analysera (javascript-typescript): SUCCESS; analysera (python): SUCCESS; CodeQL: SUCCESS; licens/cla: SUCCESS | Prognosens korrekthet | Föreslagen horisont/validering av diagram; mänsklig granskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Ersätt borttaget TextBlob-översättnings-API | 33 / 0 | Analysera (åtgärder): SUCCESS; analysera (javascript-typescript): SUCCESS; analysera (python): SUCCESS; CodeQL: SUCCESS; licens/cla: SUCCESS | Ny tjänst/beroende; hastighetsbegränsning vid körning | Föreslagna ändringar; privat beroendebeslut inväntas; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Ersätt föråldrad LogisticRegression multi_class parameter | 33 / 0 | Analysera (åtgärder): SUCCESS; analysera (javascript-typescript): SUCCESS; analysera (python): SUCCESS; CodeQL: SUCCESS; licens/cla: SUCCESS | Borttaget API; bevara OvR-semantiken | Kombinerade Python-körningar godkända; mänsklig granskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Tillämpa SMOTE först efter att tränings- och testdata har delats upp | 33 / 0 | Analysera (åtgärder): SUCCESS; analysera (javascript-typescript): SUCCESS; analysera (python): SUCCESS; CodeQL: SUCCESS; licens/cla: SUCCESS | Läckage i utvärderingen / mätvärden | Kombinerade Python-körningar godkända; mänsklig/R-granskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Åtgärda utdatatabell och diagram i ARIMA-lektionen | 33 / 33 | licens/cla: SUCCESS | Felaktigt fjärde mål | Ändringar begärda; föredra #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Åtgärda TextBlob translate-exemplet i 3-Translation-Sentiment | 35 / 33 | licens/cla: SUCCESS | Övningen går fortfarande inte att köra | Samordna en metod som stöds med #1071; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Åtgärda: multi_class fel med föråldrad parameter | 38 / 32 | licens/cla: SUCCESS | Föråldrat huvud anrop behållet | Ändringar begärda; föredra #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Åtgärda trasig länk till polynomregressionsexempel (#1056) | 41 / 33 | licens/cla: SUCCESS | Fel undersida som mål | Ändringar begärda; infogat ersättningsförslag publicerat; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licens/cla: QUEUED | Ointegrerat, orelaterat rotprojekt | Rekommendera stängning eller separat avgränsat förslag; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Åtgärda tom notebook-fil genom att återställa giltig JSON-struktur (#1010) | 62 / 33 | licens/cla: QUEUED | Fungerande lösning ersätter elevövningen | Rekommendera stängning; ersatt av #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Åtgärda trasiga bildsökvägar och länkar i R-lösningsnotebook-filer | 63 / 33 | licens/cla: SUCCESS | Dokumentationslänkar i R-källfiler | Föreslagen ombasering; R-rendering inte tillgänglig; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Länka STAT 501:s polynomregressionsexempel till den aktuella sidan | 72 / 33 | licens/cla: SUCCESS | Genererade översättningar; fel undersida | Ändringar begärda; samordna den engelska korrigeringen; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Ersätt den utgångna Microsoft Responsible AI-länken | 72 / 26 | licens/cla: SUCCESS | Enkel ändring av resurslänk | Skyddad automatisk sammanslagning avvisad; beslut av ansvarig; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Åtgärda föråldrad användning av pandas as_matrix användning | 88 / 33 | licens/cla: SUCCESS | Delvis/duplicerad hjälpfunktionsändring | Rekommendera stängning; ersatt av #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Lägg till en snabbstart för GitHub Codespaces och en färdplan för läroplansspår i README | 88 / 33 | licens/CLA: GODKÄND | Omfattande konfigurations-/och färdplanstillägg | Föreslagen uppdelning/förtydligande av krav; ägargranskning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | rätta(dokument): uppdatera textformateringen i anteckningsboken 2-Regression tools | 90 / 33 | licens/CLA: VÄNTAR | Fungerande exempel ersätter startmallen | Föreslår att stänga; ersatt av #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Ersätt as_matrix() med to_numpy() för arrayer | 121 / 33 | licens/CLA: GODKÄND | Dubblett av ändringen av den centrala hjälpfunktionen | Föreslår att stänga; ersatt av #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Ersätt as_matrix() med to_numpy() för kompatibilitet | 121 / 33 | licens/CLA: GODKÄND | Endast en lokal hjälpfunktion | Föreslår att stänga; ersatt av #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Sammanfogningsåtgärder

Det enda försöket att sammanfoga skyddades av `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, efter att dess begränsade omfattning och ersättningsmål hade kontrollerats. GitHub avvisade det eftersom automatisk sammanfogning inte är aktiverad för det här arkivet. Ingen omedelbar sammanfogning, alternativt sammanfognings-API, force push eller kringgång av skydd följde.

Ingen migrering till en ny huvudversion, ändring av arbetsflöde, genererad översättnings-PR eller väsentlig modelleringsändring sammanfogades automatiskt under den här sessionen. GitHub rapporterade senare att nyligen öppnade korrigerings-PR:er hade sammanfogats; deras aktuella status anges nedan utan att de externa sammanfogningarna tillskrivs den här granskningen.

## 5. Säkerhetsresultat och begränsningar

Känsliga skannerposter och undersökningar av tillämplighet sparades i privata sessionsartefakter. Inga sårbarhetsdetaljer publicerades i offentliga ärenden. Det privata, MSRC-inriktade utkastet till triage är **inte** en inskickad säkerhetsrådgivning och gör inte anspråk på att skannerresultaten har validerats som exploaterbara sårbarheter.

Grundläget hade **26 öppna Dependabot-varningar** (3 kritiska, 8 höga, 13 medelhöga, 2 låga), **60 öppna varningar från kodskanning** (43 höga, 17 medelhöga), och inga poster från hemlighetsskanning returnerades i det sparade API-svaret. Antalen från olika skannrar överlappar och får inte summeras till ett antal unika exploaterbara sårbarheter. Ett tomt svar från hemlighetsskanning bevisar inte att det inte finns några hemligheter i historiken.

| Allvarlighetsgrad | Område | Resultat / evidensstatus | Åtgärd eller nästa steg | PR |
|---|---|---|---|---|
| KRITISK / HÖG / MEDELHÖG / LÅG, tilldelad av skannern | Beroendevarningar | 26 varningar i grundläget; påverkan i hela arkivet och avslutande har inte fastställts | Skanna om sammanfogade beroendegrafer; gör privat triage av återstående manifest-specifika varningar | #1102 ersätter quizets beroendegraf, inte alla beroenden i arkivet |
| HÖG / MEDELHÖG, tilldelad av skannern | Kodskanning | 60 varningar i grundläget; 57 gäller genererat R-HTML/leverantörsinnehåll | Generera om med en R-verktygskedja som stöds och skanna igen; bedöm återstående poster från förstapartskod privat | Ingen generell avfärdning eller manuell korrigering av minifierat bibliotek |
| Resultat från beroendegranskning, inte ett påstående om exploatering | Quizets npm-beroendegraf | Ursprunglig granskning: 41 resultat; ny låst graf: inga rapporterade | Ren installation, bygge, lint, riktade tester och fullständig webbläsargenomsökning godkändes | #1102 |
| LÅG, förstärkning | Omfattning för token i befintliga arbetsflöden | Lås/SLSA-bygget saknade uttryckliga minimiomfattningar | Issue-lock-jobbet begränsades till att skriva ärenden; standardbehörigheten för bygget blev skrivskyddad; befintliga omfattningar för proveniens behölls | #1103 |
| LÅG, korrekthet / integritet | Utdata från proveniensarbetsflödet | Hash-steget skickade ut en annan nyckel än den som jobbets utdata konsumerade | Koppla ihop den utskickade `digests` nyckeln och verifiera filernas faktiska hashvärden | #1103; faktiska releaseobjekt kräver fortfarande ett beslut |
| Förstärkning; ingen fjärrexploatering har fastställts | Lokal Flask-handledning | Indata/konfiguration/felsökningsbeteendet var bräckligt; endast betrodd lokal modellinläsning observerades | Namngivna, ändliga/intervallkontrollerade egenskaper, uttryckliga fel, deterministisk modellsökväg och start utan felsökningsläge | #1100 |
| Ej bekräftad tillämplighet | Valfritt beroende för enbart validering | Ett öppet intervall i en historisk säkerhetsrådgivning utlöste en ytterligare flagga; skadlighet i senare versioner har inte fastställts | Tillägget togs bort utan att säkerhetsrådgivningen undertrycktes; återställd miljögranskning rapporterar noll; privat uppföljning behölls | Den här granskningen lade inte till något nytt beroende från experimentet |
| Overifierad | PDF-verktyg i rotkatalogen | npm audit i rotkatalogen misslyckades med "must provide string spec" vid både konfigurerade och direkta försök mot registret | Åtgärda/återskapa granskningen av/verktygsgrafen separat; inte ett rent resultat | Uppföljning från underhållare |

Alla fem granskade aktuella arbetsflöden använde redan åtgärdsreferenser med commit-SHA. Ingen `pull_request_target` användning av eller direkt interpolering av otillförlitliga händelseuttryck i skalkommandon kunde fastställas vid den begränsade källgranskningen. Detta är ingen heltäckande garanti för framtida ändringar i arbetsflöden eller för interna detaljer i tredjepartsåtgärder.

De slutliga rapporterna från den isolerade miljön `pip-audit` rapporterar noll kända sårbarheter **efter att det valfria beroendet för enbart validering tagits bort**. Det bevisar inte att tidigare körning var säker, fastställer inte artefakternas proveniens, granskar inte alla möjliga installationer hos deltagare och ersätter inte triage av GitHub-varningar. Återskapa tillfälliga valideringsmiljöer innan ytterligare arbete med otillförlitliga beroenden.

### Format för sammanfattning av säkerhetsgranskning

Observationen om bekräftad förstärkning nedan har låg allvarlighetsgrad; den är inte en nyupptäckt exploaterbar sårbarhet. Poster som endast kommer från skannrar hålls åtskilda från den här källkodsobservationen.

| # | Allvarlighetsgrad | Fil | Rader | Sårbarhet | Säkerhet |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LÅG | `.github/workflows/lock.yml` | 10–11, omfång för korrigering | Minsta tokenomfattning saknades; korrigerat | 10/10 för konfigurationsobservationen |

Underhållaren valde "Fix all issues" under granskningen. Korrigeringarna med begränsad omfattning ovan har genomförts; olöst tillämplighet för skannerresultat, R-generering och miljökvalificering är fortsatt uttryckligen öppna och framställs inte som åtgärdade sårbarheter.

## 6. Öppnade korrigerings-PR:er

Varje korrigering använder ett separat/tematiskt ärende och behåller arkivets fullständiga översättningsmall för PR:er med N/A-kontext. Quizets engelska källfil under `quiz-app/src/assets/translations/en.json` är inte en genererad rotöversättning. Källfiler för quiz på andra språk redigerades inte.

Statusarna nedan är ögonblicksbilder av nuläget, inte löften om framtida status. Fullständig evidens och återstående begränsningar finns i respektive PR-beskrivning; rapporten bör uppdateras i stället för att i tysthet behandla varje senare ändring i arkivet som en del av den här granskningen.

<!-- FIX_PR_TABLE -->

| PR | Tema | Aktuell status | Validering |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Återställ fyra giltiga tomma startanteckningsböcker | SAMMANFOGAD | Fyra nbformat/- och/nbconvert-rökkontroller |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Länka 26 engelska quizpar i README | SAMMANFOGAD | 52 aktiva titlar/ID:n; exakt tillåtelselista för enbart innehåll |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilitet för pandas vid klustring/och seaborn | SAMMANFOGAD | Två fullständiga lösningar samt plot/klusterinvarianter |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Åtgärda gamla quizlänkar i engelska R-källor | SAMMANFOGAD | 14 filer / 22 ersättningar; 11 aktiva ändpunktstitlar |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Indata för Flask-prediktion och lokal konfiguration | SAMMANFOGAD | 10 regressionstester med den faktiska modellen |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Hjälpfunktion för tidsserier/kompatibilitet för inläsare | SAMMANFOGAD | Fem hjälpfunktioner, tre riktade tester, tre fullständiga lösningar |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Quizets Vue/körmiljö/anpassning av bygge | SAMMANFOGAD | Ren installation, granskning, tester/lint/bygge och fullständig DOM-genomsökning |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Omfattningar för arbetsflöden och proveniensutdata | SAMMANFOGAD | Faktisk Bash-hashpipeline och YAML/pin-invarianter |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Korrekthet i inledande quiz på engelska | SAMMANFOGAD | Endast fyra strängar; quizintegritet/lint/bygge |

Viktiga kontroller av resultat:

- Fyra tomma startfiler med noll byte blev giltiga, tomma anteckningsböcker i format 4. Alla fyra klarade rökkontroller med nbformat och nbconvert; inga färdiga lösningar eller externa datamängder kopierades in i övningarna.
- Alla 52 granskade engelska quizändpunkter i README returnerade HTTP 200 **och den förväntade quiz-H1-rubriken**, inte bara en reservsida för SPA. Uppföljningen av R-källorna korrigerade 22 ersättningar i 14 filer och kontrollerade alla 11 unika ändpunktstitlar; den påstod inte att R hade körts.
- Båda klustringslösningarna kördes efter korrigeringar för numerisk korrelation, modern seaborn och celltyper. Tio icke-ökande armbågsvärden och fullständig tilldelning till tre kluster kontrollerades.
- Alla fem inläsare för tidsserier/och hjälpfunktioner behöll exakta timvärden och tensorinvarianter, även för flera prediktionshorisonter. De tre fullständiga lösningarna klarades; befintliga begränsningar för filtrering av varningar om funktionsnamn/och kovarians/dokumenteras i #1101.
- Den slutliga genomsökningen av quizens produktions-DOM slutförde alla 52 engelska quiz, 156 klick på rätt svar, 52 kontroller av återkoppling på fel svar, ett quiz på vart och ett av sju språk, återställning av rutter, direkt initiering med fransk språkversion, reservlösning med ärvda språknycklar och visning av okända rutter. En distribution i en underkatalog visade också franskt innehåll med rätt router-/och resursbas.
- Den senare korrigeringen av fyra strängar i quizets korrekthet klarade integritetstester, lint och bygge. Den föregående webbläsargenomsökningen av 52 quiz får inte felaktigt framställas som om den kördes efter dessa senare textändringar.

## 7. Beslut och uppföljning för mänskliga underhållare

Den här granskningen stängde inte ärenden i tysthet, raderade inte andra bidragsgivares grenar och ändrade inte upphovspersonskap/eller licensiering, och redigerade inte manuellt genererade översättningar. De återstående punkterna gäller faktiska begränsningar för validering/och ansvarsfördelning, inte påståenden om att ett saknat krav nödvändigtvis innebär ett kodfel.

Nästa kvalificering bör använda en gemensam revision efter att granskade korrigeringar har landat. Räkna inte fram en ny totalsumma där allt är godkänt genom att lägga samman körningar från olika grenar, miljöer, datamängder och körningsprinciper.

| Beslut / arbete | Nödvändigt resultat |
|---|---|
| Klassificeringsmodellering | Granska #1069/#1070 tillsammans, generera den obalanserade käll-CSV-filen på nytt, kör Python och R igen och bedöm mått för undanhållna data |
| ARIMA-semantik | Granska #1072 efter #1101; testa horisonterna 1/och 3 samt diagram; stäng det felaktiga alternativet med extra mål först efter överenskommelse |
| Migrering av förstärkningsinlärning | Sammanför #1087/#1082, granska skrivbordsvisningen och dokumentera den icke-deterministiska inlärningsprestandan; överväg #1088 separat |
| Översättningsövning | Välj en understödd valfri tjänst/beroende efter privat beroendegranskning och hantering av hastighetsbegränsningar; sammanför #1071/#1062 |
| R-verktygskedja | Tillhandahåll R 4.x, CRAN-paket och en R-kärna för Jupyter; kör nio R-anteckningsböcker och rendera alla nio Rmd-källor |
| Genererat R-HTML | Generera om och skanna igen; spara evidens för skannertillämplighet privat |
| Hotellens datamängder | Skaffa data enligt villkoren, skapa nödvändiga filtrerade filer och kör sedan alla steg för hotellrecensioner |
| Saknade interna/resurslänkar | Granska #1048, tillämpa #1057:s korrigering direkt i texten och välj ut de återstående externa resurserna i appendixet |
| Bedömningsstruktur | Avgör om felsökning ingår i bedömningen; stäm av 25 numrerade lektioner plus eftertexter mot presentationen med 26 bedömningar; synkronisera lokaliserad quizkälla medvetet |
| Release/PDF-verktyg | Ersätt SLSA-platshållarobjekten med faktiska artefakter eller ta bort den oanvända mallen; återskapa PDF-bygget i rotkatalogen/och granska innan det hävdas att det stöds |
| Princip för sammanfogning | Behåll det nuvarande förbudet eller aktivera automatisk sammanfogning uttryckligen genom arkivets normala policy; kringgå den aldrig |
| Fullständighet i innehållet | Färdigställ en oberoende granskning av diagram,/prosa,/författarskap/och tillgänglighet av Python/R; strukturella markörsökningar och körning intygar inte att varje förklaring är korrekt |

### Föreslagen CI, inte implementerad eller sammanfogad

Föreslå en separat PR för ett/veckovis kvalificeringsarbetsflöde på `pull_request` med veckovis schema, skrivskyddade standardbehörigheter, SHA-låsta åtgärder, begränsad samtidighet,/tidsgränser och uppladdad felinformation. Det bör köra quizets rena installation,/tester,/lint,/bygge och kontroller av genererade tillgångar, länkkontroller, färdiga Python-lösningar via nbconvert samt R-anteckningsböcker och/Rmd i ett konfigurerat R 4.x-jobb.

Klassificera platshållare för startmallar separat från färdiga lösningar. Ange uttryckligen krav på externa datamängder och använd tillåtna cachade testdata eller särskilda jobb med dataåtkomst; skapa aldrig ett grönt resultat genom att hoppa över misslyckade kodceller, undertrycka varningar globalt eller i tysthet använda en annan datamängd. Håll autentiseringsuppgifter och åtkomstbegränsade datamängder borta från körning av PR:er från forkar. Detta samlade arbetsflöde är endast ett förslag; #1103 ändrar två befintliga arbetsflöden, inte denna föreslagna kontroll.

## Evidens- och beroendeappendix

Maskinläsbar evidens finns sparad i privata sessionsartefakter: grundinventeringen, alla 51 resultat från anteckningsböcker,/körtider,/loggar, extraherade länkresultat, slutliga webbläsarresultat, körningar av kandidat-PR:er, kontroller av hashvärden i arbetsflöden, beroendeversioner,/inaktuella resultat och publicerade gransknings-ID:n. Rå JSON-data från säkerhetsvarningar, privata anteckningar om säkerhetsrådgivning och nedladdade korpusdata är **inte** incheckade tillsammans med den här rapporten.

De genererade avsnitten nedan visar endast icke-känslig körnings-,/beroende-/och länkevidens. En blockerad eller misslyckad kontroll behålls med avsikt i stället för att ersättas med en sammanfattning som ser ut som ett godkänt resultat.

<!-- GENERATED_EVIDENCE -->

### A. Beroendeinventering och versionsbeslut

Python-importerna nedan kopplas till distributioner där det är tillämpligt. Standardbibliotek och arkivlokala moduler hålls åtskilda; en lexikal inventering av importer kan inte hitta alla möjliga dynamiskt inlästa beroenden. Installerade versioner beskriver den isolerade granskningsmiljön, inte en universell låsfil som checkats in.

Den maskinläsbara [beroendeinventeringen](../../REVIEW_DEPENDENCIES.json) innehåller importkopplingar per källfil,/mappningar till R-paket och alla poster i båda npm-låsfilernas (utan autentiseringsuppgifter för registret/URL:er), direkta manifest, krav och den isolerade valideringsmiljön. SHA-256-värdena för låsfilerna knyter inventeringen till de granskade filerna.

| Importerad rot | Distribution / installerad version | Källfiler |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythons standardbibliotek | 1 |
| `collections` | Pythons standardbibliotek | 5 |
| `common` | modul lokal i arkivet | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Pythons standardbibliotek | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Pythons standardbibliotek | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Pythons standardbibliotek | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Pythons standardbibliotek | 2 |
| `random` | Pythons standardbibliotek | 8 |
| `rlboard` | modul lokal i arkivet | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Pythons standardbibliotek | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Pythons standardbibliotek | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Pythons standardbibliotek | 4 |
| `zipfile` | Pythons standardbibliotek | 4 |

Den enda spårade Python-kravfilen som hittades inom det avgränsade omfånget är `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, och alla krav saknar versionslåsning. Övriga lektioner förlitar sig på importinstruktioner/i stället för en fullständig gemensam låsfil.

**Direkt inventering av R-paket:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versioner/och status som inaktuella verifierades inte utan R; transitiva paket som installeras av dessa metapaket versionslåses inte separat här.

| npm-manifest | Direkt beroende | Angivet versionsintervall |
|---|---|---|
| `package.json` (utvecklingsberoenden) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (beroenden) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (beroenden) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (beroenden) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (utvecklingsberoenden) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (utvecklingsberoenden) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (utvecklingsberoenden) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (utvecklingsberoenden) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (utvecklingsberoenden) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (utvecklingsberoenden) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (utvecklingsberoenden) | `vue-eslint-parser` | `^10.0.0` |

Både rotens och frågesportens låsfiler inventerades. Rotens PDF-manifest anger docsify-to-pdf 0.0.5; registret rapporterade också 0.0.5 som den senaste versionen, vilket inte visar att dess transitiva beroendegraf eller PDF-körning är säker. Granskningsfelet är fortfarande olöst.

| Frågesportberoende som rapporterades av npm outdated | Aktuell | Önskad | Senaste i registret |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/compiler 3.6 RC och Vue I18n 12 alpha infördes inte. Router 5 och ESLint 10 är ytterligare kandidater för större versionsuppgraderingar, inte uppgraderingar som gjorts i tysthet eller versioner som framställs som testade genom valideringen med Router 4 / och ESLint 9. Alla befintliga angivna versionsintervall uppfylldes. Det enda installerade Python-paket som rapporterades vara inaktuellt var mpmath 1.3.0 jämfört med 1.4.1; den installerade SymPy kräver `mpmath>=1.1.0,<1.4`, så en ogenomtänkt uppgradering skulle bryta mot det kravet.

**Utfasade/borttagna gränssnitt som återskapats:** sklearn `multi_class`; timfrekvens i pandas `H` och `as_matrix`; NumPy `np.float`; blandade typer `corr`; seaborn `FacetGrid(size=...)` och positionsbaserade `lineplot`; TextBlob `translate`; äldre Gym-kontrakt för reset/step/render. Inget `mean_squared_error(squared=...)` anrop förekom i de granskade engelskspråkiga tidsseriekällorna, så ingen spekulativ ersättning gjordes.

**Webbläsar-/beroenden från CDN:** Docsify 4.13.1 observerades vid körning. HTML-filen för köksappen hänvisar till ONNX Runtime Web 1.9.0. Den faktiska webbläsarappen laddade den körmiljön/och modellen, avvisade ett tomt val och returnerade japanese för soy sauce, i enlighet med inbyggd ONNX-inferens. Dessa röktester bevisar inte att alla kombinationer, all noggrannhet, CDN-integritet eller stöd för framtida webbläsarversioner fungerar.

### B. Logg över körningar av ursprungliga anteckningsböcker

Det här är resultat från den ursprungliga baslinjen, inte uppdaterade sammanställningar efter oberoende korrigeringar. Tiderna är processmätningar per anteckningsbok, inte summerad väggklocketid.

| Anteckningsbok | Baslinjeresultat | Sekunder |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | misslyckades | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blockerad – R saknas | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | godkänd | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | godkänd | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blockerad – R saknas | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | godkänd | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | godkänd | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blockerad – R saknas | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | godkänd | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | godkänd | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blockerad – R saknas | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | godkänd | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | misslyckades | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | godkänd | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | godkänd | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blockerad – R saknas | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | godkänd | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | godkänd | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blockerad – R saknas | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | misslyckades | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | godkänd | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blockerad – R saknas | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | godkänd | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | godkänd | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | godkänd | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | godkänd | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blockerad – R saknas | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | misslyckades | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | godkänd | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blockerad – R saknas | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | misslyckades | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | misslyckades | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | misslyckades | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | misslyckades | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | misslyckades | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | misslyckades | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | misslyckades | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | misslyckades | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | misslyckades | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | misslyckades | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | godkänd | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | misslyckades | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | godkänd | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | misslyckades | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | misslyckades | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | misslyckades | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | misslyckades | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | misslyckades | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | misslyckades | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | misslyckades | 41.7 |
| `PyTorch_Fundamentals.ipynb` | godkänd | 18.6 |

De nio Rmd-källorna inventerades också men renderades inte. Råfel, varningar och körda kopior förblir privata. Vissa ursprungliga anteckningsböcker undertrycker varningar internt, så varningsinsamlingen är inte heltäckande. Windows/Jupyter-meddelanden om händelseloopar och icke-fatal modellvarningar omklassificerades inte som lyckad åtgärd av utfasningar.

### C. Externa mål som returnerar 404/410 i baslinjen

HTTP-status är en ögonblicksbild, inte ett bevis på permanent nedläggning. URL:er visas som kod så att den här evidensbilagan inte presenterar kända felaktiga destinationer som rekommenderade lärandelänkar. Elva avvecklade mål för R-frågesporter ersattes i #1099; de återstående målen från baslinjen behöver fortfarande granskas och/valideras på nytt.

| Status | Ursprungligt mål |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

De fyra saknade interna referenserna var de två sökvägarna till bilder i regressions-R-notebooken (`../images/slope.png`, `../images/calculation.png`) och den saknade `https://` på janitor-URL:en i R-notebooken och Rmd-filen. #1048 omfattar dessa och relaterade sökvägar från tidigare lektioner; den har inte behandlats som redan infogad.

### D. Reproducerbara kommandofamiljer och begränsningar

De sparade sessionsskripten dokumenterar exakta argument och förberedelser av tillfälliga kopior. Följande är kommandofamiljer, inte ett påstående om att varje valfritt anrop lyckades.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Quizkommandona ovan lyckades på den nya grafen; produktionstestet av tillgångarna lyckades två gånger. Den dokumenterade `/ml-test/` bygget med basökväg och webbläsarrutten lyckades också. Den gamla, frysta proxytestmiljön för PR-1089 är inte ett generiskt test av Vite och framställdes inte som om den hade lyckats med den nya applikationen.

Kandidatklassificering/förstärkningskörningarna använde tillfälliga kopior. Installationskommandon uteslöts för att undvika att ändra den delade valideringsmiljön; blandade installations-/importceller behöll sina importer. Träningslooparna förkortades inte. Det inledande Gym-felet med överhoppad import och tidsgränsen för Q-learning med kort budget var korrigerade problem med testmiljöns/budget; resultaten från de slutliga fullständiga körningarna dokumenteras separat, inte raderade.

Sentimentlösningen klarade senare alla sex celler efter att den lokala, offentliga Project Gutenberg-boken 1342 hade förberetts och NLTK-resursen `punkt_tab` installerats. Den lokala testfixturen lades inte till i versionshanteringen och skiljer sig från en lyckad begäran till en extern översättningstjänst, som begränsades av hastighetsgränsen.

npm audit i rotkatalogen misslyckades; R-renderingens/körningar, containerbygget, de fullständiga hotellrecensionslösningarna och en enda samlad omkörning av allt innehåll efter korrigeringarna är fortfarande ofullständiga. Dessa luckor gör att man inte kan hävda att allt är grönt eller att alla säkerhetsproblem har åtgärdats.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->