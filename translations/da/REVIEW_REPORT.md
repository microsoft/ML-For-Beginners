# Gennemgang af repositoryets tilstand

Gennemgangsdato: **9. december 2026**. Oprindeligt baseline: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. Senere rettelser og kandidatvalideringer brugte de individuelt identificerede grene beskrevet nedenfor; dette er **ikke** en enkelt ren certificering efter rettelser af alle vejledninger.

Gennemgangen fulgte `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, og `TROUBLESHOOTING.md`Sparse checkout udelukkede genererede `translations/` og `translated_images/`. Rettelserne gælder kun engelske kilder; genererede oversættelser af undervisningsmaterialet skal synkroniseres igen via Co-op Translator. Eksisterende forfattere, anerkendelser, licensering og pladsholdere til kursistøvelser blev bevaret.

## 1. Resumé

**Samlet tilstand: 5/10, foreløbig.** Dette er en vedligeholdervurdering, ikke en statistisk kvalitetsbedømmelse. Udførelse, teknisk nøjagtighed, links, sikkerhedsvalidering og vedligeholdelsesautomatisering får hver 1/2: væsentlige forbedringer er verificeret, men ingen af områderne er fuldt afklaret. Scoren må ikke fortolkes som en godkendelse til udgivelse.

Den indledende udførelseslog indeholder **51 notesbøger: 20 bestod, 22 fejlede, og 9 blev blokeret, fordi R ikke var tilgængeligt**. Af de 42 Python-notesbøger blev 20 oprindeligt gennemført; tomme øvelser indgår i disse rå optællinger. Målrettede genkørsler verificerede efterfølgende rettede løsninger, genskabt startstruktur, reelle Flask-forudsigelser, ONNX-inferens, quizprogrammet og Docsify-navigation. En tom startfil, der består, er kun en parser/røgalarmtest af udførelsen, ikke en gennemførelse af lektionen.

Der blev oprettet ni fokuserede rettelses-PR'er. GitHub rapporterede efterfølgende, at alle ni var flettet; disse merges fandt sted uden for denne sessions mergekommandoer. Alle 25 allerede åbne PR'er fik anmeldelser beskyttet af head-guard; to runtime-anmeldelser blev opdateret, efter at deres lange kørsler var afsluttet. De syv oprindelige issues er stadig åbne med afgørelser og udkast til kommentarer nedenfor.

### De 10 største tilbageværende risici og beslutninger

1. **Datatab ved evaluering:** klassifikationsdata oversamples før opdelingen i trænings-/og testdata i den oprindelige kilde. #1069 er den væsentlige rettelse; den kombinerede Python-validering med #1070 bestod, men kræver stadig vedligeholdergennemgang.
2. **Ufuldstændig kvalificering på tværs af sprog:** ni R-notesbøger og ni Rmd-kilder blev ikke kørt/eller renderet. R-pakkekompatibilitet og HTML genereret fra R kan ikke certificeres på grundlag af Python-kørsler.
3. **Forældede API'er til reinforcement learning:** #Løsningen med Gymnasium i 1087 kan køres, men migreringen er stadig en eksisterende funktionel PR, der kræver gennemgang. En stokastisk kørsel havde en gennemsnitlig belønning på 190.17; det fastslog ikke, at CartPole-v1 var løst.
4. **Uafklaret sikkerhedsefterslæb:** baselinen indeholdt 26 Dependabot- og 60 kode-scanningsadvarsler. Lokale rene revisioner af udvalgte miljøer lukker ikke disse advarsler og fastslår ikke sikkerheden for hele repositoryet.
5. **Genereret R-HTML:** 57 kode-scanningsadvarsler vedrører genereret R-HTML/og leverandørindhold. Generér igen med en understøttet R-værktøjskæde, og scan igen; redigér ikke medfølgende/minificerede biblioteker manuelt.
6. **Eksterne dataforudsætninger:** Løsningerne til hotelanmeldelser kræver Kaggle-datasættet, som skal hentes separat, samt afledte filer. Ingen forudsætninger om godkendelse, licensering eller download af datasættet blev omgået.
7. **ARIMA-semantik:** Kompatibiliteten med timebaserede/tensorer er rettet, men README-rettelserne af horisontens/akser i #1072 er fortsat en separat gennemgangsbeslutning. Flet ikke tabellen med ekstra mål i #1065.
8. **Tilbageværende linkefterslæb:** 29 unikke eksterne mål returnerede oprindeligt 404/410, og 32 kunne ikke verificeres. Elleve udgåede R-quizendepunkter blev erstattet, men den komplette linkgennemgang blev ikke kørt igen på én samlet, endelig revision.
9. **Ufuldstændige automatiske kontroller:** De nuværende build-arbejdsgange kvalificerer ikke alle Python-/og R-løsninger, datasætforudsætninger og links på hver PR. Automatisk merge i repositoryet er deaktiveret; dette blev ikke omgået.
10. **Udgivelsens proveniens bruger stadig skabelonartefakter:** SLSA-outputforbindelsen er rettet, men arbejdsgangen opretter stadig pladsholderartefakter. En vedligeholder skal vælge reelle udgivelsesobjekter eller fjerne den ubrugte skabelon.

### Miljø og dækning

| Område | Målt resultat |
|---|---|
| Python | Isoleret Python 3.11.14-miljø; kildekørsel i midlertidige kopier |
| Centralt testet teknologistak | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Andre testede kørselsmiljøer | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / container | `Rscript` ikke tilgængelig; Dockers Linux-motor var ikke tilgængelig. Ingen påstand om et R 4.x- eller devcontainer-build |
| Quizintegritet | 52 engelske quiz-id'er, 156 spørgsmål, præcis én facitnøgle pr. spørgsmål |
| Linkoversigt | 1.409 udtrukne linkforekomster; 570 unikke eksterne URL'er: 509 fungerede, 29 HTTP 404/410, 32 blokerede/ikke verificeret; fire reelt manglende interne mål |
| Docsify | Version 4.13.1 blev renderet; rod-sidepanelet havde 19 links; navigationen i lektionen om regression-tools blev renderet med 15 links i sidepanelet og quiz-id'er 9/10 |
| Indholdsgennemgang | Målrettet teknisk gennemgang af fejl, API'er, evalueringsrækkefølge, prognosesemantik og quizzer; ikke en udtømmende, uafhængig verificering af alle tekstpåstande, diagrammer eller forfattertilskrivninger |

Afhængigheds-/importoversigten omfatter Python-hjælpere og notesbogsceller, Python-kravmanifestet, begge npm-manifester/og låsefiler samt R-biblioteksdeklarationer. Optællinger og forældede API'er nedenfor er mere pålidelige end at antage, at hver deklareret afhængighed er låst eller testet uafhængigt.

## 2. Resultater lektion for lektion

Tabellen skelner mellem en kørt løsning og en startfil med øvelser. **R blokeret** betyder, at hverken R-notesbogen eller den tilsvarende Rmd blev kvalificeret. **N/A** betyder, at der ikke findes en tilsvarende notesbog i den lektion, ikke at teksten er blevet uafhængigt certificeret.

Kolonnen for ødelagte links tæller unikke eksterne mål, der returnerede 404/410 i det oprindelige øjebliksbillede for det pågældende lektionsbibliotek. Nul udelukker ikke blokerede forespørgsler, indhold med soft 404, generiske quizlinks til startsider eller manglende interne mål. Alle 26 vurderede par af engelske lektions-README'er og quizzer blev rettet og kontrolleret mod de aktuelle titler i #1097.

| Lektion | Kørsler (Py/R) | Nøjagtighedsproblemer / Begrænsninger | Forældede API'er | Ødelagte links, baseline | Handling |
|---|---|---|---|---:|---|
| 1. Introduktion til ML | N/A / N/A | Tre quizbegreber krævede mere præcis formulering; ingen påstand om, at al ML simulerer en hjerne | Ingen fastslået ved målrettet gennemgang af teksten | 0 | #1104 ændrer fire engelske quizstrenge |
| 2. ML's historie | N/A / N/A | Ingen målrettet teknisk fejl fastslået; historiske påstande blev ikke efterprøvet udtømmende med kilder | N/A | 0 | Quizlinks rettet; behold opfølgende indholdsgennemgang |
| 3. Fairness | N/A / N/A | Erstatninger for ressourcer om ansvarlig AI blev uafhængigt verificeret | Udgåede ressourceadresser | 0 | #1046 gennemgået; automatisk merge afvist af repositoryets politik |
| 4. ML-teknikker | N/A / N/A | Ingen målrettet fejl fastslået; ikke en fuld nøjagtighedscertificering | N/A | 0 | Quizlinks rettet |
| 5. Regressionsværktøjer | Løsningen bestod; røgalarmtesten af den genskabte startfil bestod / R blokeret | En tom startfil skal forblive en øvelse, ikke en kopieret løsning | Ingen fejl, der blokerede Python-løsningen | 1 | #1096 flettet; R-validering er stadig påkrævet |
| 6. Regressionsdata | Python-startfilens/løsning bestod / R blokeret | Ingen ny udførelsesfejl fastslået | Ingen blokerende Python-API fundet | 0 | Bevar skellet mellem løsningens output og begynderøvelsen |
| 7. Lineær / polynomiel regression | Python bestod / R blokeret | Det foreslåede alternativ i #1057 peger på et afsnit om logtransformation | Ressourcelink, ikke model-API | 3 | Forslag til et indlejret polynomium-anker blev slået op; #1048 omfatter flere R-links/og billeder |
| 8. Logistisk regression | Python bestod / R blokeret | Ingen ny udførelsesfejl fastslået | Fjernet pandas-dokumentationsmål kræver en korrekt tilpasset erstatning | 1 | Bevar modellens semantik; færdiggør R-/og linkkvalificeringen |
| 9. UFO-webapp | Løsningen bestod; startfilens røgalarmtest bestod / N/A | Test af reelle forudsigelser/og rækkefølgen af features bestod efter rettelser af/validering og opsætning; ingen nøjagtighedspåstand | Advarsler består i den uændrede træningsnotesbog | 0 | #1096 og #1100 flettet |
| 10. Introduktion til klassifikation | Løsningen bestod; blev også kørt igen med kandidatrettelser / R blokeret | SMOTE skal anvendes efter opdelingen af de oprindelige data; den gamle balancerede CSV-fil skal gendannes | Rettelse af evalueringsrækkefølgen, ikke blot syntaksen | 2 | #1069 gennemgået; fire kombinerede Python-kørsler af løsningen bestod |
| 11. Første klassifikatorer | Baseline fejlede; kandidatløsningen bestod / R blokeret | Bevar den udtrykkelige hensigt med OvR, samtidig med at det forældede argument fjernes | Fjernet `multi_class` | 3 | #1070 + #Den kombinerede kørsel med 1069 bestod; ikke uafhængig CI på PR-hovedet |
| 12. Flere klassifikatorer | Løsningen bestod; genkørsel af kandidaten bestod / R blokeret | Arver klassifikationsdataenes/problem med evalueringsrækkefølgen | Ingen separat blokerende API fastslået | 2 | #1069; R og kildelinks kræver stadig kvalificering |
| 13. Anvendt klassifikation | Løsningen bestod; både native ONNX-inferens og inferens i browseren bestod / N/A | Samme bekymring om datalækage; inferensrøgalarm er ikke validering af nøjagtighed | Den eksisterende CDN-runtime i browseren indlæste også modellen | 0 | #1069 gennemgået; vektoren med sojasauce gav resultat `japanese` i begge kørselsmiljøer |
| 14. Visualisering af klyngedannelse | Baseline fejlede; den fuldt rettede løsning bestod / R blokeret | Begræns korrelation til numeriske features | `corr` blandede typer; seaborn `FacetGrid(size=...)` | 3 | #1098 flettet; numeriske/plotinvarianter bestod |
| 15. K-means | Baseline fejlede; den fuldt rettede løsning bestod / R blokeret | Tester-notesbogen klassificerer fejlagtigt et kontinuerligt mål; den blev bevidst ikke redesignet | Seaborn med positionsbaserede argumenter `lineplot`; tekstcelle markeret som Python | 2 | #1098 flettet; kontroller af albue/og klynger bestod; testeren kræver en modelleringsbeslutning |
| 16. Introduktion til NLP | N/A / N/A | NLTK-ressourcer skal installeres ud over Python-pakkerne | Korpus-/ressourceforudsætninger | 0 | Forveksl ikke pakkeinstallation med installation af korpus |
| 17. NLP-opgaver | N/A / N/A | Ingen målrettet påstand om udførelse for eksempler, der kun består af tekst | Udgået ekstern korpus-/ressourcemål | 1 | Find en passende erstatning for ressourcen |
| 18. Oversættelse / og sentiment | Baselinen manglede lokal tekst; alle seks løsningsceller bestod senere med de nødvendige forudsætninger / N/A | Bog i public domain + `punkt_tab` påkrævet; den erstattende oversættelsestjeneste returnerede hastighedsbegrænsning | Fjernet `TextBlob.translate()` fra teksten | 0 | #1071/#1062 gennemgået; godkendelse af afhængigheden er uafklaret internt |
| 19. Hotelanmeldelser 1 | Startfilens røgalarmtest bestod; løsningen blev blokeret af en manglende forudsætning / N/A | Kaggle-datasæt kræves; hele løsningen er ikke kvalificeret | Ingen konklusion om API'er ud over datablockeringen | 0 | #1096 flettet; skaf et tilladt datasæt, og kør igen |
| 20. Hotelanmeldelser 2 | Startfilens røgalarmtest bestod; tre løsninger blev blokeret af manglende forudsætninger / N/A | Kilde/filtrerede hoteldata kræves; outputnøjagtighed er ikke verificeret | Ingen konklusion om API'er ud over datablockeringen | 0 | #1096 flettet; kør alle trin efter tilladt dataklargøring |
| 21. Introduktion til tidsserier | Baseline fejlede; den fuldt rettede løsning bestod på 46.25s / N/A | Det blev verificeret, at de præcis 26.304 inputrækker blev bevaret | Timefrekvens med stort begyndelsesbogstav | 0 | #1101 flettet; alle kopier af hjælpere dækket |
| 22. ARIMA | Baseline fejlede; den fulde kompatibilitetsløsning bestod på 581.67s / N/A | Horisontens/tekst-/og akseproblem er stadig separat; den rapporterede MAPE afhænger af kørslen | `H` frekvens; fjernet `as_matrix` | 0 | #1101 flettet; #1072 gennemgået, #rettelser til 1065 anmodet |
| 23. SVR | Baseline fejlede; løsningen bestod på 45.81s / N/A | Den fungerende notesbog stopper bevidst ved `x_train, y_train = None`; ikke en fejl ved en færdig løsning | Fjernet `as_matrix`, standardindstillinger for timefrekvens | 0 | #1101 flettet; advarsel om feature-navne består |
| 24. Q-learning | Baseline fejlede; begge kandidatløsninger bestod / N/A | Hovedforløb 78.5s, opgave 156.9s; stokastiske køretider og output er ikke deterministiske garantier | Fjernet `np.float`; README-indrykning | 0 | #1088 gennemgået med endelige beviser fra fulde kørsler |
| 25. Gym | Baseline fejlede; den fulde kandidatløsning bestod på 1,207.9s / N/A | 100,000 træningsepisoder; gennemsnitlig evalueringsbelønning 190.17/100 episoder, ikke en påstand om, at opgaven er løst | Gym til Gymnasium; reset-/step-/og render-API'er | 1 | #1087 gennemgået; sammenlæg #1082; skrivebordsbrugerflade ikke kontrolleret |
| 26. Anvendelser i den virkelige verden | N/A / N/A | Ingen målrettet teknisk fejl fastslået | Udgåede ressourcer til implementering/og segmentering | 2 | Quizlinks rettet; udvælgelse af ressourcer udestår |
| Ekstra efterskrift om fejlfinding | N/A / N/A | Intet defineret engelsk quizpar; opfind ikke eller genbrug uvedkommende vurderings-id'er | N/A | 0 | Ejeren af undervisningsmaterialet skal beslutte, om det skal være en vurderet lektion eller et ikke-vurderet efterskrift |
| Tillæg: grundlæggende PyTorch | Hele notesbogen bestod på 18,6 sek. / N/A | Kørsel er ikke en fuld pædagogisk/indholdscertificering | Ingen blokerende API i det testede PyTorch | Se oversigten i roden | Beholdes separat fra de 26 klassiske ML-vurderinger |

Alle 27 lektions-/README-filer til efterord havde opgave-/udfordrings-/gennemgangs- eller videnskontrolmarkører. Dette strukturtjek beviser ikke kvaliteten eller fuldstændigheden af hver øvelse. Rodnavigationen viser 25 nummererede lektioner og to efterord, mens arkivet beskriver 26 vurderede lektioner. Afklar denne præsentation uden at ændre forfatternavne eller opfinde vurderinger.

### Applikationstjek

Flask-reparationen har ti målrettede tests, der afprøver en model trænet ud fra den faktiske løsningsnotesbog i et midlertidigt datatræ. De dækker gyldige/omordnede/decimale funktioner, nøjagtigt antal, manglende/ekstra/dublerede/ikke-numeriske/ikke-endelige/input uden for intervallet, inklusive grænser, modelplacering fra en fremmed arbejdsmappe, vejledning ved manglende model og direkte opstart uden debug. Den gamle versionsstyrede pickle-fil blev ikke erstattet eller præsenteret som en portabel model.

Den ONNX-model, der blev anvendt til klassifikation, blev indlæst med ONNX Runtime 1.32.0 og returnerede `thai` for et float32-nulvektortjekinput med formen `(1, 380)`. Den virkelige browserapplikation indlæste også sin CDN-runtime/model: valg af sojasovs gav `japanese`, hvilket stemmer overens med native inferens, hvor funktion 327 er sat. Et tomt valg gav den forventede valideringsmeddelelse, og der blev ikke registreret inferensfejl. Dette er tjek af indlæsning,/input,/output og brugergrænseflade, ikke validering af nøjagtighed eller alle inputkombinationer.

## 3. Prioritering af issues

Alle syv åbne issues blev hentet med `gh issue list --state open --limit 500` samt strukturerede felter. Alle syv er gyldige i forhold til det relevante oprindelige udgangspunkt; ingen blev stiltiende lukket som forældet eller markeret som rettet, blot fordi der findes en mulig PR.

De følgende kommentarer er udkast, ikke kommentarer, der er slået op på issues. Etiketter er anbefalinger, ikke påstande om, at etiketterne er blevet anvendt. Ingen oplysninger om sårbarheder hører hjemme i disse offentlige issuekommentarer.

| # | Titel | Kategori | Gengivelse / status | Anbefalet handling |
|---|---|---|---|---|
| #1084 | Linket til opgavedatasættet virker ikke (Poetisk licens / Emily Dickinson) | Ødelagt link / forudsætning for data | Gyldig; PoetryDB-erstatningsendepunktet returnerede 446 digtoptegnelser, og lokal sentimenttest bestod | Link #1085; vedligeholdergennemgang, og luk derefter, når den er flettet ind/bekræftet |
| #1081 | 8-Forstærkningslæring/2-Gym forældet | Fejl / afhængighed | Gyldig fejl i ældre API; #kandidat 1087 kører helt igennem | Saml #1087/#1082; migreringen må ikke flettes ind automatisk |
| #1063 | 7-Tidsserier/2-ARIMA-fejl | Indhold / prognosenøjagtighed | Gyldigt horisont-/plotproblem, uafhængigt af den rettede pandas-kompatibilitet | Gennemgå #1072; foretrækkes frem for #1065; lad forblive åben, indtil den semantiske rettelse er verificeret |
| #1061 | translate-funktion ikke fundet i textblob | Fejl / fjernet API | Gyldig med den aktuelle TextBlob; det foreslåede alternativ blev begrænset af hastighedsgrænser | Saml #1071/#1062; beslutningen om afhængighed forbliver privat |
| #1059 | multi_class brugt i vejledningen, forældet i sklearn 1.5 | Fejl / fjernet API | Den aktuelle løsning fejlede; den eksplicitte OvR-kandidat bestod | Gennemgå #1070 med #1069; foretrækkes frem for #1060 |
| #1056 | Linket til eksemplet på polynomisk regression er forældet | Ødelagt link | Gyldigt; den foreslåede nye side virker, men dens underafsnit er forkert | Anvend det indlejrede forslag på #1057; egnet som lille dokumentationsopgave, har allerede en aktiv PR |
| #1055 | SMOTE før train_test_split forvrænger evalueringen | Indhold / evalueringskorrekthed | Gyldigt; syntetiske eksempler må ikke indgå i testfordelingen | Gennemgå #1069, generér data igen, og gennemgå målingerne; ikke en god førstegangsopgave om modelleringsændringer |

**Udkast til #1084:** "Tak for at gøre opmærksom på dette. Linket til opgavens korpus skal udskiftes. Jeg har kontrolleret PoetryDB-endepunktet, der foreslås i #1085: JSON'en viser titler og digtlinjer, og eksemplet med sentimentanalyse af den gemte fil ved hjælp af/TextBlob kører. Gennemgå venligst denne målrettede erstatning; dette issue bør forblive åbent, indtil opgaven er opdateret og ændringen bekræftet."

**Udkast til #1081:** "Bekræftet med de aktuelle afhængigheder. Hele løsningen i #1087 kører nu med Gymnasium, inklusive dens 100.000 træningsepisoder og GIF-output i et headless-miljø. Dette bekræfter kørslen, ikke at opgaven er løst med en bestemt score eller visning på skrivebordet. Saml venligst de overlappende ændringer i #1082, og luk først dette issue, når migreringen er gennemgået og flettet ind."

**Udkast til #1063:** "Bekræftet. Kompatibilitetsrettelserne i #1101 løser ikke i sig selv semantikken for prognosemål og plots i README-filen. #1072 tager hånd om disse forhold; #1065 tilføjer i stedet et ekstra mål ved en horisont på tre trin. Kontrollér venligst horisonterne 1 og 3, og sørg for, at README-filen og løsningen stemmer overens, før dette lukkes."

**Udkast til #1061:** "Bekræftet: den aktuelle TextBlob har ikke længere translate(). #1071 tilbyder en separat oversættelsesafhængighed, mens #1062 gør det gamle kald ikke-kørbart. Den aktuelle erstatningsforespørgsel blev hastighedsbegrænset under gennemgangen, så den bliver ikke rapporteret som fuldt kvalificeret. Afgør venligst en understøttet tilgang til den valgfrie tjeneste, før dette lukkes."

**Udkast til #1059:** "Bekræftet i det aktuelle scikit-learn-miljø. Med #1070 og den separate rettelse af evalueringsrækkefølgen i #1069 anvendt sammen kører alle fire Python-klassifikationsløsninger. Dette er dokumentation for den samlede patch, ikke CI for de enkelte PR-heads. Gennemgå venligst den eksplicitte ændring til OneVsRestClassifier i stedet for at beholde det forældede primære kald."

**Udkast til #1056:** "Bekræftet. Den foreslåede erstatningsside i #1057 findes, men det valgte fragment viser logaritmisk transformation i stedet for eksempler på polynomisk regression. Et indlejret forslag peger nu på den eksisterende sektion med eksempler på polynomisk regression. Anvend venligst denne målrettede rettelse, og lad de genererede oversættelser synkronisere igen fra engelsk."

**Udkast til #1055:** "Bekræftet. Opdeling efter oversampling forringer evalueringsfordelingen. #1069 flytter oversampling til træningsdataene; alle fire Python-løsningsnotesbøger kører med den og #1070. Generér venligst den oprindelige, ubalancerede, rensede CSV-fil igen i stedet for at genbruge en tidligere balanceret fil, og gennemgå de resulterende målinger på hold-out-dataene, før issue lukkes."

## 4. Gennemgang af pull requests

Den oprindelige oversigt brugte `gh pr list --state open --limit 200`. Alle 25 eksisterende PR'er blev gennemgået med hensyn til omfang, head-revision, kontroller, CLA, konflikter,/flettestatus, genererede oversættelser og alder. Gennemgange blev kun indsendt efter at have bekræftet, at PR'en stadig var åben på det undersøgte head; det forkerte anker til polynomisk regression fik et faktisk indlejret GitHub-forslag.

CI-kolonnen nedenfor indeholder de kontroller, som GitHub rapporterede i det registrerede øjebliksbillede. En bestået CLA- eller CodeQL-kontrol betyder ikke, at en notesbog er blevet kørt. De oprindelige flettemetadata angav, at ændringen kunne flettes, men var blokeret af/krav om gennemgang; senere svar på listeforespørgsler returnerede til tider `UNKNOWN`, hvilket ikke er tegn på, at en konflikt eller et krav om gennemgang er forsvundet.

Alder og inaktivitet er forskellen i UTC-kalenderdage frem til 9. december 2026, baseret på oprettelses-/og opdateringstidspunkter registreret, før disse gennemgange blev indsendt. De er ikke målinger af forløbne timer eller en grund til automatisk at lukke en ellers gyldig rettelse.

<!-- PR_TABLE -->

| # | Titel | Alder / inaktive dage | CI-øjebliksbillede | Risiko | Beslutning / faktisk gennemgang |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Ret fjernet np.float og indrykningsfejl i 1-QLearning | 8 / 8 | licens/cla: BESTÅET | Funktionel lektionsændring | Hele kandidaten bestod; menneskelig gennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migrér 2-Gym-lektion fra ældre Gym til Gymnasium | 8 / 8 | licens/cla: BESTÅET | Funktionel migrering; ikke-deterministisk indlæring | Hele kandidaten bestod; saml #1082; menneskelig gennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Ret indlæsning af timedata i pandas 3 | 8 / 8 | licens/cla: BESTÅET | Delvis kompatibilitetsdækning | Anbefal lukning; overhalet af den flettede #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Genskab et korpus af digte, der kan downloades, til NLP-opgaven om sentimentanalyse | 13 / 13 | licens/cla: BESTÅET | Lille ændring af dokumentation for dataressource | Endepunkt/lokal sentimentanalyse kontrolleret; beslutning fra vedligeholder; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Opdatering af kode i clustering-README | 19 / 19 | licens/cla: BESTÅET | Blandet arbejdsforløbsomfang; ugyldig notesbog | Ændringer ønsket; opdel/fjern overhalede ændringer; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migrér Gym-eksempler til Gymnasium | 31 / 18 | licens/cla: I KØ | Overlappende funktionel migrering | Saml med #1087; separat head ikke kørt; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | vedligeholdelse(i18n): synkroniser oversættelser med de seneste kildeændringer | 33 / 32 | Analyser (handlinger): BESTÅET; Analyser (javascript-typescript): BESTÅET; Analyser (python): BESTÅET; licens/cla: I KØ; CodeQL: BESTÅET | Genererede oversættelser; uden for redigeringsomfanget | Gennemgang af oversættelsesvedligeholder; ingen automatisk sammenfletning; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Ret ARIMA-prognosemål og plotakser | 33 / 0 | Analyser (handlinger): BESTÅET; Analyser (javascript-typescript): BESTÅET; Analyser (python): BESTÅET; CodeQL: BESTÅET; licens/cla: BESTÅET | Prognosekorrekthed | Foreslået horisont/validering af plot; menneskelig gennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Erstat fjernet TextBlob-oversættelses-API | 33 / 0 | Analyser (handlinger): BESTÅET; Analyser (javascript-typescript): BESTÅET; Analyser (python): BESTÅET; CodeQL: BESTÅET; licens/cla: BESTÅET | Ny tjeneste/afhængighed; hastighedsgrænse ved kørsel | Foreslåede ændringer; privat beslutning om afhængighed afventer; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Erstat forældet LogisticRegression multi_class parameter | 33 / 0 | Analyser (handlinger): BESTÅET; Analyser (javascript-typescript): BESTÅET; Analyser (python): BESTÅET; CodeQL: BESTÅET; licens/cla: BESTÅET | Fjernet API; bevar OvR-semantikken | Samlede Python-kørsler bestod; menneskelig gennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Anvend kun SMOTE efter opdeling af trænings- og testdata | 33 / 0 | Analyser (handlinger): BESTÅET; Analyser (javascript-typescript): BESTÅET; Analyser (python): BESTÅET; CodeQL: BESTÅET; licens/cla: BESTÅET | Datablødning i evalueringen / målinger | Samlede Python-kørsler bestod; menneskelig/R-gennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Ret ARIMA-lektionens outputtabel og plot | 33 / 33 | licens/cla: BESTÅET | Forkert fjerde mål | Ændringer ønsket; foretræk #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Ret TextBlob translate-eksempel i 3-Translation-Sentiment | 35 / 33 | licens/cla: BESTÅET | Øvelsen kan stadig ikke køres | Saml en understøttet tilgang med #1071; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Ret: multi_class fejl med forældet parameter | 38 / 32 | licens/cla: BESTÅET | Forældet hovedkald stadig med | Ændringer ønsket; foretræk #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Ret ødelagt link til eksempler på polynomisk regression (#1056) | 41 / 33 | licens/cla: BESTÅET | Forkert destinationsunderafsnit | Ændringer ønsket; indlejret erstatning indsendt; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licens/cla: I KØ | Ikke-integreret, uvedkommende rodprojekt | Anbefal lukning eller et separat forslag med afgrænset omfang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Ret tom notesbog ved at genskabe gyldig JSON-struktur (#1010) | 62 / 33 | licens/cla: I KØ | Fungerende løsning erstatter elevøvelse | Anbefal lukning; overhalet af #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Ret ødelagte billedstier og links i R-løsningsnotesbøger | 63 / 33 | licens/cla: BESTÅET | Dokumentationslinks i R-kilder | Foreslå rebase; R-gengivelse ikke tilgængelig; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Ret STAT 501-linket til eksempler på polynomisk regression, så det peger på den aktuelle side | 72 / 33 | licens/cla: BESTÅET | Genererede oversættelser; forkert underafsnit | Ændringer ønsket; saml den engelske rettelse; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Erstat udfaset Microsoft Responsible AI-link | 72 / 26 | licens/cla: BESTÅET | Ubetydelig ændring af ressourcelink | Beskyttet automatisk sammenfletning afvist; beslutning fra vedligeholder; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | Ret forældet pandas- as_matrix brug | 88 / 33 | licens/cla: BESTÅET | Delvis/dubleret hjælpefunktionsændring | Anbefal lukning; overhalet af #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Tilføj hurtigstart til GitHub Codespaces og køreplan for pensumspor i README | 88 / 33 | licens/cla: SUCCESS | Omfattende opsætning/tilføjelse af køreplan | Foreslået opdeling/afklaring af krav; ejergennemgang; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | ret(dokumentation): opdater tekstformatering i notesbogen 2-Regression tools | 90 / 33 | licens/cla: QUEUED | Arbejdseksempel erstatter startskabelon | Anbefal lukning; erstattet af #1096; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Erstat as_matrix() med to_numpy() for arrays | 121 / 33 | licens/cla: SUCCESS | Dubleret ændring af central hjælper | Anbefal lukning; erstattet af #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Erstat as_matrix() med to_numpy() af hensyn til kompatibilitet | 121 / 33 | licens/cla: SUCCESS | Kun én lokal hjælper | Anbefal lukning; erstattet af #1101; [KOMMENTAR](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Fletningshandlinger

Det eneste fletteforsøg var beskyttet `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, efter kontrol af dets begrænsede omfang og erstatningsmål. GitHub afviste det, fordi automatisk fletning ikke er aktiveret for dette repository. Der fulgte ingen umiddelbar fletning, alternativ flette-API, force push eller omgåelse af beskyttelse.

Ingen migrering til en større version, workflowændring, genereret oversættelses-PR eller væsentlig modelleringsændring blev flettet automatisk i denne session. GitHub rapporterede senere fletninger af nyåbnede rettelses-PR'er; deres aktuelle tilstande er angivet nedenfor uden at tilskrive disse eksterne flettehandlinger til denne gennemgang.

## 5. Sikkerhedsfund og begrænsninger

Følsomme scannerregistreringer og undersøgelser af relevans blev opbevaret i private sessionsartefakter. Ingen sårbarhedsdetaljer blev indsendt i offentlige issues. Det private MSRC-orienterede triageudkast er **ikke** en indsendt sikkerhedsadvisering og hævder ikke, at scannerfundene er valideret som sårbarheder, der kan udnyttes.

Udgangspunktet havde **26 åbne Dependabot-advarsler** (3 kritiske, 8 høje, 13 middel, 2 lave), **60 åbne kode-scanningsadvarsler** (43 høje, 17 middel), og ingen poster om hemmelighedsscanning blev returneret i det indfangede API-svar. Optællinger fra forskellige scannere overlapper og må ikke summeres til et antal forskellige sårbarheder, der kan udnyttes. Et tomt svar fra hemmelighedsscanningen beviser ikke, at der ikke findes hemmeligheder i historikken.

| Alvorlighed | Område | Fund / evidensstatus | Rettelse eller næste handling | PR |
|---|---|---|---|---|
| KRITISK / HØJ / MIDDEL / LAV, tildelt af scanneren | Afhængighedsadvarsler | 26 advarsler ved udgangspunktet; påvirkning på tværs af hele repositoryet og lukning er ikke fastslået | Kør scanning på flettede afhængighedsgrafer igen; triagér privat de resterende manifest-specifikke advarsler | #1102 erstatter quizgrafen, ikke alle afhængigheder i repositoryet |
| HØJ / MIDDEL, tildelt af scanneren | Kodescanning | 60 advarsler ved udgangspunktet; 57 vedrører genereret R-HTML/leverandørindhold | Generér igen med en understøttet R-værktøjskæde, og kør scanning igen; vurder privat de resterende førstepartsregistreringer | Ingen generel afvisning eller manuel rettelse af minificeret bibliotek |
| Fund fra afhængighedsrevision, ikke en påstand om udnyttelse | Quizens npm-graf | Oprindelig revision: 41 fund; ny låst graf: ingen rapporteret | Ren installation, build, lint, fokuserede tests og fuld browsergennemgang bestod | #1102 |
| LAV hærdning | Tokenomfang i eksisterende workflow | Lås/SLSA-build manglede eksplicitte minimumsomfang | Issue-låsejob begrænset til issue-skrivning; build-standardadgang gjort skrivebeskyttet; eksisterende proveniensomfang bevaret | #1103 |
| LAV korrekthed / integritet | Output fra proveniens-workflow | Hashtrinnet udsendte en anden nøgle end joboutputforbrugeren | Forbind den udsendte `digests` nøgle, og verificér faktiske filhashes | #1103; faktiske udgivelsesartefakter kræver stadig en beslutning |
| Hærdning, ingen fjernudnyttelse fastslået | Lokal Flask-vejledning | Input/opsætning/fejlsøgningsadfærden var skrøbelig; kun indlæsning af betroede lokale modeller blev observeret | Navngivne, endelige/områdekontrollerede funktioner, eksplicitte fejl, deterministisk modelsti og opstart uden fejlsøgning | #1100 |
| Relevans ikke bekræftet | Valgfri afhængighed kun til validering | Et åbent interval i en historisk advisering gav en ekstra markering; skadelighed i senere versioner blev ikke fastslået | Tilføjelsen blev fjernet uden at undertrykke adviseringen; genoprettet miljørevision rapporterer nul; privat opfølgning bevaret | Denne gennemgang tilføjede ingen ny afhængighed fra det eksperiment |
| Ikke verificeret | PDF-værktøjer i rodmappen | npm audit i rodmappen fejlede med "must provide string spec" gennem både konfigurerede og direkte registryforsøg | Reparer/gengiv/værktøjsafhængighedsgrafen separat; ikke et rent resultat | Opfølgning fra vedligeholder |

Alle fem undersøgte aktuelle workflows brugte allerede action-referencer fastgjort til commit-SHA'er. Ingen `pull_request_target` brug eller direkte interpolation af ikke-betroede hændelsesudtryk i shellkommandoer blev fastslået ved den afgrænsede kildegennemgang. Dette er ikke en omfattende garanti for fremtidige workflowændringer eller tredjeparts-actions' interne funktion.

Den endelige isolerede miljørapport `pip-audit` rapporterer nul kendte sårbarheder **efter fjernelse af den valgfrie afhængighed, der kun blev brugt til validering**. Det beviser ikke, at tidligere kørsel var sikker, fastslår ikke artefakters proveniens, reviderer ikke alle mulige elevinstallationer og erstatter ikke triage af GitHub-advarsler. Opret nye, midlertidige valideringsmiljøer før yderligere arbejde med ikke-betroede afhængigheder.

### Format for sikkerhedsgennemgangens opsummering

Den bekræftede hærdningsobservation nedenfor har lav alvorlighed; den er ikke en nydemonstreret sårbarhed, der kan udnyttes. Poster, der kun stammer fra scannere, holdes adskilt fra denne kildebaserede observation.

| # | Alvorlighed | Fil | Linjer | Sårbarhed | Sikkerhed |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ LAV | `.github/workflows/lock.yml` | 10-11, afgrænsning rettet | Manglede eksplicit minimumsomfang for token; rettet | 10/10 for konfigurationsobservation |

Vedligeholderen valgte "Fix all issues" under gennemgangen. Rettelserne med afgrænset omfang ovenfor blev implementeret; uafklaret scannerrelevans, regenerering af R og miljøkvalificering forbliver udtrykkeligt åbne i stedet for at blive fremstillet som rettede sårbarheder.

## 6. Åbnede rettelses-PR'er

Hver rettelse bruger et separat/tema og bevarer repositoryets fulde oversættelses-PR-skabelon med N/A-kontekst. Den engelske quizkilde under `quiz-app/src/assets/translations/en.json` er ikke en genereret oversættelse i rodmappen. Kildequizfiler på andre sprog blev ikke redigeret.

Tilstandene nedenfor er aktuelle øjebliksbilleder, ikke løfter om fremtidige tilstande. Den fulde evidens og de resterende begrænsninger står i hver PR-tekst; rapporten bør opdateres i stedet for stiltiende at behandle alle senere ændringer i repositoryet som en del af denne gennemgang.

<!-- FIX_PR_TABLE -->

| PR | Tema | Aktuel tilstand | Validering |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Gendan fire gyldige, tomme startnotesbøger | FLETTET | Fire nbformat-/link-/nbconvert-røgtjek |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Link til 26 engelske README-quizpar | FLETTET | 52 aktive titler/ID'er; præcis allowlist med kun indhold |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Kompatibilitet for pandas i clustering/og seaborn | FLETTET | To fulde løsninger plus plot/clustering-invarianter |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Ret forældede quizlinks i engelske R-kilder | FLETTET | 14 filer / 22 erstatninger; 11 aktive endepunkttitler |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Flask-prediktionsinput og lokal opsætning | FLETTET | 10 regressionstests med den faktiske model |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Kompatibilitet for hjælper til tidsserier/og loader | FLETTET | Fem hjælpere, tre fokuserede tests, tre fulde løsninger |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Vue-runtime til quiz/runtime/tilpasning af build | FLETTET | Ren installation, revision, tests/lint/build og fuld DOM-gennemgang |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Workflowomfang og output fra proveniens | FLETTET | Faktisk Bash-hashpipeline og YAML-/invarianter for fastlåsning |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Nøjagtighed i indledende engelske quizzer | FLETTET | Kun fire strenge; quizintegritet/lint/build |

Vigtige kontrolresultater:

- Fire startfiler på nul byte blev til gyldige, tomme notesbøger i format 4. Alle fire bestod nbformat- og nbconvert-røgtjek; ingen færdige løsninger eller eksterne datasæt blev kopieret ind i øvelserne.
- Alle 52 vurderede engelske quizendepunkter i README returnerede HTTP 200 **og den forventede quiz-H1**, ikke blot en SPA-reservevisning. Opfølgningen på R-kilderne rettede 22 erstatninger på tværs af 14 filer og kontrollerede alle 11 forskellige endepunkttitler; den hævdede ikke, at R-kørsel var gennemført.
- Begge clustering-løsninger blev kørt efter rettelser af numerisk korrelation, moderne seaborn og celletyper. Ti ikke-stigende elbow-værdier og fuldstændig tildeling af tre klynger blev kontrolleret.
- Alle fem loaderhjælpere til tidsserier/bevarede nøjagtige timeværdier og tensorinvarianter, herunder flere horisonter. De tre fulde løsninger bestod; eksisterende grænser for/kovarians/advarselsfiltre er dokumenteret i #1101.
- Den endelige DOM-gennemgang af quizproduktionen gennemførte alle 52 engelske quizzer, 156 klik på korrekte svar, 52 kontroller af feedback på forkerte svar, én quiz på hvert af syv lokaliteter, nulstilling af ruter, direkte initialisering af fransk lokalitet, fallback til nedarvede lokalitetsnøgler og gengivelse af ukendte ruter. Implementering i en undermappe gengav også fransk indhold med den korrekte router-/og aktivbase.
- Den senere korrektion af quiznøjagtigheden på fire strenge bestod integritetstests, lint og build. Den forudgående browsergennemgang af 52 quizzer må ikke fejlagtigt fremstilles som kørt efter disse efterfølgende ordlydsændringer.

## 7. Beslutninger og opfølgning for menneskelige vedligeholdere

Denne gennemgang lukkede ikke stiltiende issues, slettede andre bidragyderes grene eller ændrede forfatterskab/og licensering eller redigerede genererede oversættelser manuelt. De resterende punkter er reelle begrænsninger i validering/og ansvar, ikke påstande om, at en manglende forudsætning nødvendigvis er en kodefejl.

Den næste kvalificering bør bruge én samlet revision, efter at de gennemgåede rettelser er flettet. Beregn ikke en ny samlet grøn status ved at lægge kørsler fra forskellige grene, miljøer, datasæt og udførelsespolitikker sammen.

| Beslutning / arbejde | Påkrævet resultat |
|---|---|
| Klassifikationsmodellering | Gennemgå #1069/#1070 samlet, gendan den ubalancerede kilde-CSV, kør Python og R igen, og vurder metrikker på holdout-data |
| ARIMA-semantik | Gennemgå #1072 efter #1101; test horisont 1/3 og plots; luk kun det fejlagtige alternativ med ekstra mål efter enighed |
| Migrering af reinforcement learning | Saml #1087/#1082, undersøg gengivelse på desktop, dokumentér ikke-deterministisk indlæringsydelse; overvej #1088 separat |
| Oversættelsesøvelse | Vælg en understøttet valgfri tjeneste/afhængighed efter privat afhængighedsgennemgang og håndtering af hastighedsbegrænsninger; saml #1071/#1062 |
| R-værktøjskæde | Stil R 4.x, CRAN-pakker og en R Jupyter-kerne til rådighed; kør ni R-notesbøger, og gengiv alle ni Rmd-kilder |
| Genereret R-HTML | Generér igen, og kør scanning; opbevar evidens for scannerrelevans privat |
| Hoteldatasæt | Hent data i overensstemmelse med vilkårene, generér de påkrævede filtrerede filer, og kør derefter alle trin for hotelanmeldelser |
| Manglende interne/ressourcelinks | Gennemgå #1048, anvend #den indlejrede rettelse i 1057, og kuratér de resterende eksterne ressourcer, der er anført i appendikset |
| Vurderingsstruktur | Beslut, om fejlsøgning indgår i vurderingen; afstem 25 nummererede lektioner + efterskrifter med præsentationen af 26 vurderinger; synkronisér lokaliserede quizkilder bevidst |
| Udgivelses-/PDF-værktøjer | Erstat SLSA-pladsholderartefakter med faktiske artefakter, eller fjern den ubrugte skabelon; reproducer PDF-build i rodmappen/og revision, før det hævdes, at funktionen understøttes |
| Flettepolitik | Behold det nuværende forbud, eller aktivér automatisk fletning udtrykkeligt via repositoryets normale politik; omgå den aldrig |
| Fuldstændighed af indhold | Færdiggør uafhængig gennemgang af/diagrammer/og tekst/af Python- og R-tilgængelighed; scanning af strukturelle markører og kørsel bekræfter ikke alle forklaringer |

### Foreslået CI, ikke implementeret eller flettet

Foreslå en separat PR/med ugentligt kvalificerings-workflow på `pull_request` og en ugentlig tidsplan, med skrivebeskyttede standardtilladelser, SHA-fastlåste actions, begrænset samtidighed/timeouts og uploadet fejlevidens. Det bør køre quizsernes rene installation/tests/lint/build- og genererede aktivkontroller, linkkontroller, færdige Python-løsninger via nbconvert samt R-notesbøger/og Rmd i et konfigureret R 4.x-job.

Klassificér pladsholdere i startskabeloner separat fra færdige løsninger. Gør krav til eksterne datasæt eksplicitte, og brug tilladte cachelagrede testdata eller dedikerede dataaktiverede jobs; skab aldrig et grønt resultat ved at springe fejlede kodeceller over, undertrykke advarsler globalt eller stiltiende bruge et andet datasæt. Hold legitimationsoplysninger og adgangsbegrænsede datasæt ude af kørsel for fork-PR'er. Dette samlede workflow er kun et forslag; #1103 redigerer to eksisterende workflows, ikke denne foreslåede kontrol.

## Appendiks med evidens og afhængigheder

Maskinlæsbar evidens opbevares i private sessionsartefakter: basisinventaret, alle 51 resultater fra notesbøger/tidsmålinger/logfiler, udtrukne linkresultater, endelige browserresultater, kørsler for kandidat-PR'er, workflow-hashkontroller, afhængighedsversioner/forældede resultater og offentliggjorte gennemgangs-id'er. Rå JSON for sikkerhedsadvarsler, private adviseringsnoter og downloadede korpusdata er **ikke** indsendt sammen med denne rapport.

De genererede afsnit nedenfor viser kun ikke-følsomme oplysninger om kørsel/afhængigheds-/og linkevidens. En blokeret eller fejlet kontrol bevares med vilje i stedet for at blive erstattet af en succesagtig opsummering.

<!-- GENERATED_EVIDENCE -->

### A. Afhængighedsinventar og beslutninger om versioner

Python-importerne nedenfor er, hvor det er relevant, knyttet til distributioner. Standardbiblioteks- og repository-lokale moduler er adskilt; en leksikalsk importoversigt kan ikke finde alle mulige dynamisk indlæste afhængigheder. Installerede versioner beskriver det isolerede gennemgangsmiljø, ikke en universel låsefil, der er indsendt med koden.

Det maskinlæsbare [afhængighedsinventar](../../REVIEW_DEPENDENCIES.json) indeholder importoplysninger pr. kilde/tilknytninger til R-pakker, hver post i begge npm-låsefiler (uden legitimationsoplysninger til registry/URL'er), direkte manifests, requirements og det isolerede valideringsmiljø. SHA-256-værdierne for låsefiler knytter inventaret til de undersøgte filer.

| Importeret rodmodul | Distribution / installeret version | Kildefiler |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Pythons standardbibliotek | 1 |
| `collections` | Pythons standardbibliotek | 5 |
| `common` | modul lokalt i repository | 4 |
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
| `rlboard` | modul lokalt i repository | 2 |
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

Den eneste registrerede Python-afhængighedsfil, der blev fundet inden for omfanget, er `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, og alle afhængigheder er uden versionslås. Andre lektioner baserer sig på instruktioner/til imports frem for en komplet fælles låsefil.

**Direkte R-pakkeoversigt:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versioner/og forældet status blev ikke verificeret uden R; transitive pakker, der installeres af disse metapakker, er ikke låst individuelt her.

| npm-manifest | Direkte afhængighed | Angivet versionsinterval |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Der blev lavet en oversigt over både rodens låsefil og quizzenes låsefil. Rodens PDF-manifest angiver docsify-to-pdf 0.0.5; registreringsdatabasen angav også 0.0.5 som den seneste version, hvilket ikke beviser, at dens transitive afhængighedsgraf eller PDF-kørsel er sikker. Fejlen ved sikkerhedsrevisionen er fortsat uløst.

| Quizafhængighed rapporteret af npm outdated | Aktuel | Ønsket | Seneste i registreringsdatabasen |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/Compiler 3.6 RC og Vue I18n 12 alpha blev ikke taget i brug. Router 5 og ESLint 10 er yderligere kandidater til større versionsopgraderinger, ikke opgraderet i det skjulte eller fremstillet som testet sammen med Router 4 / ESLint 9-validering. Alle eksisterende angivne versionsintervaller var opfyldt. Den eneste installerede Python-pakke, der blev rapporteret som forældet, var mpmath 1.3.0 i forhold til 1.4.1; den installerede SymPy kræver `mpmath>=1.1.0,<1.4`, så en ukritisk opgradering ville bryde denne begrænsning.

**Forældede/fjernede grænseflader, der blev fundet igen:** sklearn `multi_class`; timefrekvensen i pandas `H` og `as_matrix`; NumPy `np.float`; blandede typer `corr`; seaborn `FacetGrid(size=...)` og positionsbaserede `lineplot`; TextBlob `translate`; ældre Gym-kontrakter for reset/step/render. Intet `mean_squared_error(squared=...)` kald fandtes i de undersøgte engelske tidsseriekilder, så der blev ikke foretaget nogen spekulativ erstatning.

**Browser/CDN-afhængigheder:** Docsify 4.13.1 blev observeret under kørsel. Cuisine-HTML'en henviser til ONNX Runtime Web 1.9.0. Den faktiske browserapplikation indlæste denne runtime/model, afviste et tomt valg og returnerede japanese for soy sauce, hvilket stemmer overens med native ONNX-inferens. Disse smoke tests beviser ikke, at alle kombinationer, nøjagtigheden, CDN-integriteten eller understøttelsen af fremtidige browserversioner er i orden.

### B. Oversigt over oprindelig notebook-kørsel

Dette er resultater fra den oprindelige basislinje, ikke opdaterede totaler efter uafhængige rettelser. Varighederne er målinger pr. notebook-proces og kan ikke lægges sammen til samlet køretid.

| Notebook | Basislinjeresultat | Sekunder |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | fejlede | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | bestod | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | bestod | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | bestod | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | bestod | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | bestod | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | bestod | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | bestod | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | fejlede | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | bestod | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | bestod | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | bestod | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | bestod | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | fejlede | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | bestod | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | bestod | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | bestod | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | bestod | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | bestod | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | fejlede | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | bestod | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | blokeret – R ikke tilgængelig | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | fejlede | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | fejlede | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | fejlede | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | fejlede | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | fejlede | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | fejlede | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | fejlede | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | fejlede | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | fejlede | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | fejlede | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | bestod | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | fejlede | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | bestod | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | fejlede | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | fejlede | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | fejlede | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | fejlede | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | fejlede | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | fejlede | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | fejlede | 41.7 |
| `PyTorch_Fundamentals.ipynb` | bestod | 18.6 |

De ni Rmd-kilder blev også registreret, men ikke gengivet. Rå fejl, advarsler og eksekverede kopier forbliver private. Nogle oprindelige notebooks undertrykker advarsler internt, så indfangningen af advarsler er ikke udtømmende. Windows/beskeder om Jupyters hændelsesløkke og ikke-fatale modeladvarsler blev ikke omklassificeret som vellykket afhjælpning af forældede funktioner.

### C. Eksterne mål, der returnerer 404/410 ved basislinjen

HTTP-status er et øjebliksbillede, ikke et bevis på permanent nedlukning. URL'er vises som kode, så dette evidensbilag ikke præsenterer kendt ugyldige destinationer som anbefalede læringslinks. Elleve udfasede R-quizmål blev erstattet i #1099; de resterende mål fra basislinjen kræver stadig gennemgang/og genverificering.

| Status | Oprindeligt mål |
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

De fire manglende interne referencer var de to billedstier til regressionen i R-notebooken (`../images/slope.png`, `../images/calculation.png`) og den manglende `https://` på janitor-URL'en i R-notebooken og Rmd. #1048 dækker disse og relaterede stier fra tidligere lektioner; det er ikke blevet behandlet, som om det allerede var flettet ind.

### D. Reproducerbare kommandofamilier og begrænsninger

De bevarede sessionsscripts registrerer præcise argumenter og klargøring af kopier til engangsbrug. Følgende er kommandofamilier, ikke en påstand om, at alle valgfrie kørsler bestod.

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

Quizkommandoerne ovenfor bestod på den nye graf; produktionstesten af aktiver bestod to gange. Den dokumenterede `/ml-test/` build med basesti og browserruten bestod også. Det gamle, fastfrosne PR-1089-proxy-harness er ikke en generisk test af Vite og blev ikke præsenteret som bestået for den nye applikation.

Kandidatklassificering/Kørsler af forstærkningslæring brugte kopier til engangsbrug. Installationskommandoer blev udelukket for at undgå at ændre det fælles valideringsmiljø; celler med blandede installations- og/importer beholdt deres importer. Træningsløkker blev ikke forkortet. Den indledende Gym-fejl med udeladte importer og timeouten for Q-learning med et kort budget var problemer med harness-budgettet/; de endelige resultater af fulde kørsler er registreret separat, ikke slettet.

Sentimentløsningen bestod senere alle seks celler efter klargøring af den offentligt tilgængelige public domain-bog 1342 fra Project Gutenberg lokalt og installation af NLTK `punkt_tab` ressourcen. Denne lokale testfixture blev ikke indsendt og er forskellig fra en vellykket anmodning til en ekstern oversættelsestjeneste, som blev begrænset af en hastighedsgrænse.

npm audit på rodniveau fejlede; R-rendering/af kerner, containeropbygning, komplette hotelanmeldelsesløsninger og en samlet genkørsel af alt indhold efter rettelserne er fortsat ufuldstændige. Disse mangler forhindrer en generel erklæring om, at alt er grønt, eller at alle sikkerhedsproblemer er løst.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->