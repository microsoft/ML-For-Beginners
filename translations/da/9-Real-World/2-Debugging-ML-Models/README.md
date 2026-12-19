# Efterord: Fejlfinding af modeller i maskinlæring ved hjælp af komponenter i dashboardet for ansvarlig AI
 

## [Quiz før forelæsningen](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduktion

Maskinlæring påvirker vores hverdag. AI finder vej ind i nogle af de vigtigste systemer, der påvirker os som enkeltpersoner og som samfund, fra sundhedsvæsen, økonomi, uddannelse og beskæftigelse. Systemer og modeller indgår for eksempel i daglige beslutningsopgaver såsom diagnosticering i sundhedsvæsenet eller afsløring af svindel. Som følge heraf mødes fremskridtene inden for AI og den accelererede indførelse af teknologien af skiftende samfundsmæssige forventninger og øget regulering. Vi ser konstant områder, hvor AI-systemer fortsat ikke lever op til forventningerne; de afdækker nye udfordringer, og regeringer begynder at regulere AI-løsninger. Derfor er det vigtigt at analysere disse modeller for at sikre retfærdige, pålidelige, inkluderende og gennemsigtige resultater, som alle kan stilles til ansvar for.

I dette undervisningsforløb ser vi på praktiske værktøjer, der kan bruges til at vurdere, om en model har problemer med ansvarlig AI. Traditionelle metoder til fejlfinding af maskinlæring bygger ofte på kvantitative beregninger såsom samlet nøjagtighed eller gennemsnitligt fejltab. Forestil dig, hvad der kan ske, hvis de data, du bruger til at opbygge disse modeller, mangler bestemte demografiske grupper, såsom race, køn, politisk overbevisning eller religion, eller repræsenterer sådanne grupper uforholdsmæssigt meget. Hvad hvis modellens output fortolkes, så det favoriserer en bestemt demografisk gruppe? Det kan føre til en over- eller underrepræsentation af disse følsomme funktionsgrupper og dermed skabe problemer med retfærdighed, inklusion eller pålidelighed i modellen. En anden faktor er, at maskinlæringsmodeller betragtes som sorte bokse, hvilket gør det svært at forstå og forklare, hvad der driver modellens forudsigelser. Alt dette er udfordringer, som dataforskere og AI-udviklere står over for, når de ikke har tilstrækkelige værktøjer til at fejlfinde og vurdere en models retfærdighed eller troværdighed.

I denne lektion lærer du, hvordan du foretager fejlfinding af dine modeller ved hjælp af:

-	**Fejlanalyse**: finde ud af, hvor i din datafordeling modellen har høje fejlrater.
-	**Modeloversigt**: udføre sammenlignende analyser på tværs af forskellige datakohorter for at opdage forskelle i modellens præstationsmål.
-	**Dataanalyse**: undersøge, om dine data er over- eller underrepræsenteret på måder, der kan få modellen til at favorisere én demografisk gruppe frem for en anden.
-	**Funktionsvigtighed**: forstå, hvilke funktioner der driver modellens forudsigelser på globalt eller lokalt niveau.

## Forudsætning

Tag som forudsætning venligst kurset [Værktøjer til ansvarlig AI for udviklere](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF om værktøjer til ansvarlig AI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Fejlanalyse

Traditionelle mål for modellens ydeevne, der bruges til at måle nøjagtighed, er for det meste beregninger baseret på korrekte kontra forkerte forudsigelser. For eksempel kan det betragtes som en god præstation, hvis en model er 89 % nøjagtig med et fejltab på 0,001. Fejl er ofte ikke jævnt fordelt i det underliggende datasæt. Modellen kan have en nøjagtighed på 89 %, men du opdager måske, at der er forskellige områder af dine data, hvor modellen fejler 42 % af tiden. Disse fejlsituationer for bestemte datagrupper kan føre til problemer med retfærdighed eller pålidelighed. Det er vigtigt at forstå, hvor modellen klarer sig godt, og hvor den ikke gør. Dataområderne med mange unøjagtigheder i modellen kan vise sig at svare til en vigtig demografisk gruppe.  

![Analysér og fejlfind modelresultater](../../../../translated_images/da/ea-error-distribution.117452e1177c1dd8.webp)

Fejlanalysekomponenten i RAI-dashboardet viser med en trævisualisering, hvordan modelsvigt fordeler sig på tværs af forskellige kohorter. Dette er nyttigt til at finde funktioner eller områder i datasættet med en høj fejlrate. Når du ser, hvor de fleste af modellens unøjagtigheder stammer fra, kan du begynde at undersøge den grundlæggende årsag. Du kan også oprette datakohorter til analyse. Disse datakohorter hjælper med fejlfindingsprocessen, så du kan afgøre, hvorfor modellen fungerer godt i én kohorte, men giver fejl i en anden.   

![Fejlanalyse](../../../../translated_images/da/ea-error-cohort.6886209ea5d438c4.webp)

De visuelle indikatorer på trækortet hjælper med hurtigere at finde problemområder. For eksempel gælder det, at jo mørkere rød en knude i træet er, desto højere er fejlprocenten.  

Varmekort er en anden visualiseringsfunktion, som brugere kan anvende til at undersøge fejlprocenten ved hjælp af én eller to funktioner og finde årsager til modelfejl på tværs af et helt datasæt eller bestemte kohorter.

![Varmekort til fejlanalyse](../../../../translated_images/da/ea-heatmap.8d27185e28cee383.webp)

Brug fejlanalyse, når du har brug for at:

* Få en dyb forståelse af, hvordan modelfejl fordeler sig på tværs af et datasæt og flere input- og funktionsdimensioner.
* Opdele de samlede præstationsmål for automatisk at finde fejlbehæftede kohorter og målrette afhjælpende tiltag.

## Modeloversigt

Evaluering af en maskinlæringsmodels ydeevne kræver en helhedsforståelse af dens adfærd. Det kan opnås ved at gennemgå flere mål, såsom fejlrate, nøjagtighed, genkaldelse, præcision eller MAE (Gennemsnitlig absolut fejl) for at finde forskelle mellem præstationsmålene. Et præstationsmål ser måske godt ud, men unøjagtigheder kan komme frem i et andet mål. Desuden hjælper sammenligning af målene på tværs af hele datasættet eller forskellige kohorter med at afdække, hvor modellen fungerer godt, og hvor den ikke gør. Dette er især vigtigt, når man ser på modellens præstation for følsomme kontra ikke-følsomme funktioner (f.eks. patientens race, køn eller alder) for at afdække potentiel uretfærdighed i modellen. Hvis man for eksempel opdager, at modellen har flere fejl i en kohorte med følsomme funktioner, kan det afsløre potentiel uretfærdighed i modellen.

Modeloversigtskomponenten i RAI-dashboardet hjælper ikke blot med at analysere præstationsmålene for datarepræsentationen i en kohorte, men giver også brugerne mulighed for at sammenligne modellens adfærd på tværs af forskellige kohorter.

![Datakohorter – modeloversigt i RAI-dashboardet](../../../../translated_images/da/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Komponentens funktionsbaserede analysefunktion giver brugerne mulighed for at indsnævre dataundergrupper inden for en bestemt funktion og identificere afvigelser på et detaljeret niveau. Dashboardet har for eksempel indbygget intelligens, der automatisk opretter kohorter for en funktion, som brugeren har valgt (f.eks. *"time_in_hospital < 3"* eller *"time_in_hospital >= 7"*). Dermed kan brugeren isolere en bestemt funktion fra en større datagruppe for at se, om den er en vigtig faktor bag modellens fejlagtige resultater.

![Funktionskohorter – modeloversigt i RAI-dashboardet](../../../../translated_images/da/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Modeloversigtskomponenten understøtter to klasser af mål for forskelle:

**Forskelle i modellens ydeevne**: Disse målsæt danner grundlag for at beregne forskellen (afvigelsen) i værdierne for det valgte præstationsmål på tværs af dataundergrupper. Her er nogle eksempler:

* Forskel i nøjagtighed
* Forskel i fejlrate
* Forskel i præcision
* Forskel i genkaldelse
* Forskel i gennemsnitlig absolut fejl (MAE)

**Forskel i udvælgelsesrate**: Dette mål angiver forskellen i udvælgelsesraten (positiv forudsigelse) mellem undergrupper. Et eksempel er forskellen i godkendelsesrater for lån. Udvælgelsesrate betyder andelen af datapunkter i hver klasse, der klassificeres som 1 (ved binær klassifikation) eller fordelingen af forudsigelsesværdier (ved regression).

## Dataanalyse

> "Hvis man torturerer data længe nok, vil de tilstå hvad som helst" – Ronald Coase

Udsagnet lyder ekstremt, men det er sandt, at data kan manipuleres til at understøtte enhver konklusion. En sådan manipulation kan nogle gange ske utilsigtet. Som mennesker har vi alle fordomme, og det er ofte svært bevidst at opdage, hvornår vi selv introducerer skævhed i data. Det er fortsat en kompleks udfordring at sikre retfærdighed i AI og maskinlæring. 

Data er en stor blind vinkel for traditionelle mål for modellens ydeevne. Du kan have høj nøjagtighed, men det afspejler ikke altid den underliggende skævhed i dataene, som kan være til stede i datasættet. Hvis et datasæt over ansatte for eksempel viser, at 27 % af lederne i en virksomhed er kvinder og 73 % mænd, kan en AI-model til jobannoncer, der trænes på disse data, primært målrette annoncer om ledende stillinger mod mænd. Denne ubalance i dataene skævvred modellens forudsigelser til fordel for ét køn. Det afslører et retfærdighedsproblem, hvor AI-modellen har kønsskævhed.  

Dataanalysekomponenten i RAI-dashboardet hjælper med at identificere områder, hvor datasættet er over- eller underrepræsenteret. Den hjælper brugerne med at finde de grundlæggende årsager til fejl og retfærdighedsproblemer, der skyldes ubalancer i dataene eller manglende repræsentation af en bestemt datagruppe. Brugerne kan visualisere datasæt ud fra forudsagte og faktiske resultater, fejlgrupper og bestemte funktioner. Nogle gange kan opdagelsen af en underrepræsenteret datagruppe også vise, at modellen ikke lærer godt, hvilket forklarer de mange unøjagtigheder. En model med skæve data er ikke blot et retfærdighedsproblem, men viser også, at modellen ikke er inkluderende eller pålidelig.

![Dataanalysekomponent i RAI-dashboardet](../../../../translated_images/da/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Brug dataanalyse, når du har brug for at:

* Undersøge statistikker for datasættet ved at vælge forskellige filtre, der opdeler dataene i forskellige dimensioner (også kaldet kohorter).
* Forstå, hvordan datasættet fordeler sig på tværs af forskellige kohorter og funktionsgrupper.
* Afgøre, om dine resultater vedrørende retfærdighed, fejlanalyse og kausalitet (fra andre dashboardkomponenter) skyldes fordelingen i datasættet.
* Beslutte, på hvilke områder der skal indsamles flere data for at afhjælpe fejl, som skyldes repræsentationsproblemer, støj i etiketter eller funktioner, skævhed i etiketter og lignende faktorer.

## Modelinterpretabilitet

Maskinlæringsmodeller er ofte sorte bokse. Det kan være svært at forstå, hvilke vigtige datafunktioner der driver modellens forudsigelser. Det er vigtigt at være gennemsigtig omkring, hvorfor en model laver en bestemt forudsigelse. Hvis et AI-system for eksempel forudsiger, at en patient med diabetes risikerer at blive genindlagt på et hospital inden for 30 dage, bør det kunne fremlægge de data, der ligger til grund for forudsigelsen. Understøttende dataindikatorer skaber gennemsigtighed og hjælper klinikere eller hospitaler med at træffe velinformerede beslutninger. Desuden skaber muligheden for at forklare, hvorfor en model lavede en forudsigelse for en bestemt patient, ansvarlighed i forhold til sundhedsregler. Når du bruger maskinlæringsmodeller på måder, der påvirker menneskers liv, er det afgørende at forstå og forklare, hvad der påvirker modellens adfærd. Forklarlighed og interpretabilitet i modeller hjælper med at besvare spørgsmål i situationer som:

* Fejlfinding af modeller: Hvorfor lavede min model denne fejl? Hvordan kan jeg forbedre modellen?
* Samarbejde mellem mennesker og AI: Hvordan kan jeg forstå og have tillid til modellens beslutninger?
* Overholdelse af regler: Opfylder min model de juridiske krav?

Komponenten Funktionsvigtighed i RAI-dashboardet hjælper dig med at fejlfinde og få en omfattende forståelse af, hvordan en model laver forudsigelser. Den er også et nyttigt værktøj for maskinlæringsspecialister og beslutningstagere, der skal forklare og dokumentere, hvilke funktioner der påvirker en models adfærd med henblik på at overholde regler. Brugerne kan derefter udforske både globale og lokale forklaringer for at validere, hvilke funktioner der driver modellens forudsigelser. Globale forklaringer viser de vigtigste funktioner, der påvirkede modellens samlede forudsigelser. Lokale forklaringer viser, hvilke funktioner der førte til modellens forudsigelse i et bestemt tilfælde. Muligheden for at evaluere lokale forklaringer er også nyttig ved fejlfinding eller revision af et konkret tilfælde for bedre at forstå og fortolke, hvorfor modellen lavede en korrekt eller ukorrekt forudsigelse. 

![Komponenten Funktionsvigtighed i RAI-dashboardet](../../../../translated_images/da/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globale forklaringer: Hvilke funktioner påvirker for eksempel den overordnede adfærd i en model, der forudsiger genindlæggelse på hospitalet for diabetespatienter?
* Lokale forklaringer: Hvorfor forudsagde modellen for eksempel, at en diabetespatient over 60 år med tidligere indlæggelser ville eller ikke ville blive genindlagt på hospitalet inden for 30 dage?

Når modellens ydeevne undersøges på tværs af forskellige kohorter som led i fejlfindingsprocessen, viser Funktionsvigtighed, hvor stor indflydelse en funktion har på tværs af kohorterne. Det hjælper med at afdække afvigelser ved at sammenligne, hvor stor indflydelse funktionen har på modellens fejlagtige forudsigelser. Komponenten Funktionsvigtighed kan vise, hvilke værdier i en funktion der påvirkede modellens resultat positivt eller negativt. Hvis modellen for eksempel lavede en ukorrekt forudsigelse, kan du bruge komponenten til at gå i dybden og finde de funktioner eller funktionsværdier, der førte til forudsigelsen. Denne detaljeringsgrad hjælper ikke blot med fejlfinding, men sikrer også gennemsigtighed og ansvarlighed i forbindelse med revisioner. Endelig kan komponenten hjælpe dig med at identificere problemer med retfærdighed. Hvis en følsom funktion såsom etnicitet eller køn for eksempel har stor indflydelse på modellens forudsigelser, kan det være tegn på race- eller kønsskævhed i modellen.

![Funktionsvigtighed](../../../../translated_images/da/9-features-influence.3ead3d3f68a84029.webp)

Brug interpretabilitet, når du har brug for at:

* Afgøre, hvor troværdige dit AI-systems forudsigelser er, ved at forstå, hvilke funktioner der er vigtigst for forudsigelserne.
* Gribe fejlfindingen af din model an ved først at forstå modellen og finde ud af, om den bruger hensigtsmæssige funktioner eller blot falske korrelationer.
* Afdække potentielle kilder til uretfærdighed ved at undersøge, om modellen baserer sine forudsigelser på følsomme funktioner eller på funktioner, der er stærkt korrelerede med dem.
* Skabe brugertillid til modellens beslutninger ved at generere lokale forklaringer, der belyser resultaterne.
* Gennemføre en regelmæssig revision af et AI-system for at validere modeller og overvåge modellens beslutningers indvirkning på mennesker.

## Konklusion

Alle komponenterne i RAI-dashboardet er praktiske værktøjer, der hjælper dig med at opbygge maskinlæringsmodeller, som er mindre skadelige og mere troværdige for samfundet. De forbedrer forebyggelsen af trusler mod menneskerettighederne, diskrimination af eller udelukkelse af bestemte grupper fra livsmuligheder samt risikoen for fysisk eller psykisk skade. De hjælper også med at skabe tillid til modellens beslutninger ved at generere lokale forklaringer, der belyser resultaterne. Nogle potentielle skadevirkninger kan kategoriseres som:

- **Fordeling**, hvis eksempelvis ét køn eller én etnicitet favoriseres frem for en anden.
- **Servicekvalitet**. Hvis du træner data til ét bestemt scenarie, mens virkeligheden er langt mere kompleks, fører det til en dårligt fungerende tjeneste.
- **Stereotyper**. At knytte bestemte egenskaber til en bestemt gruppe på forhånd.
- **Nedgørelse**. At kritisere og stemple noget eller nogen på urimelig vis.
- **Over- eller underrepræsentation**. Tanken er, at en bestemt gruppe ikke er repræsenteret i et bestemt erhverv, og at enhver tjeneste eller funktion, der bliver ved med at fremme dette, bidrager til skade.

### Azure RAI-dashboard
 
[Azure RAI-dashboard](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) er bygget på open source-værktøjer, der er udviklet af førende akademiske institutioner og organisationer, herunder Microsoft, og som er afgørende for, at dataforskere og AI-udviklere bedre kan forstå modellers adfærd samt opdage og afhjælpe uønskede problemer i AI-modeller.

- Lær, hvordan du bruger de forskellige komponenter, ved at se nærmere på RAI-dashboardets [dokumentation.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Se nogle af RAI-dashboardets [eksempelnotesbøger](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) til fejlfinding i mere ansvarlige AI-scenarier i Azure Machine Learning. 
  
---
## 🚀 Udfordring 
 
For at forhindre statistiske eller datamæssige skævheder i at opstå fra starten bør vi: 

- sikre, at de personer, der arbejder med systemer, har forskellige baggrunde og perspektiver 
- investere i datasæt, der afspejler mangfoldigheden i vores samfund 
- udvikle bedre metoder til at opdage og korrigere skævheder, når de opstår 

Tænk på virkelige scenarier, hvor uretfærdighed er tydelig i forbindelse med udvikling og brug af modeller. Hvad bør vi ellers tage højde for? 

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/)
## Gennemgang og selvstudium 
 
I denne lektion har du lært om nogle af de praktiske værktøjer til at indarbejde ansvarlig AI i maskinlæring.  

Se denne workshop for at dykke dybere ned i emnerne: 

- Responsible AI Dashboard: Én samlet løsning til at omsætte RAI til praksis af Besmira Nushi og Mehrnoosh Sameki

[![Responsible AI Dashboard: Én samlet løsning til at omsætte RAI til praksis](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klik på billedet ovenfor for at se en video: Responsible AI Dashboard: Én samlet løsning til at omsætte RAI til praksis af Besmira Nushi og Mehrnoosh Sameki
 
Se følgende materialer for at lære mere om ansvarlig AI, og hvordan man bygger mere troværdige modeller: 

- Microsofts RAI-dashboardværktøjer til fejlfinding i ML-modeller: [Ressourcer om værktøjer til ansvarlig AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Udforsk værktøjssættet til ansvarlig AI: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Microsofts ressourcecenter for RAI: [Ressourcer om ansvarlig AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-forskningsgruppe: [FATE: Retfærdighed, ansvarlighed, gennemsigtighed og etik i AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Opgave

[Udforsk RAI-dashboardet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->