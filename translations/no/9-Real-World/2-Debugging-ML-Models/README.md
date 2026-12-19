# Etterord: Feilsøking av modeller i maskinlæring ved hjelp av komponenter i Responsible AI-dashbordet
 

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/)
 
## Innledning

Maskinlæring påvirker hverdagen vår. KI finner veien inn i noen av de viktigste systemene som påvirker oss både som enkeltpersoner og som samfunn, innen alt fra helsevesen, økonomi, utdanning og arbeidsliv. Systemer og modeller inngår for eksempel i daglige beslutningsoppgaver, som medisinske diagnoser eller oppdagelse av svindel. Følgelig møtes utviklingen innen KI og den økte innføringen av teknologien med endrede samfunnsforventninger og stadig strengere reguleringer. Vi ser stadig områder der KI-systemer ikke innfrir forventningene; de avdekker nye utfordringer, og myndighetene begynner å regulere KI-løsninger. Derfor er det viktig at disse modellene analyseres for å sikre rettferdige, pålitelige, inkluderende, transparente og ansvarlige resultater for alle.

I dette pensumet skal vi se på praktiske verktøy som kan brukes til å vurdere om en modell har problemer knyttet til ansvarlig KI. Tradisjonelle teknikker for feilsøking av maskinlæring bygger gjerne på kvantitative beregninger, for eksempel samlet nøyaktighet eller gjennomsnittlig feiltap. Tenk deg hva som kan skje når dataene du bruker til å bygge disse modellene, mangler enkelte demografiske grupper, for eksempel basert på etnisitet, kjønn, politisk syn eller religion, eller representerer slike grupper uforholdsmessig mye. Hva skjer hvis modellens utdata tolkes slik at de favoriserer en bestemt demografisk gruppe? Dette kan føre til over- eller underrepresentasjon av disse sensitive egenskapsgruppene, noe som igjen kan skape problemer med rettferdighet, inkludering eller pålitelighet i modellen. En annen faktor er at maskinlæringsmodeller regnes som svarte bokser, noe som gjør det vanskelig å forstå og forklare hva som ligger bak modellens prediksjoner. Dette er utfordringer dataforskere og KI-utviklere står overfor når de mangler tilstrekkelige verktøy for å feilsøke og vurdere rettferdigheten eller påliteligheten til en modell.

I denne leksjonen lærer du om feilsøking av modellene dine ved hjelp av:

-	**Feilanalyse**: finne ut hvor i datafordelingen modellen har høye feilrater.
-	**Modelloversikt**: gjennomføre sammenlignende analyser på tvers av ulike datakohorter for å avdekke forskjeller i modellens ytelsesmålinger.
-	**Dataanalyse**: undersøke hvor dataene kan være over- eller underrepresentert, slik at modellen kan bli skjev og favorisere én demografisk gruppe fremfor en annen.
-	**Funksjonsbetydning**: forstå hvilke funksjoner som påvirker modellens prediksjoner globalt eller lokalt.

## Forkunnskaper

Som forkunnskap kan du ta repetisjonskurset [Verktøy for ansvarlig KI for utviklere](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF om verktøy for ansvarlig KI](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Feilanalyse

Tradisjonelle ytelsesmålinger for modeller som brukes til å måle nøyaktighet, er for det meste beregninger basert på riktige kontra feilaktige prediksjoner. Det kan for eksempel regnes som god ytelse at en modell er nøyaktig 89 % av tiden og har et feiltap på 0,001. Feil er ofte ikke jevnt fordelt i det underliggende datasettet. Modellen kan ha en nøyaktighet på 89 %, men du kan oppdage at det finnes ulike områder i dataene der modellen feiler 42 % av tiden. Slike feil i bestemte datagrupper kan føre til problemer med rettferdighet eller pålitelighet. Det er viktig å forstå hvilke områder modellen fungerer godt eller dårlig på. Dataområdene der modellen har mange unøyaktigheter, kan vise seg å tilhøre en viktig demografisk gruppe.  

![Analyser og feilsøk modellfeil](../../../../translated_images/no/ea-error-distribution.117452e1177c1dd8.webp)

Feilanalysekomponenten i RAI-dashbordet viser med en trevisualisering hvordan modellfeilene fordeler seg på ulike kohorter. Dette er nyttig for å identifisere funksjoner eller områder der datasettet har en høy feilrate. Når du ser hvor de fleste unøyaktighetene i modellen kommer fra, kan du begynne å undersøke den underliggende årsaken. Du kan også opprette datakohorter som du kan analysere. Disse datakohortene bidrar til feilsøkingen ved å gjøre det mulig å finne ut hvorfor modellen fungerer godt i én kohort, men gjør feil i en annen.   

![Feilanalyse](../../../../translated_images/no/ea-error-cohort.6886209ea5d438c4.webp)

De visuelle indikatorene på trekartet gjør det enklere å finne problemområdene. Jo mørkere rødfarge en node i treet har, desto høyere er for eksempel feilraten.  

Et varmekart er en annen visualiseringsfunksjon som brukere kan bruke til å undersøke feilraten ved hjelp av én eller to funksjoner og finne årsaker til modellfeil på tvers av hele datasettet eller bestemte kohorter.

![Varmekart for feilanalyse](../../../../translated_images/no/ea-heatmap.8d27185e28cee383.webp)

Bruk feilanalyse når du trenger å:

* Få en grundig forståelse av hvordan modellfeil fordeler seg på tvers av et datasett og flere inndata- og funksjonsdimensjoner.
* Bryte ned de samlede ytelsesmålingene for automatisk å finne feilutsatte kohorter, slik at du kan iverksette målrettede tiltak.

## Modelloversikt

For å evaluere ytelsen til en maskinlæringsmodell må man få en helhetlig forståelse av hvordan den oppfører seg. Dette kan oppnås ved å se på mer enn én måling, for eksempel feilrate, nøyaktighet, gjenkalling, presisjon eller MAE (gjennomsnittlig absolutt feil) for å finne forskjeller mellom ytelsesmålingene. Én ytelsesmåling kan se svært bra ut, mens unøyaktigheter kan avdekkes av en annen måling. I tillegg bidrar sammenligning av målingene på tvers av hele datasettet eller ulike kohorter til å vise hvor modellen fungerer godt eller dårlig. Dette er spesielt viktig for å se på modellens ytelse for sensitive kontra ikke-sensitive funksjoner (for eksempel pasientens etnisitet, kjønn eller alder) og avdekke mulig urettferdighet i modellen. Hvis man for eksempel oppdager at modellen gjør flere feil i en kohort med sensitive funksjoner, kan det avdekke mulig urettferdighet i modellen.

Modelloversikt-komponenten i RAI-dashbordet hjelper ikke bare med å analysere ytelsesmålingene for datarepresentasjonen i en kohort, men gir også brukerne mulighet til å sammenligne modellens atferd på tvers av ulike kohorter.

![Datakohorter – modelloversikt i RAI-dashbordet](../../../../translated_images/no/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Komponentens funksjonsbaserte analysefunksjonalitet gjør det mulig for brukerne å avgrense undergrupper av data innenfor en bestemt funksjon for å identifisere avvik på et detaljert nivå. Dashbordet har for eksempel innebygd funksjonalitet som automatisk genererer kohorter basert på en funksjon brukeren velger (f.eks. *"time_in_hospital < 3"* eller *"time_in_hospital >= 7"*). Dermed kan brukeren isolere en bestemt funksjon fra en større datagruppe for å se om den er en viktig årsak til modellens feilaktige resultater.

![Funksjonskohorter – modelloversikt i RAI-dashbordet](../../../../translated_images/no/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Modelloversikt-komponenten støtter to typer forskjellsmål:

**Forskjell i modellens ytelse**: Disse målene beregner forskjellen (avviket) mellom verdiene for den valgte ytelsesmålingen på tvers av undergrupper av data. Her er noen eksempler:

* Forskjell i nøyaktighet
* Forskjell i feilrate
* Forskjell i presisjon
* Forskjell i gjenkalling
* Forskjell i gjennomsnittlig absolutt feil (MAE)

**Forskjell i seleksjonsrate**: Dette målet viser forskjellen i seleksjonsrate (gunstig prediksjon) mellom undergrupper. Et eksempel er forskjeller i godkjenningsrater for lån. Seleksjonsrate betyr andelen datapunkter i hver klasse som klassifiseres som 1 (i binær klassifisering) eller fordelingen av prediksjonsverdier (i regresjon).

## Dataanalyse

> «Hvis du torturerer dataene lenge nok, vil de tilstå hva som helst» – Ronald Coase

Dette utsagnet høres ekstremt ut, men det stemmer at data kan manipuleres for å støtte enhver konklusjon. Slik manipulering kan noen ganger skje utilsiktet. Som mennesker har vi alle skjevheter, og det er ofte vanskelig å være bevisst på når vi introduserer skjevheter i data. Det er fortsatt en kompleks utfordring å sikre rettferdighet i KI og maskinlæring. 

Data er en stor blindflekk ved tradisjonelle ytelsesmålinger for modeller. Du kan ha høy nøyaktighet, men det gjenspeiler ikke alltid den underliggende skjevheten i dataene som kan finnes i datasettet. Hvis for eksempel 27 % av lederne i et datasett over ansatte er kvinner og 73 % er menn, kan en KI-modell for stillingsannonser som trenes på disse dataene, rette seg hovedsakelig mot menn når den annonserer ledende stillinger. Denne ubalansen i dataene skjevfordelte modellens prediksjoner til fordel for ett kjønn. Dette avdekker et problem med rettferdighet: KI-modellen har en kjønnsskjevhet.  

Dataanalysekomponenten i RAI-dashbordet bidrar til å identifisere områder der datasettet er over- eller underrepresentert. Den hjelper brukerne med å diagnostisere de underliggende årsakene til feil og problemer med rettferdighet som skyldes ubalanse i dataene eller manglende representasjon av en bestemt datagruppe. Brukerne får mulighet til å visualisere datasett basert på predikerte og faktiske resultater, feilgrupper og bestemte funksjoner. Noen ganger kan oppdagelsen av en underrepresentert datagruppe også avdekke at modellen ikke lærer godt, noe som fører til mange unøyaktigheter. En modell med skjevheter i dataene er ikke bare et problem for rettferdigheten, men viser også at modellen ikke er inkluderende eller pålitelig.

![Dataanalysekomponenten i RAI-dashbordet](../../../../translated_images/no/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Bruk dataanalyse når du trenger å:

* Utforske statistikken for datasettet ved å velge ulike filtre for å dele dataene inn i forskjellige dimensjoner (også kalt kohorter).
* Forstå hvordan datasettet fordeler seg på ulike kohorter og funksjonsgrupper.
* Fastslå om funnene dine knyttet til rettferdighet, feilanalyse og årsakssammenhenger (som er utledet fra andre dashbordkomponenter) skyldes fordelingen i datasettet.
* Avgjøre hvor du bør samle inn mer data for å redusere feil som skyldes representasjonsproblemer, støy i etiketter, støy i funksjoner, skjevheter i etiketter og lignende faktorer.

## Modelltolkbarhet

Maskinlæringsmodeller er ofte svarte bokser. Det kan være utfordrende å forstå hvilke viktige datafunksjoner som påvirker modellens prediksjoner. Det er viktig å være åpen om hvorfor en modell gir en bestemt prediksjon. Hvis et KI-system for eksempel predikerer at en pasient med diabetes risikerer å bli innlagt på sykehus igjen innen 30 dager, bør det kunne vise hvilke data som ligger til grunn for prediksjonen. Slike indikatorer gir åpenhet og hjelper klinikere og sykehus med å ta velinformerte beslutninger. I tillegg bidrar muligheten til å forklare hvorfor en modell ga en prediksjon for en bestemt pasient, til ansvarlighet i henhold til helseregelverket. Når du bruker maskinlæringsmodeller på måter som påvirker menneskers liv, er det avgjørende å forstå og forklare hva som påvirker modellens atferd. Forklarbarhet og tolkbarhet for modeller bidrar til å besvare spørsmål i situasjoner som:

* Feilsøking av modeller: Hvorfor gjorde modellen denne feilen? Hvordan kan jeg forbedre modellen?
* Samarbeid mellom mennesker og KI: Hvordan kan jeg forstå og stole på modellens beslutninger?
* Etterlevelse av regelverk: Oppfyller modellen min lovkravene?

Funksjonsbetydningskomponenten i RAI-dashbordet hjelper deg med å feilsøke og få en helhetlig forståelse av hvordan en modell lager prediksjoner. Den er også et nyttig verktøy for fagfolk innen maskinlæring og beslutningstakere når de skal forklare og dokumentere hvilke funksjoner som påvirker modellens atferd, for å sikre etterlevelse av regelverk. Deretter kan brukerne utforske både globale og lokale forklaringer for å validere hvilke funksjoner som påvirker modellens prediksjoner. Globale forklaringer viser de viktigste funksjonene som påvirket modellens samlede prediksjoner. Lokale forklaringer viser hvilke funksjoner som førte til modellens prediksjon i et enkelt tilfelle. Muligheten til å evaluere lokale forklaringer er også nyttig ved feilsøking eller revisjon av et bestemt tilfelle, for å forstå og tolke bedre hvorfor modellen ga en riktig eller feilaktig prediksjon. 

![Funksjonsbetydningskomponenten i RAI-dashbordet](../../../../translated_images/no/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globale forklaringer: Hvilke funksjoner påvirker for eksempel den generelle atferden til en modell som predikerer om pasienter med diabetes blir lagt inn på sykehus igjen?
* Lokale forklaringer: Hvorfor predikerte modellen for eksempel at en pasient med diabetes, som er over 60 år og tidligere har vært innlagt på sykehus, ville eller ikke ville bli innlagt igjen innen 30 dager?

Når du undersøker modellens ytelse på tvers av ulike kohorter som en del av feilsøkingen, viser Funksjonsbetydning hvor stor påvirkning en funksjon har i de ulike kohortene. Dette bidrar til å avdekke avvik ved å sammenligne hvor mye funksjonen påvirker modellens feilaktige prediksjoner. Funksjonsbetydningskomponenten kan vise hvilke verdier i en funksjon som påvirket modellens resultat positivt eller negativt. Hvis modellen for eksempel ga en feilaktig prediksjon, kan du bruke komponenten til å gå i dybden og finne ut hvilke funksjoner eller funksjonsverdier som førte til prediksjonen. Dette detaljnivået er nyttig ikke bare ved feilsøking, men gir også åpenhet og ansvarlighet i forbindelse med revisjoner. Til slutt kan komponenten hjelpe deg med å identifisere problemer med rettferdighet. Hvis en sensitiv funksjon, for eksempel etnisitet eller kjønn, har stor innvirkning på modellens prediksjon, kan det tyde på etnisitets- eller kjønnsskjevhet i modellen.

![Funksjonsbetydning](../../../../translated_images/no/9-features-influence.3ead3d3f68a84029.webp)

Bruk tolkbarhet når du trenger å:

* Vurdere hvor pålitelige prediksjonene fra KI-systemet ditt er, ved å forstå hvilke funksjoner som er viktigst for prediksjonene.
* Gå frem med feilsøkingen av modellen ved først å forstå den og finne ut om den bruker relevante funksjoner eller bare falske korrelasjoner.
* Avdekke mulige kilder til urettferdighet ved å undersøke om modellen baserer prediksjonene på sensitive funksjoner eller funksjoner som er sterkt korrelert med dem.
* Bygge brukernes tillit til modellens beslutninger ved å generere lokale forklaringer som viser hvordan resultatene ble til.
* Gjennomføre en regulatorisk revisjon av et KI-system for å validere modeller og overvåke hvordan modellbeslutninger påvirker mennesker.

## Konklusjon

Alle komponentene i RAI-dashbordet er praktiske verktøy som hjelper deg med å bygge maskinlæringsmodeller som er mindre skadelige og mer pålitelige for samfunnet. De bidrar til å forebygge trusler mot menneskerettighetene, diskriminering eller utestenging av bestemte grupper fra livsmuligheter og risiko for fysisk eller psykisk skade. De bidrar også til å bygge tillit til modellens beslutninger ved å generere lokale forklaringer som viser hvordan resultatene ble til. Noen mulige skadevirkninger kan klassifiseres slik:

- **Fordeling**, hvis for eksempel ett kjønn eller én etnisk gruppe favoriseres fremfor en annen.
- **Tjenestekvalitet**. Hvis modellen trenes for ett bestemt scenario, mens virkeligheten er langt mer kompleks, fører det til en tjeneste som fungerer dårlig.
- **Stereotypisering**. Å knytte en bestemt gruppe til forhåndstildelte egenskaper.
- **Nedvurdering**. Å kritisere og stemple noe eller noen på en urettferdig måte.
- **Over- eller underrepresentasjon**. Tanken er at en bestemt gruppe ikke er representert i et bestemt yrke, og at enhver tjeneste eller funksjon som fortsetter å fremme dette, bidrar til skade.

### Azure RAI-dashbord
 
[Azure RAI-dashbord](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) er bygget på åpen kildekode-verktøy utviklet av ledende akademiske institusjoner og organisasjoner. Microsoft bidrar til at dataforskere og AI-utviklere bedre kan forstå modellatferd og oppdage og begrense uønskede problemer i AI-modeller.

- Finn ut hvordan du bruker de ulike komponentene ved å se på [dokumentasjonen for RAI-dashbordet.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Se noen [eksempelnotatbøker for RAI-dashbordet](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) for feilsøking av flere scenarioer knyttet til ansvarlig AI i Azure Machine Learning. 
  
---
## 🚀 Utfordring 
 
For å hindre at statistiske skjevheter eller skjevheter i data oppstår i utgangspunktet, bør vi: 

- sørge for mangfold i bakgrunn og perspektiver blant dem som arbeider med systemer 
- investere i datasett som gjenspeiler mangfoldet i samfunnet vårt 
- utvikle bedre metoder for å oppdage og korrigere skjevheter når de oppstår 

Tenk på virkelige situasjoner der urettferdighet er tydelig i utviklingen og bruken av modeller. Hva mer bør vi ta hensyn til? 

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/)
## Repetisjon og selvstudium 
 
I denne leksjonen har du lært om noen praktiske verktøy for å integrere ansvarlig AI i maskinlæring.  

Se denne workshopen for å gå dypere inn i temaene: 

- Responsible AI Dashboard: Én samlet løsning for å ta i bruk RAI i praksis, av Besmira Nushi og Mehrnoosh Sameki

[![Responsible AI Dashboard: Én samlet løsning for å ta i bruk RAI i praksis](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klikk på bildet ovenfor for å se en video: Responsible AI Dashboard: Én samlet løsning for å ta i bruk RAI i praksis, av Besmira Nushi og Mehrnoosh Sameki
 
Se følgende materiell for å lære mer om ansvarlig AI og hvordan du kan bygge mer pålitelige modeller: 

- Microsofts verktøy i RAI-dashbordet for feilsøking av ML-modeller: [Ressurser for verktøy innen ansvarlig AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Utforsk verktøysettet for ansvarlig AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsofts ressurssenter for RAI: [Ressurser om ansvarlig AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-forskningsgruppe: [FATE: Rettferdighet, ansvarlighet, åpenhet og etikk innen AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Oppgave

[Utforsk RAI-dashbordet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->