# Bygging av løsninger for maskinlæring med ansvarlig KI
 
![Sammendrag av ansvarlig KI i maskinlæring som sketchnote](../../../../translated_images/no/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduksjon

I dette læreopplegget skal du begynne å utforske hvordan maskinlæring påvirker – og kan påvirke – hverdagen vår. Allerede nå brukes systemer og modeller i daglige beslutningsprosesser, for eksempel ved medisinske diagnoser, lånegodkjenninger og avdekking av svindel. Derfor er det viktig at disse modellene fungerer godt og gir pålitelige resultater. Akkurat som alle andre programvareapplikasjoner kan KI-systemer ikke innfri forventningene eller gi uønskede resultater. Derfor er det viktig å kunne forstå og forklare hvordan en KI-modell oppfører seg. 

Tenk deg hva som kan skje hvis dataene du bruker til å bygge disse modellene, mangler bestemte demografiske grupper, for eksempel basert på etnisitet, kjønn, politisk ståsted eller religion, eller hvis slike grupper er uforholdsmessig godt representert. Hva skjer hvis modellens resultat tolkes slik at det favoriserer en demografisk gruppe? Hvilke konsekvenser får det for applikasjonen? Og hva skjer når modellen gir et negativt resultat som skader mennesker? Hvem har ansvaret for hvordan KI-systemene oppfører seg? Dette er noen av spørsmålene vi skal utforske i dette læreopplegget. 

I denne leksjonen skal du: 

- Bli mer bevisst på hvor viktig rettferdighet i maskinlæring er, og på skader knyttet til manglende rettferdighet.
- Bli kjent med hvordan man undersøker avvik og uvanlige scenarioer for å sikre pålitelighet og trygghet
- Forstå behovet for å styrke alle ved å utforme inkluderende systemer
- Utforske hvor viktig det er å beskytte personvernet og sikkerheten til data og mennesker
- Se hvor viktig det er med en gjennomsiktig tilnærming for å forklare hvordan KI-modeller oppfører seg
- Være bevisst på at ansvarlighet er avgjørende for å bygge tillit til KI-systemer

## Forkunnskaper

Som forkunnskap kan du ta læringsløpet «Responsible AI Principles» og se videoen nedenfor om emnet:

Finn ut mer om ansvarlig KI ved å følge dette [læringsløpet](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsofts tilnærming til ansvarlig KI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klikk på bildet ovenfor for å se en video: Microsofts tilnærming til ansvarlig KI

## Rettferdighet

KI-systemer bør behandle alle rettferdig og unngå å påvirke tilsvarende grupper av mennesker på ulike måter. Når KI-systemer for eksempel gir veiledning om medisinsk behandling, lånesøknader eller ansettelser, bør de gi de samme anbefalingene til alle med tilsvarende symptomer, økonomiske forhold eller yrkeskvalifikasjoner. Vi mennesker bærer alle med oss fordommer vi har arvet, som påvirker beslutningene og handlingene våre. Disse skjevhetene kan komme til uttrykk i dataene vi bruker til å lære opp KI-systemer. Slik skjevhet kan noen ganger oppstå utilsiktet. Det er ofte vanskelig å være bevisst på når man introduserer skjevheter i dataene. 

**“Urettferdighet”** omfatter negative konsekvenser, eller «skader», for en gruppe mennesker, for eksempel grupper definert ut fra etnisitet, kjønn, alder eller funksjonsnedsettelse. De viktigste skadene knyttet til rettferdighet kan klassifiseres slik: 

- **Fordeling**, hvis for eksempel ett kjønn eller én etnisk gruppe favoriseres framfor en annen.
- **Tjenestekvalitet**. Hvis du lærer opp modellen med data fra ett bestemt scenario, mens virkeligheten er mye mer kompleks, kan resultatet bli en tjeneste som fungerer dårlig. For eksempel en håndsåpedispenser som tilsynelatende ikke klarte å registrere personer med mørk hud. [Referanse](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Nedvurdering**. Å kritisere og stemple noe eller noen urettferdig. For eksempel ble en teknologi for bildemerking beryktet for å feilaktig merke bilder av personer med mørk hud som gorillaer.
- **Over- eller underrepresentasjon**. Tanken er at en bestemt gruppe ikke forbindes med et bestemt yrke, og at tjenester eller funksjoner som fortsetter å fremme dette, bidrar til skade.
- **Stereotypisering**. Å knytte en bestemt gruppe til forhåndsbestemte egenskaper. For eksempel kan et system for oversettelse mellom engelsk og tyrkisk være unøyaktig på grunn av ord med stereotype kjønnsassosiasjoner.

![oversettelse til tyrkisk](../../../../translated_images/no/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> oversettelse til tyrkisk

![oversettelse tilbake til engelsk](../../../../translated_images/no/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> oversettelse tilbake til engelsk

Når vi utformer og tester KI-systemer, må vi sørge for at KI er rettferdig og ikke er programmert til å ta skjeve eller diskriminerende beslutninger, noe mennesker også er forhindret fra å gjøre. Å sikre rettferdighet i KI og maskinlæring er fortsatt en kompleks sosioteknisk utfordring. 

### Pålitelighet og sikkerhet

For å bygge tillit må KI-systemer være pålitelige, trygge og konsekvente under både normale og uventede forhold. Det er viktig å vite hvordan KI-systemer vil oppføre seg i ulike situasjoner, særlig når de møter avvik. Når vi bygger KI-løsninger, må vi legge stor vekt på hvordan de skal håndtere et bredt spekter av omstendigheter. En selvkjørende bil må for eksempel sette menneskers sikkerhet øverst. KI-en som styrer bilen, må derfor ta hensyn til alle mulige situasjoner den kan møte, for eksempel natt, tordenvær eller snøstorm, barn som løper ut i veien, kjæledyr, veiarbeid osv. Hvor godt et KI-system pålitelig og trygt håndterer et bredt spekter av forhold, gjenspeiler hvor godt dataforskeren eller KI-utvikleren forutså slike forhold under utformingen eller testingen av systemet.  

> [🎥 Klikk her for å se en video: Pålitelighet og sikkerhet i KI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkludering

KI-systemer bør utformes slik at alle kan delta og få økt innflytelse. Når dataforskere og KI-utviklere utformer og implementerer KI-systemer, identifiserer og håndterer de mulige hindringer i systemet som utilsiktet kan føre til at mennesker utestenges. Det finnes for eksempel én milliard mennesker med funksjonsnedsettelser verden over. Takket være utviklingen innen KI får de lettere tilgang til et bredt spekter av informasjon og muligheter i hverdagen. Når vi fjerner hindringene, skaper vi muligheter for innovasjon og utvikling av KI-produkter som gir bedre opplevelser for alle. 

> [🎥 Klikk her for å se en video: Inkludering i KI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sikkerhet og personvern 

KI-systemer bør være trygge og respektere personvernet. Folk har mindre tillit til systemer som setter personvernet, informasjonen eller livene deres i fare. Når vi trener maskinlæringsmodeller, bruker vi data for å oppnå best mulig resultater. Da må vi ta hensyn til hvor dataene kommer fra, og om de er intakte. Ble dataene for eksempel sendt inn av en bruker, eller var de offentlig tilgjengelige? Når vi arbeider med dataene, er det dessuten avgjørende å utvikle KI-systemer som kan beskytte konfidensiell informasjon og motstå angrep. Etter hvert som KI blir mer utbredt, blir det stadig viktigere og mer komplisert å beskytte personvernet og sikre viktig personlig informasjon og bedriftsinformasjon. Personvern og datasikkerhet krever særlig oppmerksomhet i forbindelse med KI, fordi tilgang til data er avgjørende for at KI-systemer skal kunne lage nøyaktige og velinformerte forutsigelser og beslutninger om mennesker. 

> [🎥 Klikk her for å se en video: Sikkerhet i KI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Som bransje har vi gjort store fremskritt innen personvern og sikkerhet, særlig drevet fram av regelverk som GDPR (personvernforordningen). 
- Med KI-systemer må vi likevel erkjenne spenningen mellom behovet for mer personopplysninger for å gjøre systemene mer personlige og effektive – og personvernet. 
- På samme måte som da internett gjorde tilkoblede datamaskiner vanlige, ser vi også en kraftig økning i antall sikkerhetsproblemer knyttet til KI. 
- Samtidig har vi sett at KI brukes til å forbedre sikkerheten. De fleste moderne virusskannere baserer seg for eksempel nå på KI-heuristikk. 
- Vi må sørge for at datavitenskapsprosessene våre harmonerer med den nyeste praksisen innen personvern og sikkerhet. 


### Åpenhet
KI-systemer bør være forståelige. En viktig del av åpenhet er å forklare hvordan KI-systemer og komponentene deres oppfører seg. For at KI-systemer skal bli lettere å forstå, må interessentene forstå hvordan og hvorfor de fungerer, slik at de kan oppdage mulige ytelsesproblemer, sikkerhets- og personvernutfordringer, skjevheter, praksiser som fører til utestenging eller utilsiktede resultater. Vi mener også at de som bruker KI-systemer, bør være ærlige og åpne om når, hvorfor og hvordan de velger å ta dem i bruk, samt om begrensningene ved systemene de bruker. Hvis en bank for eksempel bruker et KI-system til å støtte beslutninger om forbrukslån, er det viktig å undersøke resultatene og forstå hvilke data som påvirker systemets anbefalinger. Myndigheter begynner å regulere KI på tvers av bransjer, så dataforskere og organisasjoner må kunne forklare om et KI-system oppfyller regulatoriske krav, særlig når resultatet er uønsket. 

> [🎥 Klikk her for å se en video: Åpenhet i KI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- KI-systemer er så komplekse at det er vanskelig å forstå hvordan de fungerer og tolke resultatene. 
- Denne mangelen på forståelse påvirker hvordan systemene administreres, settes i drift og dokumenteres. 
- Enda viktigere er det at denne mangelen på forståelse påvirker beslutningene som tas på grunnlag av resultatene systemene produserer. 

### Ansvarlighet 
 
De som utformer og tar i bruk KI-systemer, må stå til ansvar for hvordan systemene fungerer. Ansvarlighet er særlig viktig for teknologier med sensitive bruksområder, som ansiktsgjenkjenning. I det siste har etterspørselen etter ansiktsgjenkjenningsteknologi økt, særlig fra politimyndigheter som ser potensialet i bruksområder som å finne savnede barn. Disse teknologiene kan imidlertid også brukes av myndigheter til å sette innbyggernes grunnleggende friheter i fare, for eksempel ved å muliggjøre kontinuerlig overvåking av bestemte personer. Dataforskere og organisasjoner må derfor ta ansvar for hvordan KI-systemene deres påvirker enkeltpersoner og samfunnet.

[![Ledende KI-forsker advarer om masseovervåking med ansiktsgjenkjenning](../../../../translated_images/no/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klikk på bildet ovenfor for å se en video: Advarsler om masseovervåking med ansiktsgjenkjenning 

Et av de viktigste spørsmålene for vår generasjon – den første generasjonen som bringer KI inn i samfunnet – er hvordan vi kan sørge for at datamaskiner fortsatt står til ansvar overfor mennesker, og at menneskene som utformer datamaskinene, står til ansvar overfor alle andre.

## Konsekvensvurdering 

Før en maskinlæringsmodell trenes, er det viktig å gjennomføre en konsekvensvurdering for å forstå formålet med KI-systemet, hva det er ment å brukes til, hvor det skal tas i bruk, og hvem som skal samhandle med systemet. Dette er nyttig for faggransk(ere) eller testere som vurderer systemet, slik at de vet hvilke faktorer de bør ta hensyn til når de identifiserer mulige risikoer og forventede konsekvenser.

Følgende områder bør vektlegges når man gjennomfører en konsekvensvurdering:

* **Negativ påvirkning på enkeltpersoner**.  Det er avgjørende å være klar over eventuelle begrensninger eller krav, bruk som ikke støttes, eller kjente begrensninger som hindrer systemets ytelse, slik at systemet ikke brukes på en måte som kan skade enkeltpersoner.
* **Datakrav**.  Når faggranskere forstår hvordan og hvor systemet bruker data, kan de undersøke eventuelle datakrav de bør være oppmerksomme på (f.eks. GDPR- eller HIPAA-regelverk for data). I tillegg bør de undersøke om kilden eller datamengden er tilstrekkelig for opplæring.
* **Sammendrag av konsekvenser**.  Lag en liste over mulige skader som kan oppstå ved bruk av systemet. Gjennom hele livssyklusen for maskinlæring bør dere undersøke om de identifiserte problemene blir begrenset eller håndtert.
* **Relevante mål** for hvert av de seks grunnprinsippene. Vurder om målene for hvert prinsipp er nådd, og om det finnes mangler.


## Feilsøking med ansvarlig KI  

Akkurat som ved feilsøking i en programvareapplikasjon er feilsøking i et KI-system en nødvendig prosess for å identifisere og løse problemer i systemet. Mange faktorer kan føre til at en modell ikke presterer som forventet eller ikke opptrer ansvarlig. De fleste tradisjonelle måltall for modellens ytelse er kvantitative sammenstillinger av modellens resultater, og de er ikke tilstrekkelige for å analysere hvordan en modell bryter med prinsippene for ansvarlig KI. Dessuten er en maskinlæringsmodell en svart boks, noe som gjør det vanskelig å forstå hva som ligger bak resultatene, eller å forklare hvorfor den gjør feil. Senere i dette kurset lærer vi hvordan vi kan bruke instrumentbordet for ansvarlig KI til å feilsøke KI-systemer. Instrumentbordet gir dataforskere og KI-utviklere et helhetlig verktøy for å utføre:

* **Feilanalyse**.  For å identifisere hvordan feilene i modellen fordeler seg, noe som kan påvirke systemets rettferdighet eller pålitelighet.
* **Modelloversikt**. For å finne ut hvor det er forskjeller i modellens ytelse på tvers av datakohorter.
* **Dataanalyse**.  For å forstå datafordelingen og identifisere mulige skjevheter i dataene som kan føre til problemer med rettferdighet, inkludering og pålitelighet.
* **Modelltolkning**. For å forstå hva som påvirker modellens forutsigelser. Dette gjør det lettere å forklare hvordan modellen oppfører seg, noe som er viktig for åpenhet og ansvarlighet.


## 🚀 Utfordring 
 
For å hindre at skade oppstår i utgangspunktet, bør vi: 

- sørge for at menneskene som arbeider med systemene, har ulik bakgrunn og ulike perspektiver 
- investere i datasett som gjenspeiler mangfoldet i samfunnet vårt 
- utvikle bedre metoder gjennom hele livssyklusen for maskinlæring for å oppdage og korrigere uansvarlig KI når det oppstår 

Tenk på virkelige scenarioer der en modell viser seg å være lite pålitelig under modellbygging og bruk. Hva annet bør vi ta hensyn til? 

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Repetisjon og selvstudium 
 
I denne leksjonen har du lært noen grunnleggende begreper om rettferdighet og urettferdighet i maskinlæring.  
 
Se denne workshopen for å fordype deg i temaene: 

- På vei mot ansvarlig KI: Fra prinsipper til praksis av Besmira Nushi, Mehrnoosh Sameki og Amit Sharma

[![RAI Toolbox: Et rammeverk med åpen kildekode for å bygge ansvarlig KI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klikk på bildet ovenfor for å se en video: RAI Toolbox: Et rammeverk med åpen kildekode for å bygge ansvarlig KI, av Besmira Nushi, Mehrnoosh Sameki og Amit Sharma

Les også: 

- Microsofts ressurssenter for ansvarlig KI: [Ressurser for ansvarlig KI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts forskningsgruppe for FATE: [FATE: Rettferdighet, ansvarlighet, åpenhet og etikk innen KI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [RAI Toolbox-repositoriet på GitHub](https://github.com/microsoft/responsible-ai-toolbox)

Les om verktøyene i Azure Machine Learning for å sikre rettferdighet:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Oppgave

[Utforsk RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->