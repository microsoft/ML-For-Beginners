# Udvikling af maskinlæringsløsninger med ansvarlig AI
 
![Oversigt over ansvarlig AI inden for maskinlæring i en sketchnote](../../../../translated_images/da/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote af [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduktion

I dette pensum vil du begynde at opdage, hvordan maskinlæring påvirker – og kan påvirke – vores hverdag. Allerede nu indgår systemer og modeller i daglige beslutningsopgaver som sundhedsdiagnoser, godkendelse af lån og afsløring af svindel. Derfor er det vigtigt, at disse modeller fungerer godt og leverer pålidelige resultater. Ligesom enhver anden softwareapplikation kan AI-systemer skuffe eller give uønskede resultater. Derfor er det afgørende at kunne forstå og forklare en AI-models adfærd. 

Forestil dig, hvad der kan ske, hvis de data, du bruger til at udvikle disse modeller, mangler bestemte demografiske grupper, f.eks. efter race, køn, politisk overbevisning eller religion, eller hvis sådanne grupper er uforholdsmæssigt stærkt repræsenteret. Hvad hvis modellens output fortolkes, så det favoriserer nogle demografiske grupper? Hvilke konsekvenser har det for applikationen? Og hvad sker der, når modellen giver et negativt resultat, som skader mennesker? Hvem er ansvarlig for AI-systemernes adfærd? Det er nogle af de spørgsmål, vi vil undersøge i dette pensum. 

I denne lektion vil du: 

- Blive mere bevidst om, hvor vigtigt det er med retfærdighed i maskinlæring, og om skader relateret til manglende retfærdighed.
- Blive fortrolig med at undersøge afvigere og usædvanlige scenarier for at sikre pålidelighed og sikkerhed
- Forstå behovet for at styrke alle ved at designe inkluderende systemer
- Undersøge, hvor afgørende det er at beskytte data og menneskers privatliv og sikkerhed
- Se, hvor vigtigt det er at anvende en gennemsigtig tilgang, der gør det muligt at forklare AI-modellers adfærd
- Være opmærksom på, at ansvarlighed er afgørende for at opbygge tillid til AI-systemer

## Forudsætning

Som forudsætning skal du gennemføre læringsforløbet "Principper for ansvarlig AI" og se videoen nedenfor om emnet:

Få mere at vide om ansvarlig AI ved at følge dette [læringsforløb](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsofts tilgang til ansvarlig AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klik på billedet ovenfor for at se en video: Microsofts tilgang til ansvarlig AI

## Retfærdighed

AI-systemer bør behandle alle retfærdigt og undgå at påvirke lignende grupper af mennesker på forskellige måder. Når AI-systemer f.eks. giver vejledning om medicinsk behandling, låneansøgninger eller ansættelse, bør de give de samme anbefalinger til alle med lignende symptomer, økonomiske forhold eller faglige kvalifikationer. Vi mennesker bærer alle på nedarvede fordomme, som påvirker vores beslutninger og handlinger. Disse fordomme kan komme til udtryk i de data, vi bruger til at træne AI-systemer. Sådanne skævheder kan nogle gange opstå utilsigtet. Det er ofte svært bevidst at opdage, hvornår man indfører skævheder i data. 

**“Uretfærdighed”** omfatter negative påvirkninger eller "skader" for en gruppe mennesker, f.eks. grupper defineret ud fra race, køn, alder eller handicap. De vigtigste skader relateret til manglende retfærdighed kan inddeles i følgende kategorier: 

- **Fordeling**, hvis f.eks. ét køn eller én etnicitet favoriseres frem for en anden.
- **Servicekvalitet**. Hvis du træner modellen på data fra ét bestemt scenarie, mens virkeligheden er langt mere kompleks, får du en service, der fungerer dårligt. Et eksempel er en håndsæbedispenser, der tilsyneladende ikke kunne registrere personer med mørk hud. [Reference](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Nedgørelse**. At kritisere og sætte mærkater på noget eller nogen på en uretfærdig måde. For eksempel blev en billedmærkningsteknologi berygtet for fejlagtigt at mærke billeder af personer med mørk hud som gorillaer.
- **Over- eller underrepræsentation**. Tanken er, at en bestemt gruppe ikke ses i et bestemt erhverv, og at enhver tjeneste eller funktion, der bliver ved med at fremme dette, bidrager til skade.
- **Stereotypisering**. At forbinde en bestemt gruppe med på forhånd fastlagte egenskaber. Et eksempel er et oversættelsessystem mellem engelsk og tyrkisk, som kan oversætte upræcist på grund af ord med kønsstereotype associationer.

![oversættelse til tyrkisk](../../../../translated_images/da/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> oversættelse til tyrkisk

![oversættelse tilbage til engelsk](../../../../translated_images/da/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> oversættelse tilbage til engelsk

Når vi designer og tester AI-systemer, skal vi sikre, at AI er retfærdig og ikke er programmeret til at træffe forudindtagede eller diskriminerende beslutninger, som mennesker heller ikke må træffe. At sikre retfærdighed inden for AI og maskinlæring er fortsat en kompleks socioteknisk udfordring. 

### Pålidelighed og sikkerhed

For at opbygge tillid skal AI-systemer være pålidelige, sikre og konsistente under både normale og uventede forhold. Det er vigtigt at vide, hvordan AI-systemer vil opføre sig i forskellige situationer, især i tilfælde, der afviger fra det normale. Når man udvikler AI-løsninger, skal man lægge stor vægt på, hvordan man håndterer de mange forskellige omstændigheder, som løsningerne kan støde på. En selvkørende bil skal f.eks. prioritere menneskers sikkerhed højest. Derfor skal den AI, der styrer bilen, tage højde for alle de mulige scenarier, bilen kan møde, f.eks. kørsel om natten, tordenvejr eller snestorme, børn, der løber ud på vejen, kæledyr, vejarbejde osv. Hvor godt et AI-system pålideligt og sikkert kan håndtere en lang række forhold, afspejler, hvor godt dataforskeren eller AI-udvikleren har forudset dem under design eller test af systemet.  

> [🎥 Klik her for at se en video: Pålidelighed og sikkerhed inden for AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inklusion

AI-systemer bør designes, så de inddrager og styrker alle. Når dataforskere og AI-udviklere designer og implementerer AI-systemer, identificerer og håndterer de potentielle barrierer i systemet, der utilsigtet kan udelukke mennesker. Der er f.eks. 1 milliard mennesker med handicap på verdensplan. Takket være fremskridt inden for AI kan de lettere få adgang til en bred vifte af information og muligheder i deres dagligdag. Ved at fjerne barriererne skaber man muligheder for at udvikle innovative AI-produkter med bedre oplevelser, der gavner alle. 

> [🎥 Klik her for at se en video: Inklusion inden for AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Sikkerhed og privatliv 

AI-systemer bør være sikre og respektere folks privatliv. Folk har mindre tillid til systemer, der bringer deres privatliv, oplysninger eller liv i fare. Når vi træner maskinlæringsmodeller, bruger vi data til at opnå de bedst mulige resultater. I den forbindelse skal man tage højde for dataenes oprindelse og integritet. Er dataene f.eks. indsendt af brugere eller offentligt tilgængelige? Når man arbejder med dataene, er det desuden afgørende at udvikle AI-systemer, der kan beskytte fortrolige oplysninger og modstå angreb. I takt med at AI bliver mere udbredt, bliver det stadig vigtigere og mere komplekst at beskytte privatlivet og sikre vigtige personlige oplysninger og virksomhedsoplysninger. Beskyttelse af privatliv og datasikkerhed kræver særlig opmærksomhed inden for AI, fordi adgang til data er afgørende for, at AI-systemer kan komme med præcise og velinformerede forudsigelser og beslutninger om mennesker. 

> [🎥 Klik her for at se en video: Sikkerhed inden for AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Som branche har vi gjort store fremskridt inden for privatliv og sikkerhed, i høj grad drevet af regler som GDPR (Den generelle forordning om databeskyttelse). 
- Men med AI-systemer må vi anerkende spændingen mellem behovet for flere personoplysninger for at gøre systemerne mere personlige og effektive – og privatlivets fred. 
- Ligesom da forbundne computere med internetadgang blev introduceret, ser vi også en kraftig stigning i antallet af sikkerhedsproblemer relateret til AI. 
- Samtidig har vi set, at AI bliver brugt til at forbedre sikkerheden. De fleste moderne antivirusprogrammer bruger eksempelvis i dag AI-baserede heuristikker. 
- Vi skal sikre, at vores datavidenskabelige processer fungerer harmonisk sammen med den nyeste praksis inden for privatliv og sikkerhed. 


### Gennemsigtighed
AI-systemer bør være forståelige. En afgørende del af gennemsigtighed er at forklare AI-systemers og deres komponenters adfærd. For at øge forståelsen af AI-systemer skal interessenter forstå, hvordan og hvorfor systemerne fungerer, så de kan identificere potentielle problemer med ydeevnen, sikkerheds- og privatlivsproblemer, skævheder, ekskluderende praksis eller utilsigtede resultater. Vi mener også, at de, der bruger AI-systemer, bør være ærlige og åbne om, hvornår, hvorfor og hvordan de vælger at anvende dem, samt om begrænsningerne ved de systemer, de bruger. Hvis en bank f.eks. bruger et AI-system til at understøtte beslutninger om forbrugslån, er det vigtigt at undersøge resultaterne og forstå, hvilke data der påvirker systemets anbefalinger. Regeringer er begyndt at regulere AI på tværs af brancher, så dataforskere og organisationer skal forklare, om et AI-system opfylder de lovgivningsmæssige krav, især når resultatet er uønsket. 

> [🎥 Klik her for at se en video: Gennemsigtighed inden for AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- AI-systemer er så komplekse, at det er svært at forstå, hvordan de fungerer, og at fortolke resultaterne. 
- Denne manglende forståelse påvirker, hvordan systemerne administreres, operationaliseres og dokumenteres. 
- Endnu vigtigere påvirker denne manglende forståelse de beslutninger, der træffes på baggrund af systemernes resultater. 

### Ansvarlighed 
 
De personer, der designer og implementerer AI-systemer, skal stå til ansvar for, hvordan deres systemer fungerer. Ansvarlighed er særlig vigtig ved følsomme teknologier som ansigtsgenkendelse. På det seneste har efterspørgslen efter ansigtsgenkendelsesteknologi været stigende, især fra retshåndhævende myndigheder, der ser teknologiens potentiale i forbindelse med eksempelvis eftersøgning af forsvundne børn. Regeringer kan dog potentielt bruge disse teknologier til at bringe borgernes grundlæggende frihedsrettigheder i fare, f.eks. ved at muliggøre konstant overvågning af bestemte personer. Derfor skal dataforskere og organisationer tage ansvar for, hvordan deres AI-system påvirker enkeltpersoner og samfundet.

[![Førende AI-forsker advarer om masseovervågning ved hjælp af ansigtsgenkendelse](../../../../translated_images/da/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klik på billedet ovenfor for at se en video: Advarsler om masseovervågning ved hjælp af ansigtsgenkendelse 

I sidste ende er et af de største spørgsmål for vores generation – den første generation, der bringer AI ind i samfundet – hvordan vi sikrer, at computere fortsat står til ansvar over for mennesker, og at de mennesker, der designer computere, står til ansvar over for alle andre.

## Konsekvensvurdering 

Før man træner en maskinlæringsmodel, er det vigtigt at foretage en konsekvensvurdering for at forstå AI-systemets formål, den tilsigtede brug, hvor det skal implementeres, og hvem der skal interagere med systemet. Dette er nyttigt for bedømmer(e) eller testere, der evaluerer systemet, så de ved, hvilke faktorer de skal tage højde for, når de identificerer potentielle risici og forventede konsekvenser.

Følgende områder bør fokuseres på ved en konsekvensvurdering:

* **Negativ påvirkning af enkeltpersoner**.  Det er afgørende at være opmærksom på eventuelle begrænsninger eller krav, brugsscenarier, der ikke understøttes, eller kendte begrænsninger, som hæmmer systemets ydeevne, for at sikre, at systemet ikke bruges på en måde, der kan skade enkeltpersoner.
* **Datakrav**.  Når man forstår, hvordan og hvor systemet bruger data, kan de personer, der gennemgår det, undersøge eventuelle datakrav, man skal være opmærksom på (f.eks. GDPR- eller HIPAA-regler for data). Derudover skal man undersøge, om datakilden eller datamængden er tilstrækkelig til træning.
* **Oversigt over konsekvenser**.  Lav en liste over potentielle skader, der kan opstå ved brug af systemet. Gennem hele ML-livscyklussen skal man undersøge, om de identificerede problemer afhjælpes eller håndteres.
* **Relevante mål** for hvert af de seks grundlæggende principper. Vurder, om målene for hvert princip er opfyldt, og om der er mangler.


## Fejlfinding med ansvarlig AI  

Ligesom ved fejlfinding i en softwareapplikation er fejlfinding i et AI-system en nødvendig proces til at identificere og løse problemer i systemet. Mange faktorer kan medføre, at en model ikke fungerer som forventet eller på en ansvarlig måde. De fleste traditionelle målinger af modellens ydeevne er kvantitative sammenfatninger af dens resultater, og de er ikke tilstrækkelige til at analysere, hvordan en model overtræder principperne for ansvarlig AI. Desuden er en maskinlæringsmodel en sort boks, hvilket gør det svært at forstå, hvad der ligger bag dens resultater, eller at forklare, hvorfor den begår en fejl. Senere i dette kursus lærer vi, hvordan man bruger dashboardet Responsible AI til at hjælpe med fejlfinding i AI-systemer. Dashboardet giver dataforskere og AI-udviklere et omfattende værktøj til at udføre følgende:

* **Fejlanalyse**.  Identificere modellens fejldistribution, som kan påvirke systemets retfærdighed eller pålidelighed.
* **Modeloversigt**. Opdage, hvor der er forskelle i modellens ydeevne på tværs af datagrupper.
* **Dataanalyse**.  Forstå datafordelingen og identificere eventuelle skævheder i dataene, der kan føre til problemer med retfærdighed, inklusion og pålidelighed.
* **Fortolkning af modellen**. Forstå, hvad der påvirker eller indvirker på modellens forudsigelser. Det hjælper med at forklare modellens adfærd, hvilket er vigtigt for gennemsigtighed og ansvarlighed.


## 🚀 Udfordring 
 
For at forhindre, at der opstår skader, bør vi: 

- sikre, at de mennesker, der arbejder med systemer, har forskellige baggrunde og perspektiver 
- investere i datasæt, der afspejler mangfoldigheden i vores samfund 
- udvikle bedre metoder gennem hele maskinlæringens livscyklus til at opdage og rette op på uansvarlig AI, når det forekommer 

Tænk på virkelige scenarier, hvor en models manglende troværdighed er tydelig under modeludvikling og brug. Hvad bør vi ellers tage højde for? 

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Gennemgang og selvstudium 
 
I denne lektion har du lært nogle grundlæggende begreber om retfærdighed og uretfærdighed inden for maskinlæring.  
 
Se denne workshop for at gå mere i dybden med emnerne: 

- På vej mod ansvarlig AI: Fra principper til praksis af Besmira Nushi, Mehrnoosh Sameki og Amit Sharma

[![Responsible AI Toolbox: en open source-ramme til udvikling af ansvarlig AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klik på billedet ovenfor for at se en video: RAI Toolbox: en open source-ramme til udvikling af ansvarlig AI af Besmira Nushi, Mehrnoosh Sameki og Amit Sharma

Læs også: 

- Microsofts ressourcecenter for ansvarlig AI: [Ressourcer til ansvarlig AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-forskningsgruppe: [FATE: Retfærdighed, ansvarlighed, gennemsigtighed og etik i AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [GitHub-repository for Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Læs om Azure Machine Learnings værktøjer til at sikre retfærdighed:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Opgave

[Udforsk RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->