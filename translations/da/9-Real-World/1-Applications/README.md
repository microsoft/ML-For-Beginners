# Efterskrift: Maskinlæring i den virkelige verden


![Sammenfatning af maskinlæring i den virkelige verden i en sketchnote](../../../../translated_images/da/ml-realworld.26ee274671615577.webp)
> Sketchnote af [Tomomi Imura](https://www.twitter.com/girlie_mac)

I dette pensum har du lært mange måder at forberede data til træning og skabe maskinlæringsmodeller på. Du har bygget en række klassiske modeller til regression, klyngedannelse, klassifikation, naturlig sprogbehandling og tidsserier. Tillykke! Nu spekulerer du måske på, hvad det hele skal bruges til ... Hvilke anvendelser har disse modeller i den virkelige verden?

Selvom AI, som typisk udnytter deep learning, har vakt stor interesse i branchen, findes der stadig værdifulde anvendelser af klassiske maskinlæringsmodeller. Du bruger måske allerede nogle af dem i dag! I denne lektion undersøger du, hvordan otte forskellige brancher og fagområder bruger disse typer modeller til at gøre deres applikationer mere effektive, pålidelige og intelligente samt mere værdifulde for brugerne.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finans

Finanssektoren byder på mange muligheder for maskinlæring. Mange problemstillinger på dette område egner sig til at blive modelleret og løst ved hjælp af ML.

### Registrering af kreditkortsvindel

Tidligere på kurset lærte vi om [k-means-klyngedannelse](../../5-Clustering/2-K-Means/README.md) men hvordan kan det bruges til at løse problemer med kreditkortsvindel?

K-means-klyngedannelse er nyttig i en metode til registrering af kreditkortsvindel, der kaldes **registrering af afvigelser**. Afvigelser eller variationer i observationerne i et datasæt kan fortælle os, om et kreditkort bruges på normal vis, eller om der er noget usædvanligt på færde. Som vist i artiklen, der er linket til nedenfor, kan du sortere kreditkortdata ved hjælp af en k-means-klyngedannelsesalgoritme og tildele hver transaktion til en klynge ud fra, hvor meget den ser ud til at afvige. Derefter kan du undersøge de mest risikable klynger for at skelne mellem svigagtige og legitime transaktioner.
[Reference](https://ijariie.com/manuscript/4783)

### Formueforvaltning

Inden for formueforvaltning håndterer en person eller virksomhed investeringer på vegne af sine kunder. Opgaven er at bevare og øge formuen på lang sigt, så det er vigtigt at vælge investeringer, der klarer sig godt.

En måde at vurdere, hvordan en bestemt investering klarer sig på, er ved hjælp af statistisk regression. [Lineær regression](../../2-Regression/1-Tools/README.md) er et værdifuldt værktøj til at forstå, hvordan en fond klarer sig i forhold til et benchmark. Vi kan også udlede, om regressionsresultaterne er statistisk signifikante, eller hvor stor indflydelse de ville have på en kundes investeringer. Du kan endda udvide analysen yderligere med multipel regression, hvor der kan tages højde for flere risikofaktorer. Se artiklen nedenfor om evaluering af en fonds resultater ved hjælp af regression for at få et eksempel på, hvordan dette fungerer for en bestemt fond.
[Reference](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Uddannelse

Uddannelsessektoren er også et meget interessant område, hvor ML kan anvendes. Der er spændende problemer at tage fat på, såsom at opdage snyd ved prøver eller i opgaver og at håndtere bevidst eller ubevidst skævhed i bedømmelsesprocessen.

### Forudsigelse af studerendes adfærd

[Coursera](https://www.coursera.org/), en udbyder af åbne onlinekurser, har en fremragende teknologiblog, hvor de beskriver mange tekniske beslutninger. I dette casestudie tegnede de en regressionslinje for at undersøge, om der var en korrelation mellem en lav NPS (Net Promoter Score) -vurdering og fastholdelse eller frafald på kurset.
[Reference](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Begrænsning af skævhed

[Grammarly](https://grammarly.com), en skriveassistent, der kontrollerer stave- og grammatikfejl, bruger avancerede [systemer til naturlig sprogbehandling](../../6-NLP/README.md) i sine produkter. De offentliggjorde et interessant casestudie på deres teknologiblog om, hvordan de håndterede kønsmæssig skævhed i maskinlæring, som du lærte om i vores [introduktionslektion om retfærdighed](../../1-Introduction/3-fairness/README.md).
[Reference](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Detailhandel

Detailhandlen kan bestemt drage fordel af ML, lige fra at skabe en bedre kundeoplevelse til at optimere lagerbeholdningen.

### Personalisering af kundeoplevelsen

Hos Wayfair, en virksomhed, der sælger boligudstyr som møbler, er det altafgørende at hjælpe kunderne med at finde de rette produkter, der passer til deres smag og behov. I denne artikel beskriver virksomhedens ingeniører, hvordan de bruger ML og NLP til at "vise kunderne de rette resultater". Deres Query Intent Engine er især udviklet til at bruge entitetsudtræk, træning af klassifikatorer, udtræk af egenskaber og meninger samt sentimentmærkning af kundeanmeldelser. Dette er et klassisk eksempel på, hvordan NLP fungerer inden for onlinehandel.
[Reference](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Lagerstyring

Innovative og smidige virksomheder som [StitchFix](https://stitchfix.com), en abonnementstjeneste, der sender tøj til forbrugerne, er stærkt afhængige af ML til anbefalinger og lagerstyring. Deres stylister arbejder faktisk sammen med deres merchandisingteams: "En af vores dataforskere eksperimenterede med en genetisk algoritme og anvendte den på beklædning for at forudsige, hvilket tøjstykke der ville blive en succes, selvom det endnu ikke findes. Vi præsenterede det for merchandisingteamet, og nu kan de bruge det som et værktøj."
[Reference](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Sundhedsvæsen

Sundhedssektoren kan udnytte ML til at optimere forskningsopgaver og også logistiske problemer, såsom genindlæggelse af patienter eller forebyggelse af sygdomsspredning.

### Håndtering af kliniske forsøg

Toksicitet i kliniske forsøg er en stor bekymring for lægemiddelproducenter. Hvor meget toksicitet kan accepteres? I dette studie førte analyse af forskellige metoder til kliniske forsøg til udviklingen af en ny tilgang til at forudsige sandsynligheden for udfaldet af kliniske forsøg. Mere specifikt kunne de bruge random forest til at skabe en [klassifikator](../../4-Classification/README.md) der kan skelne mellem grupper af lægemidler.
[Reference](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Håndtering af genindlæggelser på hospitaler

Hospitalsbehandling er dyr, især når patienter bliver genindlagt. Denne artikel beskriver en virksomhed, der bruger ML til at forudsige risikoen for genindlæggelse ved hjælp af [klyngedannelses](../../5-Clustering/README.md) algoritmer. Disse klynger hjælper analytikere med at "opdage grupper af genindlæggelser, der kan have en fælles årsag".
[Reference](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Sygdomshåndtering

Under COVID-19-pandemien sammenlignede forskere SIR-, lineære regressions-, logistiske funktions- og ARIMA-modeller for at forudsige smittetilfælde.
[Reference](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Økologi og grøn teknologi

Naturen og økologien består af mange følsomme systemer, hvor samspillet mellem dyr og natur er i fokus. Det er vigtigt at kunne måle disse systemer nøjagtigt og handle hensigtsmæssigt, hvis der sker noget, såsom en skovbrand eller et fald i dyrebestanden.

### Skovforvaltning

Du har lært om [forstærkningslæring](../../8-Reinforcement/README.md) i tidligere lektioner. Det kan være meget nyttigt, når man forsøger at forudsige mønstre i naturen. Det kan især bruges til at følge økologiske problemer som skovbrande og spredning af invasive arter. I Canada brugte en gruppe forskere forstærkningslæring til at opbygge modeller af skovbrandes dynamik ud fra satellitbilleder. Med en innovativ "rumligt udbredende proces (SSP)" forestillede de sig en skovbrand som "agenten i en hvilken som helst celle i landskabet". "De handlinger, branden kan foretage fra et sted på et givet tidspunkt, omfatter at sprede sig mod nord, syd, øst eller vest eller ikke at sprede sig.

Denne tilgang vender den sædvanlige opsætning af RL på hovedet, eftersom dynamikken i den tilsvarende Markov-beslutningsproces (MDP) er en kendt funktion for brandens umiddelbare spredning." Læs mere om de klassiske algoritmer, som denne gruppe brugte, via linket nedenfor.
[Reference](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Registrering af dyrs bevægelser

Selvom deep learning har revolutioneret den visuelle sporing af dyrs bevægelser (kan du bygge din egen [isbjørnesporing](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) her), har klassisk ML stadig sin plads i denne opgave.

Sensorer til sporing af husdyrs bevægelser og IoT anvender denne type visuel behandling, men mere grundlæggende ML-teknikker er nyttige til forbehandling af data. I denne artikel blev fårenes kropsstillinger for eksempel overvåget og analyseret ved hjælp af forskellige klassifikationsalgoritmer. Du kan måske genkende ROC-kurven på side 335.
[Reference](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energistyring
  
I vores lektioner om [tidsserieprognoser](../../7-TimeSeries/README.md)introducerede vi idéen om intelligente parkeringsmålere, der kan skabe indtægter for en by ved at forstå udbud og efterspørgsel. Denne artikel beskriver i detaljer, hvordan klyngedannelse, regression og tidsserieprognoser blev kombineret for at hjælpe med at forudsige det fremtidige energiforbrug i Irland ud fra data fra intelligente målere.
[Reference](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Forsikring

Forsikringssektoren er endnu en sektor, der bruger ML til at opbygge og optimere bæredygtige finansielle og aktuarmæssige modeller. 

### Volatilitetsstyring

Livsforsikringsselskabet MetLife er åben om, hvordan de analyserer og afbøder volatilitet i deres finansielle modeller. I denne artikel vil du se visualiseringer af binær og ordinal klassifikation. Du vil også finde visualiseringer af prognoser.
[Reference](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arkiveret kopi)

## 🎨 Kunst, kultur og litteratur

Inden for kunst, for eksempel journalistik, findes der mange interessante problemstillinger. Det er et stort problem at opdage falske nyheder, da det har vist sig, at de påvirker folks holdninger og endda kan vælte demokratier. Museer kan også drage fordel af ML til alt fra at finde forbindelser mellem artefakter til ressourceplanlægning.

### Registrering af falske nyheder

Det er blevet en katten-efter-musen-leg at opdage falske nyheder i dagens medier. I denne artikel foreslår forskerne, at man afprøver et system, der kombinerer flere af de ML-teknikker, vi har studeret, og implementerer den bedste model: "Dette system bygger på naturlig sprogbehandling til at udtrække egenskaber fra dataene, og disse egenskaber bruges derefter til at træne maskinlæringsklassifikatorer såsom Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)og logistisk regression(LR)."
[Reference](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Denne artikel viser, hvordan kombinationen af forskellige ML-områder kan give interessante resultater, der kan være med til at forhindre falske nyheder i at sprede sig og forårsage reel skade. I dette tilfælde var baggrunden spredningen af rygter om COVID-behandlinger, som førte til voldelige optøjer.

### ML på museer

Museer står på tærsklen til en AI-revolution, hvor katalogisering og digitalisering af samlinger samt identifikation af forbindelser mellem artefakter bliver lettere i takt med den teknologiske udvikling. Projekter som [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) hjælper med at afdække mysterierne i utilgængelige samlinger såsom Vatikanarkivet. Men museernes forretningsmæssige side kan også drage fordel af ML-modeller.

Art Institute of Chicago udviklede for eksempel modeller til at forudsige, hvad publikum interesserer sig for, og hvornår de vil besøge udstillinger. Målet er at skabe individuelle og optimerede besøgsoplevelser, hver gang en bruger besøger museet. "I regnskabsåret 2017 forudsagde modellen besøgstal og entréindtægter med en nøjagtighed på 99 procent, siger Andrew Simnick, senior vicepræsident ved Art Institute."
[Reference](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Markedsføring

### Kundesegmentering

De mest effektive markedsføringsstrategier retter sig mod kunder på forskellige måder ud fra forskellige grupperinger. Klyngeanalyse kan hjælpe med at identificere kundegrupper, så markedsføringen kan målrettes bedre. Læs mere i denne [oversigt over klyngeanalyse i markedsføring](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Udfordring

Find en anden sektor, der drager fordel af nogle af de teknikker, du har lært i dette pensum, og undersøg, hvordan den bruger ML.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Gennemgang og selvstudium

Wayfairs data science-team har flere interessante videoer om, hvordan de bruger ML i virksomheden. Det er værd at [tage et kig](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Opgave

[En ML-skattejagt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->