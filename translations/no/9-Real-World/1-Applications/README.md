# Etterskrift: Maskinlæring i den virkelige verden


![Oppsummering av maskinlæring i den virkelige verden i et skissenotat](../../../../translated_images/no/ml-realworld.26ee274671615577.webp)
> Skissenotat av [Tomomi Imura](https://www.twitter.com/girlie_mac)

I dette læreplanopplegget har du lært mange måter å klargjøre data for trening og lage maskinlæringsmodeller på. Du har bygget en rekke klassiske modeller for regresjon, klynging, klassifisering, naturlig språkbehandling og tidsserier. Gratulerer! Nå lurer du kanskje på hva alt dette skal brukes til ... hvilke bruksområder har disse modellene i den virkelige verden?

Selv om KI, som vanligvis benytter dyp læring, har fått mye oppmerksomhet i næringslivet, finnes det fortsatt verdifulle bruksområder for klassiske maskinlæringsmodeller. Du bruker kanskje allerede noen av disse løsningene i dag! I denne leksjonen skal du utforske hvordan åtte ulike bransjer og fagområder bruker slike modeller for å gjøre løsningene sine mer effektive, pålitelige, intelligente og nyttige for brukerne.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finans

Finanssektoren byr på mange muligheter for maskinlæring. Mange problemer på dette området egner seg for modellering og løsning ved hjelp av ML.

### Oppdaging av kredittkortsvindel

Vi lærte om [k-means-klynging](../../5-Clustering/2-K-Means/README.md) tidligere i kurset, men hvordan kan det brukes til å løse problemer knyttet til kredittkortsvindel?

k-means-klynging er nyttig i en teknikk for å oppdage kredittkortsvindel som kalles **avviksdeteksjon**. Avvik, eller observasjoner som skiller seg fra resten av et datasett, kan fortelle oss om et kredittkort brukes på vanlig måte eller om noe uvanlig foregår. Som vist i artikkelen nedenfor kan du sortere kredittkortdata ved hjelp av en k-means-klyngingsalgoritme og tilordne hver transaksjon til en klynge ut fra hvor mye den skiller seg ut. Deretter kan du undersøke klyngene med høyest risiko for å skille mellom svindeltransaksjoner og legitime transaksjoner.
[Referanse](https://ijariie.com/manuscript/4783)

### Formuesforvaltning

Innen formuesforvaltning håndterer en person eller et selskap investeringer på vegne av kundene sine. Jobben deres er å bevare og øke formuen på lang sikt, så det er viktig å velge investeringer som gir gode resultater.

En måte å vurdere resultatene til en bestemt investering på er å bruke statistisk regresjon. [Lineær regresjon](../../2-Regression/1-Tools/README.md) er et nyttig verktøy for å forstå hvordan et fond gjør det sammenlignet med en referanseindeks. Vi kan også fastslå om regresjonsresultatene er statistisk signifikante, eller hvor mye de vil påvirke en kundes investeringer. Du kan utvide analysen ytterligere med multippel regresjon, der flere risikofaktorer kan tas med i beregningen. Se artikkelen nedenfor om evaluering av fondsresultater ved hjelp av regresjon for å se et eksempel på hvordan dette kan gjøres for et bestemt fond.
[Referanse](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Utdanning

Utdanningssektoren er også et svært interessant område der ML kan brukes. Her finnes det spennende utfordringer å løse, for eksempel å oppdage juks på prøver eller i oppgaver, eller å håndtere bevisst eller ubevisst skjevhet i vurderingsprosessen.

### Forutsi studentatferd

[Coursera](https://www.coursera.org/), en nettbasert leverandør av åpne kurs, har en flott teknologiblogg der de diskuterer mange tekniske valg. I denne casestudien tegnet de en regresjonslinje for å undersøke om det var noen sammenheng mellom en lav NPS (Net Promoter Score) og hvorvidt studentene fullførte kurset eller falt fra.
[Referanse](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Redusere skjevhet

[Grammarly](https://grammarly.com), en skriveassistent som sjekker stave- og grammatikkfeil, bruker avanserte [systemer for naturlig språkbehandling](../../6-NLP/README.md) i produktene sine. De publiserte en interessant casestudie på teknologibloggen sin om hvordan de håndterte kjønnsskjevhet i maskinlæring, som du lærte om i vår [innledende leksjon om rettferdighet](../../1-Introduction/3-fairness/README.md).
[Referanse](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Detaljhandel

Detaljhandelen kan absolutt dra nytte av ML, fra å skape en bedre kundeopplevelse til å optimalisere lagerbeholdningen.

### Tilpasse kundeopplevelsen

Hos Wayfair, et selskap som selger varer til hjemmet, som møbler, er det helt avgjørende å hjelpe kundene med å finne de riktige produktene ut fra smak og behov. I denne artikkelen beskriver selskapets ingeniører hvordan de bruker ML og NLP for å «vise kundene de riktige resultatene». Query Intent Engine er særlig utviklet for å bruke entitetsuttrekk, trening av klassifikatorer, uttrekk av egenskaper og meninger samt sentimentmerking av kundeanmeldelser. Dette er et klassisk eksempel på hvordan NLP brukes i netthandel.
[Referanse](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Lagerstyring

Nyskapende og smidige selskaper som [StitchFix](https://stitchfix.com), en tjeneste som sender klesesker til forbrukere, er svært avhengige av ML for anbefalinger og lagerstyring. Stylingteamene deres samarbeider faktisk med vareteamene: «En av dataforskerne våre eksperimenterte med en genetisk algoritme og brukte den på klær for å forutsi hva slags plagg som ville bli en suksess, selv om det ikke finnes ennå. Vi presenterte dette for vareteamet, og nå kan de bruke det som et verktøy.»
[Referanse](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Helsevesen

Helsesektoren kan bruke ML til å optimalisere forskningsoppgaver og løse logistiske problemer, for eksempel å redusere antall pasienter som legges inn på nytt eller hindre spredning av sykdommer.

### Håndtering av kliniske studier

Giftighet i kliniske studier er en stor bekymring for legemiddelprodusenter. Hvor høy giftighet kan aksepteres? I denne studien førte analyser av ulike metoder for kliniske studier til utviklingen av en ny tilnærming for å forutsi sannsynligheten for ulike utfall av kliniske studier. Konkret kunne de bruke random forest til å lage en [klassifikator](../../4-Classification/README.md) som kan skille mellom grupper av legemidler.
[Referanse](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Håndtering av reinnleggelser på sykehus

Sykehusbehandling er kostbar, særlig når pasienter må legges inn på nytt. Denne artikkelen handler om et selskap som bruker ML til å forutsi sannsynligheten for reinnleggelse ved hjelp av [klyngings](../../5-Clustering/README.md) algoritmer. Disse klyngene hjelper analytikere med å «oppdage grupper av reinnleggelser som kan ha en felles årsak».
[Referanse](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Sykdomshåndtering

Under COVID-19-pandemien sammenlignet forskere SIR-, lineær regresjons-, logistisk funksjons- og ARIMA-modeller for å anslå antall smittetilfeller.
[Referanse](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Økologi og grønn teknologi

Naturen og økologien består av mange sårbare systemer der samspillet mellom dyr og natur står i sentrum. Det er viktig å kunne måle disse systemene nøyaktig og handle riktig hvis noe skjer, for eksempel en skogbrann eller en nedgang i dyrebestanden.

### Skogforvaltning

Du lærte om [forsterkende læring](../../8-Reinforcement/README.md) i tidligere leksjoner. Det kan være svært nyttig når man prøver å forutsi mønstre i naturen. Det kan særlig brukes til å følge økologiske problemer som skogbranner og spredning av fremmede arter. I Canada brukte en forskergruppe forsterkende læring til å lage modeller av skogbranners dynamikk basert på satellittbilder. Ved hjelp av en nyskapende «romlig spredningsprosess (SSP)» så de på en skogbrann som «agenten i en hvilken som helst celle i landskapet». «Handlingene brannen kan utføre fra et sted på et gitt tidspunkt, omfatter å spre seg nordover, sørover, østover eller vestover, eller å ikke spre seg.

Denne tilnærmingen snur den vanlige RL-oppsettingen på hodet, siden dynamikken i den tilhørende Markov-beslutningsprosessen (MDP) er en kjent funksjon for umiddelbar spredning av skogbrann.» Les mer om de klassiske algoritmene denne gruppen brukte, via lenken nedenfor.
[Referanse](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Bevegelsessporing av dyr

Selv om dyp læring har revolusjonert visuell sporing av dyrs bevegelser (kan du lage din egen [isbjørnsporer](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) her), har klassisk ML fortsatt en plass i denne oppgaven.

Sensorer for sporing av husdyrbevegelser og IoT bruker denne typen visuell prosessering, men enklere ML-teknikker er nyttige for forhåndsbehandling av data. I denne artikkelen ble for eksempel sauers kroppsstillinger overvåket og analysert ved hjelp av ulike klassifikatoralgoritmer. Kanskje kjenner du igjen ROC-kurven på side 335.
[Referanse](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energistyring
  
I leksjonene våre om [tidsserieprognoser](../../7-TimeSeries/README.md)brukte vi konseptet med smarte parkeringsmålere for å skape inntekter for en by ved å forstå tilbud og etterspørsel. Denne artikkelen beskriver i detalj hvordan klynging, regresjon og tidsserieprognoser ble kombinert for å forutsi framtidig energibruk i Irland basert på smartmåling.
[Referanse](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Forsikring

Forsikringssektoren er en annen sektor som bruker ML til å utarbeide og optimalisere levedyktige finansielle og aktuarmessige modeller. 

### Volatilitetsstyring

MetLife, en livsforsikringsleverandør, er åpen om hvordan de analyserer og begrenser volatilitet i de finansielle modellene sine. I denne artikkelen finner du visualiseringer av binær og ordinal klassifisering. Du vil også finne visualiseringer av prognoser.
[Referanse](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arkivert kopi)

## 🎨 Kunst, kultur og litteratur

Innen kunst, for eksempel journalistikk, finnes det mange interessante problemstillinger. Oppdaging av falske nyheter er et stort problem, siden det har vist seg å påvirke folks meninger og til og med velte demokratier. Museer kan også dra nytte av ML til alt fra å finne forbindelser mellom gjenstander til ressursplanlegging.

### Oppdaging av falske nyheter

Å oppdage falske nyheter har blitt en katt-og-mus-lek i dagens medier. I denne artikkelen foreslår forskerne å teste et system som kombinerer flere av ML-teknikkene vi har studert, og ta i bruk den beste modellen: «Dette systemet bygger på naturlig språkbehandling for å trekke ut egenskaper fra dataene. Disse egenskapene brukes deretter til å trene maskinlæringsklassifikatorer som Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)og Logistic Regression(LR)."
[Referanse](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Denne artikkelen viser hvordan en kombinasjon av ulike ML-områder kan gi interessante resultater som kan bidra til å hindre spredning av falske nyheter og reell skade. I dette tilfellet var bakgrunnen spredningen av rykter om COVID-behandlinger, som førte til mobbevold.

### ML på museer

Museene står på terskelen til en KI-revolusjon der katalogisering og digitalisering av samlinger og oppdaging av forbindelser mellom gjenstander blir enklere etter hvert som teknologien utvikler seg. Prosjekter som [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) bidrar til å avdekke mysteriene i utilgjengelige samlinger som Vatikanarkivet. Men museenes forretningsvirksomhet kan også dra nytte av ML-modeller.

For eksempel utviklet Art Institute of Chicago modeller for å forutsi hva publikum er interessert i, og når de vil besøke utstillinger. Målet er å skape individuelle og optimaliserte besøksopplevelser hver gang brukeren besøker museet. «I regnskapsåret 2017 forutsa modellen besøkstall og inngangsbillettsalg med en nøyaktighet på 1 prosent, sier Andrew Simnick, senior visepresident ved Art Institute.»
[Referanse](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Markedsføring

### Kundesegmentering

De mest effektive markedsføringsstrategiene retter seg mot kunder på ulike måter, basert på forskjellige grupperinger. Klyngeanalyse kan bidra til å identifisere kundegrupper for mer målrettet markedsføring. Les mer i denne [oversikten over klyngeanalyse i markedsføring](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Utfordring

Finn en annen sektor som drar nytte av noen av teknikkene du har lært i dette læreplanopplegget, og undersøk hvordan den bruker ML.

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Repetisjon og selvstudium

Datavitenskapsteamet hos Wayfair har flere interessante videoer om hvordan de bruker ML i selskapet. Det er verdt å [ta en titt](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Oppgave

[En ML-skattejakt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->