# Nawoord: machine learning in de praktijk


![Samenvatting van machine learning in de praktijk in een sketchnote](../../../../translated_images/nl/ml-realworld.26ee274671615577.webp)
> Sketchnote door [Tomomi Imura](https://www.twitter.com/girlie_mac)

In dit curriculum heb je veel manieren geleerd om gegevens voor te bereiden voor training en machinelearningmodellen te maken. Je hebt een reeks klassieke regressie-, clustering-, classificatie-, natuurlijke taalverwerkings- en tijdreeksmodellen gebouwd. Gefeliciteerd! Nu vraag je je misschien af waar dit allemaal voor dient... wat zijn de toepassingen van deze modellen in de praktijk?

Hoewel AI, waarvoor doorgaans deep learning wordt gebruikt, veel belangstelling heeft gewekt in de industrie, zijn er nog steeds waardevolle toepassingen voor klassieke machinelearningmodellen. Sommige van deze toepassingen gebruik je misschien vandaag al! In deze les ontdek je hoe acht verschillende bedrijfstakken en vakgebieden dit soort modellen gebruiken om hun toepassingen beter presterend, betrouwbaarder, intelligenter en waardevoller voor gebruikers te maken.

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Financiën

De financiële sector biedt veel mogelijkheden voor machine learning. Veel problemen op dit gebied lenen zich ervoor om met ML te worden gemodelleerd en opgelost.

### Creditcardfraudedetectie

We hebben eerder in de cursus kennisgemaakt met [k-means-clustering](../../5-Clustering/2-K-Means/README.md) , maar hoe kan dit worden gebruikt om problemen met creditcardfraude op te lossen?

K-means-clustering komt goed van pas bij een techniek voor creditcardfraudedetectie die **uitschieterdetectie**. heet. Uitschieters, of afwijkingen in waarnemingen van een gegevensverzameling, kunnen ons vertellen of een creditcard normaal wordt gebruikt of dat er iets ongebruikelijks aan de hand is. Zoals in het hieronder gelinkte artikel wordt getoond, kun je creditcardgegevens sorteren met een k-means-clusteringsalgoritme en elke transactie toewijzen aan een cluster op basis van de mate waarin deze een uitschieter lijkt. Vervolgens kun je de risicovolste clusters beoordelen op frauduleuze en legitieme transacties.
[Bron](https://ijariie.com/manuscript/4783)

### Vermogensbeheer

Bij vermogensbeheer beheert een persoon of bedrijf beleggingen namens klanten. Het doel is om vermogen op de lange termijn in stand te houden en te laten groeien. Daarom is het essentieel om beleggingen te kiezen die goed presteren.

Een manier om te beoordelen hoe een bepaalde belegging presteert, is met statistische regressie. [Lineaire regressie](../../2-Regression/1-Tools/README.md) is een waardevol hulpmiddel om te begrijpen hoe een fonds presteert ten opzichte van een bepaalde benchmark. We kunnen ook afleiden of de regressieresultaten statistisch significant zijn en in welke mate ze van invloed zouden zijn op de beleggingen van een klant. Je kunt je analyse zelfs verder uitbreiden met meervoudige regressie, waarbij aanvullende risicofactoren kunnen worden meegenomen. Bekijk het onderstaande artikel over het evalueren van fondsprestaties met behulp van regressie voor een voorbeeld van hoe dit voor een specifiek fonds werkt.
[Bron](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Onderwijs

Ook het onderwijs is een zeer interessant gebied voor de toepassing van ML. Er zijn interessante problemen om aan te pakken, zoals het opsporen van fraude bij toetsen of essays, of het beheersen van vooroordelen, al dan niet onbedoeld, tijdens het nakijken.

### Gedrag van studenten voorspellen

[Coursera](https://www.coursera.org/), een aanbieder van gratis online cursussen, heeft een interessante technische blog waarin allerlei technische beslissingen worden besproken. In deze casestudy tekenden ze een regressielijn om mogelijke verbanden te onderzoeken tussen een lage NPS (Net Promoter Score) -beoordeling en het afronden of voortijdig afbreken van een cursus.
[Bron](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Vooroordelen beperken

[Grammarly](https://grammarly.com), een schrijfassistent die spelling- en grammaticafouten controleert, maakt in zijn producten gebruik van geavanceerde [systemen voor natuurlijke taalverwerking](../../6-NLP/README.md) . Op hun technische blog publiceerden ze een interessante casestudy over hoe ze genderbias in machine learning aanpakten, iets waarover je hebt geleerd in onze [inleidende les over eerlijkheid](../../1-Introduction/3-fairness/README.md).
[Bron](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Detailhandel

De detailhandel kan zeker profiteren van ML, van het creëren van een betere klantreis tot het optimaal aanvullen van de voorraad.

### De klantreis personaliseren

Bij Wayfair, een bedrijf dat woonartikelen zoals meubels verkoopt, is het van essentieel belang om klanten te helpen de juiste producten te vinden die bij hun smaak en behoeften passen. In dit artikel beschrijven ingenieurs van het bedrijf hoe ze ML en NLP gebruiken om "de juiste resultaten voor klanten naar voren te halen". Hun Query Intent Engine is met name ontwikkeld voor entiteitsextractie, het trainen van classificatiemodellen, het extraheren van aspecten en meningen en het labelen van sentiment in klantbeoordelingen. Dit is een klassieke toepassing van NLP in de online detailhandel.
[Bron](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Voorraadbeheer

Innovatieve, flexibele bedrijven zoals [StitchFix](https://stitchfix.com), een abonnementsdienst die kleding naar consumenten verstuurt, zijn sterk afhankelijk van ML voor aanbevelingen en voorraadbeheer. Hun stylingteams werken nauw samen met hun merchandisingteams. Zo vertelt het bedrijf: "Een van onze datawetenschappers experimenteerde met een genetisch algoritme en paste het toe op kleding om te voorspellen welk kledingstuk dat vandaag nog niet bestaat succesvol zou zijn. We legden dat voor aan het merchandisingteam en nu kunnen ze het als hulpmiddel gebruiken."
[Bron](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Gezondheidszorg

De gezondheidszorg kan ML inzetten om onderzoekstaken en logistieke problemen te optimaliseren, zoals heropnames van patiënten voorkomen of de verspreiding van ziekten tegengaan.

### Klinische onderzoeken beheren

Toxiciteit bij klinische onderzoeken is een belangrijk aandachtspunt voor medicijnfabrikanten. Hoeveel toxiciteit is aanvaardbaar? In dit onderzoek leidde de analyse van verschillende methoden voor klinisch onderzoek tot de ontwikkeling van een nieuwe aanpak om de kans op uitkomsten van klinische onderzoeken te voorspellen. In het bijzonder konden ze random forest gebruiken om een [classificatiemodel](../../4-Classification/README.md) te maken dat groepen medicijnen van elkaar kan onderscheiden.
[Bron](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Heropnames in ziekenhuizen beheren

Ziekenhuiszorg is duur, vooral wanneer patiënten opnieuw moeten worden opgenomen. Dit artikel bespreekt een bedrijf dat ML gebruikt om de kans op heropname te voorspellen met behulp van [clusterings](../../5-Clustering/README.md) algoritmen. Met deze clusters kunnen analisten "groepen heropnames ontdekken die mogelijk een gemeenschappelijke oorzaak hebben".
[Bron](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Ziektebeheer

Tijdens de COVID-19-pandemie vergeleken onderzoekers SIR-, lineaire regressie-, logistische functie- en ARIMA-modellen om het aantal gevallen te voorspellen.
[Bron](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecologie en groene technologie

De natuur en ecologie bestaan uit veel kwetsbare systemen waarin de wisselwerking tussen dieren en natuur centraal staat. Het is belangrijk om deze systemen nauwkeurig te kunnen meten en passend te handelen als er iets gebeurt, zoals een bosbrand of een afname van de dierenpopulatie.

### Bosbeheer

Je hebt in eerdere lessen kennisgemaakt met [Reinforcement Learning](../../8-Reinforcement/README.md) . Dit kan erg nuttig zijn om patronen in de natuur te voorspellen. Het kan met name worden gebruikt om ecologische problemen zoals bosbranden en de verspreiding van invasieve soorten te volgen. In Canada gebruikte een groep onderzoekers Reinforcement Learning om modellen voor de dynamiek van bosbranden te bouwen op basis van satellietbeelden. Met behulp van een innovatieve "ruimtelijk verspreidende proces (SSP)" stelden ze zich een bosbrand voor als "de agent in elke cel van het landschap". "De brand kan zich op elk moment vanaf een locatie verspreiden naar het noorden, zuiden, oosten of westen, of zich niet verspreiden."

Deze aanpak draait de gebruikelijke opzet van RL om, omdat de dynamiek van het bijbehorende Markov-beslissingsproces (MDP) een bekende functie is voor de onmiddellijke verspreiding van een bosbrand." Lees via de onderstaande link meer over de klassieke algoritmen die deze groep heeft gebruikt.
[Bron](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Bewegingen van dieren detecteren

Hoewel deep learning een revolutie teweeg heeft gebracht in het visueel volgen van dierbewegingen (kun je zelf een [ijsbeertracker](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) bouwen), heeft klassieke ML nog steeds een plaats bij deze taak.

Sensoren om de bewegingen van boerderijdieren te volgen en IoT maken gebruik van dit soort visuele verwerking, maar ook eenvoudigere ML-technieken zijn nuttig om gegevens voor te bewerken. In dit artikel werden bijvoorbeeld de houdingen van schapen gevolgd en geanalyseerd met verschillende classificatiealgoritmen. Misschien herken je de ROC-curve op pagina 335.
[Bron](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energiebeheer
  
In onze lessen over [tijdreeksvoorspellingen](../../7-TimeSeries/README.md)haalden we slimme parkeermeters aan als voorbeeld van hoe een stad inkomsten kan genereren door vraag en aanbod te begrijpen. Dit artikel bespreekt uitgebreid hoe clustering, regressie en tijdreeksvoorspellingen samen werden ingezet om het toekomstige energieverbruik in Ierland te voorspellen op basis van slimme meters.
[Bron](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Verzekeringen

De verzekeringssector is nog een sector die ML gebruikt om haalbare financiële en actuariële modellen op te stellen en te optimaliseren. 

### Volatiliteitsbeheer

MetLife, een levensverzekeraar, is open over de manier waarop het volatiliteit in zijn financiële modellen analyseert en beperkt. In dit artikel zie je visualisaties van binaire en ordinale classificatie. Je ontdekt er ook visualisaties van voorspellingen.
[Bron](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (gearchiveerde versie)

## 🎨 Kunst, cultuur en literatuur

In de kunst, bijvoorbeeld in de journalistiek, zijn er veel interessante problemen. Het opsporen van nepnieuws is een groot probleem, omdat is aangetoond dat het de mening van mensen kan beïnvloeden en zelfs democratieën ten val kan brengen. Ook musea kunnen profiteren van ML, bijvoorbeeld om verbanden tussen voorwerpen te vinden en middelen te plannen.

### Nepnieuws opsporen

Het opsporen van nepnieuws is in de hedendaagse media een kat-en-muisspel geworden. In dit artikel stellen onderzoekers voor om een systeem te testen dat verschillende ML-technieken combineert die we hebben bestudeerd, en vervolgens het beste model in te zetten: "Dit systeem is gebaseerd op natuurlijke taalverwerking om kenmerken uit de gegevens te extraheren. Vervolgens worden deze kenmerken gebruikt om machinelearningclassificatiemodellen te trainen, zoals Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)en logistische regressie(LR)."
[Bron](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Dit artikel laat zien hoe het combineren van verschillende ML-domeinen interessante resultaten kan opleveren die kunnen helpen voorkomen dat nepnieuws zich verspreidt en echte schade aanricht. In dit geval was de aanleiding de verspreiding van geruchten over COVID-behandelingen, die tot geweld door menigten leidden.

### ML in musea

Musea staan aan de vooravond van een AI-revolutie: door technologische vooruitgang wordt het steeds eenvoudiger om collecties te catalogiseren en te digitaliseren en verbanden tussen voorwerpen te vinden. Projecten zoals [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) helpen de mysteries van ontoegankelijke collecties, zoals de Vaticaanse archieven, te ontrafelen. Maar ook de bedrijfsvoering van musea kan profiteren van ML-modellen.

Zo bouwde het Art Institute of Chicago modellen om te voorspellen waar het publiek belangstelling voor heeft en wanneer bezoekers tentoonstellingen zullen bezoeken. Het doel is om bij elk museumbezoek een persoonlijke en geoptimaliseerde bezoekerservaring te creëren. "In het boekjaar 2017 voorspelde het model het bezoekersaantal en de kaartverkoop met een nauwkeurigheid van 99 procent, zegt Andrew Simnick, senior vicepresident van het Art Institute."
[Bron](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Klantsegmentatie

De meest effectieve marketingstrategieën richten zich op verschillende manieren op klanten, op basis van uiteenlopende indelingen. Clusteranalyse kan helpen klantgroepen te identificeren voor gerichtere marketing. Lees meer in dit [overzicht van clusteranalyse in marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Uitdaging

Identificeer een andere sector die baat heeft bij enkele technieken uit dit curriculum en ontdek hoe die sector ML gebruikt.

## [Quiz na afloop van de les](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Herhalen en zelfstudie

Het datawetenschapsteam van Wayfair heeft verschillende interessante video's over het gebruik van ML binnen het bedrijf. Het is de moeite waard om [eens te kijken](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Opdracht

[Een speurtocht naar ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->