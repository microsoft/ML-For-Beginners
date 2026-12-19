# Oplossingen voor machine learning bouwen met verantwoorde AI
 
![Samenvatting van verantwoorde AI in machine learning in een sketchnote](../../../../translated_images/nl/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote door [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Inleiding

In dit curriculum ontdek je hoe machine learning ons dagelijks leven beïnvloedt en kan beïnvloeden. Zelfs nu zijn systemen en modellen betrokken bij dagelijkse besluitvorming, zoals diagnoses in de gezondheidszorg, goedkeuring van leningen of fraudedetectie. Daarom is het belangrijk dat deze modellen goed werken en betrouwbare resultaten opleveren. Net als elke softwaretoepassing kunnen AI-systemen niet aan de verwachtingen voldoen of een ongewenst resultaat opleveren. Daarom is het essentieel dat we het gedrag van een AI-model kunnen begrijpen en uitleggen. 

Stel je voor wat er kan gebeuren als de gegevens waarmee je deze modellen bouwt bepaalde demografische groepen, zoals groepen op basis van ras, gender, politieke opvattingen of religie, niet bevatten of juist onevenredig sterk vertegenwoordigen. En wat als de uitvoer van het model zo wordt geïnterpreteerd dat die bepaalde demografische groepen bevoordeelt? Wat zijn de gevolgen voor de toepassing? En wat gebeurt er als het model een ongunstig resultaat oplevert dat mensen schaadt? Wie is verantwoordelijk voor het gedrag van AI-systemen? Dit zijn enkele vragen die we in dit curriculum onderzoeken. 

In deze les ga je: 

- je bewust worden van het belang van eerlijkheid in machine learning en van schade die met oneerlijkheid verband houdt.
- kennismaken met het onderzoeken van uitschieters en ongebruikelijke scenario's om betrouwbaarheid en veiligheid te waarborgen
- inzicht krijgen in de noodzaak om iedereen mogelijkheden te bieden door inclusieve systemen te ontwerpen
- onderzoeken hoe belangrijk het is om de privacy en beveiliging van gegevens en mensen te beschermen
- zien hoe belangrijk een aanpak met een glazen doos is om het gedrag van AI-modellen uit te leggen
- beseffen hoe essentieel verantwoordelijkheid is voor het opbouwen van vertrouwen in AI-systemen

## Vereiste voorkennis

Volg als voorbereiding het leerpad "Responsible AI Principles" en bekijk de onderstaande video over dit onderwerp:

Lees meer over verantwoorde AI door dit [leerpad te volgen](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![De aanpak van Microsoft voor verantwoorde AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klik op de afbeelding hierboven voor een video: De aanpak van Microsoft voor verantwoorde AI

## Eerlijkheid

AI-systemen moeten iedereen eerlijk behandelen en voorkomen dat vergelijkbare groepen mensen op verschillende manieren worden beïnvloed. Wanneer AI-systemen bijvoorbeeld advies geven over medische behandelingen, leningaanvragen of werkgelegenheid, moeten ze dezelfde aanbevelingen doen aan iedereen met vergelijkbare symptomen, financiële omstandigheden of beroepskwalificaties. Ieder van ons draagt aangeleerde vooroordelen met zich mee die onze beslissingen en handelingen beïnvloeden. Deze vooroordelen kunnen zichtbaar zijn in de gegevens die we gebruiken om AI-systemen te trainen. Dit soort manipulatie kan soms onbedoeld plaatsvinden. Vaak is het moeilijk om bewust te herkennen wanneer je vooroordelen in gegevens introduceert. 

**“Oneerlijkheid”** heeft negatieve gevolgen, oftewel "schade", voor een groep mensen, bijvoorbeeld mensen die worden ingedeeld op basis van ras, gender, leeftijd of een beperking. De belangrijkste vormen van schade die verband houden met eerlijkheid kunnen als volgt worden ingedeeld: 

- **Toewijzing**, als bijvoorbeeld het ene gender of de ene etniciteit wordt bevoordeeld boven het andere.
- **Kwaliteit van dienstverlening**. Als je de gegevens traint voor één specifieke situatie terwijl de werkelijkheid veel complexer is, leidt dat tot een slecht presterende dienst. Een handzeepdispenser leek bijvoorbeeld mensen met een donkere huid niet te kunnen detecteren. [Referentie](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Kleineereren**. Iets of iemand onterecht bekritiseren en bestempelen. Zo bestempelde technologie voor het labelen van afbeeldingen berucht genoeg afbeeldingen van mensen met een donkere huid ten onrechte als afbeeldingen van gorilla's.
- **Over- of ondervertegenwoordiging**. Het gaat erom dat een bepaalde groep niet in een bepaald beroep voorkomt; elke dienst of functie die dat blijft bevorderen, draagt bij aan schade.
- **Stereotypering**. Een bepaalde groep associëren met vooraf vastgestelde kenmerken. Een vertaalsysteem tussen Engels en Turks kan bijvoorbeeld onnauwkeurig zijn door woorden die stereotypische associaties met gender hebben.

![vertaling naar het Turks](../../../../translated_images/nl/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> vertaling naar het Turks

![vertaling terug naar het Engels](../../../../translated_images/nl/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> vertaling terug naar het Engels

Bij het ontwerpen en testen van AI-systemen moeten we ervoor zorgen dat AI eerlijk is en niet is geprogrammeerd om bevooroordeelde of discriminerende beslissingen te nemen, iets wat mensen ook niet mogen doen. Eerlijkheid in AI en machine learning waarborgen blijft een complexe sociotechnische uitdaging. 

### Betrouwbaarheid en veiligheid

Om vertrouwen op te bouwen, moeten AI-systemen betrouwbaar, veilig en consistent zijn onder normale én onverwachte omstandigheden. Het is belangrijk te weten hoe AI-systemen zich in uiteenlopende situaties gedragen, vooral bij uitschieters. Bij het bouwen van AI-oplossingen moet er veel aandacht zijn voor het omgaan met een breed scala aan omstandigheden waarmee die oplossingen te maken kunnen krijgen. Zo moet een zelfrijdende auto de veiligheid van mensen vooropstellen. De AI die de auto aanstuurt, moet daarom rekening houden met alle mogelijke scenario's die de auto kan tegenkomen, zoals nachtelijke omstandigheden, onweersbuien of sneeuwstormen, kinderen die de straat oprennen, huisdieren, wegwerkzaamheden enzovoort. Hoe goed een AI-systeem betrouwbaar en veilig met een breed scala aan omstandigheden kan omgaan, weerspiegelt in hoeverre de datawetenschapper of AI-ontwikkelaar daar tijdens het ontwerpen of testen van het systeem rekening mee heeft gehouden.  

> [🎥 Klik hier voor een video: Betrouwbaarheid en veiligheid in AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusiviteit

AI-systemen moeten zo worden ontworpen dat iedereen eraan kan deelnemen en er baat bij kan hebben. Bij het ontwerpen en implementeren van AI-systemen brengen datawetenschappers en AI-ontwikkelaars mogelijke barrières in het systeem in kaart en pakken ze die aan, zodat mensen niet onbedoeld worden buitengesloten. Wereldwijd leven er bijvoorbeeld 1 miljard mensen met een beperking. Dankzij de vooruitgang in AI kunnen zij in hun dagelijks leven gemakkelijker toegang krijgen tot een breed scala aan informatie en mogelijkheden. Door barrières aan te pakken, ontstaan kansen om AI-producten te innoveren en te ontwikkelen die betere ervaringen bieden en iedereen ten goede komen. 

> [🎥 Klik hier voor een video: Inclusiviteit in AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Beveiliging en privacy 

AI-systemen moeten veilig zijn en de privacy van mensen respecteren. Mensen hebben minder vertrouwen in systemen die hun privacy, gegevens of leven in gevaar brengen. Bij het trainen van machinelearningmodellen vertrouwen we op gegevens om de beste resultaten te behalen. Daarbij moeten we rekening houden met de herkomst en integriteit van die gegevens. Zijn de gegevens bijvoorbeeld door gebruikers aangeleverd of openbaar beschikbaar? Vervolgens is het bij het werken met de gegevens cruciaal om AI-systemen te ontwikkelen die vertrouwelijke informatie beschermen en bestand zijn tegen aanvallen. Nu AI steeds vaker wordt toegepast, wordt het beschermen van privacy en het beveiligen van belangrijke persoonlijke en zakelijke informatie steeds belangrijker en complexer. Privacy- en gegevensbeveiliging verdienen bij AI extra aandacht, omdat toegang tot gegevens essentieel is om AI-systemen nauwkeurige en goed onderbouwde voorspellingen en beslissingen over mensen te laten doen. 

> [🎥 Klik hier voor een video: Beveiliging in AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Als sector hebben we aanzienlijke vooruitgang geboekt op het gebied van privacy en beveiliging, grotendeels dankzij regelgeving zoals de AVG (Algemene verordening gegevensbescherming). 
- Toch moeten we bij AI-systemen de spanning erkennen tussen enerzijds de behoefte aan meer persoonlijke gegevens om systemen persoonlijker en effectiever te maken en anderzijds privacy. 
- Net als bij de opkomst van computers die met internet verbonden zijn, zien we ook een sterke toename van beveiligingsproblemen rond AI. 
- Tegelijkertijd zien we dat AI wordt ingezet om de beveiliging te verbeteren. Zo worden de meeste moderne antivirusscanners tegenwoordig aangestuurd door AI-heuristieken. 
- We moeten ervoor zorgen dat onze data science-processen naadloos aansluiten op de nieuwste privacy- en beveiligingspraktijken. 


### Transparantie
AI-systemen moeten begrijpelijk zijn. Een cruciaal onderdeel van transparantie is het uitleggen van het gedrag van AI-systemen en hun onderdelen. Om AI-systemen beter te begrijpen, moeten belanghebbenden begrijpen hoe en waarom ze werken, zodat ze mogelijke problemen met de prestaties, zorgen over veiligheid en privacy, vooroordelen, uitsluitingspraktijken of onbedoelde resultaten kunnen herkennen. We vinden ook dat gebruikers van AI-systemen eerlijk en open moeten zijn over wanneer, waarom en hoe ze ervoor kiezen deze in te zetten, en over de beperkingen van de systemen die ze gebruiken. Als een bank bijvoorbeeld een AI-systeem gebruikt ter ondersteuning van beslissingen over consumentenkrediet, is het belangrijk de resultaten te onderzoeken en te begrijpen welke gegevens de aanbevelingen van het systeem beïnvloeden. Overheden beginnen AI in verschillende sectoren te reguleren. Daarom moeten datawetenschappers en organisaties uitleggen of een AI-systeem aan de wettelijke vereisten voldoet, vooral wanneer er een ongewenst resultaat is. 

> [🎥 Klik hier voor een video: Transparantie in AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Omdat AI-systemen zo complex zijn, is het moeilijk te begrijpen hoe ze werken en de resultaten te interpreteren. 
- Dit gebrek aan inzicht beïnvloedt de manier waarop deze systemen worden beheerd, operationeel worden ingezet en gedocumenteerd. 
- Belangrijker nog: dit gebrek aan inzicht beïnvloedt de beslissingen die worden genomen op basis van de resultaten van deze systemen. 

### Verantwoordingsplicht 
 
De mensen die AI-systemen ontwerpen en implementeren, moeten verantwoording afleggen over de werking van hun systemen. Die verantwoordingsplicht is vooral cruciaal bij gevoelige technologieën zoals gezichtsherkenning. De vraag naar gezichtsherkenningstechnologie is de laatste tijd toegenomen, vooral bij rechtshandhavingsinstanties die mogelijkheden zien voor toepassingen zoals het opsporen van vermiste kinderen. Deze technologieën kunnen echter door een overheid worden misbruikt om de fundamentele vrijheden van burgers in gevaar te brengen, bijvoorbeeld door voortdurende bewaking van specifieke personen mogelijk te maken. Datawetenschappers en organisaties moeten daarom verantwoordelijkheid nemen voor de invloed van hun AI-systemen op individuen en de samenleving.

[![Vooraanstaand AI-onderzoeker waarschuwt voor massasurveillance met gezichtsherkenning](../../../../translated_images/nl/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klik op de afbeelding hierboven voor een video: Waarschuwingen voor massasurveillance met gezichtsherkenning 

Een van de belangrijkste vragen voor onze generatie, de eerste die AI in de samenleving introduceert, is uiteindelijk hoe we ervoor zorgen dat computers verantwoording blijven afleggen aan mensen en dat de mensen die computers ontwerpen verantwoording blijven afleggen aan alle anderen.

## Impactbeoordeling 

Voordat je een machinelearningmodel traint, is het belangrijk een impactbeoordeling uit te voeren om het doel van het AI-systeem te begrijpen: waarvoor het bedoeld is, waar het wordt ingezet en wie ermee te maken krijgt. Dit helpt beoordelaar(s) of testers die het systeem evalueren om te bepalen met welke factoren ze rekening moeten houden bij het vaststellen van mogelijke risico's en verwachte gevolgen.

Bij een impactbeoordeling ligt de aandacht op de volgende gebieden:

* **Nadelige gevolgen voor individuen**.  Het is essentieel om op de hoogte te zijn van beperkingen en vereisten, niet-ondersteunde toepassingen en bekende beperkingen die de prestaties van het systeem belemmeren, zodat het systeem niet wordt gebruikt op een manier die individuen kan schaden.
* **Gegevensvereisten**.  Door te begrijpen hoe en waar het systeem gegevens gebruikt, kunnen beoordelaars nagaan met welke gegevensvereisten je rekening moet houden (bijvoorbeeld gegevensregelgeving zoals GDPR of HIPAA). Daarnaast moet je nagaan of de bron of hoeveelheid gegevens toereikend is voor de training.
* **Samenvatting van de impact**.  Maak een lijst van mogelijke schade die kan ontstaan door het gebruik van het systeem. Beoordeel tijdens de volledige levenscyclus van machine learning of de vastgestelde problemen worden beperkt of aangepakt.
* **Toepasselijke doelen** voor elk van de zes kernprincipes. Beoordeel of de doelen van elk principe zijn bereikt en of er hiaten zijn.


## Fouten opsporen met verantwoorde AI  

Net als bij het opsporen van fouten in een softwaretoepassing is het opsporen van fouten in een AI-systeem een noodzakelijk proces om problemen in het systeem te identificeren en op te lossen. Veel factoren kunnen ertoe leiden dat een model niet presteert zoals verwacht of niet verantwoord werkt. De meeste traditionele meetwaarden voor modelprestaties zijn kwantitatieve samenvattingen van de prestaties van een model en volstaan niet om te analyseren hoe een model de principes van verantwoorde AI schendt. Bovendien is een machinelearningmodel een zwarte doos, waardoor het moeilijk is te begrijpen waardoor de uitkomsten worden bepaald of uit te leggen waarom het model een fout maakt. Later in deze cursus leren we hoe we het dashboard voor verantwoorde AI kunnen gebruiken om AI-systemen te debuggen. Het dashboard biedt datawetenschappers en AI-ontwikkelaars een veelzijdige tool om het volgende uit te voeren:

* **Foutanalyse**.  De foutverdeling van het model vaststellen die van invloed kan zijn op de eerlijkheid of betrouwbaarheid van het systeem.
* **Modeloverzicht**. Ontdekken waar de prestaties van het model uiteenlopen tussen verschillende datacohorten.
* **Gegevensanalyse**.  De gegevensverdeling begrijpen en mogelijke vooroordelen in de gegevens vaststellen die kunnen leiden tot problemen met eerlijkheid, inclusiviteit en betrouwbaarheid.
* **Modelinterpretatie**. Begrijpen wat de voorspellingen van het model beïnvloedt. Dit helpt om het gedrag van het model uit te leggen, wat belangrijk is voor transparantie en verantwoordingsplicht.


## 🚀 Uitdaging 
 
Om te voorkomen dat er überhaupt schade ontstaat, moeten we: 

- ervoor zorgen dat de mensen die aan systemen werken uiteenlopende achtergronden en perspectieven hebben 
- investeren in gegevenssets die de diversiteit van onze samenleving weerspiegelen 
- betere methoden ontwikkelen om tijdens de volledige levenscyclus van machine learning onverantwoorde AI op te sporen en te corrigeren wanneer die zich voordoet 

Denk na over praktijksituaties waarin het gebrek aan betrouwbaarheid van een model duidelijk blijkt tijdens het bouwen en gebruiken ervan. Waar moeten we nog meer rekening mee houden? 

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Herhaling en zelfstudie 
 
In deze les heb je enkele basisbegrippen over eerlijkheid en oneerlijkheid in machine learning geleerd.  
 
Bekijk deze workshop om dieper op de onderwerpen in te gaan: 

- Op weg naar verantwoorde AI: principes in de praktijk brengen, door Besmira Nushi, Mehrnoosh Sameki en Amit Sharma

[![Responsible AI Toolbox: Een opensourceframework voor het bouwen van verantwoorde AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klik op de afbeelding hierboven voor een video: RAI Toolbox: Een opensourceframework voor het bouwen van verantwoorde AI door Besmira Nushi, Mehrnoosh Sameki en Amit Sharma

Lees ook: 

- Microsofts resourcecentrum voor verantwoorde AI: [Bronnen voor verantwoorde AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-onderzoeksgroep: [FATE: Eerlijkheid, verantwoordingsplicht, transparantie en ethiek in AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [GitHub-opslagplaats van Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Lees over de tools van Azure Machine Learning om eerlijkheid te waarborgen:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Opdracht

[Verken RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->