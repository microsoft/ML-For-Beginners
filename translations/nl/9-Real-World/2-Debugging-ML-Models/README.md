# Naschrift: modeldebugging in machine learning met componenten van het Responsible AI-dashboard
 

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/)
 
## Inleiding

Machine learning heeft invloed op ons dagelijks leven. AI vindt zijn weg naar enkele van de belangrijkste systemen die ons als individu en als samenleving beïnvloeden, van gezondheidszorg, financiën, onderwijs en werkgelegenheid. Systemen en modellen spelen bijvoorbeeld een rol bij dagelijkse besluitvormingstaken, zoals medische diagnoses of het opsporen van fraude. Als gevolg hiervan gaan de ontwikkelingen in AI en de versnelde invoering ervan gepaard met veranderende maatschappelijke verwachtingen en toenemende regelgeving. We zien voortdurend gebieden waarop AI-systemen niet aan de verwachtingen blijven voldoen; ze brengen nieuwe uitdagingen aan het licht; en overheden beginnen AI-oplossingen te reguleren. Daarom is het belangrijk om deze modellen te analyseren, zodat ze voor iedereen eerlijke, betrouwbare, inclusieve, transparante en verantwoordbare resultaten opleveren.

In dit lesprogramma bekijken we praktische hulpmiddelen waarmee je kunt beoordelen of een model problemen heeft op het gebied van verantwoorde AI. Traditionele technieken voor het debuggen van machinelearningmodellen zijn doorgaans gebaseerd op kwantitatieve berekeningen, zoals geaggregeerde nauwkeurigheid of gemiddeld foutverlies. Stel je voor wat er kan gebeuren wanneer de gegevens die je gebruikt om deze modellen te bouwen bepaalde demografische groepen ondervertegenwoordigen, zoals groepen op basis van ras, gender, politieke overtuiging of religie, of dergelijke groepen juist onevenredig vertegenwoordigen. En wat als de uitvoer van het model zo wordt geïnterpreteerd dat deze bepaalde demografische groepen bevoordeelt? Dit kan leiden tot over- of ondervertegenwoordiging van deze gevoelige groepen in de kenmerken, met problemen op het gebied van eerlijkheid, inclusiviteit of betrouwbaarheid van het model als gevolg. Een andere factor is dat machinelearningmodellen als black boxes worden beschouwd, waardoor het moeilijk is te begrijpen en uit te leggen wat de voorspelling van een model bepaalt. Dit zijn allemaal uitdagingen waarmee datawetenschappers en AI-ontwikkelaars te maken krijgen als ze niet over geschikte hulpmiddelen beschikken om de eerlijkheid of betrouwbaarheid van een model te debuggen en te beoordelen.

In deze les leer je hoe je je modellen kunt debuggen met behulp van:

-	**Foutenanalyse**: bepalen waar in de verdeling van je gegevens het model hoge foutpercentages heeft.
-	**Modeloverzicht**: vergelijkende analyses uitvoeren voor verschillende gegevenscohorten om verschillen in de prestatiestatistieken van je model te ontdekken.
-	**Gegevensanalyse**: onderzoeken waar je gegevens over- of ondervertegenwoordigd kunnen zijn, waardoor je model de ene demografische groep kan bevoordelen ten opzichte van de andere.
-	**Kenmerkbelang**: begrijpen welke kenmerken de voorspellingen van je model bepalen, op globaal of lokaal niveau.

## Vereiste voorkennis

Neem ter voorbereiding de review door van de [Responsible AI-hulpmiddelen voor ontwikkelaars](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![Gif over Responsible AI-hulpmiddelen](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Foutenanalyse

Traditionele prestatiestatistieken voor modellen om de nauwkeurigheid te meten, zijn meestal berekeningen op basis van juiste en onjuiste voorspellingen. Een model dat 89% nauwkeurig is en een foutverlies van 0,001 heeft, kan bijvoorbeeld als goed presterend worden beschouwd. Fouten zijn vaak niet gelijkmatig verdeeld in de onderliggende dataset. Je kunt een nauwkeurigheidsscore van 89% voor het model behalen en toch ontdekken dat er verschillende delen van je gegevens zijn waar het model 42% van de tijd fouten maakt. Deze foutpatronen bij bepaalde gegevensgroepen kunnen leiden tot problemen met eerlijkheid of betrouwbaarheid. Het is essentieel om te begrijpen op welke gebieden het model goed of juist niet goed presteert. De gegevensgebieden waar je model veel onnauwkeurigheden vertoont, kunnen een belangrijke demografische groep blijken te vertegenwoordigen.  

![Analyseer en debug modelfouten](../../../../translated_images/nl/ea-error-distribution.117452e1177c1dd8.webp)

De component Foutenanalyse in het RAI-dashboard laat met een boomvisualisatie zien hoe modelproblemen over verschillende cohorten zijn verdeeld. Dit is nuttig om kenmerken of gebieden in je dataset te vinden waar het foutenpercentage hoog is. Door te zien waar de meeste onnauwkeurigheden van het model vandaan komen, kun je de onderliggende oorzaak onderzoeken. Je kunt ook gegevenscohorten aanmaken om analyses uit te voeren. Deze gegevenscohorten helpen bij het debuggen, zodat je kunt bepalen waarom het model in het ene cohort goed presteert, maar in een ander cohort fouten maakt.   

![Foutenanalyse](../../../../translated_images/nl/ea-error-cohort.6886209ea5d438c4.webp)

De visuele indicatoren op de boomkaart helpen om probleemgebieden sneller te vinden. Hoe donkerder de rode tint van een knooppunt in de boom bijvoorbeeld is, hoe hoger het foutenpercentage.  

Een heatmap is een andere visualisatiefunctie die gebruikers kunnen inzetten om het foutenpercentage te onderzoeken aan de hand van één of twee kenmerken, en zo te ontdekken welke factoren bijdragen aan modelfouten in een volledige dataset of in cohorten.

![Heatmap voor foutenanalyses](../../../../translated_images/nl/ea-heatmap.8d27185e28cee383.webp)

Gebruik foutenanalyses wanneer je:

* grondig inzicht wilt krijgen in de verdeling van modelfouten over een dataset en over meerdere invoer- en kenmerkdimensies.
* de geaggregeerde prestatiestatistieken wilt uitsplitsen om automatisch cohorten met fouten te ontdekken en gerichte maatregelen te kunnen nemen.

## Modeloverzicht

Om de prestaties van een machinelearningmodel te evalueren, is een holistisch inzicht in het gedrag ervan nodig. Dit kan door meer dan één metriek te bekijken, zoals foutenpercentage, nauwkeurigheid, recall, precisie of MAE (Gemiddelde absolute fout) om verschillen tussen prestatiestatistieken te ontdekken. Eén prestatiemetriek kan er uitstekend uitzien, terwijl een andere metriek onnauwkeurigheden aan het licht brengt. Bovendien helpt het vergelijken van statistieken op verschillen in de volledige dataset of in cohorten om te zien waar het model goed of juist niet goed presteert. Dit is vooral belangrijk om de prestaties van het model te bekijken voor gevoelige versus niet-gevoelige kenmerken (bijv. ras, gender of leeftijd van patiënten) en mogelijke oneerlijkheid van het model aan het licht te brengen. Als je bijvoorbeeld ontdekt dat het model meer fouten maakt in een cohort met gevoelige kenmerken, kan dat wijzen op mogelijke oneerlijkheid van het model.

De component Modeloverzicht van het RAI-dashboard helpt niet alleen bij het analyseren van prestatiestatistieken voor de gegevensrepresentatie in een cohort, maar stelt gebruikers ook in staat het gedrag van het model in verschillende cohorten te vergelijken.

![Datasetcohorten - modeloverzicht in het RAI-dashboard](../../../../translated_images/nl/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Met de functie voor kenmerkgebaseerde analyse van de component kunnen gebruikers gegevenssubgroepen binnen een bepaald kenmerk verfijnen om afwijkingen op gedetailleerd niveau te herkennen. Zo kan het dashboard bijvoorbeeld automatisch cohorten genereren voor een door de gebruiker geselecteerd kenmerk (bijv. *"time_in_hospital < 3"* of *"time_in_hospital >= 7"*). Zo kan een gebruiker een bepaald kenmerk isoleren uit een grotere gegevensgroep om te zien of dit een belangrijke factor is achter de foutieve resultaten van het model.

![Kenmerkcohorten - modeloverzicht in het RAI-dashboard](../../../../translated_images/nl/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

De component Modeloverzicht ondersteunt twee categorieën verschilstatistieken:

**Verschil in modelprestaties**: Deze groepen statistieken berekenen het verschil (verschil) tussen de waarden van de geselecteerde prestatiemetriek voor verschillende gegevenssubgroepen. Hier volgen enkele voorbeelden:

* Verschil in nauwkeurigheidspercentage
* Verschil in foutenpercentage
* Verschil in precisie
* Verschil in recall
* Verschil in gemiddelde absolute fout (MAE)

**Verschil in selectiepercentage**: Deze metriek bevat het verschil in selectiepercentage (gunstige voorspelling) tussen subgroepen. Een voorbeeld hiervan is het verschil in goedkeuringspercentages van leningen. Het selectiepercentage is het aandeel gegevenspunten in elke klasse dat als 1 is geclassificeerd (bij binaire classificatie) of de verdeling van voorspellingswaarden (bij regressie).

## Gegevensanalyse

> ‘Als je de gegevens lang genoeg martelt, bekennen ze alles’ - Ronald Coase

Deze uitspraak klinkt extreem, maar het klopt dat gegevens kunnen worden gemanipuleerd om elke conclusie te ondersteunen. Soms gebeurt die manipulatie onbedoeld. Als mensen hebben we allemaal vooroordelen, en vaak is het moeilijk om bewust te herkennen wanneer je vooroordelen in gegevens introduceert. Eerlijkheid in AI en machine learning waarborgen blijft een complexe uitdaging. 

Gegevens vormen een grote blinde vlek voor traditionele prestatiestatistieken van modellen. Je kunt hoge nauwkeurigheidsscores behalen, maar die weerspiegelen niet altijd de onderliggende vooringenomenheid in de gegevens van je dataset. Als bijvoorbeeld 27% van de leidinggevenden in een bedrijfsdataset vrouw is en 73% man, kan een AI-model voor vacatureadvertenties dat met deze gegevens is getraind, vooral mannelijke doelgroepen benaderen voor hogere functies. Deze onbalans in de gegevens heeft de voorspelling van het model vertekend, waardoor één gender werd bevoordeeld. Dit wijst op een probleem met eerlijkheid: het AI-model vertoont genderbias.  

De component Gegevensanalyse in het RAI-dashboard helpt gebieden te identificeren waar de dataset over- of ondervertegenwoordigd is. De component helpt gebruikers de onderliggende oorzaak te achterhalen van fouten en problemen met eerlijkheid die voortkomen uit onbalans in de gegevens of uit een gebrek aan vertegenwoordiging van een bepaalde gegevensgroep. Gebruikers kunnen datasets visualiseren op basis van voorspelde en werkelijke uitkomsten, foutgroepen en specifieke kenmerken. Soms kan het ontdekken van een ondervertegenwoordigde gegevensgroep ook aan het licht brengen dat het model niet goed leert, wat de hoge mate van onnauwkeurigheid verklaart. Vooringenomenheid in de gegevens van een model is niet alleen een probleem met eerlijkheid, maar laat ook zien dat het model niet inclusief of betrouwbaar is.

![Component Gegevensanalyse in het RAI-dashboard](../../../../translated_images/nl/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Gebruik gegevensanalyse wanneer je:

* de statistieken van je dataset wilt verkennen door verschillende filters te selecteren en je gegevens op te splitsen in verschillende dimensies (ook wel cohorten genoemd).
* de verdeling van je dataset over verschillende cohorten en kenmerkgroepen wilt begrijpen.
* wilt bepalen of je bevindingen over eerlijkheid, foutenanalyses en causaliteit (afgeleid van andere dashboardcomponenten) voortkomen uit de verdeling van je dataset.
* wilt bepalen op welke gebieden je meer gegevens moet verzamelen om fouten te verminderen die voortkomen uit representatieproblemen, labelruis, kenmerkruis, labelbias en vergelijkbare factoren.

## Modelinterpreteerbaarheid

Machinelearningmodellen zijn vaak black boxes. Het kan lastig zijn te begrijpen welke belangrijke gegevenskenmerken de voorspelling van een model bepalen. Het is belangrijk om transparant te maken waarom een model een bepaalde voorspelling doet. Als een AI-systeem bijvoorbeeld voorspelt dat een diabetespatiënt het risico loopt binnen 30 dagen opnieuw in het ziekenhuis te worden opgenomen, moet het de gegevens kunnen tonen die tot die voorspelling hebben geleid. Ondersteunende gegevensindicatoren zorgen voor transparantie, zodat artsen of ziekenhuizen goed geïnformeerde beslissingen kunnen nemen. Bovendien maakt de mogelijkheid om uit te leggen waarom een model een voorspelling voor een individuele patiënt heeft gedaan, verantwoording mogelijk binnen de gezondheidszorgregelgeving. Wanneer je machinelearningmodellen gebruikt op manieren die het leven van mensen beïnvloeden, is het cruciaal om te begrijpen en uit te leggen wat het gedrag van een model bepaalt. De uitlegbaarheid en interpreteerbaarheid van modellen helpen vragen te beantwoorden in situaties zoals:

* Modeldebugging: Waarom heeft mijn model deze fout gemaakt? Hoe kan ik mijn model verbeteren?
* Samenwerking tussen mens en AI: Hoe kan ik de beslissingen van het model begrijpen en vertrouwen?
* Naleving van regelgeving: Voldoet mijn model aan de wettelijke vereisten?

De component Kenmerkbelang in het RAI-dashboard helpt je bij het debuggen en biedt een uitgebreid inzicht in hoe een model voorspellingen doet. Het is ook een handig hulpmiddel voor machinelearningprofessionals en besluitvormers om uit te leggen en aan te tonen welke kenmerken het gedrag van een model beïnvloeden, met het oog op naleving van regelgeving. Gebruikers kunnen vervolgens zowel globale als lokale verklaringen bekijken om te valideren welke kenmerken de voorspelling van een model bepalen. Globale verklaringen geven de belangrijkste kenmerken weer die van invloed zijn op de algemene voorspelling van een model. Lokale verklaringen laten zien welke kenmerken hebben geleid tot de voorspelling van een model voor een individuele casus. De mogelijkheid om lokale verklaringen te evalueren is ook nuttig voor het debuggen of controleren van een specifieke casus, zodat je beter begrijpt en kunt interpreteren waarom een model een juiste of onjuiste voorspelling heeft gedaan. 

![Component Kenmerkbelang van het RAI-dashboard](../../../../translated_images/nl/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globale verklaringen: Welke kenmerken zijn bijvoorbeeld van invloed op het algemene gedrag van een model dat ziekenhuisheropnames bij diabetes voorspelt?
* Lokale verklaringen: Waarom werd bijvoorbeeld voorspeld dat een diabetespatiënt ouder dan 60 jaar met eerdere ziekenhuisopnames binnen 30 dagen opnieuw in het ziekenhuis zou worden opgenomen, of juist niet?

Bij het onderzoeken van de prestaties van een model in verschillende cohorten tijdens het debuggen, laat Kenmerkbelang zien hoeveel invloed een kenmerk in die cohorten heeft. Dit helpt afwijkingen aan het licht te brengen wanneer je vergelijkt hoeveel invloed het kenmerk heeft op de foutieve voorspellingen van een model. De component Kenmerkbelang kan laten zien welke waarden van een kenmerk de uitkomst van het model positief of negatief hebben beïnvloed. Als een model bijvoorbeeld een onjuiste voorspelling heeft gedaan, kun je met de component verder inzoomen en precies vaststellen welke kenmerken of kenmerkwaarden de voorspelling hebben bepaald. Dit detailniveau helpt niet alleen bij het debuggen, maar zorgt ook voor transparantie en verantwoordingsplicht bij audits. Tot slot kan de component je helpen problemen met eerlijkheid te identificeren. Als een gevoelig kenmerk zoals etniciteit of gender bijvoorbeeld veel invloed heeft op de voorspelling van een model, kan dat wijzen op raciale of genderbias in het model.

![Kenmerkbelang](../../../../translated_images/nl/9-features-influence.3ead3d3f68a84029.webp)

Gebruik interpreteerbaarheid wanneer je:

* wilt bepalen hoe betrouwbaar de voorspellingen van je AI-systeem zijn door te begrijpen welke kenmerken het belangrijkst zijn voor de voorspellingen.
* je model wilt debuggen door het eerst te begrijpen en vast te stellen of het model betekenisvolle kenmerken gebruikt of slechts onjuiste correlaties.
* mogelijke oorzaken van oneerlijkheid wilt ontdekken door te begrijpen of het model voorspellingen baseert op gevoelige kenmerken of op kenmerken die daar sterk mee samenhangen.
* gebruikersvertrouwen in de beslissingen van je model wilt opbouwen door lokale verklaringen te genereren die de uitkomsten toelichten.
* een regelgevingsaudit van een AI-systeem wilt voltooien om modellen te valideren en de impact van modelbeslissingen op mensen te bewaken.

## Conclusie

Alle componenten van het RAI-dashboard zijn praktische hulpmiddelen om machinelearningmodellen te bouwen die minder schadelijk zijn en meer vertrouwen van de samenleving verdienen. Ze helpen schendingen van mensenrechten te voorkomen, evenals het discrimineren of uitsluiten van bepaalde groepen van kansen in het leven en het risico op lichamelijk of psychisch letsel. Ze helpen ook vertrouwen op te bouwen in de beslissingen van je model door lokale verklaringen te genereren die de uitkomsten toelichten. Enkele mogelijke vormen van schade zijn:

- **Toewijzing**, als bijvoorbeeld het ene gender of de ene etniciteit wordt bevoordeeld boven het andere.
- **Kwaliteit van de dienstverlening**. Als je het model traint voor één specifieke situatie, terwijl de werkelijkheid veel complexer is, leidt dat tot een slecht presterende dienst.
- **Stereotypering**. Een bepaalde groep associëren met vooraf toegeschreven eigenschappen.
- **Krenking**. Iets of iemand op oneerlijke wijze bekritiseren en bestempelen.
- **Over- of ondervertegenwoordiging**. Het idee is dat een bepaalde groep niet zichtbaar is in een bepaald beroep, en dat elke dienst of functie die dit blijft bevorderen bijdraagt aan schade.

### Azure RAI-dashboard
 
[Azure RAI-dashboard](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) is gebouwd op opensourcetools die zijn ontwikkeld door toonaangevende academische instellingen en organisaties. Deze tools, waaronder die van Microsoft, helpen datawetenschappers en AI-ontwikkelaars het gedrag van modellen beter te begrijpen en ongewenste problemen met AI-modellen op te sporen en te beperken.

- Leer hoe je de verschillende onderdelen gebruikt door de documentatie van het RAI-dashboard te bekijken [documentatie.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Bekijk enkele voorbeelden van [voorbeeldnotebooks](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) voor het debuggen van scenario's voor meer verantwoorde AI in Azure Machine Learning. 
  
---
## 🚀 Uitdaging 
 
Om te voorkomen dat statistische vertekeningen of vertekeningen in gegevens überhaupt ontstaan, moeten we: 

- zorgen voor uiteenlopende achtergronden en perspectieven onder de mensen die aan systemen werken 
- investeren in datasets die de diversiteit van onze samenleving weerspiegelen 
- betere methoden ontwikkelen om vooroordelen op te sporen en te corrigeren wanneer ze zich voordoen 

Denk na over praktijksituaties waarin oneerlijkheid zichtbaar is bij het bouwen en gebruiken van modellen. Waar moeten we nog meer rekening mee houden? 

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/)
## Herhaling en zelfstudie 
 
In deze les heb je enkele praktische hulpmiddelen geleerd om verantwoorde AI in machine learning te integreren.  

Bekijk deze workshop voor een diepere verkenning van de onderwerpen: 

- Responsible AI-dashboard: alles op één plek om RAI in de praktijk te brengen, door Besmira Nushi en Mehrnoosh Sameki

[![Responsible AI-dashboard: alles op één plek om RAI in de praktijk te brengen](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klik op de afbeelding hierboven voor een video: Responsible AI-dashboard: alles op één plek om RAI in de praktijk te brengen, door Besmira Nushi en Mehrnoosh Sameki
 
Raadpleeg de volgende bronnen voor meer informatie over verantwoorde AI en over het bouwen van betrouwbaardere modellen: 

- De RAI-dashboardhulpmiddelen van Microsoft voor het debuggen van ML-modellen: [Bronnen over hulpmiddelen voor verantwoorde AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Ontdek de toolkit voor verantwoorde AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Het resourcecentrum van Microsoft voor RAI: [Bronnen over verantwoorde AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- De FATE-onderzoeksgroep van Microsoft: [FATE: eerlijkheid, verantwoordingsplicht, transparantie en ethiek in AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Opdracht

[Ontdek het RAI-dashboard](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->