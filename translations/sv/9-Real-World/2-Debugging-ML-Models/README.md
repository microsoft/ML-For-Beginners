# Efterskrift: Felsökning av modeller inom maskininlärning med hjälp av komponenter i Responsible AI-instrumentpanelen
 

## [Förkunskapstest](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduktion

Maskininlärning påverkar vår vardag. AI hittar in i några av de viktigaste systemen som påverkar oss som individer och vårt samhälle, från hälso- och sjukvård, finans och utbildning till arbetsmarknaden. System och modeller används till exempel för dagliga beslut, som att ställa diagnoser eller upptäcka bedrägerier. Därför möts framstegen inom AI och det snabbare införandet av nya samhällsförväntningar och allt fler regleringar. Vi ser ständigt områden där AI-system inte lever upp till förväntningarna, skapar nya utmaningar och får myndigheter att börja reglera AI-lösningar. Därför är det viktigt att analysera dessa modeller för att uppnå rättvisa, tillförlitliga, inkluderande, transparenta och ansvarsfulla resultat för alla.

I den här kursplanen tittar vi på praktiska verktyg som kan användas för att bedöma om en modell har problem kopplade till ansvarsfull AI. Traditionella tekniker för felsökning av maskininlärning bygger ofta på kvantitativa beräkningar, till exempel sammanvägd träffsäkerhet eller genomsnittlig felavvikelse. Tänk dig vad som kan hända om data som används för att bygga dessa modeller saknar vissa demografiska grupper, till exempel utifrån ras, kön, politisk åskådning eller religion, eller om sådana grupper är oproportionerligt representerade. Vad händer om modellens resultat tolkas så att de gynnar en viss demografisk grupp? Det kan leda till att dessa känsliga egenskapsgrupper över- eller underrepresenteras, vilket i sin tur skapar problem med modellens rättvisa, inkludering eller tillförlitlighet. En annan faktor är att maskininlärningsmodeller betraktas som svarta lådor, vilket gör det svårt att förstå och förklara vad som ligger bakom en modells förutsägelser. Allt detta är utmaningar som dataforskare och AI-utvecklare ställs inför när de saknar lämpliga verktyg för att felsöka och bedöma en modells rättvisa eller tillförlitlighet.

I den här lektionen får du lära dig att felsöka dina modeller med hjälp av:

-	**Felanalys**: identifiera var i din datafördelning modellen har höga felfrekvenser.
-	**Modellöversikt**: utföra jämförande analyser mellan olika datakohorter för att upptäcka skillnader i modellens prestandamått.
-	**Dataanalys**: undersöka var dina data kan vara över- eller underrepresenterade, vilket kan göra att modellen gynnar en demografisk grupp framför en annan.
-	**Egenskapsvikt**: förstå vilka egenskaper som påverkar modellens förutsägelser på global eller lokal nivå.

## Förkunskaper

Ta först del av översikten över [Responsible AI-verktyg för utvecklare](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF om Responsible AI-verktyg](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Felanalys

Traditionella mått på modellprestanda som används för att mäta träffsäkerhet baseras oftast på beräkningar av korrekta jämfört med felaktiga förutsägelser. Exempelvis kan en modell som är träffsäker i 89 % av fallen och har en felavvikelse på 0,001 anses ha god prestanda. Fel är ofta inte jämnt fördelade i den underliggande datamängden. Modellen kan ha en träffsäkerhet på 89 %, men du kan ändå upptäcka olika delar av dina data där modellen misslyckas i 42 % av fallen. Sådana felmönster i vissa datagrupper kan leda till problem med rättvisa eller tillförlitlighet. Det är viktigt att förstå var modellen presterar bra respektive dåligt. De dataområden där modellen har många felaktigheter kan visa sig motsvara en viktig demografisk grupp.  

![Analysera och felsöka modelfel](../../../../translated_images/sv/ea-error-distribution.117452e1177c1dd8.webp)

Komponenten Felanalys på RAI-instrumentpanelen visar med en trädvisualisering hur modellens fel är fördelade mellan olika kohorter. Det är användbart för att identifiera egenskaper eller områden i datamängden där felfrekvensen är hög. När du ser varifrån de flesta av modellens felaktigheter kommer kan du börja undersöka grundorsaken. Du kan också skapa datakohorter att analysera. Dessa datakohorter underlättar felsökningen och hjälper dig att ta reda på varför modellen presterar bra i en kohort men gör fel i en annan.   

![Felanalys](../../../../translated_images/sv/ea-error-cohort.6886209ea5d438c4.webp)

De visuella markeringarna i trädet hjälper dig att snabbare hitta problemområden. Ju mörkare röd nyans en nod i trädet har, desto högre är exempelvis felfrekvensen.  

Värmekartan är en annan visualiseringsfunktion som användare kan använda för att undersöka felfrekvensen utifrån en eller två egenskaper och hitta vad som bidrar till modellens fel i en hel datamängd eller i olika kohorter.

![Värmekarta för felanalys](../../../../translated_images/sv/ea-heatmap.8d27185e28cee383.webp)

Använd felanalys när du behöver:

* Få en djup förståelse för hur modellens fel är fördelade i en datamängd och över flera indata- och egenskapsdimensioner.
* Bryta ned sammanvägda prestandamått för att automatiskt upptäcka kohorter med fel och kunna rikta in åtgärderna.

## Modellöversikt

För att utvärdera en maskininlärningsmodells prestanda behöver man få en helhetsförståelse för dess beteende. Det kan göras genom att granska flera mått, till exempel felfrekvens, träffsäkerhet, återkallelse, precision eller MAE ((medelabsolutfel)) för att hitta skillnader mellan prestandamåtten. Ett prestandamått kan se mycket bra ut, men ett annat mått kan avslöja felaktigheter. Dessutom hjälper det till att visa var modellen presterar bra eller dåligt om man jämför måtten för att hitta skillnader i hela datamängden eller mellan kohorter. Det är särskilt viktigt när man granskar modellens prestanda för känsliga jämfört med okänsliga egenskaper ((till exempel patientens ras, kön eller ålder)) för att upptäcka eventuell orättvisa i modellen. Om man till exempel upptäcker att modellen gör fler fel i en kohort med känsliga egenskaper kan det tyda på att modellen är orättvis.

Komponenten Modellöversikt på RAI-instrumentpanelen hjälper inte bara till att analysera prestandamåtten för datarepresentationen i en kohort, utan låter också användare jämföra modellens beteende mellan olika kohorter.

![Datamängdens kohorter – modellöversikt i RAI-instrumentpanelen](../../../../translated_images/sv/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

Komponentens funktionsbaserade analysfunktion låter användare avgränsa undergrupper av data inom en viss egenskap för att identifiera avvikelser på en detaljerad nivå. Instrumentpanelen har till exempel inbyggd funktionalitet för att automatiskt skapa kohorter utifrån en egenskap som användaren väljer (till exempel *"time_in_hospital < 3"* eller *"time_in_hospital >= 7"*). På så sätt kan en användare isolera en viss egenskap från en större datagrupp och se om den påverkar modellens felaktiga resultat.

![Egenskapskohorter – modellöversikt i RAI-instrumentpanelen](../../../../translated_images/sv/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

Komponenten Modellöversikt stöder två klasser av skillnadsmått:

**Skillnader i modellens prestanda**: Dessa mått beräknar skillnaden ((differensen)) mellan värdena för det valda prestandamåttet i olika undergrupper av data. Här är några exempel:

* Skillnad i träffsäkerhet
* Skillnad i felfrekvens
* Skillnad i precision
* Skillnad i återkallelse
* Skillnad i medelabsolutfel (MAE)

**Skillnad i urvalsfrekvens**: Detta mått anger skillnaden i urvalsfrekvens ((gynnsam förutsägelse)) mellan undergrupper. Ett exempel är skillnader i beviljandegrad för lån. Urvalsfrekvensen är andelen datapunkter i varje klass som klassificeras som 1 ((vid binär klassificering)) eller fördelningen av förutsägelsevärden ((vid regression).).

## Dataanalys

> ”Om man torterar data tillräckligt länge erkänner den vad som helst” – Ronald Coase

Det här påståendet låter extremt, men det stämmer att data kan manipuleras för att stödja vilken slutsats som helst. Ibland sker sådan manipulation oavsiktligt. Som människor har vi alla fördomar, och det är ofta svårt att medvetet märka när vi för in fördomar i data. Att garantera rättvisa inom AI och maskininlärning är fortfarande en komplex utmaning. 

Data är en stor blind fläck för traditionella mått på modellprestanda. Du kan ha höga träffsäkerhetsvärden, men det återspeglar inte alltid underliggande snedfördelningar i datamängden. Om en datamängd över anställda exempelvis visar att 27 % av kvinnorna på ett företag har chefsbefattningar, jämfört med 73 % av männen på samma nivå, kan en AI-modell för jobbannonser som tränas på dessa data rikta sig främst till män för chefsjobb på högre nivå. Denna obalans i data snedvred modellens förutsägelser till förmån för ett kön. Det visar på ett problem med rättvisa: AI-modellen har en könsbias.  

Komponenten Dataanalys på RAI-instrumentpanelen hjälper till att identifiera områden där datamängden är över- eller underrepresenterad. Den hjälper användare att diagnostisera grundorsaken till fel och problem med rättvisa som uppstår på grund av obalanser i data eller att en viss datagrupp saknas. Användare kan visualisera datamängder utifrån förutsagda och faktiska resultat, felgrupper och specifika egenskaper. Ibland kan upptäckten av en underrepresenterad datagrupp också visa att modellen inte lär sig tillräckligt bra, vilket förklarar den höga andelen felaktigheter. En modell med bias i data innebär inte bara ett problem med rättvisa, utan visar också att modellen inte är inkluderande eller tillförlitlig.

![Komponenten Dataanalys på RAI-instrumentpanelen](../../../../translated_images/sv/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Använd dataanalys när du behöver:

* Utforska statistik om datamängden genom att välja olika filter för att dela upp data i olika dimensioner ((så kallade kohorter)).
* Förstå hur datamängden är fördelad mellan olika kohorter och egenskapsgrupper.
* Ta reda på om dina resultat om rättvisa, felanalys och kausalitet (som härletts från andra komponenter på instrumentpanelen) beror på hur datamängden är fördelad.
* Avgöra inom vilka områden mer data bör samlas in för att minska fel som beror på representativitetsproblem, brus i etiketter, brus i egenskaper, etikettbias och liknande faktorer.

## Modelltolkbarhet

Maskininlärningsmodeller betraktas ofta som svarta lådor. Det kan vara svårt att förstå vilka viktiga dataegenskaper som påverkar modellens förutsägelser. Det är viktigt att förklara varför en modell gör en viss förutsägelse. Om ett AI-system till exempel förutsäger att en patient med diabetes riskerar att bli återinlagd på sjukhus inom 30 dagar, bör systemet kunna visa vilka data som ligger bakom förutsägelsen. Sådana underlag ökar transparensen och hjälper kliniker och sjukhus att fatta välgrundade beslut. Att kunna förklara varför modellen gjorde en förutsägelse för en enskild patient bidrar dessutom till ansvarsskyldighet enligt hälsoregleringar. När du använder maskininlärningsmodeller på sätt som påverkar människors liv är det avgörande att förstå och förklara vad som påverkar modellens beteende. Förklarbarhet och tolkbarhet hos modeller hjälper till att besvara frågor i situationer som:

* Felsökning av modeller: Varför gjorde modellen det här misstaget? Hur kan jag förbättra modellen?
* Samarbete mellan människa och AI: Hur kan jag förstå och lita på modellens beslut?
* Efterlevnad av regler: Uppfyller modellen de juridiska kraven?

Komponenten Egenskapsvikt på RAI-instrumentpanelen hjälper dig att felsöka och få en heltäckande förståelse för hur en modell gör förutsägelser. Det är också ett användbart verktyg för yrkesverksamma inom maskininlärning och beslutsfattare, som kan förklara och visa vilka egenskaper som påverkar modellens beteende för att uppfylla regelkrav. Användare kan sedan utforska både globala och lokala förklaringar för att kontrollera vilka egenskaper som påverkar modellens förutsägelser. Globala förklaringar visar de viktigaste egenskaperna som påverkat modellens övergripande förutsägelser. Lokala förklaringar visar vilka egenskaper som ledde till modellens förutsägelse i ett enskilt fall. Möjligheten att utvärdera lokala förklaringar är också användbar vid felsökning eller granskning av ett specifikt fall, så att man bättre kan förstå och tolka varför modellen gjorde en korrekt eller felaktig förutsägelse. 

![Komponenten Egenskapsvikt på RAI-instrumentpanelen](../../../../translated_images/sv/9-feature-importance.cd3193b4bba3fd4b.webp)

* Globala förklaringar: Vilka egenskaper påverkar till exempel det övergripande beteendet hos en modell som förutsäger återinläggning på sjukhus för diabetespatienter?
* Lokala förklaringar: Varför förutsågs till exempel att en diabetespatient över 60 år med tidigare sjukhusvistelser skulle bli eller inte bli återinlagd på sjukhus inom 30 dagar?

När modellens prestanda granskas mellan olika kohorter i felsökningsprocessen visar Egenskapsvikt hur stor påverkan en egenskap har i respektive kohort. Det hjälper till att avslöja avvikelser när man jämför hur mycket egenskapen påverkar modellens felaktiga förutsägelser. Komponenten Egenskapsvikt kan visa vilka värden i en egenskap som påverkade modellens resultat positivt eller negativt. Om modellen exempelvis gör en felaktig förutsägelse kan du gå djupare och identifiera vilka egenskaper eller egenskapsvärden som låg bakom förutsägelsen. Den här detaljnivån underlättar inte bara felsökning, utan ger också transparens och ansvarsskyldighet vid granskningar. Komponenten kan slutligen hjälpa dig att identifiera problem med rättvisa. Om en känslig egenskap, till exempel etnicitet eller kön, har stor påverkan på modellens förutsägelse kan det tyda på ras- eller könsbias i modellen.

![Egenskapsvikt](../../../../translated_images/sv/9-features-influence.3ead3d3f68a84029.webp)

Använd tolkbarhet när du behöver:

* Avgöra hur tillförlitliga AI-systemets förutsägelser är genom att förstå vilka egenskaper som är viktigast för förutsägelserna.
* Felsöka modellen genom att först förstå den och undersöka om den använder relevanta egenskaper eller bara falska samband.
* Upptäcka möjliga orsaker till orättvisa genom att undersöka om modellen baserar sina förutsägelser på känsliga egenskaper eller egenskaper som har starka samband med dem.
* Bygga användarnas förtroende för modellens beslut genom att skapa lokala förklaringar som visar hur resultaten uppstod.
* Genomföra en regelefterlevnadsgranskning av ett AI-system för att validera modeller och övervaka hur modellbeslut påverkar människor.

## Slutsats

Alla komponenter på RAI-instrumentpanelen är praktiska verktyg som hjälper dig att bygga maskininlärningsmodeller som är mindre skadliga och mer tillförlitliga för samhället. De gör det lättare att förebygga hot mot mänskliga rättigheter, diskriminering eller utestängning av vissa grupper från livets möjligheter samt risk för fysisk eller psykisk skada. De hjälper också till att bygga förtroende för modellens beslut genom att skapa lokala förklaringar som visar hur resultaten uppstod. Några möjliga typer av skada är:

- **Resursfördelning**, om exempelvis ett kön eller en etnicitet gynnas framför ett annat.
- **Tjänstekvalitet**. Om du tränar modellen för ett specifikt scenario trots att verkligheten är mycket mer komplex leder det till en tjänst med dålig prestanda.
- **Stereotypisering**. Att förknippa en viss grupp med förutbestämda egenskaper.
- **Nedsättande behandling**. Att orättvist kritisera och stämpla något eller någon.
- **Över- eller underrepresentation**. Tanken är att en viss grupp inte syns inom ett visst yrke, och att alla tjänster eller funktioner som fortsätter att bidra till det orsakar skada.

### Azure RAI-instrumentpanel
 
[Azure RAI-instrumentpanel](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) bygger på verktyg med öppen källkod som utvecklats av ledande akademiska institutioner och organisationer, däribland Microsoft, och som är till stor hjälp för dataforskare och AI-utvecklare när de ska förstå modellbeteenden bättre och upptäcka och motverka oönskade problem i AI-modeller.

- Lär dig använda de olika komponenterna genom att läsa dokumentationen för RAI-instrumentpanelen [dokumentationen.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Ta en titt på några [exempelanteckningsböcker för RAI-instrumentpanelen](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) för att felsöka scenarier för mer ansvarsfull AI i Azure Machine Learning. 
  
---
## 🚀 Utmaning 
 
För att förhindra att statistiska snedvridningar eller datapartiskhet uppstår från första början bör vi: 

- se till att personerna som arbetar med systemen har varierande bakgrunder och perspektiv 
- investera i datauppsättningar som återspeglar mångfalden i vårt samhälle 
- utveckla bättre metoder för att upptäcka och korrigera snedvridningar när de uppstår 

Tänk på verkliga situationer där orättvisa är tydlig vid utveckling och användning av modeller. Vad mer bör vi ta hänsyn till? 

## [Kunskapsquiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/)
## Repetition och självstudier 
 
I den här lektionen har du fått lära dig några praktiska verktyg för att integrera ansvarsfull AI i maskininlärning.  

Titta på den här workshopen för att fördjupa dig i ämnena: 

- Instrumentpanel för ansvarsfull AI: En samlad plats för att omsätta ansvarsfull AI i praktiken, av Besmira Nushi och Mehrnoosh Sameki

[![Instrumentpanel för ansvarsfull AI: En samlad plats för att omsätta ansvarsfull AI i praktiken](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Klicka på bilden ovan för att se en video: Instrumentpanel för ansvarsfull AI: En samlad plats för att omsätta ansvarsfull AI i praktiken, av Besmira Nushi och Mehrnoosh Sameki
 
Ta hjälp av följande material för att lära dig mer om ansvarsfull AI och hur du bygger mer tillförlitliga modeller: 

- Microsofts verktyg för RAI-instrumentpanelen för felsökning av maskininlärningsmodeller: [Resurser för verktyg för ansvarsfull AI](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Utforska verktygslådan för ansvarsfull AI: [GitHub](https://github.com/microsoft/responsible-ai-toolbox)

- Microsofts resurscenter för RAI: [Resurser om ansvarsfull AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts FATE-forskargrupp: [FATE: Rättvisa, ansvarsskyldighet, transparens och etik inom AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Uppgift

[Utforska RAI-instrumentpanelen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->