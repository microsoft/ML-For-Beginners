# Bygga lösningar för maskininlärning med ansvarsfull AI
 
![Sammanfattning av ansvarsfull AI inom maskininlärning i en sketchnote](../../../../translated_images/sv/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduktion

I den här läroplanen börjar du upptäcka hur maskininlärning påverkar och kan påverka våra vardagsliv. Redan nu är system och modeller involverade i dagliga beslut, till exempel diagnoser inom vården, låneansökningar och bedrägeridetektion. Därför är det viktigt att modellerna fungerar väl och ger resultat som går att lita på. Precis som alla programvaror kan AI-system inte leva upp till förväntningarna eller ge oönskade resultat. Därför är det viktigt att kunna förstå och förklara hur en AI-modell fungerar. 

Tänk dig vad som kan hända när data som används för att bygga modellerna saknar vissa demografiska grupper, till exempel utifrån etnicitet, kön, politisk åskådning eller religion, eller när vissa grupper är oproportionerligt representerade. Vad händer om modellens resultat tolkas på ett sätt som gynnar en viss demografisk grupp? Vilka konsekvenser får det för tillämpningen? Och vad händer när modellen ger ett negativt resultat som skadar människor? Vem ansvarar för hur AI-systemet fungerar? Det här är några av frågorna som vi utforskar i den här läroplanen. 

I den här lektionen kommer du att: 

- Bli mer medveten om vikten av rättvisa inom maskininlärning och om skador som kan uppstå när rättvisan brister.
- Bekanta dig med hur man undersöker avvikande värden och ovanliga scenarier för att säkerställa tillförlitlighet och säkerhet
- Förstå behovet av att stärka alla genom att utforma inkluderande system
- Utforska hur viktigt det är att skydda personers och datas integritet och säkerhet
- Se vikten av ett transparent arbetssätt för att förklara hur AI-modeller fungerar
- Tänka på hur viktigt ansvarstagande är för att skapa förtroende för AI-system

## Förkunskaper

Som förkunskap bör du gå utbildningsvägen ”Principer för ansvarsfull AI” och titta på videon nedan om ämnet:

Läs mer om ansvarsfull AI genom att följa den här [utbildningsvägen](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsofts förhållningssätt till ansvarsfull AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Klicka på bilden ovan för att se en video: Microsofts förhållningssätt till ansvarsfull AI

## Rättvisa

AI-system bör behandla alla rättvist och undvika att påverka liknande grupper av människor på olika sätt. När AI-system till exempel ger råd om medicinsk behandling, låneansökningar eller anställning bör de ge samma rekommendationer till personer med liknande symtom, ekonomiska förutsättningar eller yrkesmässiga kvalifikationer. Vi människor bär alla med oss ärvda fördomar som påverkar våra beslut och handlingar. Dessa fördomar kan finnas i data som vi använder för att träna AI-system. Sådan påverkan kan ibland ske oavsiktligt. Det är ofta svårt att medvetet upptäcka när man för in bias i data. 

**“Orättvisa”** omfattar negativa konsekvenser, eller ”skador”, för en grupp människor, till exempel grupper som definieras utifrån etnicitet, kön, ålder eller funktionsnedsättning. De viktigaste skadorna som rör rättvisa kan delas in i följande kategorier: 

- **Fördelning**, om exempelvis ett kön eller en etnisk grupp gynnas framför en annan.
- **Tjänsternas kvalitet**. Om du tränar modellen på data för ett specifikt scenario, trots att verkligheten är mycket mer komplex, leder det till en tjänst som fungerar dåligt. Ett exempel är en tvåldispenser som inte verkar kunna känna av personer med mörk hud. [Referens](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Nedsättande framställning**. Att orättvist kritisera och stämpla något eller någon. Till exempel stämplade en bildmärkningsteknik beryktat bilder av personer med mörk hud som gorillor.
- **Över- eller underrepresentation**. Tanken är att en viss grupp inte syns i ett visst yrke, och att alla tjänster eller funktioner som fortsätter att förstärka detta bidrar till skada.
- **Stereotypisering**. Att koppla en viss grupp till förutbestämda egenskaper. Till exempel kan ett språköversättningssystem mellan engelska och turkiska innehålla felaktigheter på grund av ord med stereotypa könsassociationer.

![översättning till turkiska](../../../../translated_images/sv/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> översättning till turkiska

![översättning tillbaka till engelska](../../../../translated_images/sv/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> översättning tillbaka till engelska

När vi utformar och testar AI-system måste vi säkerställa att AI är rättvis och inte programmeras att fatta partiska eller diskriminerande beslut, sådana som människor också är förbjudna att fatta. Att säkerställa rättvisa inom AI och maskininlärning är fortfarande en komplex socioteknisk utmaning. 

### Tillförlitlighet och säkerhet

För att skapa förtroende måste AI-system vara tillförlitliga, säkra och konsekventa under normala och oväntade förhållanden. Det är viktigt att veta hur AI-system kommer att bete sig i olika situationer, särskilt när de stöter på avvikande fall. När man bygger AI-lösningar måste man lägga stor vikt vid hur man ska hantera många olika omständigheter som lösningarna kan komma att möta. En självkörande bil måste till exempel prioritera människors säkerhet. Därför måste AI-systemet som driver bilen ta hänsyn till alla tänkbara scenarier som bilen kan stöta på, till exempel mörker, åskväder eller snöstormar, barn som springer ut på gatan, husdjur, vägarbeten och så vidare. Hur väl ett AI-system på ett tillförlitligt och säkert sätt kan hantera ett brett spektrum av förhållanden speglar hur mycket dataforskaren eller AI-utvecklaren tog hänsyn till under utformningen och testningen av systemet.  

> [🎥 Klicka här för en video: Tillförlitlighet och säkerhet inom AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inkludering

AI-system bör utformas för att engagera och stärka alla. När dataforskare och AI-utvecklare utformar och implementerar AI-system identifierar och åtgärdar de potentiella hinder i systemet som oavsiktligt skulle kunna utestänga människor. Det finns till exempel en miljard människor med funktionsnedsättningar i världen. Med AI:s framsteg kan de lättare få tillgång till ett brett utbud av information och möjligheter i vardagen. Genom att undanröja hindren skapas möjligheter att utveckla innovativa AI-produkter med bättre upplevelser som gynnar alla. 

> [🎥 Klicka här för en video: Inkludering inom AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Säkerhet och integritet 

AI-system bör vara säkra och respektera människors integritet. Människor har mindre förtroende för system som utsätter deras integritet, information eller liv för risker. När vi tränar maskininlärningsmodeller förlitar vi oss på data för att få bästa möjliga resultat. Då måste vi ta hänsyn till datans ursprung och integritet. Har användaren till exempel skickat in uppgifterna, eller är de offentligt tillgängliga? När vi arbetar med data är det dessutom avgörande att utveckla AI-system som kan skydda konfidentiell information och stå emot attacker. I takt med att AI blir allt vanligare blir det allt viktigare och mer komplicerat att skydda integriteten och säkra viktig personlig information och företagsinformation. Frågor om integritet och datasäkerhet kräver särskild uppmärksamhet inom AI, eftersom tillgång till data är avgörande för att AI-system ska kunna göra korrekta och välgrundade förutsägelser och beslut om människor. 

> [🎥 Klicka här för en video: Säkerhet inom AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Som bransch har vi gjort stora framsteg inom integritet och säkerhet, till stor del tack vare regler som GDPR (Allmänna dataskyddsförordningen). 
- Men med AI-system måste vi erkänna konflikten mellan behovet av mer personuppgifter för att göra systemen mer personliga och effektiva och behovet av integritet. 
- Precis som när uppkopplade datorer och internet slog igenom ser vi nu också en kraftig ökning av antalet säkerhetsproblem kopplade till AI. 
- Samtidigt har vi sett hur AI används för att förbättra säkerheten. De flesta moderna antivirusprogram bygger till exempel numera på AI-baserad heuristik. 
- Vi måste se till att våra datavetenskapliga processer fungerar väl tillsammans med den senaste utvecklingen inom integritet och säkerhet. 


### Transparens
AI-system bör vara begripliga. En viktig del av transparens är att förklara hur AI-system och deras komponenter fungerar. För att öka förståelsen av AI-system behöver intressenterna förstå hur och varför systemen fungerar, så att de kan identifiera potentiella prestandaproblem, säkerhets- och integritetsproblem, bias, exkluderande metoder eller oavsiktliga resultat. Vi anser också att de som använder AI-system bör vara ärliga och öppna med när, varför och hur de väljer att använda systemen, liksom med systemens begränsningar. Om en bank till exempel använder ett AI-system som stöd för beslut om konsumentlån är det viktigt att granska resultaten och förstå vilka data som påverkar systemets rekommendationer. Regeringar börjar reglera AI inom olika branscher, så dataforskare och organisationer måste förklara om ett AI-system uppfyller myndighetskraven, särskilt när resultatet är oönskat. 

> [🎥 Klicka här för en video: Transparens inom AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Eftersom AI-system är så komplexa är det svårt att förstå hur de fungerar och tolka resultaten. 
- Denna bristande förståelse påverkar hur systemen hanteras, används i praktiken och dokumenteras. 
- Ännu viktigare är att denna bristande förståelse påverkar de beslut som fattas utifrån resultaten från systemen. 

### Ansvarstagande 
 
De som utformar och använder AI-system måste ta ansvar för hur systemen fungerar. Ansvarstagande är särskilt viktigt vid känsliga tillämpningar, som ansiktsigenkänning. På senare tid har efterfrågan på teknik för ansiktsigenkänning ökat, särskilt från brottsbekämpande myndigheter som ser teknikens potential för ändamål som att hitta försvunna barn. Men myndigheter skulle potentiellt kunna använda tekniken för att äventyra medborgarnas grundläggande friheter, till exempel genom att möjliggöra kontinuerlig övervakning av enskilda personer. Därför måste dataforskare och organisationer ta ansvar för hur deras AI-system påverkar individer och samhället.

[![Framstående AI-forskare varnar för massövervakning med ansiktsigenkänning](../../../../translated_images/sv/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Klicka på bilden ovan för att se en video: Varningar om massövervakning med ansiktsigenkänning 

En av vår generations största frågor är hur vi, som den första generationen som för in AI i samhället, ska se till att datorer förblir ansvariga inför människor och att de som utformar datorer förblir ansvariga inför alla andra.

## Konsekvensbedömning 

Innan en maskininlärningsmodell tränas är det viktigt att göra en konsekvensbedömning för att förstå AI-systemets syfte, den avsedda användningen, var systemet ska användas och vilka som kommer att interagera med det. Detta är användbart för granskare(i plural) eller testare som utvärderar systemet, så att de vet vilka faktorer de ska ta hänsyn till när de identifierar potentiella risker och förväntade konsekvenser.

Följande områden bör stå i fokus när en konsekvensbedömning görs:

* **Negativ påverkan på individer**.  Det är viktigt att känna till eventuella begränsningar eller krav, användningsområden som inte stöds eller kända begränsningar som försämrar systemets prestanda, så att systemet inte används på ett sätt som kan skada individer.
* **Datakrav**.  Om granskare förstår hur och var systemet kommer att använda data kan de undersöka vilka datakrav de behöver vara uppmärksamma på (t.ex. dataskyddsregler som GDPR eller HIPAA). Undersök också om datakällan eller datamängden är tillräcklig för träningen.
* **Sammanfattning av konsekvenser**.  Sammanställ en lista över potentiella skador som kan uppstå vid användning av systemet. Under hela ML-livscykeln bör man granska om de identifierade problemen har begränsats eller åtgärdats.
* **Tillämpliga mål** för var och en av de sex grundprinciperna. Bedöm om målen för varje princip uppfylls och om det finns några brister.


## Felsökning med ansvarsfull AI  

Precis som vid felsökning av ett program är felsökning av ett AI-system en nödvändig process för att identifiera och lösa problem i systemet. Många faktorer kan göra att en modell inte fungerar som förväntat eller på ett ansvarsfullt sätt. De flesta traditionella mått på modellprestanda är kvantitativa sammanfattningar av modellens prestanda, vilket inte räcker för att analysera hur en modell bryter mot principerna för ansvarsfull AI. Dessutom är en maskininlärningsmodell en svart låda, vilket gör det svårt att förstå vad som ligger bakom resultatet eller förklara varför modellen gör fel. Senare i kursen lär vi oss att använda instrumentpanelen för ansvarsfull AI för att felsöka AI-system. Instrumentpanelen ger dataforskare och AI-utvecklare ett heltäckande verktyg för att utföra följande:

* **Felanalys**.  Identifiera hur modellens fel är fördelade och hur det kan påverka systemets rättvisa eller tillförlitlighet.
* **Modellöversikt**. Upptäcka var det finns skillnader i modellens prestanda mellan olika datagrupper.
* **Dataanalys**.  Förstå datafördelningen och identifiera eventuell bias i data som kan leda till problem med rättvisa, inkludering och tillförlitlighet.
* **Modelltolkning**. Förstå vad som påverkar modellens förutsägelser. Det hjälper till att förklara hur modellen fungerar, vilket är viktigt för transparens och ansvarstagande.


## 🚀 Utmaning 
 
För att förebygga att skador uppstår från första början bör vi: 

- se till att personerna som arbetar med systemen har varierande bakgrunder och perspektiv 
- investera i datauppsättningar som speglar mångfalden i vårt samhälle 
- utveckla bättre metoder genom hela maskininlärningens livscykel för att upptäcka och korrigera oansvarig AI när det förekommer 

Tänk på verkliga situationer där det tydligt framgår att en modell inte är tillförlitlig när den byggs och används. Vad mer bör vi ta hänsyn till? 

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Repetition och självstudier 
 
I den här lektionen har du lärt dig grunderna i begreppen rättvisa och orättvisa inom maskininlärning.  
 
Titta på den här workshopen för att fördjupa dig i ämnena: 

- Mot ansvarsfull AI: från principer till praktik av Besmira Nushi, Mehrnoosh Sameki och Amit Sharma

[![Responsible AI Toolbox: Ett ramverk med öppen källkod för att bygga ansvarsfull AI](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Klicka på bilden ovan för att se en video: RAI Toolbox: Ett ramverk med öppen källkod för att bygga ansvarsfull AI av Besmira Nushi, Mehrnoosh Sameki och Amit Sharma

Läs också: 

- Microsofts resurscenter för ansvarsfull AI: [Resurser om ansvarsfull AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsofts forskargrupp för FATE: [FATE: Rättvisa, ansvarsskyldighet, transparens och etik inom AI – Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [GitHub-lagringsplatsen för Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox)

Läs om Azure Machine Learnings verktyg för att säkerställa rättvisa:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Uppgift

[Utforska RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->