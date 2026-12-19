# Efterskrift: Maskininlärning i verkligheten


![Sammanfattning av maskininlärning i verkligheten i form av en sketchnote](../../../../translated_images/sv/ml-realworld.26ee274671615577.webp)
> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

I den här läroplanen har du lärt dig många sätt att förbereda data för träning och skapa maskininlärningsmodeller. Du har byggt en serie klassiska modeller för regression, klustring, klassificering, naturlig språkbehandling och tidsserier. Grattis! Nu undrar du kanske vad allt detta är till för ... vilka tillämpningar har dessa modeller i verkligheten?

Även om AI, som vanligtvis utnyttjar djupinlärning, har väckt stort intresse inom industrin finns det fortfarande värdefulla tillämpningar för klassiska maskininlärningsmodeller. Du använder kanske redan några av dessa tillämpningar i dag! I den här lektionen ska du utforska hur åtta olika branscher och ämnesområden använder den här typen av modeller för att göra sina tillämpningar mer effektiva, tillförlitliga, intelligenta och värdefulla för användarna.

## [Förkunskapstest](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finans

Finanssektorn erbjuder många möjligheter för maskininlärning. Många problem inom det här området lämpar sig för modellering och lösning med hjälp av ML.

### Upptäckt av kreditkortsbedrägerier

Vi har tidigare i kursen lärt oss om [k-means-klustring](../../5-Clustering/2-K-Means/README.md) men hur kan det användas för att lösa problem som rör kreditkortsbedrägerier?

k-means-klustring är användbart vid en metod för att upptäcka kreditkortsbedrägerier som kallas **avvikelsedetektering**. Avvikande värden, eller avvikelser i observationerna i en datamängd, kan visa oss om ett kreditkort används på ett normalt sätt eller om något ovanligt pågår. Som visas i artikeln på länken nedan kan du sortera kreditkortsdata med hjälp av en k-means-klustringsalgoritm och tilldela varje transaktion till ett kluster utifrån hur avvikande den verkar vara. Därefter kan du utvärdera de mest riskfyllda klustren för att hitta bedrägliga respektive legitima transaktioner.
[Referens](https://ijariie.com/manuscript/4783)

### Förmögenhetsförvaltning

Inom förmögenhetsförvaltning hanterar en person eller ett företag investeringar på sina kunders vägnar. Uppdraget är att bevara och öka förmögenheten på lång sikt, så det är viktigt att välja investeringar som ger god avkastning.

Ett sätt att utvärdera hur en viss investering presterar är att använda statistisk regression. [Linjär regression](../../2-Regression/1-Tools/README.md) är ett värdefullt verktyg för att förstå hur en fond presterar i förhållande till ett jämförelseindex. Vi kan också avgöra om regressionsresultaten är statistiskt signifikanta, eller hur mycket de skulle påverka en kunds investeringar. Du kan även utöka analysen med multipel regression, där ytterligare riskfaktorer kan tas med i beräkningen. Se artikeln nedan om utvärdering av fondresultat med regression för ett exempel på hur detta fungerar för en viss fond.
[Referens](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Utbildning

Utbildningssektorn är också ett mycket intressant område där ML kan tillämpas. Det finns intressanta problem att ta itu med, till exempel att upptäcka fusk på prov eller i uppsatser, eller att hantera avsiktlig eller oavsiktlig partiskhet vid rättning.

### Förutsäga elevers beteende

[Coursera](https://www.coursera.org/), en leverantör av öppna onlinekurser, har en utmärkt teknikblogg där de diskuterar många tekniska beslut. I den här fallstudien ritade de en regressionslinje för att undersöka eventuella samband mellan ett lågt NPS (Net Promoter Score) -betyg och om eleverna fullföljde kursen eller hoppade av.
[Referens](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Motverka partiskhet

[Grammarly](https://grammarly.com), en skrivassistent som kontrollerar stavfel och grammatiska fel, använder avancerade [system för naturlig språkbehandling](../../6-NLP/README.md) i sina produkter. De publicerade en intressant fallstudie på sin teknikblogg om hur de hanterade könsbias i maskininlärning, något du lärde dig om i vår [introduktionslektion om rättvisa](../../1-Introduction/3-fairness/README.md).
[Referens](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Detaljhandel

Detaljhandeln kan definitivt dra nytta av ML, allt från att skapa en bättre kundresa till att lagerhålla varor på ett optimalt sätt.

### Anpassa kundresan

På Wayfair, ett företag som säljer heminredning som möbler, är det mycket viktigt att hjälpa kunderna att hitta rätt produkter utifrån deras smak och behov. I den här artikeln beskriver företagets ingenjörer hur de använder ML och NLP för att ”visa kunderna rätt resultat”. Deras Query Intent Engine har framför allt byggts för att använda entitetsutvinning, klassifikatorträning, utvinning av egenskaper och åsikter samt sentimentmärkning av kundrecensioner. Det här är ett klassiskt exempel på hur NLP används inom näthandel.
[Referens](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Lagerhantering

Innovativa och flexibla företag som [StitchFix](https://stitchfix.com), en prenumerationstjänst som skickar kläder till konsumenter, förlitar sig i hög grad på ML för rekommendationer och lagerhantering. Deras stylister samarbetar faktiskt med sina inköpsteam: ”en av våra dataforskare experimenterade med en genetisk algoritm och tillämpade den på kläder för att förutsäga vilket plagg som skulle bli en framgång, trots att det ännu inte finns. Vi tog det till inköpsteamet, som nu kan använda det som ett verktyg.”
[Referens](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Hälso- och sjukvård

Hälso- och sjukvårdssektorn kan använda ML för att effektivisera forskningsuppgifter och lösa logistiska problem, som återinläggning av patienter eller att hindra sjukdomar från att spridas.

### Hantera kliniska prövningar

Toxicitet i kliniska prövningar är ett stort bekymmer för läkemedelstillverkare. Hur hög toxicitet är acceptabel? I den här studien ledde analys av olika metoder för kliniska prövningar till att en ny metod utvecklades för att förutsäga sannolikheten för olika utfall av kliniska prövningar. De kunde särskilt använda random forest för att skapa en [klassifikator](../../4-Classification/README.md) som kan skilja mellan läkemedelsgrupper.
[Referens](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Hantera återinläggningar på sjukhus

Sjukhusvård är dyr, särskilt när patienter måste läggas in igen. Den här artikeln handlar om ett företag som använder ML för att förutsäga risken för återinläggning med hjälp av [klustrings](../../5-Clustering/README.md) algoritmer. Klustren hjälper analytiker att ”upptäcka grupper av återinläggningar som kan ha en gemensam orsak”.
[Referens](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Sjukdomshantering

Under covid-19-pandemin jämförde forskare SIR-, linjära regressions-, logistiska funktions- och ARIMA-modeller för att förutsäga antalet fall.
[Referens](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ekologi och grön teknik

Naturen och ekologin består av många känsliga system där samspelet mellan djur och natur står i fokus. Det är viktigt att kunna mäta dessa system noggrant och agera på rätt sätt om något händer, till exempel en skogsbrand eller en minskning av djurpopulationen.

### Skogsförvaltning

Du har lärt dig om [förstärkningsinlärning](../../8-Reinforcement/README.md) i tidigare lektioner. Det kan vara mycket användbart när man försöker förutsäga mönster i naturen. Det kan i synnerhet användas för att följa ekologiska problem som skogsbränder och spridning av invasiva arter. I Kanada använde en grupp forskare förstärkningsinlärning för att skapa modeller av skogsbrandsförlopp utifrån satellitbilder. Med hjälp av en innovativ ”rumsligt spridande process (SSP)” såg de skogsbranden som ”agenten i varje cell i landskapet”. ”De handlingar som branden kan utföra från en plats vid en viss tidpunkt är att sprida sig norrut, söderut, österut eller västerut, eller att inte sprida sig alls.”

Den här metoden vänder på det vanliga upplägget för RL, eftersom dynamiken i den motsvarande Markovbeslutsprocessen (MDP) är en känd funktion för den omedelbara spridningen av skogsbränder.” Läs mer om de klassiska algoritmer som gruppen använde via länken nedan.
[Referens](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Rörelsedetektering av djur

Även om djupinlärning har revolutionerat visuell spårning av djurs rörelser (kan du skapa din egen [spårning av isbjörnar](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) här), har klassisk ML fortfarande en plats i den här uppgiften.

Sensorer för att spåra lantbruksdjurs rörelser och IoT använder den här typen av visuell bearbetning, men enklare ML-tekniker är användbara för att förbehandla data. I den här artikeln övervakades och analyserades till exempel fårens kroppsställningar med olika klassifikatoralgoritmer. Du kanske känner igen ROC-kurvan på sidan 335.
[Referens](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energihantering
  
I våra lektioner om [tidsserieprognoser](../../7-TimeSeries/README.md)tog vi upp idén med smarta parkeringsautomater som kan generera intäkter åt en stad genom att förstå utbud och efterfrågan. Den här artikeln beskriver i detalj hur klustring, regression och tidsserieprognoser kombinerades för att förutsäga framtida energianvändning i Irland utifrån smarta elmätare.
[Referens](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Försäkring

Försäkringssektorn är ytterligare en sektor som använder ML för att konstruera och optimera hållbara finansiella modeller och försäkringsmatematiska modeller. 

### Volatilitetshantering

MetLife, ett livförsäkringsbolag, är öppna med hur de analyserar och begränsar volatiliteten i sina finansiella modeller. I den här artikeln ser du visualiseringar av binär och ordinal klassificering. Du får också se visualiseringar av prognoser.
[Referens](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (arkiverad kopia)

## 🎨 Konst, kultur och litteratur

Inom konsten, till exempel journalistiken, finns det många intressanta problem. Att upptäcka falska nyheter är ett stort problem, eftersom det har visat sig påverka människors åsikter och till och med kunna störta demokratier. Museer kan också dra nytta av ML för allt från att hitta samband mellan föremål till resursplanering.

### Upptäckt av falska nyheter

Att upptäcka falska nyheter har blivit en katt-och-råtta-lek i dagens medier. I den här artikeln föreslår forskarna att ett system som kombinerar flera av de ML-tekniker vi har studerat kan testas, varefter den bästa modellen kan tas i bruk: ”Systemet bygger på naturlig språkbehandling för att extrahera egenskaper ur data. Dessa egenskaper används sedan för att träna maskininlärningsklassifikatorer som Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD)och logistisk regression(LR)."
[Referens](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

Den här artikeln visar hur kombinationen av olika ML-områden kan ge intressanta resultat som kan bidra till att stoppa falska nyheter från att spridas och orsaka verklig skada. I det här fallet var utgångspunkten spridningen av rykten om covidbehandlingar som ledde till våldsamma upplopp.

### ML på museer

Museer står inför en AI-revolution där det blir lättare att katalogisera och digitalisera samlingar och hitta samband mellan föremål i takt med att tekniken utvecklas. Projekt som [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) bidrar till att låsa upp hemligheterna i otillgängliga samlingar som Vatikanarkivet. Men även museernas verksamhet har nytta av ML-modeller.

Art Institute of Chicago har till exempel byggt modeller för att förutsäga vad publiken är intresserad av och när den kommer att besöka utställningar. Målet är att skapa personliga och optimerade besöksupplevelser varje gång någon besöker museet. ”Under räkenskapsåret 2017 förutsade modellen besökarantal och biljettintäkter med en träffsäkerhet på 99 procent, säger Andrew Simnick, senior vice president vid Art Institute.”
[Referens](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marknadsföring

### Kundsegmentering

De mest effektiva marknadsföringsstrategierna riktar sig till kunder på olika sätt utifrån olika grupperingar. Klusteranalys kan hjälpa till att identifiera kundgrupper för mer målinriktad marknadsföring. Läs mer i den här [översikten över klusteranalys inom marknadsföring](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Utmaning

Identifiera en annan sektor som har nytta av några av teknikerna du lärt dig i den här läroplanen och ta reda på hur den använder ML.

## [Efterkunskapstest](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Repetition och självstudier

Wayfairs data science-team har flera intressanta videor om hur de använder ML på företaget. Det är värt att [ta en titt](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Uppgift

[En skattjakt efter ML](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->