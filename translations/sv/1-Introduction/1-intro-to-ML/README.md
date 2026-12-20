# Introduktion till maskininlärning

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML för nybörjare – Introduktion till maskininlärning för nybörjare](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klicka på bilden ovan för att se en kort video som går igenom lektionen.

Välkommen till den här kursen om klassisk maskininlärning för nybörjare! Oavsett om du är helt ny inom ämnet eller en erfaren ML-utövare som vill fräscha upp kunskaperna inom ett område är vi glada att du är med! Vi vill skapa en välkomnande startpunkt för dina ML-studier och tar gärna emot, besvarar och införlivar din [feedback](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introduktion till ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klicka på bilden ovan för en video där John Guttag från MIT introducerar maskininlärning

---
## Kom igång med maskininlärning

Innan du börjar med den här läroplanen behöver du konfigurera datorn så att den är redo att köra notebooks lokalt.

- **Konfigurera datorn med hjälp av de här videorna**. Använd följande länkar för att lära dig [installera Python](https://youtu.be/CXZYvNRIAKM) på ditt system och [konfigurera en textredigerare](https://youtu.be/EU8eayHWoZg) för utveckling.
- **Lär dig Python**. Vi rekommenderar också att du har grundläggande kunskaper i [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), ett programmeringsspråk som är användbart för dataforskare och som vi använder i den här kursen.
- **Lär dig Node.js och JavaScript**. Vi använder också JavaScript några gånger i den här kursen när vi bygger webbappar, så du behöver ha [node](https://nodejs.org) och [npm](https://www.npmjs.com/) installerade, samt [Visual Studio Code](https://code.visualstudio.com/) tillgängligt för utveckling i både Python och JavaScript.
- **Skapa ett GitHub-konto**. Eftersom du hittade oss här på [GitHub](https://github.com)kanske du redan har ett konto, men om inte, skapa ett och forka sedan den här läroplanen för att använda den på egen hand. (Ge oss gärna en stjärna också 😊)
- **Utforska Scikit-learn**. Bekanta dig med [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), en uppsättning ML-bibliotek som vi hänvisar till i de här lektionerna.

---
## Vad är maskininlärning?

Begreppet ”maskininlärning” är ett av dagens mest populära och ofta använda begrepp. Om du har någon form av teknikkunskap, oavsett vilket område du arbetar inom, är det ganska troligt att du har hört begreppet åtminstone en gång. Men för de flesta är mekanismerna bakom maskininlärning ett mysterium. För den som är nybörjare inom maskininlärning kan ämnet ibland kännas överväldigande. Därför är det viktigt att förstå vad maskininlärning faktiskt är och lära sig om det steg för steg genom praktiska exempel.

---
## Hypekurvan

![hypekurva för ML](../../../../translated_images/sv/hype.07183d711a17aafe.webp)

> Google Trends visar den senaste ”hypekurvan” för termen ”maskininlärning”

---
## Ett mystiskt universum

Vi lever i ett universum fullt av fascinerande mysterier. Stora forskare som Stephen Hawking, Albert Einstein och många fler har ägnat sina liv åt att söka efter meningsfull information som avslöjar mysterierna i världen omkring oss. Detta är en del av människans natur: ett människobarn lär sig nya saker och upptäcker hur världen är uppbyggd, år efter år, medan det växer upp till vuxen ålder.

---
## Barnets hjärna

Ett barns hjärna och sinnen uppfattar fakta om omgivningen och lär sig gradvis livets dolda mönster. Dessa hjälper barnet att utforma logiska regler för att identifiera de mönster det har lärt sig. Den mänskliga hjärnans inlärningsprocess gör människan till den mest avancerade levande varelsen i världen. Genom att hela tiden lära oss genom att upptäcka dolda mönster och sedan utveckla nya idéer utifrån dem kan vi bli bättre och bättre under hela livet. Denna inlärningsförmåga och utvecklingskapacitet hänger samman med ett begrepp som kallas [hjärnplasticitet](https://www.simplypsychology.org/brain-plasticity.html). Ytligt sett kan vi dra några motiverande paralleller mellan den mänskliga hjärnans inlärningsprocess och begreppen inom maskininlärning.

---
## Den mänskliga hjärnan

Den [mänskliga hjärnan](https://www.livescience.com/29365-human-brain.html) uppfattar saker från den verkliga världen, bearbetar den uppfattade informationen, fattar rationella beslut och utför vissa handlingar utifrån omständigheterna. Detta är vad vi kallar att bete sig intelligent. När vi programmerar en maskin att efterlikna den intelligenta beteendeprocessen kallas det artificiell intelligens (AI).

---
## Några begrepp

Även om begreppen kan förväxlas är maskininlärning (ML) en viktig delmängd av artificiell intelligens. **ML handlar om att använda specialiserade algoritmer för att hitta meningsfull information och upptäcka dolda mönster i uppfattade data, som underlag för rationella beslut**.

---
## AI, ML, djupinlärning

![AI, ML, djupinlärning, datavetenskap](../../../../translated_images/sv/ai-ml-ds.537ea441b124ebf6.webp)

> Ett diagram som visar sambanden mellan AI, ML, djupinlärning och datavetenskap. Infografik av [Jen Looper](https://twitter.com/jenlooper) inspirerad av [den här bilden](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Begrepp som tas upp

I den här läroplanen går vi bara igenom de grundläggande begrepp inom maskininlärning som en nybörjare behöver känna till. Vi går igenom det vi kallar ”klassisk maskininlärning”, främst med Scikit-learn, ett utmärkt bibliotek som många studenter använder för att lära sig grunderna. För att förstå bredare begrepp inom artificiell intelligens eller djupinlärning är gedigna grundkunskaper i maskininlärning oumbärliga, och därför vill vi erbjuda dem här.

---
## I den här kursen får du lära dig:

- grundläggande begrepp inom maskininlärning
- ML:s historia
- ML och rättvisa
- ML-tekniker för regression
- ML-tekniker för klassificering
- ML-tekniker för klustring
- ML-tekniker för naturlig språkbehandling
- ML-tekniker för tidsserieprognoser
- förstärkningsinlärning
- tillämpningar av ML i verkligheten

---
## Vad vi inte kommer att gå igenom

- djupinlärning
- neurala nätverk
- AI

För att skapa en bättre lärandeupplevelse undviker vi komplexiteten hos neurala nätverk, ”djupinlärning” – modellbygge i många lager med neurala nätverk – och AI, som vi går igenom i en annan läroplan. Vi kommer också att erbjuda en läroplan i datavetenskap framöver, med fokus på den delen av detta större område.

---
## Varför studera maskininlärning?

Ur ett systemperspektiv definieras maskininlärning som skapandet av automatiserade system som kan lära sig dolda mönster från data för att bidra till intelligenta beslut.

Den här tanken är löst inspirerad av hur den mänskliga hjärnan lär sig vissa saker utifrån data som den uppfattar från omvärlden.

✅ Fundera en stund på varför ett företag skulle vilja använda maskininlärningsstrategier i stället för att skapa en regelbaserad motor med hårdkodade regler.

---
## Därför är datakvalitet viktig

Data av hög kvalitet förbättrar modellens prestanda. Data av låg kvalitet eller brusiga data kan leda till felaktiga förutsägelser, även när avancerade maskininlärningsalgoritmer används.

---
## Tillämpningar av maskininlärning

Tillämpningar av maskininlärning finns nu nästan överallt och är lika utbredda som de data som flödar genom våra samhällen och genereras av våra smarta telefoner, uppkopplade enheter och andra system. Med tanke på den enorma potentialen hos de senaste maskininlärningsalgoritmerna har forskare undersökt deras förmåga att lösa multidimensionella och tvärvetenskapliga problem från verkligheten, med mycket positiva resultat.

---
## Exempel på tillämpad ML

**Du kan använda maskininlärning på många sätt**:

- Förutsäga sannolikheten för sjukdom utifrån en patients sjukdomshistoria eller journaler.
- Använda väderdata för att förutsäga väderhändelser.
- Förstå sentimentet i en text.
- Upptäcka falska nyheter för att stoppa spridningen av propaganda.

Finans, ekonomi, geovetenskap, rymdforskning, biomedicinsk teknik, kognitionsvetenskap och till och med humaniora har anpassat maskininlärning för att lösa de krävande och databehandlingstunga problemen inom sina områden.

---
## Slutsats

Maskininlärning automatiserar processen att upptäcka mönster genom att hitta meningsfulla insikter i data från verkligheten eller genererade data. Tekniken har visat sig vara mycket värdefull inom bland annat affärsverksamhet, hälsa och finans.

Inom en nära framtid kommer det att vara nödvändigt för människor inom alla områden att förstå grunderna i maskininlärning, eftersom tekniken används så brett.

---
# 🚀 Utmaning

Skissa, på papper eller med en app online som [Excalidraw](https://excalidraw.com/), din förståelse av skillnaderna mellan AI, ML, djupinlärning och datavetenskap. Lägg till några exempel på problem som var och en av dessa tekniker är bra på att lösa.

# [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Repetition och självstudier

Följ den här om du vill lära dig mer om hur du kan arbeta med ML-algoritmer i molnet [Lärväg](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Gå en [lärväg](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) om grunderna i ML.

---
# Uppgift

[Kom igång](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->