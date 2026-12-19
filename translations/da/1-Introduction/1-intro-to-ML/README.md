# Introduktion til maskinlæring

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML for begyndere – Introduktion til maskinlæring for begyndere](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klik på billedet ovenfor for at se en kort video, der gennemgår denne lektion.

Velkommen til dette kursus i klassisk maskinlæring for begyndere! Uanset om du er helt ny inden for emnet eller en erfaren ML-praktiker, der gerne vil genopfriske et område, er vi glade for, at du er med! Vi vil skabe et venligt afsæt for dine ML-studier og vil gerne evaluere, svare på og indarbejde din [feedback](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introduktion til ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klik på billedet ovenfor for at se en video, hvor John Guttag fra MIT introducerer maskinlæring

---
## Kom godt i gang med maskinlæring

Før du begynder på dette pensum, skal du konfigurere din computer, så den er klar til at køre notebooks lokalt.

- **Konfigurer din computer med disse videoer**. Brug følgende links til at lære [hvordan du installerer Python](https://youtu.be/CXZYvNRIAKM) på dit system og [konfigurerer en teksteditor](https://youtu.be/EU8eayHWoZg) til udvikling.
- **Lær Python**. Det anbefales også, at du har en grundlæggende forståelse af [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), et programmeringssprog, der er nyttigt for dataforskere, og som vi bruger på dette kursus.
- **Lær Node.js og JavaScript**. Vi bruger også JavaScript et par gange på dette kursus, når vi bygger webapps, så du skal have [node](https://nodejs.org) og [npm](https://www.npmjs.com/) installeret samt [Visual Studio Code](https://code.visualstudio.com/) til rådighed til udvikling med både Python og JavaScript.
- **Opret en GitHub-konto**. Da du fandt os her på [GitHub](https://github.com), har du måske allerede en konto. Hvis ikke, skal du oprette en og derefter forke dette pensum, så du kan bruge det selv. (Du må også gerne give os en stjerne 😊)
- **Udforsk Scikit-learn**. Bliv fortrolig med [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), et sæt ML-biblioteker, som vi henviser til i disse lektioner.

---
## Hvad er maskinlæring?

Udtrykket 'maskinlæring' er et af nutidens mest populære og hyppigst anvendte udtryk. Hvis du har en vis fortrolighed med teknologi, uanset hvilket område du arbejder inden for, er der en ganske stor sandsynlighed for, at du har hørt udtrykket mindst én gang. Maskinlæringens mekanismer er dog et mysterium for de fleste. For en nybegynder inden for maskinlæring kan emnet nogle gange virke overvældende. Derfor er det vigtigt at forstå, hvad maskinlæring egentlig er, og lære om det trin for trin gennem praktiske eksempler.

---
## Hypekurven

![hypekurve for ML](../../../../translated_images/da/hype.07183d711a17aafe.webp)

> Google Trends viser den seneste 'hypekurve' for udtrykket 'maskinlæring'

---
## Et mystisk univers

Vi lever i et univers fuldt af fascinerende mysterier. Store forskere som Stephen Hawking, Albert Einstein og mange andre har viet deres liv til at søge efter meningsfuld information, der afdækker mysterierne i verden omkring os. Dette er et grundvilkår for menneskers læring: Et menneskebarn lærer nye ting og afdækker verdens struktur år for år, mens det vokser op og bliver voksent.

---
## Barnets hjerne

Et barns hjerne og sanser opfatter fakta om omgivelserne og lærer gradvist livets skjulte mønstre, som hjælper barnet med at udforme logiske regler til at genkende indlærte mønstre. Menneskehjernens læringsproces gør mennesket til det mest sofistikerede levende væsen i verden. Ved løbende at lære gennem opdagelse af skjulte mønstre og derefter nytænke ud fra disse mønstre kan vi blive bedre og bedre gennem hele livet. Denne indlæringsevne og evne til udvikling hænger sammen med et begreb, der kaldes [hjernens plasticitet](https://www.simplypsychology.org/brain-plasticity.html). På overfladen kan vi drage nogle motiverende paralleller mellem menneskehjernens læringsproces og begreberne inden for maskinlæring.

---
## Den menneskelige hjerne

Den [menneskelige hjerne](https://www.livescience.com/29365-human-brain.html) opfatter ting fra den virkelige verden, behandler de opfattede oplysninger, træffer rationelle beslutninger og udfører bestemte handlinger ud fra omstændighederne. Det er det, vi kalder intelligent adfærd. Når vi programmerer en efterligning af den intelligente adfærdsproces i en maskine, kaldes det kunstig intelligens (AI).

---
## Nogle fagudtryk

Selvom begreberne kan forveksles, er maskinlæring (ML) en vigtig delmængde af kunstig intelligens. **ML handler om at bruge specialiserede algoritmer til at finde meningsfuld information og skjulte mønstre i de opfattede data for at understøtte den rationelle beslutningsproces**.

---
## AI, ML, Deep Learning

![AI, ML, deep learning, datavidenskab](../../../../translated_images/da/ai-ml-ds.537ea441b124ebf6.webp)

> Et diagram, der viser relationerne mellem AI, ML, deep learning og datavidenskab. Infografik af [Jen Looper](https://twitter.com/jenlooper) inspireret af [denne grafik](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Begreber, vi kommer ind på

I dette pensum gennemgår vi kun de grundlæggende begreber inden for maskinlæring, som en nybegynder bør kende. Vi gennemgår det, vi kalder 'klassisk maskinlæring', primært ved hjælp af Scikit-learn, et fremragende bibliotek, som mange studerende bruger til at lære det grundlæggende. En solid grundlæggende viden om maskinlæring er uundværlig for at forstå bredere begreber inden for kunstig intelligens eller deep learning, og derfor vil vi gerne tilbyde den her.

---
## På dette kursus lærer du om:

- grundlæggende begreber inden for maskinlæring
- ML's historie
- ML og retfærdighed
- ML-teknikker til regression
- ML-teknikker til klassifikation
- ML-teknikker til klyngedannelse
- ML-teknikker til behandling af naturligt sprog
- ML-teknikker til tidsserieprognoser
- forstærkningslæring
- anvendelser af ML i den virkelige verden

---
## Det kommer vi ikke ind på

- deep learning
- neurale netværk
- AI

For at gøre læringsoplevelsen bedre undgår vi de komplicerede aspekter af neurale netværk, 'deep learning' – opbygning af modeller med mange lag ved hjælp af neurale netværk – og AI, som vi vil gennemgå i et andet pensum. Vi tilbyder også snart et pensum i datavidenskab, der fokuserer på denne del af det bredere fagområde.

---
## Hvorfor studere maskinlæring?

Set fra et systemperspektiv defineres maskinlæring som udvikling af automatiserede systemer, der kan lære skjulte mønstre fra data for at understøtte intelligente beslutninger.

Denne motivation er løst inspireret af, hvordan den menneskelige hjerne lærer bestemte ting ud fra de data, den opfatter fra omverdenen.

✅ Tænk et øjeblik over, hvorfor en virksomhed ville ønske at bruge strategier baseret på maskinlæring i stedet for at oprette en motor med fastkodede regler.

---
## Hvorfor datakvalitet er vigtig

Data af høj kvalitet forbedrer modellens ydeevne. Data af dårlig kvalitet eller med meget støj kan føre til unøjagtige forudsigelser, selv når der bruges avancerede maskinlæringsalgoritmer.

---
## Anvendelser af maskinlæring

Maskinlæring anvendes nu næsten overalt og er lige så udbredt som de data, der strømmer gennem vores samfund og genereres af vores smartphones, tilsluttede enheder og andre systemer. I betragtning af det enorme potentiale i de nyeste maskinlæringsalgoritmer har forskere undersøgt deres evne til at løse multidimensionelle og tværfaglige problemer fra virkeligheden med meget positive resultater.

---
## Eksempler på anvendt ML

**Du kan bruge maskinlæring på mange måder**:

- Til at forudsige sandsynligheden for sygdom ud fra en patients sygehistorik eller journaler.
- Til at udnytte vejrdata til at forudsige vejrhændelser.
- Til at forstå holdningen i en tekst.
- Til at opdage falske nyheder og standse spredningen af propaganda.

Finans, økonomi, geovidenskab, rumforskning, biomedicinsk teknik, kognitionsvidenskab og endda humanistiske fag har taget maskinlæring til sig for at løse de krævende, databehandlingstunge problemer inden for deres områder.

---
## Konklusion

Maskinlæring automatiserer processen med at opdage mønstre ved at finde meningsfuld indsigt i data fra den virkelige verden eller genererede data. Den har vist sig at være meget værdifuld inden for blandt andet erhvervsliv, sundhed og finans.

I den nærmeste fremtid bliver det nødvendigt for folk inden for alle fagområder at forstå det grundlæggende i maskinlæring på grund af dens udbredte anvendelse.

---
# 🚀 Udfordring

Tegn på papir eller i en onlineapp som [Excalidraw](https://excalidraw.com/), hvordan du forstår forskellene mellem AI, ML, deep learning og datavidenskab. Tilføj nogle idéer til problemer, som hver af disse teknikker egner sig godt til at løse.

# [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Gennemgang og selvstudium

Følg denne vejledning for at lære mere om, hvordan du kan arbejde med ML-algoritmer i skyen [Læringssti](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Tag en [Læringssti](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) om det grundlæggende i ML.

---
# Opgave

[Kom godt i gang](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->