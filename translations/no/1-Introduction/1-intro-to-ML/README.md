# Introduksjon til maskinlæring

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Maskinlæring for nybegynnere – introduksjon til maskinlæring for nybegynnere](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klikk på bildet ovenfor for å se en kort video der denne leksjonen gjennomgås.

Velkommen til dette kurset i klassisk maskinlæring for nybegynnere! Enten du er helt ny på dette området eller en erfaren ML-utøver som ønsker å friske opp kunnskapen, er vi glade for at du blir med! Vi vil skape et inkluderende utgangspunkt for studiene dine i ML, og tar gjerne imot tilbakemeldingene dine, svarer på dem og innarbeider dem [tilbakemelding](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Introduksjon til ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klikk på bildet ovenfor for å se en video der John Guttag fra MIT introduserer maskinlæring

---
## Kom i gang med maskinlæring

Før du begynner på dette læreplanopplegget, må du sette opp datamaskinen slik at du kan kjøre notatbøker lokalt.

- **Sett opp maskinen din med disse videoene**. Bruk følgende lenker for å lære [hvordan du installerer Python](https://youtu.be/CXZYvNRIAKM) på systemet ditt og [setter opp et tekstredigeringsprogram](https://youtu.be/EU8eayHWoZg) til utvikling.
- **Lær Python**. Det anbefales også at du har en grunnleggende forståelse av [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), et programmeringsspråk som er nyttig for dataforskere, og som vi bruker i dette kurset.
- **Lær Node.js og JavaScript**. Vi bruker også JavaScript noen ganger i dette kurset når vi bygger nettapper, så du må ha [node](https://nodejs.org) og [npm](https://www.npmjs.com/) installert, og [Visual Studio Code](https://code.visualstudio.com/) tilgjengelig for utvikling med både Python og JavaScript.
- **Opprett en GitHub-konto**. Siden du fant oss her på [GitHub](https://github.com), har du kanskje allerede en konto. Hvis ikke, oppretter du en og lager deretter en fork av dette læreplanopplegget, slik at du kan bruke det selv. (Gi oss gjerne også en stjerne 😊)
- **Utforsk Scikit-learn**. Gjør deg kjent med [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), et sett med ML-biblioteker som vi viser til i disse leksjonene.

---
## Hva er maskinlæring?

Begrepet «maskinlæring» er et av dagens mest populære og mest brukte begreper. Hvis du kjenner til teknologi på noen måte, uansett hvilket område du jobber innenfor, er det ganske sannsynlig at du har hørt dette begrepet minst én gang. Mekanismene bak maskinlæring er imidlertid et mysterium for de fleste. For en nybegynner innen maskinlæring kan emnet noen ganger virke overveldende. Derfor er det viktig å forstå hva maskinlæring faktisk er, og å lære om det trinn for trinn gjennom praktiske eksempler.

---
## Hypekurven

![hypekurve for ML](../../../../translated_images/no/hype.07183d711a17aafe.webp)

> Google Trends viser den nylige «hypekurven» for begrepet «maskinlæring»

---
## Et mystisk univers

Vi lever i et univers fullt av fascinerende mysterier. Store forskere som Stephen Hawking, Albert Einstein og mange andre har viet livet sitt til å lete etter meningsfull informasjon som avdekker mysteriene i verden rundt oss. Dette er en del av det å være menneske: Et menneskebarn lærer nye ting og avdekker strukturen i sin egen verden år for år, etter hvert som det vokser opp.

---
## Barnets hjerne

Et barns hjerne og sanser oppfatter omgivelsene og lærer gradvis livets skjulte mønstre. Dette hjelper barnet med å utforme logiske regler for å identifisere mønstre det har lært. Læringsprosessen i menneskehjernen gjør mennesket til den mest avanserte levende skapningen på jorden. Ved stadig å lære gjennom å oppdage skjulte mønstre og deretter finne nye måter å bruke dem på, kan vi bli stadig bedre gjennom hele livet. Denne læringsevnen og evnen til utvikling henger sammen med et begrep som kalles [hjernens plastisitet](https://www.simplypsychology.org/brain-plasticity.html). Ved første øyekast kan vi trekke noen motiverende paralleller mellom læringsprosessen i menneskehjernen og begrepene innen maskinlæring.

---
## Menneskehjernen

Den [menneskelige hjernen](https://www.livescience.com/29365-human-brain.html) oppfatter ting fra den virkelige verden, behandler informasjonen den oppfatter, tar rasjonelle beslutninger og utfører bestemte handlinger ut fra omstendighetene. Dette kaller vi intelligent atferd. Når vi programmerer en maskin til å etterligne denne intelligente atferdsprosessen, kalles det kunstig intelligens (KI).

---
## Noen begreper

Selv om begrepene kan forveksles, er maskinlæring (ML) en viktig delmengde av kunstig intelligens. **ML handler om å bruke spesialiserte algoritmer til å hente ut meningsfull informasjon og finne skjulte mønstre i data som er samlet inn, for å underbygge den rasjonelle beslutningsprosessen**.

---
## KI, ML, dyp læring

![KI, ML, dyp læring, datavitenskap](../../../../translated_images/no/ai-ml-ds.537ea441b124ebf6.webp)

> Et diagram som viser sammenhengen mellom KI, ML, dyp læring og datavitenskap. Infografikk av [Jen Looper](https://twitter.com/jenlooper) inspirert av [denne illustrasjonen](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Begreper vi skal gå gjennom

I dette læreplanopplegget skal vi bare gå gjennom de grunnleggende begrepene innen maskinlæring som nybegynnere må kjenne til. Vi tar for oss det vi kaller «klassisk maskinlæring», hovedsakelig ved hjelp av Scikit-learn, et utmerket bibliotek som mange studenter bruker for å lære det grunnleggende. For å forstå bredere begreper innen kunstig intelligens eller dyp læring er et solid grunnlag i maskinlæring helt avgjørende, og derfor ønsker vi å tilby dette her.

---
## I dette kurset lærer du om:

- grunnleggende begreper innen maskinlæring
- MLs historie
- ML og rettferdighet
- ML-teknikker for regresjon
- ML-teknikker for klassifisering
- ML-teknikker for klyngedannelse
- ML-teknikker for naturlig språkbehandling
- ML-teknikker for tidsserieprognoser
- forsterkende læring
- praktiske bruksområder for ML

---
## Dette går vi ikke gjennom

- dyp læring
- nevrale nettverk
- KI

For å gjøre læringen bedre skal vi unngå kompleksiteten ved nevrale nettverk, «dyp læring» – bygging av modeller med mange lag ved hjelp av nevrale nettverk – og KI, som vi tar for oss i et annet læreplanopplegg. Vi kommer også til å tilby et læreplanopplegg om datavitenskap, som fokuserer på denne delen av det større fagfeltet.

---
## Hvorfor studere maskinlæring?

Fra et systemperspektiv defineres maskinlæring som utvikling av automatiserte systemer som kan lære skjulte mønstre fra data for å bidra til intelligente beslutninger.

Denne motivasjonen er løst inspirert av hvordan menneskehjernen lærer enkelte ting basert på dataene den oppfatter fra omverdenen.

✅ Tenk et øyeblikk på hvorfor en bedrift kan ønske å bruke maskinlæringsstrategier i stedet for å lage en motor med hardkodede regler.

---
## Hvorfor datakvalitet er viktig

Data av høy kvalitet forbedrer modellens ytelse. Dårlige eller støyfulle data kan føre til unøyaktige prediksjoner, selv når avanserte maskinlæringsalgoritmer brukes.

---
## Bruksområder for maskinlæring

Maskinlæring brukes nå nesten overalt, og er like utbredt som dataene som strømmer rundt i samfunnet vårt og genereres av smarttelefonene våre, tilkoblede enheter og andre systemer. Forskere har utforsket potensialet til toppmoderne maskinlæringsalgoritmer for å løse virkelige problemer på tvers av flere dimensjoner og fagområder, med svært gode resultater.

---
## Eksempler på anvendt ML

**Du kan bruke maskinlæring på mange måter**:

- Til å forutsi sannsynligheten for sykdom ut fra en pasients sykehistorie eller journaler.
- Til å bruke værdata for å forutsi værhendelser.
- Til å forstå meningsinnholdet i en tekst.
- Til å oppdage falske nyheter og stanse spredningen av propaganda.

Finans, økonomi, geovitenskap, romforskning, biomedisinsk ingeniørvitenskap, kognitiv vitenskap og til og med humanistiske fag har tatt i bruk maskinlæring for å løse krevende problemer innenfor sine fagområder, som innebærer omfattende databehandling.

---
## Konklusjon

Maskinlæring automatiserer prosessen med å oppdage mønstre ved å hente ut meningsfull innsikt fra data fra den virkelige verden eller genererte data. Teknologien har vist seg å være svært verdifull innen blant annet næringsliv, helse og finans.

I nær fremtid blir det nødvendig for folk innen alle fagområder å forstå det grunnleggende innen maskinlæring, siden teknologien tas i bruk stadig flere steder.

---
# 🚀 Utfordring

Lag en skisse, på papir eller ved hjelp av en nettapp som [Excalidraw](https://excalidraw.com/), av hvordan du forstår forskjellene mellom KI, ML, dyp læring og datavitenskap. Legg til noen ideer om hvilke problemer hver av disse teknikkene egner seg godt til å løse.

# [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Gjennomgang og selvstudium

Hvis du vil lære mer om hvordan du kan arbeide med ML-algoritmer i skyen, følger du denne [læringsstien](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Ta en [læringssti](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) om det grunnleggende innen ML.

---
# Oppgave

[Kom i gang](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->