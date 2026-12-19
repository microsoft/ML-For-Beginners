# Oversettelse og sentimentanalyse med ML

I de forrige leksjonene lærte du hvordan du bygger en enkel bot ved hjelp av `TextBlob`, et bibliotek som bruker ML i bakgrunnen til å utføre grunnleggende NLP-oppgaver, for eksempel uttrekking av substantivfraser. En annen viktig utfordring innen datalingvistikk er nøyaktig _oversettelse_ av en setning fra ett talespråk eller skriftspråk til et annet.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Oversettelse er et svært vanskelig problem, og det blir enda vanskeligere av at det finnes tusenvis av språk, som alle kan ha svært ulike grammatikkregler. Én tilnærming er å konvertere de formelle grammatikkreglene for ett språk, for eksempel engelsk, til en språk-uavhengig struktur, og deretter oversette ved å konvertere tilbake til et annet språk. Denne tilnærmingen innebærer at du følger disse trinnene:

1. **Identifisering**. Identifiser eller merk ordene i kildespråket som substantiver, verb osv.
2. **Lag en oversettelse**. Lag en direkte oversettelse av hvert ord i mål språkets format.

### Eksempelsetning, fra engelsk til irsk

På «engelsk» består setningen _Jeg føler meg glad_ av tre ord i denne rekkefølgen:

- **subjekt** (jeg)
- **verb** (føler)
- **adjektiv** (glad)

På irsk har imidlertid den samme setningen en helt annen grammatisk struktur – følelser som "*glad*" eller "*trist*" uttrykkes som noe som er *på* deg.

Det engelske uttrykket `I feel happy` blir på irsk `Tá athas orm`. En *ordrett* oversettelse ville vært `Happy is upon me`.

En irsktalende som oversetter til engelsk, ville sagt `I feel happy`, ikke `Happy is upon me`, fordi vedkommende forstår betydningen av setningen, selv om ordene og setningsstrukturen er forskjellige.

Den formelle ordrekkefølgen for setningen på irsk er:

- **verb** (Tá eller is)
- **adjektiv** (áthas, eller glad)
- **subjekt** (orm, eller på meg)

## Oversettelse

Et enkelt oversettelsesprogram oversetter kanskje bare ordene og ignorerer setningsstrukturen.

✅ Hvis du har lært et andrespråk (eller et tredje eller flere språk) som voksen, kan det hende du først tenkte på morsmålet ditt, oversatte et begrep ord for ord i hodet til andrespråket og deretter sa oversettelsen høyt. Det er omtrent det enkle oversettelsesprogrammer gjør. Det er viktig å komme forbi denne fasen for å bli flytende!

Enkel oversettelse fører til dårlige (og noen ganger hysterisk morsomme) feiloversettelser: `I feel happy` oversettes ordrett til `Mise bhraitheann athas` på irsk. Det betyr (ordrett) `me feel happy` og er ikke en gyldig irsk setning. Selv om engelsk og irsk snakkes på to øyer som ligger svært nær hverandre, er de svært forskjellige språk med ulike grammatikkstrukturer.

> Du kan se noen videoer om irske språktradisjoner, for eksempel [denne](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Maskinlæringstilnærminger

Så langt har du lært om den formelle regelbaserte tilnærmingen til naturlig språkbehandling. En annen tilnærming er å se bort fra ordenes betydning og _i stedet bruke maskinlæring til å oppdage mønstre_. Dette kan fungere for oversettelse hvis du har mye tekst (et *korpus*) eller tekster (*korpora*) på både kilde- og målspråket.

Tenk for eksempel på *Stolthet og fordom*, en kjent engelsk roman skrevet av Jane Austen i 1813. Hvis du sammenligner boka på engelsk med en menneskelig oversettelse av boka til *fransk*, kan du oppdage uttrykk i den ene teksten som er _idiomatisk_ oversatt i den andre. Det skal du gjøre om litt.

For eksempel kan et engelsk uttrykk som `I have no money` oversettes ordrett til fransk og bli til `Je n'ai pas de monnaie`. «Monnaie» er en vanskelig fransk «falsk venn», siden «money» og «monnaie» ikke betyr det samme. En bedre oversettelse som et menneske kanskje ville valgt, er `Je n'ai pas d'argent`, fordi den formidler bedre at du ikke har penger (i stedet for «småpenger», som er betydningen av «monnaie»).

![monnaie](../../../../translated_images/no/monnaie.606c5fa8369d5c3b.webp)

> Bilde av [Jen Looper](https://twitter.com/jenlooper)

Hvis en ML-modell har nok menneskelige oversettelser å bygge på, kan den forbedre oversettelsesnøyaktigheten ved å identifisere vanlige mønstre i tekster som tidligere er oversatt av eksperter som behersker begge språkene.

### Valgfri øvelse – maskinoversettelse

`TextBlob.translate()` ble fjernet i TextBlob 0.18.0. De lokale sentimentøvelsene nedenfor bruker `TextBlob` og trenger ikke en oversettelsestjeneste. Hvis du vil utforske maskinoversettelse, kan du valgfritt bruke `GoogleTranslator` fra `deep-translator` biblioteket.

Direkteoversettelse er valgfritt. Hvis du har internettilgang og Google Translate er tilgjengelig, installerer du bibliotekene i det aktive Python-miljøet ditt:

```bash
python -m pip install deep-translator textblob
```

Prøv den berømte første linjen i **Stolthet og fordom**. Når du kjører dette eksemplet, sendes setningen til Googles eksterne oversettelsestjeneste. Bruk derfor bare denne publiserte teksten av Jane Austen, aldri personlig, privat eller sensitiv tekst:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate kan lage en oversettelse som denne: «C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Dette er et illustrerende eksempel, ikke et resultat fra kjøringen din; det nøyaktige resultatet kan endre seg når tjenesten oppdateres.

Sammenlign den med den franske oversettelsen fra 1932 av V. Leconte og Ch. Pressoir:

«C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.»

Versjonen fra 1932 inneholder detaljer som ikke finnes i originalsetningen. Bruk eksemplene til å vurdere hvordan oversettelsesvalg kan påvirke betydning og kontekst. Verken maskinoversettelse eller menneskelig oversettelse er alltid best.

> Hva skjer her? I bakgrunnen `GoogleTranslator` bruker Google Translate, en avansert KI som kan analysere millioner av uttrykk for å forutsi de beste formuleringene for oppgaven. Dette eksemplet krever internettilkobling, men ingen API-nøkkel. Teksten sendes til en ekstern tjeneste, så ikke bruk sensitiv eller privat tekst. Tjenestens tilgjengelighet og hastighetsbegrensninger kan påvirke øvelsen.

Hvis du ikke får tilgang til Google Translate, eller tjenesten ikke er tilgjengelig eller har nådd en hastighetsbegrensning, kan du hoppe over eksemplet og bruke de to eksemplene ovenfor. Du trenger ikke å kunne fransk eller installere et bibliotek: Den engelske setningen sier at det forventes at en velstående, ugift mann ønsker seg en kone. Teksten fra 1932 fortsetter med å beskrive hvordan naboene ser på ham som en mulig ektemann for døtrene sine. Denne konteksten hjelper deg med å diskutere betydningen, men lengden alene sier ikke noe om nøyaktighet eller tone. Tenk deretter over følgende:

- Hvilke ideer fra den engelske setningen finnes i hvert eksempel? Hvilken ekstra idé finnes i teksten fra 1932?
- Hvordan påvirker den ekstra konteksten betydning og nøyaktighet?
- Hva kan du observere om lengde og formulering? Hvilke vurderinger av den nøyaktige betydningen eller tonen krever at man kan fransk?
- Blir en oversettelse automatisk bedre av at man legger til detaljer? Hvorfor eller hvorfor ikke?

✅ Hvis direkteoversettelse er tilgjengelig, kan du prøve noen flere setninger. Sammenlign resultatene med eksemplene, og diskuter når ulike oversettelsesvalg kan være nyttige.

## Sentimentanalyse

Et annet område der maskinlæring kan fungere svært godt, er sentimentanalyse. En ikke-ML-basert tilnærming til sentiment er å identifisere ord og uttrykk som er «positive» og «negative». Når du så får en ny tekst, beregner du den samlede verdien av de positive, negative og nøytrale ordene for å identifisere det overordnede sentimentet. 

Denne tilnærmingen kan lett lures, slik du kanskje så i Marvin-oppgaven – setningen `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` uttrykker et sarkastisk, negativt sentiment, men den enkle algoritmen registrerer «flott», «fantastisk» og «glad» som positive ord, og «sløsing», «mistet» og «mørkt» som negative. Det samlede sentimentet påvirkes av disse motstridende ordene.

✅ Stopp litt og tenk over hvordan vi mennesker formidler sarkasme. Tonefallet spiller en stor rolle. Prøv å si uttrykket «Vel, den filmen var fantastisk» på ulike måter for å oppdage hvordan stemmen formidler betydning.

### ML-tilnærminger

ML-tilnærmingen går ut på å samle inn negative og positive tekstsamlinger manuelt – tweets, filmanmeldelser eller annet der noen har gitt en vurdering *og* en skriftlig mening. Deretter kan NLP-teknikker brukes på meningene og vurderingene, slik at mønstre kommer til syne (for eksempel inneholder positive filmanmeldelser oftere uttrykket «Oscar-verdig» enn negative filmanmeldelser, og positive restaurantanmeldelser bruker «gourmet» mye oftere enn «ekkelt»).

> ⚖️ **Eksempel**: Hvis du jobbet på et politikerkontor og en ny lov var under debatt, kunne velgerne sende kontoret e-poster både for og imot den aktuelle loven. La oss si at du får i oppgave å lese e-postene og sortere dem i to bunker: *for* og *imot*. Hvis det var mange e-poster, kunne det bli overveldende å prøve å lese dem alle. Hadde det ikke vært fint om en bot kunne lese dem for deg, forstå dem og fortelle deg hvilken bunke hver e-post hørte til? 
> 
> En måte å få til dette på er å bruke maskinlæring. Du ville trene modellen med en del av *imot-* e-postene og en del av *for-* e-postene. Modellen ville ha en tendens til å knytte bestemte uttrykk og ord til «imot»-siden og «for»-siden, *men den ville ikke forstå innholdet*, bare at bestemte ord og mønstre oftere forekom i en *imot-* eller en *for-* e-post. Du kunne teste den med e-poster du ikke hadde brukt til å trene modellen, og se om den kom til samme konklusjon som deg. Når du var fornøyd med modellens nøyaktighet, kunne du behandle fremtidige e-poster uten å måtte lese hver enkelt.

✅ Høres denne prosessen ut som prosesser du har brukt i tidligere leksjoner?

## Øvelse – setninger med sentiment

Sentiment måles med en *polaritet* fra -1 til 1, der -1 er det mest negative sentimentet og 1 er det mest positive. Sentiment måles også med en skår fra 0 til 1 for objektivitet (0) og subjektivitet (1).

Ta en ny titt på Jane Austens *Stolthet og fordom*. Teksten er tilgjengelig her hos [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Eksemplet nedenfor viser et kort program som analyserer sentimentet i bokas første og siste setning og viser polariteten og subjektiviteten/samt objektivitetsskåren.

Denne øvelsen kjøres lokalt med TextBlob, som er inkludert i [kravene til kurset](../../../../requirements.txt). Hvis du bare gjør denne øvelsen, installerer du det med `python -m pip install textblob` i det aktive miljøet ditt. Du trenger ikke å laste ned boka eller `deep-translator` beregne skåren for disse to setningene.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Les av `polarity` og `subjectivity` verdiene som skrives ut ved siden av hver setning. Hvilken setning gir TextBlob en mer positiv skår for? Sammenlign valget med din egen tolkning av ordene *god formue* og *største takknemlighet*.

## Utfordring – undersøk sentimentpolaritet

Oppgaven din er å avgjøre, ved hjelp av sentimentpolaritet, om *Stolthet og fordom* har flere helt positive setninger enn helt negative. I denne oppgaven kan du anta at en polaritetsskår på henholdsvis 1 eller -1 betyr helt positivt eller helt negativt.

**Trinn:**

1. Velg **Ren tekst UTF-8** på [boksiden hos Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Lagre den som `pride.txt` ved siden av notatboken du skal kjøre. Fjern metadataene i begynnelsen og slutten, slik at bare bokteksten står igjen. For denne øvelsen med hele boka trenger TextBlob også NLTKs engelske setningsdeler: Kjør `python -m nltk.downloader punkt_tab` én gang i det aktive miljøet ditt.
2. Åpne filen i Python og hent innholdet som en streng
3. Opprett et TextBlob-objekt med bokteksten
4. Analyser hver setning i boka i en løkke
   1. Hvis polariteten er 1 eller -1, lagrer du setningen i en matrise eller liste med positive eller negative meldinger
5. Skriv ut alle de positive og negative setningene til slutt (hver for seg) sammen med antallet av hver.

Her er et eksempel på en [løsning](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Kunnskapssjekk

1. Sentimentet er basert på ordene som brukes i setningen, men *forstår* koden ordene?
2. Synes du sentimentpolariteten er nøyaktig? Med andre ord, *er du enig* i skårene?
   1. Er du spesielt enig eller uenig i den absolutte **positive** polariteten til følgende setninger?
      * «For en utmerket far dere har, jenter!», sa hun da døren var lukket.
      * «Jeg antar at vurderingen din av Mr. Darcy er over», sa Miss Bingley. «Og hva er resultatet, om jeg tør spørre?» «Jeg er helt overbevist om at Mr. Darcy ikke har noen feil.
      * Så underlig at slike ting skjer!
      * Jeg misliker slike ting mer enn noe annet i verden.
      * Charlotte er visst en utmerket bestyrer.
      * «Dette er virkelig henrivende!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. De neste tre setningene fikk en absolutt positiv sentimentverdi, men ved nærmere lesning er de ikke positive setninger. Hvorfor mente sentimentanalysen at de var positive setninger?
      * Jeg blir glad når oppholdet hans på Netherfield er over!” «Jeg skulle ønske jeg kunne si noe for å trøste deg», svarte Elizabeth; «men det står helt utenfor min makt.»
      * Hvis jeg bare kunne se deg så lykkelig!
      * Vår fortvilelse, kjære Lizzy, er svært stor.
   3. Er du enig eller uenig i den absolutte **negative** polariteten i følgende setninger?
      - Alle avskyr stoltheten hans.
      - «Jeg skulle gjerne vite hvordan han oppfører seg blant fremmede.» «Det skal du få høre – men forbered deg på noe svært forferdelig.»
      - Pausen var fryktelig for Elizabeth.
      - Det ville være fryktelig!

✅ Enhver Jane Austen-entusiast vil forstå at hun ofte bruker bøkene sine til å kritisere de mer latterlige sidene ved det engelske samfunnet i regenttiden. Elizabeth Bennett, hovedpersonen i *Stolthet og fordom*, er en skarp observatør av samfunnet (i likhet med forfatteren) og språket hennes er ofte svært nyansert. Selv Mr. Darcy (kjærlighetsinteressen i historien) legger merke til Elizabeths lekne og ertende språkbruk: «Jeg har kjent deg lenge nok til å vite at du setter stor pris på av og til å gi uttrykk for meninger som faktisk ikke er dine egne.»

---

## 🚀Utfordring

Kan du gjøre Marvin enda bedre ved å hente ut andre trekk fra brukerens inndata?

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Repetisjon og selvstudium

Det finnes mange måter å anslå sentiment fra tekst på. Tenk på forretningsapplikasjoner som kan bruke denne teknikken, og på hvordan de kan slå feil. Gå tilbake til *Stolthet og fordom* eksemplene ovenfor: Hvilken kontekst eller nyanse overser en ord-basert poengsum?

## Oppgave 

[Poetisk frihet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->