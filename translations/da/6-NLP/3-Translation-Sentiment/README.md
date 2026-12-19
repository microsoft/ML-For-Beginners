# Oversættelse og sentimentanalyse med ML

I de foregående lektioner lærte du, hvordan man bygger en grundlæggende bot ved hjælp af `TextBlob`, et bibliotek, der bruger ML i baggrunden til at udføre grundlæggende NLP-opgaver såsom udtrækning af nominalfraser. En anden vigtig udfordring inden for beregningslingvistik er præcis _oversættelse_ af en sætning fra ét talt eller skrevet sprog til et andet.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Oversættelse er et meget vanskeligt problem, og det kompliceres yderligere af, at der findes tusindvis af sprog, som hver især kan have meget forskellige grammatikregler. Én tilgang er at omdanne de formelle grammatikregler for ét sprog, såsom engelsk, til en struktur, der er uafhængig af sproget, og derefter oversætte ved at omdanne den til et andet sprog. Denne tilgang indebærer følgende trin:

1. **Identifikation**. Identificér eller tag ordene på kildesproget som navneord, udsagnsord osv.
2. **Opret oversættelse**. Lav en direkte oversættelse af hvert ord i målsprogets format.

### Eksempelsætning, fra engelsk til irsk

På 'engelsk' består sætningen _Jeg føler mig glad_ af tre ord i denne rækkefølge:

- **grundled** (jeg)
- **udsagnsled** (føler)
- **tillægsord** (glad)

På 'irsk' har den samme sætning imidlertid en helt anden grammatisk struktur – følelser som "*glad*" eller "*ked af det*" udtrykkes som noget, der er *på* dig.

Det engelske udtryk `I feel happy` hedder på irsk `Tá athas orm`. En *ordret* oversættelse ville være `Happy is upon me`.

En irsktalende, der oversætter til engelsk, ville sige `I feel happy`, ikke `Happy is upon me`, fordi vedkommende forstår sætningens betydning, selvom ordene og sætningsstrukturen er anderledes.

Den formelle rækkefølge i den irske sætning er:

- **udsagnsled** (Tá eller er)
- **tillægsord** (áthas, eller glad)
- **grundled** (orm, eller på mig)

## Oversættelse

Et naivt oversættelsesprogram oversætter måske kun ordene og ignorerer sætningsstrukturen.

✅ Hvis du har lært et andet (eller tredje eller flere) sprog som voksen, er du måske begyndt med at tænke på dit modersmål, oversætte et begreb ord for ord i hovedet til det andet sprog og derefter sige din oversættelse højt. Det svarer til det, naive computeroversættelsesprogrammer gør. Det er vigtigt at komme videre fra denne fase for at blive flydende!

Naiv oversættelse fører til dårlige (og nogle gange hylende morsomme) fejloversættelser: `I feel happy` oversættes bogstaveligt til `Mise bhraitheann athas` på irsk. Det betyder (bogstaveligt) `me feel happy` og er ikke en gyldig irsk sætning. Selvom engelsk og irsk tales på to nærliggende øer, er de meget forskellige sprog med forskellige grammatiske strukturer.

> Du kan se nogle videoer om irske sproglige traditioner, for eksempel [denne](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Tilgange med maskinlæring

Indtil videre har du lært om tilgangen til naturlig sprogbehandling, der bygger på formelle regler. En anden tilgang er at ignorere ordenes betydning og _i stedet bruge maskinlæring til at finde mønstre_. Det kan fungere til oversættelse, hvis du har store mængder tekst (et *korpus*) eller tekster (*korpora*) på både kilde- og målsproget.

Overvej for eksempel *Stolthed og fordom*, en velkendt engelsk roman skrevet af Jane Austen i 1813. Hvis du sammenligner bogen på engelsk med en menneskelig oversættelse af bogen til *fransk*, kan du finde udtryk i den ene, der er _idiomatisk_ oversat til den anden. Det skal du prøve om lidt.

For eksempel kan et engelsk udtryk som `I have no money` oversat bogstaveligt til fransk blive til `Je n'ai pas de monnaie`. »Monnaie« er en vanskelig fransk »falsk ven«, da »money« og »monnaie« ikke er synonymer. En bedre oversættelse, som et menneske måske ville vælge, ville være `Je n'ai pas d'argent`, fordi den bedre formidler betydningen, at du ingen penge har (i stedet for »småpenge«, som er betydningen af »monnaie«).

![monnaie](../../../../translated_images/da/monnaie.606c5fa8369d5c3b.webp)

> Billede af [Jen Looper](https://twitter.com/jenlooper)

Hvis en ML-model har tilstrækkeligt mange menneskelige oversættelser at bygge en model på, kan den forbedre oversættelsernes nøjagtighed ved at finde almindelige mønstre i tekster, som tidligere er blevet oversat af eksperter, der taler begge sprog.

### Valgfri øvelse – maskinoversættelse

`TextBlob.translate()` blev fjernet i TextBlob 0.18.0. De lokale sentimentøvelser nedenfor bruger `TextBlob` og kræver ikke en oversættelsestjeneste. Hvis du vil udforske maskinoversættelse, kan du eventuelt bruge `GoogleTranslator` fra biblioteket `deep-translator` biblioteket.

Liveoversættelse er valgfri. Hvis du har internetadgang, og Google Translate er tilgængeligt, skal du installere bibliotekerne i dit aktive Python-miljø:

```bash
python -m pip install deep-translator textblob
```

Prøv den berømte første linje fra **Stolthed og fordom**. Når du kører dette eksempel, sendes sætningen til Googles eksterne oversættelsestjeneste. Brug derfor kun denne offentliggjorte tekst af Jane Austen, aldrig personlig, privat eller følsom tekst:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate kan lave en oversættelse som: »C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!«. Dette er et illustrativt eksempel, ikke resultatet af din aktuelle kørsel; det præcise resultat kan ændre sig, når tjenesten opdateres.

Sammenlign den med den franske oversættelse af bogen fra 1932 af V. Leconte og Ch. Pressoir:

»C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.«

Versionen fra 1932 indeholder detaljer, der ikke står i den oprindelige sætning. Brug eksemplerne til at overveje, hvordan valg af oversættelse kan påvirke betydning og kontekst; hverken maskinoversættelse eller menneskelig oversættelse er altid bedst.

> Hvad foregår der her? I baggrunden `GoogleTranslator` bruges Google Translate, en avanceret AI, der kan analysere millioner af udtryk for at forudsige de bedste formuleringer til den aktuelle opgave. Eksemplet kræver internetforbindelse, men ingen API-nøgle. Teksten sendes til en ekstern tjeneste, så brug ikke følsom eller privat tekst. Tjenestens tilgængelighed og hastighedsbegrænsninger kan påvirke øvelsen.

Hvis du ikke kan få adgang til Google Translate, eller tjenesten er utilgængelig eller har nået sin hastighedsgrænse, kan du springe liveeksemplet over og bruge de to eksempler ovenfor. Du behøver hverken at kunne fransk eller installere et bibliotek: Den engelske sætning siger, at en velhavende, ugift mand forventes at ønske sig en hustru. Afsnittet fra 1932 beskriver videre, hvordan naboerne betragter ham som en mulig ægtemand for deres døtre. Denne kontekst hjælper dig med at diskutere betydning, men en større længde viser ikke i sig selv, at oversættelsen er præcis eller har den rette tone. Overvej derefter:

- Hvilke idéer fra den engelske sætning findes i hvert eksempel? Hvilken ekstra idé er med i afsnittet fra 1932?
- Hvordan påvirker den ekstra kontekst betydningen og nøjagtigheden?
- Hvad lægger du mærke til ved længden og formuleringerne? Hvilke vurderinger af den præcise betydning eller tone kræver, at man kan fransk?
- Bliver en oversættelse automatisk bedre af at tilføje detaljer? Hvorfor eller hvorfor ikke?

✅ Hvis liveoversættelse er tilgængelig, kan du prøve nogle flere sætninger. Sammenlign resultaterne med de viste eksempler, og diskutér, hvornår forskellige oversættelsesvalg kan være nyttige.

## Sentimentanalyse

Et andet område, hvor maskinlæring kan fungere rigtig godt, er sentimentanalyse. En tilgang til sentiment uden ML er at finde ord og udtryk, der er »positive« og »negative«. Når man får et nyt stykke tekst, beregner man derefter den samlede værdi af de positive, negative og neutrale ord for at fastslå tekstens overordnede sentiment. 

Denne tilgang er let at snyde, som du måske så i Marvin-opgaven – sætningen `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` udtrykker et sarkastisk, negativt sentiment, men den enkle algoritme opfatter »great«, »wonderful« og »glad« som positive og »waste«, »lost« og »dark« som negative. Det samlede sentiment påvirkes af disse modstridende ord.

✅ Stop op et øjeblik og tænk over, hvordan vi mennesker udtrykker sarkasme. Tonefald spiller en stor rolle. Prøv at sige sætningen »Well, that film was awesome« på forskellige måder, og læg mærke til, hvordan din stemme formidler betydning.

### ML-tilgange

ML-tilgangen kunne være manuelt at indsamle negative og positive tekster – tweets, filmanmeldelser eller hvad som helst, hvor et menneske har givet en bedømmelse *og* en skriftlig mening. Derefter kan NLP-teknikker anvendes på meningerne og bedømmelserne, så mønstre kommer frem (for eksempel indeholder positive filmanmeldelser ofte udtrykket »Oscar-værdig« mere end negative filmanmeldelser, eller positive restaurantanmeldelser siger »gourmet« langt oftere end »ulækkert«).

> ⚖️ **Eksempel**: Hvis du arbejdede på en politikers kontor, og en ny lov var til debat, kunne vælgerne skrive e-mails til kontoret enten for eller imod den pågældende lov. Lad os sige, at du får til opgave at læse e-mailsene og sortere dem i to bunker: *for* og *imod*. Hvis der var mange e-mails, kunne det være overvældende at forsøge at læse dem alle. Ville det ikke være rart, hvis en bot kunne læse dem alle for dig, forstå dem og fortælle dig, hvilken bunke hver e-mail hørte til i? 
> 
> En måde at opnå det på er at bruge maskinlæring. Du ville træne modellen med en del af *imod* e-mailene og en del af *for* e-mailene. Modellen ville have tendens til at forbinde bestemte udtryk og ord med henholdsvis »imod« og »for«, *men den ville ikke forstå indholdet*, kun at bestemte ord og mønstre oftere forekom i en *imod* eller en *for* e-mail. Du kunne teste den med nogle e-mails, som du ikke havde brugt til at træne modellen, og se, om den nåede frem til samme konklusion som dig. Når du så var tilfreds med modellens nøjagtighed, kunne du behandle fremtidige e-mails uden at skulle læse hver enkelt.

✅ Lyder denne proces som processer, du har brugt i tidligere lektioner?

## Øvelse – sætninger med sentiment

Sentiment måles med en *polaritet* fra -1 til 1, hvor -1 er det mest negative sentiment, og 1 er det mest positive. Sentiment måles også med en score fra 0 til 1 for objektivitet (0) og subjektivitet (1).

Se igen på Jane Austens *Stolthed og fordom*. Teksten findes her hos [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Eksemplet nedenfor viser et kort program, der analyserer sentimentet i bogens første og sidste sætning og viser deres polaritet og subjektivitet/samt objektivitetsscore.

Denne øvelse køres lokalt med TextBlob, som er inkluderet i [kursets krav](../../../../requirements.txt). Hvis du kun laver denne øvelse, skal du installere det med `python -m pip install textblob` i dit aktive miljø. Du behøver ikke at downloade bogen eller `deep-translator` beregne scoren for disse to sætninger.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Læs værdierne for `polarity` og `subjectivity` ved siden af hver sætning. Hvilken sætning vurderer TextBlob som mest positiv? Sammenlign valget med din egen læsning af ordene *held* og *varmeste taknemmelighed*.

## Udfordring – undersøg sentimentpolaritet

Din opgave er ved hjælp af sentimentpolaritet at afgøre, om *Stolthed og fordom* indeholder flere helt positive sætninger end helt negative. I denne opgave kan du antage, at en polaritetsscore på henholdsvis 1 eller -1 er helt positiv eller negativ.

**Fremgangsmåde:**

1. Vælg **Ren tekst UTF-8** på [Project Gutenbergs bogside](https://www.gutenberg.org/ebooks/1342). Gem den som `pride.txt` ved siden af den notesbog, du skal køre. Fjern metadataene i begyndelsen og slutningen, så kun bogens tekst er tilbage. Til denne øvelse med hele bogen skal TextBlob også bruge NLTK's engelske sætningsopdeler: Kør `python -m nltk.downloader punkt_tab` én gang i dit aktive miljø.
2. Åbn filen i Python, og udtræk indholdet som en streng
3. Opret et TextBlob-objekt ud fra bogens streng
4. Gennemgå hver sætning i bogen i en løkke
   1. Hvis polariteten er 1 eller -1, skal du gemme sætningen i et array eller en liste over positive eller negative meddelelser
5. Til sidst skal du udskrive alle positive og negative sætninger (hver for sig) samt antallet af hver type.

Her er en eksempel [løsning](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Vidensquiz

1. Sentimentet er baseret på ordene i sætningen, men *forstår* koden ordene?
2. Synes du, at sentimentpolariteten er nøjagtig, eller med andre ord, *er du enig* i scorerne?
   1. Er du især enig eller uenig i, at følgende sætninger har en absolut **positiv** polaritet?
      * »Sikke en fremragende far I har, piger!« sagde hun, da døren var lukket.
      * »Jeg formoder, at De er færdig med at undersøge hr. Darcy,« sagde frøken Bingley; »og sig mig så, hvad er resultatet?« »Jeg er fuldstændig overbevist om, at hr. Darcy ikke har nogen fejl.«
      * Hvor vidunderligt den slags ting kan ske!
      * Jeg afskyr den slags ting mere end noget andet i verden.
      * Charlotte er vist en fremragende bestyrer.
      * »Dette er sandelig henrivende«!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. De næste tre sætninger blev vurderet til at have en absolut positiv sentiment, men ved nærmere eftersyn er de ikke positive sætninger. Hvorfor troede sentimentanalysen, at de var positive sætninger?
      * Jeg bliver glad, når hans ophold i Netherfield er forbi!”Jeg ville ønske, jeg kunne sige noget, der kunne trøste dig,” svarede Elizabeth; ”men det står helt uden for min magt.
      * Hvis jeg blot kunne se dig så lykkelig!
      * Vores bekymring, kære Lizzy, er meget stor.
   3. Er du enig eller uenig i den absolutte **negative** polaritet i følgende sætninger?
      - Alle væmmes ved hans stolthed.
      - ”Jeg vil gerne vide, hvordan han opfører sig blandt fremmede.” ”Det skal du få at høre – men gør dig klar til noget meget frygteligt.”
      - Pausen var frygtelig for Elizabeth.
      - Det ville være frygteligt!

✅ Enhver Jane Austen-entusiast ved, at hun ofte bruger sine bøger til at kritisere de mere latterlige sider af det engelske regentsamfund. Elizabeth Bennett, hovedpersonen i *Stolthed og fordom*, er en skarp social iagttager (ligesom forfatteren) og hendes sprog er ofte stærkt nuanceret. Selv Mr. Darcy (historiens romantiske hovedperson) bemærker Elizabeths legende og drillende sprogbrug: ”Jeg har kendt dig længe nok til at vide, at du nyder at fremsætte meninger, som faktisk ikke er dine egne, fra tid til anden.”

---

## 🚀Udfordring

Kan du gøre Marvin endnu bedre ved at udtrække andre egenskaber fra brugerens input?

## [Quiz efter forelæsningen](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Gennemgang og selvstudium

Der er mange måder at vurdere følelsesladningen i tekst på. Tænk på forretningsanvendelser, der kunne bruge denne teknik, og hvordan de kunne gå galt. Gennemgå igen *Stolthed og fordom* eksemplerne ovenfor: Hvilken kontekst eller nuance overser en ord-baseret score?

## Opgave 

[Poetisk frihed](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->