# Introduktion til behandling af naturligt sprog

Denne lektion gennemgår en kort historik og vigtige begreber inden for *behandling af naturligt sprog*, et underområde af *computerlingvistik*.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduktion

NLP, som det almindeligvis kaldes, er et af de mest kendte områder, hvor maskinlæring er blevet anvendt og brugt i produktionssoftware.

✅ Kan du komme i tanke om software, du bruger hver dag, som sandsynligvis indeholder NLP? Hvad med dine tekstbehandlingsprogrammer eller mobilapps, som du bruger regelmæssigt?

Du vil lære om:

- **Sprogidéen**. Hvordan sprog udviklede sig, og hvad de vigtigste studieområder har været.
- **Definitioner og begreber**. Du vil også lære definitioner og begreber om, hvordan computere behandler tekst, herunder syntaktisk analyse, grammatik samt identifikation af navneord og udsagnsord. Der er nogle kodningsopgaver i denne lektion, og flere vigtige begreber bliver introduceret, som du skal lære at kode i de følgende lektioner.

## Computerlingvistik

Computerlingvistik er et forsknings- og udviklingsområde, der har eksisteret i mange årtier, og som undersøger, hvordan computere kan arbejde med sprog og endda forstå, oversætte og kommunikere på sprog. Behandling af naturligt sprog (NLP) er et beslægtet felt, der fokuserer på, hvordan computere kan behandle »naturlige« sprog, altså menneskesprog.

### Eksempel – diktering på telefonen

Hvis du nogensinde har dikteret til din telefon i stedet for at skrive eller stillet en virtuel assistent et spørgsmål, blev din tale omdannet til tekst og derefter behandlet eller *analyseret syntaktisk* ud fra det sprog, du talte. De registrerede nøgleord blev derefter behandlet i et format, som telefonen eller assistenten kunne forstå og handle på.

![forståelse](../../../../translated_images/da/comprehension.619708fc5959b0f6.webp)
> Det er svært at forstå sprog i egentlig forstand! Billede af [Jen Looper](https://twitter.com/jenlooper)

### Hvordan er denne teknologi mulig?

Det er muligt, fordi nogen har skrevet et computerprogram til at gøre det. For nogle årtier siden forudsagde visse science fiction-forfattere, at folk for det meste ville tale med deres computere, og at computerne altid ville forstå præcis, hvad de mente. Desværre viste det sig at være et sværere problem, end mange havde forestillet sig, og selvom vi forstår problemet meget bedre i dag, er der stadig betydelige udfordringer forbundet med at opnå »perfekt« behandling af naturligt sprog, når det gælder forståelsen af en sætnings betydning. Det er særligt svært at forstå humor eller registrere følelser som sarkasme i en sætning.

På dette tidspunkt tænker du måske tilbage på timerne i skolen, hvor læreren gennemgik sætningsled og ordklasser. I nogle lande undervises elever i grammatik og lingvistik som et selvstændigt fag, men mange steder indgår disse emner i sproglæringen: enten ens førstesprog i folkeskolen (at lære at læse og skrive) og måske et andetsprog i grundskolens ældste klasser eller i gymnasiet. Bare rolig, hvis du ikke er ekspert i at skelne navneord fra udsagnsord eller biord fra tillægsord!

Hvis du har svært ved at kende forskel på *simpel nutid* og *udvidet nutid*, er du ikke alene. Det er svært for mange, selv for personer, der har sproget som modersmål. Den gode nyhed er, at computere er rigtig gode til at anvende formelle regler, og du vil lære at skrive kode, der kan *analysere syntaktisk* en sætning lige så godt som et menneske. Den større udfordring, du senere skal undersøge, er at forstå sætningens *betydning*, og *stemning*, .

## Forudsætninger

Den vigtigste forudsætning for denne lektion er, at du kan læse og forstå lektionens sprog. Der er ingen matematiske problemer eller ligninger, der skal løses. Den oprindelige forfatter skrev lektionen på engelsk, men den er også oversat til andre sprog, så det kan være, du læser en oversættelse. Der er eksempler, hvor flere forskellige sprog bruges (til at sammenligne grammatikreglerne for forskellige sprog). Disse eksempler er *ikke* oversat, men forklarende tekst er oversat, så betydningen burde være tydelig.

Til kodningsopgaverne skal du bruge Python, og eksemplerne bruger Python 3.8.

I dette afsnit skal du bruge:

- **Forståelse af Python 3**.  Forståelse af programmering i Python 3. I denne lektion bruges input, løkker, fillæsning og arrays.
- **Visual Studio Code + udvidelse**. Vi bruger Visual Studio Code og Python-udvidelsen. Du kan også bruge et Python-IDE efter eget valg.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) er et forenklet tekstbehandlingsbibliotek til Python. Følg vejledningen på TextBlobs websted for at installere det på dit system (installer også korporaene som vist nedenfor):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Du kan køre Python direkte i VS Code-miljøer. Se [dokumentationen](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) for flere oplysninger.

## At tale med maskiner

Forsøgene på at få computere til at forstå menneskesprog går årtier tilbage, og en af de første forskere, der beskæftigede sig med behandling af naturligt sprog, var *Alan Turing*.

### »Turingtesten«

Da Turing forskede i *kunstig intelligens* i 1950'erne, overvejede han, om man kunne lade et menneske og en computer deltage i en samtaletest (via skriftlig korrespondance) hvor mennesket i samtalen ikke vidste, om det kommunikerede med et andet menneske eller en computer.

Hvis mennesket efter en vis tids samtale ikke kunne afgøre, om svarene kom fra en computer eller ej, kunne man så sige, at computeren *tænkte*?

### Inspirationen – »imitationsspillet«

Idéen kom fra et selskabsspil, der hed *Imitationsspillet* hvor en forhørsleder er alene i et rum og skal finde ud af, hvem af to personer (i et andet rum) der henholdsvis er mand og kvinde. Forhørslederen kan sende sedler og skal forsøge at finde på spørgsmål, hvis skriftlige svar afslører den ukendte persons køn. Selvfølgelig forsøger spillerne i det andet rum at narre forhørslederen ved at besvare spørgsmål på en måde, der vildleder eller forvirrer forhørslederen, samtidig med at de lader, som om de svarer ærligt.

### Udviklingen af Eliza

I 1960'erne var der en MIT-forsker ved navn *Joseph Weizenbaum* udviklede [*Eliza*](https://wikipedia.org/wiki/ELIZA), en computer»terapeut«, der stillede mennesket spørgsmål og lod, som om den forstod svarene. Men selvom Eliza kunne analysere en sætning syntaktisk og identificere visse grammatiske konstruktioner og nøgleord for at give et rimeligt svar, kunne man ikke sige, at den *forstod* sætningen. Hvis Eliza blev præsenteret for en sætning i formatet "**Jeg er** <u>ked af det</u>» kunne den måske omarrangere og udskifte ord i sætningen for at danne svaret »Hvor længe har **du været** <u>ked af det</u>". 

«. Det gav indtryk af, at Eliza forstod udsagnet og stillede et opfølgende spørgsmål, mens den i virkeligheden ændrede tiden og tilføjede nogle ord. Hvis Eliza ikke kunne identificere et nøgleord, den havde et svar på, ville den i stedet give et tilfældigt svar, der kunne passe til mange forskellige udsagn. Eliza kunne let narres; hvis en bruger for eksempel skrev "**Du er** en <u>cykel</u>» kunne den svare »Hvor længe har **jeg været** en <u>cykel</u>?« i stedet for at give et mere velovervejet svar.

[![En samtale med Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klik på billedet ovenfor for at se en video om det oprindelige ELIZA-program

> Bemærk: Du kan læse den oprindelige beskrivelse af [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) fra 1966, hvis du har en ACM-konto. Du kan også læse om Eliza på [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Øvelse – kod en enkel samtalerobot

En samtalerobot som Eliza er et program, der får brugeren til at indtaste noget og lader, som om det forstår og svarer intelligent. I modsætning til Eliza har vores robot ikke flere regler, der får den til at fremstå, som om den fører en intelligent samtale. I stedet har vores robot kun én evne: at holde samtalen i gang med tilfældige svar, der kan fungere i næsten enhver simpel samtale.

### Planen

Følg disse trin, når du bygger en samtalerobot:

1. Udskriv instruktioner, der fortæller brugeren, hvordan robotten skal bruges
2. Start en løkke
   1. Modtag brugerens input
   2. Hvis brugeren har bedt om at afslutte, så afslut
   3. Behandl brugerens input, og find et svar (i dette tilfælde er svaret et tilfældigt valg fra en liste over mulige generelle svar)
   4. Udskriv svaret
3. gå tilbage til trin 2

### Byg robotten

Lad os nu bygge robotten. Vi starter med at definere nogle sætninger.

1. Lav selv denne robot i Python med følgende tilfældige svar:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Her er et eksempel på output, som kan hjælpe dig (brugerens input står på linjerne, der begynder med `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    En mulig løsning på opgaven er [her](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Udfordring

Vælg et af elementerne »Stop op og overvej« ovenfor, og prøv enten at implementere det i kode eller at skrive en løsning på papir ved hjælp af pseudokode.

I den næste lektion lærer du om flere andre metoder til syntaktisk analyse af naturligt sprog og maskinlæring.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Gennemgang og selvstudium

Se referencerne nedenfor for yderligere læsning.

### Referencer

1. Schubert, Lenhart, »Computational Linguistics«, *The Stanford Encyclopedia of Philosophy* (Forårsudgaven 2020), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, »About WordNet« [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Opgave 

[Søg efter en bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->