# Introduksjon til behandling av naturlig språk

Denne leksjonen gir en kort historie og tar for seg viktige begreper innen *behandling av naturlig språk*, et delområde av *beregningslingvistikk*.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduksjon

NLP, som det vanligvis kalles, er et av de mest kjente områdene der maskinlæring er blitt brukt i produksjonsprogramvare.

✅ Klarer du å komme på programvare du bruker hver dag som sannsynligvis inneholder NLP? Hva med tekstbehandlingsprogrammene eller mobilappene du bruker regelmessig?

Du vil lære om:

- **Språkenes idé**. Hvordan språk utviklet seg, og hva de viktigste forskningsområdene har vært.
- **Definisjoner og begreper**. Du vil også lære definisjoner og begreper om hvordan datamaskiner behandler tekst, blant annet parsing, grammatikk og identifisering av substantiver og verb. Denne leksjonen inneholder noen kodeoppgaver, og flere viktige begreper blir introdusert som du skal lære å kode senere, i de neste leksjonene.

## Beregningslingvistikk

Beregningslingvistikk er et forsknings- og utviklingsområde som har eksistert i mange tiår, og som undersøker hvordan datamaskiner kan arbeide med, og til og med forstå, oversette og kommunisere på språk. Behandling av naturlig språk (NLP) er et beslektet fagfelt som fokuserer på hvordan datamaskiner kan behandle «naturlige», det vil si menneskelige, språk.

### Eksempel – diktering på telefon

Hvis du noen gang har diktert til telefonen i stedet for å skrive, eller stilt et spørsmål til en virtuell assistent, ble talen din konvertert til tekst og deretter behandlet eller *parset* ut fra språket du snakket. De oppdagede nøkkelordene ble deretter behandlet i et format som telefonen eller assistenten kunne forstå og reagere på.

![forståelse](../../../../translated_images/no/comprehension.619708fc5959b0f6.webp)
> Ekte språklig forståelse er vanskelig! Bilde av [Jen Looper](https://twitter.com/jenlooper)

### Hvordan er denne teknologien mulig?

Dette er mulig fordi noen skrev et dataprogram som gjør det. For noen tiår siden spådde enkelte science fiction-forfattere at folk stort sett kom til å snakke med datamaskinene sine, og at datamaskinene alltid ville forstå nøyaktig hva de mente. Dessverre viste det seg å være et vanskeligere problem enn mange hadde forestilt seg. Selv om vi forstår problemet mye bedre i dag, er det fortsatt betydelige utfordringer knyttet til å oppnå «perfekt» behandling av naturlig språk når det gjelder å forstå betydningen av en setning. Dette er spesielt vanskelig når man skal forstå humor eller oppdage følelser som sarkasme i en setning.

Nå husker du kanskje skoletimer der læreren gikk gjennom setningsledd og ordklasser. I noen land lærer elevene grammatikk og lingvistikk som egne fag, men mange steder inngår disse emnene i språkopplæringen: enten morsmålet ditt på barneskolen (lese- og skriveopplæring) og kanskje et andrespråk på ungdomsskolen eller videregående. Ikke bekymre deg hvis du ikke er ekspert på å skille substantiver fra verb eller adverb fra adjektiver!

Hvis du synes det er vanskelig å skille mellom *presens* og *presens progressiv*, er du ikke alene. Dette er vanskelig for mange, selv for personer som har språket som morsmål. Den gode nyheten er at datamaskiner er svært gode til å bruke formelle regler, og du vil lære å skrive kode som kan *parse* en setning like godt som et menneske. Den større utfordringen du skal undersøke senere, er å forstå *betydningen*, og *sentimentet*, i en setning.

## Forkunnskaper

Den viktigste forkunnskapen for denne leksjonen er at du kan lese og forstå språket den er skrevet på. Det er ingen matematikkoppgaver eller ligninger som skal løses. Selv om den opprinnelige forfatteren skrev leksjonen på engelsk, er den også oversatt til andre språk, så det kan hende du leser en oversettelse. Det finnes eksempler der flere ulike språk brukes (for å sammenligne de forskjellige grammatiske reglene i ulike språk). Disse er *ikke* oversatt, men forklaringsteksten er det, så betydningen bør være tydelig.

I kodeoppgavene skal du bruke Python, og eksemplene bruker Python 3.8.

I denne delen trenger du følgende, og du skal bruke:

- **Forståelse av Python 3**.  Programmeringsspråkforståelse i Python 3. Denne leksjonen bruker input, løkker, fillesing og arrayer.
- **Visual Studio Code + utvidelse**. Vi skal bruke Visual Studio Code og Python-utvidelsen. Du kan også bruke en Python-IDE du selv velger.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) er et forenklet tekstbehandlingsbibliotek for Python. Følg instruksjonene på TextBlob-nettstedet for å installere det på systemet ditt (installer også korpusene, som vist nedenfor):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tips: Du kan kjøre Python direkte i VS Code-miljøer. Se [dokumentasjonen](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) for mer informasjon.

## Å snakke med maskiner

Forsøkene på å få datamaskiner til å forstå menneskelig språk har pågått i flere tiår, og en av de første forskerne som vurderte behandling av naturlig språk, var *Alan Turing*.

### «Turing-testen»

Da Turing forsket på *kunstig intelligens* på 1950-tallet, vurderte han om man kunne gjennomføre en samtaletest mellom et menneske og en datamaskin (via skriftlig korrespondanse) der mennesket i samtalen ikke visste om det kommuniserte med et annet menneske eller en datamaskin.

Hvis mennesket etter en viss samtaletid ikke kunne avgjøre om svarene kom fra en datamaskin eller ikke, kunne man da si at datamaskinen *tenkte*?

### Inspirasjonen – «imitasjonsspillet»

Ideen kom fra en selskapslek som heter *Imitasjonsspillet* der en person som stiller spørsmål, er alene i et rom og skal avgjøre hvem av to personer (i et annet rom) som er henholdsvis mann og kvinne. Spørsmålsstilleren kan sende lapper og må prøve å finne på spørsmål der de skriftlige svarene avslører kjønnet til den ukjente personen. De andre deltakerne prøver naturligvis å lure spørsmålsstilleren ved å svare på en måte som villeder eller forvirrer, samtidig som de gir inntrykk av å svare ærlig.

### Utviklingen av Eliza

På 1960-tallet utviklet en MIT-forsker ved navn *Joseph Weizenbaum* «Eliza» [*Eliza*](https://wikipedia.org/wiki/ELIZA), en «datamaskinterapeut» som stilte mennesket spørsmål og ga inntrykk av å forstå svarene. Men selv om Eliza kunne parse en setning og identifisere bestemte grammatiske strukturer og nøkkelord for å gi et rimelig svar, kunne man ikke si at den *forsto* setningen. Hvis Eliza fikk en setning som fulgte mønsteret "**Jeg er** <u>trist</u>» kunne den omorganisere og bytte ut ord i setningen for å lage svaret «Hvor lenge har **du vært** <u>trist</u>". 

Dette ga inntrykk av at Eliza forsto utsagnet og stilte et oppfølgingsspørsmål, mens den i virkeligheten endret verbtiden og la til noen ord. Hvis Eliza ikke fant et nøkkelord den hadde et svar på, ga den i stedet et tilfeldig svar som kunne passe til mange forskjellige utsagn. Det var lett å lure Eliza. Hvis en bruker for eksempel skrev "**Du er** en <u>sykkel</u>» kunne den svare «Hvor lenge har **jeg vært** en <u>sykkel</u>?», i stedet for å gi et mer gjennomtenkt svar.

[![Samtale med Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klikk på bildet ovenfor for å se en video om det opprinnelige ELIZA-programmet

> Merk: Du kan lese den opprinnelige beskrivelsen av [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) som ble publisert i 1966, hvis du har en ACM-konto. Du kan også lese om Eliza på [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Øvelse – programmer en enkel samtalebot

En samtalebot, som Eliza, er et program som ber brukeren om informasjon og ser ut til å forstå og svare intelligent. I motsetning til Eliza vil boten vår ikke ha flere regler som gir inntrykk av en intelligent samtale. I stedet skal boten vår bare kunne holde samtalen i gang med tilfeldige svar som kan fungere i nesten enhver enkel samtale.

### Planen

Fremgangsmåten når du lager en samtalebot:

1. Skriv ut instruksjoner som forklarer brukeren hvordan boten brukes
2. Start en løkke
   1. Ta imot brukerens inndata
   2. Avslutt hvis brukeren har bedt om å avslutte
   3. Behandle brukerens inndata og finn ut hva svaret skal være (i dette tilfellet er svaret et tilfeldig valg fra en liste med mulige, generelle svar)
   4. Skriv ut svaret
3. gå tilbake til trinn 2

### Bygging av boten

La oss lage boten nå. Vi begynner med å definere noen fraser.

1. Lag denne boten selv i Python med følgende tilfeldige svar:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Her er et eksempel på utdata som kan veilede deg (brukerinndata står på linjene som begynner med `>`):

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

    En mulig løsning på oppgaven er [her](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Utfordring

Velg ett av elementene «Stopp og tenk» ovenfor, og prøv enten å implementere det i kode eller å skrive en løsning på papir ved hjelp av pseudokode.

I neste leksjon lærer du om flere andre metoder for parsing av naturlig språk og maskinlæring.

## [Quiz etter leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Repetisjon og selvstudium

Ta en titt på referansene nedenfor for videre lesning.

### Referanser

1. Schubert, Lenhart, «Computational Linguistics», *The Stanford Encyclopedia of Philosophy* (Vårutgaven 2020), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, «About WordNet». [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Oppgave 

[Søk etter en bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->