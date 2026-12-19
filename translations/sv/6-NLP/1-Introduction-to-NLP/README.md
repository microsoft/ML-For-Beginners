# Introduktion till naturlig språkbehandling

Den här lektionen går igenom en kort historik och viktiga begrepp inom *naturlig språkbehandling*, ett delområde av *datorlingvistik*.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduktion

NLP, som området ofta kallas, är ett av de mest välkända områdena där maskininlärning har tillämpats och använts i produktionsprogramvara.

✅ Kan du komma på programvara som du använder varje dag och som troligen innehåller någon form av NLP? Hur är det med ordbehandlingsprogram eller mobilappar som du använder regelbundet?

Du kommer att lära dig om:

- **Språktanken**. Hur språk utvecklades och vilka de viktigaste forskningsområdena har varit.
- **Definitioner och begrepp**. Du kommer också att lära dig definitioner och begrepp som handlar om hur datorer bearbetar text, bland annat parsning, grammatik och identifiering av substantiv och verb. Den här lektionen innehåller några kodningsuppgifter och introducerar flera viktiga begrepp som du kommer att lära dig att koda i senare lektioner.

## Datorlingvistik

Datorlingvistik är ett forsknings- och utvecklingsområde som har funnits i många decennier och som undersöker hur datorer kan arbeta med, och till och med förstå, översätta och kommunicera med språk. Naturlig språkbehandling (NLP) är ett närliggande område med fokus på hur datorer kan bearbeta ”naturliga”, det vill säga mänskliga, språk.

### Exempel – diktering på telefonen

Om du någon gång har dikterat till telefonen i stället för att skriva, eller ställt en fråga till en virtuell assistent, omvandlades ditt tal till text och bearbetades sedan eller *parsades* utifrån språket du talade. De identifierade nyckelorden bearbetades sedan till ett format som telefonen eller assistenten kunde förstå och agera utifrån.

![förståelse](../../../../translated_images/sv/comprehension.619708fc5959b0f6.webp)
> Verklig språklig förståelse är svårt! Bild av [Jen Looper](https://twitter.com/jenlooper)

### Hur möjliggörs den här tekniken?

Det här är möjligt eftersom någon har skrivit ett datorprogram som gör det. För några decennier sedan förutsåg vissa science fiction-författare att människor i stor utsträckning skulle prata med sina datorer och att datorerna alltid skulle förstå exakt vad de menade. Tyvärr visade det sig vara ett svårare problem än många hade föreställt sig. Även om problemet förstås mycket bättre i dag finns det betydande utmaningar med att uppnå ”perfekt” naturlig språkbehandling när det gäller att förstå vad en mening betyder. Det är särskilt svårt att förstå humor eller upptäcka känslor som sarkasm i en mening.

Nu kanske du kommer ihåg skollektioner där läraren gick igenom satsdelar och ordklasser. I vissa länder får elever undervisning i grammatik och lingvistik som ett eget ämne, men på många håll ingår de här ämnena i språkinlärningen: antingen modersmålet i grundskolan, där man lär sig (läsa och skriva) och kanske ett andraspråk i högstadiet eller gymnasiet. Oroa dig inte om du inte är expert på att skilja substantiv från verb eller adverb från adjektiv!

Om du tycker att det är svårt att skilja mellan *presens* och *pågående presens*, är du inte ensam. Det här är svårt för många, även för personer som har språket som modersmål. Det positiva är att datorer är mycket bra på att tillämpa formella regler, och du kommer att lära dig att skriva kod som kan *parsa* en mening lika bra som en människa. Den större utmaning som du kommer att utforska senare är att förstå meningens *betydelse*, och *känsloläge*, .

## Förkunskaper

Den viktigaste förkunskapen för den här lektionen är att kunna läsa och förstå språket som lektionen är skriven på. Det finns inga matematiska problem eller ekvationer att lösa. Den ursprungliga författaren skrev lektionen på engelska, men den har också översatts till andra språk, så det kan hända att du läser en översättning. Här finns exempel där flera olika språk används (för att jämföra grammatikreglerna i olika språk). De här exemplen är *inte* översatta, men förklarande text är översatt, så betydelsen bör vara tydlig.

I kodningsuppgifterna använder du Python, och exemplen är skrivna för Python 3.8.

I det här avsnittet behöver du följande, som du också kommer att använda:

- **Kunskaper i Python 3**.  Programmeringskunskaper i Python 3. I den här lektionen används inmatning, loopar, filläsning och arrayer.
- **Visual Studio Code + tillägg**. Vi kommer att använda Visual Studio Code och dess Python-tillägg. Du kan också använda valfri Python-IDE.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) är ett förenklat textbehandlingsbibliotek för Python. Följ anvisningarna på TextBlobs webbplats för att installera det på ditt system (och installera även korpusarna, enligt anvisningarna nedan):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tips: Du kan köra Python direkt i VS Code-miljöer. Läs [dokumentationen](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) för mer information.

## Att prata med maskiner

Försöken att få datorer att förstå mänskligt språk har pågått i årtionden, och en av de första forskarna som intresserade sig för naturlig språkbehandling var *Alan Turing*.

### ”Turingtestet”

När Turing forskade om *artificiell intelligens* på 1950-talet funderade han på om man kunde låta en människa och en dator genomföra ett samtalstest (via skriftväxling) där människan i samtalet inte visste om hen kommunicerade med en annan människa eller en dator.

Om människan efter en viss tids samtal inte kunde avgöra om svaren kom från en dator eller inte, kunde man då säga att datorn *tänkte*?

### Inspirationen – ”imitationsspelet”

Idén kom från en sällskapslek som kallades *Imitationsspelet* där en förhörsledare sitter ensam i ett rum och ska avgöra vilket av två personer (i ett annat rum) som är man respektive kvinna. Förhörsledaren kan skicka meddelanden och måste försöka komma på frågor där de skriftliga svaren avslöjar den okända personens kön. Spelarna i det andra rummet försöker förstås lura förhörsledaren genom att svara på ett sätt som vilseleder eller förvirrar hen, samtidigt som de ger intryck av att svara ärligt.

### Att utveckla Eliza

På 1960-talet utvecklade en MIT-forskare vid namn *Joseph Weizenbaum* programmet [*Eliza*](https://wikipedia.org/wiki/ELIZA), en ”terapeut” i form av ett datorprogram som ställde frågor till människan och gav intryck av att förstå svaren. Eliza kunde dock parsa en mening och identifiera vissa grammatiska strukturer och nyckelord för att kunna ge ett rimligt svar, men man kunde inte säga att programmet *förstod* meningen. Om Eliza fick en mening som följde mönstret "**Jag är** <u>ledsen</u>” kunde programmet kanske ändra om och byta ut ord i meningen för att skapa svaret ”Hur länge har **du varit** <u>ledsen</u>". 

Det gav intryck av att Eliza förstod påståendet och ställde en följdfråga, men i själva verket ändrade programmet tempus och lade till några ord. Om Eliza inte kunde identifiera något nyckelord som den hade ett svar på, gav den i stället ett slumpmässigt svar som kunde passa till många olika påståenden. Eliza var lätt att lura. Om en användare till exempel skrev "**Du är** en <u>cykel</u>” kanske programmet svarade ”Hur länge har **jag varit** en <u>cykel</u>?”, i stället för att ge ett mer genomtänkt svar.

[![Samtal med Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Klicka på bilden ovan för att se en video om det ursprungliga ELIZA-programmet

> Obs! Du kan läsa den ursprungliga beskrivningen av [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) som publicerades 1966 om du har ett ACM-konto. Du kan också läsa om Eliza på [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Övning – koda en enkel samtalsbot

En samtalsbot, som Eliza, är ett program som ber användaren om inmatning och verkar förstå och svara intelligent. Till skillnad från Eliza kommer vår bot inte att ha flera regler som får den att framstå som om den för ett intelligent samtal. I stället kommer vår bot bara att ha en förmåga: att hålla samtalet igång med slumpmässiga svar som kan fungera i nästan vilket enkelt samtal som helst.

### Planen

Så här gör du när du bygger en samtalsbot:

1. Skriv ut instruktioner som förklarar hur användaren ska interagera med boten
2. Starta en loop
   1. Ta emot användarens inmatning
   2. Avsluta om användaren har bett om att få avsluta
   3. Bearbeta användarens inmatning och bestäm ett svar (i det här fallet väljs svaret slumpmässigt från en lista med möjliga generiska svar)
   4. Skriv ut svaret
3. gå tillbaka till steg 2

### Bygg boten

Nu ska vi skapa boten. Vi börjar med att definiera några fraser.

1. Skapa den här boten själv i Python med följande slumpmässiga svar:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Här är ett exempel på utdata som kan hjälpa dig (användarens inmatning finns på raderna som börjar med `>`):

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

    En möjlig lösning på uppgiften är [här](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Utmaning

Välj en av punkterna ”stanna upp och fundera” ovan och försök antingen att implementera den i kod eller att skriva en lösning på papper med pseudokod.

I nästa lektion får du lära dig om flera andra sätt att parsa naturligt språk och om maskininlärning.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Repetition och självstudier

Ta en titt på referenserna nedan för vidare läsning.

### Referenser

1. Schubert, Lenhart, ”Computational Linguistics”, *The Stanford Encyclopedia of Philosophy* (Våren 2020 års utgåva), Edward N. Zalta (red.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, ”About WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Uppgift 

[Sök efter en bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->