# Översättning och sentimentanalys med ML

I de föregående lektionerna lärde du dig att bygga en enkel bot med hjälp av `TextBlob`, ett bibliotek som använder ML i bakgrunden för att utföra grundläggande NLP-uppgifter, till exempel extrahering av nominalfraser. En annan viktig utmaning inom datorlingvistik är korrekt _översättning_ av en mening från ett talat eller skrivet språk till ett annat.

## [Quiz före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Översättning är ett mycket svårt problem, inte minst eftersom det finns tusentals språk och varje språk kan ha helt egna grammatiska regler. Ett sätt är att omvandla de formella grammatikreglerna för ett språk, till exempel engelska, till en struktur som inte är beroende av något särskilt språk och sedan översätta genom att omvandla den tillbaka till ett annat språk. Det innebär att du skulle följa dessa steg:

1. **Identifiering**. Identifiera eller tagga orden i källspråket som substantiv, verb och så vidare.
2. **Skapa en översättning**. Skapa en direkt översättning av varje ord till målspråkets format.

### Exempelmening, från engelska till iriska

På engelska består meningen _Jag känner mig glad_ av tre ord i följande ordning:

- **subjekt** (jag)
- **verb** (känner)
- **adjektiv** (glad)

På iriska har samma mening däremot en helt annan grammatisk struktur – känslor som "*glad*" eller "*ledsen*" uttrycks som något som är *på* dig.

Den engelska frasen `I feel happy` på iriska skulle bli `Tá athas orm`. En *ordagrann* översättning skulle vara `Happy is upon me`.

En irisktalande person som översätter till engelska skulle säga `I feel happy`, inte `Happy is upon me`, eftersom personen förstår meningens innebörd även om orden och meningsstrukturen är annorlunda.

Den formella ordföljden i meningen på iriska är:

- **verb** (Tá, eller är)
- **adjektiv** (áthas, eller glad)
- **subjekt** (orm, eller på mig)

## Översättning

Ett enkelt översättningsprogram kanske bara översätter orden och bortser från meningsstrukturen.

✅ Om du har lärt dig ett andra (eller tredje eller ännu fler) språk som vuxen kanske du började med att tänka på ditt modersmål, översätta ett begrepp ord för ord i huvudet till det andra språket och sedan säga din översättning högt. Det är ungefär så enkla datorprogram för översättning fungerar. För att bli flytande är det viktigt att komma förbi det här stadiet!

Enkel ordagrann översättning leder till dåliga (och ibland skrattretande) felöversättningar: `I feel happy` översätts ordagrant till `Mise bhraitheann athas` på iriska. Det betyder (ordagrant) `me feel happy` och är inte en giltig irisk mening. Engelska och iriska talas visserligen på två närliggande öar, men de är mycket olika språk med olika grammatiska strukturer.

> Du kan titta på några videor om iriska språktraditioner, till exempel [den här](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Metoder med maskininlärning

Hittills har du lärt dig om metoden med formella regler för naturlig språkbehandling. Ett annat sätt är att bortse från ordens betydelse och _i stället använda maskininlärning för att hitta mönster_. Det här kan fungera för översättning om du har mycket text (en *korpus*) eller texter (*korpusar*) på både källspråket och målspråket.

Tänk till exempel på *Stolthet och fördom*, en välkänd engelsk roman skriven av Jane Austen år 1813. Om du jämför den engelska boken med en mänsklig översättning av den till *franska*, kan du upptäcka fraser i den ena som har _idiomatiskt_ översatts till den andra. Det ska du göra om en liten stund.

Till exempel kan en engelsk fras som `I have no money` översättas ordagrant till franska och bli `Je n'ai pas de monnaie`. ”Monnaie” är en knepig fransk ”falsk vän”, eftersom ”money” och ”monnaie” inte är synonymer. En bättre översättning som en människa kanske skulle välja är `Je n'ai pas d'argent`, eftersom den bättre förmedlar innebörden att du inte har några pengar (snarare än ”växel”, vilket är betydelsen av ”monnaie”).

![monnaie](../../../../translated_images/sv/monnaie.606c5fa8369d5c3b.webp)

> Bild av [Jen Looper](https://twitter.com/jenlooper)

Om en ML-modell tränas på tillräckligt många mänskliga översättningar kan den förbättra översättningarnas korrekthet genom att identifiera vanliga mönster i texter som tidigare har översatts av expertöversättare som behärskar båda språken.

### Valfri övning – maskinöversättning

`TextBlob.translate()` togs bort i TextBlob 0.18.0. De lokala sentimentövningarna nedan använder `TextBlob` och kräver ingen översättningstjänst. Om du vill utforska maskinöversättning kan du välja att använda `GoogleTranslator` från `deep-translator` biblioteket.

Direktöversättning är valfritt. Om du har internetåtkomst och Google Translate är tillgängligt installerar du biblioteken i din aktiva Python-miljö:

```bash
python -m pip install deep-translator textblob
```

Prova den berömda första raden i **Stolthet och fördom**. När du kör det här exemplet skickas meningen till Googles externa översättningstjänst. Använd därför endast den här publicerade texten av Jane Austen, aldrig personlig, privat eller känslig text:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate kan ge en översättning som: ”C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!”. Det här är ett exempel, inte ett resultat från din aktuella körning. Det exakta resultatet kan ändras när tjänsten uppdateras.

Jämför den med den franska översättningen från 1932 av V. Leconte och Ch. Pressoir:

”C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.”

Versionen från 1932 innehåller detaljer utöver den ursprungliga meningen. Använd exemplen för att fundera på hur olika översättningsval kan påverka betydelse och sammanhang. Varken maskinöversättning eller mänsklig översättning är alltid bättre.

> Vad är det som händer här? I bakgrunden `GoogleTranslator` används Google Translate, en avancerad AI som kan analysera miljontals fraser för att förutsäga de bästa formuleringarna för uppgiften. Det här exemplet kräver internetanslutning men ingen API-nyckel. Texten skickas till en extern tjänst, så använd inte känslig eller privat text. Tjänstens tillgänglighet och anropsbegränsningar kan påverka övningen.

Om du inte kommer åt Google Translate, eller om tjänsten inte är tillgänglig eller har nått sin anropsgräns, hoppar du över direktöversättningen och använder de två exemplen ovan. Du behöver inte kunna franska eller installera något bibliotek: den engelska meningen säger att en rik, ogift man förväntas vilja ha en hustru. Texten från 1932 fortsätter med att beskriva hur grannarna betraktar honom som en möjlig make åt sina döttrar. Det sammanhanget kan hjälpa dig att diskutera betydelsen, men en längre text är inte i sig ett tecken på korrekthet eller ton. Fundera sedan på följande:

- Vilka idéer från den engelska meningen finns med i respektive exempel? Vilken ytterligare idé finns med i texten från 1932?
- Hur påverkar det tillagda sammanhanget betydelsen och korrektheten?
- Vad kan du lägga märke till när det gäller längd och formuleringar? Vilka bedömningar av den exakta betydelsen eller tonen skulle kräva att du kan franska?
- Blir en översättning automatiskt bättre om man lägger till detaljer? Varför eller varför inte?

✅ Om direktöversättning är tillgänglig kan du prova några fler meningar. Jämför resultaten med exemplen och diskutera när olika översättningsval kan vara användbara.

## Sentimentanalys

Ett annat område där maskininlärning kan fungera mycket bra är sentimentanalys. Ett sätt att analysera sentiment utan ML är att identifiera ord och fraser som är ”positiva” respektive ”negativa”. När du sedan får en ny text beräknar du det sammanlagda värdet för de positiva, negativa och neutrala orden för att avgöra textens övergripande sentiment. 

Det här tillvägagångssättet är lätt att lura, vilket du kanske såg i Marvin-uppgiften – meningen `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` uttrycker ett sarkastiskt, negativt sentiment, men den enkla algoritmen uppfattar ”great”, ”wonderful” och ”glad” som positiva och ”waste”, ”lost” och ”dark” som negativa. Det övergripande sentimentet påverkas av dessa motstridiga ord.

✅ Stanna upp en stund och fundera på hur vi människor förmedlar sarkasm. Röstens tonfall spelar en stor roll. Försök säga frasen ”Well, that film was awesome” på olika sätt och upptäck hur rösten förmedlar betydelse.

### Metoder med ML

Med ML skulle man manuellt samla in positiva och negativa texter – inlägg på sociala medier, filmrecensioner eller vad som helst där en människa har satt ett betyg *och* en skriftlig åsikt. Sedan kan NLP-tekniker tillämpas på åsikterna och betygen, så att mönster framträder (till exempel innehåller positiva filmrecensioner oftare frasen ”Oscar worthy” än negativa filmrecensioner, och positiva restaurangrecensioner använder ”gourmet” mycket oftare än ”disgusting”).

> ⚖️ **Exempel**: Om du arbetade på en politikers kontor och en ny lag diskuterades kanske väljare skulle mejla kontoret både för och emot den aktuella lagen. Anta att du får i uppgift att läsa mejlen och sortera dem i två högar: *för* och *emot*. Om det kom in många mejl skulle det kännas överväldigande att försöka läsa dem allihop. Vore det inte bra om en bot kunde läsa dem åt dig, förstå dem och tala om i vilken hög varje mejl hörde hemma? 
> 
> Ett sätt att göra det är att använda maskininlärning. Du skulle träna modellen med en del av *emot* mejlen och en del av *för* mejlen. Modellen skulle tendera att koppla fraser och ord till antingen emot- eller för-sidan, *men den skulle inte förstå innehållet*, utan bara att vissa ord och mönster oftare förekom i ett *mejl som var emot* eller ett *mejl som var för* . Du skulle kunna testa den med mejl som du inte använt för att träna modellen och se om den kom fram till samma slutsats som du. När du väl var nöjd med modellens korrekthet skulle du kunna behandla framtida mejl utan att behöva läsa vart och ett.

✅ Påminner den här processen om sådant du har gjort i tidigare lektioner?

## Övning – meningar med sentiment

Sentiment mäts med en *polaritet* från -1 till 1, där -1 är det mest negativa sentimentet och 1 det mest positiva. Sentiment mäts också med ett värde från 0 till 1 för objektivitet (0) och subjektivitet (1).

Ta en ny titt på Jane Austens *Stolthet och fördom*. Texten finns tillgänglig här på [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Exemplet nedan visar ett kort program som analyserar sentimentet i bokens första och sista mening och visar polariteten och subjektiviteten/samt objektiviteten.

Den här övningen körs lokalt med TextBlob, som ingår i [kursens krav](../../../../requirements.txt). Om du bara gör den här övningen installerar du det med `python -m pip install textblob` i din aktiva miljö. Du behöver inte hämta boken eller `deep-translator` beräkna sentimentvärdet för de här två meningarna.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Läs av `polarity` och `subjectivity` värdena som skrivs ut intill varje mening. Vilken mening bedömer TextBlob som mer positiv? Jämför det resultatet med din egen tolkning av orden *good fortune* och *warmest gratitude*.

## Utmaning – undersök sentimentpolariteten

Din uppgift är att med hjälp av sentimentpolaritet ta reda på om *Stolthet och fördom* innehåller fler helt positiva meningar än helt negativa. I den här uppgiften kan du anta att ett polaritetsvärde på 1 respektive -1 betyder helt positivt respektive helt negativt.

**Steg:**

1. Välj **Plain Text UTF-8** på [boksidan på Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Spara den som `pride.txt` bredvid den notebook du ska köra. Ta bort metadata i början och slutet så att bara bokens text återstår. För den här övningen med hela boken behöver TextBlob också NLTK:s engelska meningsdelare: kör `python -m nltk.downloader punkt_tab` en gång i din aktiva miljö.
2. Öppna filen i Python och hämta innehållet som en sträng
3. Skapa ett TextBlob-objekt med boksträngen
4. Analysera varje mening i boken i en loop
   1. Om polariteten är 1 eller -1 lagrar du meningen i en array eller lista med positiva eller negativa meddelanden
5. Skriv till sist ut alla positiva och negativa meningar (var för sig) och antalet av varje sort.

Här är en exempel- [lösning](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Kunskapskontroll

1. Sentimentet baseras på orden i meningen, men förstår koden *orden* ?
2. Tycker du att sentimentpolariteten stämmer, eller med andra ord: *håller du med* om värdena?
   1. I synnerhet, håller du med om eller invänder du mot den helt **positiva** polariteten i följande meningar?
      * ”Vilken utmärkt far ni har, flickor!”, sade hon när dörren hade stängts.
      * ”Jag antar att er granskning av mr Darcy är avslutad”, sade miss Bingley. ”Och vad är resultatet, om jag får fråga?” ”Jag är helt övertygad om att mr Darcy inte har något fel.
      * Så märkligt sådant här kan hända!
      * Jag avskyr sådant där mer än något annat i världen.
      * Charlotte är sannerligen en utmärkt hushållerska.
      * ”Det här är verkligen underbart”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. De följande tre meningarna fick ett absolut positivt sentimentvärde, men vid närmare läsning är de inte positiva meningar. Varför trodde sentimentanalysen att de var positiva?
      * Glad blir jag när hans vistelse på Netherfield är över!” ”Jag önskar att jag kunde säga något för att trösta dig”, svarade Elizabeth; ”men det står helt utanför min makt.
      * Om jag bara kunde se dig lycklig!
      * Vår bedrövelse, kära Lizzy, är mycket stor.
   3. Håller du med om eller motsätter du dig den absoluta **negativa** polariteten i följande meningar?
      - Alla äcklas av hans stolthet.
      - ”Jag skulle vilja veta hur han beter sig bland främlingar.” ”Det ska du få höra – men bered dig på något mycket förfärligt.”
      - Pausen var förfärlig för Elizabeth.
      - Det skulle vara förfärligt!

✅ Alla Jane Austen-entusiaster vet att hon ofta använder sina böcker för att kritisera de mer löjliga aspekterna av det engelska samhället under regenttiden. Elizabeth Bennett, huvudpersonen i *Stolthet och fördom*, är en skarp iakttagare av samhället (precis som författaren) och hennes språk är ofta rikt på nyanser. Till och med mr Darcy (, berättelsens kärleksintresse,) lägger märke till Elizabeths lekfulla och retfulla språkbruk: ”Jag har känt dig tillräckligt länge för att veta att du finner stort nöje i att då och då hävda åsikter som faktiskt inte är dina egna.”

---

## 🚀Utmaning

Kan du göra Marvin ännu bättre genom att extrahera andra egenskaper från användarens indata?

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Repetition och självstudier

Det finns många sätt att uppskatta sentiment från text. Tänk på affärstillämpningar som skulle kunna använda den här tekniken och hur de skulle kunna gå snett. Gå tillbaka till *Stolthet och fördom* exemplen ovan: vilket sammanhang eller vilken nyans missar en poäng baserad på ord?

## Uppgift 

[Poetisk frihet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->