# Překlad a analýza sentimentu pomocí ML

V předchozích lekcích jste se naučili, jak vytvořit základního bota pomocí `TextBlob`, knihovny, která na pozadí využívá ML k provádění základních úloh NLP, jako je extrakce jmenných frází. Další důležitou výzvou v počítačové lingvistice je přesný _překlad_ věty z jednoho mluveného nebo psaného jazyka do jiného.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Překlad je velmi obtížný problém, který ještě komplikuje skutečnost, že existují tisíce jazyků a každý může mít velmi odlišná gramatická pravidla. Jedním z přístupů je převést formální gramatická pravidla jednoho jazyka, například angličtiny, na strukturu nezávislou na konkrétním jazyce a poté ji přeložit převedením zpět do jiného jazyka. Tento přístup znamená, že byste postupovali takto:

1. **Identifikace**. Identifikujte nebo označte slova ve vstupním jazyce jako podstatná jména, slovesa atd.
2. **Vytvoření překladu**. Vytvořte přímý překlad každého slova ve formátu cílového jazyka.

### Příklad věty: z angličtiny do irštiny

V „angličtině“ má věta _Cítím se šťastně_ tři slova v tomto pořadí:

- **podmět** (já)
- **sloveso** (cítím)
- **přídavné jméno** (šťastný)

V irštině má však stejná věta velmi odlišnou gramatickou strukturu – emoce jako "*šťastný*" nebo "*smutný*" se vyjadřují tak, že jsou *na* vás.

Anglické spojení `I feel happy` by se do irštiny přeložilo jako `Tá athas orm`. Doslovný *doslovný* překlad by zněl `Happy is upon me`.

Irsky mluvící člověk by to do angličtiny přeložil jako `I feel happy`, nikoli jako `Happy is upon me`, protože rozumí významu věty, i když jsou slova i její struktura odlišné.

Formální pořadí slov ve větě v irštině je:

- **sloveso** (Tá, tedy je)
- **přídavné jméno** (áthas, tedy šťastný)
- **podmět** (orm, tedy na mně)

## Překlad

Jednoduchý překladový program by mohl překládat pouze slova a ignorovat strukturu věty.

✅ Pokud jste se jako dospělí naučili druhý (nebo třetí či další) jazyk, možná jste nejprve přemýšleli ve svém rodném jazyce, v duchu překládali jednotlivá slova či pojmy do druhého jazyka a pak vyslovili svůj překlad. Podobně fungují jednoduché počítačové překladové programy. Abyste dosáhli plynulosti, je důležité se přes tuto fázi dostat!

Jednoduchý překlad vede ke špatným (a někdy i k veselým) chybným překladům: `I feel happy` se doslova překládá jako `Mise bhraitheann athas` v irštině. To znamená (doslova) `me feel happy` a nejde o platnou irskou větu. Přestože se anglicky a irsky mluví na dvou blízkých sousedních ostrovech, jde o velmi odlišné jazyky s odlišnou gramatickou strukturou.

> Můžete se podívat na videa o irských jazykových tradicích, například na [toto video](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Přístupy strojového učení

Dosud jste se seznámili s přístupem k zpracování přirozeného jazyka založeným na formálních pravidlech. Další možností je ignorovat význam slov a _místo toho pomocí strojového učení rozpoznávat vzorce_. To může při překladu fungovat, pokud máte mnoho textů (korpus *korpus*) nebo texty (*korpusy*) v původním i cílovém jazyce.

Uvažujme například případ románu *Pýcha a předsudek*, známého anglického románu, který Jane Austenová napsala v roce 1813. Když porovnáte knihu v angličtině s jejím lidským překladem do *francouzštiny*, mohli byste v jednom jazyce najít fráze, které jsou do druhého přeloženy _idiomaticky_ . Za chvíli si to vyzkoušíte.

Například když se anglická fráze, jako je `I have no money` doslova přeloží do francouzštiny, může vzniknout `Je n'ai pas de monnaie`. „Monnaie“ je záludný francouzský „falešný přítel“, protože „money“ a „monnaie“ nejsou synonyma. Lepší lidský překlad by mohl znít `Je n'ai pas d'argent`, protože lépe vystihuje, že nemáte žádné peníze (a ne „drobné“, což je význam slova „monnaie“).

![monnaie](../../../../translated_images/cs/monnaie.606c5fa8369d5c3b.webp)

> Obrázek: [Jen Looper](https://twitter.com/jenlooper)

Pokud má model ML dostatek lidských překladů, na kterých lze model natrénovat, může zlepšit přesnost překladů tím, že rozpozná běžné vzorce v textech, které už přeložili zkušení lidští mluvčí obou jazyků.

### Volitelné cvičení – strojový překlad

`TextBlob.translate()` byla odstraněna v TextBlob 0.18.0. Níže uvedená místní cvičení na analýzu sentimentu používají `TextBlob` a nevyžadují překladatelskou službu. Pokud chcete strojový překlad prozkoumat, můžete použít `GoogleTranslator` z knihovny `deep-translator` .

Živý překlad je volitelný. Pokud máte přístup k internetu a je dostupný Překladač Google, nainstalujte knihovny do aktivního prostředí Pythonu:

```bash
python -m pip install deep-translator textblob
```

Vyzkoušejte slavnou úvodní větu románu **Pýcha a předsudek**. Při spuštění tohoto příkladu se věta odešle do externí překladatelské služby společnosti Google. Používejte proto pouze tento zveřejněný text Jane Austenové, nikdy osobní, soukromý ani citlivý text:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Překladač Google může vytvořit například tento překlad: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Jde o ukázkový příklad, nikoli o výstup vašeho aktuálního spuštění; přesný výsledek se může měnit podle aktualizací služby.

Porovnejte jej s francouzským překladem knihy z roku 1932 od V. Leconta a Ch. Pressoira:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

Verze z roku 1932 obsahuje podrobnosti, které v původní větě nejsou. Na ukázkách se zamyslete nad tím, jak mohou volby při překladu ovlivnit význam a kontext; strojový ani lidský překlad není vždy lepší.

> Co se tu děje? Na pozadí `GoogleTranslator` využívá Překladač Google, sofistikovanou umělou inteligenci, která dokáže analyzovat miliony frází a předpovídat nejlepší formulace pro daný úkol. Tento příklad vyžaduje připojení k internetu, ale nepotřebujete k němu klíč API. Text se odesílá do externí služby, proto nepoužívejte citlivý ani soukromý text. Dostupnost služby a limity počtu požadavků mohou ovlivnit průběh cvičení.

Pokud nemáte k Překladači Google přístup nebo je nedostupný či omezený limitem požadavků, přeskočte živý příklad a použijte dvě výše uvedené ukázky. Nemusíte znát francouzštinu ani instalovat knihovnu: anglická věta říká, že se od bohatého svobodného muže očekává, že bude chtít manželku. Text z roku 1932 dále popisuje, jak ho sousedé považují za možného ženicha pro své dcery. Tento kontext vám pomůže diskutovat o významu, ale samotná délka neukazuje přesnost ani tón. Pak se zamyslete nad těmito otázkami:

- Které myšlenky z anglické věty se objevují v každé ukázce? Jaká další myšlenka se objevuje v textu z roku 1932?
- Jak tento doplněný kontext ovlivňuje význam a přesnost?
- Čeho si můžete všimnout na délce a formulacích? Které úsudky o přesném významu či tónu by vyžadovaly znalost francouzštiny?
- Zlepšuje doplnění podrobností překlad automaticky? Proč ano, nebo proč ne?

✅ Pokud je živý překlad dostupný, vyzkoušejte další věty. Porovnejte výsledky s poskytnutými ukázkami a diskutujte o tom, kdy mohou být různé překladové volby užitečné.

## Analýza sentimentu

Další oblastí, ve které může strojové učení velmi dobře fungovat, je analýza sentimentu. Přístup k analýze sentimentu bez ML spočívá v rozpoznávání „pozitivních“ a „negativních“ slov a frází. U nového textu se pak sečtou hodnoty pozitivních, negativních a neutrálních slov a určí se celkový sentiment. 

Tento přístup lze snadno oklamat, jak jste možná viděli v úloze Marvin – věta `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` vyjadřuje sarkastický, negativní sentiment, ale jednoduchý algoritmus rozpozná slova „skvělý“, „úžasný“ a „rád“ jako pozitivní a slova „plýtvání“, „ztratil“ a „temný“ jako negativní. Celkový sentiment ovlivňují tato protichůdná slova.

✅ Zastavte se na chvíli a zamyslete se nad tím, jak lidé vyjadřují sarkasmus. Velkou roli hraje intonace. Zkuste různými způsoby vyslovit frázi „No, ten film byl úžasný“ a zjistěte, jak váš hlas vyjadřuje význam.

### Přístupy ML

Přístup ML by spočíval v tom, že bychom ručně shromáždili negativní a pozitivní texty – příspěvky na Twitteru, filmové recenze nebo cokoli, čemu člověk přiřadil hodnocení *a* napsaný názor. Poté lze na názory a hodnocení použít techniky NLP a odhalit vzorce (například pozitivní filmové recenze častěji obsahují frázi „hodný Oscara“ než negativní recenze, případně pozitivní recenze restaurací mnohem častěji uvádějí „gurmánský“ než „nechutný“).

> ⚖️ **Příklad**: Pokud byste pracovali v kanceláři politika a projednával se nový zákon, voliči by mohli kanceláři psát e-maily na jeho podporu nebo proti němu. Představme si, že máte za úkol přečíst e-maily a roztřídit je na dvě hromádky: *pro* a *proti*. Pokud by e-mailů bylo hodně, mohlo by vás zahltit jejich čtení. Nebylo by skvělé, kdyby je za vás bot všechny přečetl, porozuměl jim a řekl vám, do které hromádky každý e-mail patří? 
> 
> Jedním ze způsobů, jak toho dosáhnout, je použít strojové učení. Model byste natrénovali na části *proti návrhu* e-mailů a části *podporujících návrh* e-mailů. Model by si spojoval fráze a slova se stranou odpůrců či zastánců návrhu, *ale obsahu by nerozuměl*, pouze by se naučil, že určitá slova a vzorce se častěji vyskytují v e-mailu *odpůrců* nebo *zastánců* návrhu. Mohli byste ho otestovat na e-mailech, které jste při trénování nepoužili, a zjistit, zda dospěl ke stejnému závěru jako vy. Jakmile byste byli s přesností modelu spokojeni, mohli byste zpracovávat další e-maily, aniž byste museli každý z nich číst.

✅ Připomíná vám tento postup procesy, které jste použili v předchozích lekcích?

## Cvičení – věty vyjadřující sentiment

Sentiment se měří pomocí *polarity* v rozsahu od -1 do 1, kde -1 znamená nejnegativnější sentiment a 1 nejpozitivnější. Objektivita se měří také skóre od 0 do 1 (0) a subjektivita. (1).

Podívejte se znovu na román Jane Austenové *Pýcha a předsudek*. Text je dostupný zde na webu [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Níže uvedená ukázka představuje krátký program, který analyzuje sentiment první a poslední věty knihy a zobrazuje jejich polaritu sentimentu a skóre subjektivity/a objektivity.

Toto cvičení běží lokálně pomocí TextBlob, který je součástí [požadavků kurzu](../../../../requirements.txt). Pokud děláte pouze toto cvičení, nainstalujte jej pomocí `python -m pip install textblob` ve svém aktivním prostředí. Nepotřebujete stáhnout knihu ani `deep-translator` vyhodnotit tyto dvě věty.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Přečtěte si hodnoty `polarity` a `subjectivity` vytištěné vedle každé věty. Kterou větu TextBlob hodnotí jako pozitivnější? Porovnejte jeho volbu se svým čtením slov *dobrý osud* a *nejvřelejší vděčnost*.

## Výzva – ověřte polaritu sentimentu

Vaším úkolem je pomocí polarity sentimentu určit, zda má román *Pýcha a předsudek* více zcela pozitivních vět než zcela negativních. Pro tento úkol můžete předpokládat, že skóre polarity 1 nebo -1 znamená zcela pozitivní, respektive zcela negativní sentiment.

**Postup:**

1. Vyberte **Plain Text UTF-8** na stránce knihy [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Uložte ji jako `pride.txt` vedle notebooku, ve kterém budete pracovat. Odstraňte metadata na začátku a na konci tak, aby zůstal pouze text knihy. Pro toto cvičení s celou knihou potřebuje TextBlob také anglický tokenizér vět z NLTK: spusťte `python -m nltk.downloader punkt_tab` jednou ve svém aktivním prostředí.
2. Otevřete soubor v Pythonu a načtěte jeho obsah jako řetězec
3. Vytvořte objekt TextBlob z řetězce obsahujícího knihu
4. Pomocí cyklu analyzujte každou větu v knize
   1. Pokud je polarita 1 nebo -1, uložte větu do pole či seznamu pozitivních nebo negativních zpráv
5. Na konci vypište všechny pozitivní a negativní věty (odděleně) a počet vět v každé skupině.

Zde je ukázkové [řešení](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Ověření znalostí

1. Sentiment se určuje podle slov použitých ve větě, ale dokáže kód *porozumět* těmto slovům?
2. Myslíte si, že je polarita sentimentu přesná? Jinými slovy, *souhlasíte* s těmito skóre?
   1. Konkrétně, souhlasíte s tím, že polarita následujících vět je zcela **pozitivní** ?
      * „Jakého skvělého otce máte, děvčata!,“ řekla, když se zavřely dveře.
      * „Vaše hodnocení pana Darcyho je tedy u konce, předpokládám,“ řekla slečna Bingleyová. „A jaký je, prosím, výsledek?“ „Jsem naprosto přesvědčena, že pan Darcy nemá žádnou chybu.“
      * Jak podivuhodně se takové věci přihodí!
      * Na světě nemám nic tak nerada jako právě takové věci.
      * Charlotte je, troufám si říci, skvělá hospodyně.
      * „To je opravdu nádherné“!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Následující 3 věty byly ohodnoceny jako jednoznačně pozitivní, ale při bližším přečtení pozitivní nejsou. Proč analýza sentimentu usoudila, že jde o pozitivní věty?
      * Budu šťastná, až jeho pobyt v Netherfieldu skončí!“Kéž bych vám mohla říci něco, co by vás utěšilo,“ odpověděla Elizabeth; „ale to je zcela mimo mou moc.
      * Kdybych vás jen mohla vidět šťastnou!
      * Naše trápení, drahá Lizzy, je velmi veliké.
   3. Souhlasíte, nebo nesouhlasíte s jednoznačně **negativní** polaritou následujících vět?
      - Všichni jsou znechuceni jeho pýchou.
      - „Ráda bych věděla, jak se chová mezi cizími lidmi.“ „Tak to uslyšíte – ale připravte se na něco velmi děsivého.“
      - Ta odmlka byla pro Elizabethiny city děsivá.
      - Bylo by to děsivé!

✅ Každý obdivovatel Jane Austenové ví, že ve svých knihách často kritizuje směšnější stránky anglické společnosti v období regentství. Elizabeth Bennetová, hlavní postava románu *Pýcha a předsudek*, je bystrou pozorovatelkou společenského života (stejně jako autorka) a její jazyk je často velmi významově vrstevnatý. Dokonce i pan Darcy (muž, do něhož se hrdinka zamiluje) si všímá Elizabethina hravého a škádlivého užívání jazyka: „Znám vás už dost dlouho na to, abych věděl, že vám přináší velké potěšení občas zastávat názory, které ve skutečnosti nejsou vaše vlastní.“

---

## 🚀 Výzva

Dokážete Marvina ještě vylepšit tím, že z uživatelského vstupu získáte další rysy?

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Opakování a samostudium

Existuje mnoho způsobů, jak odhadovat sentiment textu. Zamyslete se nad obchodními aplikacemi, které by tuto techniku mohly využívat, a nad tím, jak by mohly selhat. Vraťte se k *Pýcha a předsudek* příkladům výše: Jaký kontext nebo nuance skóre založené na slovech přehlíží?

## Zadání 

[Básnická licence](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->