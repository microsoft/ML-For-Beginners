# Strojové učení pro překlad a analýzu sentimentu

V předchozích lekcích jste se naučili vytvořit základního bota pomocí `TextBlob`, knihovny, která na pozadí využívá strojové učení k provádění základních úloh zpracování přirozeného jazyka, jako je extrakce jmenných frází. Další důležitou výzvou výpočetní lingvistiky je přesný _překlad_ věty z jednoho mluveného nebo psaného jazyka do jiného.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Překlad je velmi obtížný problém, který ještě komplikuje skutečnost, že existují tisíce jazyků a každý může mít velmi odlišná gramatická pravidla. Jedním z přístupů je převést formální gramatická pravidla jednoho jazyka, například angličtiny, do struktury nezávislé na jazyce a poté větu přeložit převodem zpět do jiného jazyka. Tento přístup znamená, že byste postupovali takto:

1. **Identifikace**. Identifikujte nebo označte slova ve vstupním jazyce jako podstatná jména, slovesa atd.
2. **Vytvoření překladu**. Vytvořte přímý překlad každého slova ve formátu cílového jazyka.

### Příklad věty: z angličtiny do irštiny

V angličtině má věta _Cítím se šťastně_ tři slova v tomto pořadí:

- **podmět** (já)
- **sloveso** (cítím)
- **přídavné jméno** (šťastně)

V irštině má však stejná věta zcela odlišnou gramatickou strukturu – emoce jako "*šťastný*" nebo "*smutný*" se vyjadřují jako něco, co je *na* vás.

Anglická fráze `I feel happy` se v irštině řekne `Tá athas orm`. Doslovný *doslovný* překlad by zněl `Happy is upon me`.

Irský mluvčí by při překladu do angličtiny řekl `I feel happy`, nikoli `Happy is upon me`, protože rozumí významu věty, i když se slova i struktura věty liší.

Formální pořadí slov ve větě v irštině je:

- **sloveso** (Tá neboli je)
- **přídavné jméno** (áthas neboli šťastný)
- **podmět** (orm neboli na mně)

## Překlad

Primitivní překladový program by mohl překládat pouze slova a ignorovat strukturu věty.

✅ Pokud jste se jako dospělí naučili druhý (nebo třetí či další jazyk) možná jste začali tím, že jste přemýšleli ve svém rodném jazyce, v duchu si překládali jednotlivá slova do druhého jazyka a pak vyslovili svůj překlad. Primitivní počítačové překladové programy fungují podobně. Abyste dosáhli plynulosti, je důležité tuto fázi překonat!

Primitivní překlad vede k chybným (a někdy i velmi legračním) překladům: `I feel happy` se doslova překládá jako `Mise bhraitheann athas` v irštině. To znamená (doslova) `me feel happy` a nejde o správnou irskou větu. Přestože se anglicky a irsky mluví na dvou těsně sousedících ostrovech, jde o velmi odlišné jazyky s odlišnou gramatickou strukturou.

> Můžete se podívat na několik videí o irských jazykových tradicích, například na [toto](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Přístupy založené na strojovém učení

Dosud jste se seznámili s přístupem ke zpracování přirozeného jazyka založeným na formálních pravidlech. Jiným přístupem je ignorovat význam slov a _místo toho pomocí strojového učení odhalovat vzorce_. To může fungovat při překladu, pokud máte k dispozici hodně textů (jeden *korpus*) nebo texty (*korpusy*) v původním i cílovém jazyce.

Uvažujme například případ románu *Pýcha a předsudek*, slavného anglického románu, který Jane Austenová napsala v roce 1813. Pokud si obstaráte knihu v angličtině a její lidský překlad do *francouzštiny*, můžete v jednom jazyce najít fráze, které jsou do druhého _idiomaticky_ přeloženy. Za chvíli si to sami vyzkoušíte.

Když se například anglická fráze jako `I have no money` doslovně přeloží do francouzštiny, může vzniknout `Je n'ai pas de monnaie`. „Monnaie“ je zrádné francouzské falešné přátele, protože „money“ a „monnaie“ nejsou synonyma. Lepší lidský překlad by mohl znít `Je n'ai pas d'argent`, protože lépe vystihuje význam, že nemáte žádné peníze (a ne „drobné“, což je význam slova „monnaie“).

![monnaie](../../../../translated_images/cs/monnaie.606c5fa8369d5c3b.webp)

> Obrázek: [Jen Looper](https://twitter.com/jenlooper)

Pokud má model strojového učení k dispozici dostatek lidských překladů, na jejichž základě může vytvořit model, dokáže zpřesnit překlady tím, že odhalí běžné vzorce v textech, které již přeložili odborní mluvčí obou jazyků.

### Cvičení – překlad

`TextBlob.translate()` bylo odebráno z TextBlob 0.18.0. K překladu vět místo toho použijte `GoogleTranslator` z knihovny `deep-translator` . Pro níže uvedené cvičení analýzy sentimentu ponechte `TextBlob` .

Nainstalujte knihovny do aktivního prostředí Pythonu:

```bash
python -m pip install deep-translator textblob
```

Vyzkoušejte slavnou úvodní větu románu **Pýcha a předsudek**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Překladač Google může vytvořit například tento překlad: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Přesný výstup se může měnit podle aktualizací služby.

Lze tvrdit, že tento strojový překlad je ve skutečnosti mnohem přesnější než francouzský překlad knihy z roku 1932 od V. Leconteho a Ch. Pressoira:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

V tomto případě je překlad vytvořený pomocí strojového učení lepší než překlad lidský, který do originálu zbytečně vkládá slova, aby byl „jasnější“.

> Co se tu děje? Na pozadí `GoogleTranslator` využívá Překladač Google, sofistikovanou umělou inteligenci, která dokáže analyzovat miliony frází a odhadnout nejvhodnější formulace pro daný úkol. Tento příklad vyžaduje připojení k internetu, ale nevyžaduje klíč API. Text se odesílá externí službě, proto nepoužívejte citlivé ani soukromé texty. Dostupnost služby a limity požadavků mohou ovlivnit průběh cvičení.

✅ Vyzkoušejte ještě několik vět. Který překlad je lepší – strojový, nebo lidský? V jakých případech?

## Analýza sentimentu

Další oblastí, ve které může strojové učení velmi dobře fungovat, je analýza sentimentu. Přístup k sentimentu bez strojového učení spočívá ve vyhledávání slov a frází, které jsou „pozitivní“ a „negativní“. U nového textu se pak sečtou hodnoty pozitivních, negativních a neutrálních slov, aby se určil celkový sentiment. 

Tento přístup lze snadno oklamat, jak jste možná viděli v úloze Marvin – věta `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` vyjadřuje sarkastický, negativní sentiment, ale jednoduchý algoritmus označí slova „skvělý“, „úžasný“ a „rád“ jako pozitivní a slova „plýtvání“, „ztratil“ a „temný“ jako negativní. Celkový sentiment pak ovlivní tato protichůdná slova.

✅ Zastavte se na chvíli a zamyslete se, jak jako lidé vyjadřujeme sarkasmus. Velkou roli hraje intonace. Zkuste různými způsoby říct frázi „No, ten film byl úžasný“ a zjistěte, jak váš hlas vyjadřuje význam.

### Přístupy založené na strojovém učení

Přístup založený na strojovém učení spočívá v ručním shromáždění negativních a pozitivních textů – tweetů, filmových recenzí nebo čehokoli, u čeho člověk udělil hodnocení *a* napsal svůj názor. Na názory a hodnocení pak lze použít techniky NLP, aby se objevily vzorce (například pozitivní filmové recenze častěji než negativní obsahují frázi „hodný Oscara“ nebo pozitivní recenze restaurací mnohem častěji používají slovo „gurmánský“ než „nechutný“).

> ⚖️ **Příklad**: Pokud byste pracovali v kanceláři politika a projednával by se nový zákon, občané by mohli posílat e-maily, ve kterých by zákon podporovali, nebo e-maily, ve kterých by byli proti němu. Představme si, že máte za úkol přečíst e-maily a roztřídit je na dvě hromádky: *pro* a *proti*. Pokud by e-mailů bylo hodně, mohlo by vás jejich čtení zahltit. Nebylo by skvělé, kdyby je za vás mohl přečíst bot, porozumět jim a říct vám, do které hromádky každý e-mail patří? 
> 
> Jedním ze způsobů, jak toho dosáhnout, je použít strojové učení. Model byste natrénovali na části e-mailů *proti* a části e-mailů *pro* . Model by si spojoval fráze a slova s názory proti zákonu a pro zákon, *ale nerozuměl by žádnému z jejich obsahů*, – pouze by věděl, že určitá slova a vzorce se častěji objevují v e-mailu *proti* nebo *pro* . Otestovali byste ho na e-mailech, které jste nepoužili k trénování, a ověřili, zda dospěl ke stejnému závěru jako vy. Až byste byli s přesností modelu spokojeni, mohli byste zpracovávat budoucí e-maily, aniž byste každý z nich museli číst.

✅ Připomíná vám tento postup něco, co jste dělali v předchozích lekcích?

## Cvičení – věty a sentiment

Sentiment se měří pomocí hodnoty *polarity* od -1 do 1, kde -1 představuje nejnegativnější sentiment a 1 nejpozitivnější. Objektivita se měří také skóre od 0 do 1 (0) a subjektivita. (1).

Znovu se podívejte na román Jane Austenové *Pýcha a předsudek*. Text je k dispozici zde na webu [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Níže uvedená ukázka představuje krátký program, který analyzuje sentiment první a poslední věty knihy a zobrazuje polaritu sentimentu a skóre subjektivity/a objektivity.

V následujícím úkolu byste měli použít `TextBlob` knihovnu (popsanou výše) k určení `sentiment` (nemusíte si psát vlastní nástroj pro výpočet sentimentu) .

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Zobrazí se následující výstup:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Výzva – ověřte polaritu sentimentu

Vaším úkolem je pomocí polarity sentimentu určit, zda má román *Pýcha a předsudek* více naprosto pozitivních vět než naprosto negativních. Pro tento úkol můžete předpokládat, že skóre polarity 1 nebo -1 znamená naprosto pozitivní, respektive negativní sentiment.

**Postup:**

1. Stáhněte si [kopii románu Pýcha a předsudek](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) z webu Project Gutenberg jako soubor .txt. Odstraňte metadata ze začátku a konce souboru a ponechte pouze původní text
2. Otevřete soubor v Pythonu a načtěte jeho obsah jako řetězec
3. Vytvořte objekt TextBlob z řetězce obsahujícího knihu
4. Pomocí cyklu analyzujte každou větu v knize
   1. Pokud je polarita 1 nebo -1, uložte větu do pole nebo seznamu pozitivních či negativních zpráv
5. Na konci vypište všechny pozitivní a negativní věty (odděleně) a uveďte jejich počet.

Zde je ukázkové [řešení](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Ověření znalostí

1. Sentiment se určuje podle slov použitých ve větě, ale rozumí kód těmto *slovům* ?
2. Myslíte si, že je polarita sentimentu přesná? Jinými slovy, *souhlasíte* s těmito skóre?
   1. Souhlasíte zejména s tím, že následující věty mají naprosto **pozitivní** polaritu?
      * „To máte, děvčata, skvělého otce!,“ řekla, když se zavřely dveře.
      * „Vaše zkoumání pana Darcyho je skončeno, předpokládám,“ řekla slečna Bingleyová. „A jaký je, prosím, výsledek?“ „Jsem naprosto přesvědčena, že pan Darcy nemá žádnou chybu.“
      * Jak podivuhodně se takové věci stávají!
      * Na světě nesnáším nic víc než takové věci.
      * Charlotte je jistě skvělá hospodyně.
      * „To je opravdu báječné!
      * Jsem tak šťastná!
      * Váš nápad s poníky je báječný.
   2. Následující tři věty získaly skóre naprosto pozitivního sentimentu, ale při bližším čtení nejde o pozitivní věty. Proč analýza sentimentu usoudila, že jsou pozitivní?
      * Budu šťastná, až jeho pobyt v Netherfieldu skončí!.“ „Kéž bych vám mohla říci něco, co by vás potěšilo,“ odpověděla Elizabeth, „ale to je zcela mimo mé možnosti.“
      * Kdybych vás jen mohla vidět šťastnou!
      * Naše trápení, milá Lizzy, je velmi veliké.
   3. Souhlasíte, nebo nesouhlasíte s tím, že následující věty mají naprosto **negativní** polaritu?
      - Všichni jsou znechuceni jeho pýchou.
      - „Ráda bych věděla, jak se chová mezi cizími lidmi.“ „To se tedy dozvíte – připravte se ale na něco příšerného.“
      - Elizabeth považovala tu odmlku za příšernou.
      - Bylo by to příšerné!

✅ Každý obdivovatel Jane Austenové ví, že ve svých knihách často kritizuje směšnější stránky anglické společnosti v období regentství. Elizabeth Bennetová, hlavní postava románu *Pýcha a předsudek*, je bystrá pozorovatelka společnosti (stejně jako autorka) a její jazyk je často velmi jemně odstíněný. Dokonce i pan Darcy, (muž, do kterého se hlavní hrdinka zamiluje,) si všímá Elizabethina hravého a škádlivého způsobu vyjadřování: „Znám vás už dost dlouho na to, abych věděl, že se ráda bavíte tím, že občas zastáváte názory, které ve skutečnosti nejsou vaše.“

---

## 🚀Výzva

Dokážete Marvina ještě vylepšit tím, že ze vstupu uživatele získáte další vlastnosti?

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Opakování a samostudium

Existuje mnoho způsobů, jak z textu získat sentiment. Zamyslete se nad obchodními aplikacemi, které by mohly tuto techniku využít. Přemýšlejte o tom, jak se to může pokazit. Přečtěte si více o pokročilých systémech připravených pro podnikové nasazení, které analyzují sentiment, jako je [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Vyzkoušejte některé z výše uvedených vět z Pýchy a předsudku a zjistěte, zda dokáže rozpoznat nuance.

## Zadání 

[Básnická licence](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->