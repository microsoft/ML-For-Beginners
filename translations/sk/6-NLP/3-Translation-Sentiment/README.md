# Preklad a analýza sentimentu pomocou ML

V predchádzajúcich lekciách ste sa naučili vytvoriť základného bota pomocou `TextBlob`, knižnice, ktorá na pozadí využíva ML na vykonávanie základných úloh NLP, ako je extrakcia menných fráz. Ďalšou dôležitou výzvou výpočtovej lingvistiky je presný _preklad_ vety z jedného hovoreného alebo písaného jazyka do druhého.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Preklad je veľmi náročná úloha, ktorú ešte sťažuje skutočnosť, že existujú tisíce jazykov a každý z nich môže mať veľmi odlišné gramatické pravidlá. Jedným z prístupov je previesť formálne gramatické pravidlá jedného jazyka, napríklad angličtiny, na štruktúru nezávislú od konkrétneho jazyka a potom ju preložiť tak, že sa prevedie späť do iného jazyka. Tento prístup zahŕňa nasledujúce kroky:

1. **Identifikácia**. Identifikujte alebo označte slová vo vstupnom jazyku ako podstatné mená, slovesá atď.
2. **Vytvorenie prekladu**. Vytvorte priamy preklad každého slova vo formáte cieľového jazyka.

### Príklad vety: z angličtiny do írčiny

V „angličtine“ má veta _Cítim sa šťastne_ tri slová v tomto poradí:

- **podmet** (ja)
- **sloveso** (cítim)
- **prídavné meno** (šťastný)

V „írčine“ má však tá istá veta veľmi odlišnú gramatickú štruktúru – emócie ako "*šťastný*" alebo "*smutný*" sa vyjadrujú ako niečo, čo je *na* tebe.

Anglická fráza `I feel happy` sa v írčine povie `Tá athas orm`. Doslovný *doslovný* preklad by znel `Happy is upon me`.

Írsky hovoriaci, ktorý prekladá do angličtiny, by povedal `I feel happy`, nie `Happy is upon me`, pretože rozumie významu vety, aj keď sú slová a štruktúra vety odlišné.

Formálne poradie slov vo vete v írčine je:

- **sloveso** (Tá alebo je)
- **prídavné meno** (athas, čiže šťastný)
- **podmet** (orm, čiže na mne)

## Preklad

Jednoduchý prekladový program by mohol prekladať iba slová a ignorovať štruktúru vety.

✅ Ak ste sa ako dospelí naučili druhý (alebo tretí či ďalší jazyk) možno ste najprv premýšľali vo svojom rodnom jazyku, v duchu prekladali jednotlivé slová pojmu do druhého jazyka a potom vyslovili svoj preklad. Podobne fungujú jednoduché počítačové prekladové programy. Aby ste dosiahli plynulosť, je dôležité prekonať túto fázu.!

Jednoduchý preklad vedie k zlým (a niekedy aj veselým) chybným prekladom: `I feel happy` sa doslovne prekladá ako `Mise bhraitheann athas` v írčine. To znamená (doslovne) `me feel happy` a nejde o platnú írsku vetu. Hoci sa angličtina a írčina používajú na dvoch susedných ostrovoch, sú to veľmi odlišné jazyky s odlišnou gramatickou štruktúrou.

> Môžete si pozrieť niekoľko videí o írskych jazykových tradíciách, napríklad [toto](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Prístupy strojového učenia

Doteraz ste sa oboznámili s prístupom k spracovaniu prirodzeného jazyka založeným na formálnych pravidlách. Ďalším prístupom je ignorovať význam slov a _namiesto toho pomocou strojového učenia rozpoznávať vzory_. Tento prístup môže fungovať pri preklade, ak máte veľké množstvo textov (a *korpus*) alebo texty (*korpusy*) v zdrojovom aj cieľovom jazyku.

Zvážte napríklad prípad románu *Pýcha a predsudok*, známeho anglického románu, ktorý Jane Austenová napísala v roku 1813. Ak si porovnáte anglickú knihu s jej ľudským prekladom do *francúzštiny*, môžete nájsť frázy, ktoré sú v jednom jazyku _idiomaticky_ preložené do druhého. O chvíľu si to vyskúšate.

Ak sa napríklad anglická fráza ako `I have no money` doslovne preloží do francúzštiny, môže vzniknúť `Je n'ai pas de monnaie`. „Monnaie“ je zradné francúzske „falošné príbuzné slovo“, pretože „money“ a „monnaie“ nie sú synonymá. Lepší preklad, ktorý by mohol vytvoriť človek, by znel `Je n'ai pas d'argent`, pretože lepšie vystihuje význam, že nemáte žiadne peniaze (namiesto „drobné“, čo je význam slova „monnaie“).

![monnaie](../../../../translated_images/sk/monnaie.606c5fa8369d5c3b.webp)

> Obrázok od [Jen Looper](https://twitter.com/jenlooper)

Ak má model ML k dispozícii dostatok ľudských prekladov na vytvorenie modelu, môže zvýšiť presnosť prekladov tým, že rozpozná bežné vzory v textoch, ktoré už predtým preložili odborníci hovoriaci oboma jazykmi.

### Voliteľné cvičenie – strojový preklad

`TextBlob.translate()` bola odstránená v TextBlob 0.18.0. Nižšie uvedené miestne cvičenia zamerané na sentiment používajú `TextBlob` a nevyžadujú prekladovú službu. Ak chcete preskúmať strojový preklad, môžete voliteľne použiť `GoogleTranslator` z knižnice `deep-translator` .

Živý preklad je voliteľný. Ak máte prístup na internet a služba Google Translate je dostupná, nainštalujte knižnice do aktívneho prostredia Pythonu:

```bash
python -m pip install deep-translator textblob
```

Vyskúšajte slávnu úvodnú vetu románu **Pýcha a predsudok**. Spustením tohto príkladu sa veta odošle do externej prekladovej služby Google, preto používajte iba tento publikovaný text Jane Austenovej, nikdy nie osobné, súkromné ani citlivé texty:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate môže vytvoriť napríklad takýto preklad: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Ide o ilustračnú ukážku, nie o výstup z vášho aktuálneho spustenia; presný výstup sa môže meniť podľa aktualizácií služby.

Porovnajte ho s francúzskym prekladom knihy z roku 1932, ktorý vytvorili V. Leconte a Ch. Pressoir:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

Verzia z roku 1932 obsahuje podrobnosti, ktoré v pôvodnej vete nie sú. Pomocou ukážok zvážte, ako môžu voľby pri preklade ovplyvniť význam a kontext; strojový ani ľudský preklad nie je vždy lepší.

> Čo sa tu deje? Na pozadí `GoogleTranslator` využíva Google Translate, pokročilú AI, ktorá dokáže analyzovať milióny fráz a predpovedať najvhodnejšie formulácie pre danú úlohu. Tento príklad vyžaduje internetové pripojenie, ale nie kľúč API. Text sa odošle externej službe, preto nepoužívajte citlivé ani súkromné texty. Dostupnosť služby a limity počtu požiadaviek môžu ovplyvniť toto cvičenie.

Ak nemáte prístup k službe Google Translate alebo je nedostupná či obmedzená limitom požiadaviek, preskočte živý príklad a použite dve ukážky vyššie. Nemusíte vedieť po francúzsky ani inštalovať knižnicu: anglická veta hovorí, že sa od bohatého slobodného muža očakáva, že bude chcieť manželku. Text z roku 1932 ďalej opisuje, ako ho susedia považujú za možného manžela svojich dcér. Tento kontext vám pomôže diskutovať o význame, ale samotná dĺžka neukazuje presnosť ani tón. Potom sa zamyslite nad týmto:

- Ktoré myšlienky z anglickej vety sa objavujú v každej ukážke? Aká ďalšia myšlienka sa objavuje v texte z roku 1932?
- Ako tento doplnený kontext ovplyvňuje význam a presnosť? Čo si môžete všimnúť na dĺžke a formulácii? Ktoré úsudky o presnom význame alebo tóne by si vyžadovali znalosť francúzštiny?
- Čo si môžete všimnúť na dĺžke a formulácii? Ktoré úsudky o presnom význame alebo tóne by si vyžadovali znalosť francúzštiny?
- Zlepšuje doplnenie podrobností automaticky kvalitu prekladu? Prečo áno alebo prečo nie?

✅ Ak je živý preklad dostupný, vyskúšajte ďalšie vety. Porovnajte výsledky s poskytnutými ukážkami a diskutujte o tom, kedy môžu byť užitočné rôzne prekladové riešenia.

## Analýza sentimentu

Ďalšou oblasťou, v ktorej môže strojové učenie veľmi dobre fungovať, je analýza sentimentu. Prístup k sentimentu bez ML spočíva v identifikácii slov a fráz, ktoré sú „pozitívne“ a „negatívne“. Potom sa pri novom texte spočíta celková hodnota pozitívnych, negatívnych a neutrálnych slov, aby sa určil celkový sentiment. 

Tento prístup sa dá ľahko oklamať, ako ste možno videli v úlohe Marvin – veta `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` vyjadruje sarkastický, negatívny sentiment, ale jednoduchý algoritmus označí slová „skvelý“, „úžasný“ a „rád“ ako pozitívne a slová „plytvanie“, „stratil“ a „temný“ ako negatívne. Celkové hodnotenie sentimentu ovplyvňujú tieto protichodné slová.

✅ Na chvíľu sa zastavte a zamyslite sa nad tým, ako ľudia vyjadrujú sarkazmus. Veľkú úlohu zohráva intonácia. Skúste rôznymi spôsobmi povedať vetu „No, ten film bol úžasný“ a zistite, ako hlasom vyjadrujete význam.

### Prístupy ML

Prístup ML by spočíval v manuálnom zhromaždení pozitívnych a negatívnych textov – príspevkov na Twitteri, filmových recenzií alebo čohokoľvek, čo človek ohodnotil *a* písomne vyjadril svoj názor. Potom možno na názory a hodnotenia použiť techniky NLP, aby sa odhalili vzory (napríklad pozitívne filmové recenzie často obsahujú frázu „hodný Oscara“ častejšie než negatívne recenzie alebo pozitívne recenzie reštaurácií oveľa častejšie používajú slovo „gurmánsky“ než „nechutný“).

> ⚖️ **Príklad**: Predstavte si, že pracujete v kancelárii politika a prerokúva sa nový zákon. Občania môžu kancelárii posielať e-maily, v ktorých zákon podporujú alebo sa stavajú proti nemu. Povedzme, že máte za úlohu prečítať e-maily a rozdeliť ich do dvoch skupín: *za* a *proti*. Ak by e-mailov bolo veľa, ich čítanie by vás mohlo zahltiť. Nebolo by skvelé, keby ich za vás bot dokázal všetky prečítať, porozumieť im a povedať vám, do ktorej skupiny patrí každý e-mail? 
> 
> Jedným zo spôsobov, ako to dosiahnuť, je použiť strojové učenie. Model by ste natrénovali na časti *e-mailov proti návrhu* a na časti *e-mailov za návrh* . Model by si spájal frázy a slová so skupinou „proti“ a skupinou „za“, *ale obsahu by nerozumel*, vedel by iba to, že určité slová a vzory sa s väčšou pravdepodobnosťou objavujú v *e-maile proti návrhu* alebo v *e-maile za návrh* . Mohli by ste ho otestovať na e-mailoch, ktoré ste pri trénovaní modelu nepoužili, a zistiť, či dospel k rovnakému záveru ako vy. Keď budete spokojní s presnosťou modelu, môžete pomocou neho spracovávať budúce e-maily bez toho, aby ste museli čítať každý z nich.

✅ Pripomína vám tento postup procesy, ktoré ste používali v predchádzajúcich lekciách?

## Cvičenie – vety so sentimentom

Sentiment sa meria pomocou hodnoty *polarity* od -1 do 1, pričom -1 predstavuje najnegatívnejší sentiment a 1 najpozitívnejší. Objektivita sa meria aj skóre od 0 do 1 (0) a subjektivita (1).

Znovu sa pozrite na román Jane Austenovej *Pýcha a predsudok*. Text je dostupný tu na stránke [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Ukážka nižšie znázorňuje krátky program, ktorý analyzuje sentiment prvej a poslednej vety knihy a zobrazuje jeho polaritu a subjektivitu sentimentu/skóre objektivity.

Toto cvičenie sa spúšťa lokálne pomocou TextBlob, ktorý je zahrnutý v [požiadavkách kurzu](../../../../requirements.txt). Ak robíte iba toto cvičenie, nainštalujte ho `python -m pip install textblob` do aktívneho prostredia. Nepotrebujete stiahnuť knihu ani `deep-translator` vypočítať skóre týchto dvoch viet.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Prečítajte si hodnoty `polarity` a `subjectivity` vypísané vedľa každej vety. Ktorú vetu TextBlob hodnotí ako pozitívnejšiu? Porovnajte jeho výber so svojím výkladom slov *dobrý osud* a *najsrdečnejšia vďaka*.

## Výzva – skontrolujte polaritu sentimentu

Vašou úlohou je pomocou polarity sentimentu zistiť, či má román *Pýcha a predsudok* viac úplne pozitívnych viet než úplne negatívnych. V tejto úlohe môžete predpokladať, že skóre polarity 1 alebo -1 znamená úplne pozitívny, respektíve negatívny sentiment.

**Postup:**

1. Vyberte **Plain Text UTF-8** na stránke knihy [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Uložte ju ako `pride.txt` vedľa zápisníka, ktorý budete spúšťať. Odstráňte metadáta zo začiatku a konca a ponechajte iba text knihy. Pri tomto cvičení s celou knihou potrebuje TextBlob aj anglický tokenizátor viet z NLTK: spustite `python -m nltk.downloader punkt_tab` raz v aktívnom prostredí.
2. Otvorte súbor v Pythone a načítajte jeho obsah ako reťazec
3. Vytvorte TextBlob pomocou reťazca obsahujúceho knihu
4. V cykle analyzujte každú vetu v knihe
   1. Ak je polarita 1 alebo -1, uložte vetu do poľa alebo zoznamu pozitívnych či negatívnych správ
5. Na konci vypíšte všetky pozitívne a negatívne vety (osobitne) a uveďte počet viet v každej skupine.

Tu je vzorové [riešenie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Kontrola vedomostí

1. Sentiment sa určuje na základe slov použitých vo vete, ale kód týmto slovám *rozumie* ?
2. Myslíte si, že polarita sentimentu je presná? Inými slovami, *súhlasíte* s týmito skóre?
   1. Konkrétne, súhlasíte s tým, že nasledujúce vety majú absolútne **pozitívnu** polaritu, alebo s tým nesúhlasíte?
      * „Akého skvelého otca máte, dievčatá!,“ povedala, keď sa dvere zavreli.
      * „Vaše hodnotenie pána Darcyho sa skončilo, predpokladám,“ povedala slečna Bingleyová; „a prosím, aký je výsledok?“ „Som úplne presvedčená, že pán Darcy nemá nijakú chybu.“
      * Ako úžasne sa takéto veci stávajú!
      * Mimoriadne neznášam takéto veci.
      * Charlotte je, trúfam si povedať, skvelá manažérka.
      * „To je naozaj nádherné.!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Nasledujúce 3 vety boli ohodnotené ako jednoznačne pozitívne, ale pri pozornom čítaní nejde o pozitívne vety. Prečo analýza sentimentu usúdila, že sú pozitívne?
      * Budem šťastná, keď sa skončí jeho pobyt v Netherfielde!” „Kiežby som ti mohla povedať čokoľvek, čo by ťa potešilo,“ odpovedala Elizabeth; „ale je to úplne mimo mojich možností.
      * Keby som ťa len mohla vidieť šťastnú!
      * Naše trápenie, drahá Lizzy, je veľmi veľké.
   3. Súhlasíte alebo nesúhlasíte s jednoznačne **negatívnou** polaritou nasledujúcich viet?
      - Všetkým je jeho pýcha odporná.
      - „Rada by som vedela, ako sa správa medzi cudzími.“ „To sa teda dozviete – ale pripravte sa na niečo veľmi hrozné.
      - To čakanie bolo pre Elizabethino citové rozpoloženie hrozné.
      - Bolo by to hrozné!

✅ Každý fanúšik Jane Austenovej vie, že vo svojich knihách často kritizuje smiešnejšie stránky anglickej spoločnosti v období regentstva. Elizabeth Bennettová, hlavná postava v *Pýcha a predsudok*, je bystrou pozorovateľkou spoločnosti (podobne ako autorka) a jej jazyk je často plný jemných nuáns. Dokonca aj pán Darcy (muž, ktorý je v príbehu jej milostným záujmom) si všíma Elizabethino hravé a podpichovačné používanie jazyka: „Poznám vás dosť dlho na to, aby som vedel, že vás veľmi baví občas vyjadrovať názory, ktoré v skutočnosti nie sú vaše.“

---

## 🚀 Výzva

Dokážete Marvina ešte vylepšiť tým, že zo vstupu používateľa získate ďalšie príznaky?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Opakovanie a samostatné štúdium

Existuje mnoho spôsobov, ako odhadnúť sentiment textu. Zamyslite sa nad obchodnými aplikáciami, ktoré by mohli túto techniku využívať, a nad tým, ako by mohli zlyhať. Znovu si prejdite *Pýchu a predsudok* príklady vyššie: aký kontext alebo nuansu prehliadne skóre založené na slovách?

## Zadanie 

[Básnická licencia](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->