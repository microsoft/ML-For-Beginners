# Preklad a analýza sentimentu pomocou ML

V predchádzajúcich lekciách ste sa naučili vytvoriť základného bota pomocou `TextBlob`, knižnice, ktorá na pozadí využíva ML na vykonávanie základných úloh NLP, ako je extrakcia menných fráz. Ďalšou dôležitou výzvou v počítačovej lingvistike je presný _preklad_ vety z jedného hovoreného alebo písaného jazyka do druhého.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Preklad je veľmi náročný problém, ktorý komplikuje skutočnosť, že existujú tisíce jazykov a každý z nich môže mať veľmi odlišné gramatické pravidlá. Jedným z prístupov je previesť formálne gramatické pravidlá jedného jazyka, napríklad angličtiny, na štruktúru nezávislú od jazyka a potom ju preložiť prevodom späť do iného jazyka. Tento prístup znamená, že by ste postupovali takto:

1. **Identifikácia**. Identifikujte alebo označte slová vo vstupnom jazyku ako podstatné mená, slovesá atď.
2. **Vytvorenie prekladu**. Vytvorte priamy preklad každého slova vo formáte cieľového jazyka.

### Príklad vety, z angličtiny do írčiny

V „angličtine“ má veta _Cítim sa šťastný_ tri slová v tomto poradí:

- **podmet** (Ja)
- **sloveso** (cítim)
- **prídavné meno** (šťastný)

V „írčine“ má však tá istá veta veľmi odlišnú gramatickú štruktúru – emócie ako "*šťastný*" alebo "*smutný*" sa vyjadrujú ako niečo, čo je *na* vás.

Anglická fráza `I feel happy` sa v írčine povie `Tá athas orm`. Doslovný *doslovný* preklad by znel `Happy is upon me`.

Ír hovoriaci po anglicky by povedal `I feel happy`, nie `Happy is upon me`, pretože rozumie významu vety, aj keď sú slová a štruktúra vety odlišné.

Formálne poradie slov vo vete v írčine je:

- **sloveso** (Tá alebo je)
- **prídavné meno** (áthas, čiže šťastný)
- **podmet** (orm, čiže na mne)

## Preklad

Naivný prekladový program by mohol prekladať iba slová a ignorovať štruktúru vety.

✅ Ak ste sa v dospelosti naučili druhý (alebo tretí či ďalší) jazyk, možno ste najprv premýšľali vo svojom rodnom jazyku, v duchu si prekladali jednotlivé slová do druhého jazyka a potom vyslovili svoj preklad. Podobne fungujú naivné počítačové prekladové programy. Na dosiahnutie plynulosti je dôležité prekonať túto fázu!

Naivný preklad vedie k zlým (a niekedy veľmi vtipným) chybným prekladom: `I feel happy` sa doslovne prekladá ako `Mise bhraitheann athas` v írčine. To znamená (doslovne) `me feel happy` a nejde o platnú írsku vetu. Hoci sa angličtinou a írčinou hovorí na dvoch susedných ostrovoch, ide o veľmi odlišné jazyky s odlišnou gramatickou štruktúrou.

> Môžete si pozrieť niekoľko videí o írskych jazykových tradíciách, napríklad [toto](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Prístupy strojového učenia

Doteraz ste sa oboznámili s prístupom k spracovaniu prirodzeného jazyka založeným na formálnych pravidlách. Ďalším prístupom je ignorovať význam slov a _namiesto toho pomocou strojového učenia rozpoznávať vzory_. Tento prístup môže fungovať pri preklade, ak máte veľa textov (jeden *korpus*) alebo texty (*korpusy*) v zdrojovom aj cieľovom jazyku.

Uvažujme napríklad o *Pýche a predsudku*, známom anglickom románe, ktorý Jane Austenová napísala v roku 1813. Ak si pozriete knihu v angličtine a jej ľudský preklad do *francúzštiny*, mohli by ste v jednom texte nájsť frázy, ktoré sú v druhom _idiomaticky_ preložené. O chvíľu si to vyskúšate.

Napríklad, keď sa anglická fráza ako `I have no money` doslovne preloží do francúzštiny, môže znieť `Je n'ai pas de monnaie`. „Monnaie“ je zradné francúzske falošné slovo, pretože „money“ a „monnaie“ nie sú synonymá. Lepší ľudský preklad by bol `Je n'ai pas d'argent`, pretože lepšie vyjadruje, že nemáte žiadne peniaze (a nie „drobné“, čo je význam slova „monnaie“).

![monnaie](../../../../translated_images/sk/monnaie.606c5fa8369d5c3b.webp)

> Obrázok: [Jen Looper](https://twitter.com/jenlooper)

Ak má model ML dostatok ľudských prekladov, z ktorých sa môže učiť, dokáže zvýšiť presnosť prekladov tým, že identifikuje bežné vzory v textoch, ktoré predtým preložili skúsení ľudskí hovoriaci oboch jazykov.

### Cvičenie – preklad

`TextBlob.translate()` bola odstránená v TextBlob 0.18.0. Na preklad viet namiesto toho použite `GoogleTranslator` z knižnice `deep-translator` . Ponechajte `TextBlob` pre nasledujúce cvičenie analýzy sentimentu.

Nainštalujte knižnice do aktívneho prostredia Pythonu:

```bash
python -m pip install deep-translator textblob
```

Vyskúšajte slávny úvodný riadok románu **Pýcha a predsudok**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Prekladač Google môže vytvoriť preklad, napríklad: „C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!“. Presný výstup sa môže meniť pri aktualizácii služby.

Dá sa tvrdiť, že tento strojový preklad je v skutočnosti oveľa presnejší než francúzsky preklad knihy z roku 1932 od V. Leconteho a Ch. Pressoira:

„C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.“

V tomto prípade odviedol preklad vytvorený pomocou ML lepšiu prácu než ľudský prekladateľ, ktorý zbytočne vkladá do úst pôvodného autora slová, aby bol text „jasnejší“.

> Čo sa tu deje? Na pozadí `GoogleTranslator` využíva Prekladač Google, pokročilú umelú inteligenciu schopnú analyzovať milióny fráz a predpovedať najvhodnejšie formulácie pre danú úlohu. Tento príklad vyžaduje internetové pripojenie, ale nie kľúč API. Text sa odosiela externej službe, preto neposielajte citlivé ani súkromné texty. Dostupnosť služby a limity počtu požiadaviek môžu ovplyvniť toto cvičenie.

✅ Vyskúšajte ďalšie vety. Ktorý preklad je lepší – ML alebo ľudský? V akých prípadoch?

## Analýza sentimentu

Ďalšou oblasťou, v ktorej môže strojové učenie veľmi dobre fungovať, je analýza sentimentu. Prístup k sentimentu bez ML spočíva v identifikácii „pozitívnych“ a „negatívnych“ slov a fráz. Potom sa pri novom texte vypočíta celková hodnota pozitívnych, negatívnych a neutrálnych slov, aby sa určil celkový sentiment. 

Tento prístup sa dá ľahko oklamať, ako ste si možno všimli pri úlohe Marvin – veta `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` vyjadruje sarkastický, negatívny sentiment, ale jednoduchý algoritmus označí slová „skvelý“, „úžasný“ a „teší ma“ za pozitívne a slová „plytvanie“, „stratený“ a „temný“ za negatívne. Celkový sentiment sa prikloní k jednej strane v dôsledku týchto protichodných slov.

✅ Zastavte sa na chvíľu a zamyslite sa nad tým, ako ľudia vyjadrujú sarkazmus. Dôležitú úlohu zohráva intonácia. Skúste rôznymi spôsobmi vysloviť frázu „No, ten film bol úžasný“ a zistite, ako váš hlas vyjadruje význam.

### Prístupy založené na ML

Prístup založený na ML by spočíval v manuálnom zhromaždení negatívnych a pozitívnych textov – príspevkov na Twitteri, recenzií filmov alebo čohokoľvek, čomu človek priradil hodnotenie *a* písomný názor. Potom možno na názory a hodnotenia použiť techniky NLP, aby sa odhalili vzory (napríklad pozitívne recenzie filmov obsahujú frázu „hodný Oscara“ častejšie než negatívne recenzie, prípadne pozitívne recenzie reštaurácií používajú slovo „gurmánsky“ oveľa častejšie než „nechutný“).

> ⚖️ **Príklad**: Predstavte si, že pracujete v kancelárii politika a prerokúva sa nový zákon. Občania môžu posielať kancelárii e-maily, v ktorých nový zákon podporujú alebo odmietajú. Povedzme, že máte za úlohu prečítať e-maily a rozdeliť ich na dve kôpky: *za* a *proti*. Ak by bolo e-mailov veľa, mohlo by byť náročné pokúsiť sa ich všetky prečítať. Nebolo by skvelé, keby ich za vás bot dokázal všetky prečítať, porozumieť im a povedať vám, do ktorej kôpky patrí každý e-mail? 
> 
> Jedným zo spôsobov, ako to dosiahnuť, je použiť strojové učenie. Model by ste trénovali na časti *proti* e-mailov a časti *za* e-mailov. Model by si spájal frázy a slová s nesúhlasom alebo súhlasom, *ale nerozumel by obsahu*, iba tomu, že určité slová a vzory sa častejšie vyskytujú v *nesúhlasnom* alebo *súhlasnom* e-maile. Mohli by ste ho otestovať na e-mailoch, ktoré ste nepoužili pri trénovaní modelu, a zistiť, či dospel k rovnakému záveru ako vy. Keď by ste boli s presnosťou modelu spokojní, mohli by ste spracovávať budúce e-maily bez toho, aby ste museli čítať každý z nich.

✅ Pripomína vám tento postup procesy, ktoré ste používali v predchádzajúcich lekciách?

## Cvičenie – vety vyjadrujúce sentiment

Sentiment sa meria pomocou hodnoty *polarity* od -1 do 1, pričom -1 označuje najnegatívnejší sentiment a 1 najpozitívnejší. Objektivita sa tiež meria skóre od 0 do 1 (0) a subjektivita (1).

Znova sa pozrite na román Jane Austenovej *Pýcha a predsudok*. Text je dostupný tu na stránke [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Nižšie uvedená ukážka obsahuje krátky program, ktorý analyzuje sentiment prvej a poslednej vety knihy a zobrazuje jeho polaritu a subjektivitu/a skóre objektivity.

Na určenie sentimentu by ste mali použiť `TextBlob` knižnicu (opísanú vyššie) ; použite ju na `sentiment` (nemusíte si písať vlastný nástroj na výpočet sentimentu) v nasledujúcej úlohe.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Zobrazí sa vám tento výstup:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Výzva – skontrolujte polaritu sentimentu

Vašou úlohou je pomocou polarity sentimentu určiť, či má román *Pýcha a predsudok* viac úplne pozitívnych viet než úplne negatívnych. V tejto úlohe môžete predpokladať, že skóre polarity 1 alebo -1 znamená úplne pozitívny, respektíve úplne negatívny sentiment.

**Postup:**

1. Stiahnite si [kópiu románu Pýcha a predsudok](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) z Project Gutenberg ako súbor .txt. Odstráňte metadáta zo začiatku a konca súboru, aby zostal iba pôvodný text
2. Otvorte súbor v Pythone a načítajte jeho obsah ako reťazec
3. Vytvorte objekt TextBlob pomocou reťazca s obsahom knihy
4. Pomocou cyklu analyzujte každú vetu v knihe
   1. Ak je polarita 1 alebo -1, uložte vetu do poľa alebo zoznamu pozitívnych či negatívnych správ
5. Na konci vypíšte všetky pozitívne a negatívne vety (oddelene) spolu s počtom viet v každej skupine.

Tu je ukážkové [riešenie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Overenie vedomostí

1. Sentiment je založený na slovách použitých vo vete, ale rozumie kód *významu* týchto slov?
2. Myslíte si, že polarita sentimentu je presná, alebo inými slovami, *súhlasíte* s týmito skóre?
   1. Súhlasíte alebo nesúhlasíte najmä s označením polarity nasledujúcich viet ako úplne **pozitívnej** ?
      * „Akého výborného otca máte, dievčatá!,“ povedala, keď sa dvere zavreli.
      * „Vaše posúdenie pána Darcyho sa už skončilo, predpokladám,“ povedala slečna Bingleyová. „A aký je, prosím, výsledok?“ „Som o tom úplne presvedčená: pán Darcy nemá nijakú chybu.“
      * Ako nádherne sa takéto veci stávajú!
      * Na svete neznášam nič viac než takéto veci.
      * Charlotte je, musím povedať, výborná gazdiná.
      * „To je naozaj nádherné!
      * Som taká šťastná!
      * Váš nápad s poníkmi je nádherný.
   2. Nasledujúce tri vety dostali skóre úplne pozitívneho sentimentu, ale pri bližšom čítaní vidno, že nie sú pozitívne. Prečo si analýza sentimentu myslela, že sú to pozitívne vety?
      * Budem šťastná, keď sa jeho pobyt v Netherfielde skončí!.“ „Kiežby som vám mohla povedať niečo, čo by vás utešilo,“ odpovedala Elizabeth, „ale to vôbec nie je v mojej moci.“
      * Keby som ťa len mohla vidieť šťastnú!
      * Naše trápenie, drahá Lizzy, je veľmi veľké.
   3. Súhlasíte alebo nesúhlasíte s označením polarity nasledujúcich viet ako úplne **negatívnej** ?
      - Všetci sú znechutení jeho pýchou.
      - „Rád by som vedel, ako sa správa medzi cudzími ľuďmi.“ „To sa dozviete, ale pripravte sa na niečo naozaj hrozné.“
      - To ticho bolo pre Elizabethino rozpoloženie hrozné.
      - Bolo by to hrozné!

✅ Každý obdivovateľ Jane Austenovej vie, že svoje knihy často používa na kritiku smiešnejších stránok anglickej spoločnosti v období regentstva. Elizabeth Bennetová, hlavná postava románu *Pýcha a predsudok*, je bystrá pozorovateľka spoločnosti, (podobne ako autorka,) a jej jazyk je často plný jemných odtieňov. Aj pán Darcy, (muž, do ktorého sa zamiluje,) si všíma Elizabethinu hravú a podpichovačnú reč: „Poznám vás už dosť dlho na to, aby som vedel, že sa veľmi rada občas zastávate názorov, ktoré v skutočnosti nie sú vaše.“

---

## 🚀Výzva

Dokážete Marvina ešte vylepšiť extrahovaním ďalších vlastností zo vstupu používateľa?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Opakovanie a samoštúdium

Existuje mnoho spôsobov, ako z textu určiť sentiment. Zamyslite sa nad obchodnými aplikáciami, ktoré by mohli túto techniku využívať. Zvážte, ako sa môže pokaziť. Prečítajte si viac o sofistikovaných systémoch pripravených na použitie v podnikoch, ktoré analyzujú sentiment, ako napríklad [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Otestujte niektoré z vyššie uvedených viet z Pýchy a predsudku a zistite, či dokáže rozpoznať jemné významové odtiene.

## Zadanie 

[Básnická licencia](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->