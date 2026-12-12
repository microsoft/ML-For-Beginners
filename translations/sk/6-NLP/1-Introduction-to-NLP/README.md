# Úvod do spracovania prirodzeného jazyka

Táto lekcia ponúka stručný prehľad histórie a dôležitých pojmov *spracovania prirodzeného jazyka*, pododboru *výpočtovej lingvistiky*.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Úvod

NLP, ako sa táto oblasť bežne nazýva, patrí medzi najznámejšie oblasti, v ktorých sa strojové učenie uplatnilo a používa v produkčnom softvéri.

✅ Dokážete si spomenúť na softvér, ktorý používate každý deň a pravdepodobne obsahuje nejaké NLP? A čo vaše textové editory alebo mobilné aplikácie, ktoré pravidelne používate?

Dozviete sa o:

- **Myšlienke jazykov**. Tom, ako sa jazyky vyvíjali a aké boli hlavné oblasti ich skúmania.
- **Definíciách a pojmoch**. Dozviete sa aj definície a pojmy týkajúce sa toho, ako počítače spracúvajú text, vrátane syntaktickej analýzy, gramatiky a identifikácie podstatných mien a slovies. V tejto lekcii sú aj programovacie úlohy a predstavíme niekoľko dôležitých pojmov, ktoré sa naučíte naprogramovať v nasledujúcich lekciách.

## Výpočtová lingvistika

Výpočtová lingvistika je oblasť výskumu a vývoja, ktorá sa rozvíja už mnoho desaťročí a skúma, ako môžu počítače pracovať s jazykmi a dokonca im rozumieť, prekladať ich a komunikovať v nich. Spracovanie prirodzeného jazyka (NLP) je príbuzný odbor zameraný na to, ako môžu počítače spracúvať „prirodzené“, čiže ľudské jazyky.

### Príklad – diktovanie do telefónu

Ak ste niekedy diktovali do telefónu namiesto písania alebo položili otázku virtuálnemu asistentovi, vaša reč sa previedla do textovej podoby a potom sa spracovala alebo *syntakticky analyzovala* v jazyku, ktorým ste hovorili. Zistené kľúčové slová sa potom previedli do formátu, ktorému telefón alebo asistent dokázal porozumieť a na základe ktorého mohol konať.

![porozumenie](../../../../translated_images/sk/comprehension.619708fc5959b0f6.webp)
> Skutočné jazykové porozumenie je náročné! Obrázok: [Jen Looper](https://twitter.com/jenlooper)

### Ako je možné túto technológiu vytvoriť?

Je to možné vďaka tomu, že niekto napísal počítačový program, ktorý to dokáže. Pred niekoľkými desaťročiami niektorí autori sci-fi predpovedali, že ľudia budú väčšinou hovoriť so svojimi počítačmi a počítače vždy presne pochopia, čo myslia. Žiaľ, ukázalo sa, že ide o náročnejší problém, než si mnohí predstavovali. Hoci mu dnes rozumieme oveľa lepšie, dosiahnuť „dokonalé“ spracovanie prirodzeného jazyka pri porozumení významu vety je stále veľmi náročné. Obzvlášť ťažké je pochopiť humor alebo rozpoznať emócie, napríklad sarkazmus vo vete.

Možno si teraz spomínate na hodiny v škole, na ktorých učiteľ preberal vetné členy. V niektorých krajinách sa žiaci učia gramatiku a lingvistiku ako samostatný predmet, no v mnohých krajinách sú tieto témy súčasťou výučby jazyka: buď vášho prvého jazyka na základnej škole (kde sa učíte čítať a písať) a prípadne druhého jazyka na druhom stupni základnej školy alebo na strednej škole. Nerobte si starosti, ak neviete odborne rozlišovať podstatné mená od slovies alebo príslovky od prídavných mien!

Ak máte problém rozlíšiť *jednoduchý prítomný čas* od *priebehového prítomného času*, nie ste sami. Pre mnohých ľudí, dokonca aj pre rodených hovoriacich, je to náročné. Dobrá správa je, že počítače veľmi dobre uplatňujú formálne pravidlá a naučíte sa písať kód, ktorý dokáže *syntakticky analyzovať* vetu rovnako ako človek. Náročnejšou úlohou, ktorú preskúmate neskôr, je porozumenie *významu*, a *emocionálneho zafarbenia*, vety.

## Predpoklady

Hlavným predpokladom pre túto lekciu je schopnosť čítať a rozumieť jazyku, v ktorom je napísaná. Nie sú tu žiadne matematické úlohy ani rovnice na riešenie. Pôvodný autor napísal túto lekciu v angličtine, no bola preložená aj do ďalších jazykov, takže možno čítate preklad. Nájdete tu príklady, v ktorých sa na porovnanie rôznych gramatických pravidiel používajú viaceré jazyky (a porovnávajú sa gramatické pravidlá jednotlivých jazykov). Tieto príklady *nie sú* preložené, no vysvetľujúci text áno, takže ich význam by mal byť zrozumiteľný.

Pri programovacích úlohách budete používať Python a v príkladoch sa používa Python 3.8.

V tejto časti budete potrebovať a používať:

- **Znalosť jazyka Python 3**.  Znalosť programovania v jazyku Python 3; v tejto lekcii sa používa vstup, cykly, čítanie súborov a polia.
- **Visual Studio Code + rozšírenie**. Budeme používať Visual Studio Code a jeho rozšírenie pre Python. Môžete použiť aj ľubovoľné vývojové prostredie pre Python.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) je zjednodušená knižnica na spracovanie textu pre Python. Podľa pokynov na stránke TextBlob si ju nainštalujte do svojho systému (a nainštalujte aj korpusy, ako je uvedené nižšie):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Python môžete spúšťať priamo v prostrediach VS Code. Ďalšie informácie nájdete v [dokumentácii](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Rozprávanie so strojmi

História snáh naučiť počítače rozumieť ľudskému jazyku siaha niekoľko desaťročí do minulosti a jedným z prvých vedcov, ktorí sa zaoberali spracovaním prirodzeného jazyka, bol *Alan Turing*.

### „Turingov test“

Keď Turing v 50. rokoch 20. storočia skúmal *umelú inteligenciu* , uvažoval, či by človek a počítač mohli absolvovať konverzačný test (prostredníctvom písomnej komunikácie) , pri ktorom by si človek nebol istý, či sa rozpráva s iným človekom alebo s počítačom.

Ak by človek po určitom čase rozhovoru nedokázal určiť, či odpovede pochádzajú od počítača, dalo by sa o počítači povedať, že *myslí*?

### Inšpirácia – „imitačná hra“

Nápad vychádzal zo spoločenskej hry s názvom *Imitačná hra* , v ktorej je vypočúvajúci sám v miestnosti a jeho úlohou je určiť, ktorý z dvoch ľudí (v inej miestnosti) je muž a ktorá žena. Vypočúvajúci môže posielať odkazy a musí sa pokúsiť vymyslieť otázky, ktorých písomné odpovede odhalia pohlavie tajomnej osoby. Hráči v druhej miestnosti sa, samozrejme, snažia vypočúvajúceho oklamať: odpovedajú tak, aby ho zavádzali alebo zmiatli, a zároveň predstierajú, že odpovedajú úprimne.

### Vývoj Elizy

V 60. rokoch 20. storočia istý vedec z MIT menom *Joseph Weizenbaum* vyvinul [*Elizu*](https://wikipedia.org/wiki/ELIZA), počítačovú „terapeutku“, ktorá kládla človeku otázky a vytvárala dojem, že jeho odpovediam rozumie. Hoci Eliza dokázala syntakticky analyzovať vetu a identifikovať určité gramatické konštrukcie a kľúčové slová, aby mohla poskytnúť primeranú odpoveď, nedalo sa povedať, že by *rozumela* vete. Ak Eliza dostala vetu vo formáte "**Som** <u>smutný</u>“, mohla v nej poprehadzovať alebo nahradiť slová a vytvoriť odpoveď „Ako dlho už ste **boli** <u>smutný</u>". 

“. Vznikal tak dojem, že Eliza výroku porozumela a kládla doplňujúcu otázku, no v skutočnosti menila gramatický čas a pridávala niekoľko slov. Ak Eliza nedokázala rozpoznať kľúčové slovo, na ktoré mala pripravenú odpoveď, namiesto toho poskytla náhodnú odpoveď, ktorá sa mohla hodiť na mnoho rôznych výrokov. Elizu bolo ľahké oklamať. Napríklad ak používateľ napísal "**Ste** jeden <u>bicykel</u>“, mohla odpovedať: „Ako dlho už som **bol** jeden <u>bicykel</u>?“ namiesto nejakej rozumnejšej odpovede.

[![Rozhovor s Elizou](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknutím na obrázok vyššie si pozriete video o pôvodnom programe ELIZA

> Poznámka: Pôvodný opis [Elizy](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) uverejnený v roku 1966 si môžete prečítať, ak máte účet ACM. Prípadne si prečítajte o Elize na stránke [Wikipédie](https://wikipedia.org/wiki/ELIZA)

## Cvičenie – naprogramovanie jednoduchého konverzačného bota

Konverzačný bot, ako napríklad Eliza, je program, ktorý vyzýva používateľa na zadanie vstupu a pôsobí dojmom, že mu rozumie a inteligentne odpovedá. Na rozdiel od Elizy nebude náš bot obsahovať viacero pravidiel, ktoré by vytvárali dojem inteligentného rozhovoru. Náš bot bude vedieť iba jednu vec: udržiavať rozhovor pomocou náhodných odpovedí, ktoré by sa mohli hodiť takmer do každého jednoduchého rozhovoru.

### Plán

Postup pri vytváraní konverzačného bota:

1. Vypíšte pokyny, v ktorých používateľovi vysvetlíte, ako s botom pracovať
2. Spustite cyklus
   1. Prijmite vstup od používateľa
   2. Ak chce používateľ skončiť, ukončite program
   3. Spracujte vstup používateľa a určte odpoveď (v tomto prípade ide o náhodne vybranú odpoveď zo zoznamu všeobecných možných odpovedí)
   4. Vypíšte odpoveď
3. Vráťte sa k druhému kroku cyklu

### Vytvorenie bota

Teraz vytvoríme bota. Začneme tým, že si definujeme niekoľko fráz.

1. Vytvorte si v Pythone vlastného bota s nasledujúcimi náhodnými odpoveďami:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Tu je ukážkový výstup, ktorý vám môže poslúžiť ako pomôcka (vstup používateľa je na riadkoch začínajúcich na `>`):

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

    Jedno z možných riešení úlohy nájdete [tu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Výzva

Vyberte si jednu z vyššie uvedených častí „Zastavte sa a zamyslite sa“ a skúste ju buď naprogramovať, alebo napíšte riešenie na papier pomocou pseudokódu.

V nasledujúcej lekcii sa dozviete o ďalších prístupoch k syntaktickej analýze prirodzeného jazyka a strojovému učeniu.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Opakovanie a samostatné štúdium

Pozrite si nižšie uvedené zdroje na ďalšie čítanie.

### Zdroje

1. Schubert, Lenhart, „Výpočtová lingvistika“, *Stanfordská encyklopédia filozofie* (vydanie z jari 2020), Edward N. Zalta (editor), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princetonská univerzita, „O WordNet.“ [WordNet](https://wordnet.princeton.edu/). Princetonská univerzita. 2010. 

## Zadanie 

[Vyhľadajte bota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->