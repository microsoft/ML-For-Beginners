# Úvod do spracovania prirodzeného jazyka

Táto lekcia sa venuje stručnej histórii a dôležitým pojmom *spracovania prirodzeného jazyka*, pododboru *výpočtovej lingvistiky*.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Úvod

Spracovanie prirodzeného jazyka, bežne označované skratkou NLP, je jednou z najznámejších oblastí, v ktorých sa strojové učenie uplatnilo a používa v produkčnom softvéri.

✅ Napadá vám softvér, ktorý používate každý deň a pravdepodobne obsahuje nejaké funkcie NLP? A čo programy na spracovanie textu alebo mobilné aplikácie, ktoré pravidelne používate?

Dozviete sa o:

- **Myšlienke jazykov**. Ako sa jazyky vyvíjali a aké boli hlavné oblasti ich skúmania.
- **Definícia a pojmy**. Dozviete sa aj definície a pojmy súvisiace so spracovaním textu počítačmi vrátane syntaktickej analýzy, gramatiky a rozpoznávania podstatných mien a slovies. V tejto lekcii nájdete niekoľko programovacích úloh a predstavia sa v nej viaceré dôležité pojmy, ktorých programovanie si osvojíte v nasledujúcich lekciách.

## Výpočtová lingvistika

Výpočtová lingvistika je oblasť výskumu a vývoja, ktorá sa skúma už mnoho desaťročí a zaoberá sa tým, ako môžu počítače pracovať s jazykmi a dokonca im rozumieť, prekladať ich a komunikovať v nich. Spracovanie prirodzeného jazyka (NLP) je príbuzná oblasť zameraná na to, ako môžu počítače spracúvať „prirodzené“, teda ľudské jazyky.

### Príklad – diktovanie v telefóne

Ak ste niekedy diktovali do telefónu namiesto písania alebo položili otázku virtuálnemu asistentovi, vaša reč sa previedla na text a potom sa spracovala alebo *analyzovala* v jazyku, ktorým ste hovorili. Rozpoznané kľúčové slová sa potom spracovali do formátu, ktorému telefón alebo asistent dokázal porozumieť a podľa neho konať.

![porozumenie](../../../../translated_images/sk/comprehension.619708fc5959b0f6.webp)
> Skutočné jazykové porozumenie je náročné! Obrázok od [Jen Looper](https://twitter.com/jenlooper)

### Ako sa táto technológia vytvára?

Je to možné preto, že niekto napísal počítačový program, ktorý to dokáže. Pred niekoľkými desaťročiami niektorí autori sci-fi predpovedali, že ľudia budú s počítačmi väčšinou hovoriť a počítače vždy presne pochopia, čo nimi myslia. Žiaľ, ukázalo sa, že ide o náročnejší problém, než si mnohí predstavovali. Hoci mu dnes rozumieme oveľa lepšie, dosiahnuť „dokonalé“ spracovanie prirodzeného jazyka pri porozumení významu vety je stále veľkou výzvou. Obzvlášť náročné je porozumieť humoru alebo rozpoznať emócie, napríklad sarkazmus vo vete.

Možno si teraz spomínate na hodiny v škole, na ktorých učiteľ preberal vetné členy. V niektorých krajinách sa žiaci učia gramatiku a lingvistiku ako samostatný predmet, no v mnohých krajinách sú tieto témy súčasťou výučby jazyka: buď vášho materinského jazyka na základnej škole (učiť sa čítať a písať) a prípadne druhého jazyka na druhom stupni základnej školy alebo na strednej škole. Nerobte si starosti, ak neviete s istotou rozlíšiť podstatné mená od slovies alebo príslovky od prídavných mien!

Ak máte problém rozlíšiť *jednoduchý prítomný čas* od *priebehového prítomného času*, nie ste sami. Pre mnohých ľudí je to náročné, dokonca aj pre rodených hovoriacich. Dobrou správou je, že počítače veľmi dobre uplatňujú formálne pravidlá a naučíte sa písať kód, ktorý dokáže *syntakticky analyzovať* vetu rovnako ako človek. Náročnejšou výzvou, ktorou sa budete zaoberať neskôr, je porozumenie *významu*, a *sentimentu*, vety.

## Predpoklady

Hlavným predpokladom pre túto lekciu je schopnosť čítať a rozumieť jazyku, v ktorom je napísaná. Nemusíte riešiť žiadne matematické úlohy ani rovnice. Hoci autor pôvodne napísal túto lekciu v angličtine, bola preložená aj do ďalších jazykov, takže možno čítate jej preklad. Nájdete tu príklady v rôznych jazykoch, ktoré sa používajú (na porovnanie gramatických pravidiel jednotlivých jazykov). Tieto príklady *nie sú* preložené, no vysvetľujúci text áno, takže význam by mal byť zrozumiteľný.

Pri programovacích úlohách budete používať Python a príklady sú určené pre Python 3.8.

V tejto časti budete potrebovať a používať:

- **Znalosť Pythonu 3**.  Znalosť programovacieho jazyka Python 3; v tejto lekcii sa používajú vstup, cykly, čítanie súborov a polia.
- **Visual Studio Code + rozšírenie**. Budeme používať Visual Studio Code a jeho rozšírenie pre Python. Môžete použiť aj ľubovoľné vývojové prostredie pre Python.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) je zjednodušená knižnica na spracovanie textu pre Python. Podľa pokynov na stránke TextBlob si ju nainštalujte do svojho systému (a nainštalujte aj korpusy, ako je uvedené nižšie):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Python môžete spúšťať priamo v prostrediach VS Code. Ďalšie informácie nájdete v [dokumentácii](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) .

## Rozhovor so strojmi

História pokusov naučiť počítače rozumieť ľudskému jazyku siaha niekoľko desaťročí do minulosti a jedným z prvých vedcov, ktorí sa zaoberali spracovaním prirodzeného jazyka, bol *Alan Turing*.

### „Turingov test“

Keď Turing v 50. rokoch 20. storočia skúmal *umelú inteligenciu* uvažoval, či by sa dal uskutočniť konverzačný test, v ktorom by človek a počítač komunikovali (prostredníctvom písomnej korešpondencie) a človek by nevedel, či sa rozpráva s iným človekom alebo s počítačom.

Ak by človek po určitom čase rozhovoru nedokázal určiť, či odpovede pochádzajú od počítača, dalo by sa povedať, že počítač *premýšľa*?

### Inšpirácia – „hra na imitáciu“

Nápad vychádzal zo spoločenskej hry s názvom *Hra na imitáciu* v ktorej je vyšetrovateľ sám v miestnosti a jeho úlohou je zistiť, ktorá z dvoch osôb (v inej miestnosti) je muž a ktorá žena. Vyšetrovateľ môže posielať odkazy a musí vymýšľať otázky, ktorých písomné odpovede odhalia pohlavie záhadnej osoby. Hráči v druhej miestnosti sa, samozrejme, snažia vyšetrovateľa oklamať tým, že odpovedajú tak, aby ho zavádzali alebo miatli, a zároveň predstierajú, že odpovedajú úprimne.

### Vývoj Elizy

V 60. rokoch 20. storočia vedec z MIT menom *Joseph Weizenbaum* vyvinul [*Elizu*](https://wikipedia.org/wiki/ELIZA), počítačovú „terapeutku“, ktorá kládla človeku otázky a vytvárala dojem, že jeho odpovediam rozumie. Hoci Eliza dokázala analyzovať vetu a rozpoznávať určité gramatické konštrukcie a kľúčové slová, aby poskytla primeranú odpoveď, nedalo sa povedať, že *rozumie* vete. Ak Eliza dostala vetu podľa vzoru "**Som** <u>smutný</u>“, mohla slová vo vete preskupiť a nahradiť, čím vytvorila odpoveď „Ako dlho už **ste** <u>smutný“</u>". 

Vznikal tak dojem, že Eliza výroku porozumela a kladie doplňujúcu otázku, no v skutočnosti iba zmenila gramatický čas a pridala niekoľko slov. Ak Eliza nerozpoznala kľúčové slovo, ku ktorému mala pripravenú odpoveď, namiesto toho poskytla náhodnú odpoveď, ktorá sa mohla hodiť na mnoho rôznych výrokov. Elizu sa dalo ľahko oklamať. Napríklad, ak používateľ napísal "**Ste** a <u>bicykel</u>“, mohla odpovedať „Ako dlho už **som** a <u>bicykel</u>?“, namiesto toho, aby poskytla rozumnejšiu odpoveď.

[![Rozhovor s Elizou](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Kliknutím na obrázok vyššie si pozriete video o pôvodnom programe ELIZA

> Poznámka: Pôvodný opis [Elizy](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) zverejnený v roku 1966 si môžete prečítať, ak máte účet ACM. Prípadne si prečítajte o Elize na [Wikipédii](https://wikipedia.org/wiki/ELIZA)

## Cvičenie – naprogramovanie jednoduchého konverzačného robota

Konverzačný robot, ako napríklad Eliza, je program, ktorý získava vstupy od používateľa a pôsobí dojmom, že im rozumie a inteligentne na ne odpovedá. Na rozdiel od Elizy nebude náš robot obsahovať viacero pravidiel, ktoré by vytvárali dojem inteligentného rozhovoru. Náš robot bude vedieť iba udržiavať konverzáciu pomocou náhodných odpovedí, ktoré sa môžu hodiť takmer do každého jednoduchého rozhovoru.

### Postup

Pri tvorbe konverzačného robota postupujte takto:

1. Vypíšte pokyny, ktoré používateľovi vysvetlia, ako s robotom komunikovať
2. Spustite cyklus
   1. Prijmite vstup od používateľa
   2. Ak používateľ požiadal o ukončenie, ukončite program
   3. Spracujte vstup používateľa a určte odpoveď (v tomto prípade ide o náhodný výber zo zoznamu možných všeobecných odpovedí)
   4. Vypíšte odpoveď
3. vráťte sa na krok 2

### Vytvorenie robota

Teraz vytvoríme robota. Začneme definovaním niekoľkých fráz.

1. Vytvorte si tohto robota v Pythone s nasledujúcimi náhodnými odpoveďami:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Tu je ukážkový výstup, ktorý vám poslúži ako pomôcka (vstup používateľa je na riadkoch začínajúcich sa `>`):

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

Vyberte si jeden z vyššie uvedených bodov „Zastavte sa a zamyslite sa“ a skúste ho buď naprogramovať, alebo napísať riešenie na papier pomocou pseudokódu.

V nasledujúcej lekcii sa zoznámite s ďalšími prístupmi k syntaktickej analýze prirodzeného jazyka a strojovému učeniu.

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Opakovanie a samostatné štúdium

Nižšie nájdete zdroje na ďalšie čítanie.

### Zdroje

1. Schubert, Lenhart, „Výpočtová lingvistika“, *Stanfordská encyklopédia filozofie* (Vydanie z jari 2020), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University, „O databáze WordNet.“ [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Zadanie 

[Vyhľadajte robota](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->