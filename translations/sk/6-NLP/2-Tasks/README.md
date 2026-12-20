# Bežné úlohy a techniky spracovania prirodzeného jazyka

Pri väčšine *úloh spracovania prirodzeného jazyka* treba text, ktorý sa má spracovať, rozdeliť na časti, preskúmať a výsledky uložiť alebo porovnať s pravidlami a súbormi údajov. Tieto úlohy umožňujú programátorovi odvodiť _význam_ alebo _zámer_ alebo iba _frekvenciu_ výrazov a slov v texte.

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Pozrime sa na bežné techniky používané pri spracovaní textu. V kombinácii so strojovým učením vám tieto techniky pomôžu efektívne analyzovať veľké množstvo textu. Predtým, ako na tieto úlohy použijeme strojové učenie, sa však oboznámme s problémami, s ktorými sa stretáva špecialista na spracovanie prirodzeného jazyka.

## Bežné úlohy pri spracovaní prirodzeného jazyka

Text, s ktorým pracujete, môžete analyzovať rôznymi spôsobmi. Môžete vykonávať rôzne úlohy, ktoré vám pomôžu porozumieť textu a vyvodiť závery. Zvyčajne ich vykonávate postupne.

### Tokenizácia

Pravdepodobne prvá vec, ktorú musí väčšina algoritmov na spracovanie prirodzeného jazyka urobiť, je rozdeliť text na tokeny alebo slová. Hoci sa to zdá jednoduché, zohľadnenie interpunkcie a oddeľovačov slov a viet v rôznych jazykoch to môže skomplikovať. Na určenie hraníc možno budete musieť použiť rôzne metódy.

![tokenizácia](../../../../translated_images/sk/tokenization.1641a160c66cd2d9.webp)
> Tokenizácia vety z románu **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

### Vektorové reprezentácie

[Vektorové reprezentácie slov](https://wikipedia.org/wiki/Word_embedding) umožňujú previesť textové údaje na číselnú podobu. Slová s podobným významom alebo slová používané spolu sa v týchto reprezentáciách zoskupujú.

![vektorové reprezentácie slov](../../../../translated_images/sk/embedding.2cf8953c4b3101d1.webp)
> „K vašim nervom prechovávam najvyššiu úctu, sú to moji starí priatelia.“ – Vektorové reprezentácie slov vo vete z románu **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

✅ Vyskúšajte [tento zaujímavý nástroj](https://projector.tensorflow.org/) a experimentujte s vektorovými reprezentáciami slov. Kliknutím na slovo sa zobrazia zoskupenia podobných slov: „hračka“ sa zoskupuje so slovami „Disney“, „Lego“, „PlayStation“ a „konzola“.

### Syntaktická analýza a určovanie slovných druhov

Každému tokenizovanému slovu možno priradiť slovný druh – podstatné meno, sloveso alebo prídavné meno. Vo vete `the quick red fox jumped over the lazy brown dog` by sa mohli slovné druhy určiť takto: fox = podstatné meno, jumped = sloveso.

![syntaktická analýza](../../../../translated_images/sk/parse.d0c5bbe1106eae8f.webp)

> Syntaktická analýza vety z románu **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

Syntaktická analýza zisťuje, ktoré slová spolu vo vete súvisia – napríklad `the quick red fox jumped` je postupnosť prídavné meno – podstatné meno – sloveso, ktorá sa líši od `lazy brown dog` postupnosti.  

### Frekvencie slov a slovných spojení

Užitočným postupom pri analýze rozsiahleho textu je vytvoriť slovník všetkých zaujímavých slov alebo slovných spojení a zaznamenať, ako často sa vyskytujú. Slovné spojenie `the quick red fox jumped over the lazy brown dog` má v tomto texte frekvenciu 2.

Pozrime sa na príklad textu, v ktorom spočítame frekvenciu slov. Báseň The Winners od Rudyarda Kiplinga obsahuje túto strofu:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Keďže frekvencie slovných spojení môžu byť podľa potreby citlivé alebo necitlivé na veľkosť písmen, slovné spojenie `a friend` má frekvenciu 2 a `the` má frekvenciu 6, zatiaľ čo `travels` má frekvenciu 2.

### N-gramy

Text možno rozdeliť na postupnosti slov s pevne určenou dĺžkou: jedno slovo je (unigram), dve slová sú (bigramy), tri slová sú (trigramy) a ľubovoľný počet slov tvoria (n-gramy).

Napríklad `the quick red fox jumped over the lazy brown dog` pri skóre n-gramu 2 vzniknú tieto n-gramy:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Možno si to ľahšie predstavíte ako posúvajúce sa okno nad vetou. Tu sú n-gramy zložené z 3 slov; n-gram je v každej vete vyznačený tučným písmom:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Posúvajúce sa okno n-gramov](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Hodnota n-gramu 3: infografika od [Jen Looper](https://twitter.com/jenlooper)

### Extrakcia menných fráz

Vo väčšine viet je podstatné meno, ktoré je podmetom alebo predmetom vety. V angličtine sa často dá rozpoznať podľa toho, že mu predchádza člen „a“, „an“ alebo „the“. Identifikácia podmetu alebo predmetu vety pomocou „extrakcie mennej frázy“ je bežnou úlohou pri spracovaní prirodzeného jazyka, keď sa snažíme porozumieť významu vety.

✅ Dokážete vo vete „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.“ určiť menné frázy?

Vo vete `the quick red fox jumped over the lazy brown dog` sa nachádzajú 2 menné frázy: **quick red fox** a **lazy brown dog**.

### Analýza sentimentu

Vo vete alebo texte možno analyzovať sentiment, teda to, nakoľko je *pozitívny* alebo *negatívny* . Sentiment sa meria pomocou *polarity* a *objektivity/subjektivity*. Polarita sa meria na škále od -1,0 do 1,0 (od negatívnej po pozitívnu) a hodnota od 0,0 do 1,0 vyjadruje (mieru od najobjektívnejšieho po najsubjektívnejšie).

✅ Neskôr sa dozviete, že sentiment možno pomocou strojového učenia určovať rôznymi spôsobmi. Jedným z nich je zoznam slov a slovných spojení, ktoré ľudský odborník označil ako pozitívne alebo negatívne, a použitie tohto modelu na výpočet skóre polarity textu. Vidíte, v ktorých prípadoch by to mohlo fungovať a v ktorých menej dobre?

Nástroje na spracovanie prirodzeného jazyka sa učia vzory z textu, na ktorom boli vytvorené, takže v rôznych jazykoch, nárečiach a kultúrnych kontextoch môžu fungovať odlišne. Skóre sentimentu nemusí zachytiť sarkazmus, frazeologické spojenia, zápor ani širší kontext rozhovoru. Vnímajte skóre ako podnet na ďalšie skúmanie, nie ako hodnotenie človeka.

### Tvaroslovie

Tvaroslovie umožňuje získať od slova jeho jednotné alebo množné číslo.

### Lematizácia

Základný tvar slova, teda *lemma* je koreňové slovo alebo heslové slovo pre skupinu slov, napríklad *flew*, *flies*, *flying* majú ako lemu sloveso *fly*.

Výskumníci v oblasti spracovania prirodzeného jazyka môžu využiť aj užitočné databázy, najmä:

### WordNet

[WordNet](https://wordnet.princeton.edu/) je databáza slov, synoným, antoným a mnohých ďalších informácií o jednotlivých slovách v rôznych jazykoch. Je mimoriadne užitočná pri tvorbe prekladov, nástrojov na kontrolu pravopisu alebo jazykových nástrojov akéhokoľvek druhu.

## Knižnice na spracovanie prirodzeného jazyka

Našťastie nemusíte všetky tieto techniky vytvárať sami, pretože existujú vynikajúce knižnice Pythonu, ktoré výrazne uľahčujú prácu vývojárom bez špecializácie na spracovanie prirodzeného jazyka alebo strojové učenie. V nasledujúcich lekciách nájdete ďalšie príklady, no tu sa naučíte niekoľko užitočných postupov, ktoré vám pomôžu pri ďalšej úlohe.

### Cvičenie – použitie knižnice `TextBlob` knižnice

Použime knižnicu TextBlob, ktorá obsahuje užitočné API na riešenie týchto úloh. TextBlob „stojí na pleciach velikánov, ktorými sú [NLTK](https://nltk.org) a [pattern](https://github.com/clips/pattern), a dobre spolupracuje s oboma.“ Jej API obsahuje množstvo funkcií strojového učenia.

> Poznámka: Užitočná príručka [Rýchly štart](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) pre TextBlob je určená skúseným vývojárom Pythonu 

Pri pokuse o identifikáciu *menných fráz*, TextBlob ponúka niekoľko možností extraktorov na vyhľadávanie menných fráz. 

1. Pozrite sa na `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Čo sa tu deje? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) je „extraktor menných fráz, ktorý používa analýzu častí vety trénovanú na korpuse ConLL-2000“. ConLL-2000 označuje konferenciu o výpočtovom spracovaní prirodzeného jazyka z roku 2000. Každý rok sa na konferencii konal workshop zameraný na náročný problém v oblasti spracovania prirodzeného jazyka; v roku 2000 išlo o identifikáciu menných fráz. Model sa trénoval na denníku Wall Street Journal, pričom „časti 15 – 18 slúžili ako trénovacie údaje (211727 tokenov) a časť 20 slúžila ako testovacie údaje (47377 tokenov)“. Môžete si prečítať [článok o zdieľanej úlohe](https://aclanthology.org/W00-0726/) a [výsledky](https://ifarm.nl/erikt/research/np-chunking.html).

### Výzva – vylepšite svojho bota pomocou spracovania prirodzeného jazyka

V predchádzajúcej lekcii ste vytvorili veľmi jednoduchého bota na otázky a odpovede. Teraz Marvina trochu zľudštíte tým, že zanalyzujete sentiment používateľského vstupu a vypíšete odpoveď, ktorá mu zodpovedá. Budete tiež musieť identifikovať `noun_phrase` a opýtať sa naň.

Pri vytváraní lepšieho konverzačného bota postupujte takto:

1. Vypíšte pokyny, ktoré používateľovi vysvetlia, ako s botom komunikovať
2. Spustite cyklus 
   1. Prijmite vstup od používateľa
   2. Ak chce používateľ skončiť, ukončite program
   3. Spracujte vstup používateľa a určte vhodnú odpoveď podľa sentimentu
   4. Ak sa v sentimentovej analýze zistí menná fráza, vytvorte jej množné číslo a požiadajte o ďalšie informácie o danej téme
   5. Vypíšte odpoveď
3. Vráťte sa na krok 2

Tu je úryvok kódu na určenie sentimentu pomocou TextBlob. Všimnite si, že existujú iba štyri *stupne* odpovede podľa sentimentu (ak chcete, môžete ich vytvoriť viac):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Tu je ukážkový výstup, ktorý vám poslúži ako pomôcka (vstup používateľa je na riadkoch začínajúcich sa znakom >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Jedným z možných riešení úlohy je [tu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Overenie vedomostí

1. Myslíte si, že empatické odpovede by niekoho „oklamali“ a presvedčili ho, že bot mu naozaj rozumie?
2. Urobí identifikácia mennej frázy bota „dôveryhodnejším“?
3. Prečo je užitočné extrahovať z vety „mennú frázu“?

---

Vytvorte bota podľa predchádzajúcej úlohy na overenie vedomostí a otestujte ho na priateľovi. Dokáže ho oklamať? Dokážete svojho bota urobiť „dôveryhodnejším“?

## 🚀 Výzva

Vyberte si úlohu z predchádzajúcej časti na overenie vedomostí a skúste ju implementovať. Otestujte bota na priateľovi. Dokáže ho oklamať? Dokážete svojho bota urobiť „dôveryhodnejším“?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Opakovanie a samostatné štúdium

V nasledujúcich lekciách sa dozviete viac o analýze sentimentu. Preskúmajte túto zaujímavú techniku v článkoch, ako sú napríklad tieto na stránke [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadanie 

[Naučte bota odpovedať](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->