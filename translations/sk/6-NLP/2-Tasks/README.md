# Bežné úlohy a techniky spracovania prirodzeného jazyka

Pri väčšine *úloh spracovania prirodzeného jazyka* úloh treba text, ktorý sa má spracovať, rozdeliť, preskúmať a výsledky uložiť alebo porovnať s pravidlami a súbormi údajov. Tieto úlohy umožňujú programátorovi odvodiť _význam_ alebo _zámer_ alebo iba _frekvenciu_ výskytu výrazov a slov v texte.

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Pozrime sa na bežné techniky používané pri spracovaní textu. V kombinácii so strojovým učením vám tieto techniky pomáhajú efektívne analyzovať veľké množstvo textu. Pred použitím strojového učenia na tieto úlohy si však najprv objasnime problémy, s ktorými sa stretáva odborník na NLP.

## Bežné úlohy v NLP

Text, s ktorým pracujete, možno analyzovať rôznymi spôsobmi. Môžete vykonávať rôzne úlohy, ktoré vám pomôžu porozumieť textu a vyvodiť závery. Zvyčajne tieto úlohy vykonávate postupne.

### Tokenizácia

Pravdepodobne prvým krokom väčšiny algoritmov NLP je rozdelenie textu na tokeny alebo slová. Hoci to znie jednoducho, zohľadnenie interpunkcie a oddeľovačov slov a viet v rôznych jazykoch môže byť zložité. Na určenie hraníc možno budete musieť použiť rôzne metódy.

![tokenizácia](../../../../translated_images/sk/tokenization.1641a160c66cd2d9.webp)
> Tokenizácia vety z diela **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

### Vektorové reprezentácie

[Vektorové reprezentácie slov](https://wikipedia.org/wiki/Word_embedding) umožňujú previesť textové údaje na číselné. Vytvárajú sa tak, aby sa slová s podobným významom alebo slová používané spolu zoskupovali.

![vektorové reprezentácie slov](../../../../translated_images/sk/embedding.2cf8953c4b3101d1.webp)
> „Veľmi si vážim vaše nervy, sú to moji starí priatelia.“ – Vektorové reprezentácie slov vo vete z diela **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

✅ Vyskúšajte [tento zaujímavý nástroj](https://projector.tensorflow.org/) a experimentujte s vektorovými reprezentáciami slov. Kliknutím na slovo sa zobrazia skupiny podobných slov: „toy“ sa zoskupuje so slovami „disney“, „lego“, „playstation“ a „console“.

### Syntaktická analýza a značkovanie slovných druhov

Každému tokenizovanému slovu možno priradiť slovný druh – podstatné meno, sloveso alebo prídavné meno. Vete `the quick red fox jumped over the lazy brown dog` možno priradiť značky slovných druhov takto: fox = podstatné meno, jumped = sloveso.

![syntaktická analýza](../../../../translated_images/sk/parse.d0c5bbe1106eae8f.webp)

> Syntaktická analýza vety z diela **Pýcha a predsudok**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

Syntaktická analýza zisťuje, ktoré slová vo vete spolu súvisia – napríklad `the quick red fox jumped` je postupnosť prídavné meno – podstatné meno – sloveso, ktorá sa líši od `lazy brown dog` postupnosti.  

### Frekvencie slov a slovných spojení

Pri analýze veľkého množstva textu je užitočné vytvoriť slovník všetkých zaujímavých slov alebo slovných spojení a zaznamenať, ako často sa vyskytujú. Slovné spojenie `the quick red fox jumped over the lazy brown dog` má frekvenciu výskytu slova „the“ rovnu 2.

Pozrime sa na príklad textu, v ktorom spočítame frekvencie slov. Nasledujúca strofa je z básne The Winners od Rudyarda Kiplinga:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Keďže frekvencie slovných spojení môžu podľa potreby rozlišovať alebo nerozlišovať veľké a malé písmená, slovné spojenie `a friend` má frekvenciu 2 a `the` má frekvenciu 6 a `travels` má frekvenciu 2.

### N-gramy

Text možno rozdeliť na postupnosti slov pevnej dĺžky: jedno slovo (unigram), dve slová (bigramy), tri slová (trigramy) alebo ľubovoľný počet slov (n-gramy).

Napríklad `the quick red fox jumped over the lazy brown dog` pri skóre n-gramu 2 vzniknú nasledujúce n-gramy:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Možno si to ľahšie predstavíte ako posuvné okienko nad vetou. Tu je príklad pre n-gramy s 3 slovami; v každej vete je n-gram vyznačený tučným písmom:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Posuvné okno n-gramov](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Hodnota n-gramu 3: infografika od [Jen Looper](https://twitter.com/jenlooper)

### Extrahovanie menných fráz

Vo väčšine viet sa nachádza podstatné meno, ktoré je podmetom alebo predmetom vety. V angličtine ho často možno rozpoznať podľa toho, že mu predchádza „a“, „an“ alebo „the“. Určenie podmetu alebo predmetu vety „extrahovaním mennej frázy“ je v NLP bežnou úlohou pri snahe porozumieť významu vety.

✅ Vo vete „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.“ dokážete určiť menné frázy?

Vo vete `the quick red fox jumped over the lazy brown dog` sa nachádzajú 2 menné frázy: **quick red fox** a **lazy brown dog**.

### Analýza sentimentu

Vetu alebo text možno analyzovať z hľadiska sentimentu, teda určiť, nakoľko je *pozitívny* alebo *negatívny. Sentiment sa meria pomocou* polarity *a* objektivity *a subjektivity/Polarity sa meria v rozsahu od -1,0 do 1,0*. od negatívnej po pozitívnu (a od 0,0 do 1,0) od najobjektívnejšieho po najsubjektívnejšie (.).

✅ Neskôr sa dozviete, že sentiment možno pomocou strojového učenia určovať rôznymi spôsobmi. Jedným z nich je vytvoriť zoznam slov a slovných spojení, ktoré ľudský odborník označil ako pozitívne alebo negatívne, a použiť tento model na výpočet skóre polarity textu. Viete si predstaviť, v ktorých situáciách by to fungovalo dobre a v ktorých menej dobre?

### Skloňovanie

Skloňovanie umožňuje získať jednotné alebo množné číslo slova.

### Lematizácia

Léma *je koreňové slovo alebo heslové slovo skupiny slov, napríklad* slová *flew*, *flies*, *flying* majú za lemu sloveso *fly*.

Pre výskumníkov v oblasti NLP sú k dispozícii aj užitočné databázy, najmä:

### WordNet

[WordNet](https://wordnet.princeton.edu/) je databáza slov, synoným, antoným a mnohých ďalších údajov o jednotlivých slovách v rôznych jazykoch. Je nesmierne užitočná pri vytváraní prekladov, nástrojov na kontrolu pravopisu alebo akýchkoľvek jazykových nástrojov.

## Knižnice NLP

Našťastie nemusíte všetky tieto techniky vytvárať sami, pretože existujú výborné knižnice Pythonu, vďaka ktorým sú oveľa dostupnejšie aj pre vývojárov, ktorí sa nešpecializujú na spracovanie prirodzeného jazyka ani strojové učenie. V nasledujúcich lekciách nájdete ďalšie príklady, no tu sa naučíte niekoľko užitočných postupov, ktoré vám pomôžu pri ďalšej úlohe.

### Cvičenie – použitie knižnice `TextBlob` knižnice

Použime knižnicu TextBlob, ktorá obsahuje užitočné API na riešenie takýchto úloh. TextBlob „stojí na pleciach obrov [NLTK](https://nltk.org) a [pattern](https://github.com/clips/pattern)a dobre spolupracuje s oboma.“ V jej API je zabudované značné množstvo strojového učenia.

> Poznámka: Užitočný [rýchly úvod](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) knižnice TextBlob je k dispozícii; odporúčame ho skúseným vývojárom v jazyku Python 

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

    > Čo sa tu deje? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) je „extraktor menných fráz, ktorý využíva chunk parsing trénovaný na korpuse ConLL-2000“. ConLL-2000 odkazuje na konferenciu Computational Natural Language Learning z roku 2000. Každý rok sa na konferencii konal workshop zameraný na riešenie náročného problému v NLP; v roku 2000 išlo o identifikáciu menných fráz. Model bol natrénovaný na denníku Wall Street Journal, pričom „časti 15 až 18 tvorili tréningové údaje (211727 tokenov) a časť 20 testovacie údaje (47377 tokenov)“. Postupy, ktoré sa použili, si môžete pozrieť [tu](https://www.clips.uantwerpen.be/conll2000/chunking/) a [výsledky](https://ifarm.nl/erikt/research/np-chunking.html).

### Výzva – vylepšite svojho bota pomocou NLP

V predchádzajúcej lekcii ste vytvorili veľmi jednoduchého Q&A bota. Teraz Marvina trochu zcitlivíte: zanalyzujete sentiment vstupu a vypíšete odpoveď, ktorá mu zodpovedá. Budete tiež musieť identifikovať `noun_phrase` a opýtať sa naň.

Pri vytváraní lepšieho konverzačného bota postupujte takto:

1. Vypíšte pokyny, ktoré používateľovi vysvetlia, ako s botom komunikovať
2. Spustite slučku 
   1. Prijmite vstup od používateľa
   2. Ak používateľ požiadal o ukončenie, ukončite program
   3. Spracujte vstup používateľa a určte vhodnú odpoveď podľa sentimentu
   4. Ak sa v sentimente zistí menná fráza, vytvorte jej množné číslo a požiadajte o ďalšie informácie na danú tému
   5. Vypíšte odpoveď
3. Vráťte sa na krok 2

Tu je úryvok kódu na určovanie sentimentu pomocou TextBlob. Všimnite si, že sú uvedené iba štyri *stupne* odpovede podľa sentimentu (ak chcete, môžete ich pridať viac):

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

Tu je ukážkový výstup, ktorý vám poslúži ako pomôcka (vstup používateľa je na riadkoch začínajúcich sa >):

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

Jedno z možných riešení úlohy nájdete [tu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Overenie vedomostí

1. Myslíte si, že by empatické odpovede „oklamali“ niekoho tak, aby uveril, že mu bot skutočne porozumel?
2. Vďaka identifikácii mennej frázy pôsobí bot „presvedčivejšie“?
3. Prečo by bolo užitočné extrahovať z vety „mennú frázu“?

---

Implementujte bota z predchádzajúcej kontroly vedomostí a vyskúšajte ho na kamarátovi. Dokáže ho oklamať? Dokážete svojho bota urobiť „presvedčivejším“?

## 🚀Výzva

Vyberte si úlohu z predchádzajúcej kontroly vedomostí a pokúste sa ju implementovať. Vyskúšajte bota na kamarátovi. Dokáže ho oklamať? Dokážete svojho bota urobiť „presvedčivejším“?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Opakovanie a samostatné štúdium

V nasledujúcich lekciách sa dozviete viac o analýze sentimentu. Preskúmajte túto zaujímavú techniku v článkoch, ako sú tieto na [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadanie 

[Vytvorte bota, ktorý odpovedá](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->