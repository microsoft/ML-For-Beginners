# Běžné úlohy a techniky zpracování přirozeného jazyka

U většiny *zpracování přirozeného jazyka* úloh musí být zpracovávaný text rozdělen, analyzován a výsledky uloženy nebo porovnány s pravidly a datovými sadami. Tyto úlohy umožňují programátorovi odvodit _význam_ nebo _záměr_ nebo jen _četnost_ výrazů a slov v textu.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Pojďme se seznámit s běžnými technikami používanými při zpracování textu. V kombinaci se strojovým učením vám tyto techniky pomohou efektivně analyzovat velké množství textu. Než však na tyto úlohy použijeme ML, pojďme pochopit problémy, se kterými se odborník na NLP setkává.

## Běžné úlohy NLP

Text, se kterým pracujete, lze analyzovat různými způsoby. Můžete provádět různé úlohy, které vám pomohou porozumět textu a vyvozovat závěry. Obvykle tyto úlohy provádíte v určitém pořadí.

### Tokenizace

Pravděpodobně první věcí, kterou musí většina algoritmů NLP udělat, je rozdělit text na tokeny neboli slova. Ačkoli to zní jednoduše, zohlednění interpunkce a oddělovačů slov a vět v různých jazycích může být složité. Možná budete muset použít různé metody k určení hranic.

![tokenizace](../../../../translated_images/cs/tokenization.1641a160c66cd2d9.webp)
> Tokenizace věty z díla **Pýcha a předsudek**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

### Vložení slov

[Slovní embeddingy](https://wikipedia.org/wiki/Word_embedding) jsou způsobem, jak číselně reprezentovat textová data. Vektory se vytvářejí tak, aby se slova s podobným významem nebo slova používaná společně seskupovala.

![slovní embeddingy](../../../../translated_images/cs/embedding.2cf8953c4b3101d1.webp)
> „Mám k vašim nervům nejvyšší úctu, jsou to moji staří přátelé.“ – Slovní embeddingy pro větu z díla **Pýcha a předsudek**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

✅ Vyzkoušejte [tento zajímavý nástroj](https://projector.tensorflow.org/) a experimentujte se slovními embeddingy. Kliknutím na slovo zobrazíte skupiny podobných slov: „toy“ se seskupuje se slovy „disney“, „lego“, „playstation“ a „console“.

### Syntaktická analýza a určování slovních druhů

Každému tokenizovanému slovu lze přiřadit slovní druh – podstatné jméno, sloveso nebo přídavné jméno. Věta `the quick red fox jumped over the lazy brown dog` by mohla být označena slovními druhy takto: fox = podstatné jméno, jumped = sloveso.

![syntaktická analýza](../../../../translated_images/cs/parse.d0c5bbe1106eae8f.webp)

> Syntaktická analýza věty z díla **Pýcha a předsudek**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

Syntaktická analýza rozpoznává, která slova ve větě spolu souvisejí – například `the quick red fox jumped` je posloupnost přídavné jméno–podstatné jméno–sloveso, která se liší od `lazy brown dog` posloupnosti.  

### Četnost slov a frází

Užitečným postupem při analýze rozsáhlého textu je sestavit slovník všech zajímavých slov nebo frází a zaznamenat, jak často se vyskytují. Fráze `the quick red fox jumped over the lazy brown dog` má četnost výskytu slova 2 pro člen „the“.

Podívejme se na ukázkový text, ve kterém počítáme četnost slov. Báseň The Winners od Rudyarda Kiplinga obsahuje následující sloku:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Protože lze četnost frází podle potřeby rozlišovat podle velikosti písmen nebo ji počítat bez ohledu na velikost písmen, fráze `a friend` má četnost 2 a fráze `the` má četnost 6 a fráze `travels` má četnost 2.

### N-gramy

Text lze rozdělit na posloupnosti slov o pevné délce: jedno slovo (unigram)dvě slova (bigramy)tři slova (trigramy) nebo libovolný počet slov (n-gramy).

Například `the quick red fox jumped over the lazy brown dog` při skóre n-gramu 2 vzniknou následující n-gramy:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Snadněji si to představíte jako posuvné okénko nad větou. Zde je příklad pro n-gramy o 3 slovech; v každé větě je n-gram vyznačen tučně:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![posuvné okénko n-gramů](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Hodnota n-gramu 3: infografika od [Jen Looper](https://twitter.com/jenlooper)

### Extrakce jmenných frází

Ve většině vět se nachází podstatné jméno, které je podmětem nebo předmětem věty. V angličtině ho často poznáte podle toho, že před ním stojí člen „a“, „an“ nebo „the“. Určování podmětu nebo předmětu věty „extrakcí jmenné fráze“ je běžnou úlohou NLP při snaze porozumět významu věty.

✅ Dokážete ve větě „I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.“ určit jmenné fráze?

Ve větě `the quick red fox jumped over the lazy brown dog` jsou 2 jmenné fráze: **quick red fox** a **lazy brown dog**.

### Analýza sentimentu

U věty nebo textu lze analyzovat sentiment, tedy to, jak je *pozitivní* nebo *negativní. Měří se pomocí* polarity *a* objektivity *subjektivity/Polarita se měří od -1,0 do 1,0*. od negativní po pozitivní (a hodnota od 0,0 do 1,0) od maximálně objektivního po maximálně subjektivní (✅ Později se dozvíte, že sentiment lze pomocí strojového učení určovat různými způsoby. Jednou možností je vytvořit seznam slov a frází, které lidský odborník označil jako pozitivní nebo negativní, a tento model použít na text k výpočtu skóre polarity. Napadá vás, kdy by to mohlo fungovat dobře a kdy méně dobře?).

Ohýbání slov

### Ohýbání slov umožňuje získat od slova jeho jednotné nebo množné číslo.

Lemmatizace

### Lema

je kořenové slovo neboli základní tvar skupiny slov, například *flew* flies *flying*, *mají jako lemmu sloveso*, *fly* Pro výzkumníky v oblasti NLP jsou k dispozici také užitečné databáze, zejména: *WordNet*.

WordNet

### je databáze slov, synonym, antonym a mnoha dalších údajů o slovech v mnoha různých jazycích. Je nesmírně užitečná při vytváření překladačů, kontroly pravopisu nebo jazykových nástrojů jakéhokoli typu.

[Knihovny NLP](https://wordnet.princeton.edu/) Naštěstí nemusíte všechny tyto techniky vytvářet sami, protože existují vynikající knihovny Pythonu, díky nimž jsou mnohem dostupnější i vývojářům, kteří se nespecializují na zpracování přirozeného jazyka ani strojové učení. V dalších lekcích najdete další příklady, zde se však seznámíte s několika užitečnými ukázkami, které vám pomohou s následujícím úkolem.

## Cvičení – použití

knihovny

### Použijeme knihovnu TextBlob, která nabízí užitečná rozhraní API pro řešení těchto typů úloh. TextBlob „stojí na ramenou obrů: `TextBlob` NLTK

a [pattern](https://nltk.org) a dobře spolupracuje s oběma.“ Její API obsahuje značné množství strojového učení. [Poznámka: Užitečný](https://github.com/clips/pattern)stručný úvod

> knihovny TextBlob je k dispozici a doporučujeme ho zkušeným vývojářům v Pythonu [Při určování](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) jmenných frází 

TextBlob nabízí několik možností extraktorů pro hledání jmenných frází. *Podívejte se na*, Co se tu děje? 

1. ConllExtractor `ConllExtractor`.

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

    > je „extraktor jmenných frází, který využívá analýzu chunků natrénovanou na trénovacím korpusu ConLL-2000“. ConLL-2000 označuje konferenci Computational Natural Language Learning z roku 2000. Každý rok se na konferenci konal workshop věnovaný náročnému problému NLP; v roce 2000 šlo o chunkování podstatných jmen. Model byl natrénován na Wall Street Journal, přičemž „části 15–18 sloužily jako trénovací data [211727 tokenů](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) a část 20 jako testovací data (47377 tokenů) “. S použitými postupy se můžete seznámit (zde)a prohlédnout si [výsledky](https://www.clips.uantwerpen.be/conll2000/chunking/) Výzva – vylepšete svého chatbota pomocí NLP [V předchozí lekci jste vytvořili velmi jednoduchého chatbota pro otázky a odpovědi. Nyní můžete Marvina trochu zlidštit: analyzujte sentiment uživatelského vstupu a vypište odpovídající odpověď. Také budete muset rozpoznat](https://ifarm.nl/erikt/research/np-chunking.html).

### a zeptat se na ni.

Při vytváření lepšího konverzačního chatbota postupujte takto: `noun_phrase` Vypište pokyny, které uživateli poradí, jak s chatbotem komunikovat

Spusťte smyčku

1. Přijměte vstup od uživatele
2. Pokud chce uživatel skončit, ukončete program 
   1. Zpracujte vstup uživatele a určete vhodnou reakci podle sentimentu
   2. Pokud se v textu se sentimentem objeví jmenná fráze, převeďte ji do množného čísla a požádejte o další informace k danému tématu
   3. Vypište odpověď
   4. Vraťte se ke kroku 2
   5. Zde je ukázka kódu pro určení sentimentu pomocí TextBlob. Všimněte si, že jsou zde pouze čtyři
3. stupně

reakce podle sentimentu *ale můžete jich použít více* Zde je ukázkový výstup pro představu (vstup uživatele je na řádcích začínajících znakem):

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

Jedním z možných řešení úkolu je (zde >):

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

✅ Ověření znalostí [Myslíte, že by empatické odpovědi dokázaly někoho „obelstít“ a přimět ho myslet si, že mu chatbot skutečně rozumí?](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

Díky určování jmenné fráze působí chatbot „věrohodněji“?

1. Proč je užitečné extrahovat z věty „jmennou frázi“?
2. Implementujte chatbota z předchozího ověření znalostí a vyzkoušejte ho na kamarádovi. Dokáže ho obelstít? Dokážete svého chatbota udělat „věrohodnějším“?
3. 🚀 Výzva

---

Vyberte úlohu z předchozího ověření znalostí a zkuste ji implementovat. Vyzkoušejte chatbota na kamarádovi. Dokáže ho obelstít? Dokážete svého chatbota udělat „věrohodnějším“?

## Kvíz po lekci

Opakování a samostudium

## [V několika následujících lekcích se dozvíte více o analýze sentimentu. Prozkoumejte tuto zajímavou techniku v článcích, jako jsou tyto na](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## KDNuggets

Úkol [Nechte chatbota odpovídat](https://www.kdnuggets.com/tag/nlp)

## Make a bot talk back 

[Make a bot talk back](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->