# Běžné úlohy a techniky zpracování přirozeného jazyka

U většiny *úloh zpracování přirozeného jazyka* je třeba zpracovávaný text rozdělit, analyzovat a výsledky uložit nebo porovnat s pravidly a datovými sadami. Tyto úlohy umožňují programátorovi odvodit _význam_ nebo _záměr_ nebo pouze _četnost_ výrazů a slov v textu.

## [Kvíz před přednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Pojďme objevit běžné techniky používané při zpracování textu. V kombinaci se strojovým učením vám tyto techniky pomohou efektivně analyzovat velké množství textu. Než ale strojové učení na tyto úlohy použijeme, pojďme porozumět problémům, se kterými se odborník na NLP setkává.

## Běžné úlohy NLP

Text, se kterým pracujete, lze analyzovat různými způsoby. Můžete provádět různé úlohy, díky nimž textu lépe porozumíte a vyvodíte z něj závěry. Obvykle tyto úlohy provádíte postupně.

### Tokenizace

První věcí, kterou musí většina algoritmů NLP pravděpodobně udělat, je rozdělit text na tokeny neboli slova. I když to zní jednoduše, zohlednění interpunkce a oddělovačů slov a vět v různých jazycích může být složité. K určení hranic možná budete muset použít různé metody.

![tokenizace](../../../../translated_images/cs/tokenization.1641a160c66cd2d9.webp)
> Tokenizace věty z **Pýchy a předsudku**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

### Vektorové reprezentace slov

[Vektorové reprezentace slov](https://wikipedia.org/wiki/Word_embedding) umožňují převést textová data na číselnou podobu. Vytvářejí se tak, aby se slova s podobným významem nebo slova používaná společně seskupovala.

![vektorové reprezentace slov](../../../../translated_images/cs/embedding.2cf8953c4b3101d1.webp)
> „Mám k vašim nervům nejvyšší úctu, jsou to moji staří přátelé.“ – Vektorové reprezentace slov ve větě z knihy **Pýchy a předsudku**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

✅ Vyzkoušejte [tento zajímavý nástroj](https://projector.tensorflow.org/) a experimentujte s vektorovými reprezentacemi slov. Kliknutím na slovo zobrazíte skupiny podobných slov: „toy“ se seskupí se slovy „disney“, „lego“, „playstation“ a „console“.

### Syntaktická analýza a určování slovních druhů

Každému tokenizovanému slovu lze přiřadit slovní druh – podstatné jméno, sloveso nebo přídavné jméno. Věta `the quick red fox jumped over the lazy brown dog` může mít následující označení slovních druhů: fox = podstatné jméno, jumped = sloveso.

![syntaktická analýza](../../../../translated_images/cs/parse.d0c5bbe1106eae8f.webp)

> Syntaktická analýza věty z **Pýchy a předsudku**. Infografika od [Jen Looper](https://twitter.com/jenlooper)

Syntaktická analýza rozpoznává, která slova spolu ve větě souvisejí – například `the quick red fox jumped` je posloupnost přídavné jméno–podstatné jméno–sloveso, která se liší od `lazy brown dog` posloupnosti.  

### Četnost slov a frází

Užitečným postupem při analýze rozsáhlého textu je vytvořit slovník všech zajímavých slov nebo frází a zaznamenat, jak často se vyskytují. Fráze `the quick red fox jumped over the lazy brown dog` má ve větě četnost výskytu 2.

Podívejme se na ukázkový text, ve kterém spočítáme četnost slov. Báseň The Winners od Rudyarda Kiplinga obsahuje následující verš:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Protože četnosti frází mohou být podle potřeby citlivé či necitlivé na velikost písmen, fráze `a friend` má četnost 2 a fráze `the` má četnost 6 a fráze `travels` má četnost 2.

### N-gramy

Text lze rozdělit na posloupnosti slov pevné délky: jedno slovo (unigram), dvě slova (bigramy), tři slova (trigramy) nebo libovolný počet slov (n-gramy).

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

Představit si to můžete jako posuvné okénko nad větou. Zde jsou n-gramy o 3 slovech; v každém řádku je n-gram vyznačen tučně:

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

Ve většině vět se nachází podstatné jméno, které je podmětem nebo předmětem věty. V angličtině ho často poznáme podle toho, že před ním stojí člen „a“, „an“ nebo „the“. Určení podmětu nebo předmětu věty pomocí „extrakce jmenné fráze“ je běžnou úlohou NLP, když se snažíme porozumět významu věty.

✅ Dokážete ve větě „Nemohu si přesně vybavit hodinu, místo, pohled ani slova, která položila základy. Je to už tak dávno. Byla jsem uprostřed toho všeho, ještě než jsem si uvědomila, že jsem začala.“ určit jmenné fráze?

Ve větě `the quick red fox jumped over the lazy brown dog` jsou 2 jmenné fráze: **quick red fox** a **lazy brown dog**.

### Analýza sentimentu

Větu nebo text lze analyzovat z hlediska sentimentu, tedy toho, jak je *pozitivní* nebo *negativní. Sentiment se měří pomocí* polarity *a* objektivity *a subjektivity/textu.*. Polarita se měří v rozsahu od -1,0 do 1,0 (od negativní po pozitivní) a objektivita v rozsahu od 0,0 do 1,0 (od nejobjektivnější po nejsubjektivnější).

✅ Později se dozvíte, že sentiment lze pomocí strojového učení určovat různými způsoby. Jednou z možností je vytvořit seznam slov a frází, které lidský odborník označil jako pozitivní nebo negativní, a tento model použít k výpočtu skóre polarity textu. Vidíte, v jakých situacích by to mohlo fungovat a v jakých méně dobře?

Nástroje NLP se učí vzorce z textů použitých k jejich vytvoření, takže mohou fungovat odlišně v různých jazycích, nářečích a kulturních kontextech. Skóre sentimentu nemusí zachytit sarkasmus, idiomy, zápor ani okolní konverzaci. Berte skóre jako podnět k dalšímu zkoumání, nikoli jako hodnocení člověka.

### Tvaroslovné změny

Tvaroslovné změny umožňují získat od daného slova jeho jednotné nebo množné číslo.

### Lematizace

Základní tvar *je kořenové slovo neboli heslové slovo pro skupinu slov, například* slova *flew*, *flies*, *flying* mají jako základní tvar sloveso *fly*.

Pro výzkumníky v oblasti NLP jsou k dispozici také užitečné databáze, zejména:

### WordNet

[WordNet](https://wordnet.princeton.edu/) je databáze slov, synonym, antonym a mnoha dalších údajů o slovech v různých jazycích. Je velmi užitečná při vytváření překladů, nástrojů pro kontrolu pravopisu nebo jakýchkoli jazykových nástrojů.

## Knihovny NLP

Naštěstí nemusíte všechny tyto techniky vytvářet sami, protože jsou k dispozici skvělé knihovny pro Python, které výrazně usnadňují práci vývojářům bez specializace na zpracování přirozeného jazyka nebo strojové učení. V dalších lekcích najdete další příklady, ale zde se seznámíte s několika užitečnými ukázkami, které vám pomohou s následujícím úkolem.

### Cvičení – použití knihovny `TextBlob` library

Použijeme knihovnu TextBlob, která obsahuje užitečná API pro řešení těchto úloh. TextBlob „stojí na bedrech obrů, kterými jsou [NLTK](https://nltk.org) a [pattern](https://github.com/clips/pattern), a dobře spolupracuje s oběma.“ V jejím API je zabudováno značné množství strojového učení.

> Poznámka: Užitečný průvodce [Rychlý start](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) pro TextBlob je určen zkušeným vývojářům v Pythonu 

Při pokusu o určení *jmenných frází*, TextBlob nabízí několik možností extraktorů pro vyhledávání jmenných frází. 

1. Podívejte se na `ConllExtractor`.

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

    > Co se tu děje? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) je „extraktor jmenných frází, který používá chunk parsing natrénovaný na trénovacím korpusu ConLL-2000“. ConLL-2000 označuje konferenci Conference on Computational Natural Language Learning konanou v roce 2000. Každý rok se na konferenci pořádal workshop zaměřený na obtížný problém NLP; v roce 2000 šlo o chunkování jmenných frází. Model byl natrénován na Wall Street Journal, přičemž „sekce 15–18 sloužily jako trénovací data (211727 tokenů) a sekce 20 jako testovací data (47377 tokenů)“. Můžete si přečíst [článek o společném úkolu](https://aclanthology.org/W00-0726/) a [výsledky](https://ifarm.nl/erikt/research/np-chunking.html).

### Výzva – vylepšete svého bota pomocí NLP

V předchozí lekci jste vytvořili velmi jednoduchého bota pro otázky a odpovědi. Nyní Marvina trochu zcitlivíte tím, že zanalyzujete sentiment uživatelského vstupu a vypíšete odpovídající reakci. Budete také muset určit `noun_phrase` a zeptat se na něj.

Při vytváření lepšího konverzačního bota postupujte takto:

1. Vypište pokyny, které uživateli poradí, jak s botem komunikovat
2. Spusťte smyčku 
   1. Přijměte vstup od uživatele
   2. Pokud chce uživatel skončit, ukončete program
   3. Zpracujte vstup uživatele a určete vhodnou reakci podle sentimentu
   4. Pokud se v sentimentu rozpozná jmenná fráze, převeďte ji do množného čísla a požádejte o další vstup k danému tématu
   5. Vypište odpověď
3. Vraťte se ke kroku 2

Zde je ukázka kódu pro určení sentimentu pomocí TextBlob. Všimněte si, že existují pouze čtyři *stupně* reakce podle sentimentu (ale pokud chcete, můžete jich mít více):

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

Zde je několik ukázkových výstupů, které vám mohou posloužit jako vodítko (vstup uživatele je na řádcích začínajících >):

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

Jedním z možných řešení úlohy je [zde](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Ověření znalostí

1. Myslíte si, že by empatické reakce někoho „oklamaly“ a přiměly ho uvěřit, že mu bot skutečně rozumí?
2. Díky rozpoznání jmenné fráze působí bot „věrohodněji“?
3. Proč je užitečné extrahovat z věty „jmennou frázi“?

---

Implementujte bota z předchozího ověření znalostí a vyzkoušejte ho na kamarádovi. Dokáže ho oklamat? Dokážete svého bota učinit „věrohodnějším“?

## 🚀 Výzva

Vyberte si úlohu z předchozího ověření znalostí a zkuste ji implementovat. Vyzkoušejte bota na kamarádovi. Dokáže ho oklamat? Dokážete svého bota učinit „věrohodnějším“?

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Opakování a samostudium

V několika následujících lekcích se dozvíte více o analýze sentimentu. Prostudujte si tuto zajímavou techniku v článcích, jako jsou například tyto na [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Zadání 

[Nechte bota, aby odpovídal](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->