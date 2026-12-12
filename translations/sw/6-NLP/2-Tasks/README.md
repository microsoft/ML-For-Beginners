# Kazi na mbinu za kawaida za uchakataji wa lugha asilia

Kwa kazi nyingi za *uchakataji wa lugha asilia* maandishi yanayochakatwa lazima yagawanywe, yachunguzwe, na matokeo yahifadhiwe au yalinganishwe na kanuni na seti za data. Kazi hizi humwezesha mtayarishaji wa programu kubaini _maana_ au _nia_ au tu _idadi_ ya istilahi na maneno katika maandishi.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Hebu tugundue mbinu za kawaida zinazotumiwa katika kuchakata maandishi. Zinapounganishwa na ujifunzaji wa mashine, mbinu hizi hukusaidia kuchanganua kiasi kikubwa cha maandishi kwa ufanisi. Hata hivyo, kabla ya kutumia ML katika kazi hizi, hebu tuelewe matatizo anayokumbana nayo mtaalamu wa NLP.

## Kazi za kawaida katika NLP

Kuna njia tofauti za kuchanganua maandishi unayoshughulikia. Kuna kazi unazoweza kufanya, na kupitia kazi hizi unaweza kuelewa maandishi na kufikia hitimisho. Kwa kawaida hufanya kazi hizi kwa mfuatano.

### Ugawaji wa tokeni

Huenda jambo la kwanza ambalo algoriti nyingi za NLP zinapaswa kufanya ni kugawa maandishi katika tokeni, au maneno. Ingawa hili linaonekana rahisi, kuzingatia alama za uakifishaji na vitenganishi vya maneno na sentensi vya lugha tofauti kunaweza kufanya jambo hili kuwa gumu. Huenda ukahitaji kutumia mbinu mbalimbali kubaini mipaka.

![ugawaji wa tokeni](../../../../translated_images/sw/tokenization.1641a160c66cd2d9.webp)
> Kugawa sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

### Uwakilishaji wa maneno

[Uwakilishaji wa maneno kwa vekta](https://wikipedia.org/wiki/Word_embedding) ni njia ya kubadilisha data yako ya maandishi kuwa nambari. Uwakilishaji huu hufanywa kwa namna ambayo maneno yenye maana zinazofanana au yanayotumiwa pamoja hujikusanya.

![uwakilishaji wa maneno kwa vekta](../../../../translated_images/sw/embedding.2cf8953c4b3101d1.webp)
> “Ninaheshimu sana hali ya mishipa yako, ni marafiki wangu wa zamani.” - Uwakilishaji wa maneno kwa vekta wa sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

✅ Jaribu [zana hii ya kuvutia](https://projector.tensorflow.org/) ili ujaribu uwakilishaji wa maneno kwa vekta. Kubofya neno moja huonyesha makundi ya maneno yanayofanana: 'toy' hujikusanya pamoja na 'disney', 'lego', 'playstation' na 'console'.

### Uchanganuzi wa kisarufi na uwekaji wa lebo za aina za maneno

Kila neno lililogawanywa katika tokeni linaweza kuwekewa lebo ya aina ya neno—nomino, kitenzi au kivumishi. Sentensi `the quick red fox jumped over the lazy brown dog` inaweza kuwekewa lebo za POS kama hivi: fox = nomino, jumped = kitenzi.

![uchanganuzi wa kisarufi](../../../../translated_images/sw/parse.d0c5bbe1106eae8f.webp)

> Kuchanganua sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

Uchanganuzi wa kisarufi hutambua maneno yanayohusiana katika sentensi—kwa mfano `the quick red fox jumped` ni mfuatano wa kivumishi-nomino-kitenzi ambao ni tofauti na `lazy brown dog` mfuatano.  

### Marudio ya maneno na vifungu vya maneno

Utaratibu muhimu unapochanganua maandishi mengi ni kuunda kamusi ya kila neno au kifungu cha maneno kinachokuvutia na kuhesabu mara kinapoonekana. Kifungu cha maneno `the quick red fox jumped over the lazy brown dog` kina marudio ya neno 2 katika the.

Hebu tuangalie mfano wa maandishi ambamo tunahesabu marudio ya maneno. Shairi la Rudyard Kipling The Winners lina ubeti ufuatao:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Kwa kuwa marudio ya vifungu vya maneno yanaweza kutofautisha herufi kubwa na ndogo au kutozitofautisha, kama inavyohitajika, kifungu cha maneno `a friend` kina marudio 2 na `the` kina marudio 6, na `travels` kina marudio 2.

### N-gramu

Maandishi yanaweza kugawanywa katika mfuatano wa maneno wenye urefu maalumu: neno moja (unigramu), maneno mawili (bigramu), maneno matatu (trigramu) au idadi yoyote ya maneno (n-gramu).

Kwa mfano `the quick red fox jumped over the lazy brown dog` kwa alama ya n-gramu ya 2 hutokeza n-gramu zifuatazo:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Huenda ikawa rahisi zaidi kuiona akilini kama kisanduku kinachoteleza juu ya sentensi. Hapa kinaonyeshwa kwa n-gramu za maneno 3; n-gramu imeandikwa kwa herufi nzito katika kila sentensi:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![Dirisha linaloteleza la n-gramu](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Thamani ya n-gramu ya 3: Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

### Utoaji wa vifungu vya nomino

Katika sentensi nyingi, kuna nomino ambayo ni kiima au yambwa ya sentensi. Katika Kiingereza, mara nyingi hutambulika kwa kuwa na 'a', 'an' au 'the' kabla yake. Kutambua kiima au yambwa ya sentensi kwa 'kutoa kifungu cha nomino' ni kazi ya kawaida katika NLP wakati wa kujaribu kuelewa maana ya sentensi.

✅ Katika sentensi “Siwezi kubaini saa, au mahali, au sura au maneno yaliyoweka msingi. Ni zamani sana. Nilikuwa katikati kabla sijajua kwamba nilikuwa nimeanza.”, unaweza kutambua vifungu vya nomino?

Katika sentensi `the quick red fox jumped over the lazy brown dog` kuna vifungu 2 vya nomino: **quick red fox** na **lazy brown dog**.

### Uchanganuzi wa hisia

Sentensi au maandishi yanaweza kuchanganuliwa ili kubaini hisia, yaani jinsi yalivyo *chanya* au *hasi* . Hisia hupimwa kwa *upolariti* na *usawaziko/utegemezi*. Upolariti hupimwa kuanzia -1.0 hadi 1.0 (hasi hadi chanya) na 0.0 hadi 1.0 (kutoka lengo zaidi hadi tegemezi zaidi).

✅ Baadaye utajifunza kuwa kuna njia tofauti za kubaini hisia kwa kutumia ujifunzaji wa mashine, lakini njia moja ni kuwa na orodha ya maneno na vifungu vya maneno vilivyoainishwa kuwa chanya au hasi na mtaalamu binadamu, kisha kutumia modeli hiyo kwenye maandishi ili kukokotoa alama ya upolariti. Je, unaona jinsi hii inavyoweza kufanya kazi katika baadhi ya hali na isifanye kazi vizuri katika nyingine?

### Ugeuzi wa umbo la neno

Ugeuzi wa umbo la neno hukuwezesha kuchukua neno na kupata umoja au wingi wake.

### Urejeshaji wa neno katika umbo lake msingi

A *lemma* ni mzizi au neno kuu la kundi la maneno, kwa mfano *flew*, *flies*, *flying* yana lemma ya kitenzi *fly*.

Pia kuna hifadhidata muhimu zinazopatikana kwa watafiti wa NLP, hasa:

### WordNet

[WordNet](https://wordnet.princeton.edu/) ni hifadhidata ya maneno, visawe, vinyume na maelezo mengine mengi kuhusu kila neno katika lugha nyingi tofauti. Ni muhimu sana unapojaribu kuunda tafsiri, vikagua tahajia au zana za lugha za aina yoyote.

## Maktaba za NLP

Kwa bahati nzuri, huhitaji kuunda mbinu hizi zote mwenyewe, kwa kuwa kuna maktaba bora za Python zinazorahisisha upatikanaji wake kwa watengenezaji wasiobobea katika uchakataji wa lugha asilia au ujifunzaji wa mashine. Masomo yanayofuata yana mifano zaidi ya maktaba hizi, lakini hapa utajifunza mifano muhimu itakayokusaidia katika kazi inayofuata.

### Zoezi - kutumia `TextBlob` maktaba

Tutumie maktaba inayoitwa TextBlob kwa kuwa ina API muhimu za kushughulikia aina hizi za kazi. TextBlob “inasimama kwenye mabega ya majitu ya [NLTK](https://nltk.org) na [pattern](https://github.com/clips/pattern), na inafanya kazi vizuri pamoja na vyote viwili.” Ina kiasi kikubwa cha ML kilichojumuishwa katika API yake.

> Dokezo: Mwongozo muhimu wa [Mwanzo wa Haraka](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) unapatikana kwa TextBlob na unapendekezwa kwa watengenezaji wa Python wenye uzoefu 

Unapojaribu kutambua *vifungu vya nomino*, TextBlob hutoa chaguo kadhaa za vichimbaji vya kutafuta vifungu vya nomino. 

1. Angalia `ConllExtractor`.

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

    > Nini kinaendelea hapa? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) ni “Kichimbaji cha vifungu vya nomino kinachotumia uchanganuzi wa vipande vilivyofunzwa kwa kutumia korpasi ya mafunzo ya ConLL-2000.” ConLL-2000 inarejelea Kongamano la 2000 la Ujifunzaji wa Lugha Asilia kwa Kompyuta. Kila mwaka kongamano hilo liliandaa warsha ya kushughulikia tatizo gumu la NLP, na mwaka 2000 tatizo hilo lilikuwa kugawa nomino katika vipande. Modeli ilifunzwa kwa kutumia Wall Street Journal, huku “sehemu za 15-18 zikitumika kama data ya mafunzo (tokeni 211727) na sehemu ya 20 kama data ya majaribio (tokeni 47377)”. Unaweza kuangalia taratibu zilizotumika [hapa](https://www.clips.uantwerpen.be/conll2000/chunking/) na [matokeo](https://ifarm.nl/erikt/research/np-chunking.html).

### Changamoto - boresha roboti yako kwa kutumia NLP

Katika somo lililotangulia uliunda roboti rahisi sana ya maswali na majibu. Sasa utamfanya Marvin awe mwenye huruma zaidi kwa kuchanganua hisia katika maandishi yako na kutoa jibu linalolingana na hisia hizo. Pia utahitaji kutambua `noun_phrase` na kuuliza kuihusu.

Hatua za kujenga roboti bora zaidi ya mazungumzo:

1. Chapisha maelekezo yanayomwelekeza mtumiaji jinsi ya kuwasiliana na roboti
2. Anzisha kitanzi 
   1. Pokea ingizo la mtumiaji
   2. Ikiwa mtumiaji ameomba kutoka, basi toka
   3. Chakata ingizo la mtumiaji na ubaini jibu linalofaa kulingana na hisia
   4. Ikiwa kifungu cha nomino kimegunduliwa katika hisia, kiweke katika wingi na uombe maelezo zaidi kuhusu mada hiyo
   5. Chapisha jibu
3. rudia hatua ya 2

Hapa kuna kipande cha msimbo cha kubaini hisia kwa kutumia TextBlob. Kumbuka kuna viwango vinne tu vya *ukali* wa jibu la hisia (unaweza kuongeza vingine ukipenda):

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

Hapa kuna matokeo ya mfano ya kukusaidia (ingizo la mtumiaji liko kwenye mistari inayoanza kwa >):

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

Suluhisho moja linalowezekana la kazi hii ni [hapa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Jaribio la Uelewa

1. Unafikiri majibu ya huruma yangemdanganya mtu na kumfanya afikiri kwamba roboti imemwelewa kweli?
2. Je, kutambua kifungu cha nomino kunafanya roboti “iaminike” zaidi?
3. Kwa nini kutoa “kifungu cha nomino” kutoka kwenye sentensi ni jambo muhimu?

---

Tekeleza roboti katika jaribio la uelewa lililotangulia na ujaribu kwa rafiki. Je, inaweza kumdanganya? Je, unaweza kuifanya roboti yako “iamiike” zaidi?

## 🚀Changamoto

Chagua kazi katika jaribio la uelewa lililotangulia na ujaribu kuitekeleza. Ijaribu roboti kwa rafiki. Je, inaweza kumdanganya? Je, unaweza kuifanya roboti yako “iamiike” zaidi?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Mapitio na Kujisomea

Katika masomo machache yajayo utajifunza zaidi kuhusu uchanganuzi wa hisia. Fanya utafiti kuhusu mbinu hii ya kuvutia katika makala kama hizi za [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Kazi ya Ziada 

[Ifanye roboti ijibu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->