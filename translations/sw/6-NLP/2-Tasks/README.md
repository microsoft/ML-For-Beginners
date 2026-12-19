# Kazi na mbinu za kawaida za uchakataji wa lugha asilia

Kwa kazi nyingi za *uchakataji wa lugha asilia* maandishi yatakayochakatwa lazima yagawanywe, yakaguliwe, na matokeo yahifadhiwe au yalinganishwe na sheria na seti za data. Kazi hizi humwezesha mpangaji programu kubaini _maana_ au _nia_ au tu _marudio_ ya istilahi na maneno katika maandishi.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Tugundue mbinu za kawaida zinazotumiwa kuchakata maandishi. Zinapotumiwa pamoja na ujifunzaji wa mashine, mbinu hizi hukusaidia kuchanganua kiasi kikubwa cha maandishi kwa ufanisi. Hata hivyo, kabla ya kutumia ML katika kazi hizi, tuelewe matatizo yanayokabiliwa na mtaalamu wa NLP.

## Kazi za kawaida katika NLP

Kuna njia mbalimbali za kuchanganua maandishi unayofanyia kazi. Kuna kazi unazoweza kutekeleza, na kupitia kazi hizo unaweza kuelewa maandishi na kufikia hitimisho. Kwa kawaida, kazi hizi hutekelezwa kwa mpangilio.

### Uwekaji alama za tokeni

Huenda jambo la kwanza linalopaswa kufanywa na algoriti nyingi za NLP ni kugawa maandishi katika tokeni, au maneno. Ingawa hili linaonekana rahisi, kuzingatia alama za uakifishaji na vitenganishi vya maneno na sentensi katika lugha tofauti kunaweza kulifanya kuwa gumu. Huenda ukahitaji kutumia mbinu mbalimbali kubaini mipaka.

![uwekaji alama za tokeni](../../../../translated_images/sw/tokenization.1641a160c66cd2d9.webp)
> Kuweka alama za tokeni katika sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

### Vipachiko vya maneno

[Vipachiko vya maneno](https://wikipedia.org/wiki/Word_embedding) ni njia ya kubadilisha data ya maandishi kuwa nambari. Vipachiko hufanywa kwa namna ambayo maneno yenye maana zinazofanana au yanayotumiwa pamoja hujikusanya pamoja.

![vipachiko vya maneno](../../../../translated_images/sw/embedding.2cf8953c4b3101d1.webp)
> “Ninaheshimu sana mishipa yako ya fahamu; ni marafiki zangu wa zamani.” — Vipachiko vya maneno kwa sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

✅ Jaribu [zana hii ya kuvutia](https://projector.tensorflow.org/) ili kufanya majaribio ya vipachiko vya maneno. Kubofya neno moja huonyesha makundi ya maneno yanayofanana: 'toy' hujumuika na 'disney', 'lego', 'playstation' na 'console'.

### Uchanganuzi na uwekaji lebo za aina za maneno

Kila neno lililowekewa tokeni linaweza kuwekewa lebo ya aina ya neno—nomino, kitenzi au kivumishi. Sentensi `the quick red fox jumped over the lazy brown dog` inaweza kuwekewa lebo za POS kama ifuatavyo: fox = nomino, jumped = kitenzi.

![uchanganuzi](../../../../translated_images/sw/parse.d0c5bbe1106eae8f.webp)

> Kuchanganua sentensi kutoka **Pride and Prejudice**. Mchoro wa taarifa wa [Jen Looper](https://twitter.com/jenlooper)

Uchanganuzi ni kutambua maneno yanayohusiana katika sentensi—kwa mfano, `the quick red fox jumped` ni mfuatano wa kivumishi-nomino-kitenzi ulio tofauti na `lazy brown dog` mfuatano.  

### Marudio ya maneno na vifungu vya maneno

Utaratibu unaofaa wa kuchanganua maandishi mengi ni kuunda kamusi ya kila neno au kifungu cha maneno kinachokuvutia, pamoja na idadi ya mara kinapoonekana. Kifungu cha maneno `the quick red fox jumped over the lazy brown dog` kina marudio ya neno 2 kwa neno the.

Hebu tuangalie mfano wa maandishi ambamo tunahesabu marudio ya maneno. Shairi la Rudyard Kipling, The Winners, lina ubeti ufuatao:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Kwa kuwa marudio ya vifungu vya maneno yanaweza kutofautisha au kutotofautisha herufi kubwa na ndogo, kulingana na hitaji, kifungu cha maneno `a friend` kina marudio 2 na `the` kina marudio 6, na `travels` kina marudio 2.

### N-gramu

Maandishi yanaweza kugawanywa katika mfuatano wa maneno wenye urefu uliowekwa: neno moja (unigramu), maneno mawili (bigramu), maneno matatu (trigramu) au idadi yoyote ya maneno (n-gramu).

Kwa mfano, `the quick red fox jumped over the lazy brown dog` kupata alama ya n-gramu ya 2 huunda n-gramu zifuatazo:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

Huenda ikawa rahisi zaidi kuiona kama kisanduku kinachoteleza juu ya sentensi. Hivi ndivyo ilivyo kwa n-gramu za maneno 3; n-gramu imeandikwa kwa herufi nzito katika kila sentensi:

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

### Utoaji wa vifungu nomino

Katika sentensi nyingi, kuna nomino ambayo ni kiima au yambwa ya sentensi. Katika Kiingereza, mara nyingi hutambulika kwa kuwa na 'a', 'an' au 'the' mbele yake. Kutambua kiima au yambwa ya sentensi kwa 'kutoa kifungu nomino' ni kazi ya kawaida katika NLP wakati wa kujaribu kuelewa maana ya sentensi.

✅ Katika sentensi “I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.”, unaweza kutambua vifungu nomino?

Katika sentensi `the quick red fox jumped over the lazy brown dog` kuna vifungu nomino 2: **quick red fox** na **lazy brown dog**.

### Uchanganuzi wa hisia

Sentensi au maandishi yanaweza kuchanganuliwa ili kubaini hisia, yaani jinsi yalivyo *chanya* au *hasi* . Hisia hupimwa kwa *uielekeo* na *ubinafsi/kutokuwa na ubinafsi*. Uielekeo hupimwa kutoka -1.0 hadi 1.0 (hasi hadi chanya) na 0.0 hadi 1.0 (kutokuwa na ubinafsi kabisa hadi kuwa na ubinafsi kabisa).

✅ Baadaye utajifunza kuwa kuna njia mbalimbali za kubaini hisia kwa kutumia ujifunzaji wa mashine, lakini njia moja ni kuwa na orodha ya maneno na vifungu vya maneno ambavyo mtaalamu amevipanga kuwa chanya au hasi, kisha kutumia modeli hiyo kuchanganua maandishi na kukokotoa alama ya uielekeo. Unaona jinsi ambavyo njia hii inaweza kufanya kazi katika hali fulani na kutofanya vizuri sana katika hali nyingine?

Zana za NLP hujifunza ruwaza kutoka kwenye maandishi yaliyotumiwa kuziunda, kwa hiyo zinaweza kufanya kazi kwa namna tofauti katika lugha, lahaja na miktadha ya kitamaduni mbalimbali. Alama ya hisia inaweza kukosa kutambua kejeli, nahau, ukanushi au mazungumzo yanayozunguka. Ichukulie alama hiyo kama kidokezo cha kuchunguza, si hukumu kuhusu mtu.

### Ukanushi wa kisarufi

Ukanushi wa kisarufi hukuwezesha kuchukua neno na kupata umoja au wingi wake.

### Ulematishaji

A *lema* ni mzizi au neno kuu la kundi la maneno, kwa mfano *flew*, *flies*, *flying* yana lema ya kitenzi *fly*.

Pia kuna hifadhidata muhimu zinazopatikana kwa mtafiti wa NLP, hasa:

### WordNet

[WordNet](https://wordnet.princeton.edu/) ni hifadhidata ya maneno, visawe, vinyume na maelezo mengine mengi kuhusu kila neno katika lugha nyingi tofauti. Ni muhimu sana unapojaribu kuunda tafsiri, vikagua tahajia au zana za lugha za aina yoyote.

## Maktaba za NLP

Kwa bahati nzuri, huhitaji kuunda mbinu hizi zote mwenyewe, kwa kuwa kuna maktaba bora za Python zinazorahisisha sana kazi hii kwa watengenezaji ambao hawajabobea katika uchakataji wa lugha asilia au ujifunzaji wa mashine. Masomo yanayofuata yana mifano zaidi ya maktaba hizi, lakini hapa utajifunza mifano muhimu itakayokusaidia katika kazi inayofuata.

### Zoezi — kutumia `TextBlob` maktaba ya

Tutumie maktaba inayoitwa TextBlob kwa kuwa ina API muhimu za kushughulikia aina hizi za kazi. TextBlob “inasimama juu ya mabega ya majitu ya [NLTK](https://nltk.org) na [pattern](https://github.com/clips/pattern), na hufanya kazi vizuri na vyote viwili.” Ina kiasi kikubwa cha ML kilichojumuishwa kwenye API yake.

> Kumbuka: Mwongozo muhimu wa [Mwanzo wa Haraka](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) unapatikana kwa TextBlob na unapendekezwa kwa watengenezaji wa Python wenye uzoefu 

Unapojaribu kutambua *vifungu nomino*, TextBlob ina chaguo kadhaa za vichimbaji vya kutafuta vifungu nomino. 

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

    > Ni nini kinaendelea hapa? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) ni “Kichimbaji cha vifungu nomino kinachotumia uchanganuzi wa vipashio vilivyofunzwa kwa kutumia korpasi ya mafunzo ya ConLL-2000.” ConLL-2000 inarejelea Mkutano wa 2000 wa Ujifunzaji wa Lugha Asilia kwa Kompyuta. Kila mwaka mkutano huo uliandaa warsha ya kushughulikia tatizo gumu la NLP; mwaka 2000, tatizo lilikuwa kugawa nomino katika vipashio. Modeli ilifunzwa kwa kutumia Wall Street Journal, na “sehemu ya 15–18 kama data ya mafunzo (tokeni 211727) na sehemu ya 20 kama data ya majaribio (tokeni 47377)”. Unaweza kusoma [makala ya kazi ya pamoja](https://aclanthology.org/W00-0726/) na [matokeo](https://ifarm.nl/erikt/research/np-chunking.html).

### Changamoto — kuboresha roboti yako kwa kutumia NLP

Katika somo lililopita uliunda roboti rahisi sana ya maswali na majibu. Sasa, utaifanya Marvin awe mwenye huruma zaidi kwa kuchanganua hisia katika maingizo yako na kuchapisha jibu linalolingana na hisia hizo. Pia utahitaji kutambua `noun_phrase` na kuuliza kuihusu.

Hatua za kuunda roboti bora ya mazungumzo:

1. Chapisha maelekezo yanayomwelekeza mtumiaji jinsi ya kuwasiliana na roboti
2. Anza kitanzi 
   1. Pokea ingizo la mtumiaji
   2. Ikiwa mtumiaji ameomba kutoka, basi toka
   3. Changanua ingizo la mtumiaji na ubaini jibu linalofaa kulingana na hisia
   4. Ikiwa kifungu nomino kimegunduliwa katika hisia, kiweke katika wingi na uombe maelezo zaidi kuhusu mada hiyo
   5. Chapisha jibu
3. rudia kutoka hatua ya 2

Hiki hapa kipande cha msimbo cha kubaini hisia kwa kutumia TextBlob. Kumbuka kuwa kuna viwango vinne tu vya *ngazi* za majibu ya hisia (unaweza kuongeza vingine ukipenda):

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

Huu hapa ni mfano wa matokeo wa kukusaidia (ingizo la mtumiaji liko kwenye mistari inayoanza na >):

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

✅ Jaribio la Maarifa

1. Je, unafikiri majibu ya huruma yangemfanya mtu aamini kimakosa kuwa roboti hiyo imemwelewa kweli?
2. Je, kutambua kifungu nomino kunafanya roboti ionekane 'ya kuaminika' zaidi?
3. Kwa nini kutoa 'kifungu nomino' kutoka kwenye sentensi kunaweza kuwa jambo muhimu?

---

Tekeleza roboti katika jaribio la maarifa lililotangulia na uijaribu kwa rafiki. Je, inaweza kumdanganya? Je, unaweza kuifanya roboti yako ionekane 'ya kuaminika' zaidi?

## 🚀Changamoto

Chagua kazi kutoka kwenye jaribio la maarifa lililotangulia na ujaribu kuitekeleza. Ijaribu roboti kwa rafiki. Je, inaweza kumdanganya? Je, unaweza kuifanya roboti yako ionekane 'ya kuaminika' zaidi?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Mapitio na Kujisomea

Katika masomo machache yajayo utajifunza zaidi kuhusu uchanganuzi wa hisia. Chunguza mbinu hii ya kuvutia katika makala kama hizi za [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Kazi ya nyumbani 

[Fanya roboti ijibu](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->