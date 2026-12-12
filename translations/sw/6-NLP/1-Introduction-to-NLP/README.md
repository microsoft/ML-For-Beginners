# Utangulizi wa uchakataji wa lugha asilia

Somo hili linahusu historia fupi na dhana muhimu za *uchakataji wa lugha asilia*, tawi dogo la *isimu ya kimahesabu*.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Utangulizi

NLP, kama inavyojulikana kwa kawaida, ni mojawapo ya maeneo yanayojulikana zaidi ambako ujifunzaji wa mashine umetumika na kutekelezwa katika programu za uzalishaji.

✅ Je, unaweza kufikiria programu unayotumia kila siku ambayo huenda ina NLP ndani yake? Vipi kuhusu programu zako za kuchakata maneno au programu za simu unazotumia mara kwa mara?

Utajifunza kuhusu:

- **Dhana ya lugha**. Jinsi lugha zilivyokua na maeneo makuu ya utafiti yalivyokuwa.
- **Ufafanuzi na dhana**. Pia utajifunza ufafanuzi na dhana kuhusu jinsi kompyuta zinavyochakata maandishi, ikiwemo uchanganuzi, sarufi, na utambuzi wa nomino na vitenzi. Kuna kazi kadhaa za usimbaji katika somo hili, na dhana kadhaa muhimu zinazoelezwa hapa utajifunza kuzisimba katika masomo yanayofuata.

## Isimu ya kimahesabu

Isimu ya kimahesabu ni eneo la utafiti na maendeleo lililodumu kwa miongo mingi, linalochunguza jinsi kompyuta zinavyoweza kufanya kazi na lugha, na hata kuzielewa, kuzitafsiri na kuwasiliana nazo. Uchakataji wa lugha asilia (NLP) ni fani inayohusiana inayolenga jinsi kompyuta zinavyoweza kuchakata lugha za “asilia”, au za binadamu.

### Mfano - imla kwenye simu

Ikiwa umewahi ku diktia simu yako badala ya kuandika, au kumuuliza swali msaidizi pepe, maneno yako yalibadilishwa kuwa maandishi kisha yakachakatwa au *kuchanganuliwa* kutokana na lugha uliyozungumza. Maneno muhimu yaliyotambuliwa yalichakatwa na kubadilishwa kuwa muundo ambao simu au msaidizi angeweza kuelewa na kuutumia kutenda.

![ufahamu](../../../../translated_images/sw/comprehension.619708fc5959b0f6.webp)
> Ufahamu halisi wa lugha ni mgumu! Picha na [Jen Looper](https://twitter.com/jenlooper)

### Teknolojia hii inawezeshwaje?

Hili linawezekana kwa sababu mtu aliandika programu ya kompyuta kufanya hivyo. Miongo kadhaa iliyopita, baadhi ya waandishi wa hadithi za kisayansi walitabiri kwamba watu wangezungumza zaidi na kompyuta zao, na kompyuta zingeelewa kikamilifu walichomaanisha kila mara. Kwa bahati mbaya, tatizo hilo lilikuwa gumu zaidi kuliko wengi walivyofikiri. Ingawa linaeleweka vizuri zaidi leo, bado kuna changamoto kubwa katika kufanikisha uchakataji “kamili” wa lugha asilia linapokuja suala la kuelewa maana ya sentensi. Tatizo hili huwa gumu hasa linapohusu kuelewa ucheshi au kutambua hisia kama vile kejeli katika sentensi.

Kwa wakati huu, huenda unakumbuka masomo ya shuleni ambapo mwalimu alifundisha sehemu za sarufi katika sentensi. Katika baadhi ya nchi, wanafunzi hufundishwa sarufi na isimu kama somo maalumu, lakini katika nchi nyingi mada hizi hujumuishwa katika kujifunza lugha: iwe lugha yako ya kwanza katika shule ya msingi (kujifunza kusoma na kuandika) na pengine lugha ya pili katika shule ya baada ya msingi, au shule ya upili. Usijali ikiwa wewe si mtaalamu wa kutofautisha nomino na vitenzi, au vielezi na vivumishi!

Ikiwa unapata ugumu kutofautisha kati ya *wakati uliopo wa kawaida* na *wakati uliopo wa tendo linaloendelea*, hauko peke yako. Hili ni jambo gumu kwa watu wengi, hata kwa wazungumzaji wa lugha hiyo ambao ni wazawa. Habari njema ni kwamba kompyuta ni hodari sana katika kutumia kanuni rasmi, na utajifunza kuandika msimbo unaoweza *kuchanganua* sentensi kama binadamu. Changamoto kubwa zaidi utakayochunguza baadaye ni kuelewa *maana*, na *hisia*, za sentensi.

## Mahitaji ya awali

Sharti kuu la awali kwa somo hili ni kuweza kusoma na kuelewa lugha iliyotumika katika somo hili. Hakuna matatizo ya hisabati au milinganyo ya kutatua. Ingawa mwandishi wa awali aliandika somo hili kwa Kiingereza, pia limetafsiriwa katika lugha nyingine, kwa hivyo huenda unasoma tafsiri. Kuna mifano inayotumia lugha mbalimbali (ili kulinganisha kanuni tofauti za sarufi za lugha mbalimbali). Mifano hii *haijatafsiriwa* lakini maandishi ya ufafanuzi yametafsiriwa, kwa hivyo maana inapaswa kuwa wazi.

Kwa kazi za usimbaji, utatumia Python na mifano imetumia Python 3.8.

Katika sehemu hii, utahitaji na kutumia:

- **Uelewa wa Python 3**.  Uelewa wa lugha ya programu ya Python 3. Somo hili linatumia ingizo, mizunguko, usomaji wa faili na safu.
- **Visual Studio Code + kiendelezi**. Tutatumia Visual Studio Code na kiendelezi chake cha Python. Unaweza pia kutumia IDE yoyote ya Python unayoipenda.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) ni maktaba rahisi ya kuchakata maandishi kwa Python. Fuata maagizo kwenye tovuti ya TextBlob ili kuisakinisha kwenye mfumo wako (sakinisha pia korpasi, kama inavyoonyeshwa hapa chini):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Kidokezo: Unaweza kuendesha Python moja kwa moja katika mazingira ya VS Code. Angalia [nyaraka](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) kwa maelezo zaidi.

## Kuzungumza na mashine

Historia ya juhudi za kufanya kompyuta zielewe lugha ya binadamu inaanzia miongo kadhaa iliyopita, na mmoja wa wanasayansi wa mwanzo kabisa aliyezingatia uchakataji wa lugha asilia alikuwa *Alan Turing*.

### “Jaribio la Turing”

Turing alipokuwa akitafiti kuhusu *akili bandia* katika miaka ya 1950, alifikiria kama jaribio la mazungumzo lingeweza kufanywa kati ya binadamu na kompyuta (kupitia mawasiliano ya maandishi) ambapo binadamu katika mazungumzo hakujua kama alikuwa akizungumza na binadamu mwingine au kompyuta.

Ikiwa, baada ya mazungumzo ya muda fulani, binadamu hangeweza kutambua kama majibu yalitoka kwa kompyuta au la, je, ingeweza kusemwa kuwa kompyuta ilikuwa *ikifikiri*?

### Msukumo - “mchezo wa kuiga”

Wazo hili lilitokana na mchezo wa karamu ulioitwa *Mchezo wa Kuiga* ambapo mhoji huwa peke yake chumbani na kupewa jukumu la kubaini ni yupi kati ya watu wawili (walio katika chumba kingine) ni mwanamume na ni mwanamke. Mhoji anaweza kutuma ujumbe na lazima ajaribu kufikiria maswali ambayo majibu yake ya maandishi yatafichua jinsia ya mtu asiyejulikana. Bila shaka, wachezaji walio katika chumba kingine hujaribu kumhadaa mhoji kwa kujibu maswali kwa njia inayoweza kumpotosha au kumchanganya, huku wakionekana kujibu kwa uaminifu.

### Kuunda Eliza

Katika miaka ya 1960, mwanasayansi wa MIT aliyeitwa *Joseph Weizenbaum* alitengeneza [*Eliza*](https://wikipedia.org/wiki/ELIZA), “mtaalamu wa tiba” wa kompyuta ambaye alikuwa akimuuliza binadamu maswali na kuonekana kana kwamba anaelewa majibu yake. Hata hivyo, ingawa Eliza ingeweza kuchanganua sentensi na kutambua miundo fulani ya kisarufi na maneno muhimu ili kutoa jibu linalofaa, haingeweza kusemwa kuwa *inaelewa* sentensi. Ikiwa Eliza ingepewa sentensi yenye muundo wa "**Mimi ni** <u>mwenye huzuni</u>” ingeweza kupanga upya na kubadilisha maneno katika sentensi ili kutoa jibu “Umekuwa na huzuni kwa muda gani **wewe umekuwa** <u>mwenye huzuni</u>". 

Hili lilifanya ionekane kwamba Eliza imeelewa kauli hiyo na ilikuwa ikiuliza swali la kufuatilia, ilhali kwa kweli ilikuwa ikibadilisha wakati wa kisarufi na kuongeza maneno. Ikiwa Eliza haingeweza kutambua neno muhimu ambalo ilikuwa na jibu lake, badala yake ingetoa jibu la nasibu ambalo lingeweza kufaa kwa kauli nyingi tofauti. Eliza ingeweza kudanganywa kwa urahisi; kwa mfano, mtumiaji akiandika "**Wewe ni** baiskeli <u>baiskeli</u>” ingeweza kujibu “Nimekuwa **Mimi nimekuwa** baiskeli <u>baiskeli</u>?” badala ya kutoa jibu lenye mantiki zaidi.

[![Kuzungumza na Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Bofya picha hapo juu ili kutazama video kuhusu programu asilia ya ELIZA

> Dokezo: Unaweza kusoma maelezo asilia ya [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) lililochapishwa mwaka 1966 ikiwa una akaunti ya ACM. Vinginevyo, soma kuhusu Eliza kwenye [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Zoezi - kusimba roboti rahisi ya mazungumzo

Roboti ya mazungumzo, kama Eliza, ni programu inayochochea mtumiaji kutoa ingizo na kuonekana kana kwamba inaelewa na kujibu kwa akili. Tofauti na Eliza, roboti yetu haitakuwa na kanuni nyingi zinazoifanya ionekane kuwa na mazungumzo ya kiakili. Badala yake, roboti yetu itakuwa na uwezo mmoja tu: kuendeleza mazungumzo kwa majibu ya nasibu yanayoweza kufaa katika karibu mazungumzo yoyote rahisi.

### Mpango

Hatua zako za kuunda roboti ya mazungumzo:

1. Chapisha maagizo yanayomwelekeza mtumiaji jinsi ya kuwasiliana na roboti
2. Anzisha kitanzi
   1. Pokea ingizo la mtumiaji
   2. Ikiwa mtumiaji ameomba kutoka, toka
   3. Chakata ingizo la mtumiaji na ubaini jibu (katika hali hii, jibu ni chaguo la nasibu kutoka kwenye orodha ya majibu ya jumla yanayowezekana)
   4. Chapisha jibu
3. rudia hatua ya 2

### Kuunda roboti

Sasa tuunde roboti. Tutaanza kwa kufafanua baadhi ya vifungu vya maneno.

1. Unda roboti hii mwenyewe kwa kutumia Python na majibu yafuatayo ya nasibu:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Huu hapa ni mfano wa matokeo wa kukuongoza (ingizo la mtumiaji liko kwenye mistari inayoanza na `>`):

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

    Suluhisho mojawapo linalowezekana la kazi hii ni [hapa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Changamoto

Chagua mojawapo ya vipengele vya “simama na ufikirie” vilivyo hapo juu, kisha ujaribu kukitekeleza kwa msimbo au uandike suluhisho kwenye karatasi kwa kutumia msimbo bandia.

Katika somo linalofuata, utajifunza mbinu nyingine kadhaa za kuchanganua lugha asilia na kutumia ujifunzaji wa mashine.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Mapitio na kujisomea

Tazama marejeleo yaliyo hapa chini kwa nyenzo zaidi za kusoma.

### Marejeleo

1. Schubert, Lenhart, “Computational Linguistics,” *The Stanford Encyclopedia of Philosophy* (Toleo la Spring 2020), Edward N. Zalta (mh.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University “About WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Kazi ya nyumbani 

[Tafuta roboti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->