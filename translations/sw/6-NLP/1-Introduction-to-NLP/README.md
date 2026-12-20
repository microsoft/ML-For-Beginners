# Utangulizi wa uchakataji wa lugha asilia

Somo hili linahusu historia fupi na dhana muhimu za *uchakataji wa lugha asilia*, taaluma ndogo ya *isimu ya kompyuta*.

## [Jaribio kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Utangulizi

NLP, kama inavyojulikana kwa kawaida, ni mojawapo ya maeneo yanayojulikana zaidi ambamo ujifunzaji wa mashine umetumika na kuingizwa katika programu za uzalishaji.

✅ Je, unaweza kufikiria programu unayotumia kila siku ambayo huenda ina NLP ndani yake? Vipi kuhusu programu zako za kuchakata maneno au programu za simu unazotumia mara kwa mara?

Utajifunza kuhusu:

- **Wazo la lugha**. Jinsi lugha zilivyokua na maeneo makuu ya utafiti yamekuwa yapi.
- **Ufafanuzi na dhana**. Pia utajifunza ufafanuzi na dhana kuhusu jinsi kompyuta zinavyochakata matini, ikijumuisha uchanganuzi, sarufi, na utambuzi wa nomino na vitenzi. Kuna baadhi ya kazi za kuandika msimbo katika somo hili, na dhana kadhaa muhimu zinaanzishwa ambazo utajifunza kuandikia msimbo katika masomo yanayofuata.

## Isimu ya kompyuta

Isimu ya kompyuta ni eneo la utafiti na maendeleo lililodumu kwa miongo mingi, linalochunguza jinsi kompyuta zinavyoweza kufanya kazi na lugha, na hata kuzielewa, kuzitafsiri na kuwasiliana nazo. Uchakataji wa lugha asilia (NLP) ni fani inayohusiana inayolenga jinsi kompyuta zinavyoweza kuchakata lugha za “kiasilia”, au za binadamu.

### Mfano - imla ya simu

Ikiwa umewahi ku dikte kwa simu yako badala ya kuandika, au kumuuliza swali msaidizi pepe, matamshi yako yalibadilishwa kuwa maandishi kisha yakachakatwa au *kuchanganuliwa* kutokana na lugha uliyozungumza. Kisha maneno muhimu yaliyotambuliwa yalichakatwa na kubadilishwa kuwa muundo ambao simu au msaidizi angeweza kuelewa na kuutekeleza.

![ufahamu](../../../../translated_images/sw/comprehension.619708fc5959b0f6.webp)
> Ufahamu halisi wa lugha ni mgumu! Picha na [Jen Looper](https://twitter.com/jenlooper)

### Teknolojia hii inawezekanaje?

Hili linawezekana kwa sababu mtu fulani aliandika programu ya kompyuta ya kufanya hivyo. Miongo michache iliyopita, baadhi ya waandishi wa hadithi za sayansi za kubuni walitabiri kwamba watu wangezungumza zaidi na kompyuta zao, na kwamba kompyuta zingeelewa kila mara hasa walichomaanisha. Kwa bahati mbaya, ilibainika kuwa hili lilikuwa tatizo gumu zaidi kuliko wengi walivyofikiri, na ingawa leo linaeleweka vizuri zaidi, kuna changamoto kubwa katika kufanikisha uchakataji “kamili” wa lugha asilia linapokuja suala la kuelewa maana ya sentensi. Tatizo hili huwa gumu hasa linapokuja suala la kuelewa ucheshi au kutambua hisia kama vile kejeli katika sentensi.

Huenda sasa unakumbuka masomo ya shuleni ambapo mwalimu alifundisha sehemu za sarufi katika sentensi. Katika baadhi ya nchi, wanafunzi hufundishwa sarufi na isimu kama somo maalumu, lakini katika nchi nyingi mada hizi hufundishwa kama sehemu ya kujifunza lugha: lugha yako ya kwanza katika shule ya msingi (kujifunza kusoma na kuandika) na huenda lugha ya pili katika elimu ya baada ya msingi, au shule ya sekondari. Usijali ikiwa wewe si mtaalamu wa kutofautisha nomino na vitenzi au vielezi na vivumishi!

Ikiwa unapata shida kuelewa tofauti kati ya *wakati uliopo wa kawaida* na *wakati uliopo wa kuendelea*, hauko peke yako. Hili ni jambo gumu kwa watu wengi, hata wazungumzaji wazawa wa lugha. Habari njema ni kwamba kompyuta ni hodari sana katika kutumia kanuni rasmi, na utajifunza kuandika msimbo unaoweza *kuchanganua* sentensi kama binadamu. Changamoto kubwa zaidi utakayochunguza baadaye ni kuelewa *maana*, na *hisia*, za sentensi.

## Masharti ya awali

Kwa somo hili, sharti kuu la awali ni kuweza kusoma na kuelewa lugha iliyotumika katika somo hili. Hakuna matatizo ya hesabu au milinganyo ya kutatua. Ingawa mwandishi wa awali aliandika somo hili kwa Kiingereza, limetafsiriwa pia katika lugha nyingine, kwa hiyo huenda unasoma tafsiri. Kuna mifano inayotumia lugha mbalimbali (ili kulinganisha kanuni tofauti za sarufi za lugha mbalimbali). Mifano hiyo *haijatafsiriwa* lakini maandishi ya ufafanuzi yametafsiriwa, kwa hiyo maana inapaswa kuwa wazi.

Kwa kazi za kuandika msimbo, utatumia Python na mifano inatumia Python 3.8.

Katika sehemu hii, utahitaji na kutumia:

- **Uelewa wa Python 3**.  Uelewa wa lugha ya programu ya Python 3; somo hili linatumia ingizo, mizunguko, usomaji wa faili na safu.
- **Visual Studio Code + kiendelezi**. Tutatumia Visual Studio Code na kiendelezi chake cha Python. Unaweza pia kutumia IDE ya Python unayochagua.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) ni maktaba rahisi ya kuchakata matini kwa Python. Fuata maagizo kwenye tovuti ya TextBlob ili kuisakinisha kwenye mfumo wako (sakinisha pia korpasi, kama inavyoonyeshwa hapa chini):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Kidokezo: Unaweza kuendesha Python moja kwa moja katika mazingira ya VS Code. Angalia [nyaraka](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) kwa maelezo zaidi.

## Kuzungumza na mashine

Historia ya jitihada za kufanya kompyuta zielewe lugha ya binadamu inaanzia miongo mingi iliyopita, na mmoja wa wanasayansi wa kwanza kufikiria kuhusu uchakataji wa lugha asilia alikuwa *Alan Turing*.

### “Jaribio la Turing”

Turing alipokuwa akifanya utafiti kuhusu *akili bandia* katika miaka ya 1950, alifikiria kama jaribio la mazungumzo lingeweza kufanywa kwa binadamu na kompyuta (kupitia mawasiliano ya maandishi) ambapo binadamu katika mazungumzo hakujua kama alikuwa akiwasiliana na binadamu mwingine au kompyuta.

Ikiwa, baada ya mazungumzo ya muda fulani, binadamu hangeweza kutambua kama majibu yalitoka kwa kompyuta au la, je, ingesemekana kwamba kompyuta ilikuwa *ikifikiri*?

### Msukumo - “mchezo wa kuigiza”

Wazo hili lilitokana na mchezo wa sherehe ulioitwa *Mchezo wa Kuigiza* ambapo mhoji yuko peke yake chumbani na ana jukumu la kubaini ni yupi kati ya watu wawili (katika chumba kingine) ni mwanamume na ni mwanamke, mtawalia. Mhoji anaweza kutuma ujumbe na lazima ajaribu kufikiria maswali ambayo majibu yake ya maandishi yatafichua jinsia ya mtu asiyejulikana. Bila shaka, wachezaji walio katika chumba kingine hujaribu kumdanganya mhoji kwa kujibu maswali kwa njia ya kumpotosha au kumchanganya, huku pia wakionekana kujibu kwa uaminifu.

### Kuunda Eliza

Katika miaka ya 1960, mwanasayansi wa MIT aliyeitwa *Joseph Weizenbaum* alitengeneza [*Eliza*](https://wikipedia.org/wiki/ELIZA), “mtaalamu wa tiba” wa kompyuta ambaye alikuwa akimuuliza binadamu maswali na kuonekana kuelewa majibu yake. Hata hivyo, ingawa Eliza ingeweza kuchanganua sentensi na kutambua miundo fulani ya kisarufi na maneno muhimu ili kutoa jibu linalofaa, haingeweza kusemekana kuwa *inaelewa* sentensi. Eliza ikiwasilishwa sentensi yenye muundo wa "**Mimi ni** <u>mwenye huzuni</u>” huenda ingepanga upya na kubadilisha maneno katika sentensi ili kuunda jibu “Umekuwa kwa muda gani **ukiwa** <u>na huzuni”.</u>". 

Hili lilitoa taswira kwamba Eliza ilielewa kauli hiyo na ilikuwa ikiuliza swali la kufuatilia, ilhali kwa kweli ilikuwa ikibadilisha wakati wa kitenzi na kuongeza baadhi ya maneno. Ikiwa Eliza haikuweza kutambua neno muhimu ambalo ilikuwa na jibu lake, badala yake ingetoa jibu la nasibu ambalo lingeweza kufaa kwa kauli nyingi tofauti. Eliza ingeweza kudanganywa kwa urahisi; kwa mfano, mtumiaji akiandika "**Wewe ni** a <u>baiskeli</u>” huenda ingejibu “Nimekuwa kwa muda gani **mimi** a <u>baiskeli</u>?”, badala ya jibu lenye mantiki zaidi.

[![Kuzungumza na Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Bofya picha hapo juu ili kutazama video kuhusu programu ya awali ya ELIZA

> Kumbuka: Unaweza kusoma maelezo ya awali ya [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) yaliyochapishwa mwaka wa 1966 ikiwa una akaunti ya ACM. Vinginevyo, soma kuhusu Eliza kwenye [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Zoezi - kuandika msimbo wa roboti rahisi ya mazungumzo

Roboti ya mazungumzo, kama Eliza, ni programu inayopokea ingizo kutoka kwa mtumiaji na kuonekana kuelewa na kujibu kwa akili. Tofauti na Eliza, roboti yetu haitakuwa na kanuni nyingi zinazoifanya ionekane kuwa na mazungumzo yenye akili. Badala yake, roboti yetu itakuwa na uwezo mmoja tu: kuendeleza mazungumzo kwa kutumia majibu ya nasibu ambayo yanaweza kufaa katika karibu mazungumzo yoyote mepesi.

### Mpango

Hatua za kuunda roboti ya mazungumzo:

1. Chapisha maagizo yanayomwelekeza mtumiaji jinsi ya kuwasiliana na roboti
2. Anzisha kitanzi
   1. Pokea ingizo la mtumiaji
   2. Ikiwa mtumiaji ameomba kutoka, basi toka
   3. Chakata ingizo la mtumiaji na uamue jibu (katika hali hii, jibu ni chaguo la nasibu kutoka kwenye orodha ya majibu ya jumla yanayowezekana)
   4. Chapisha jibu
3. rudia hatua ya 2

### Kuunda roboti

Sasa tuunde roboti. Tutaanza kwa kufafanua baadhi ya misemo.

1. Unda roboti hii mwenyewe kwa Python ukitumia majibu haya ya nasibu:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Huu hapa ni mfano wa matokeo ya kukusaidia (ingizo la mtumiaji liko kwenye mistari inayoanza na `>`):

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

    Suluhisho moja linalowezekana la kazi hii ni [hapa](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Changamoto

Chagua mojawapo ya vipengele vya “simama na ufikirie” vilivyo hapo juu, kisha ujaribu kukitekeleza kwa msimbo au uandike suluhisho kwenye karatasi ukitumia msimbo bandia.

Katika somo linalofuata, utajifunza kuhusu mbinu nyingine kadhaa za kuchanganua lugha asilia na ujifunzaji wa mashine.

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Mapitio na kujisomea

Tazama marejeleo yaliyo hapa chini kwa ajili ya kusoma zaidi.

### Marejeleo

1. Schubert, Lenhart, “Isimu ya Kompyuta,” *The Stanford Encyclopedia of Philosophy* (Toleo la Majira ya Masika 2020), Edward N. Zalta (mhariri), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Chuo Kikuu cha Princeton, “Kuhusu WordNet.” [WordNet](https://wordnet.princeton.edu/). Chuo Kikuu cha Princeton. 2010. 

## Kazi ya nyumbani 

[Tafuta roboti](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->