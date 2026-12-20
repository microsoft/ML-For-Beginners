# Panimula sa pagproseso ng natural na wika

Saklaw ng araling ito ang maikling kasaysayan at mahahalagang konsepto ng *pagproseso ng natural na wika*, isang sublarangan ng *computational linguistics*.

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Panimula

Ang NLP, gaya ng karaniwang tawag dito, ay isa sa mga pinakakilalang larangan kung saan inilapat at ginamit ang machine learning sa mga software na ginagamit sa produksyon.

✅ May naiisip ka bang software na ginagamit mo araw-araw na malamang ay may naka-embed na NLP? Paano naman ang mga word processing program o mobile app na regular mong ginagamit?

Matututuhan mo ang tungkol sa:

- **Ang konsepto ng mga wika**. Kung paano umunlad ang mga wika at kung ano ang mga pangunahing larangan ng pag-aaral.
- **Mga kahulugan at konsepto**. Matututuhan mo rin ang mga kahulugan at konsepto tungkol sa kung paano nagpoproseso ng teksto ang mga computer, kabilang ang parsing, grammar, at pagtukoy sa mga pangngalan at pandiwa. May ilang gawaing pagko-code sa araling ito, at ipinapakilala rito ang ilang mahahalagang konsepto na matututuhan mong i-code sa mga susunod na aralin.

## Computational linguistics

Ang computational linguistics ay isang larangan ng pananaliksik at pagpapaunlad na umiral nang maraming dekada. Pinag-aaralan nito kung paano makagagawa, at maging makauunawa, makapagsasalin at makapagtalastasan gamit ang mga wika ang mga computer. Ang pagproseso ng natural na wika (NLP) ay isang kaugnay na larangan na nakatuon sa kung paano nagpoproseso ang mga computer ng mga “natural,” o pantao, na wika.

### Halimbawa - pagdidikta sa telepono

Kung nagdikta ka na sa telepono mo sa halip na mag-type, o nagtanong sa virtual assistant, ginawang teksto ang iyong pananalita at pagkatapos ay pinroseso o *sinuri sa pamamagitan ng parsing* mula sa wikang ginamit mo sa pagsasalita. Pagkatapos, pinroseso ang mga natukoy na keyword at ginawang format na mauunawaan at magagamit ng telepono o assistant.

![pag-unawa](../../../../translated_images/tl/comprehension.619708fc5959b0f6.webp)
> Mahirap ang tunay na pag-unawa sa wika! Larawan ni [Jen Looper](https://twitter.com/jenlooper)

### Paano nagiging posible ang teknolohiyang ito?

Posible ito dahil may sumulat ng programang pang-computer para gawin ito. Ilang dekada na ang nakalipas, hinulaan ng ilang manunulat ng science fiction na kadalasan ay makikipag-usap ang mga tao sa kanilang mga computer, at laging eksaktong mauunawaan ng mga computer ang ibig nilang sabihin. Sa kasamaang-palad, naging mas mahirap pala itong lutasin kaysa inakala ng marami. Bagama't mas nauunawaan na ito ngayon, may malalaking hamon pa rin sa pagkamit ng “perpektong” pagproseso ng natural na wika pagdating sa pag-unawa sa kahulugan ng isang pangungusap. Lalo itong mahirap kapag kailangang unawain ang katatawanan o tukuyin ang mga emosyong gaya ng panunuya sa isang pangungusap.

Maaaring naaalala mo sa puntong ito ang mga klase sa paaralan kung saan itinuro ng guro ang mga bahagi ng pananalita sa isang pangungusap. Sa ilang bansa, itinuturo sa mga mag-aaral ang grammar at lingguwistika bilang hiwalay na asignatura, ngunit sa marami pang iba, bahagi ang mga paksang ito ng pag-aaral ng wika: maaaring unang wika mo ito sa elementarya (pag-aaral bumasa at sumulat) at marahil ay pangalawang wika sa junior o senior high school. Huwag mag-alala kung hindi ka eksperto sa pagkakaiba ng mga pangngalan at pandiwa o pang-abay at pang-uri!

Kung nahihirapan kang unawain ang pagkakaiba ng *simple present* at *present progressive*, hindi ka nag-iisa. Mahirap ito para sa maraming tao, maging sa mga katutubong tagapagsalita ng isang wika. Ang magandang balita, mahusay ang mga computer sa pagpapatupad ng mga pormal na tuntunin, at matututuhan mong sumulat ng code na kayang *mag-parse* ng pangungusap gaya ng isang tao. Ang mas malaking hamong susuriin mo sa dakong huli ay ang pag-unawa sa *kahulugan*, at *damdamin*, ng isang pangungusap.

## Mga paunang kailangan

Ang pangunahing paunang kailangan para sa araling ito ay marunong kang bumasa at umunawa sa wikang ginamit dito. Walang mga suliranin o ekwasyong pangmatematika na kailangang lutasin. Bagama't isinulat ng orihinal na may-akda ang araling ito sa Ingles, isinalin din ito sa iba pang mga wika, kaya maaaring salin ang binabasa mo. May mga halimbawang gumagamit ng iba't ibang wika (upang paghambingin ang magkakaibang tuntunin sa grammar ng mga wika). Hindi *isinalin ang mga ito* , ngunit isinalin ang paliwanag, kaya dapat ay malinaw ang kahulugan.

Para sa mga gawaing pagko-code, gagamit ka ng Python at Python 3.8 ang ginagamit sa mga halimbawa.

Sa seksiyong ito, kakailanganin at gagamitin mo ang:

- **Pag-unawa sa Python 3**.  Pag-unawa sa programming language na Python 3. Ginagamit sa araling ito ang input, mga loop, pagbabasa ng file, at mga array.
- **Visual Studio Code + extension**. Gagamitin natin ang Visual Studio Code at ang Python extension nito. Maaari ka ring gumamit ng Python IDE na gusto mo.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) ay isang pinasimpleng library para sa pagproseso ng teksto sa Python. Sundin ang mga tagubilin sa site ng TextBlob para i-install ito sa iyong system (at i-install din ang corpora, gaya ng ipinapakita sa ibaba):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: Maaari kang direktang magpatakbo ng Python sa mga kapaligiran ng VS Code. Tingnan ang [dokumentasyon](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) para sa higit pang impormasyon.

## Pakikipag-usap sa mga makina

Ilang dekada na ang pagtatangkang turuan ang mga computer na umunawa ng wika ng tao, at isa sa mga unang siyentistang nag-isip tungkol sa pagproseso ng natural na wika ay si *Alan Turing*.

### Ang “Turing test”

Noong nagsasaliksik si Turing tungkol sa *artificial intelligence* noong dekada 1950, pinag-isipan niya kung maaaring sumailalim sa isang pagsusulit sa pakikipag-usap ang isang tao at isang computer (sa pamamagitan ng palitan ng mga nakasulat na mensahe) kung saan hindi tiyak ang taong nakikipag-usap kung tao o computer ang kausap niya.

Kung hindi matukoy ng tao, matapos ang isang takdang tagal ng pag-uusap, kung mula sa computer ang mga sagot o hindi, masasabi bang *nag-iisip*?

### Ang pinagmulan - “the imitation game”

Nagmula ang ideyang ito sa isang larong pampartihan na tinatawag na *The Imitation Game* kung saan mag-isa sa isang silid ang tagapagtanong at kailangang tukuyin kung alin sa dalawang tao (na nasa ibang silid) ang lalaki at babae. Maaaring magpadala ng mga tala ang tagapagtanong at kailangan niyang mag-isip ng mga tanong na maglalantad sa kasarian ng taong sinusuri batay sa mga nakasulat na sagot. Siyempre, sinusubukan ng mga manlalaro sa kabilang silid na linlangin ang tagapagtanong sa pamamagitan ng pagsagot sa paraang magliligaw o guguló sa kanya, habang nagpapanggap ding tapat na sumasagot.

### Pagbuo kay Eliza

Noong dekada 1960, isang siyentista sa MIT na nagngangalang *Joseph Weizenbaum* ang bumuo kay [*Eliza*](https://wikipedia.org/wiki/ELIZA), isang “therapist” na computer na nagtatanong sa tao at nagbibigay ng impresyong nauunawaan nito ang mga sagot. Gayunman, bagama't nakapagpa-parse si Eliza ng pangungusap at nakakakilala ng ilang estruktura ng grammar at keyword upang makapagbigay ng makatwirang sagot, hindi masasabing *nauunawaan nito* ang pangungusap. Kung bibigyan si Eliza ng pangungusap na sumusunod sa format na "**Ako ay** <u>malungkot</u>,” maaari nitong baguhin ang ayos at palitan ang mga salita sa pangungusap upang mabuo ang sagot na “Gaano katagal ka nang **naging** <u>malungkot</u>". 

Nagbigay ito ng impresyong naunawaan ni Eliza ang pahayag at nagtanong ito ng karugtong, samantalang sa realidad, binago lamang nito ang panahunan at nagdagdag ng ilang salita. Kung hindi matukoy ni Eliza ang keyword na may nakahanda itong sagot, sa halip ay magbibigay ito ng random na sagot na maaaring umangkop sa maraming iba't ibang pahayag. Madali itong malinlang; halimbawa, kung isulat ng isang user ang "**Ikaw ay** isang <u>bisikleta</u>,” maaari itong sumagot ng “Gaano katagal na akong **naging** isang <u>bisikleta</u>?” sa halip na magbigay ng mas makatwirang sagot.

[![Pakikipag-usap kay Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 I-click ang larawan sa itaas para manood ng video tungkol sa orihinal na ELIZA program

> Paalala: Mababasa mo ang orihinal na paglalarawan tungkol kay [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) na inilathala noong 1966 kung mayroon kang ACM account. Bilang alternatibo, magbasa tungkol kay Eliza sa [Wikipedia](https://wikipedia.org/wiki/ELIZA)

## Ehersisyo - pag-code ng isang payak na bot na nakikipag-usap

Ang bot na nakikipag-usap, gaya ni Eliza, ay isang programang humihingi ng input mula sa user at tila nakauunawa at matalinong sumasagot. Di-gaya ni Eliza, hindi magkakaroon ang bot natin ng maraming tuntuning magbibigay rito ng impresyong nakikipag-usap ito nang matalino. Sa halip, iisa lamang ang kakayahan ng bot natin: ipagpatuloy ang usapan gamit ang mga random na sagot na maaaring gumana sa halos anumang payak na pag-uusap.

### Ang plano

Ang mga hakbang sa pagbuo ng bot na nakikipag-usap:

1. Magpakita ng mga tagubilin kung paano makikipag-ugnayan ang user sa bot
2. Magsimula ng loop
   1. Tanggapin ang input ng user
   2. Kung hiniling ng user na lumabas, lumabas
   3. Iproseso ang input ng user at tukuyin ang sagot (sa kasong ito, random na pipiliin ang sagot mula sa listahan ng mga posibleng pangkalahatang sagot)
   4. Ipakita ang sagot
3. bumalik sa hakbang 2

### Pagbuo ng bot

Gumawa na tayo ng bot. Magsisimula tayo sa pagtukoy ng ilang parirala.

1. Ikaw mismo ang gumawa ng bot na ito sa Python gamit ang mga sumusunod na random na sagot:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Narito ang ilang halimbawang output na gagabay sa iyo (nasa mga linyang nagsisimula sa ang input ng user `>`):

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

    Isang posibleng solusyon sa gawain ay [narito](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Hamon

Pumili ng isa sa mga bahaging “huminto at pag-isipan” sa itaas at subukang ipatupad ito sa code o isulat ang solusyon sa papel gamit ang pseudocode.

Sa susunod na aralin, matututuhan mo ang ilan pang paraan ng pag-parse ng natural na wika at machine learning.

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Pagbabalik-aral at Sariling Pag-aaral

Tingnan ang mga sanggunian sa ibaba bilang karagdagang babasahin.

### Mga Sanggunian

1. Schubert, Lenhart, “Computational Linguistics,” *The Stanford Encyclopedia of Philosophy* (Edisyon ng Spring 2020), Edward N. Zalta (patn.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University “About WordNet.” [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Takdang-Aralin 

[Maghanap ng bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->