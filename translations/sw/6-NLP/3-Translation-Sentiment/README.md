# Tafsiri na uchanganuzi wa hisia kwa kutumia ML

Katika masomo yaliyotangulia ulijifunza jinsi ya kuunda roboti msingi ukitumia `TextBlob`, maktaba inayotumia ML chinichini kutekeleza kazi za msingi za NLP kama vile kutoa virai vya nomino. Changamoto nyingine muhimu katika isimu ya kikompyuta ni _tafsiri_ sahihi ya sentensi kutoka lugha moja inayozungumzwa au kuandikwa hadi nyingine.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Tafsiri ni tatizo gumu sana, na linazidishwa na ukweli kwamba kuna maelfu ya lugha na kila moja inaweza kuwa na kanuni tofauti sana za sarufi. Mbinu moja ni kubadilisha kanuni rasmi za sarufi za lugha moja, kama Kiingereza, kuwa muundo usiotegemea lugha, kisha kuitafsiri kwa kuibadilisha kuwa lugha nyingine. Mbinu hii inamaanisha kuwa utachukua hatua zifuatazo:

1. **Utambuzi**. Tambua au weka lebo kwa maneno katika lugha chanzi kama nomino, vitenzi, n.k.
2. **Unda tafsiri**. Toa tafsiri ya moja kwa moja ya kila neno katika muundo wa lugha lengwa.

### Mfano wa sentensi, kutoka Kiingereza hadi Kiayalandi

Katika 'Kiingereza', sentensi _Ninahisi furaha_ ina maneno matatu kwa mpangilio huu:

- **kiima** (Mimi)
- **kitenzi** (nahisi)
- **kivumishi** (furaha)

Hata hivyo, katika lugha ya 'Kiayalandi', sentensi hiyo hiyo ina muundo tofauti sana wa kisarufi—hisia kama "*furaha*" au "*huzuni*" huelezwa kuwa ziko *juu ya* wewe.

Kirai cha Kiingereza `I feel happy` kwa Kiayalandi ni `Tá athas orm`. Tafsiri ya *moja kwa moja* ingekuwa `Happy is upon me`.

Mzungumzaji wa Kiayalandi anayetafsiri kwenda Kiingereza angesema `I feel happy`, si `Happy is upon me`, kwa sababu anaelewa maana ya sentensi, hata kama maneno na muundo wa sentensi ni tofauti.

Mpangilio rasmi wa sentensi katika Kiayalandi ni:

- **kitenzi** (Tá au ni)
- **kivumishi** (áthas, au furaha)
- **kiima** (orm, au juu yangu)

## Tafsiri

Programu rahisi ya kutafsiri inaweza kutafsiri maneno pekee, na kupuuza muundo wa sentensi.

✅ Ikiwa umejifunza lugha ya pili (au ya tatu au zaidi) ukiwa mtu mzima, huenda ulianza kwa kufikiri katika lugha yako ya asili, ukitafsiri wazo neno kwa neno akilini mwako hadi lugha ya pili, kisha ukitamka tafsiri yako. Hivi ndivyo programu rahisi za kompyuta za kutafsiri zinavyofanya. Ni muhimu kuvuka hatua hii ili kupata ufasaha!

Tafsiri rahisi husababisha tafsiri mbaya (na wakati mwingine za kuchekesha) : `I feel happy` hutafsiriwa moja kwa moja kuwa `Mise bhraitheann athas` kwa Kiayalandi. Hiyo inamaanisha (moja kwa moja) `me feel happy` na si sentensi sahihi ya Kiayalandi. Ingawa Kiingereza na Kiayalandi ni lugha zinazozungumzwa kwenye visiwa viwili vilivyo jirani sana, ni lugha tofauti sana zenye miundo tofauti ya sarufi.

> Unaweza kutazama baadhi ya video kuhusu mila za kiisimu za Kiayalandi kama vile [hii](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Mbinu za kujifunza kwa mashine

Kufikia sasa, umejifunza kuhusu mbinu ya uchakataji wa lugha asilia inayotumia kanuni rasmi. Mbinu nyingine ni kupuuza maana ya maneno, na _badala yake kutumia ujifunzaji wa mashine kutambua ruwaza_. Hii inaweza kusaidia katika tafsiri ikiwa una maandishi mengi (mkusanyiko *wa maandishi*) au maandishi (*mikusanyiko ya maandishi*) katika lugha chanzi na lugha lengwa.

Kwa mfano, fikiria kisa cha *Pride and Prejudice*, riwaya maarufu ya Kiingereza iliyoandikwa na Jane Austen mwaka 1813. Ukichunguza kitabu hicho kwa Kiingereza na tafsiri ya kibinadamu ya kitabu hicho kwa *Kifaransa*, unaweza kutambua virai katika lugha moja ambavyo _kimafungu_ vimetafsiriwa katika lugha nyingine. Utafanya hivyo baada ya muda mfupi.

Kwa mfano, kirai cha Kiingereza kama `I have no money` kitafsiriwapo moja kwa moja kwa Kifaransa, kinaweza kuwa `Je n'ai pas de monnaie`. “Monnaie” ni “false cognate” gumu kwa Kifaransa, kwa kuwa “money” na “monnaie” si visawe. Tafsiri bora zaidi ambayo mtafsiri wa kibinadamu angeweza kutumia ni `Je n'ai pas d'argent`, kwa sababu inaeleza vyema zaidi maana ya kutokuwa na pesa (badala ya “chenji” ambayo ndiyo maana ya “monnaie”).

![monnaie](../../../../translated_images/sw/monnaie.606c5fa8369d5c3b.webp)

> Picha na [Jen Looper](https://twitter.com/jenlooper)

Ikiwa modeli ya ML ina tafsiri za kutosha zilizofanywa na binadamu ili kujifunza kutokana nazo, inaweza kuboresha usahihi wa tafsiri kwa kutambua ruwaza za kawaida katika maandishi yaliyotafsiriwa awali na wazungumzaji stadi wa lugha zote mbili.

### Zoezi - tafsiri

`TextBlob.translate()` iliondolewa katika TextBlob 0.18.0. Tumia `GoogleTranslator` kutoka kwenye maktaba ya `deep-translator` kutafsiri sentensi badala yake. Ihifadhi `TextBlob` kwa zoezi la uchanganuzi wa hisia hapa chini.

Sakinisha maktaba katika mazingira yako amilifu ya Python:

```bash
python -m pip install deep-translator textblob
```

Jaribu mstari maarufu wa kwanza wa **Pride and Prejudice**:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate inaweza kutoa tafsiri kama hii: “Ni ukweli unaotambuliwa kote kwamba mwanamume mseja mwenye mali nyingi anahitaji mke”!”. Matokeo halisi yanaweza kubadilika kadiri huduma inavyosasishwa.

Inaweza kusemwa kwamba tafsiri hii ya mashine ni sahihi zaidi, kwa kweli, kuliko tafsiri ya Kifaransa ya kitabu iliyofanywa mwaka 1932 na V. Leconte na Ch. Pressoir:

“Ni ukweli wa jumla kwamba mwanamume mseja mwenye mali nyingi hutamani kuoa, na, hata kama mtu hajui mengi kuhusu hisia zake kuhusu jambo hilo, anapohamia makazi mapya, wazo hili limekita sana katika akili za majirani zake hivi kwamba mara moja humchukulia kuwa mali halali ya mmoja wa binti zao.”

Katika kisa hiki, tafsiri iliyosaidiwa na ML imefanya kazi bora zaidi kuliko mtafsiri wa kibinadamu, ambaye anaweka maneno yasiyohitajika kinywani mwa mwandishi wa awali kwa kisingizio cha “uwazi”.

> Nini kinaendelea hapa? Chinichini, `GoogleTranslator` hutumia Google Translate, AI ya hali ya juu inayoweza kuchanganua mamilioni ya virai ili kutabiri mfuatano bora wa maneno kwa kazi husika. Mfano huu unahitaji muunganisho wa intaneti lakini hauhitaji ufunguo wa API. Hutuma maandishi kwenye huduma ya nje, kwa hiyo usitumie maandishi nyeti au ya faragha. Upatikanaji wa huduma na vikomo vya matumizi vinaweza kuathiri zoezi hili.

✅ Jaribu sentensi nyingine zaidi. Ipi ni bora, tafsiri ya ML au ya binadamu? Katika hali zipi?

## Uchanganuzi wa hisia

Eneo jingine ambalo ujifunzaji wa mashine unaweza kufanya kazi vizuri sana ni uchanganuzi wa hisia. Mbinu isiyotumia ML ya kuchanganua hisia ni kutambua maneno na virai vilivyo “chanya” na “hasi”. Kisha, unapopewa kipande kipya cha maandishi, hesabu jumla ya thamani za maneno chanya, hasi na yasiyoegemea upande wowote ili kutambua hisia za jumla. 

Mbinu hii inaweza kudanganywa kwa urahisi kama ulivyoona katika kazi ya Marvin—sentensi `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ina hisia za kejeli na hasi, lakini algoriti rahisi hutambua “nzuri sana”, “ya kupendeza” na “ninafurahi” kuwa chanya, na “upotevu”, “iliyopotea” na “giza” kuwa hasi. Hisia za jumla hupotoshwa na maneno haya yanayokinzana.

✅ Simama kidogo na ufikirie jinsi sisi binadamu tunavyoonyesha kejeli. Mabadiliko ya toni yana jukumu kubwa. Jaribu kusema kirai “Naam, filamu hiyo ilikuwa nzuri sana” kwa njia tofauti ili kugundua jinsi sauti yako inavyowasilisha maana.

### Mbinu za ML

Mbinu ya ML ingekuwa kukusanya mwenyewe maandishi hasi na chanya—machapisho ya Twitter, au tathmini za filamu, au chochote ambacho binadamu amekipa alama *na* maoni yaliyoandikwa. Kisha mbinu za NLP zinaweza kutumiwa kwenye maoni na alama, ili ruwaza zijitokeze (kwa mfano, tathmini chanya za filamu huwa na kirai “kinastahili Oscar” mara nyingi zaidi kuliko tathmini hasi za filamu, au tathmini chanya za mikahawa hutumia “vyakula vya kiwango cha juu” mara nyingi zaidi kuliko “vinachukiza”).

> ⚖️ **Mfano**: Ikiwa ungefanya kazi katika ofisi ya mwanasiasa na kungekuwa na sheria mpya inayojadiliwa, wapiga kura wangeweza kuiandikia ofisi hiyo barua pepe za kuunga mkono au kupinga sheria hiyo mpya. Tuseme umepewa jukumu la kusoma barua pepe na kuzipanga katika marundo mawili, *zinazounga mkono* na *zinazopinga*. Kama kungekuwa na barua pepe nyingi, huenda ungezidiwa na kazi ya kuzijisomea zote. Je, haingekuwa vizuri kama roboti ingeweza kuzisoma zote kwa niaba yako, kuzielewa na kukuambia kila barua pepe inafaa kuwekwa katika rundo gani? 
> 
> Njia moja ya kufanikisha hilo ni kutumia Ujifunzaji wa Mashine. Ungefundisha modeli kwa sehemu ya barua pepe *zinazopinga* na sehemu ya barua pepe *zinazounga mkono* . Modeli ingeelekea kuhusisha virai na maneno na upande wa upinzani au uungaji mkono, *lakini isingeielewa maudhui yoyote*, ingejifunza tu kwamba maneno na ruwaza fulani zina uwezekano mkubwa wa kuonekana katika barua pepe *ya kupinga* au ya *kuunga mkono* . Ungeweza kuijaribu kwa barua pepe ambazo hukuzitumia kuifundisha modeli, na kuona kama ingefikia hitimisho sawa na lako. Kisha, baada ya kuridhishwa na usahihi wa modeli, ungeweza kuchakata barua pepe za baadaye bila kusoma kila moja.

✅ Je, mchakato huu unafanana na michakato uliyotumia katika masomo yaliyotangulia?

## Zoezi - sentensi zenye hisia

Hisia hupimwa kwa kutumia *kiwango cha mwelekeo* cha -1 hadi 1; -1 humaanisha hisia hasi zaidi, na 1 humaanisha hisia chanya zaidi. Hisia pia hupimwa kwa alama ya 0 hadi 1 ya kutopendelea upande wowote (0) na ubinafsi (1).

Chunguza tena *Pride and Prejudice*. Maandishi yanapatikana hapa kwenye [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Mfano ulio hapa chini unaonyesha programu fupi inayochanganua hisia za sentensi za kwanza na za mwisho za kitabu na kuonyesha mwelekeo na ubinafsi wa hisia zake/alama ya kutopendelea upande wowote.

Unapaswa kutumia maktaba ya `TextBlob` TextBlob (iliyoelezwa hapo juu) kubaini `sentiment` (huhitaji kuandika kikokotoo chako cha hisia) katika kazi ifuatayo.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Utaona matokeo yafuatayo:

```output
It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want # of a wife. has a sentiment of Sentiment(polarity=0.20952380952380953, subjectivity=0.27142857142857146)

Darcy, as well as Elizabeth, really loved them; and they were
     both ever sensible of the warmest gratitude towards the persons
      who, by bringing her into Derbyshire, had been the means of
      uniting them. has a sentiment of Sentiment(polarity=0.7, subjectivity=0.8)
```

## Changamoto - angalia mwelekeo wa hisia

Kazi yako ni kubaini, kwa kutumia mwelekeo wa hisia, ikiwa *Pride and Prejudice* ina sentensi chanya kabisa nyingi kuliko sentensi hasi kabisa. Kwa kazi hii, unaweza kudhani kwamba alama ya mwelekeo ya 1 au -1 inamaanisha chanya kabisa au hasi kabisa mtawalia.

**Hatua:**

1. Pakua [nakala ya Pride and Prejudice](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm) kutoka Project Gutenberg kama faili la .txt. Ondoa metadata iliyo mwanzoni na mwishoni mwa faili, ukiacha maandishi asilia pekee
2. Fungua faili katika Python na utoe maudhui yake kama mfuatano wa maandishi
3. Unda TextBlob kwa kutumia mfuatano wa kitabu
4. Changanua kila sentensi katika kitabu kwa kutumia kitanzi
   1. Ikiwa mwelekeo ni 1 au -1, hifadhi sentensi hiyo katika safu au orodha ya ujumbe chanya au hasi
5. Mwishoni, chapisha sentensi zote chanya na hasi (kando) pamoja na idadi ya kila aina.

Huu hapa ni mfano wa [suluhisho](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Jaribio la Maarifa

1. Hisia hutegemea maneno yaliyotumiwa katika sentensi, lakini je, msimbo *unaelewa* maneno hayo?
2. Je, unafikiri mwelekeo wa hisia ni sahihi, au kwa maneno mengine, je, *unakubaliana* na alama hizo?
   1. Hasa, je, unakubaliana au hukubaliani na mwelekeo chanya kabisa wa **chanya** katika sentensi zifuatazo?
      * “Una baba bora sana, wasichana!,” alisema alipofunga mlango.
      * “Nadhani umemaliza kumchunguza Bw. Darcy,” alisema Miss Bingley; “na tafadhali, matokeo ni yapi?” “Nimeshawishika kabisa kutokana na uchunguzi huo kwamba Bw. Darcy hana kasoro yoyote.”
      * Inashangaza jinsi mambo ya aina hii hutokea!
      * Nachukia sana mambo ya aina hiyo.
      * Charlotte ni msimamizi bora sana, bila shaka.
      * “Hili linapendeza sana kweli!
      * Nina furaha sana!
      * Wazo lako kuhusu farasi wadogo linapendeza.
   2. Sentensi 3 zinazofuata zilipewa alama ya hisia chanya kabisa, lakini ukizisoma kwa makini, si sentensi chanya. Kwa nini uchanganuzi wa hisia ulizitambua kuwa sentensi chanya?
      * Nitafurahi sana, atakapoondoka Netherfield!.” “Laiti ningeweza kusema jambo la kukufariji,” Elizabeth akajibu; “lakini kabisa siwezi kufanya hivyo.”
      * Laiti ningeweza kukuona ukiwa na furaha!
      * Dhiki yetu, mpendwa Lizzy, ni kubwa sana.
   3. Je, unakubaliana au hukubaliani na mwelekeo hasi kabisa wa **hasi** katika sentensi zifuatazo?
      - Kila mtu anachukizwa na kiburi chake.
      - “Ningependa kujua anavyotenda akiwa na watu asiowafahamu.” “Basi utasikia—lakini jitayarishe kwa jambo la kutisha sana.”
      - Kusimama huko kulikuwa kutisha kwa hisia za Elizabeth.
      - Hilo lingekuwa la kutisha!

✅ Mtu yeyote anayependa sana kazi za Jane Austen ataelewa kwamba mara nyingi hutumia vitabu vyake kukosoa vipengele vya kejeli zaidi vya jamii ya Kiingereza ya kipindi cha Regency. Elizabeth Bennett, mhusika mkuu katika *Pride and Prejudice*, ni mchunguzi makini wa jamii (kama mwandishi mwenyewe) na lugha yake mara nyingi ina maana fiche nyingi. Hata Bw. Darcy (anayependwa na mhusika mkuu katika hadithi) anabainisha matumizi ya Elizabeth ya lugha ya utani na kejeli: “Nimekuwa na furaha ya kukufahamu kwa muda wa kutosha kujua kwamba unafurahia sana kutoa mara kwa mara maoni ambayo kwa kweli si yako.”

---

## 🚀Changamoto

Je, unaweza kumfanya Marvin awe bora zaidi kwa kutoa vipengele vingine kutoka kwenye ingizo la mtumiaji?

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Mapitio na Kujisomea

Kuna njia nyingi za kuchanganua hisia katika maandishi. Fikiria matumizi ya kibiashara yanayoweza kutumia mbinu hii. Fikiria jinsi mambo yanavyoweza kwenda mrama. Soma zaidi kuhusu mifumo ya kisasa iliyo tayari kutumiwa na makampuni inayochanganua hisia, kama vile [Azure Text Analysis](https://docs.microsoft.com/azure/cognitive-services/Text-Analytics/how-tos/text-analytics-how-to-sentiment-analysis?tabs=version-3-1?WT.mc_id=academic-77952-leestott). Jaribu baadhi ya sentensi za Pride and Prejudice zilizo hapo juu uone kama inaweza kutambua nuances.

## Kazi ya kuwasilisha 

[Uhuru wa kishairi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->