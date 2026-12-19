# Tafsiri na uchanganuzi wa hisia kwa kutumia ML

Katika masomo yaliyotangulia ulijifunza jinsi ya kujenga roboti ya msingi kwa kutumia `TextBlob`, maktaba inayotumia ML chinichini kutekeleza kazi za msingi za NLP kama vile uchimbaji wa virai nomino. Changamoto nyingine muhimu katika isimu ya kompyuta ni _tafsiri_ ya sentensi kutoka lugha moja inayozungumzwa au kuandikwa hadi nyingine.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Tafsiri ni tatizo gumu sana, linalochangiwa na ukweli kwamba kuna maelfu ya lugha na kila lugha inaweza kuwa na kanuni tofauti sana za sarufi. Njia moja ni kubadilisha kanuni rasmi za sarufi za lugha moja, kama Kiingereza, kuwa muundo usiotegemea lugha, kisha kuitafsiri kwa kuibadilisha kuwa lugha nyingine. Njia hii ina maana kwamba ungechukua hatua zifuatazo:

1. **Utambuzi**. Tambua au weka lebo kwa maneno katika lugha chanzi kama nomino, vitenzi, n.k.
2. **Tengeneza tafsiri**. Toa tafsiri ya moja kwa moja ya kila neno katika muundo wa lugha lengwa.

### Mfano wa sentensi: Kiingereza hadi Kiayalandi

Katika 'Kiingereza', sentensi _Ninahisi furaha_ ina maneno matatu kwa mpangilio huu:

- **kiima** (Mimi)
- **kitenzi** (nahisi)
- **kivumishi** (furaha)

Hata hivyo, katika lugha ya 'Kiayalandi', sentensi hiyo hiyo ina muundo tofauti sana wa kisarufi — hisia kama vile "*furaha*" au "*huzuni*" huelezwa kuwa ziko *juu ya* wewe.

Kirai cha Kiingereza `I feel happy` kwa Kiayalandi ni `Tá athas orm`. Tafsiri ya *moja kwa moja* itakuwa `Happy is upon me`.

Mzungumzaji wa Kiayalandi anayetafsiri kwenda Kiingereza angesema `I feel happy`, si `Happy is upon me`, kwa sababu anaelewa maana ya sentensi, hata kama maneno na muundo wa sentensi ni tofauti.

Mpangilio rasmi wa sentensi katika Kiayalandi ni:

- **kitenzi** (Tá au ni)
- **kivumishi** (athas, au furaha)
- **kiima** (orm, au juu yangu)

## Tafsiri

Programu rahisi ya tafsiri inaweza kutafsiri maneno pekee, bila kuzingatia muundo wa sentensi.

✅ Ikiwa ulijifunza lugha ya pili (au ya tatu au zaidi) ukiwa mtu mzima, huenda ulianza kwa kufikiri katika lugha yako ya asili, ukitafsiri dhana neno kwa neno akilini mwako hadi lugha ya pili, kisha ukatamka tafsiri yako. Hivi ndivyo programu rahisi za kompyuta za kutafsiri zinavyofanya. Ni muhimu kuvuka hatua hii ili kupata ufasaha!

Tafsiri rahisi husababisha tafsiri potofu (na wakati mwingine za kuchekesha sana) : `I feel happy` hutafsiriwa moja kwa moja kuwa `Mise bhraitheann athas` kwa Kiayalandi. Hiyo ina maana (moja kwa moja) `me feel happy` na si sentensi sahihi ya Kiayalandi. Ingawa Kiingereza na Kiayalandi ni lugha zinazozungumzwa kwenye visiwa viwili vilivyo karibu sana, ni lugha tofauti sana zenye miundo tofauti ya sarufi.

> Unaweza kutazama baadhi ya video kuhusu mila za lugha za Kiayalandi, kama vile [hii](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Mbinu za kujifunza kwa mashine

Kufikia sasa, umejifunza kuhusu mbinu ya kutumia kanuni rasmi katika uchakataji wa lugha asilia. Mbinu nyingine ni kupuuza maana ya maneno na _badala yake kutumia ujifunzaji wa mashine kutambua ruwaza_. Hii inaweza kufanya kazi katika tafsiri ikiwa una maandishi mengi (mkusanyiko *wa maandishi*) au maandishi (*mikusanyiko ya maandishi*) katika lugha chanzi na lengwa.

Kwa mfano, fikiria kisa cha *Pride and Prejudice*, riwaya maarufu ya Kiingereza iliyoandikwa na Jane Austen mwaka 1813. Ukiangalia kitabu hicho kwa Kiingereza na tafsiri ya kibinadamu ya kitabu hicho kwa *Kifaransa*, ungeweza kubaini virai katika lugha moja ambavyo _kwa namna ya kiidiomu_ vimetafsiriwa katika lugha nyingine. Utafanya hivyo baada ya muda mfupi.

Kwa mfano, kirai cha Kiingereza kama `I have no money` kitafsiriwapo moja kwa moja kwa Kifaransa, kinaweza kuwa `Je n'ai pas de monnaie`. “Monnaie” ni “false cognate” gumu la Kifaransa, kwa kuwa “money” na “monnaie” si visawe. Tafsiri bora zaidi ambayo binadamu angeweza kutoa ni `Je n'ai pas d'argent`, kwa kuwa inaeleza vizuri zaidi maana ya kutokuwa na pesa (badala ya “chenji” ambayo ndiyo maana ya “monnaie”).

![monnaie](../../../../translated_images/sw/monnaie.606c5fa8369d5c3b.webp)

> Picha na [Jen Looper](https://twitter.com/jenlooper)

Ikiwa modeli ya ML ina tafsiri za kutosha zilizofanywa na binadamu ili kujifunzia, inaweza kuboresha usahihi wa tafsiri kwa kutambua ruwaza za kawaida katika maandishi yaliyotafsiriwa awali na wazungumzaji wataalamu wa lugha zote mbili.

### Zoezi la hiari - tafsiri ya mashine

`TextBlob.translate()` iliondolewa katika TextBlob 0.18.0. Mazoezi ya uchanganuzi wa hisia ya ndani yaliyo hapa chini hutumia `TextBlob` na hayahitaji huduma ya tafsiri. Ikiwa ungependa kuchunguza tafsiri ya mashine, unaweza kutumia kwa hiari `GoogleTranslator` kutoka kwenye maktaba ya `deep-translator` .

Tafsiri ya moja kwa moja ni ya hiari. Ikiwa una intaneti na Google Translate inapatikana, sakinisha maktaba katika mazingira yako ya Python yanayotumika:

```bash
python -m pip install deep-translator textblob
```

Jaribu mstari wa kwanza maarufu wa **Pride and Prejudice**. Kuendesha mfano huu hutuma sentensi kwenye huduma ya tafsiri ya nje ya Google, kwa hiyo tumia tu maandishi haya yaliyochapishwa ya Jane Austen, wala usitumie kamwe maandishi ya kibinafsi, ya siri au nyeti:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate inaweza kutoa tafsiri kama hii: “Ni ukweli unaotambuliwa kote ulimwenguni kwamba mwanamume mseja mwenye mali nyingi lazima awe anahitaji mke!”. Huu ni mfano wa kuonyesha tu, si matokeo ya uendeshaji wako wa sasa; matokeo halisi yanaweza kubadilika huduma inavyosasishwa.

Linganisha na tafsiri ya Kifaransa ya kitabu ya mwaka 1932 iliyofanywa na V. Leconte na Ch. Pressoir:

“Ni ukweli wa jumla kwamba mwanamume mseja mwenye mali nzuri lazima atake kuoa, na, ijapokuwa haijulikani sana hisia zake kuhusu jambo hilo, anapowasili katika makazi mapya, wazo hili limekita mizizi akilini mwa majirani zake hivi kwamba mara moja wanamwona kuwa mume anayefaa kwa binti yao mmoja au mwingine.”

Toleo la mwaka 1932 lina maelezo zaidi ya sentensi asilia. Tumia mifano hii kufikiria jinsi chaguo za tafsiri zinavyoweza kuathiri maana na muktadha; tafsiri ya mashine wala ya binadamu si bora kila wakati.

> Nini kinaendelea hapa? Nyuma ya pazia, `GoogleTranslator` hutumia Google Translate, AI ya kisasa inayoweza kuchanganua mamilioni ya virai ili kutabiri misururu bora ya maneno kwa kazi husika. Mfano huu unahitaji muunganisho wa intaneti lakini hauhitaji ufunguo wa API. Hutuma maandishi kwenye huduma ya nje, kwa hiyo usitumie maandishi nyeti au ya faragha. Upatikanaji wa huduma na vikomo vya matumizi vinaweza kuathiri zoezi hili.

Ikiwa huwezi kufikia Google Translate, au haipatikani au imefikia kikomo cha matumizi, ruka mfano wa moja kwa moja na utumie mifano miwili iliyo hapo juu. Huhitaji kujua Kifaransa wala kusakinisha maktaba: sentensi ya Kiingereza inasema kwamba mwanamume tajiri asiyeoa anatarajiwa kutaka mke. Kifungu cha mwaka 1932 kinaendelea kueleza jinsi majirani wanavyomwona kuwa mume anayefaa kwa binti zao. Muktadha huu hukusaidia kujadili maana, lakini urefu pekee hauonyeshi usahihi au toni. Kisha fikiria:

- Ni mawazo gani kutoka kwenye sentensi ya Kiingereza yanayoonekana katika kila mfano? Ni wazo gani la ziada linaloonekana katika kifungu cha mwaka 1932?
- Muktadha huo ulioongezwa unaathirije maana na usahihi?
- Unaweza kuona nini kuhusu urefu na namna ya kutunga sentensi? Ni maamuzi gani kuhusu maana halisi au toni ambayo yangehitaji kujua Kifaransa?
- Je, kuongeza maelezo kunafanya tafsiri kuwa bora moja kwa moja? Kwa nini au kwa nini sivyo?

✅ Ikiwa tafsiri ya moja kwa moja inapatikana, jaribu sentensi nyingine. Linganisha matokeo na mifano iliyotolewa, kisha jadili ni wakati gani chaguo tofauti za tafsiri zinaweza kuwa na manufaa.

## Uchanganuzi wa hisia

Eneo jingine ambalo ujifunzaji wa mashine unaweza kufanya kazi vizuri sana ni uchanganuzi wa hisia. Mbinu isiyotumia ML ya kuchanganua hisia ni kutambua maneno na virai ambavyo ni 'chanya' na 'hasi'. Kisha, unapopewa kipande kipya cha maandishi, hesabu jumla ya thamani za maneno chanya, hasi na yasiyoegemea upande wowote ili kutambua hisia ya jumla. 

Mbinu hii inaweza kudanganywa kwa urahisi, kama huenda ulivyoona katika kazi ya Marvin — sentensi `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` ina hisia ya kejeli na hasi, lakini algoriti rahisi hutambua “great”, “wonderful” na “glad” kuwa chanya, na “waste”, “lost” na “dark” kuwa hasi. Hisia ya jumla inapotoshwa na maneno haya yanayokinzana.

✅ Simama kidogo na ufikirie jinsi sisi binadamu tunavyoonyesha kejeli tunapozungumza. Mabadiliko ya toni yana mchango mkubwa. Jaribu kusema kirai “Naam, filamu hiyo ilikuwa nzuri sana” kwa njia tofauti ili kugundua jinsi sauti yako inavyoonyesha maana.

### Mbinu za ML

Mbinu ya ML ingekuwa kukusanya mwenyewe maandishi yenye hisia hasi na chanya — machapisho ya Twitter, hakiki za filamu, au chochote ambacho binadamu amekipa alama *na* maoni yaliyoandikwa. Kisha mbinu za NLP zinaweza kutumika kuchanganua maoni na alama ili ruwaza zijitokeze (kwa mfano, hakiki chanya za filamu mara nyingi huwa na kirai 'kinastahili Oscar' kuliko hakiki hasi za filamu, au hakiki chanya za mikahawa hutumia neno 'kitamu' mara nyingi zaidi kuliko 'chukizo').

> ⚖️ **Mfano**: Ikiwa ungekuwa ukifanya kazi katika ofisi ya mwanasiasa na kulikuwa na sheria mpya inayojadiliwa, wananchi wangeweza kuandika barua pepe kwa ofisi hiyo kuunga mkono au kupinga sheria hiyo mpya. Tuseme umepewa jukumu la kusoma barua pepe hizo na kuzipanga katika makundi mawili, *kuunga mkono* na *kupinga*. Ikiwa kungekuwa na barua pepe nyingi, huenda ungeelemewa na kazi ya kujaribu kuzisoma zote. Je, haingekuwa vizuri kama roboti ingeweza kuzisoma zote kwa ajili yako, kuzielewa na kukuambia kila barua pepe inapaswa kuwekwa katika kundi gani? 
> 
> Njia moja ya kufanya hivyo ni kutumia Ujifunzaji wa Mashine. Ungeifundisha modeli kwa sehemu ya barua pepe *zinazopinga* na sehemu ya barua pepe *zinazounga mkono* Modeli ingeelekea kuhusisha virai na maneno fulani na upande wa kupinga, na mengine na upande wa kuunga mkono, *lakini isingeelewa maudhui yoyote*, ingetambua tu kuwa maneno na ruwaza fulani zina uwezekano mkubwa zaidi wa kuonekana katika barua pepe *inayopinga* au *inayounga mkono* . Unaweza kuijaribu kwa barua pepe ambazo hukutumia kuifundisha modeli, kisha uone ikiwa imefikia hitimisho sawa na lako. Baada ya kuridhika na usahihi wa modeli, unaweza kuchakata barua pepe za baadaye bila kulazimika kusoma kila moja.

✅ Je, mchakato huu unafanana na michakato uliyotumia katika masomo yaliyotangulia?

## Zoezi - sentensi zenye hisia

Hisia hupimwa kwa kutumia *polarity* ya -1 hadi 1; -1 humaanisha hisia hasi zaidi, na 1 humaanisha hisia chanya zaidi. Hisia pia hupimwa kwa alama ya 0 hadi 1 ya ubinafsi (0) na uegemeaji wa upande (1).

Angalia tena kitabu cha Jane Austen cha *Pride and Prejudice*. Maandishi yanapatikana hapa kwenye [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). Mfano ulio hapa chini unaonyesha programu fupi inayochanganua hisia za sentensi za kwanza na za mwisho za kitabu, kisha kuonyesha polarity na ubinafsi wa hisia hizo/pamoja na alama ya uegemeaji wa upande.

Zoezi hili linaendeshwa ndani ya kompyuta yako kwa kutumia TextBlob, iliyojumuishwa katika [mahitaji ya kozi](../../../../requirements.txt). Ikiwa unafanya zoezi hili pekee, isakinishe kwa kutumia `python -m pip install textblob` katika mazingira yako yanayotumika. Huhitaji kupakua kitabu wala `deep-translator` kuhesabu alama za sentensi hizi mbili.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Soma thamani za `polarity` na `subjectivity` zilizochapishwa kando ya kila sentensi. Ni sentensi ipi ambayo TextBlob inaipa alama chanya zaidi? Linganisha chaguo lake na jinsi ulivyoelewa maneno *bahati nzuri* na *shukrani nyingi sana*.

## Changamoto - angalia polarity ya hisia

Kazi yako ni kubaini, kwa kutumia polarity ya hisia, ikiwa *Pride and Prejudice* ina sentensi chanya kabisa nyingi zaidi kuliko sentensi hasi kabisa. Kwa kazi hii, unaweza kudhani kuwa alama ya polarity ya 1 au -1 inaonyesha hisia chanya au hasi kabisa, mtawalia.

**Hatua:**

1. Chagua **Plain Text UTF-8** kwenye [ukurasa wa kitabu wa Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Hifadhi kama `pride.txt` kando ya daftari utakaloendesha. Ondoa metadata iliyo mwanzoni na mwishoni, na uache maandishi ya kitabu pekee. Kwa zoezi hili la kitabu kizima, TextBlob pia inahitaji kitenganishi cha sentensi za Kiingereza cha NLTK: endesha `python -m nltk.downloader punkt_tab` mara moja katika mazingira yako yanayotumika.
2. Fungua faili katika Python na utoe yaliyomo kama mfuatano wa maandishi
3. Tengeneza TextBlob kwa kutumia mfuatano wa maandishi ya kitabu
4. Changanua kila sentensi ya kitabu ndani ya kitanzi
   1. Ikiwa polarity ni 1 au -1, hifadhi sentensi hiyo katika safu au orodha ya ujumbe chanya au hasi
5. Mwishoni, chapisha sentensi zote chanya na hasi (kando) pamoja na idadi ya kila kundi.

Hapa kuna [suluhisho la mfano](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Ukaguzi wa maarifa

1. Hisia hutegemea maneno yaliyotumiwa katika sentensi, lakini je, msimbo *unaelewa* maneno hayo?
2. Je, unafikiri polarity ya hisia ni sahihi, au kwa maneno mengine, je, *unakubaliana* na alama hizo?
   1. Hasa, je, unakubaliana au hukubaliani na polarity chanya kabisa ya sentensi zifuatazo? **chanya** ya sentensi zifuatazo?
      * “Una baba bora sana, wasichana!” alisema alipofungwa mlango.
      * “Nadhani uchunguzi wako kuhusu Bw. Darcy umekamilika,” alisema Bi. Bingley; “na tafadhali, matokeo yake ni yapi?” “Nimeshawishika kabisa kutokana nao kwamba Bw. Darcy hana kasoro yoyote.
      * Inashangaza jinsi mambo ya aina hii yanavyotokea!
      * Nachukia sana jambo la aina hiyo kuliko kitu kingine chochote duniani.
      * Charlotte ni msimamizi bora sana, bila shaka.
      * “Hakika hili linapendeza sana”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Sentensi 3 zinazofuata zilipewa alama ya hisia chanya kabisa, lakini tukizisoma kwa makini, si sentensi chanya. Kwa nini uchanganuzi wa hisia ulidhani zilikuwa sentensi chanya?
      * Nitafurahi sana atakapoondoka Netherfield!” “Laiti ningesema jambo lolote la kukufariji,” Elizabeth akajibu; “lakini sina uwezo wowote wa kufanya hivyo.
      * Laiti tu ningekuona mwenye furaha!
      * Dhiki yetu, Lizzy mpendwa, ni kubwa sana.
   3. Je, unakubaliana au hukubaliani na **hasi** kabisa ya sentensi zifuatazo?
      - Kila mtu anachukizwa na kiburi chake.
      - “Ningependa kujua anavyojiendesha akiwa na watu asiowajua.” “Basi utasikia—lakini jiandae kwa jambo baya sana.”
      - Kimya hicho kilikuwa cha kutisha kwa hisia za Elizabeth.
      - Lingekuwa jambo la kutisha!

✅ Mashabiki wote wa Jane Austen wataelewa kwamba mara nyingi hutumia vitabu vyake kukosoa vipengele vya kejeli zaidi vya jamii ya Regency ya Uingereza. Elizabeth Bennett, mhusika mkuu katika *Kiburi na Upendeleo*, ni mtazamaji mahiri wa jamii (kama mwandishi) na lugha yake mara nyingi huwa na maana fiche nyingi. Hata Bw. Darcy (anayempenda mhusika mkuu katika hadithi) anabainisha matumizi ya Elizabeth ya lugha ya mzaha na vijembe: "Nimekuwa na furaha ya kukufahamu kwa muda mrefu kiasi cha kujua kwamba unafurahia sana kutamka mara kwa mara maoni ambayo kwa kweli si yako."

---

## 🚀Changamoto

Je, unaweza kumfanya Marvin awe bora zaidi kwa kutoa vipengele vingine kutoka kwenye maingizo ya mtumiaji?

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Marudio na Kujisomea

Kuna njia nyingi za kukadiria hisia kutokana na maandishi. Fikiria matumizi ya biashara yanayoweza kutumia mbinu hii na jinsi yanavyoweza kwenda mrama. Rudi kwenye mifano ya *Kiburi na Upendeleo* hapo juu: alama inayotegemea maneno hukosa muktadha au maana fiche gani?

## Kazi ya kufanya 

[Uhuru wa kishairi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->