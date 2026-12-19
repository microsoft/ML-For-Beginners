# Uchanganuzi wa hisia kwa kutumia maoni ya hoteli - kuchakata data

Katika sehemu hii utatumia mbinu za masomo yaliyotangulia kufanya uchanganuzi wa awali wa data kwenye seti kubwa ya data. Ukishaelewa vizuri manufaa ya safu mbalimbali, utajifunza: 

- jinsi ya kuondoa safu zisizohitajika
- jinsi ya kukokotoa data mpya kwa kutumia safu zilizopo
- jinsi ya kuhifadhi seti ya data iliyotokana na uchanganuzi kwa matumizi katika changamoto ya mwisho

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Utangulizi

Kufikia sasa umejifunza kwamba data ya maandishi ni tofauti kabisa na aina za data za nambari. Ikiwa maandishi yaliandikwa au kusemwa na binadamu, yanaweza kuchanganuliwa ili kupata ruwaza na marudio, hisia na maana. Somo hili litakupeleka kwenye seti halisi ya data yenye changamoto halisi: **[Data ya Maoni 515K ya Hoteli za Ulaya](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** na ina leseni ya [CC0: Kikoa cha Umma](https://creativecommons.org/publicdomain/zero/1.0/). Data hiyo ilikusanywa kutoka vyanzo vya umma vya Booking.com. Muundaji wa seti hii ya data alikuwa Jiashen Liu.

### Maandalizi

Utahitaji:

* Uwezo wa kuendesha madaftari ya .ipynb kwa kutumia Python 3
* pandas
* NLTK, [ambayo unapaswa kusakinisha kwenye kompyuta yako](https://www.nltk.org/install.html)
* Seti ya data inayopatikana kwenye Kaggle [Data ya Maoni 515K ya Hoteli za Ulaya](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Ina ukubwa wa takriban MB 230 baada ya kufunguliwa. Ipakue kwenye folda ya msingi `/data` inayohusishwa na masomo haya ya NLP.

## Uchanganuzi wa awali wa data

Changamoto hii inadhania kwamba unaunda roboti ya kupendekeza hoteli kwa kutumia uchanganuzi wa hisia na alama za maoni ya wageni. Seti ya data utakayotumia inajumuisha maoni kuhusu hoteli 1493 tofauti katika miji 6. 

Kwa kutumia Python, seti ya data ya maoni ya hoteli na uchanganuzi wa hisia wa NLTK, unaweza kubaini:

* Ni maneno na vifungu vipi vinavyotumiwa mara nyingi zaidi kwenye maoni?
* Je, *lebo* rasmi zinazoelezea hoteli zinahusiana na alama za maoni (kwa mfano, je, maoni hasi zaidi kuhusu hoteli fulani yanatoka kwa  *Familia zenye watoto wadogo* kuliko kwa *Wasafiri wanaosafiri peke yao*, huenda ikionyesha kwamba inafaa zaidi kwa *Wasafiri wanaosafiri peke yao*?)
* Je, alama za hisia za NLTK 'zinakubaliana' na alama za nambari zilizotolewa na mtoa maoni wa hoteli?

#### Seti ya data

Hebu tuchunguze seti ya data uliyopakua na kuhifadhi kwenye kompyuta yako. Fungua faili katika kihariri kama VS Code au hata Excel.

Vichwa vya safu katika seti ya data ni hivi:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Hivi vimepangwa katika makundi ambayo yanaweza kurahisisha kuvichunguza: 
##### Safu za hoteli

* `Hotel_Name`, `Hotel_Address`, `lat` (latitudo), `lng` (longitudo)
  * Kwa kutumia *lat* na *lng* unaweza kuchora ramani kwa Python inayoonyesha maeneo ya hoteli (labda kwa rangi tofauti kulingana na maoni hasi na chanya)
  * Hotel_Address haionekani kuwa na manufaa kwetu, na huenda tukaibadilisha na nchi ili kurahisisha kupanga na kutafuta

**Safu za muhtasari wa meta wa hoteli**

* `Average_Score`
  * Kulingana na muundaji wa seti ya data, safu hii ni *Alama ya Wastani ya hoteli, iliyokokotolewa kutokana na maoni ya hivi karibuni katika mwaka uliopita*. Hii inaonekana kuwa njia isiyo ya kawaida ya kukokotoa alama, lakini hii ndiyo data iliyokusanywa, kwa hivyo kwa sasa tunaweza kuichukulia kuwa sahihi. 
  
  ✅ Kwa kuzingatia safu nyingine katika data hii, unaweza kufikiria njia nyingine ya kukokotoa alama ya wastani?

* `Total_Number_of_Reviews`
  * Jumla ya idadi ya maoni ambayo hoteli hii imepokea - haijulikani wazi (bila kuandika msimbo) kama hii inarejelea maoni yaliyo kwenye seti ya data.
* `Additional_Number_of_Scoring`
  * Hii inamaanisha kuwa alama ya maoni ilitolewa lakini mtoa maoni hakuandika maoni chanya au hasi

**Safu za maoni**

- `Reviewer_Score`
  - Hii ni thamani ya nambari yenye nafasi zisizozidi moja ya desimali, kati ya thamani za chini na za juu za 2.5 na 10
  - Haijaelezwa kwa nini 2.5 ndiyo alama ya chini kabisa inayowezekana
- `Negative_Review`
  - Ikiwa mtoa maoni hakuandika chochote, sehemu hii itakuwa na thamani ya "**No Negative**"
  - Kumbuka kwamba mtoa maoni anaweza kuandika maoni chanya kwenye safu ya maoni hasi (kwa mfano, "hakuna kitu kibaya kuhusu hoteli hii")
- `Review_Total_Negative_Word_Counts`
  - Idadi kubwa zaidi ya maneno hasi huashiria alama ya chini zaidi (bila kuchunguza hisia)
- `Positive_Review`
  - Ikiwa mtoa maoni hakuandika chochote, sehemu hii itakuwa na thamani ya "**No Positive**"
  - Kumbuka kwamba mtoa maoni anaweza kuandika maoni hasi kwenye safu ya maoni chanya (kwa mfano, "hakuna kitu kizuri kuhusu hoteli hii hata kidogo")
- `Review_Total_Positive_Word_Counts`
  - Idadi kubwa zaidi ya maneno chanya huashiria alama ya juu zaidi (bila kuchunguza hisia)
- `Review_Date` na `days_since_review`
  - Huenda kipimo cha ubichi au uchakavu kikatumika kwa maoni (maoni ya zamani huenda yasiwe sahihi kama mapya kwa sababu usimamizi wa hoteli ulibadilika, ukarabati ulifanywa, bwawa liliongezwa n.k.)
- `Tags`
  - Haya ni maelezo mafupi ambayo mtoa maoni anaweza kuchagua ili kuelezea aina ya mgeni aliyekuwa (kwa mfano, mtu anayesafiri peke yake au familia), aina ya chumba alichokuwa nacho, muda wa kukaa na jinsi maoni yalivyowasilishwa. 
  - Kwa bahati mbaya, kutumia lebo hizi kuna matatizo; angalia sehemu hapa chini inayojadili manufaa yake

**Safu za watoa maoni**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Hili linaweza kuwa jambo la kuzingatia katika modeli ya mapendekezo. Kwa mfano, unaweza kubaini kwamba watoa maoni wenye maoni mengi, mamia ya maoni, wana uwezekano mkubwa zaidi wa kutoa maoni hasi kuliko chanya. Hata hivyo, mtoa maoni wa maoni yoyote mahususi hatambulishwi kwa msimbo wa kipekee, kwa hivyo hawezi kuhusishwa na kundi la maoni. Kuna watoa maoni 30 wenye maoni 100 au zaidi, lakini si rahisi kuona jinsi hili linavyoweza kusaidia modeli ya mapendekezo.
- `Reviewer_Nationality`
  - Baadhi ya watu wanaweza kufikiri kwamba mataifa fulani yana uwezekano mkubwa zaidi wa kutoa maoni chanya au hasi kutokana na mwelekeo wa kitaifa. Kuwa mwangalifu usiweke mitazamo ya aina hii inayotegemea dhana katika modeli zako. Hizi ni (dhana potofu za kitaifa na wakati mwingine za rangi) , na kila mtoa maoni alikuwa mtu binafsi aliyeandika maoni kutokana na uzoefu wake. Maoni yake yanaweza kuwa yameathiriwa na mambo mengi, kama vile makazi aliyowahi kukaa hapo awali, umbali aliotembea na tabia yake binafsi. Ni vigumu kuhalalisha dhana kwamba utaifa wake ndio uliosababisha alama ya maoni.

##### Mifano

| Alama ya Wastani | Jumla ya Idadi ya Maoni | Alama ya Mtoa Maoni | Hasi <br />Maoni                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Maoni Chanya                 | Lebo                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Hii kwa sasa si hoteli bali ni eneo la ujenzi. Nilitishwa tangu asubuhi na mapema na siku nzima kwa kelele zisizokubalika za ujenzi nilipokuwa nikipumzika baada ya safari ndefu na kufanya kazi chumbani. Watu walikuwa wakifanya kazi siku nzima, kwa mfano wakitumia nyundo za kuvunja katika vyumba vilivyo karibu. Niliomba kubadilishiwa chumba lakini hakukuwa na chumba tulivu. Ili kufanya mambo kuwa mabaya zaidi, nilitozwa zaidi ya bei iliyotakiwa. Nilitoka hotelini jioni kwa sababu nililazimika kuondoka mapema sana kwa safari ya ndege, na nilipokea bili inayofaa. Siku moja baadaye hoteli ilitoza tena bila idhini yangu, kiasi kilichozidi bei niliyokuwa nimehifadhi. Hapa ni mahali pabaya sana. Usijiadhibu kwa kuhifadhi chumba hapa | Hakuna. Mahali pabaya sana. Jiepushe nako | Safari ya kikazi                                Wanandoa Chumba cha Wawili cha Kawaida  Walikaa usiku 2 |

Kama unavyoona, mgeni huyu hakufurahia kukaa kwake katika hoteli hii. Hoteli ina alama nzuri ya wastani ya 7.8 na maoni 1945, lakini mtoa maoni huyu aliipa alama ya 2.5 na akaandika maneno 115 kuhusu jinsi alivyokosa kufurahia kukaa kwake. Ikiwa hakuandika chochote kwenye safu ya Positive_Review Maoni Chanya, unaweza kudhani kwamba hakukuwa na chochote chanya, lakini aliandika maneno 7 ya onyo. Tukihesabu maneno tu badala ya maana au hisia zake, tunaweza kupata mtazamo potovu kuhusu nia ya mtoa maoni. Cha ajabu, alama yake ya 2.5 inachanganya, kwa sababu ikiwa kukaa hotelini kulikuwa kubaya kiasi hicho, kwa nini aliipa alama yoyote? Ukichunguza seti ya data kwa karibu, utaona kwamba alama ya chini kabisa inayowezekana ni 2.5, si 0. Alama ya juu kabisa inayowezekana ni 10.

##### Lebo

Kama ilivyotajwa hapo juu, kwa mtazamo wa kwanza, wazo la kutumia `Tags` kuainisha data linaeleweka. Kwa bahati mbaya lebo hizi hazina viwango sanifu, kumaanisha kwamba katika hoteli fulani, chaguo zinaweza kuwa *Chumba cha Mtu Mmoja*, *Chumba cha Vitanda Viwili*, na *Chumba cha Watu Wawili*, lakini katika hoteli inayofuata, ni *Chumba Kimoja cha Kifahari*, *Chumba cha Kawaida chenye Kitanda cha Queen*, na *Chumba cha Mtendaji chenye Kitanda cha King*. Huenda hivi vikawa vitu vilevile, lakini tofauti ni nyingi kiasi kwamba chaguo huwa:

1. Jaribu kubadilisha maneno yote yawe katika kiwango kimoja, jambo ambalo ni gumu sana kwa sababu haijulikani wazi ni njia gani ya ubadilishaji itafaa kwa kila hali (kwa mfano, *chumba cha kawaida cha mtu mmoja* kinalingana na *Chumba cha Mtu Mmoja* lakini *Chumba Bora cha Queen chenye Bustani ya Ua au Mwonekano wa Jiji* ni vigumu zaidi kukilinganisha)

1. Tunaweza kutumia mbinu ya NLP na kupima marudio ya maneno fulani kama *Solo*, *Business Traveller*, au *Family with young kids* yanavyohusiana na kila hoteli, kisha kuzingatia hilo katika pendekezo  

Lebo kwa kawaida huwa (lakini si kila wakati) sehemu moja yenye orodha ya thamani 5 hadi 6 zilizotenganishwa kwa koma zinazolingana na *Aina ya safari*, *Aina ya wageni*, *Aina ya chumba*, *Idadi ya usiku*, na *Aina ya kifaa kilichotumiwa kuwasilisha maoni*. Hata hivyo, kwa sababu baadhi ya watoa maoni hawajazi kila sehemu (wanaweza kuacha moja ikiwa tupu), thamani haziko katika mpangilio sawa kila wakati.

Kwa mfano, tuchunguze *Aina ya kundi*. Kuna uwezekano wa kipekee 1025 katika sehemu hii ya `Tags` safu, na kwa bahati mbaya ni baadhi tu zinazorejelea kundi (nyingine ni aina ya chumba n.k.). Ukichuja zile zinazotaja familia pekee, matokeo yana *Chumba cha familia* aina nyingi za matokeo. Ukijumuisha neno *pamoja na*, yaani ukihesabu thamani za *Family with* , matokeo yanakuwa bora zaidi, huku zaidi ya matokeo 80,000 kati ya 515,000 yakiwa na kifungu "Family with young children" au "Family with older children".

Hii inamaanisha kuwa safu ya lebo si bure kabisa kwetu, lakini itahitaji kazi fulani ili iwe na manufaa.

##### Alama ya wastani ya hoteli

Kuna mambo kadhaa yasiyo ya kawaida au yasiyolingana katika seti ya data ambayo siwezi kuyaelewa, lakini yanaonyeshwa hapa ili uyafahamu unapounda modeli zako. Ukigundua sababu, tafadhali tujulishe katika sehemu ya majadiliano!

Seti ya data ina safu zifuatazo zinazohusiana na alama ya wastani na idadi ya maoni: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hoteli moja yenye maoni mengi zaidi katika seti hii ya data ni *Britannia International Hotel Canary Wharf* yenye maoni 4789 kati ya 515,000. Lakini tukichunguza thamani ya `Total_Number_of_Reviews` , kwa hoteli hii ni 9086. Unaweza kudhani kwamba kuna alama nyingi zaidi zisizo na maoni, kwa hiyo labda tunapaswa kuongeza thamani ya safu ya `Additional_Number_of_Scoring` . Thamani hiyo ni 2682, na kuiongeza kwa 4789 kunatoa 7,471, ambayo bado iko chini kwa 1615 ya `Total_Number_of_Reviews`. 

Ukichunguza safu za `Average_Score` , unaweza kudhani kwamba hii ni wastani wa maoni katika seti ya data, lakini maelezo kutoka Kaggle yanasema "*Alama ya Wastani ya hoteli, iliyokokotolewa kutokana na maoni ya hivi karibuni katika mwaka uliopita*". Hilo halionekani kuwa na manufaa sana, lakini tunaweza kukokotoa wastani wetu wenyewe kwa kutumia alama za maoni katika seti ya data. Tukitumia hoteli hiyohiyo kama mfano, alama ya wastani ya hoteli imeonyeshwa kuwa 7.1, lakini alama iliyokokotolewa (wastani wa alama za watoa maoni *katika* seti ya data) ni 6.8. Hii inakaribiana, lakini si thamani ileile, na tunaweza kukisia tu kwamba alama zilizotolewa katika `Additional_Number_of_Scoring` maoni ziliongeza wastani hadi 7.1. Kwa bahati mbaya, bila njia ya kupima au kuthibitisha dai hilo, ni vigumu kutumia au kuamini `Average_Score`, `Additional_Number_of_Scoring` na `Total_Number_of_Reviews` zinapotegemea au kurejelea data ambayo hatuna.

Ili kufanya mambo yawe magumu zaidi, hoteli yenye idadi ya pili kwa wingi ya maoni ina alama ya wastani iliyokokotolewa ya 8.12, na seti ya data `Average_Score` inaonyesha 8.1. Je, alama hii sahihi imetokea kwa bahati tu, au hoteli ya kwanza ndiyo yenye tofauti? 

Kwa kuzingatia uwezekano kwamba hoteli hizi ni mifano isiyo ya kawaida, na kwamba huenda thamani nyingi zikalingana (lakini baadhi zisilingane kwa sababu fulani) tutaandika programu fupi katika sehemu inayofuata ili kuchunguza thamani katika seti ya data na kubaini matumizi sahihi (au kutotumika) kwa thamani hizo.

> 🚨 Tahadhari
>
> Unapofanya kazi na seti hii ya data, utaandika msimbo unaokokotoa kitu fulani kutoka kwenye maandishi bila kulazimika kusoma au kuchanganua maandishi yenyewe. Hii ndiyo kiini cha NLP: kufasiri maana au hisia bila kumhitaji binadamu afanye hivyo. Hata hivyo, unaweza kusoma baadhi ya maoni hasi. Ningekushauri usiyafanye hivyo, kwa sababu si lazima. Baadhi yake ni maoni ya kipuuzi au yasiyohusiana na hoteli, kama vile “Hali ya hewa haikuwa nzuri”—jambo ambalo hoteli, wala mtu mwingine yeyote, hawezi kulidhibiti. Lakini pia kuna upande wa giza katika baadhi ya maoni. Wakati mwingine maoni hasi yana ubaguzi wa rangi, jinsia au umri. Hili ni la kusikitisha, lakini linatarajiwa katika seti ya data iliyokusanywa kutoka tovuti ya umma. Baadhi ya watu huandika maoni ambayo unaweza kuyaona kuwa ya kuchukiza, ya kukukosesha raha au ya kuhuzunisha. Ni afadhali msimbo upime hisia zilizomo badala ya wewe kuyasoma na kuhuzunika. Hata hivyo, ni watu wachache tu wanaoandika mambo kama hayo, lakini wapo. 

## Zoezi - Uchunguzi wa data
### Pakia data

Inatosha kuichunguza data kwa kuiona; sasa utaandika msimbo na kupata baadhi ya majibu! Sehemu hii inatumia maktaba ya pandas. Kazi yako ya kwanza kabisa ni kuhakikisha kuwa unaweza kupakia na kusoma data ya CSV. Maktaba ya pandas ina kipakiaji cha CSV chenye kasi, na matokeo huwekwa kwenye dataframe, kama katika masomo yaliyotangulia. CSV tunayopakia ina zaidi ya nusu milioni ya safu, lakini ina safu wima 17 pekee. pandas hukupa njia nyingi zenye nguvu za kuingiliana na dataframe, zikiwemo uwezo wa kutekeleza shughuli kwenye kila safu. 

Kuanzia hapa katika somo hili, kutakuwa na vijisehemu vya msimbo pamoja na maelezo fulani kuhusu msimbo na majadiliano kuhusu maana ya matokeo. Tumia _notebook.ipynb_ kwa msimbo wako.

Tuanze kwa kupakia faili ya data utakayotumia:

```python
# Load the hotel reviews from CSV
import pandas as pd
import time
# importing time so the start and end time can be used to calculate file loading time
print("Loading data file now, this could take a while depending on file size")
start = time.time()
# df is 'DataFrame' - make sure you downloaded the file to the data folder
df = pd.read_csv('../../data/Hotel_Reviews.csv')
end = time.time()
print("Loading took " + str(round(end - start, 2)) + " seconds")
```

Sasa data imepakiwa, tunaweza kufanya baadhi ya shughuli juu yake. Weka msimbo huu juu ya programu yako kwa sehemu inayofuata.

## Chunguza data

Katika hali hii, data tayari *imesafishwa*, ambayo inamaanisha kuwa iko tayari kutumiwa, na haina herufi za lugha nyingine zinazoweza kuvuruga algoriti zinazotarajia herufi za Kiingereza pekee. 

✅ Huenda ukalazimika kufanya kazi na data inayohitaji uchakataji wa awali ili kuipangilia kabla ya kutumia mbinu za NLP, lakini si safari hii. Kama ungelazimika kufanya hivyo, ungeshughulikiaje herufi zisizo za Kiingereza?

Chukua muda kuhakikisha kuwa baada ya data kupakiwa, unaweza kuichunguza kwa kutumia msimbo. Ni rahisi sana kutaka kuzingatia `Negative_Review` na `Positive_Review` safu wima. Zina maandishi ya kawaida yatakayochakatwa na algoriti zako za NLP. Lakini subiri! Kabla ya kuanza kutumia NLP na uchanganuzi wa hisia, fuata msimbo ulio hapa chini ili kubaini kama thamani zilizotolewa kwenye seti ya data zinalingana na thamani unazokokotoa kwa kutumia pandas.

## Shughuli za dataframe

Kazi ya kwanza katika somo hili ni kuangalia kama madai yafuatayo ni sahihi kwa kuandika msimbo unaochunguza dataframe (bila kuibadilisha).

> Kama ilivyo kwa kazi nyingi za upangaji programu, kuna njia kadhaa za kufanya hili, lakini ushauri mzuri ni kutumia njia rahisi na nyepesi zaidi uwezayo, hasa ikiwa itakuwa rahisi kuielewa utakaporejea kwenye msimbo huu baadaye. Kwa dataframes, kuna API pana ambayo mara nyingi huwa na njia ya kufanya unachotaka kwa ufanisi.

Chukulia maswali yafuatayo kama kazi za kuandika msimbo, na ujaribu kuyajibu bila kuangalia suluhisho. 

1. Chapisha *umbo* la dataframe uliyopakia hivi punde (umbo ni idadi ya safu na safu wima)
2. Kokotoa idadi ya marudio ya utaifa wa wakaguzi:
   1. Kuna thamani ngapi za kipekee kwenye safu wima `Reviewer_Nationality` na ni zipi?
   2. Ni utaifa upi wa mkaguzi unaopatikana mara nyingi zaidi kwenye seti ya data (chapisha nchi na idadi ya maoni)?
   3. Ni utaifa gani mwingine 10 unaopatikana mara nyingi zaidi, na idadi yake ya marudio ni ngapi?
3. Ni hoteli gani iliyopitiwa mara nyingi zaidi kwa kila mmoja wa utaifa 10 unaowakilishwa zaidi na wakaguzi?
4. Kuna maoni mangapi kwa kila hoteli (idadi ya marudio ya hoteli) kwenye seti ya data?
5. Ingawa kuna `Average_Score` safu wima kwa kila hoteli kwenye seti ya data, unaweza pia kukokotoa wastani wa alama (kwa kupata wastani wa alama zote za wakaguzi kwenye seti ya data kwa kila hoteli). Ongeza safu wima mpya kwenye dataframe yako yenye kichwa cha safu wima `Calc_Average_Score` yenye wastani huo uliokokotolewa. 
6. Je, kuna hoteli zozote zilizo na (iliyokaribishwa hadi nafasi moja ya desimali) `Average_Score` sawa na `Calc_Average_Score`?
   1. Jaribu kuandika chaguo za kukokotoa za Python zinazopokea Series (safu) kama hoja na kulinganisha thamani, kisha kuchapisha ujumbe pale thamani zinapokuwa hazilingani. Kisha tumia mbinu ya `.apply()` kuchakata kila safu kwa kutumia chaguo za kukokotoa.
7. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Negative_Review` ya “No Negative” 
8. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Positive_Review` ya “No Positive”
9. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Positive_Review` ya “No Positive” **na** `Negative_Review` thamani ya “No Negative”
### Majibu ya msimbo

1. Chapisha *umbo* la dataframe uliyopakia hivi punde (umbo ni idadi ya safu na safu wima)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Kokotoa idadi ya marudio ya utaifa wa wakaguzi:

   1. Kuna thamani ngapi za kipekee kwenye safu wima `Reviewer_Nationality` na ni zipi?
   2. Ni utaifa upi wa mkaguzi unaopatikana mara nyingi zaidi kwenye seti ya data (chapisha nchi na idadi ya maoni)?

   ```python
   # value_counts() creates a Series object that has index and values in this case, the country and the frequency they occur in reviewer nationality
   nationality_freq = df["Reviewer_Nationality"].value_counts()
   print("There are " + str(nationality_freq.size) + " different nationalities")
   # print first and last rows of the Series. Change to nationality_freq.to_string() to print all of the data
   print(nationality_freq) 
   
   There are 227 different nationalities
    United Kingdom               245246
    United States of America      35437
    Australia                     21686
    Ireland                       14827
    United Arab Emirates          10235
                                  ...  
    Comoros                           1
    Palau                             1
    Northern Mariana Islands          1
    Cape Verde                        1
    Guinea                            1
   Name: Reviewer_Nationality, Length: 227, dtype: int64
   ```

   3. Ni utaifa gani mwingine 10 unaopatikana mara nyingi zaidi, na idadi yake ya marudio ni ngapi?

      ```python
      print("The highest frequency reviewer nationality is " + str(nationality_freq.index[0]).strip() + " with " + str(nationality_freq[0]) + " reviews.")
      # Notice there is a leading space on the values, strip() removes that for printing
      # What is the top 10 most common nationalities and their frequencies?
      print("The next 10 highest frequency reviewer nationalities are:")
      print(nationality_freq[1:11].to_string())
      
      The highest frequency reviewer nationality is United Kingdom with 245246 reviews.
      The next 10 highest frequency reviewer nationalities are:
       United States of America     35437
       Australia                    21686
       Ireland                      14827
       United Arab Emirates         10235
       Saudi Arabia                  8951
       Netherlands                   8772
       Switzerland                   8678
       Germany                       7941
       Canada                        7894
       France                        7296
      ```

3. Ni hoteli gani iliyopitiwa mara nyingi zaidi kwa kila mmoja wa utaifa 10 unaowakilishwa zaidi na wakaguzi?

   ```python
   # What was the most frequently reviewed hotel for the top 10 nationalities
   # Normally with pandas you will avoid an explicit loop, but wanted to show creating a new dataframe using criteria (don't do this with large amounts of data because it could be very slow)
   for nat in nationality_freq[:10].index:
      # First, extract all the rows that match the criteria into a new dataframe
      nat_df = df[df["Reviewer_Nationality"] == nat]   
      # Now get the hotel freq
      freq = nat_df["Hotel_Name"].value_counts()
      print("The most reviewed hotel for " + str(nat).strip() + " was " + str(freq.index[0]) + " with " + str(freq[0]) + " reviews.") 
      
   The most reviewed hotel for United Kingdom was Britannia International Hotel Canary Wharf with 3833 reviews.
   The most reviewed hotel for United States of America was Hotel Esther a with 423 reviews.
   The most reviewed hotel for Australia was Park Plaza Westminster Bridge London with 167 reviews.
   The most reviewed hotel for Ireland was Copthorne Tara Hotel London Kensington with 239 reviews.
   The most reviewed hotel for United Arab Emirates was Millennium Hotel London Knightsbridge with 129 reviews.
   The most reviewed hotel for Saudi Arabia was The Cumberland A Guoman Hotel with 142 reviews.
   The most reviewed hotel for Netherlands was Jaz Amsterdam with 97 reviews.
   The most reviewed hotel for Switzerland was Hotel Da Vinci with 97 reviews.
   The most reviewed hotel for Germany was Hotel Da Vinci with 86 reviews.
   The most reviewed hotel for Canada was St James Court A Taj Hotel London with 61 reviews.
   ```

4. Kuna maoni mangapi kwa kila hoteli (idadi ya marudio ya hoteli) kwenye seti ya data?

   ```python
   # First create a new dataframe based on the old one, removing the uneeded columns
   hotel_freq_df = df.drop(["Hotel_Address", "Additional_Number_of_Scoring", "Review_Date", "Average_Score", "Reviewer_Nationality", "Negative_Review", "Review_Total_Negative_Word_Counts", "Positive_Review", "Review_Total_Positive_Word_Counts", "Total_Number_of_Reviews_Reviewer_Has_Given", "Reviewer_Score", "Tags", "days_since_review", "lat", "lng"], axis = 1)
   
   # Group the rows by Hotel_Name, count them and put the result in a new column Total_Reviews_Found
   hotel_freq_df['Total_Reviews_Found'] = hotel_freq_df.groupby('Hotel_Name').transform('count')
   
   # Get rid of all the duplicated rows
   hotel_freq_df = hotel_freq_df.drop_duplicates(subset = ["Hotel_Name"])
   display(hotel_freq_df) 
   ```
   |                 Hotel_Name                 | Total_Number_of_Reviews | Total_Reviews_Found |
   | :----------------------------------------: | :---------------------: | :-----------------: |
   | Britannia International Hotel Canary Wharf |          9086           |        4789         |
   |    Park Plaza Westminster Bridge London    |          12158          |        4169         |
   |   Copthorne Tara Hotel London Kensington   |          7105           |        3578         |
   |                    ...                     |           ...           |         ...         |
   |       Mercure Paris Porte d Orleans        |           110           |         10          |
   |                Hotel Wagner                |           135           |         10          |
   |            Hotel Gallitzinberg             |           173           |          8          |
   
   Huenda umegundua kuwa idadi ya *iliyohesabiwa kwenye seti ya data* matokeo hailingani na thamani iliyo kwenye `Total_Number_of_Reviews`. Haijulikani kama thamani hii kwenye seti ya data inawakilisha jumla ya maoni ambayo hoteli ilikuwa nayo lakini si yote yaliyokusanywa, au kama ilikokotolewa kwa njia nyingine. `Total_Number_of_Reviews` haitumiki kwenye modeli kwa sababu ya kutokuwa na uhakika huku.

5. Ingawa kuna `Average_Score` safu wima kwa kila hoteli kwenye seti ya data, unaweza pia kukokotoa wastani wa alama (kwa kupata wastani wa alama zote za wakaguzi kwenye seti ya data kwa kila hoteli). Ongeza safu wima mpya kwenye dataframe yako yenye kichwa cha safu wima `Calc_Average_Score` yenye wastani huo uliokokotolewa. Chapisha safu wima `Hotel_Name`, `Average_Score`, na `Calc_Average_Score`.

   ```python
   # define a function that takes a row and performs some calculation with it
   def get_difference_review_avg(row):
     return row["Average_Score"] - row["Calc_Average_Score"]
   
   # 'mean' is mathematical word for 'average'
   df['Calc_Average_Score'] = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
   
   # Add a new column with the difference between the two average scores
   df["Average_Score_Difference"] = df.apply(get_difference_review_avg, axis = 1)
   
   # Create a df without all the duplicates of Hotel_Name (so only 1 row per hotel)
   review_scores_df = df.drop_duplicates(subset = ["Hotel_Name"])
   
   # Sort the dataframe to find the lowest and highest average score difference
   review_scores_df = review_scores_df.sort_values(by=["Average_Score_Difference"])
   
   display(review_scores_df[["Average_Score_Difference", "Average_Score", "Calc_Average_Score", "Hotel_Name"]])
   ```

   Huenda pia ukajiuliza kuhusu thamani ya `Average_Score` na kwa nini wakati mwingine hutofautiana na wastani wa alama uliokokotolewa. Kwa kuwa hatuwezi kujua kwa nini baadhi ya thamani zinalingana huku nyingine zikiwa na tofauti, ni salama zaidi katika hali hii kutumia alama za maoni tulizonazo ili kujikokotea wastani wenyewe. Hata hivyo, tofauti hizo kwa kawaida ni ndogo sana. Hizi hapa hoteli zenye tofauti kubwa zaidi kati ya wastani wa seti ya data na wastani uliokokotolewa:

   | Average_Score_Difference | Average_Score | Calc_Average_Score |                                  Hotel_Name |
   | :----------------------: | :-----------: | :----------------: | ------------------------------------------: |
   |           -0.8           |      7.7      |        8.5         |                  Best Western Hotel Astoria |
   |           -0.7           |      8.8      |        9.5         | Hotel Stendhal Place Vend me Paris MGallery |
   |           -0.7           |      7.5      |        8.2         |               Mercure Paris Porte d Orleans |
   |           -0.7           |      7.9      |        8.6         |             Renaissance Paris Vendome Hotel |
   |           -0.5           |      7.0      |        7.5         |                         Hotel Royal Elys es |
   |           ...            |      ...      |        ...         |                                         ... |
   |           0.7            |      7.5      |        6.8         |     Mercure Paris Op ra Faubourg Montmartre |
   |           0.8            |      7.1      |        6.3         |      Holiday Inn Paris Montparnasse Pasteur |
   |           0.9            |      6.8      |        5.9         |                               Villa Eugenie |
   |           0.9            |      8.6      |        7.7         |   MARQUIS Faubourg St Honor Relais Ch teaux |
   |           1.3            |      7.2      |        5.9         |                          Kube Hotel Ice Bar |

   Kwa kuwa hoteli moja tu ina tofauti ya alama inayozidi 1, huenda tunaweza kupuuza tofauti hiyo na kutumia wastani wa alama uliokokotolewa.

6. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Negative_Review` ya “No Negative” 

7. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Positive_Review` ya “No Positive”

8. Kokotoa na uchapishe idadi ya safu zilizo na thamani ya safu wima `Positive_Review` ya “No Positive” **na** `Negative_Review` thamani ya “No Negative”

   ```python
   # with lambdas:
   start = time.time()
   no_negative_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" else False , axis=1)
   print("Number of No Negative reviews: " + str(len(no_negative_reviews[no_negative_reviews == True].index)))
   
   no_positive_reviews = df.apply(lambda x: True if x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of No Positive reviews: " + str(len(no_positive_reviews[no_positive_reviews == True].index)))
   
   both_no_reviews = df.apply(lambda x: True if x['Negative_Review'] == "No Negative" and x['Positive_Review'] == "No Positive" else False , axis=1)
   print("Number of both No Negative and No Positive reviews: " + str(len(both_no_reviews[both_no_reviews == True].index)))
   end = time.time()
   print("Lambdas took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Lambdas took 9.64 seconds
   ```

## Njia nyingine

Njia nyingine ni kuhesabu vipengee bila kutumia Lambdas, na kutumia sum kuhesabu safu:

   ```python
   # without lambdas (using a mixture of notations to show you can use both)
   start = time.time()
   no_negative_reviews = sum(df.Negative_Review == "No Negative")
   print("Number of No Negative reviews: " + str(no_negative_reviews))
   
   no_positive_reviews = sum(df["Positive_Review"] == "No Positive")
   print("Number of No Positive reviews: " + str(no_positive_reviews))
   
   both_no_reviews = sum((df.Negative_Review == "No Negative") & (df.Positive_Review == "No Positive"))
   print("Number of both No Negative and No Positive reviews: " + str(both_no_reviews))
   
   end = time.time()
   print("Sum took " + str(round(end - start, 2)) + " seconds")
   
   Number of No Negative reviews: 127890
   Number of No Positive reviews: 35946
   Number of both No Negative and No Positive reviews: 127
   Sum took 0.19 seconds
   ```

   Huenda umegundua kuwa kuna safu 127 zenye thamani za “No Negative” na “No Positive” katika safu wima `Negative_Review` na `Positive_Review` mtawalia. Hii inamaanisha kuwa mkaguzi aliipa hoteli alama ya namba, lakini akaamua kutoandika maoni chanya wala hasi. Kwa bahati nzuri, safu hizi ni chache (127 kati ya 515738, au 0.02%), kwa hiyo huenda zisiathiri modeli au matokeo yetu kwa mwelekeo wowote mahususi. Hata hivyo, huenda hukutarajia seti ya data ya maoni iwe na safu zisizo na maoni, kwa hiyo inafaa kuchunguza data ili kugundua safu za aina hii.

Sasa kwa kuwa umechunguza seti ya data, katika somo linalofuata utachuja data na kuongeza uchanganuzi wa hisia.

---
## 🚀Changamoto

Somo hili linaonyesha, kama tulivyoona katika masomo yaliyotangulia, umuhimu mkubwa wa kuielewa data yako na kasoro zake kabla ya kufanya shughuli zozote juu yake. Data inayotegemea maandishi hasa inahitaji kuchunguzwa kwa makini. Chunguza seti mbalimbali za data zenye maandishi mengi uone kama unaweza kugundua mambo yanayoweza kuleta upendeleo au kupotosha hisia katika modeli. 

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Mapitio na kujisomea

Chukua [Njia hii ya kujifunza kuhusu NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) ili kugundua zana unazoweza kujaribu unapounda modeli zinazotumia matamshi na maandishi mengi.

## Zoezi 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->