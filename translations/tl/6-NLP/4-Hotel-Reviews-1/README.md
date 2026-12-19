# Pagsusuri ng damdamin gamit ang mga review ng hotel - pagproseso ng data

Sa seksiyong ito, gagamitin mo ang mga teknik mula sa mga naunang aralin para magsagawa ng paunang pagsusuri ng data sa isang malaking dataset. Kapag naunawaan mo na nang mabuti ang gamit ng iba't ibang column, matututuhan mo ang mga sumusunod: 

- kung paano alisin ang mga hindi kailangang column
- kung paano magkalkula ng bagong data batay sa mga umiiral na column
- kung paano i-save ang resultang dataset para magamit sa panghuling hamon

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Panimula

Sa ngayon, natutuhan mo na kung gaano kaiba ang text data sa mga numerikal na uri ng data. Kung isinulat o binigkas ito ng isang tao, maaari itong suriin upang makahanap ng mga pattern at dalas, damdamin at kahulugan. Sa araling ito, haharap ka sa isang totoong dataset at isang tunay na hamon: **[Data ng 515K Review ng Hotel sa Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** at may lisensiyang [CC0: Pampublikong Domain](https://creativecommons.org/publicdomain/zero/1.0/). Kinuha ito mula sa mga pampublikong source ng Booking.com. Si Jiashen Liu ang gumawa ng dataset.

### Paghahanda

Kakailanganin mo ang:

* Kakayahang magpatakbo ng mga .ipynb notebook gamit ang Python 3
* pandas
* NLTK, [na dapat mong i-install nang lokal](https://www.nltk.org/install.html)
* Ang dataset na makukuha sa Kaggle [Data ng 515K Review ng Hotel sa Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Humigit-kumulang 230 MB ito kapag in-unzip. I-download ito sa root `/data` folder na kaugnay ng mga araling NLP na ito.

## Paunang pagsusuri ng data

Ipinapalagay sa hamong ito na gumagawa ka ng bot para magrekomenda ng hotel gamit ang pagsusuri ng damdamin at mga marka sa review ng mga bisita. Kasama sa gagamitin mong dataset ang mga review ng 1493 iba't ibang hotel sa 6 na lungsod. 

Gamit ang Python, isang dataset ng mga review ng hotel, at pagsusuri ng damdamin ng NLTK, malalaman mo ang mga sumusunod:

* Ano ang mga salitang at pariralang pinakamadalas gamitin sa mga review?
* May kaugnayan ba ang mga opisyal na *tag* na naglalarawan sa isang hotel sa mga marka ng review (hal., mas maraming negatibong review ba para sa isang partikular na hotel mula sa  *Pamilyang may maliliit na anak* kaysa sa mga *Nag-iisang biyahero*, na maaaring magpahiwatig na mas angkop ito para sa mga *Nag-iisang biyahero*?)
* 'Sumasang-ayon' ba ang mga marka ng damdamin ng NLTK sa numerikal na marka ng reviewer ng hotel?

#### Dataset

Suriin natin ang dataset na na-download at na-save mo nang lokal. Buksan ang file sa isang editor gaya ng VS Code o maging sa Excel.

Narito ang mga header ng dataset:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Pinangkat ang mga ito rito sa paraang maaaring mas madaling suriin: 
##### Mga column ng hotel

* `Hotel_Name`, `Hotel_Address`, `lat` (latitude), `lng` (longitude)
  * Gamit ang *lat* at *lng* maaari kang gumawa ng mapa gamit ang Python na nagpapakita ng mga lokasyon ng hotel (marahil ay kinukulayan ayon sa mga negatibo at positibong review)
  * Hotel_Address ay hindi gaanong kapaki-pakinabang sa atin, at malamang na papalitan natin iyon ng bansa para mas madaling pagbukud-bukurin at hanapin

**Mga column ng meta-review ng hotel**

* `Average_Score`
  * Ayon sa gumawa ng dataset, ang column na ito ang *Average Score ng hotel, na kinuwenta batay sa pinakabagong komento sa nakalipas na taon*. Kakaiba ang ganitong paraan ng pagkalkula ng marka, ngunit ito ang data na kinuha natin, kaya sa ngayon ay maaari na lamang natin itong tanggapin ayon sa nakasaad. 
  
  ✅ Batay sa iba pang column ng data na ito, may naiisip ka bang ibang paraan para kalkulahin ang average na marka?

* `Total_Number_of_Reviews`
  * Kabuuang bilang ng review na natanggap ng hotel na ito—hindi malinaw (kung hindi magsusulat ng kaunting code) kung tumutukoy ito sa mga review sa dataset.
* `Additional_Number_of_Scoring`
  * Ibig sabihin nito, may ibinigay na marka sa review pero walang isinulat na positibo o negatibong review ang reviewer

**Mga column ng review**

- `Reviewer_Score`
  - Numerikal na value ito na may hindi hihigit sa isang decimal place, na nasa pagitan ng pinakamababa at pinakamataas na value na 2.5 at 10
  - Hindi ipinaliwanag kung bakit 2.5 ang pinakamababang posibleng marka
- `Negative_Review`
  - Kung walang isinulat ang reviewer, lalabas sa field na ito ang "**Walang Negatibo**"
  - Tandaan na maaaring magsulat ang reviewer ng positibong review sa column ng Negative review (hal., "walang masama sa hotel na ito")
- `Review_Total_Negative_Word_Counts`
  - Mas mataas na bilang ng negatibong salita ang nagpapahiwatig ng mas mababang marka (nang hindi sinusuri ang damdamin)
- `Positive_Review`
  - Kung walang isinulat ang reviewer, lalabas sa field na ito ang "**Walang Positibo**"
  - Tandaan na maaaring magsulat ang reviewer ng negatibong review sa column ng Positive review (hal., "wala talagang magandang bagay sa hotel na ito")
- `Review_Total_Positive_Word_Counts`
  - Mas mataas na bilang ng positibong salita ang nagpapahiwatig ng mas mataas na marka (nang hindi sinusuri ang damdamin)
- `Review_Date` at `days_since_review`
  - Maaaring ilapat sa review ang panukat ng pagiging bago o katagalan nito (maaaring hindi kasingtumpak ng mga bago ang mga lumang review dahil nagbago na ang pamunuan ng hotel, nagkaroon ng renobasyon, o nagdagdag ng swimming pool, at iba pa.)
- `Tags`
  - Maiikling paglalarawan ito na maaaring piliin ng reviewer upang ilarawan ang uri ng bisitang siya (hal., mag-isa o pamilya), ang uri ng kuwartong tinuluyan niya, ang tagal ng pananatili, at kung paano isinumite ang review. 
  - Sa kasamaang-palad, may problema sa paggamit ng mga tag na ito. Tingnan ang seksiyon sa ibaba na tumatalakay sa pagiging kapaki-pakinabang ng mga ito

**Mga column ng reviewer**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Maaaring maging salik ito sa isang modelong rekomendasyon; halimbawa, kung matutukoy mo na mas malamang maging negatibo kaysa positibo ang mga reviewer na mas maraming review ang naisulat at umabot na sa daan-daan. Gayunman, hindi tinutukoy ang reviewer ng bawat review gamit ang natatanging code, kaya hindi ito maiuugnay sa isang hanay ng mga review. May 30 reviewer na may 100 o higit pang review, pero mahirap makita kung paano ito makatutulong sa modelong rekomendasyon.
- `Reviewer_Nationality`
  - Maaaring isipin ng ilan na mas malamang magbigay ng positibo o negatibong review ang mga taong may partikular na nasyonalidad dahil sa pambansang pagkiling. Mag-ingat na huwag isama sa mga modelo mo ang ganitong mga pananaw na batay lamang sa anekdota. Mga pambansang (at kung minsan ay panlahi) na estereotipo ang mga ito, at bawat reviewer ay isang indibidwal na sumulat ng review batay sa kanyang karanasan. Maaaring naimpluwensiyahan ito ng maraming salik, gaya ng mga dati niyang pananatili sa hotel, layo ng biyahe, at personal na ugali. Mahirap bigyang-katwiran ang palagay na nasyonalidad niya ang dahilan ng ibinigay niyang marka sa review.

##### Mga halimbawa

| Average na Marka | Kabuuang Bilang ng mga Review | Marka ng Reviewer | Negatibong <br />Review                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positibong Review                 | Mga Tag                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Kasalukuyan itong hindi hotel kundi isang lugar ng konstruksiyon. Mula pa madaling-araw at buong araw ay tinakot ako ng di-katanggap-tanggap na ingay ng konstruksiyon habang nagpapahinga ako matapos ang mahabang biyahe at nagtatrabaho sa kuwarto. Buong araw na nagtatrabaho ang mga tao, hal., gumagamit ng jackhammer sa mga katabing kuwarto. Humiling ako na ilipat ng kuwarto pero walang bakanteng tahimik na kuwarto. Lalo pang lumala ang mga bagay dahil sobra ang siningil sa akin. Nag-check out ako kinagabihan dahil kailangan kong sumakay sa napakaagang flight at nakatanggap ako ng tamang bill. Makalipas ang isang araw, naningil muli ang hotel nang walang pahintulot ko at lumampas pa sa presyong na-book ko. Napakasamang lugar nito. Huwag mong pahirapan ang sarili mo sa pag-book dito | Wala. Napakasamang lugar. Lumayo rito | Biyahe para sa trabaho                                Magkapareha Karaniwang Double Room Nanatili nang 2 gabi |

Gaya ng nakikita mo, hindi naging masaya ang pananatili ng bisitang ito sa hotel. Maganda ang average na marka ng hotel na 7.8 at mayroon itong 1945 review, pero 2.5 ang ibinigay ng reviewer na ito at sumulat siya ng 115 salita tungkol sa pagiging negatibo ng kanyang pananatili. Kung wala siyang isinulat sa Positive_Review column, maaari mong isipin na walang anumang positibo, pero sa kasamaang-palad ay sumulat siya ng 7 salitang babala. Kung binilang lang natin ang mga salita sa halip na unawain ang kahulugan o damdamin ng mga ito, maaaring magkaroon tayo ng maling pagkaunawa sa layunin ng reviewer. Kakaiba at nakalilito ang markang 2.5 na ibinigay niya, dahil kung ganoon kasama ang pananatili niya sa hotel, bakit pa siya nagbigay ng anumang puntos? Kapag sinuri mong mabuti ang dataset, makikita mong 2.5, hindi 0, ang pinakamababang posibleng marka. 10 naman ang pinakamataas na posibleng marka.

##### Mga tag

Gaya ng nabanggit sa itaas, sa unang tingin ay makatuwiran ang ideyang gamitin ang `Tags` upang ikategorya ang data. Sa kasamaang-palad, hindi pare-pareho ang mga tag na ito, kaya maaaring *Isahang kuwarto*, *Kuwartong may dalawang magkahiwalay na kama*, at *Kuwartong may double bed*, ang mga opsyon sa isang hotel, pero sa susunod na hotel ay *Deluxe na Isahang Kuwarto*, *Klasikong Queen Room*, at *Executive King Room*. Maaaring pareho ang ibig sabihin ng mga ito, pero napakaraming pagkakaiba-iba kaya ang mga pagpipilian ay:

1. Subukang gawing iisang pamantayan ang lahat ng termino. Napakahirap nito dahil hindi malinaw kung ano ang dapat na paraan ng pag-convert sa bawat kaso (hal., *Klasikong isahang kuwarto* itinatapat sa *Isahang kuwarto* pero *Superior Queen Room na may Tanawin ng Hardin sa Looban o Tanawin ng Lungsod* ay mas mahirap itapat)

1. Maaari tayong gumamit ng paraang NLP at sukatin ang dalas ng ilang termino gaya ng *Mag-isa*, *Biyaherong Pangnegosyo*, o *Pamilyang may maliliit na anak* ayon sa pagkakagamit ng mga ito sa bawat hotel, at isama iyon sa rekomendasyon  

Karaniwang (ngunit hindi palaging) iisang field ang mga tag na naglalaman ng listahan ng 5 hanggang 6 na value na pinaghihiwalay ng kuwit, na tumutugma sa *Uri ng biyahe*, *Uri ng mga bisita*, *Uri ng kuwarto*, *Bilang ng mga gabi*, at *Uri ng device na ginamit sa pagsusumite ng review*. Gayunman, dahil may ilang reviewer na hindi pinupunan ang bawat field (maaaring may iwan silang blangko), kaya hindi palaging pare-pareho ang pagkakasunod-sunod ng mga value.

Bilang halimbawa, tingnan ang *Uri ng grupo*. May 1025 natatanging posibilidad sa field na ito sa `Tags` column, at sa kasamaang-palad, ilan lamang sa mga ito ang tumutukoy sa isang grupo (ang ilan ay tumutukoy sa uri ng kuwarto, at iba pa). Kung sasalain mo ang mga bumabanggit lamang sa pamilya, maraming resulta ang *Family room* na uri. Kung isasama mo ang terminong *may*, ibig sabihin, bibilangin ang mga value na *Pamilyang may* mas maganda ang mga resulta: mahigit 80,000 sa 515,000 resulta ang naglalaman ng pariralang "Pamilyang may maliliit na anak" o "Pamilyang may mas nakatatandang anak".

Ibig sabihin nito, hindi lubusang walang silbi sa atin ang column ng mga tag, pero kakailanganin itong pagtrabahuhan para maging kapaki-pakinabang.

##### Average na marka ng hotel

May ilang kakaiba o hindi pagkakatugma sa dataset na hindi ko maipaliwanag, pero inilalarawan dito ang mga ito para malaman mo habang ginagawa ang mga modelo mo. Kung malutas mo ito, ipaalam sa amin sa seksiyon ng talakayan!

May mga sumusunod na column ang dataset na may kaugnayan sa average na marka at bilang ng mga review: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Ang nag-iisang hotel na may pinakamaraming review sa dataset na ito ay ang *Britannia International Hotel Canary Wharf* na may 4789 review mula sa 515,000. Pero kung titingnan natin ang value ng `Total_Number_of_Reviews` para sa hotel na ito, 9086 ito. Maaari mong isipin na marami pang marka na walang review, kaya marahil ay dapat nating idagdag ang value ng column `Additional_Number_of_Scoring` . Ang value na iyon ay 2682, at kapag idinagdag ito sa 4789, 7,471 ang makukuha natin—kulang pa rin ng 1615 sa `Total_Number_of_Reviews`. 

Kung kukunin mo ang mga `Average_Score` column, maaari mong isipin na ito ang average ng mga review sa dataset, pero ganito ang paglalarawan sa Kaggle: "*Average Score ng hotel, na kinuwenta batay sa pinakabagong komento sa nakalipas na taon*". Mukhang hindi ito gaanong kapaki-pakinabang, pero maaari nating kalkulahin ang sarili nating average batay sa mga marka ng review sa dataset. Gamit ang parehong hotel bilang halimbawa, 7.1 ang nakasaad na average na marka ng hotel, pero ang kinuwentang marka (average na marka ng reviewer *sa* dataset) ay 6.8. Malapit ito pero hindi pareho, at maaari lamang nating hulaan na nagtaas ng average sa 7.1 ang mga markang ibinigay sa mga `Additional_Number_of_Scoring` review. Sa kasamaang-palad, dahil walang paraan para subukan o patunayan ang pahayag na iyon, mahirap gamitin o pagkatiwalaan ang mga ito `Average_Score`, `Additional_Number_of_Scoring` at `Total_Number_of_Reviews` kapag nakabatay ang mga ito sa data na wala sa atin o tumutukoy rito.

Lalo pang nagpapakomplikado sa mga bagay-bagay, ang hotel na may ikalawang pinakamaraming review ay may kinuwentang average na marka na 8.12, at ang dataset `Average_Score` ay 8.1. Nagkataon lamang ba ang tamang markang ito, o may hindi pagkakatugma sa unang hotel? 

Kung sakaling eksepsiyon ang mga hotel na ito, at marahil ay nagtutugma naman ang karamihan sa mga value (pero may ilan na hindi sa hindi malamang dahilan) susulat tayo sa susunod ng maikling programa upang suriin ang mga value sa dataset at tukuyin kung paano dapat gamitin ang mga ito (o hindi gamitin) ang mga value.

> 🚨 Isang paalala ng pag-iingat
>
> Kapag ginagamit ang dataset na ito, magsusulat ka ng code na nagkakalkula ng isang bagay mula sa teksto nang hindi mo kailangang basahin o suriin mismo ang teksto. Ito ang diwa ng NLP: pagbibigay-kahulugan sa kahulugan o damdamin nang hindi kailangang ipagawa ito sa isang tao. Gayunman, posibleng mabasa mo ang ilan sa mga negatibong review. Hinihimok kitang huwag gawin iyon, dahil hindi naman kailangan. May ilan sa mga ito na katawa-tawa o walang-kaugnayang negatibong review tungkol sa hotel, gaya ng “Hindi maganda ang panahon”—isang bagay na hindi kontrolado ng hotel o, sa katunayan, ng kahit sino. Ngunit may madilim ding bahagi ang ilang review. Minsan, rasista, seksista, o diskriminatoryo batay sa edad ang mga negatibong review. Nakalulungkot ito, ngunit dapat asahan sa isang dataset na kinuha mula sa isang pampublikong website. May mga reviewer na nag-iiwan ng mga review na maaaring kasuklaman mo, hindi ka komportable, o makasama sa iyong damdamin. Mas mabuting hayaang sukatin ng code ang damdamin kaysa basahin mo mismo ang mga ito at malungkot. Gayunman, minorya lamang ang mga nagsusulat ng gayong mga bagay, pero naroroon pa rin ang mga ito. 

## Ehersisyo - Paggalugad ng datos
### I-load ang datos

Sapat na ang biswal na pagsusuri sa datos; ngayon ay magsusulat ka ng code at kukuha ng ilang sagot! Ginagamit sa seksiyong ito ang library na pandas. Ang una mong gawain ay tiyaking kaya mong i-load at basahin ang datos ng CSV. May mabilis na CSV loader ang library na pandas, at inilalagay ang resulta sa isang dataframe, gaya ng mga nakaraang aralin. Mahigit kalahating milyong row ang CSV na ilo-load natin, pero 17 column lamang. Maraming makapangyarihang paraan ang pandas para makipag-ugnayan sa isang dataframe, kabilang ang kakayahang magsagawa ng mga operasyon sa bawat row. 

Mula rito hanggang sa katapusan ng araling ito, magkakaroon ng mga snippet ng code, ilang paliwanag tungkol sa code, at talakayan tungkol sa kahulugan ng mga resulta. Gamitin ang kalakip na _notebook.ipynb_ para sa iyong code.

Magsimula tayo sa paglo-load ng data file na gagamitin mo:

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

Ngayong na-load na ang datos, maaari na tayong magsagawa rito ng ilang operasyon. Panatilihin ang code na ito sa itaas ng iyong programa para sa susunod na bahagi.

## Galugarin ang datos

Sa kasong ito, malinis na *ang datos*, ibig sabihin, handa na itong gamitin at wala itong mga karakter sa ibang wika na maaaring makagulo sa mga algorithm na umaasa lamang sa mga karakter sa Ingles. 

✅ Maaaring kailanganin mong gumamit ng datos na nangangailangan ng paunang pagproseso para maihanda ang format nito bago ilapat ang mga teknik ng NLP, pero hindi sa pagkakataong ito. Kung kinailangan mo itong gawin, paano mo hahawakan ang mga karakter na hindi Ingles?

Maglaan ng sandali para tiyaking kapag na-load na ang datos, kaya mo itong galugarin gamit ang code. Napakadaling gustuhing magtuon sa mga `Negative_Review` at `Positive_Review` na mga kolum. Puno ang mga ito ng natural na teksto na ipoproseso ng iyong mga algorithm ng NLP. Pero teka! Bago ka dumiretso sa NLP at pagsusuri ng damdamin, sundin muna ang code sa ibaba para alamin kung tumutugma ang mga halagang nasa dataset sa mga halagang kinukuwenta mo gamit ang pandas.

## Mga operasyon sa dataframe

Ang unang gawain sa araling ito ay tiyaking tama ang mga sumusunod na pahayag sa pamamagitan ng pagsulat ng code na sumusuri sa dataframe (nang hindi ito binabago).

> Gaya ng maraming gawain sa programming, may ilang paraan para matapos ito, pero magandang payo na piliin ang pinakasimple at pinakamadaling paraan, lalo na kung mas madali mo itong mauunawaan kapag binalikan mo ang code sa hinaharap. Para sa mga dataframe, may komprehensibong API na kadalasang may mahusay na paraan para gawin ang gusto mo.

Ituring ang mga sumusunod na tanong bilang mga gawain sa pagko-code at subukang sagutin ang mga ito nang hindi tinitingnan ang solusyon. 

1. I-print ang *hugis* ng dataframe na kaka-load mo lang (ang hugis ay ang bilang ng mga row at column)
2. Kuwentahin ang dalas ng mga nasyonalidad ng mga reviewer:
   1. Ilang magkakaibang halaga ang nasa column na `Reviewer_Nationality` at anu-ano ang mga ito?
   2. Aling nasyonalidad ng reviewer ang pinakakaraniwan sa dataset (i-print ang bansa at bilang ng mga review)?
   3. Ano ang susunod na 10 pinakakaraniwang nasyonalidad, at ano ang bilang ng mga ito?
3. Aling hotel ang may pinakamaraming review para sa bawat isa sa 10 pinakakaraniwang nasyonalidad ng mga reviewer?
4. Ilang review ang mayroon para sa bawat hotel (bilang ng mga review ng hotel) sa dataset?
5. Bagama't may `Average_Score` column para sa bawat hotel sa dataset, maaari mo ring kuwentahin ang isang karaniwang marka (sa pamamagitan ng pagkuha ng average ng lahat ng marka ng mga reviewer sa dataset para sa bawat hotel). Magdagdag ng bagong column sa iyong dataframe na may header na `Calc_Average_Score` na naglalaman ng nakuwentang average na iyon. 
6. Mayroon bang mga hotel na magkapareho ang (ni-round sa 1 decimal place) `Average_Score` at `Calc_Average_Score`?
   1. Subukang magsulat ng Python function na tumatanggap ng Series (row) bilang argumento at naghahambing sa mga halaga, at nagpi-print ng mensahe kapag hindi magkapantay ang mga ito. Pagkatapos, gamitin ang paraang `.apply()` ito para iproseso ang bawat row gamit ang function.
7. Kuwentahin at i-print kung ilang row ang may halagang `Negative_Review` "No Negative" sa column 
8. Kuwentahin at i-print kung ilang row ang may halagang `Positive_Review` "No Positive" sa column
9. Kuwentahin at i-print kung ilang row ang may halagang `Positive_Review` "No Positive" sa column **at** `Negative_Review` "No Negative" sa column
### Mga sagot sa code

1. I-print ang *hugis* ng dataframe na kaka-load mo lang (ang hugis ay ang bilang ng mga row at column)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Kuwentahin ang dalas ng mga nasyonalidad ng mga reviewer:

   1. Ilang magkakaibang halaga ang nasa column na `Reviewer_Nationality` at anu-ano ang mga ito?
   2. Aling nasyonalidad ng reviewer ang pinakakaraniwan sa dataset (i-print ang bansa at bilang ng mga review)?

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

   3. Ano ang susunod na 10 pinakakaraniwang nasyonalidad, at ano ang bilang ng mga ito?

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

3. Aling hotel ang may pinakamaraming review para sa bawat isa sa 10 pinakakaraniwang nasyonalidad ng mga reviewer?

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

4. Ilang review ang mayroon para sa bawat hotel (bilang ng mga review ng hotel) sa dataset?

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
   
   Maaaring mapansin mong ang bilang na *nasa dataset* ng mga review ay hindi tumutugma sa halagang nasa `Total_Number_of_Reviews`. Hindi malinaw kung kinakatawan ng halagang ito sa dataset ang kabuuang bilang ng mga review ng hotel na iyon kahit hindi lahat ay nakuha, o kung ibang pagkukuwenta ito. `Total_Number_of_Reviews` Dahil dito, hindi ginagamit ang

5. Bagama't may `Average_Score` column para sa bawat hotel sa dataset, maaari mo ring kuwentahin ang isang karaniwang marka (sa pamamagitan ng pagkuha ng average ng lahat ng marka ng mga reviewer sa dataset para sa bawat hotel). Magdagdag ng bagong column sa iyong dataframe na may header na `Calc_Average_Score` na naglalaman ng nakuwentang average na iyon. I-print ang mga column na `Hotel_Name`, `Average_Score`at `Calc_Average_Score`.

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

   Maaari mo ring itanong kung bakit minsan ay naiiba ang halagang `Average_Score` at sa nakuwentang average na marka. Hindi natin malalaman kung bakit nagtutugma ang ilan sa mga halaga pero may pagkakaiba ang iba, kaya pinakaligtas sa kasong ito na gamitin ang mga marka ng review na mayroon tayo para tayo mismo ang magkalkula ng average. Gayunman, karaniwang napakaliit ng mga pagkakaiba. Narito ang mga hotel na may pinakamalaking paglihis sa pagitan ng average ng dataset at ng nakuwentang average:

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

   Dahil iisang hotel lang ang may pagkakaiba sa marka na higit sa 1, malamang na maaari nating balewalain ang pagkakaibang ito at gamitin ang nakuwentang average na marka.

6. Kuwentahin at i-print kung ilang row ang may halagang `Negative_Review` "No Negative" sa column 

7. Kuwentahin at i-print kung ilang row ang may halagang `Positive_Review` "No Positive" sa column

8. Kuwentahin at i-print kung ilang row ang may halagang `Positive_Review` "No Positive" sa column **at** `Negative_Review` "No Negative" sa column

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

## Isa pang paraan

Isa pang paraan para magbilang ng mga item nang walang Lambda ay gamitin ang sum para bilangin ang mga row:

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

   Maaaring napansin mong may 127 row na parehong may halagang "No Negative" at "No Positive" sa mga column na `Negative_Review` at `Positive_Review` ayon sa pagkakasunod. Ibig sabihin, nagbigay ang reviewer ng numerikal na marka sa hotel pero hindi siya sumulat ng positibo o negatibong review. Mabuti na lang at kakaunti lamang ang mga row na ito (127 sa 515738, o 0.02%), kaya malamang na hindi nito babaluktutin ang ating modelo o mga resulta sa anumang partikular na direksiyon. Maaaring hindi mo inaasahan na magkakaroon ng mga row na walang review sa isang dataset ng mga review, kaya sulit na galugarin ang datos para matuklasan ang mga ganitong row.

Ngayong nagalugad mo na ang dataset, sasalain mo ang datos at magdaragdag ng pagsusuri ng damdamin sa susunod na aralin.

---
## 🚀Hamon

Ipinakikita ng araling ito, gaya ng nakita natin sa mga nakaraang aralin, kung gaano kahalaga ang lubos na pag-unawa sa iyong datos at sa mga kapintasan nito bago magsagawa ng mga operasyon dito. Lalo nang kailangang suriing mabuti ang datos na batay sa teksto. Siyasatin ang iba't ibang dataset na maraming teksto at tingnan kung may matutuklasan kang mga bagay na maaaring magdulot ng pagkiling o magbaluktot sa damdaming ipinahihiwatig ng modelo. 

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Pagrepaso at Sariling Pag-aaral

Sundan ang [Learning Path na ito tungkol sa NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) para tumuklas ng mga tool na maaari mong subukan sa pagbuo ng mga modelong gumagamit ng pananalita at maraming teksto.

## Takdang-aralin 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->