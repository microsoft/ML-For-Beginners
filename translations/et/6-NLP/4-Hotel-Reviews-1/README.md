# Sentimentianalüüs hotelliarvustuste põhjal – andmete töötlemine

Selles jaotises kasutate eelmistes õppetundides õpitud võtteid suure andmestiku uurivaks andmeanalüüsiks. Kui olete veergude kasulikkusest hea ülevaate saanud, saate teada: 

- kuidas eemaldada mittevajalikud veerud
- kuidas arvutada olemasolevate veergude põhjal uusi andmeid
- kuidas salvestada saadud andmestik viimases väljakutses kasutamiseks

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Sissejuhatus

Olete seni õppinud, et tekstandmed erinevad arvandmetest üsna palju. Kui tegemist on inimese kirjutatud või öeldud tekstiga, saab seda analüüsida mustrite, sageduste, sentimentide ja tähenduse leidmiseks. Selles õppetunnis tutvute päris andmestikuga ja lahendate päris väljakutse: **[515 000 Euroopa hotelli arvustust](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** ning sellele kehtib [CC0: üldkasutatav litsents](https://creativecommons.org/publicdomain/zero/1.0/). Andmed kraabiti kokku Booking.com-i avalikest allikatest. Andmestiku looja oli Jiashen Liu.

### Ettevalmistus

Teil läheb vaja:

* Võimalust käitada Python 3-ga .ipynb-märkmikke
* pandas
* NLTK-d, [mille peaksite kohalikku keskkonda installima](https://www.nltk.org/install.html)
* Kaggle'is saadaolevat andmestikku [515 000 Euroopa hotelli arvustust](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Pakkimata kujul on selle suurus umbes 230 MB. Laadige see alla NLP-õppetundidega seotud juurkausta `/data` .

## Uuriv andmeanalüüs

Selle väljakutse eelduseks on, et loote sentimentianalüüsi ja külastajate arvustuste hinnete abil hotelli soovitusroboti. Kasutatav andmestik sisaldab 1493 eri hotelli arvustusi kuues linnas. 

Pythoni, hotelliarvustuste andmestiku ja NLTK sentimentianalüüsi abil saate teada:

* Milliseid sõnu ja fraase arvustustes kõige sagedamini kasutatakse?
* Kas hotelli kirjeldavad ametlikud *sildid* on arvustuste hinnetega korrelatsioonis (nt kas teatud hotelli negatiivsemad arvustused pärinevad sagedamini  *väikeste lastega peredelt* kui *üksi reisijatelt*, mis võib viidata sellele, et hotell sobib paremini *üksi reisijatele*?)
* Kas NLTK sentimentihinded on hotelliarvustajate antud numbriliste hinnetega kooskõlas?

#### Andmestik

Uurime allalaaditud ja kohalikku keskkonda salvestatud andmestikku. Avage fail redaktoris, näiteks VS Code'is või Excelis.

Andmestiku päised on järgmised:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Siin on need rühmitatud viisil, mis võib muuta nende uurimise lihtsamaks: 
##### Hotelli veerud

* `Hotel_Name`, `Hotel_Address`, `lat` (laiuskraad), `lng` (pikkuskraad)
  * Kasutades *lat* ja *lng* saate Pythoniga joonistada kaardi, kus on näha hotellide asukohad (ja värvida need negatiivsete ning positiivsete arvustuste põhjal)
  * Hotel_Address ei tundu meile kuigi kasulik ning asendame selle ilmselt riigiga, et sortimine ja otsimine oleks lihtsam

**Hotelli meta-arvustuste veerud**

* `Average_Score`
  * Andmestiku looja sõnul on see veerg *hotelli keskmine hinne, mis arvutatakse viimase aasta värskeima kommentaari põhjal*. Selline hinde arvutamise viis tundub ebatavaline, kuid andmed kraabiti sel viisil kokku, seega võime seda praegu sellisena võtta. 
  
  ✅ Kas suudate selle andmestiku teiste veergude põhjal välja mõelda veel ühe viisi keskmise hinde arvutamiseks?

* `Total_Number_of_Reviews`
  * Selle hotelli saadud arvustuste koguarv – pole selge, (kui just koodi ei kirjuta,) kas see viitab andmestikus olevatele arvustustele.
* `Additional_Number_of_Scoring`
  * See tähendab, et hinne anti, kuid arvustaja ei kirjutanud ei positiivset ega negatiivset arvustust

**Arvustuse veerud**

- `Reviewer_Score`
  - See on arvväärtus, millel on maksimaalselt üks komakoht ning mis jääb miinimum- ja maksimumväärtuse 2.5 ja 10 vahele
  - Ei selgitata, miks on väikseim võimalik hinne 2.5
- `Negative_Review`
  - Kui arvustaja midagi ei kirjutanud, on selle välja väärtus "**Negatiivset pole**"
  - Pange tähele, et arvustaja võib kirjutada negatiivse arvustuse veergu positiivse arvustuse (nt „selles hotellis pole midagi halba”)
- `Review_Total_Negative_Word_Counts`
  - Suurem negatiivsete sõnade arv viitab madalamale hindele (sentimentaalsust kontrollimata)
- `Positive_Review`
  - Kui arvustaja midagi ei kirjutanud, on selle välja väärtus "**Positiivset pole**"
  - Pange tähele, et arvustaja võib kirjutada positiivse arvustuse veergu negatiivse arvustuse (nt „selles hotellis pole üldse midagi head”)
- `Review_Total_Positive_Word_Counts`
  - Suurem positiivsete sõnade arv viitab kõrgemale hindele (sentimentaalsust kontrollimata)
- `Review_Date` ja `days_since_review`
  - Arvustusele võib rakendada värskuse või vananemise mõõdikut (vanemad arvustused ei pruugi olla sama täpsed kui uuemad, sest hotelli juhtkond võib olla vahetunud, tehtud võib olla remont või lisatud bassein jne)
- `Tags`
  - Need on lühikesed kirjeldused, mille arvustaja võib valida, et kirjeldada, milline külastaja ta oli (nt üksi reisija või pere), millist tüüpi tuba tal oli, kui kaua ta peatus ja kuidas arvustus esitati. 
  - Kahjuks on nende siltide kasutamine problemaatiline. Vaadake allolevat jaotist, kus käsitletakse nende kasulikkust

**Arvustaja veerud**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - See võib olla soovitusmudelis üks tegur. Näiteks võiksite kindlaks teha, kas arvustajad, kes on kirjutanud sadu arvustusi, kalduvad sagedamini andma negatiivseid kui positiivseid hinnanguid. Konkreetse arvustuse kirjutajat ei tähistata aga kordumatu koodiga, mistõttu ei saa teda arvustuste kogumiga seostada. Vähemalt 100 arvustust on kirjutanud 30 arvustajat, kuid on raske näha, kuidas see saaks soovitusmudelit aidata.
- `Reviewer_Nationality`
  - Mõni võib arvata, et teatud rahvustest inimesed annavad rahvusliku kalduvuse tõttu tõenäolisemalt positiivse või negatiivse arvustuse. Olge ettevaatlik, et te ei lisaks oma mudelitesse selliseid anekdootlikke seisukohti. Need on rahvuslikud (ja mõnikord rassilised) stereotüübid ning iga arvustaja oli isik, kes kirjutas arvustuse oma kogemuse põhjal. Seda võisid mõjutada paljud asjaolud, näiteks varasemad hotellis peatumised, läbitud vahemaa ja isiklik temperament. Raske on põhjendada väidet, et arvustuse hinde määras arvustaja rahvus.

##### Näited

| Keskmine hinne | Arvustuste koguarv | Arvustaja hinne | Negatiivne <br />arvustus                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Positiivne arvustus                 | Sildid                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | See pole praegu hotell, vaid ehitusplats. Mind terroriseeris varahommikust alates ja kogu päeva vastuvõetamatu ehitusmüra, kui puhkasin pärast pikka reisi ja töötasin toas. Inimesed töötasid terve päeva, näiteks naabertubades tungraudvasaratega. Palusin tuba vahetada, kuid ühtegi vaikset tuba polnud saadaval. Asja tegi hullemaks see, et minult küsiti liiga palju raha. Lahkusin õhtul, sest pidin väga varasele lennule minema, ja sain asjakohase arve. Päev hiljem võttis hotell minu nõusolekuta veel ühe summa, mis ületas broneeritud hinna. See on kohutav koht. Ärge karistage end siin broneerides | Mitte midagi. Kohutav koht. Hoidke eemale | Ärireis                                Paar, standardne kaheinimesetuba  Peatus 2 ööd |

Nagu näete, ei olnud see külastaja hotellis viibimisega rahul. Hotelli keskmine hinne on hea – 7.8 – ning sellel on 1945 arvustust, kuid see arvustaja andis hindeks 2.5 ja kirjutas 115 sõna sellest, kui negatiivne tema peatumine oli. Kui ta poleks midagi kirjutanud Positive_Review veergu, võiks arvata, et midagi positiivset polnud, kuid paraku kirjutas ta seitse hoiatavat sõna. Kui loeksime sõnade tähenduse või sentimenti asemel lihtsalt sõnu, võiksime arvustaja kavatsusest saada moonutatud pildi. Kummalisel kombel tekitab segadust tema hinne 2.5: kui hotellis viibimine oli nii halb, miks ta üldse punkte andis? Andmestikku tähelepanelikult uurides näete, et väikseim võimalik hinne on 2.5, mitte 0. Suurim võimalik hinne on 10.

##### Sildid

Nagu eespool mainitud, tundub esmapilgul andmete kategoriseerimine `Tags` abil mõistlik. Kahjuks pole need sildid standardiseeritud, mis tähendab, et ühe hotelli puhul võivad valikud olla näiteks *ühekohaline tuba*, *kahe eraldi voodiga tuba*, ja *kaheinimesetuba*, aga järgmises hotellis võivad need olla *deluxe-klassi ühekohaline tuba*, *klassikaline queen-tuba*, ja *executive-klassi king-tuba*. Need võivad tähistada samu asju, kuid variante on nii palju, et valida tuleb järgmiste võimaluste vahel:

1. Püüda kõik terminid ühtseks standardiks teisendada. See on väga keeruline, sest pole selge, milline teisendustee igal juhul valida (nt *klassikaline ühekohaline tuba* vastab väärtusele *ühekohaline tuba* aga *õueaiavaatega või linnavaatega superior-klassi queen-tuba* on palju keerulisem teisendada)

1. Võime kasutada NLP-lähenemist ja mõõta teatud terminite sagedust, näiteks *üksi reisija*, *ärireisija*, või *väikeste lastega pere* iga hotelli puhul ning võtta selle soovituses arvesse  

Sildid on tavaliselt (kuid mitte alati) üks väli, mis sisaldab viie kuni kuue komadega eraldatud väärtuse loendit, mis vastavad järgmistele kategooriatele: *reisi tüüp*, *külastajate tüüp*, *toa tüüp*, *ööde arv*, ja *seadme tüüp, millega arvustus esitati*. Kuna aga osa arvustajaid ei täida kõiki välju (võivad nad mõne tühjaks jätta), ei ole väärtused alati samas järjekorras.

Võtame näiteks *rühma tüübi*. Sellel väljal on veerus 1025 kordumatut võimalust `Tags` , millest kahjuks viitavad rühmale vaid mõned (osa kirjeldab näiteks toatüüpi). Kui filtreerite ainult need, kus mainitakse peret, on tulemustes palju *peretubade* tüüpi tulemusi. Kui lisate termini *koos*, ehk loete kokku väärtused *perega* , on tulemused paremad: enam kui 80 000 tulemusest 515 000-st sisaldab fraasi „väikeste lastega pere” või „vanemate lastega pere”.

See tähendab, et siltide veerg pole meile täiesti kasutu, kuid selle kasulikuks muutmiseks tuleb veidi tööd teha.

##### Hotellide keskmine hinne

Andmestikus on mitmeid veidrusi või lahknevusi, mida ma ei suuda selgitada. Toon need siin välja, et oleksite neist mudeleid koostades teadlik. Kui leiate selgituse, andke sellest arutelude jaotises teada!

Andmestikus on järgmised veerud, mis seostuvad keskmise hinde ja arvustuste arvuga: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Selles andmestikus kõige rohkem arvustusi saanud hotell on *Britannia International Hotel Canary Wharf* sellel on 515 000 arvustusest 4789. Kui aga vaatame selle hotelli `Total_Number_of_Reviews` väärtust, on see 9086. Võiksite oletada, et ilma arvustuseta hindeid on palju rohkem, nii et ehk peaksime lisama veeru `Additional_Number_of_Scoring` väärtuse. See väärtus on 2682 ning selle liitmisel 4789-ga saame 7471, mis jääb siiski 1615 võrra alla `Total_Number_of_Reviews`. 

Kui võtate arvesse `Average_Score` veerge, võiksite oletada, et see on andmestikus olevate arvustuste keskmine hinne, kuid Kaggle'i kirjelduses öeldakse "*Hotelli keskmine hinne, mis arvutatakse viimase aasta värskeima kommentaari põhjal*". See ei tundu kuigi kasulik, kuid saame ise arvutada andmestiku arvustushinnete põhjal keskmise. Kui kasutada sama hotelli näitena, on hotelli keskmiseks hindeks märgitud 7.1, kuid arvutatud hinne (arvustajate keskmine hinne *on* andmestikus) 6.8. See on lähedane, kuid mitte sama väärtus; saame vaid oletada, et `Additional_Number_of_Scoring` arvustused tõstsid keskmise 7.1-ni. Kahjuks on seda väidet võimatu kontrollida või tõestada, mistõttu on seda raske kasutada või usaldada `Average_Score`, `Additional_Number_of_Scoring` ja `Total_Number_of_Reviews` kui need põhinevad andmetel, mida meil pole, või viitavad neile.

Asja muudab veelgi keerulisemaks see, et arvustuste arvult teise hotelli arvutatud keskmine hinne on 8.12 ja andmestikus `Average_Score` on 8.1. Kas see õige hinne on kokkusattumus või on esimese hotelli puhul lahknevus? 

Eeldades, et need hotellid võivad olla erandid ja et enamik väärtusi langeb kokku (aga mõned mingil põhjusel mitte) kirjutame järgmisena lühikese programmi, et uurida andmestiku väärtusi ja teha kindlaks, kuidas neid õigesti kasutada (või mitte kasutada) .

> 🚨 Ettevaatust
>
> Selle andmestikuga töötades kirjutad koodi, mis arvutab tekstist midagi, ilma et peaksid teksti ise lugema või analüüsima. See ongi NLP olemus: tähenduse või meelsuse tõlgendamine ilma inimese abita. Siiski võid mõnda negatiivset arvustust lugeda. Soovitan seda mitte teha, sest sa ei pea seda tegema. Mõned arvustused on tobedad või hotelliga seostumatult negatiivsed, näiteks „Ilm polnud suurem asi“ – midagi, mida hotell ega tegelikult keegi teine kontrollida ei saa. Mõnes arvustuses on aga ka varjukülg. Vahel on negatiivsed arvustused rassistlikud, seksistlikud või vanusel põhineva eelarvamusega. See on kahetsusväärne, kuid avalikult veebisaidilt kogutud andmestiku puhul ootuspärane. Mõned arvustajad jätavad arvustusi, mida võiksid pidada maitsetuks, ebamugavaks või häirivaks. Parem on lasta koodil meelsust hinnata, kui neid ise lugeda ja endast välja minna. Samas kirjutab selliseid asju vaid väike osa arvustajatest, kuid neid leidub siiski. 

## Harjutus – andmetega tutvumine
### Andmete laadimine

Andmete visuaalsest uurimisest piisab; nüüd kirjutad koodi ja saad mõned vastused! Selles osas kasutatakse pandas-teeki. Esimene ülesanne on veenduda, et suudad CSV-andmeid laadida ja lugeda. Pandas-teegis on kiire CSV-laadija, mis paigutab tulemuse andmeraami, nagu eelmistes õppetundides. Laaditavas CSV-failis on üle poole miljoni rea, kuid ainult 17 veergu. Pandas pakub andmeraamiga töötamiseks palju võimsaid võimalusi, sealhulgas võimalust teha toiminguid igal real. 

Alates sellest õppetunnist leiad koodinäiteid, selgitusi koodi kohta ning arutelu tulemuste tähenduse üle. Kasuta kaasasolevat _notebook.ipynb_ oma koodi jaoks.

Alustame kasutatava andmefaili laadimisest:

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

Nüüd, kui andmed on laaditud, saame nendega toiminguid teha. Jäta see kood järgmiseks osaks oma programmi algusesse.

## Tutvu andmetega

Antud juhul on andmed juba *puhastatud*, ehk kasutamiseks valmis ning neis pole muukeelseid märke, mis võiksid ainult ingliskeelseid märke eeldavad algoritmid segadusse ajada. 

✅ Võimalik, et pead töötlema andmeid, mis vajavad enne NLP-tehnikate rakendamist esmast vormindamist, kuid seekord mitte. Kui peaksid seda tegema, kuidas käsitleksid mitte-ingliskeelseid märke?

Võta hetk ja veendu, et pärast andmete laadimist saad neid koodi abil uurida. On väga lihtne keskenduda `Negative_Review` ja `Positive_Review` veergudele. Need sisaldavad NLP-algoritmide töödeldavat loomulikku teksti. Aga oota! Enne NLP ja meelsuse juurde asumist järgi allolevat koodi, et kontrollida, kas andmestikus esitatud väärtused vastavad pandasiga arvutatud väärtustele.

## Andmeraamiga tehtavad toimingud

Selle õppetunni esimene ülesanne on kontrollida, kas järgmised väited peavad paika. Kirjuta selleks kood, mis uurib andmeraami (seda muutmata).

> Nagu paljude programmeerimisülesannete puhul, on ka siin mitu lahendusviisi, kuid hea tava on valida võimalikult lihtne ja arusaadav viis, eriti kui see aitab sul hiljem koodi juurde tagasi tulles sellest hõlpsamini aru saada. Andmeraamide jaoks on põhjalik API, millest leiab sageli tõhusa viisi soovitud tulemuse saavutamiseks.

Käsitle järgmisi küsimusi kodeerimisülesannetena ja proovi neile vastata lahendust vaatamata. 

1. Väljasta andmeraami *shape* mille just laadisid (shape näitab ridade ja veergude arvu)
2. Arvuta arvustajate rahvuste sagedusjaotus:
   1. Kui palju on veeru `Reviewer_Nationality` erinevaid väärtusi ja mis need on?
   2. Milline arvustaja rahvus on andmestikus kõige levinum (väljasta riik ja arvustuste arv)?
   3. Millised on sageduselt järgmised 10 rahvust ja nende esinemissagedused?
3. Millist hotelli arvustati kõige sagedamini iga kümne enim esindatud arvustajate rahvuse seas?
4. Mitu arvustust on iga hotelli kohta (hotelli arvustuste arv) andmestikus?
5. Kuigi andmestikus on iga hotelli kohta `Average_Score` veerg, saad arvutada ka keskmise punktisumma (võttes iga hotelli puhul andmestikus kõigi arvustajate punktisummade keskmise). Lisa andmeraamile uus veerg pealkirjaga `Calc_Average_Score` ja salvesta sinna arvutatud keskmine. 
6. Kas mõnel hotellil on sama (ümardatuna ühe komakohani) `Average_Score` ja `Calc_Average_Score`?
   1. Proovi kirjutada Pythoni funktsioon, mis võtab argumendiks Seriesi (rea) argumendina ning võrdleb väärtusi ja väljastab teate, kui need pole võrdsed. Seejärel kasuta `.apply()` meetodit, et rakendada funktsiooni igale reale.
7. Arvuta ja väljasta, mitmel real on veeru `Negative_Review` väärtuseks „No Negative“ 
8. Arvuta ja väljasta, mitmel real on veeru `Positive_Review` väärtuseks „No Positive“
9. Arvuta ja väljasta, mitmel real on veeru `Positive_Review` väärtuseks „No Positive“ **ja** `Negative_Review` väärtuseks „No Negative“
### Koodi vastused

1. Väljasta andmeraami *shape* mille just laadisid (shape näitab ridade ja veergude arvu)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Arvuta arvustajate rahvuste sagedusjaotus:

   1. Kui palju on veeru `Reviewer_Nationality` erinevaid väärtusi ja mis need on?
   2. Milline arvustaja rahvus on andmestikus kõige levinum (väljasta riik ja arvustuste arv)?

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

   3. Millised on sageduselt järgmised 10 rahvust ja nende esinemissagedused?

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

3. Millist hotelli arvustati kõige sagedamini iga kümne enim esindatud arvustajate rahvuse seas?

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

4. Mitu arvustust on iga hotelli kohta (hotelli arvustuste arv) andmestikus?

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
   
   Võid märgata, et andmestikus *loendatud* tulemused ei vasta väärtusele `Total_Number_of_Reviews`. Pole selge, kas andmestiku väärtus tähistas hotelli arvustuste koguarvu, millest kõiki ei kogutud, või saadi see mõne muu arvutusega. `Total_Number_of_Reviews` seda ei kasutata mudelis, sest selle tähendus pole selge.

5. Kuigi andmestikus on iga hotelli kohta `Average_Score` veerg, saad arvutada ka keskmise punktisumma (võttes iga hotelli puhul andmestikus kõigi arvustajate punktisummade keskmise). Lisa andmeraamile uus veerg pealkirjaga `Calc_Average_Score` ja salvesta sinna arvutatud keskmine. Väljasta veerud `Hotel_Name`, `Average_Score`ja `Calc_Average_Score`.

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

   Võid ka mõelda, miks `Average_Score` väärtus erineb mõnikord arvutatud keskmisest punktisummast. Kuna me ei tea, miks mõned väärtused langevad kokku, aga teised erinevad, on kõige kindlam arvutada keskmine ise meie käsutuses olevate arvustuste punktisummade põhjal. Erinevused on tavaliselt väga väikesed. Siin on hotellid, mille andmestiku keskmine ja arvutatud keskmine erinevad kõige rohkem:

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

   Kuna ainult ühe hotelli punktisumma erinevus on suurem kui 1, võime selle erinevuse tõenäoliselt kõrvale jätta ja kasutada arvutatud keskmist punktisummat.

6. Arvuta ja väljasta, mitmel real on veeru `Negative_Review` väärtuseks „No Negative“ 

7. Arvuta ja väljasta, mitmel real on veeru `Positive_Review` väärtuseks „No Positive“

8. Arvuta ja väljasta, mitmel real on veeru `Positive_Review` väärtuseks „No Positive“ **ja** `Negative_Review` väärtuseks „No Negative“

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

## Teine võimalus

Teine võimalus: loenda üksused ilma lambda-funktsioonideta ja kasuta ridade loendamiseks sum-i:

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

   Võib-olla märkasid, et 127 real on veergude väärtused nii „No Negative“ kui ka „No Positive“ `Negative_Review` ja `Positive_Review` vastavalt. See tähendab, et arvustaja andis hotellile numbrilise punktisumma, kuid ei kirjutanud positiivset ega negatiivset arvustust. Õnneks on selliseid ridu vähe (127 rida 515738-st ehk 0,02%), nii et see ei tohiks meie mudelit ega tulemusi kummaski suunas märkimisväärselt kallutada. Arvustuste andmestikus võib aga olla ootamatu leida ridu, kus arvustust polegi, mistõttu tasub andmeid uurida, et sellised read avastada.

Nüüd, kui oled andmestikuga tutvunud, filtreerid järgmises õppetunnis andmeid ja lisad meelsusanalüüsi.

---
## 🚀 Väljakutse

Nagu nägime eelmistes õppetundides, näitab see õppetund, kui oluline on andmeid ja nende iseärasusi enne nendega toimingute tegemist põhjalikult mõista. Eriti hoolikalt tuleb uurida tekstipõhiseid andmeid. Uuri mitmesuguseid tekstirohkeid andmestikke ja vaata, kas leiad kohti, mis võivad mudelis kallutatust või moonutatud meelsust põhjustada. 

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Kordamine ja iseseisev õpe

Läbi [see NLP õpitee](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) et leida tööriistu, mida kõne- ja tekstirohkete mudelite loomisel proovida.

## Ülesanne 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->