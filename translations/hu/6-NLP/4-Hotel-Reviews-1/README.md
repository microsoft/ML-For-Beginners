# Hangulatelemzés szállodai értékelések alapján – az adatok feldolgozása

Ebben a részben az előző leckékben megismert technikákat használod egy nagy adathalmaz feltáró adatelemzéséhez. Miután megismerted az egyes oszlopok hasznosságát, megtanulod: 

- hogyan távolítsd el a szükségtelen oszlopokat
- hogyan számíts ki új adatokat a meglévő oszlopok alapján
- hogyan mentsd el az eredményül kapott adathalmazt a záró kihíváshoz

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Bevezetés

Eddig megtanultad, hogy a szöveges adatok egészen mások, mint a számadatok. Az ember által írt vagy kimondott szöveg elemezhető minták és gyakoriságok, hangulat és jelentés keresésére. Ebben a leckében egy valódi adathalmazzal és egy valódi kihívással ismerkedsz meg: **[515 ezer európai szállodai értékelés adatai](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** és [CC0: közkincs licenc](https://creativecommons.org/publicdomain/zero/1.0/)alatt érhető el. A Booking.com nyilvános forrásaiból gyűjtötték össze. Az adathalmaz készítője Jiashen Liu.

### Előkészületek

Szükséged lesz:

* a .ipynb jegyzetfüzetek Python 3-mal való futtatásának lehetőségére
* a pandasra
* az NLTK-ra, [amelyet helyben kell telepítened](https://www.nltk.org/install.html)
* a Kaggle-ről elérhető adathalmazra [515 ezer európai szállodai értékelés adatai](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Kicsomagolva körülbelül 230 MB. Töltsd le a `/data` mappába, amely az NLP-leckék gyökérmappája.

## Feltáró adatelemzés

Ez a kihívás abból indul ki, hogy hangulatelemzést és a vendégek értékeléseit használó szállodai ajánlóbotot készítesz. A felhasználandó adathalmaz 6 város 1493 különböző szállodájáról tartalmaz értékeléseket. 

A Python, a szállodai értékelések adathalmaza és az NLTK hangulatelemzése segítségével kiderítheted:

* Mely szavakat és kifejezéseket használják leggyakrabban az értékelésekben?
* Vannak-e összefüggésben a hivatalos *címkék* a szállodát leíró jellemzői és az értékelések pontszámai (például egy adott szálloda esetében negatívabbak-e az értékelések a  *kisgyermekes családok* körében, mint a *egyedül utazók*, esetében, ami talán arra utal, hogy a szálloda inkább *egyedül utazóknak*?)
* való? „Egyetértenek-e” az NLTK hangulatelemzési pontszámai a szállodai értékelők által megadott számszerű pontszámokkal?

#### Adathalmaz

Fedezzük fel a letöltött és helyben elmentett adathalmazt. Nyisd meg a fájlt egy szerkesztőben, például a VS Code-ban vagy akár az Excelben.

Az adathalmaz oszlopainak nevei:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Íme, egy áttekinthetőbb csoportosításban: 
##### Szállodai oszlopok

* `Hotel_Name`, `Hotel_Address`, `lat` (szélességi fok), `lng` (hosszúsági fok)
  * A *lat* és a *lng* használatával Pythonban térképet készíthetsz a szállodák helyének megjelenítésére (akár a negatív és pozitív értékelések szerinti színkódolással)
  * Hotel_Address nem tűnik számunkra különösebben hasznosnak, ezért valószínűleg egy országnévvel helyettesítjük, hogy könnyebb legyen rendezni és keresni

**A szállodák metaértékelési oszlopai**

* `Average_Score`
  * Az adathalmaz készítője szerint ez az oszlop a szálloda *átlagpontszáma, amelyet az elmúlt év legutóbbi hozzászólása alapján számítottak ki*. Szokatlan módszernek tűnik a pontszám kiszámítására, de ezeket az adatokat gyűjtötték össze, így egyelőre elfogadhatjuk őket úgy, ahogy vannak. 
  
  ✅ Az adathalmaz többi oszlopa alapján eszedbe jut más módszer az átlagpontszám kiszámítására?

* `Total_Number_of_Reviews`
  * A szállodáról kapott értékelések teljes száma – nem világos (némi kód írása nélkül,) hogy ez az adathalmazban szereplő értékelésekre vonatkozik-e.
* `Additional_Number_of_Scoring`
  * Ez azt jelenti, hogy az értékelő pontszámot adott, de nem írt pozitív vagy negatív szöveges értékelést

**Értékelési oszlopok**

- `Reviewer_Score`
  - Ez egy számszerű érték, legfeljebb egy tizedesjeggyel, a 2,5-ös minimum és a 10-es maximum között
  - Nincs megmagyarázva, miért 2,5 a legalacsonyabb lehetséges pontszám
- `Negative_Review`
  - Ha az értékelő semmit sem írt, ebben a mezőben ez szerepel: "**Nincs negatív értékelés**"
  - Vedd figyelembe, hogy az értékelő a negatív értékelés oszlopába is írhat pozitív értékelést (például: „nincs semmi rossz ebben a szállodában”)
- `Review_Total_Negative_Word_Counts`
  - A magasabb negatívszó-szám alacsonyabb pontszámot jelez (a szöveg hangulatának ellenőrzése nélkül)
- `Positive_Review`
  - Ha az értékelő semmit sem írt, ebben a mezőben ez szerepel: "**Nincs pozitív értékelés**"
  - Vedd figyelembe, hogy az értékelő a pozitív értékelés oszlopába is írhat negatív értékelést (például: „egyáltalán nincs semmi jó ebben a szállodában”)
- `Review_Total_Positive_Word_Counts`
  - A magasabb pozitívszó-szám magasabb pontszámot jelez (a szöveg hangulatának ellenőrzése nélkül)
- `Review_Date` és `days_since_review`
  - Az értékelés frissességét vagy elavultságát mérő mutató is alkalmazható (a régebbi értékelések kevésbé pontosak lehetnek az újabbaknál, mert megváltozhatott a szálloda vezetése, felújítást végezhettek, vagy például medencét építhettek)
- `Tags`
  - Ezek rövid leírások, amelyekkel az értékelő megadhatja, milyen típusú vendég volt (például egyedül utazó vagy családos), milyen szobát kapott, mennyi ideig tartózkodott ott, és hogyan küldte be az értékelést. 
  - Sajnos problémás ezeknek a címkéknek a használata; az alábbi részben olvashatsz arról, mennyire hasznosak

**Az értékelőkre vonatkozó oszlopok**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Ez hasznos szempont lehet egy ajánlórendszerben. Például kideríthetnéd, hogy a több száz értékelést író, aktívabb értékelők nagyobb valószínűséggel adnak-e negatív, mint pozitív értékelést. Az egyes értékelések szerzői azonban nincsenek egyedi kóddal azonosítva, ezért nem kapcsolhatók össze egy adott értékelő értékelései. 30 értékelőnek van legalább 100 értékelése, de nem könnyű belátni, hogyan segíthet ez az ajánlórendszernek.
- `Reviewer_Nationality`
  - Egyesek úgy gondolhatják, hogy bizonyos nemzetiségek a nemzeti beállítottságuk miatt nagyobb valószínűséggel írnak pozitív vagy negatív értékelést. Vigyázz, nehogy ilyen, anekdotákon alapuló nézeteket építs a modelljeidbe. Ezek nemzetiségi (és olykor faji) sztereotípiák, ráadásul minden értékelő egyénként, a saját tapasztalatai alapján írt értékelést. Ezt számos tényező befolyásolhatta, például a korábbi szállodai tartózkodásai, az utazás távolsága és a személyes vérmérséklete. Nehéz megindokolni, hogy az értékelés pontszámát a nemzetisége határozta meg.

##### Példák

| Átlagpontszám | Értékelések száma összesen | Értékelő pontszáma | Negatív <br />értékelés                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitív értékelés                 | Címkék                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Jelenleg ez nem szálloda, hanem építkezés. A hosszú út után pihentem és a szobában dolgoztam, de kora reggeltől egész nap elviselhetetlen építési zajjal terrorizáltak. Egész nap dolgoztak az emberek, például légkalapáccsal a szomszédos szobákban. Kértem, hogy cseréljenek szobát, de nem volt elérhető csendes szoba. A helyzetet tovább rontotta, hogy túlszámláztak. Este kijelentkeztem, mert nagyon korán kellett indulnom a járatomhoz, és megfelelő számlát kaptam. Egy nappal később a szálloda a beleegyezésem nélkül újabb összeget vont le, a lefoglalt árnál magasabbat. Borzalmas hely. Ne büntesd magad azzal, hogy ide foglalsz. | Semmi. Borzalmas hely, kerüld el. | Üzleti út                                Pár, standard kétágyas szoba, 2 éjszakát töltöttek ott |

Amint láthatod, ennek a vendégnek nem volt kellemes a szállodai tartózkodása. A szálloda átlagpontszáma jó, 7,8, és 1945 értékelése van, ez az értékelő azonban 2,5 pontot adott neki, és 115 szót írt arról, mennyire rossz volt az ott-tartózkodása. Ha egyáltalán nem írt volna semmit a Positive_Review oszlopba, arra következtethetnél, hogy semmi pozitívum nem volt, de sajnos hét figyelmeztető szót írt. Ha a szavak jelentése vagy hangulata helyett csak a szavakat számolnánk, torz képet kaphatnánk az értékelő szándékáról. Furcsa módon a 2,5-ös pontszáma zavarba ejtő, mert ha olyan rossz volt a szállodai tartózkodás, miért adott egyáltalán pontot? Az adathalmazt alaposabban megvizsgálva láthatod, hogy a legalacsonyabb lehetséges pontszám 2,5, nem pedig 0. A legmagasabb lehetséges pontszám 10.

##### Címkék

Ahogy fentebb említettük, első pillantásra ésszerűnek tűnik az adatok kategorizálására használni a `Tags` címkéket. Sajnos ezek a címkék nincsenek szabványosítva, ami azt jelenti, hogy egy adott szállodánál például a következő lehetőségek szerepelhetnek: *Egyágyas szoba*, *Két külön ágyas szoba*, és *Kétágyas szoba*, egy másik szállodánál viszont ezek: *Deluxe egyágyas szoba*, *Klasszikus queen szoba*, és *Executive king szoba*. Ezek talán ugyanazt jelentik, de annyiféle változat létezik, hogy a lehetőségek a következők:

1. Megpróbálhatjuk az összes kifejezést egyetlen szabványhoz igazítani. Ez nagyon nehéz, mert nem világos, hogy az egyes esetekben mi lenne az átalakítás menete (például *klasszikus egyágyas szoba* megfeleltethető ennek: *egyágyas szoba* de *udvari kertre vagy városra néző superior queen szoba* megfeleltetése sokkal nehezebb)

1. Alkalmazhatunk NLP-megközelítést, és megmérhetjük bizonyos kifejezések, például a következők gyakoriságát: *egyedül utazó*, *üzleti utazó*, vagy *kisgyermekes család* és figyelembe vehetjük ezek előfordulását az egyes szállodáknál az ajánlás során  

A címkék rendszerint (de nem mindig) egyetlen mezőben szerepelnek, 5–6, vesszővel elválasztott értékként, amelyek a következőkre vonatkoznak: *az utazás típusa*, *a vendégek típusa*, *a szoba típusa*, *az éjszakák száma*, és *az értékelés beküldéséhez használt eszköz típusa*. Mivel azonban egyes értékelők nem töltenek ki minden mezőt, (előfordulhat, hogy egyet üresen hagynak), az értékek sorrendje nem mindig azonos.

Példaként vegyük ezt: *a csoport típusa*. Ebben a mezőben 1025 egyedi lehetőség szerepel a `Tags` oszlopban, és sajnos ezek közül csak néhány utal csoporttípusra (némelyik például a szoba típusát jelöli). Ha csak azokat szűröd ki, amelyekben szerepel a család szó, sok *családi szoba* típusú találatot kapsz. Ha a *-val/-vel*, kifejezést is beveszed, vagyis a *családdal* értékeket számolod, jobb eredményt kapsz: az 515 000 találatból több mint 80 000 tartalmazza a „kisgyermekes családdal” vagy a „nagyobb gyermekekkel utazó családdal” kifejezést.

Ez azt jelenti, hogy a címkék oszlopa nem teljesen használhatatlan számunkra, de némi munkára lesz szükség, hogy hasznossá tegyük.

##### A szállodák átlagpontszáma

Az adathalmazban van néhány furcsaság és ellentmondás, amelyeket nem tudok megmagyarázni, de bemutatom őket, hogy tudj róluk a modellek építésekor. Ha rájössz a magyarázatra, kérjük, szólj nekünk a beszélgetésben!!

Az adathalmaz a következő, átlagpontszámra és az értékelések számára vonatkozó oszlopokat tartalmazza: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Ebben az adathalmazban a legtöbb értékeléssel rendelkező egyetlen szálloda a *Britannia International Hotel Canary Wharf* 4789 értékeléssel az 515 000-ből. Ha azonban megnézzük ennek a szállodának az `Total_Number_of_Reviews` értékét, az 9086. Arra következtethetnél, hogy sokkal több pontszám van értékelések nélkül, ezért talán hozzá kellene adnunk a `Additional_Number_of_Scoring` oszlop értékét is. Ez az érték 2682, és ha hozzáadjuk a 4789-hez, 7471-et kapunk, ami még mindig 1615-tel kevesebb, mint az `Total_Number_of_Reviews`. 

Ha megnézed az `Average_Score` oszlopokat, arra következtethetsz, hogy ez az adathalmazban szereplő értékelések átlaga, de a Kaggle leírása szerint: "*A szálloda átlagpontszáma, amelyet az elmúlt év legutóbbi hozzászólása alapján számítottak ki*". Ez nem tűnik túl hasznosnak, de kiszámíthatjuk a saját átlagunkat az adathalmazban szereplő értékelési pontszámok alapján. Ugyanezt a szállodát példaként véve a megadott átlagpontszám 7,1, a kiszámított (értékelői átlagpontszám *az* adathalmazban) pedig 6,8. Ez közel van, de nem egyezik meg az értékkel, és csak találgatni tudunk, hogy a `Additional_Number_of_Scoring` értékelések az átlagot 7,1-re emelték. Sajnos ezt az állítást nem tudjuk ellenőrizni vagy bizonyítani, ezért nehéz felhasználni vagy megbízni benne `Average_Score`, `Additional_Number_of_Scoring` és `Total_Number_of_Reviews` azokban az esetekben, amikor olyan adatokon alapulnak vagy azokra utalnak, amelyek nem állnak rendelkezésünkre.

Tovább bonyolítja a helyzetet, hogy a második legtöbb értékeléssel rendelkező szálloda számított átlagpontszáma 8,12, az adathalmazban szereplő `Average_Score` pedig 8,1. Vajon helyes az érték, és ez csupán véletlen egybeesés, vagy az első szállodánál van eltérés? 

Ha feltételezzük, hogy ezek a szállodák kiugró értéknek számítanak, és az értékek többsége talán egyezik (de valamilyen okból néhány nem) a következő részben írunk egy rövid programot, amellyel feltárhatjuk az adathalmaz értékeit, és meghatározhatjuk azok helyes használatát (vagy mellőzését) .

> 🚨 Figyelmeztetés
>
> Amikor ezzel az adathalmazzal dolgozol, olyan kódot fogsz írni, amely kiszámít valamit a szövegből anélkül, hogy magadnak el kellene olvasnod vagy elemezned kellene azt. Ez az NLP lényege: a jelentés vagy az érzelmi töltet értelmezése anélkül, hogy ezt egy embernek kellene elvégeznie. Előfordulhat azonban, hogy elolvasol néhány negatív értékelést. Arra kérlek, ne tedd, mert nincs rá szükséged. Némelyik ostoba vagy irreleváns, a szállodáról szóló negatív értékelés, például: „Nem volt túl jó az időjárás” — ez olyasmi, amire a szállodának, sőt senki másnak sincs ráhatása. Néhány értékelésnek azonban van sötét oldala is. A negatív értékelések néha rasszisták, szexisták vagy életkor alapján diszkriminálók. Ez sajnálatos, de várható egy nyilvános webhelyről lekapart adathalmaz esetében. Egyes értékelők olyan véleményeket írnak, amelyeket ízléstelennek, kellemetlennek vagy felkavarónak találnál. Jobb, ha hagyod, hogy a kód mérje fel az érzelmi töltetet, mintha magad olvasnád el őket, és felzaklatnád magad. Mindezzel együtt csak kisebbség ír ilyen dolgokat, de azért léteznek ilyen értékelések. 

## Gyakorlat – adatok feltárása
### Az adatok betöltése

Ennyi elég volt az adatok vizuális vizsgálatából; most kódot írsz, és választ kapsz néhány kérdésre! Ez a szakasz a pandas könyvtárat használja. Első feladatod annak biztosítása, hogy be tudd tölteni és olvasni a CSV-adatokat. A pandas könyvtár gyors CSV-betöltővel rendelkezik, az eredmény pedig egy dataframe-be kerül, ahogy a korábbi leckékben is. Az általunk betöltött CSV több mint félmillió sort, de csak 17 oszlopot tartalmaz. A pandas számos hatékony lehetőséget kínál a dataframe-ek kezelésére, például minden soron műveletek végrehajtására is. 

A lecke hátralévő részében kódrészleteket, a kódhoz fűzött magyarázatokat, valamint az eredmények jelentéséről szóló néhány gondolatot találsz. Használd a mellékelt _notebook.ipynb_ fájlt a kódodhoz.

Kezdjük a használni kívánt adatfájl betöltésével:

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

Most, hogy betöltöttük az adatokat, elvégezhetünk rajtuk néhány műveletet. A következő részhez hagyd ezt a kódot a programod elején.

## Az adatok feltárása

Ebben az esetben az adatok már *tisztítottak*, vagyis készen állnak a feldolgozásra, és nincsenek bennük olyan karakterek más nyelvekből, amelyek megzavarhatnák a kizárólag angol karaktereket elváró algoritmusokat. 

✅ Előfordulhat, hogy az NLP-technikák alkalmazása előtt kezdeti feldolgozásra van szükség az adatok formázásához, de most nem ez a helyzet. Ha mégis szükség lenne rá, hogyan kezelnéd a nem angol karaktereket?

Szánj egy percet annak ellenőrzésére, hogy az adatok betöltése után kóddal fel tudod-e tárni őket. Könnyű csak a `Negative_Review` és `Positive_Review` oszlopokra összpontosítani. Ezek természetes szövegeket tartalmaznak, amelyeket az NLP-algoritmusaid dolgoznak fel. De várj! Mielőtt belevágnál az NLP-be és az érzelemelemzésbe, futtasd az alábbi kódot, és állapítsd meg, hogy az adathalmazban megadott értékek megegyeznek-e a pandas segítségével kiszámolt értékekkel.

## Dataframe-műveletek

A lecke első feladata annak ellenőrzése, hogy a következő állítások igazak-e: írj kódot az adatkeret vizsgálatához (annak módosítása nélkül).

> Sok programozási feladathoz hasonlóan ezt is többféleképpen meg lehet oldani, de érdemes a lehető legegyszerűbb megoldást választani, különösen akkor, ha így később könnyebben megérted a kódot. A dataframe-ekhez átfogó API áll rendelkezésre, amelyben gyakran találsz hatékony megoldást a kívánt feladatra.

A következő kérdéseket tekintsd kódolási feladatoknak, és próbálj válaszolni rájuk a megoldás megtekintése nélkül. 

1. Írasd ki a *alakját* az imént betöltött adatkeretnek (az alak a sorok és oszlopok számát jelenti)
2. Számítsd ki az értékelők nemzetiségeinek gyakoriságát:
   1. Hány különböző érték található az oszlopban `Reviewer_Nationality` és mik ezek?
   2. Melyik értékelői nemzetiség a leggyakoribb az adathalmazban (írasd ki az országot és az értékelések számát)?
   3. Melyik a következő 10 leggyakrabban előforduló nemzetiség, és milyen gyakorisággal szerepelnek?
3. Melyik volt a legtöbbször értékelt szálloda a 10 leggyakoribb értékelői nemzetiség mindegyikénél?
4. Hány értékelés jut egy szállodára (a szállodák értékeléseinek gyakorisága) az adathalmazban?
5. Bár létezik egy `Average_Score` oszlop az adathalmaz minden szállodájához, kiszámíthatod az átlagpontszámot is (az adott szállodához tartozó összes értékelői pontszám átlagának kiszámításával). Adj hozzá az adatkerethez egy új oszlopot, amelynek fejléce `Calc_Average_Score` legyen, és amely a kiszámított átlagot tartalmazza. 
6. Van olyan szálloda, amelynek azonos (egy tizedesjegyre kerekítve) `Average_Score` és `Calc_Average_Score`?
   1. Próbálj meg írni egy Python-függvényt, amely egy Series objektumot fogad (sor) argumentumként, összehasonlítja az értékeket, és üzenetet ír ki, ha nem egyenlők. Ezután használd a `.apply()` metódust, hogy a függvényt minden soron lefuttasd.
7. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Negative_Review` a „No Negative” érték 
8. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték
9. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték **és** `Negative_Review` a „No Negative” érték
### Megoldások kóddal

1. Írasd ki a *alakját* az imént betöltött adatkeretnek (az alak a sorok és oszlopok számát jelenti)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Számítsd ki az értékelők nemzetiségeinek gyakoriságát:

   1. Hány különböző érték található az oszlopban `Reviewer_Nationality` és mik ezek?
   2. Melyik értékelői nemzetiség a leggyakoribb az adathalmazban (írasd ki az országot és az értékelések számát)?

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

   3. Melyik a következő 10 leggyakrabban előforduló nemzetiség, és milyen gyakorisággal szerepelnek?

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

3. Melyik volt a legtöbbször értékelt szálloda a 10 leggyakoribb értékelői nemzetiség mindegyikénél?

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

4. Hány értékelés jut egy szállodára (a szállodák értékeléseinek gyakorisága) az adathalmazban?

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
   
   Talán észrevetted, hogy az adathalmazban szereplő *összesített* eredmények nem egyeznek meg a `Total_Number_of_Reviews`értékével. Nem világos, hogy az adathalmazban szereplő érték a szálloda összes értékelését jelöli-e, amelyek közül nem mindegyiket gyűjtötték be, vagy valamilyen más számítás eredménye. `Total_Number_of_Reviews` a bizonytalanság miatt nem használjuk a modellben.

5. Bár létezik egy `Average_Score` oszlop az adathalmaz minden szállodájához, kiszámíthatod az átlagpontszámot is (az adott szállodához tartozó összes értékelői pontszám átlagának kiszámításával). Adj hozzá az adatkerethez egy új oszlopot, amelynek fejléce `Calc_Average_Score` legyen, és amely a kiszámított átlagot tartalmazza. Írasd ki az oszlopokat `Hotel_Name`, `Average_Score`, valamint `Calc_Average_Score`.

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

   Az is felmerülhet benned, hogy miért tér el néha a `Average_Score` érték a kiszámított átlagpontszámtól. Mivel nem tudhatjuk, miért egyezik meg egyes értékeknél a két szám, másoknál pedig miért tér el, ebben az esetben a legbiztonságosabb, ha a rendelkezésünkre álló értékelési pontszámok alapján magunk számítjuk ki az átlagot. Az eltérések általában nagyon kicsik; itt láthatók azok a szállodák, amelyeknél a legnagyobb az eltérés az adathalmazban szereplő átlag és a kiszámított átlag között:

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

   Mivel csak egy szállodánál van 1-nél nagyobb pontszámkülönbség, valószínűleg figyelmen kívül hagyhatjuk az eltérést, és használhatjuk a kiszámított átlagpontszámot.

6. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Negative_Review` a „No Negative” érték 

7. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték

8. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték **és** `Negative_Review` a „No Negative” érték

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

## Egy másik módszer

Az elemek megszámolásának másik módja a Lambda-függvények elhagyása és a sum használata a sorok megszámolására:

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

   Talán észrevetted, hogy 127 sorban az oszlopok értéke egyszerre „No Negative” és „No Positive” `Negative_Review` és `Positive_Review` oszlopában. Ez azt jelenti, hogy az értékelő számszerű pontszámot adott a szállodának, de nem írt sem pozitív, sem negatív értékelést. Szerencsére ez kevés sort jelent (az 515738-ból 127-et, azaz 0,02%-ot), így valószínűleg nem torzítja el sem a modellünket, sem az eredményeinket egyik irányba sem. Arra azonban talán nem számítottál, hogy egy értékeléseket tartalmazó adathalmazban olyan sorok is vannak, amelyekhez nem tartozik értékelés, ezért érdemes feltárni az adatokat, és megkeresni az ilyen sorokat.

Most, hogy feltártad az adathalmazt, a következő leckében szűrni fogod az adatokat, és hozzáadsz némi érzelemelemzést.

---
## 🚀Kihívás

Ez a lecke – a korábbi leckékhez hasonlóan – bemutatja, mennyire fontos alaposan megismerni az adatokat és azok sajátosságait, mielőtt műveleteket végzünk rajtuk. Különösen fontos a szöveges adatok gondos vizsgálata. Nézz át különféle, sok szöveget tartalmazó adathalmazokat, és próbáld meg felfedezni, mi vezethet torzításhoz vagy torzított érzelmi értékeléshez egy modellben. 

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Áttekintés és önálló tanulás

Végezd el [ezt az NLP-tanulási útvonalat](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) hogy megismerd a beszédet és a sok szöveget tartalmazó modellek készítésekor kipróbálható eszközöket.

## Feladat 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->