# Érzelemelemzés szállodai értékelésekkel – az adatok feldolgozása

Ebben a részben az előző leckékben tanult technikákkal feltáró adatelemzést végzel egy nagy adathalmazon. Miután megismerted a különböző oszlopok hasznosságát, megtanulod: 

- hogyan távolítsd el a szükségtelen oszlopokat
- hogyan számíts ki új adatokat a meglévő oszlopok alapján
- hogyan mentsd el az így kapott adathalmazt a végső kihíváshoz való felhasználásra

## [Lecke előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Bevezetés

Eddig megtanultad, hogy a szöveges adatok mennyire különböznek a numerikus adattípusoktól. Az ember által írt vagy mondott szöveg elemezhető mintázatok és gyakoriságok, érzelmi töltet és jelentés feltárására. Ez a lecke egy valódi adathalmazt és egy valódi kihívást mutat be: **[515 ezer európai szállodai értékelés adathalmaza](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** és rendelkezik [CC0: közkincs licenccel](https://creativecommons.org/publicdomain/zero/1.0/). Nyilvános forrásokból, a Booking.com oldaláról gyűjtötték össze. Az adathalmaz készítője Jiashen Liu.

### Előkészületek

Szükséged lesz:

* arra, hogy Python 3-mal .ipynb jegyzetfüzeteket futtass
* a pandasra
* az NLTK-ra, [amelyet helyben kell telepítened](https://www.nltk.org/install.html)
* a Kaggle-ről elérhető adathalmazra [515 ezer európai szállodai értékelés adathalmaza](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Kibontva körülbelül 230 MB. Töltsd le az NLP-leckékhez tartozó `/data` gyökérmappába.

## Feltáró adatelemzés

Ebben a kihívásban egy érzelemelemzést és vendégértékelési pontszámokat használó szállodaajánló botot készítesz. A felhasználandó adathalmaz 6 város 1493 különböző szállodájának értékeléseit tartalmazza. 

Python, szállodai értékeléseket tartalmazó adathalmaz és az NLTK érzelemelemzése segítségével kiderítheted:

* Mely szavakat és kifejezéseket használják leggyakrabban az értékelésekben?
* Vajon a hivatalos *címkék* összefüggnek-e a szállodáról adott értékelési pontszámokkal (például egy adott szállodánál a negatívabb értékelések inkább  *kisgyermekes családoktól* származnak-e, *mint*, egyedül utazóktól *ami talán arra utal, hogy a szálloda inkább az egyedül utazóknak*?)
* Valóban „egyeznek” az NLTK érzelemelemzési pontszámai a szállodai értékelők számszerű pontszámaival?

#### Adathalmaz

Fedezzük fel a letöltött és helyben elmentett adathalmazt. Nyisd meg a fájlt egy olyan szerkesztőben, mint a VS Code vagy akár az Excel.

Az adathalmaz oszlopnevei:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Az alábbiakban olyan csoportosításban láthatók, amely talán könnyebben áttekinthető: 
##### Szállodaoszlopok

* `Hotel_Name`, `Hotel_Address`, `lat` (szélességi fok), `lng` (hosszúsági fok)
  * A *lat* és az *lng* segítségével Pythonban térképet rajzolhatsz, amelyen megjelennek a szállodák helyei (akár a pozitív és negatív értékelések szerint színezve)
  * Hotel_Address számunkra nem tűnik különösebben hasznosnak, ezért valószínűleg egy országnévvel helyettesítjük, hogy könnyebb legyen rendezni és keresni

**A szállodákra vonatkozó összesítő oszlopok**

* `Average_Score`
  * Az adathalmaz készítője szerint ez az oszlop a szálloda *átlagpontszáma, amelyet az elmúlt év legfrissebb értékelése alapján számítottak ki*. Ez szokatlan módszernek tűnik a pontszám kiszámítására, de az adatokat így gyűjtötték össze, ezért egyelőre elfogadhatjuk őket úgy, ahogy vannak. 
  
  ✅ Az adathalmaz többi oszlopa alapján eszedbe jut más módszer is az átlagpontszám kiszámítására?

* `Total_Number_of_Reviews`
  * A szállodához beérkezett értékelések teljes száma – nem világos, (amíg nem írunk hozzá kódot,) hogy ez az adathalmazban szereplő értékelésekre vonatkozik-e.
* `Additional_Number_of_Scoring`
  * Ez azt jelenti, hogy a vendég pontszámot adott, de pozitív vagy negatív értékelést nem írt

**Értékelési oszlopok**

- `Reviewer_Score`
  - Ez egy numerikus érték, legfeljebb egy tizedesjeggyel, a 2.5-ös minimum és a 10-es maximum között
  - Nincs megmagyarázva, miért éppen 2.5 a lehető legalacsonyabb pontszám
- `Negative_Review`
  - Ha az értékelő nem írt semmit, ebben a mezőben ez szerepel: "**No Negative**"
  - Ne feledd, hogy az értékelő a Negative review oszlopban pozitív értékelést is írhat (például: „semmi rossz nincs ebben a szállodában”)
- `Review_Total_Negative_Word_Counts`
  - A magasabb negatívszó-szám alacsonyabb pontszámot jelez (az érzelmi töltet ellenőrzése nélkül)
- `Positive_Review`
  - Ha az értékelő nem írt semmit, ebben a mezőben ez szerepel: "**No Positive**"
  - Ne feledd, hogy az értékelő a Positive review oszlopban negatív értékelést is írhat (például: „egyáltalán semmi jó nincs ebben a szállodában”)
- `Review_Total_Positive_Word_Counts`
  - A magasabb pozitívszó-szám magasabb pontszámot jelez (az érzelmi töltet ellenőrzése nélkül)
- `Review_Date` és `days_since_review`
  - az értékelések frissességét vagy elavultságát mérő mutató is alkalmazható (a régebbi értékelések talán kevésbé pontosak az újabbaknál, mert megváltozhatott a szálloda vezetése, felújításokat végezhettek, vagy például medencét építhettek)
- `Tags`
  - Ezek rövid leírások, amelyekkel az értékelő megadhatja, milyen típusú vendég volt (például egyedül utazó vagy családtag), milyen szobát kapott, mennyi ideig tartózkodott ott, és hogyan küldte be az értékelést. 
  - Sajnos ezeknek a címkéknek a használata problémás; nézd meg az alábbi részt, amely a hasznosságukat tárgyalja

**Értékelőkre vonatkozó oszlopok**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Ez tényező lehet egy ajánlórendszerben; például megállapíthatnád, hogy a több száz értékelést író, aktívabb értékelők inkább negatív, mint pozitív értékeléseket adnak-e. Egy adott értékelés szerzőjét azonban nem azonosítja egyedi kód, ezért nem lehet összekapcsolni az értékeléseinek halmazával. 30 értékelőnek van legalább 100 értékelése, de nehéz megmondani, hogyan segíthetné ez az ajánlórendszert.
- `Reviewer_Nationality`
  - Egyesek azt gondolhatják, hogy bizonyos nemzetiségűek nemzeti hajlamuk miatt nagyobb eséllyel írnak pozitív vagy negatív értékelést. Légy óvatos, amikor ilyen, anekdotákon alapuló nézeteket építesz be a modelledbe. Ezek nemzeti (és olykor faji) sztereotípiák; minden értékelő egyénként, a saját tapasztalata alapján írt értékelést. Ezt számos tényező befolyásolhatta, például a korábbi szállodai tartózkodásai, az utazás távolsága és a személyes vérmérséklete. Nehéz alátámasztani azt az elképzelést, hogy a pontszámot a nemzetisége határozta meg.

##### Példák

| Átlagpontszám | Értékelések teljes száma | Értékelő pontszáma | Negatív <br />értékelés                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitív értékelés                 | Címkék                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Jelenleg ez nem szálloda, hanem építkezés. A hosszú út után pihenni próbáltam és a szobában dolgoztam, de kora reggeltől egész nap elviselhetetlen építési zajjal kínoztak. A szomszédos szobákban egész nap dolgoztak, például légkalapácsokkal. Kértem, hogy tegyenek át egy másik szobába, de nem volt csendes szoba. A helyzetet tovább rontotta, hogy túlszámláztak. Este kijelentkeztem, mivel nagyon korai járattal kellett indulnom, és megfelelő számlát kaptam. Egy nappal később a szálloda a beleegyezésem nélkül újabb összeget vont le, amely meghaladta a foglalási árat. Borzalmas hely. Ne büntesd magad azzal, hogy itt foglalsz. | Semmi. Borzalmas hely. Kerüld el. | Üzleti út                                Pár, standard kétágyas szoba, 2 éjszaka |

Amint láthatod, ennek a vendégnek nem volt kellemes tartózkodása a szállodában. A szálloda átlagpontszáma jó: 7.8, és 1945 értékelése van, de ez az értékelő 2.5-öt adott rá, és 115 szót írt arról, mennyire rossz volt az ott-tartózkodása. Ha egyáltalán semmit sem írt volna a Positive_Review oszlopba, arra következtethetnél, hogy semmi pozitívumot nem talált, de figyelmeztetésként mégis leírt 7 szót. Ha a szavak jelentése vagy érzelmi töltete helyett csupán a szavakat számolnánk, torz képet kaphatnánk az értékelő szándékáról. Furcsa módon a 2.5-ös pontszám zavarba ejtő: ha olyan rossz volt a szállodai tartózkodás, miért adott egyáltalán pontot? Az adathalmazt alaposan megvizsgálva kiderül, hogy a lehető legalacsonyabb pontszám 2.5, nem pedig 0. A legmagasabb elérhető pontszám 10.

##### Címkék

Ahogy fentebb említettük, első pillantásra jó ötletnek tűnik az adatok kategorizálására használni a `Tags` mezőt. Sajnos ezek a címkék nincsenek szabványosítva, vagyis egy adott szállodánál a lehetőségek között szerepelhet például a *egyágyas szoba*, *két külön ágyas szoba*, és a *kétágyas szoba*, egy másik szállodánál viszont ezek szerepelhetnek: *deluxe egyágyas szoba*, *klasszikus queen szoba*, és *executive king szoba*. Ezek talán ugyanazt jelentik, de annyi változat van, hogy két lehetőségünk marad:

1. Megpróbáljuk az összes kifejezést egyetlen szabványos formára hozni. Ez nagyon nehéz, mert nem világos, hogy az egyes esetekben mi lenne a megfelelő átalakítási mód. (például: *klasszikus egyágyas szoba* átalakítható erre: *egyágyas szoba* de a *udvari kertre vagy városra néző superior queen szoba* átalakítása sokkal nehezebb)

1. NLP-megközelítést is alkalmazhatunk, és megmérhetjük bizonyos kifejezések, például az alábbiak gyakoriságát: *egyedül utazó*, *üzleti utazó*, vagy *kisgyermekes család* az egyes szállodák esetében, és ezt is figyelembe vehetjük az ajánlás során  

A címkék általában (de nem mindig) egyetlen mezőben szerepelnek, 5–6, vesszővel elválasztott érték listájaként, amelyek a következőkre vonatkoznak: *az utazás típusa*, *a vendégek típusa*, *a szoba típusa*, *az éjszakák száma*, és *az eszköz típusa, amelyről az értékelést beküldték*. Mivel azonban néhány értékelő nem tölt ki minden mezőt, (előfordulhat, hogy egyet üresen hagy), az értékek sorrendje nem mindig azonos.

Példaként nézzük meg a *csoport típusa*. mezőt. Ebben a `Tags` oszlopban 1025 egyedi lehetőség található, és sajnos ezek közül csak néhány utal csoportra; (néhány például a szoba típusát jelöli.). Ha csak azokat szűröd ki, amelyekben szerepel a family szó, az eredmények között sok *családi szoba* típusú találat lesz. Ha a *with*, szót is felveszed, vagyis a *Family with* értékeket számolod, jobb eredményt kapsz: az 515 000 találatból több mint 80 000 tartalmazza a „Family with young children” vagy a „Family with older children” kifejezést.

Ez azt jelenti, hogy a címkék oszlopa nem teljesen haszontalan számunkra, de némi munkát igényel, hogy használhatóvá tegyük.

##### A szállodák átlagpontszáma

Az adathalmazban számos furcsaság és eltérés található, amelyeket nem tudok megmagyarázni. Az alábbiakban bemutatom őket, hogy tisztában legyél velük a modellek építésekor. Ha rájössz a megoldásra, kérjük, írd meg nekünk a beszélgetési részben!!

Az adathalmaz a következő oszlopokat tartalmazza az átlagpontszámról és az értékelések számáról: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Ebben az adathalmazban az a szálloda szerepel a legtöbb értékeléssel, amelynek neve *Britannia International Hotel Canary Wharf* és 515 000-ből 4789 értékelése van. Ha azonban megnézzük a szállodához tartozó `Total_Number_of_Reviews` értéket, az 9086. Arra következtethetsz, hogy sokkal több értékeléshez nem tartozik szöveges értékelés, ezért talán hozzá kellene adnunk a `Additional_Number_of_Scoring` oszlop értékét is. Ez 2682; ha hozzáadjuk a 4789-hez, 7471-et kapunk, ami még mindig 1615-tel kevesebb, mint az értékelések `Total_Number_of_Reviews`. 

Ha a `Average_Score` oszlopokat vizsgálod, arra következtethetsz, hogy ez az adathalmazban szereplő értékelések átlaga, de a Kaggle-en található leírás szerint ez a következő: "*a szálloda átlagpontszáma, amelyet az elmúlt év legfrissebb értékelése alapján számítottak ki*". Ez nem tűnik túl hasznosnak, de kiszámíthatjuk a saját átlagunkat az adathalmazban szereplő értékelési pontszámok alapján. Ha példaként ugyanazt a szállodát vesszük, a megadott átlagpontszám 7.1, míg a kiszámított pontszám (az értékelők átlagpontszáma *az* adathalmazban) 6.8. Ez közel van hozzá, de nem ugyanaz az érték; csak találgathatunk, hogy a `Additional_Number_of_Scoring` értékelések emelték az átlagot 7.1-re. Sajnos ezt az állítást nem tudjuk ellenőrizni vagy bizonyítani, ezért nehéz felhasználni vagy megbízni benne `Average_Score`, `Additional_Number_of_Scoring` és `Total_Number_of_Reviews` azokban az esetekben, amikor olyan adatokon alapulnak vagy azokra hivatkoznak, amelyekkel nem rendelkezünk.

A helyzetet tovább bonyolítja, hogy a második legtöbb értékeléssel rendelkező szálloda kiszámított átlagpontszáma 8.12, míg az adathalmazban megadott érték `Average_Score` 8.1. A helyes pontszám véletlen egybeesés, vagy az első szállodánál van eltérés? 

Feltételezve, hogy ezek a szállodák kiugró értékek, és a legtöbb érték valószínűleg egyezik (csak néhánynál van eltérés, valamilyen okból) a következő részben írunk egy rövid programot, amellyel megvizsgáljuk az adathalmaz értékeit, és megállapítjuk, hogyan kell helyesen használni őket (vagy nem használni) az értékeket.

> 🚨 Figyelmeztetés
>
> Amikor ezzel az adatkészlettel dolgozol, olyan kódot fogsz írni, amely kiszámít valamit a szövegből anélkül, hogy magadnak el kellene olvasnod vagy elemezned azt. Ez az NLP lényege: a jelentés vagy az érzelmi töltet értelmezése anélkül, hogy ezt embernek kellene elvégeznie. Előfordulhat azonban, hogy elolvasol néhány negatív értékelést. Arra kérlek, hogy ne tedd, mert nincs rá szükséged. Némelyik ostoba vagy irreleváns negatív szállodai értékelés, például: „Nem volt túl jó az idő”, ami kívül esik a szálloda, sőt bárki hatáskörén. Néhány értékelésnek azonban van egy sötét oldala is. A negatív értékelések néha rasszisták, szexisták vagy életkor alapján diszkriminálóak. Ez sajnálatos, de egy nyilvános webhelyről lekapart adatkészletben várható. Egyes értékelők olyan véleményeket írnak, amelyeket ízléstelennek, kellemetlennek vagy felkavarónak találnál. Jobb, ha a kód méri fel az érzelmi töltetet, mint hogy te magad olvasd el őket, és felzaklasd magad. Mindazonáltal csak kisebbség ír ilyeneket, de azért léteznek. 

## Gyakorlat – adatok feltárása
### Az adatok betöltése

Ennyi elég volt az adatok vizuális vizsgálatából; most írj némi kódot, és szerezz válaszokat! Ez a szakasz a pandas könyvtárat használja. Az első feladatod annak biztosítása, hogy be tudd tölteni és be tudd olvasni a CSV-adatokat. A pandas könyvtár gyors CSV-betöltővel rendelkezik, az eredményt pedig – a korábbi leckékhez hasonlóan – egy dataframe-be helyezi. A betöltendő CSV több mint félmillió sort, de csak 17 oszlopot tartalmaz. A pandas számos hatékony lehetőséget kínál a dataframe-ek kezelésére, többek között azt is, hogy minden soron műveleteket hajts végre. 

A lecke további részében kódrészleteket, a kódhoz fűzött magyarázatokat, valamint az eredmények jelentéséről szóló néhány gondolatot találsz. Használd a mellékelt _notebook.ipynb_ fájlt a kódodhoz.

Kezdjük a használandó adatfájl betöltésével:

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

Most, hogy az adatok betöltődtek, végrehajthatunk rajtuk néhány műveletet. A következő részhez tartsd ezt a kódot a programod elején.

## Az adatok feltárása

Ebben az esetben az adatok már *tisztítottak*, vagyis készen állnak a használatra, és nincsenek bennük olyan más nyelvű karakterek, amelyek megzavarhatnák a kizárólag angol karakterekre számító algoritmusokat. 

✅ Előfordulhat, hogy olyan adatokkal kell dolgoznod, amelyek az NLP-technikák alkalmazása előtt kezdeti formázási feldolgozást igényelnek, de most nem ez a helyzet. Ha mégis erre lenne szükség, hogyan kezelnéd a nem angol karaktereket?

Szánj egy kis időt annak ellenőrzésére, hogy az adatok betöltése után kóddal fel tudd tárni őket. Nagyon könnyű a `Negative_Review` és `Positive_Review` oszlopokra összpontosítani. Ezek természetes szövegeket tartalmaznak, amelyeket az NLP-algoritmusaid feldolgozhatnak. De várj csak! Mielőtt belevágnál az NLP-be és az érzelmi elemzésbe, futtasd az alábbi kódot annak megállapítására, hogy az adatkészletben szereplő értékek megegyeznek-e a pandas segítségével kiszámított értékekkel.

## Dataframe-műveletek

A lecke első feladata annak ellenőrzése, hogy a következő állítások igazak-e: ehhez írj kódot, amely megvizsgálja a dataframe-et (anélkül, hogy módosítaná azt).

> Sok programozási feladathoz hasonlóan ezt is többféleképpen meg lehet oldani, de érdemes a lehető legegyszerűbb megoldást választani, különösen akkor, ha így később könnyebb lesz megérteni a kódot. A dataframe-ekhez átfogó API tartozik, amely gyakran hatékony megoldást kínál arra, amit szeretnél.

Kezeld a következő kérdéseket programozási feladatként, és próbálj meg válaszolni rájuk a megoldás megtekintése nélkül. 

1. Írasd ki az éppen betöltött dataframe *alakját* a (alak a sorok és oszlopok száma)
2. Számítsd ki az értékelők nemzetiségeinek gyakoriságát:
   1. Hány különböző érték szerepel az oszlopban `Reviewer_Nationality` és mik ezek?
   2. Melyik értékelői nemzetiség fordul elő leggyakrabban az adatkészletben? (írasd ki az országot és az értékelések számát)?
   3. Melyik a következő 10 leggyakrabban előforduló nemzetiség, és milyen gyakorisággal szerepelnek?
3. Melyik szállodát értékelték a legtöbbször a 10 leggyakoribb értékelői nemzetiség esetében?
4. Hány értékelés jut egy-egy szállodára (a szállodák gyakorisága) az adatkészletben?
5. Bár van egy `Average_Score` oszlop az adatkészlet minden szállodájához, átlagpontszámot is számíthatsz úgy, hogy (az adott szálloda összes értékelői pontszámának átlagát veszed az adatkészletben). Adj hozzá egy új oszlopot a dataframe-edhez, ennek az oszlopfejléce legyen `Calc_Average_Score` és tartalmazza a kiszámított átlagot. 
6. Van olyan szálloda, amelynél ugyanaz az (egy tizedesjegyre kerekítve) `Average_Score` és `Calc_Average_Score`?
   1. Próbálj meg írni egy Python-függvényt, amely argumentumként egy Series-t (sort) kap, összehasonlítja az értékeket, és üzenetet ír ki, ha azok nem egyenlők. Ezután használd a `.apply()` metódust a függvény minden soron történő futtatásához.
7. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Negative_Review` a „No Negative” érték 
8. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték
9. Számítsd ki és írasd ki, hány sorban szerepel az oszlopban `Positive_Review` a „No Positive” érték **és** `Negative_Review` a „No Negative” érték
### Megoldások kóddal

1. Írasd ki az éppen betöltött dataframe *alakját* a (alak a sorok és oszlopok száma)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Számítsd ki az értékelők nemzetiségeinek gyakoriságát:

   1. Hány különböző érték szerepel az oszlopban `Reviewer_Nationality` és mik ezek?
   2. Melyik értékelői nemzetiség fordul elő leggyakrabban az adatkészletben? (írasd ki az országot és az értékelések számát)?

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

3. Melyik szállodát értékelték a legtöbbször a 10 leggyakoribb értékelői nemzetiség esetében?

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

4. Hány értékelés jut egy-egy szállodára (a szállodák gyakorisága) az adatkészletben?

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
   
   Feltűnhet, hogy az adatkészletben megszámolt *értékelések* eredménye nem egyezik meg a következő értékkel: `Total_Number_of_Reviews`. Nem egyértelmű, hogy az adatkészletben szereplő érték a szálloda összes értékelését jelöli-e, amelyek közül nem mindegyiket kaparták le, vagy más számítás eredménye. `Total_Number_of_Reviews` a bizonytalanság miatt nem használjuk a modellben.

5. Bár van egy `Average_Score` oszlop az adatkészlet minden szállodájához, átlagpontszámot is számíthatsz úgy, hogy (az adott szálloda összes értékelői pontszámának átlagát veszed az adatkészletben). Adj hozzá egy új oszlopot a dataframe-edhez, ennek az oszlopfejléce legyen `Calc_Average_Score` és ez tartalmazza a kiszámított átlagot. Írasd ki az oszlopokat `Hotel_Name`, `Average_Score`, valamint `Calc_Average_Score`.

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

   Az is felmerülhet benned, hogy miért tér el olykor a `Average_Score` érték a kiszámított átlagpontszámtól. Mivel nem tudhatjuk, hogy egyes értékek miért egyeznek meg, míg mások eltérnek, ebben az esetben a legbiztonságosabb, ha a rendelkezésünkre álló értékelési pontszámokból magunk számítjuk ki az átlagot. Az eltérések általában nagyon kicsik; íme azok a szállodák, amelyeknél a legnagyobb az eltérés az adatkészletben szereplő átlag és a kiszámított átlag között:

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

   Mivel mindössze 1 szállodánál nagyobb az eltérés a pontszámok között 1-nél, valószínűleg figyelmen kívül hagyhatjuk az eltérést, és használhatjuk a kiszámított átlagpontszámot.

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

## Másik megoldás

Egy másik módszer az elemek megszámolására: Lambdák helyett használd a sum függvényt a sorok megszámlálásához:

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

   Talán észrevetted, hogy 127 olyan sor van, amelyben az oszlopok értéke egyszerre „No Negative” és „No Positive” `Negative_Review` és `Positive_Review` sorrendben. Ez azt jelenti, hogy az értékelő adott a szállodának egy számszerű pontszámot, de nem írt sem pozitív, sem negatív értékelést. Szerencsére ez kevés sort érint (127 az 515738-ból, vagyis 0,02%), így valószínűleg nem fogja torzítani a modellünket vagy az eredményeinket egyik irányba sem. Arra azonban talán nem számítottál, hogy egy értékeléseket tartalmazó adatkészletben olyan sorok is lehetnek, amelyekhez nem tartozik értékelés, ezért érdemes feltárni az adatokat, hogy ilyen sorokat is felfedezz.

Most, hogy feltártad az adatkészletet, a következő leckében szűrni fogod az adatokat, és elvégzel némi érzelmi elemzést.

---
## 🚀Kihívás

Ez a lecke – ahogyan a korábbi leckékben is láttuk – bemutatja, mennyire fontos alaposan megismerni az adatokat és azok sajátosságait, mielőtt műveleteket végzünk rajtuk. A szöveges adatok különösen gondos vizsgálatot igényelnek. Nézz át különféle, sok szöveget tartalmazó adatkészleteket, és próbáld megkeresni azokat a részeket, amelyek torzítást vagy az érzelmi töltet torzulását vihetik a modellbe. 

## [A lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Ismétlés és önálló tanulás

Végezd el [ezt az NLP-tanulási útvonalat](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) hogy megismerd a beszédet és a sok szöveget tartalmazó modellek készítésekor kipróbálható eszközöket.

## Feladat 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->