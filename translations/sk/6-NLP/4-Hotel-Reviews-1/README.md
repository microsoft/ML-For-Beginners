# Analýza sentimentu recenzií hotelov – spracovanie údajov

V tejto časti použijete techniky z predchádzajúcich lekcií na prieskumnú analýzu veľkého súboru údajov. Keď dobre pochopíte užitočnosť jednotlivých stĺpcov, naučíte sa: 

- ako odstrániť nepotrebné stĺpce
- ako vypočítať nové údaje na základe existujúcich stĺpcov
- ako uložiť výsledný súbor údajov na použitie v záverečnej úlohe

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Úvod

Doteraz ste sa naučili, že textové údaje sa značne líšia od číselných údajov. Ak text napísal alebo vyslovil človek, možno ho analyzovať a hľadať v ňom vzory a frekvencie, sentiment a význam. V tejto lekcii sa pozriete na skutočný súbor údajov a reálnu úlohu: **[515 000 recenzií hotelov v Európe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** a jeho [licencia CC0: voľné dielo](https://creativecommons.org/publicdomain/zero/1.0/). Údaje boli získané z verejných zdrojov na Booking.com. Autorom súboru údajov je Jiashen Liu.

### Príprava

Budete potrebovať:

* možnosť spúšťať notebooky .ipynb pomocou Pythonu 3
* pandas
* NLTK, [ktorý si treba nainštalovať lokálne](https://www.nltk.org/install.html)
* súbor údajov dostupný na Kaggle [515 000 recenzií hotelov v Európe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozbalení má približne 230 MB. Stiahnite si ho do koreňového `/data` priečinka priradeného k týmto lekciám o NLP.

## Prieskumná analýza údajov

Táto úloha predpokladá, že vytvárate odporúčacieho chatbota pre hotely, ktorý využíva analýzu sentimentu a skóre recenzií hostí. Súbor údajov, ktorý budete používať, obsahuje recenzie 1493 rôznych hotelov v 6 mestách. 

Pomocou Pythonu, súboru údajov s recenziami hotelov a analýzy sentimentu v NLTK môžete zistiť:

* Ktoré slová a frázy sa v recenziách používajú najčastejšie?
* Sú oficiálne *označenia* popisujúce hotel v súlade so skóre recenzií (napríklad, či sú negatívnejšie recenzie konkrétneho hotela od skupiny  *Rodina s malými deťmi* než od *Cestujúci sám*, čo by mohlo naznačovať, že je vhodnejší pre *cestujúcich osamote*?)
* „Súhlasia“ skóre sentimentu NLTK s číselným skóre recenzie hotela?

#### Súbor údajov

Pozrime sa na súbor údajov, ktorý ste stiahli a uložili lokálne. Otvorte ho v editore, napríklad vo VS Code alebo aj v Exceli.

Hlavičky v súbore údajov sú tieto:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, značky, days_since_review, zem. šírka, zem. dĺžka*

Tu sú zoskupené spôsobom, ktorý by mohol uľahčiť ich preskúmanie: 
##### Stĺpce o hoteloch

* `Hotel_Name`, `Hotel_Address`, `lat` (zemepisná šírka), `lng` (zemepisná dĺžka)
  * Pomocou *zemepisnej šírky* a *zemepisnej dĺžky* by ste mohli v Pythone vykresliť mapu s polohami hotelov (a prípadne ich farebne odlíšiť podľa negatívnych a pozitívnych recenzií)
  * Hotel_Address pre nás zjavne nie je veľmi užitočná, preto ju pravdepodobne nahradíme názvom krajiny, aby sa údaje ľahšie triedili a vyhľadávali

**Stĺpce s metadátami hodnotenia hotelov**

* `Average_Score`
  * Podľa autora súboru údajov tento stĺpec obsahuje *priemerné skóre hotela vypočítané na základe najnovšieho komentára za posledný rok*. Zdá sa, že ide o nezvyčajný spôsob výpočtu skóre, ale keďže takto boli údaje získané, zatiaľ ho môžeme považovať za správny. 
  
  ✅ Dokážete na základe ostatných stĺpcov v týchto údajoch vymyslieť iný spôsob výpočtu priemerného skóre?

* `Total_Number_of_Reviews`
  * Celkový počet recenzií, ktoré hotel dostal – nie je jasné, (ak nenapíšeme kód,) či sa to vzťahuje na recenzie v súbore údajov.
* `Additional_Number_of_Scoring`
  * Znamená to, že bolo zadané skóre recenzie, ale recenzent nenapísal pozitívnu ani negatívnu recenziu

**Stĺpce s recenziami**

- `Reviewer_Score`
  - Ide o číselnú hodnotu s najviac jedným desatinným miestom, ktorá sa pohybuje medzi minimálnou a maximálnou hodnotou 2.5 a 10
  - Nie je vysvetlené, prečo je najnižšie možné skóre 2.5
- `Negative_Review`
  - Ak recenzent nič nenapísal, toto pole bude obsahovať "**Bez negatívneho hodnotenia**"
  - Upozorňujeme, že recenzent môže v stĺpci s negatívnou recenziou napísať pozitívnu recenziu (napríklad „na tomto hoteli nie je nič zlé“)
- `Review_Total_Negative_Word_Counts`
  - Vyšší počet negatívnych slov znamená nižšie skóre (ak nezohľadníme sentiment)
- `Positive_Review`
  - Ak recenzent nič nenapísal, toto pole bude obsahovať "**Bez pozitívneho hodnotenia**"
  - Upozorňujeme, že recenzent môže v stĺpci s pozitívnou recenziou napísať negatívnu recenziu (napríklad „na tomto hoteli nie je vôbec nič dobré“)
- `Review_Total_Positive_Word_Counts`
  - Vyšší počet pozitívnych slov znamená vyššie skóre (ak nezohľadníme sentiment)
- `Review_Date` a `days_since_review`
  - Na recenziu možno uplatniť mieru aktuálnosti alebo zastaranosti (staršie recenzie nemusia byť také presné ako novšie, pretože sa zmenilo vedenie hotela, prebehla rekonštrukcia, pribudol bazén a podobne)
- `Tags`
  - Ide o krátke opisy, ktoré si recenzent môže vybrať na charakterizovanie typu hosťa, ktorým bol (napríklad jednotlivec alebo rodina), typu izby, dĺžky pobytu a spôsobu odoslania recenzie. 
  - Žiaľ, používanie týchto značiek je problematické. Pozrite si nasledujúcu časť, ktorá sa zaoberá ich užitočnosťou

**Stĺpce o recenzentoch**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Toto by mohlo byť faktorom v odporúčacom modeli. Mohli by ste napríklad zistiť, či je pravdepodobnejšie, že recenzenti s množstvom recenzií, ktorých napísali stovky, budú písať negatívne, a nie pozitívne hodnotenia. Recenzent konkrétnej recenzie však nie je označený jedinečným kódom, a preto ho nemožno prepojiť so skupinou recenzií. Existuje 30 recenzentov so 100 alebo viacerými recenziami, no je ťažké predstaviť si, ako by to mohlo pomôcť odporúčaciemu modelu.
- `Reviewer_Nationality`
  - Niektorí si môžu myslieť, že ľudia určitých národností častejšie píšu pozitívne alebo negatívne recenzie pre svoje národnostné sklony. Pri vnášaní takýchto anekdotických predstáv do modelov buďte opatrní. Ide o národnostné (a niekedy aj rasové) stereotypy. Každý recenzent bol jednotlivec, ktorý napísal recenziu na základe vlastnej skúsenosti. Tú mohlo ovplyvniť množstvo faktorov, napríklad predchádzajúce pobyty v hoteloch, vzdialenosť cestovania či osobná povaha. Ťažko odôvodniť názor, že príčinou skóre recenzie bola národnosť recenzenta.

##### Príklady

| Priemerné skóre | Celkový počet recenzií | Skóre recenzenta | Negatívna <br />recenzia                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitívna recenzia                 | Značky                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | V súčasnosti to nie je hotel, ale stavenisko. Od skorého rána a počas celého dňa ma terorizoval neprijateľný stavebný hluk, keď som si po dlhej ceste oddychoval a pracoval v izbe. Ľudia celý deň pracovali, napríklad používali zbíjačky vo vedľajších izbách. Požiadal som o zmenu izby, ale žiadna tichá izba nebola k dispozícii. Aby toho nebolo málo, účtovali mi príliš veľa. Keďže som mal veľmi skorý let, večer som sa odhlásil a dostal som správny účet. O deň neskôr mi hotel bez môjho súhlasu strhol ďalšiu sumu, ktorá prekročila rezervovanú cenu. Je to hrozné miesto. Netrestajte sa tým, že si tu niečo rezervujete. | Nič. Hrozné miesto. Držte sa od neho ďalej. | Služobná cesta                                Dvojica, štandardná dvojlôžková izba, pobyt na 2 noci |

Ako vidíte, tento hosť nemal v hoteli príjemný pobyt. Hotel má dobré priemerné skóre 7.8 a 1945 recenzií, no tento recenzent mu dal 2.5 a napísal 115 slov o tom, aký negatívny bol jeho pobyt. Keby do stĺpca Positive_Review nenapísal vôbec nič, mohli by ste usúdiť, že pobyt nemal žiadne pozitíva. Žiaľ, napísal 7 varovných slov. Ak by sme počítali iba slová a nezohľadňovali ich význam ani sentiment, mohli by sme skreslene vnímať zámer recenzenta. Je zvláštne, že jeho skóre 2.5 je mätúce: ak bol pobyt v hoteli taký zlý, prečo mu vôbec dal nejaké body? Pri podrobnom skúmaní súboru údajov zistíte, že najnižšie možné skóre je 2.5, nie 0. Najvyššie možné skóre je 10.

##### Značky

Ako sme už spomenuli, na prvý pohľad dáva použitie `Tags` na kategorizáciu údajov zmysel. Tieto značky však, žiaľ, nie sú štandardizované. To znamená, že v jednom hoteli môžu byť dostupné možnosti *Jednolôžková izba*, *Dvojlôžková izba s oddelenými posteľami*, a *Dvojlôžková izba*, zatiaľ čo v ďalšom hoteli sú to *Jednolôžková izba Deluxe*, *Izba Classic Queen*, a *Izba Executive King*. Môže ísť o rovnaké veci, ale variácií je tak veľa, že sa naskytá otázka:

1. Pokúsiť sa previesť všetky výrazy na jednotný štandard je veľmi náročné, pretože v každom prípade nie je jasné, ako by sa mal prevod vykonať (napr. *Klasická jednolôžková izba* sa mapuje na *Jednolôžkovú izbu* no *Izbu Superior Queen s výhľadom na záhradu vo vnútrobloku alebo na mesto* je oveľa ťažšie namapovať)

1. Môžeme použiť prístup NLP a merať frekvenciu určitých výrazov, napríklad *Jednotlivec*, *Služobný cestujúci*, alebo *Rodina s malými deťmi* v kontexte jednotlivých hotelov a zohľadniť ich pri odporúčaní  

Značky zvyčajne tvoria (no nie vždy) jedno pole obsahujúce zoznam 5 až 6 hodnôt oddelených čiarkami, ktoré zodpovedajú týmto položkám: *Typ cesty*, *Typ hostí*, *Typ izby*, *Počet nocí*, a *Typ zariadenia, z ktorého bola odoslaná recenzia*. Keďže však niektorí recenzenti nevyplnia každé pole (niektoré môžu nechať prázdne), hodnoty nie sú vždy v rovnakom poradí.

Ako príklad uveďme *Typ skupiny*. V tomto poli je 1025 jedinečných možností v `Tags` stĺpci a, žiaľ, iba niektoré z nich označujú skupinu (niektoré označujú napríklad typ izby). Ak vyfiltrujete iba položky, v ktorých sa spomína rodina, vo výsledkoch sa objaví veľa položiek označujúcich *rodinnú izbu* . Ak zahrniete aj výraz *s*, teda počítate hodnoty obsahujúce výraz *Rodina s* , výsledky budú lepšie: vo viac ako 80 000 z 515 000 výsledkov sa nachádza fráza „Rodina s malými deťmi“ alebo „Rodina so staršími deťmi“.

To znamená, že stĺpec so značkami nie je úplne zbytočný, ale jeho využiteľnosť si vyžiada trochu práce.

##### Priemerné skóre hotelov

V súbore údajov je niekoľko zvláštností alebo nezrovnalostí, ktorým neviem prísť na koreň. Uvádzam ich tu, aby ste o nich vedeli pri tvorbe modelov. Ak na to prídete, dajte nám, prosím, vedieť v diskusii!

Súbor údajov obsahuje tieto stĺpce súvisiace s priemerným skóre a počtom recenzií: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel s najväčším počtom recenzií v tomto súbore údajov je *Britannia International Hotel Canary Wharf* s 4789 recenziami z celkového počtu 515 000. Ak sa však pozrieme na hodnotu `Total_Number_of_Reviews` tohto hotela, je to 9086. Mohli by ste usúdiť, že existuje oveľa viac skóre bez recenzií, a preto by sme možno mali pripočítať hodnotu zo stĺpca `Additional_Number_of_Scoring` . Táto hodnota je 2682 a po jej pripočítaní k 4789 dostaneme 7471, čo je stále o 1615 menej než `Total_Number_of_Reviews`. 

Ak vezmete do úvahy `Average_Score` stĺpce, mohli by ste usúdiť, že ide o priemer recenzií v súbore údajov. Opis na Kaggle však znie: "*Priemerné skóre hotela vypočítané na základe najnovšieho komentára za posledný rok*". To sa nezdá byť veľmi užitočné, ale môžeme vypočítať vlastný priemer na základe skóre recenzií v súbore údajov. Pri použití toho istého hotela ako príkladu je priemerné skóre hotela uvedené ako 7.1, no vypočítané skóre (priemerné skóre recenzentov *v* súbore údajov) je 6.8. Je to blízka, no nie rovnaká hodnota, a môžeme len predpokladať, že skóre uvedené v `Additional_Number_of_Scoring` recenziách zvýšili priemer na 7.1. Keďže toto tvrdenie nemožno nijako overiť ani dokázať, je ťažké použiť mu dôverovať `Average_Score`, `Additional_Number_of_Scoring` a `Total_Number_of_Reviews` ak vychádzajú z údajov, ktoré nemáme, alebo sa na ne odvolávajú.

Situáciu ďalej komplikuje fakt, že hotel s druhým najvyšším počtom recenzií má vypočítané priemerné skóre 8.12 a skóre v súbore údajov `Average_Score` je 8.1. Je toto správne skóre len náhoda, alebo ide pri prvom hoteli o nezrovnalosť? 

Ak by sme predpokladali, že tieto hotely sú odľahlé hodnoty a že väčšina hodnôt sa zhoduje (no niektoré sa z nejakého dôvodu nezhodujú) v nasledujúcej časti napíšeme krátky program, ktorý preskúma hodnoty v súbore údajov a určí, ako ich správne používať (alebo nepoužívať) .

> 🚨 Upozornenie
>
> Pri práci s týmto súborom údajov napíšete kód, ktorý vypočíta niečo z textu bez toho, aby ste ho museli sami čítať alebo analyzovať. To je podstata NLP: interpretovať význam alebo sentiment bez toho, aby to musel robiť človek. Je však možné, že si prečítate niektoré negatívne recenzie. Odporúčam vám to nerobiť, pretože nemusíte. Niektoré z nich sú hlúpe alebo obsahujú irelevantné negatívne hodnotenia hotelov, napríklad „Počasie nebolo skvelé“ – niečo, čo hotel, ani vlastne nikto iný, nemôže ovplyvniť. Niektoré recenzie však majú aj temnú stránku. Niekedy sú negatívne recenzie rasistické, sexistické alebo diskriminačné voči starším ľuďom. Je to poľutovaniahodné, no pri súbore údajov získanom z verejnej webovej stránky sa to dá očakávať. Niektorí recenzenti píšu recenzie, ktoré by vám mohli pripadať nevkusné, nepríjemné alebo rozrušujúce. Radšej nechajte kód zmerať sentiment, než by ste si ich mali čítať a rozrušiť sa. Treba však povedať, že takýchto vecí sa dopúšťa len menšina, no predsa sa vyskytujú. 

## Cvičenie – skúmanie údajov
### Načítanie údajov

To už stačilo vizuálneho skúmania údajov. Teraz napíšete kód a získate odpovede! Táto časť používa knižnicu pandas. Vašou prvou úlohou je uistiť sa, že dokážete načítať a prečítať údaje CSV. Knižnica pandas obsahuje rýchly nástroj na načítanie súborov CSV a výsledok sa uloží do dátového rámca, podobne ako v predchádzajúcich lekciách. Súbor CSV, ktorý načítavame, má vyše pol milióna riadkov, no iba 17 stĺpcov. Pandas ponúka množstvo účinných spôsobov práce s dátovým rámcom vrátane možnosti vykonávať operácie v každom riadku. 

Od tejto chvíle budú v lekcii uvedené úryvky kódu, vysvetlenia kódu a diskusia o tom, čo výsledky znamenajú. Použite priložený _notebook.ipynb_ pre svoj kód.

Začnime načítaním dátového súboru, ktorý budete používať:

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

Teraz, keď sú údaje načítané, môžeme s nimi vykonávať rôzne operácie. Tento kód ponechajte v hornej časti programu aj pre nasledujúcu časť.

## Preskúmanie údajov

V tomto prípade sú údaje už *vyčistené*, čo znamená, že sú pripravené na spracovanie a neobsahujú znaky v iných jazykoch, ktoré by mohli zmiasť algoritmy očakávajúce iba anglické znaky. 

✅ Možno budete pracovať s údajmi, ktoré si pred použitím techník NLP vyžadujú počiatočné spracovanie a úpravu formátu, no tentoraz to tak nie je. Ako by ste postupovali, keby ste museli spracovať znaky iných jazykov?

Chvíľu sa uistite, že po načítaní údajov ich dokážete preskúmať pomocou kódu. Je veľmi ľahké zamerať sa na `Negative_Review` a `Positive_Review` stĺpce. Obsahujú prirodzený text, ktorý majú spracovať vaše algoritmy NLP. Ale počkajte! Skôr než sa pustíte do NLP a analýzy sentimentu, podľa nasledujúceho kódu overte, či sa hodnoty v súbore údajov zhodujú s hodnotami, ktoré vypočítate pomocou pandas.

## Operácie s dátovým rámcom

Prvou úlohou v tejto lekcii je pomocou kódu, ktorý preskúma dátový rámec, overiť správnosť nasledujúcich tvrdení (bez toho, aby ste ho menili).

> Rovnako ako pri mnohých programátorských úlohách existuje niekoľko spôsobov, ako ich vyriešiť. Dobrou radou však je zvoliť čo najjednoduchší a najľahší spôsob, najmä ak bude kód v budúcnosti ľahšie pochopiť, keď sa k nemu vrátite. Dátové rámce majú rozsiahle API, ktoré často ponúka účinný spôsob, ako dosiahnuť to, čo potrebujete.

Nasledujúce otázky považujte za programátorské úlohy a pokúste sa na ne odpovedať bez toho, aby ste si pozreli riešenie. 

1. Vypíšte *tvar* práve načítaného dátového rámca (tvar predstavuje počet riadkov a stĺpcov)
2. Vypočítajte počet recenzií podľa národnosti recenzenta:
   1. Koľko rôznych hodnôt obsahuje stĺpec `Reviewer_Nationality` a aké sú to hodnoty?
   2. Ktorá národnosť recenzenta sa v súbore údajov vyskytuje najčastejšie (vypíšte krajinu a počet recenzií)?
   3. Ktorých ďalších 10 národností sa vyskytuje najčastejšie a koľko recenzií pripadá na každú z nich?
3. Ktorý hotel mal najviac recenzií pri každej z 10 najčastejších národností recenzentov?
4. Koľko recenzií pripadá na každý hotel (počet recenzií hotela) v súbore údajov?
5. Hoci je k dispozícii `Average_Score` stĺpec pre každý hotel v súbore údajov, môžete vypočítať aj priemerné skóre (ako priemer všetkých skóre recenzentov v súbore údajov pre každý hotel). Pridajte do dátového rámca nový stĺpec s hlavičkou `Calc_Average_Score` obsahujúci vypočítaný priemer. 
6. Majú niektoré hotely rovnaké (zaokrúhlené na jedno desatinné miesto) `Average_Score` a `Calc_Average_Score`?
   1. Skúste napísať funkciu Pythonu, ktorá prijme sériu (riadok) ako argument, porovná hodnoty a vypíše správu, ak sa hodnoty nerovnajú. Potom pomocou metódy `.apply()` spracujte pomocou tejto funkcie každý riadok.
7. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Negative_Review` hodnotu „No Negative“ 
8. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“
9. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“ **a** `Negative_Review` hodnotu „No Negative“
### Riešenia pomocou kódu

1. Vypíšte *tvar* práve načítaného dátového rámca (tvar predstavuje počet riadkov a stĺpcov)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Vypočítajte počet recenzií podľa národnosti recenzenta:

   1. Koľko rôznych hodnôt obsahuje stĺpec `Reviewer_Nationality` a aké sú to hodnoty?
   2. Ktorá národnosť recenzenta sa v súbore údajov vyskytuje najčastejšie (vypíšte krajinu a počet recenzií)?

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

   3. Ktorých ďalších 10 národností sa vyskytuje najčastejšie a koľko recenzií pripadá na každú z nich?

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

3. Ktorý hotel mal najviac recenzií pri každej z 10 najčastejších národností recenzentov?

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

4. Koľko recenzií pripadá na každý hotel (počet recenzií hotela) v súbore údajov?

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
   
   Možno ste si všimli, že počet *zaznamenaný v súbore údajov* sa nezhoduje s hodnotou v `Total_Number_of_Reviews`. Nie je jasné, či táto hodnota v súbore údajov predstavuje celkový počet recenzií hotela, z ktorých sa však nepodarilo získať všetky, alebo či bola vypočítaná iným spôsobom. `Total_Number_of_Reviews` sa pre túto nejasnosť v modeli nepoužíva.

5. Hoci je k dispozícii `Average_Score` stĺpec pre každý hotel v súbore údajov, môžete vypočítať aj priemerné skóre (ako priemer všetkých skóre recenzentov v súbore údajov pre každý hotel). Pridajte do dátového rámca nový stĺpec s hlavičkou `Calc_Average_Score` obsahujúci vypočítaný priemer. Vypíšte stĺpce `Hotel_Name`, `Average_Score`a `Calc_Average_Score`.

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

   Možno vás tiež zaujíma hodnota `Average_Score` a dôvod, prečo sa niekedy líši od vypočítaného priemerného skóre. Keďže nevieme, prečo sa niektoré hodnoty zhodujú a iné sa líšia, v tomto prípade je najbezpečnejšie vypočítať priemer sami na základe dostupných skóre recenzií. Rozdiely sú zvyčajne veľmi malé. Tu sú hotely s najväčšou odchýlkou medzi priemerom v súbore údajov a vypočítaným priemerom:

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

   Keďže rozdiel v skóre väčší ako 1 má iba jeden hotel, pravdepodobne môžeme tento rozdiel ignorovať a použiť vypočítané priemerné skóre.

6. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Negative_Review` hodnotu „No Negative“ 

7. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“

8. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“ **a** `Negative_Review` hodnotu „No Negative“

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

## Iný spôsob

Ďalším spôsobom je spočítať položky bez použitia lambda funkcií a na spočítanie riadkov použiť sum:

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

   Možno ste si všimli, že v 127 riadkoch sa v stĺpcoch nachádzajú hodnoty „No Negative“ aj „No Positive“ `Negative_Review` a `Positive_Review` v tomto poradí. Znamená to, že recenzent hotel ohodnotil číselným skóre, ale nenapísal ani pozitívnu, ani negatívnu recenziu. Našťastie ide o malý počet riadkov (127 z 515738, čiže 0,02 %), takže to pravdepodobne nijako neovplyvní náš model ani výsledky. Možno ste však nečakali, že súbor údajov s recenziami bude obsahovať riadky bez recenzií, preto sa oplatí preskúmať údaje a vyhľadať takéto riadky.

Teraz, keď ste súbor údajov preskúmali, v nasledujúcej lekcii údaje odfiltrujete a pridáte analýzu sentimentu.

---
## 🚀 Výzva

Táto lekcia ukazuje, podobne ako predchádzajúce lekcie, aké dôležité je dôkladne poznať svoje údaje a ich úskalia ešte predtým, ako s nimi začnete pracovať. Údaje založené na texte si vyžadujú osobitne pozorné preskúmanie. Preskúmajte rôzne súbory údajov s veľkým množstvom textu a zistite, či v nich nájdete faktory, ktoré by mohli do modelu vniesť skreslenie alebo ovplyvniť sentiment. 

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Opakovanie a samostatné štúdium

Absolvujte [túto vzdelávaciu cestu o NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) a oboznámte sa s nástrojmi, ktoré môžete vyskúšať pri tvorbe modelov pracujúcich s rečou a textom.

## Zadanie 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->