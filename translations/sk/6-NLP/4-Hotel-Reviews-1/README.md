# Analýza sentimentu v recenziách hotelov – spracovanie údajov

V tejto časti použijete techniky z predchádzajúcich lekcií na prieskumnú analýzu veľkej množiny údajov. Keď dobre porozumiete užitočnosti jednotlivých stĺpcov, naučíte sa: 

- odstrániť nepotrebné stĺpce
- vypočítať nové údaje na základe existujúcich stĺpcov
- uložiť výslednú množinu údajov na použitie v záverečnej úlohe

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Úvod

Doteraz ste sa naučili, že textové údaje sa dosť líšia od číselných údajov. Ak ide o text, ktorý napísal alebo vyslovil človek, možno ho analyzovať a hľadať v ňom vzorce a frekvencie, sentiment a význam. V tejto lekcii sa pustíte do práce so skutočnou množinou údajov a skutočnou výzvou: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** a má licenciu [CC0: verejná doména](https://creativecommons.org/publicdomain/zero/1.0/). Údaje boli zozbierané z verejných zdrojov na Booking.com. Tvorcom množiny údajov je Jiashen Liu.

### Príprava

Budete potrebovať:

* možnosť spúšťať notebooky .ipynb v jazyku Python 3
* pandas
* NLTK, [ktorý by ste si mali nainštalovať lokálne](https://www.nltk.org/install.html)
* množinu údajov dostupnú na Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozbalení má približne 230 MB. Stiahnite si ju do koreňového `/data` priečinka týchto lekcií o NLP.

## Prieskumná analýza údajov

Táto úloha predpokladá, že vytvárate hotelového odporúčacieho robota, ktorý využíva analýzu sentimentu a skóre recenzií hostí. Množina údajov, ktorú budete používať, obsahuje recenzie 1493 rôznych hotelov v 6 mestách. 

Pomocou jazyka Python, množiny údajov s recenziami hotelov a analýzy sentimentu v NLTK môžete zistiť:

* Ktoré slová a frázy sa v recenziách používajú najčastejšie?
* Sú oficiálne *štítky* opisujúce hotel v súlade so skóre recenzií (napr. či sú recenzie konkrétneho hotela negatívnejšie od  *rodín s malými deťmi* než od *osôb cestujúcich osamote*, čo by mohlo naznačovať, že je vhodnejší pre *osoby cestujúce osamote*?)
* Sú skóre sentimentu NLTK v „zhode“ s číselným skóre recenzie od hosťa?

#### Množina údajov

Pozrime sa na množinu údajov, ktorú ste stiahli a uložili lokálne. Otvorte súbor v editore, napríklad vo VS Code alebo aj v Exceli.

Hlavičky v množine údajov sú tieto:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Tu sú zoskupené spôsobom, ktorý by sa mohol jednoduchšie preskúmavať: 
##### Stĺpce hotela

* `Hotel_Name`, `Hotel_Address`, `lat` (zemepisná šírka), `lng` (zemepisná dĺžka)
  * Pomocou *lat* a *lng* by ste mohli v Pythone vytvoriť mapu s polohami hotelov (a prípadne ich farebne odlíšiť podľa negatívnych a pozitívnych recenzií)
  * Hotel_Address nám zjavne veľmi nepomáha, preto ho pravdepodobne nahradíme krajinou, aby sa údaje dali jednoduchšie triediť a vyhľadávať

**Stĺpce s metarecenziami hotelov**

* `Average_Score`
  * Podľa tvorcu množiny údajov tento stĺpec obsahuje *priemerné skóre hotela vypočítané na základe najnovšieho komentára za posledný rok*. Toto sa zdá ako nezvyčajný spôsob výpočtu skóre, ale keďže ide o údaje získané zozbieraním, zatiaľ ich môžeme brať tak, ako sú. 
  
  ✅ Dokážete na základe ostatných stĺpcov v týchto údajoch vymyslieť iný spôsob výpočtu priemerného skóre?

* `Total_Number_of_Reviews`
  * Celkový počet recenzií, ktoré hotel dostal – nie je jasné, (kým nenapíšeme nejaký kód,) či sa to vzťahuje na recenzie v tejto množine údajov.
* `Additional_Number_of_Scoring`
  * To znamená, že bolo udelené skóre recenzie, ale recenzent nenapísal pozitívnu ani negatívnu recenziu

**Stĺpce recenzií**

- `Reviewer_Score`
  - Ide o číselnú hodnotu s najviac jedným desatinným miestom v rozsahu od minimálnej hodnoty 2.5 po maximálnu hodnotu 10
  - Nie je vysvetlené, prečo je najnižším možným skóre 2.5
- `Negative_Review`
  - Ak recenzent nič nenapísal, toto pole bude obsahovať "**Žiadne negatíva**"
  - Upozorňujeme, že recenzent môže do stĺpca negatívnej recenzie napísať pozitívnu recenziu (napr. „na tomto hoteli nie je nič zlé“)
- `Review_Total_Negative_Word_Counts`
  - Vyšší počet negatívnych slov znamená nižšie skóre (ak nezohľadníme sentiment)
- `Positive_Review`
  - Ak recenzent nič nenapísal, toto pole bude obsahovať "**Žiadne pozitíva**"
  - Upozorňujeme, že recenzent môže do stĺpca pozitívnej recenzie napísať negatívnu recenziu (napr. „na tomto hoteli nie je vôbec nič dobré“)
- `Review_Total_Positive_Word_Counts`
  - Vyšší počet pozitívnych slov znamená vyššie skóre (ak nezohľadníme sentiment)
- `Review_Date` a `days_since_review`
  - Na recenziu by sa mohla použiť miera aktuálnosti alebo zastaranosti (staršie recenzie nemusia byť také presné ako novšie, pretože sa zmenilo vedenie hotela, prebehla rekonštrukcia alebo pribudol bazén atď.)
- `Tags`
  - Ide o stručné opisy, ktoré si recenzent môže vybrať na označenie typu hosťa, ktorým bol (napr. či cestoval sám alebo s rodinou), typu izby, dĺžky pobytu a spôsobu odoslania recenzie. 
  - Žiaľ, používanie týchto štítkov je problematické. V nasledujúcej časti sa pozrite na diskusiu o ich užitočnosti

**Stĺpce recenzentov**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Toto by mohlo byť faktorom v odporúčacom modeli, napríklad ak by ste zistili, že plodnejší recenzenti so stovkami recenzií častejšie píšu negatívne než pozitívne recenzie. Recenzent konkrétnej recenzie však nie je označený jedinečným kódom, a preto ho nemožno prepojiť so skupinou recenzií. Existuje 30 recenzentov, ktorí napísali 100 alebo viac recenzií, no nie je jasné, ako by to mohlo pomôcť odporúčaciemu modelu.
- `Reviewer_Nationality`
  - Niektorí si môžu myslieť, že príslušníci určitých národností častejšie píšu pozitívne alebo negatívne recenzie, pretože k tomu majú národné sklony. Dávajte pozor, aby sa takéto anekdotické predstavy nestali súčasťou vašich modelov. Ide o národnostné (a niekedy aj rasové) stereotypy a každý recenzent je jednotlivec, ktorý napísal recenziu na základe vlastnej skúsenosti. Jeho pohľad mohli ovplyvniť mnohé faktory, napríklad predchádzajúce pobyty v hoteloch, precestovaná vzdialenosť či osobná povaha. Ťažko obhájiť názor, že dôvodom udeleného skóre bola jeho národnosť.

##### Príklady

| Priemerné skóre | Celkový počet recenzií | Skóre recenzenta | Negatívna <br />recenzia                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozitívna recenzia                 | Štítky                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Momentálne to nie je hotel, ale stavenisko. Od skorého rána a celý deň ma pri odpočinku po dlhej ceste terorizoval neprijateľný stavebný hluk, hoci som pracoval na izbe. Ľudia celý deň pracovali, napríklad s vŕtačkami v susedných izbách. Požiadal som o zmenu izby, ale žiadna tichá izba nebola k dispozícii. Aby toho nebolo málo, účtovali mi viac, než mali. Keďže som musel odísť na veľmi skorý let, odhlásil som sa večer a dostal som správne vyúčtovanie. O deň neskôr mi hotel bez môjho súhlasu naúčtoval ďalšiu sumu nad rámec rezervovanej ceny. Je to hrozné miesto. Netrestajte sa tým, že si tu rezervujete pobyt | Nič. Hrozné miesto. Vyhnite sa mu | Služobná cesta                                Pár, štandardná dvojlôžková izba, pobyt na 2 noci |

Ako vidíte, tento hosť nemal v hoteli príjemný pobyt. Hotel má dobré priemerné skóre 7.8 a 1945 recenzií, no tento recenzent mu dal 2.5 a napísal 115 slov o tom, aký negatívny bol jeho pobyt. Keby v stĺpci Positive_Review pozitívnej recenzie nenapísal vôbec nič, mohli by ste usúdiť, že na pobyte nebolo nič pozitívne, ale napísal 7 slov, ktorými varuje ostatných. Ak by sme namiesto významu či sentimentu slov len počítali slová, mohli by sme získať skreslený obraz o zámere recenzenta. Zvláštne je, že skóre 2.5 pôsobí nejasne: ak bol pobyt v hoteli taký zlý, prečo mu vôbec udeliť nejaké body? Pri dôkladnom skúmaní množiny údajov zistíte, že najnižšie možné skóre je 2.5, nie 0. Najvyššie možné skóre je 10.

##### Štítky

Ako už bolo spomenuté, na prvý pohľad dáva zmysel použiť `Tags` na kategorizáciu údajov. Tieto štítky však, žiaľ, nie sú štandardizované, čo znamená, že v jednom hoteli môžu byť možnosti *jednolôžková izba*, *dvojlôžková izba s oddelenými posteľami*, a *dvojlôžková izba*, zatiaľ čo v ďalšom hoteli sú to *jednolôžková izba Deluxe*, *izba Classic Queen*, a *izba Executive King*. Môže ísť o rovnaké typy izieb, ale variácií je toľko, že na výber zostávajú tieto možnosti:

1. Pokúsiť sa previesť všetky výrazy na jeden štandard, čo je veľmi náročné, pretože nie je jasné, ako by sa mal v každom prípade vykonať prevod (napr. *klasická jednolôžková izba* sa mapuje na *jednolôžkovú izbu* ale *izba Superior Queen s výhľadom do nádvoria so záhradou alebo na mesto* sa mapuje oveľa ťažšie)

1. Môžeme použiť prístup NLP a merať frekvenciu určitých výrazov, napríklad *osoba cestujúca osamote*, *služobne cestujúci*, alebo *rodina s malými deťmi* v prípade jednotlivých hotelov a zohľadniť to pri odporúčaniach  

Štítky sa zvyčajne nachádzajú (no nie vždy) v jednom poli, ktoré obsahuje zoznam 5 až 6 hodnôt oddelených čiarkami a zodpovedajúcich týmto kategóriám: *typ cesty*, *typ hostí*, *typ izby*, *počet nocí*, a *typ zariadenia, z ktorého bola recenzia odoslaná*. Keďže však niektorí recenzenti nevyplnia všetky polia, (niektoré môžu nechať prázdne), hodnoty nie sú vždy v rovnakom poradí.

Ako príklad si vezmime *typ skupiny*. V tomto poli je 1025 jedinečných možností v `Tags` stĺpci a, žiaľ, iba niektoré z nich sa týkajú skupiny (niektoré označujú napríklad typ izby). Ak odfiltrujete iba tie, v ktorých sa spomína rodina, vo výsledkoch nájdete veľa položiek typu *rodinná izba* . Ak zahrniete výraz *s*, teda započítate hodnoty *rodina s* , výsledky budú lepšie: vo viac ako 80 000 z 515 000 výsledkov sa nachádza fráza „rodina s malými deťmi“ alebo „rodina so staršími deťmi“.

To znamená, že stĺpec so štítkami pre nás nie je úplne zbytočný, ale jeho využitie si vyžiada trochu práce.

##### Priemerné skóre hotela

V množine údajov je viacero zvláštností či nezrovnalostí, ktoré neviem vysvetliť. Uvádzam ich tu, aby ste o nich vedeli pri vytváraní modelov. Ak na to prídete, dajte nám vedieť v diskusii!

Množina údajov obsahuje tieto stĺpce súvisiace s priemerným skóre a počtom recenzií: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel s najväčším počtom recenzií v tejto množine údajov je *Britannia International Hotel Canary Wharf* má 4789 recenzií z celkových 515 000. Ak sa však pozrieme na `Total_Number_of_Reviews` hodnotu pre tento hotel, je to 9086. Mohli by ste usúdiť, že existuje oveľa viac skóre bez recenzií, takže by sme možno mali pripočítať hodnotu zo stĺpca `Additional_Number_of_Scoring` . Táto hodnota je 2682 a po jej pripočítaní k 4789 dostaneme 7 471, čo je stále o 1615 menej ako `Total_Number_of_Reviews`. 

Ak sa pozriete na `Average_Score` stĺpce, mohli by ste usúdiť, že ide o priemer recenzií v množine údajov, ale opis na Kaggle znie: "*Priemerné skóre hotela vypočítané na základe najnovšieho komentára za posledný rok*". Nezdá sa to veľmi užitočné, ale môžeme vypočítať vlastný priemer na základe skóre recenzií v množine údajov. Ak použijeme ten istý hotel ako príklad, priemerné skóre hotela je uvedené ako 7.1, zatiaľ čo vypočítané skóre (priemerné skóre recenzenta *v* množine údajov) je 6.8. Je to blízka, ale nie rovnaká hodnota a môžeme len hádať, že skóre uvedené v `Additional_Number_of_Scoring` recenziách zvýšilo priemer na 7.1. Keďže toto tvrdenie nemožno nijako overiť ani dokázať, je ťažké dôverovať mu alebo ho použiť `Average_Score`, `Additional_Number_of_Scoring` a `Total_Number_of_Reviews` ak vychádzajú z údajov, ktoré nemáme, alebo sa na ne odvolávajú.

Situáciu ešte viac komplikuje fakt, že hotel s druhým najvyšším počtom recenzií má vypočítané priemerné skóre 8.12 a v množine údajov `Average_Score` je uvedené skóre 8.1. Je tento správny výsledok náhoda, alebo ide pri prvom hoteli o nezrovnalosť? 

Ak pripustíme, že tento hotel môže byť odľahlou hodnotou a že väčšina hodnôt sa možno zhoduje, (no niektoré z nejakého dôvodu nie,) v ďalšom kroku napíšeme krátky program, ktorý preskúma hodnoty v množine údajov a určí, ako ich správne používať (alebo nepoužívať) .

> 🚨 Upozornenie
>
> Pri práci s týmto súborom údajov budete písať kód, ktorý vypočíta určité údaje z textu bez toho, aby ste ho museli sami čítať alebo analyzovať. To je podstata NLP: interpretovať význam alebo sentiment bez potreby ľudského zásahu. Je však možné, že si niektoré negatívne recenzie prečítate. Naliehavo vám odporúčam nerobiť to, pretože to nie je potrebné. Niektoré z nich sú hlúpe alebo obsahujú irelevantné negatívne recenzie hotelov, napríklad „Počasie nebolo skvelé“ — niečo, čo hotel, ani ktokoľvek iný, nemôže ovplyvniť. Niektoré recenzie však majú aj svoju temnú stránku. Negatívne recenzie sú niekedy rasistické, sexistické alebo diskriminujú starších ľudí. Je to poľutovaniahodné, no dá sa to očakávať pri súbore údajov získanom z verejnej webovej stránky. Niektorí recenzenti píšu recenzie, ktoré by ste mohli považovať za nevkusné, nepríjemné alebo znepokojujúce. Radšej nechajte kód zmerať sentiment, než aby ste si ich sami čítali a rozrušili sa. To však neznamená, že takíto ľudia tvoria väčšinu; aj tak sa však nájdu. 

## Cvičenie – prieskum údajov
### Načítanie údajov

Dosť bolo vizuálneho skúmania údajov; teraz napíšete kód a získate odpovede! V tejto časti sa používa knižnica pandas. Vašou úplne prvou úlohou je zabezpečiť, aby ste vedeli načítať a čítať údaje CSV. Knižnica pandas obsahuje rýchly načítavač súborov CSV a výsledok sa uloží do dátového rámca, rovnako ako v predchádzajúcich lekciách. Načítavame súbor CSV s viac ako pol miliónom riadkov, ale iba 17 stĺpcami. Pandas ponúka množstvo účinných spôsobov práce s dátovým rámcom vrátane možnosti vykonávať operácie v každom riadku. 

Od tejto chvíle v lekcii nájdete úryvky kódu, vysvetlenia kódu a diskusiu o tom, čo výsledky znamenajú. Použite priložený súbor _notebook.ipynb_ na písanie kódu.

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

V tomto prípade sú údaje už *vyčistené*, to znamená, že sú pripravené na spracovanie a neobsahujú znaky v iných jazykoch, ktoré by mohli zmiasť algoritmy očakávajúce iba anglické znaky. 

✅ Možno budete pracovať s údajmi, ktoré si pred použitím techník NLP vyžadujú počiatočné spracovanie a úpravu formátu, no tentoraz to tak nie je. Ako by ste postupovali pri práci so znakmi iných jazykov?

Na chvíľu sa zastavte a overte, či po načítaní údajov dokážete preskúmať ich obsah pomocou kódu. Je veľmi ľahké chcieť sa zamerať na `Negative_Review` a `Positive_Review` stĺpce. Obsahujú prirodzený text, ktorý majú spracovať vaše algoritmy NLP. Ale počkajte! Skôr než sa pustíte do NLP a analýzy sentimentu, spustite nasledujúci kód a overte, či sa hodnoty uvedené v súbore údajov zhodujú s hodnotami, ktoré vypočítate pomocou pandas.

## Operácie s dátovým rámcom

Prvou úlohou v tejto lekcii je overiť, či sú nasledujúce tvrdenia správne. Napíšte kód, ktorý preskúma dátový rámec (bez toho, aby ho zmenil).

> Podobne ako pri mnohých programovacích úlohách existuje viacero spôsobov, ako ich vyriešiť. Dobrou radou je zvoliť čo najjednoduchší a najzrozumiteľnejší spôsob, najmä ak sa vám bude k tomuto kódu v budúcnosti ľahšie vracať. Dátové rámce majú rozsiahle API, ktoré často ponúka účinný spôsob, ako dosiahnuť požadovaný výsledok.

K nasledujúcim otázkam pristupujte ako k programovacím úlohám a skúste na ne odpovedať bez toho, aby ste si pozreli riešenie. 

1. Vypíšte *shape* práve načítaného dátového rámca (shape predstavuje počet riadkov a stĺpcov)
2. Vypočítajte početnosť štátnych príslušností recenzentov:
   1. Koľko jedinečných hodnôt obsahuje stĺpec `Reviewer_Nationality` a aké sú to hodnoty?
   2. Ktorá štátna príslušnosť recenzenta sa v súbore údajov vyskytuje najčastejšie (vypíšte krajinu a počet recenzií)?
   3. Ktorých ďalších 10 štátnych príslušností sa vyskytuje najčastejšie a aká je ich početnosť?
3. Ktorý hotel má najviac recenzií v každej z 10 najčastejších štátnych príslušností recenzentov?
4. Koľko recenzií pripadá na každý hotel (početnosť hotelov) v súbore údajov?
5. Hoci je k dispozícii `Average_Score` stĺpec pre každý hotel v súbore údajov, môžete vypočítať aj priemerné skóre (získaním priemeru všetkých skóre recenzentov v súbore údajov pre každý hotel). Pridajte do dátového rámca nový stĺpec s názvom `Calc_Average_Score` obsahujúci vypočítaný priemer. 
6. Majú niektoré hotely rovnaké (zaokrúhlené na jedno desatinné miesto) `Average_Score` a `Calc_Average_Score`?
   1. Skúste napísať funkciu Pythonu, ktorá prijme Series (riadok) ako argument a porovná hodnoty. Ak sa hodnoty nerovnajú, vypíše správu. Potom použite metódu `.apply()` na spracovanie každého riadka pomocou tejto funkcie.
7. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Negative_Review` hodnotu „No Negative“ 
8. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“
9. Vypočítajte a vypíšte počet riadkov, v ktorých má stĺpec `Positive_Review` hodnotu „No Positive“ **a** `Negative_Review` hodnotu „No Negative“
### Riešenia v kóde

1. Vypíšte *shape* práve načítaného dátového rámca (shape predstavuje počet riadkov a stĺpcov)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Vypočítajte početnosť štátnych príslušností recenzentov:

   1. Koľko jedinečných hodnôt obsahuje stĺpec `Reviewer_Nationality` a aké sú to hodnoty?
   2. Ktorá štátna príslušnosť recenzenta sa v súbore údajov vyskytuje najčastejšie (vypíšte krajinu a počet recenzií)?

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

   3. Ktorých ďalších 10 štátnych príslušností sa vyskytuje najčastejšie a aká je ich početnosť?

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

3. Ktorý hotel má najviac recenzií v každej z 10 najčastejších štátnych príslušností recenzentov?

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

4. Koľko recenzií pripadá na každý hotel (početnosť hotelov) v súbore údajov?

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
   
   Možno ste si všimli, že počet *započítaný v súbore údajov* sa nezhoduje s hodnotou v `Total_Number_of_Reviews`. Nie je jasné, či táto hodnota v súbore údajov predstavovala celkový počet recenzií hotela, z ktorých sa však nezískali všetky, alebo či bola vypočítaná iným spôsobom. `Total_Number_of_Reviews` sa preto v modeli nepoužíva.

5. Hoci je k dispozícii `Average_Score` stĺpec pre každý hotel v súbore údajov, môžete vypočítať aj priemerné skóre (získaním priemeru všetkých skóre recenzentov v súbore údajov pre každý hotel). Pridajte do dátového rámca nový stĺpec s názvom `Calc_Average_Score` obsahujúci vypočítaný priemer. Vypíšte stĺpce `Hotel_Name`, `Average_Score`a `Calc_Average_Score`.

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

   Možno vás zaujíma aj hodnota `Average_Score` a dôvod, prečo sa niekedy líši od vypočítaného priemerného skóre. Keďže nevieme, prečo sa niektoré hodnoty zhodujú a iné sa líšia, v tomto prípade je najbezpečnejšie vypočítať priemer sami pomocou dostupných skóre recenzií. Rozdiely sú zvyčajne veľmi malé. Tu sú hotely s najväčšou odchýlkou medzi priemerom v súbore údajov a vypočítaným priemerom:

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

   Keďže iba jeden hotel má rozdiel skóre väčší ako 1, pravdepodobne môžeme tento rozdiel ignorovať a použiť vypočítané priemerné skóre.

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

## Ďalší spôsob

Ďalší spôsob, ako spočítať položky bez lambd a pomocou sum spočítať riadky:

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

   Možno ste si všimli, že 127 riadkov obsahuje pre stĺpce hodnoty „No Negative“ aj „No Positive“ `Negative_Review` a `Positive_Review` v uvedenom poradí. To znamená, že recenzent udelil hotelu číselné skóre, ale nenapísal pozitívnu ani negatívnu recenziu. Našťastie ide o malý počet riadkov (127 z 515738, čiže 0,02 %), takže to pravdepodobne nijako neskreslí náš model ani výsledky. Možno ste však nečakali, že súbor údajov s recenziami bude obsahovať riadky bez recenzií, preto sa oplatí preskúmať údaje a nájsť takéto riadky.

Teraz, keď ste preskúmali súbor údajov, v nasledujúcej lekcii údaje vyfiltrujete a pridáte analýzu sentimentu.

---
## 🚀 Výzva

Táto lekcia ukazuje, ako sme videli aj v predchádzajúcich lekciách, aké dôležité je dôkladne porozumieť svojim údajom a ich nedostatkom predtým, než s nimi začnete pracovať. Údaje založené na texte si vyžadujú osobitnú pozornosť. Preskúmajte rôzne rozsiahle textové súbory údajov a zistite, či v nich dokážete odhaliť prvky, ktoré by mohli do modelu vniesť skreslenie alebo ovplyvniť analýzu sentimentu. 

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Opakovanie a samoštúdium

Absolvujte [túto vzdelávaciu trasu o NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) a objavte nástroje, ktoré môžete vyskúšať pri tvorbe modelov pracujúcich s rečou a rozsiahlymi textovými údajmi.

## Zadanie 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->