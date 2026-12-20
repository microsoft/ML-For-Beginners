# Analýza sentimentu recenzií hotelov

Teraz, keď ste si podrobne prezreli súbor údajov, je čas filtrovať stĺpce a potom použiť na súbor údajov techniky NLP, aby ste získali nové poznatky o hoteloch.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operácie filtrovania a analýzy sentimentu

Ako ste si pravdepodobne všimli, súbor údajov má niekoľko nedostatkov. Niektoré stĺpce obsahujú neužitočné informácie, iné sa zdajú byť nesprávne. Ak sú správne, nie je jasné, ako boli vypočítané, a výsledky nemožno nezávisle overiť vlastnými výpočtami.

## Cvičenie: ďalšie spracovanie údajov

Ešte trochu vyčistite údaje. Pridajte stĺpce, ktoré sa vám budú neskôr hodiť, zmeňte hodnoty v iných stĺpcoch a niektoré stĺpce úplne odstráňte.

1. Úvodné spracovanie stĺpcov

   1. Odstráňte `lat` a `lng`

   2. Nahraďte `Hotel_Address` hodnoty nasledujúcimi hodnotami (ak adresa obsahuje názov mesta aj krajiny, zmeňte ju tak, aby obsahovala iba mesto a krajinu).

      V súbore údajov sa nachádzajú iba tieto mestá a krajiny:

      Amsterdam, Holandsko

      Barcelona, Španielsko

      Londýn, Spojené kráľovstvo

      Miláno, Taliansko

      Paríž, Francúzsko

      Viedeň, Rakúsko 

      ```python
      def replace_address(row):
          if "Netherlands" in row["Hotel_Address"]:
              return "Amsterdam, Netherlands"
          elif "Barcelona" in row["Hotel_Address"]:
              return "Barcelona, Spain"
          elif "United Kingdom" in row["Hotel_Address"]:
              return "London, United Kingdom"
          elif "Milan" in row["Hotel_Address"]:        
              return "Milan, Italy"
          elif "France" in row["Hotel_Address"]:
              return "Paris, France"
          elif "Vienna" in row["Hotel_Address"]:
              return "Vienna, Austria" 
      
      # Replace all the addresses with a shortened, more useful form
      df["Hotel_Address"] = df.apply(replace_address, axis = 1)
      # The sum of the value_counts() should add up to the total number of reviews
      print(df["Hotel_Address"].value_counts())
      ```

      Teraz môžete vyhľadávať údaje na úrovni krajín:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Holandsko |    105     |
      | Barcelona, Španielsko       |    211     |
      | Londýn, Spojené kráľovstvo |    400     |
      | Miláno, Taliansko           |    162     |
      | Paríž, Francúzsko          |    458     |
      | Viedeň, Rakúsko        |    158     |

2. Spracovanie stĺpcov metahodnotení hotelov

  1. Odstráňte `Additional_Number_of_Scoring`

  1. Nahraďte `Total_Number_of_Reviews` celkovým počtom recenzií daného hotela, ktoré sa skutočne nachádzajú v súbore údajov 

  1. Nahraďte `Average_Score` vlastným vypočítaným skóre

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Spracovanie stĺpcov recenzií

   1. Odstráňte `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` a `days_since_review`

   2. Ponechajte `Reviewer_Score`, `Negative_Review`, a `Positive_Review` tak, ako sú,
     
   3. Ponechajte `Tags` zatiaľ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Spracovanie stĺpcov recenzentov

  1. Odstráňte `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Ponechajte `Reviewer_Nationality`

### Stĺpce so značkami

Stĺpec `Tag` je problematický, pretože ide o zoznam (v textovej podobe) uložený v stĺpci. Žiaľ, poradie a počet podsekcií v tomto stĺpci nie sú vždy rovnaké. Pre človeka je ťažké určiť, ktoré frázy ho zaujímajú, pretože súbor obsahuje 515 000 riadkov a 1 427 hotelov, pričom každý z nich ponúka trochu odlišné možnosti, ktoré si recenzent mohol vybrať. Práve v tomto vyniká NLP. Môžete prehľadať text, nájsť najčastejšie frázy a spočítať ich.

Žiaľ, nezaujímajú nás jednotlivé slová, ale viacslovné frázy (napr. *služobná cesta*). Spustenie algoritmu na výpočet frekvenčného rozdelenia viacslovných fráz v takom množstve údajov (6 762 646 slov) by mohlo zabrať mimoriadne veľa času, no bez nahliadnutia do údajov by sa mohlo zdať, že takým nákladom sa nedá vyhnúť. Práve tu sa hodí prieskumná analýza údajov, pretože ste už videli vzorku značiek, ako je `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , a môžete sa začať pýtať, či je možné výrazne obmedziť potrebné spracovanie. Našťastie to možné je — najprv však musíte vykonať niekoľko krokov, aby ste zistili, ktoré značky vás zaujímajú.

### Filtrovanie značiek

Pamätajte, že cieľom súboru údajov je doplniť informácie o sentimente a stĺpce, ktoré vám pomôžu vybrať najlepší hotel (pre seba alebo napríklad pre klienta, ktorý vás poveril vytvorením robota na odporúčanie hotelov). Musíte sa sami rozhodnúť, či sú značky vo výslednom súbore údajov užitočné. Tu je jeden z možných výkladov (ak by ste súbor údajov potrebovali na iné účely, mohli by ste ponechať aj iné značky/z výberu):

1. Typ cesty je dôležitý a mal by zostať
2. Typ skupiny hostí je dôležitý a mal by zostať
3. Typ izby, apartmánu alebo štúdia, v ktorom bol hosť ubytovaný, nie je dôležitý (všetky hotely majú v zásade rovnaké izby)
4. Zariadenie, z ktorého bola recenzia odoslaná, nie je dôležité
5. Počet nocí, počas ktorých bol recenzent ubytovaný *mohol* byť dôležitý, ak by ste predpokladali, že hostia, ktorí zostali dlhšie, mali hotel radšej, no je to trochu pritiahnuté za vlasy a pravdepodobne to nie je dôležité

Stručne povedané, **ponechajte 2 druhy značiek a ostatné odstráňte**.

Najprv nechcete počítať značky, kým nebudú v vhodnejšom formáte, čo znamená odstrániť hranaté zátvorky a úvodzovky. Dá sa to urobiť viacerými spôsobmi, no najlepšie je zvoliť ten najrýchlejší, pretože spracovanie veľkého množstva údajov môže trvať dlho. Našťastie pandas ponúka jednoduchý spôsob, ako vykonať každý z týchto krokov.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Každá značka bude vyzerať napríklad takto: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Ďalej narazíme na problém. Niektoré recenzie, teda riadky, majú 5 stĺpcov, niektoré 3 a niektoré 6. Je to dôsledok spôsobu vytvorenia súboru údajov a problém sa ťažko opravuje. Chcete zistiť počet výskytov každej frázy, no v každej recenzii sú frázy v inom poradí, takže výsledný počet môže byť nesprávny a hotel nemusí dostať značku, ktorú by si zaslúžil.

Namiesto toho využijete rôzne poradie vo svoj prospech, pretože každá značka sa skladá z viacerých slov a zároveň je oddelená čiarkou! Najjednoduchšie bude vytvoriť 6 dočasných stĺpcov a vložiť každú značku do stĺpca zodpovedajúceho jej poradiu v značke. Potom môžete týchto 6 stĺpcov zlúčiť do jedného veľkého stĺpca a použiť naň metódu `value_counts()` Výpis ukáže, že existuje 2 428 jedinečných značiek. Tu je malá ukážka:

| Značka                            | Počet  |
| ------------------------------ | ------ |
| Oddychová cesta                   | 417778 |
| Odoslané z mobilného zariadenia | 307640 |
| Pár                         | 252294 |
| Ubytovaný/-á 1 noc                 | 193645 |
| Ubytovaný/-á 2 noci                | 133937 |
| Cestujúci/-a sám/sama                  | 108545 |
| Ubytovaný/-á 3 noci                | 95821  |
| Služobná cesta                  | 82939  |
| Skupina                          | 65392  |
| Rodina s malými deťmi     | 61015  |
| Ubytovaný/-á 4 noci                | 47817  |
| Dvojlôžková izba                    | 35207  |
| Štandardná dvojlôžková izba           | 32248  |
| Izba Superior s manželskou posteľou           | 31393  |
| Rodina so staršími deťmi     | 26349  |
| Izba Deluxe s manželskou posteľou             | 24823  |
| Izba s manželskou posteľou alebo 2 oddelenými lôžkami            | 22393  |
| Ubytovaný/-á 5 nocí                | 20845  |
| Štandardná izba s manželskou posteľou alebo 2 oddelenými lôžkami   | 17483  |
| Klasická izba s manželskou posteľou            | 16989  |
| Izba Superior s manželskou posteľou alebo 2 oddelenými lôžkami   | 13570  |
| 2 izby                        | 12393  |

Niektoré bežné značky, napríklad `Submitted from a mobile device` nám nie sú užitočné, takže by mohlo byť rozumné odstrániť ich pred počítaním výskytu fráz. Ide však o takú rýchlu operáciu, že ich môžete ponechať a ignorovať.

### Odstránenie značiek dĺžky pobytu

Odstránenie týchto značiek je prvým krokom a mierne zníži celkový počet značiek, ktoré treba zvážiť. Upozorňujeme, že ich zo súboru údajov neodstraňujete, iba sa rozhodnete nezapočítavať ich hodnoty;/ponecháte ich v súbore údajov s recenziami.

| Dĺžka pobytu   | Počet  |
| ---------------- | ------ |
| Ubytovaný/-á 1 noc   | 193645 |
| Ubytovaný/-á 2 noci | 133937 |
| Ubytovaný/-á 3 noci  | 95821  |
| Ubytovaný/-á 4 noci | 47817  |
| Ubytovaný/-á 5 nocí  | 20845  |
| Ubytovaný/-á 6 nocí | 9776   |
| Ubytovaný/-á 7 nocí  | 7399   |
| Ubytovaný/-á 8 nocí | 2502   |
| Ubytovaný/-á 9 nocí  | 1293   |
| ...              | ...    |

Existuje obrovské množstvo rôznych izieb, apartmánov, štúdií a podobne. Všetky znamenajú približne to isté a pre vás nie sú dôležité, preto ich nezapočítavajte.

| Typ izby                  | Počet |
| ----------------------------- | ----- |
| Dvojlôžková izba                   | 35207 |
| Štandardná dvojlôžková izba         | 32248 |
| Izba Superior s manželskou posteľou          | 31393 |
| Izba Deluxe s manželskou posteľou           | 24823 |
| Izba s manželskou posteľou alebo 2 oddelenými lôžkami           | 22393 |
| Štandardná izba s manželskou posteľou alebo 2 oddelenými lôžkami | 17483 |
| Klasická izba s manželskou posteľou           | 16989 |
| Izba Superior s manželskou posteľou alebo 2 oddelenými lôžkami | 13570 |

A napokon, čo je skvelé, (keďže spracovanie nebolo vôbec náročné), zostanú vám nasledujúce *užitočné* značky:

| Značka                                           | Počet  |
| --------------------------------------------- | ------ |
| Oddychová cesta                                  | 417778 |
| Pár                                        | 252294 |
| Cestujúci/-a sám/sama                                | 108545 |
| Služobná cesta                                 | 82939  |
| Skupina (v kombinácii so značkou Cestujúci s priateľmi) | 67535  |
| Rodina s malými deťmi                    | 61015  |
| Rodina so staršími deťmi                   | 26349  |
| S domácim zvieraťom                                   | 1405   |

Dalo by sa namietať, že `Travellers with friends` znamená viac-menej to isté ako `Group` a bolo by rozumné spojiť tieto dve značky, ako je uvedené vyššie. Kód na identifikáciu správnych značiek nájdete v [poznámkovom bloku Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Posledným krokom je vytvorenie nového stĺpca pre každú z týchto značiek. Potom pri každom riadku recenzie, ak sa `Tag` stĺpec zhoduje s niektorým z nových stĺpcov, priraďte hodnotu 1, inak priraďte hodnotu 0. Výsledkom bude počet recenzentov, ktorí si vybrali tento hotel (v súhrne) napríklad na služobnú či oddychovú cestu alebo na pobyt s domácim zvieraťom. Pri odporúčaní hotela ide o užitočnú informáciu.

```python
# Process the Tags into new columns
# The file Hotel_Reviews_Tags.py, identifies the most important tags
# Leisure trip, Couple, Solo traveler, Business trip, Group combined with Travelers with friends, 
# Family with young children, Family with older children, With a pet
df["Leisure_trip"] = df.Tags.apply(lambda tag: 1 if "Leisure trip" in tag else 0)
df["Couple"] = df.Tags.apply(lambda tag: 1 if "Couple" in tag else 0)
df["Solo_traveler"] = df.Tags.apply(lambda tag: 1 if "Solo traveler" in tag else 0)
df["Business_trip"] = df.Tags.apply(lambda tag: 1 if "Business trip" in tag else 0)
df["Group"] = df.Tags.apply(lambda tag: 1 if "Group" in tag or "Travelers with friends" in tag else 0)
df["Family_with_young_children"] = df.Tags.apply(lambda tag: 1 if "Family with young children" in tag else 0)
df["Family_with_older_children"] = df.Tags.apply(lambda tag: 1 if "Family with older children" in tag else 0)
df["With_a_pet"] = df.Tags.apply(lambda tag: 1 if "With a pet" in tag else 0)

```

### Uložte súbor

Nakoniec uložte súbor údajov v aktuálnej podobe pod novým názvom.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operácie analýzy sentimentu

V tejto záverečnej časti použijete analýzu sentimentu na stĺpce s recenziami a výsledky uložíte do súboru údajov.

## Cvičenie: načítanie a uloženie filtrovaných údajov

Všimnite si, že teraz načítavate filtrovaný súbor údajov uložený v predchádzajúcej časti, **nie** pôvodný súbor údajov.

```python
import time
import pandas as pd
import nltk as nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')

# Load the filtered hotel reviews from CSV
df = pd.read_csv('../../data/Hotel_Reviews_Filtered.csv')

# You code will be added here


# Finally remember to save the hotel reviews with new NLP data added
print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r'../data/Hotel_Reviews_NLP.csv', index = False)
```

### Odstránenie stop slov

Ak by ste spustili analýzu sentimentu nad stĺpcami s negatívnymi a pozitívnymi recenziami, mohlo by to trvať dlho. Pri testovaní na výkonnom testovacom notebooku s rýchlym procesorom to trvalo 12 až 14 minút v závislosti od použitej knižnice na analýzu sentimentu. To je (pomerne) dlho, preto sa oplatí preskúmať, či sa tento proces dá urýchliť. 

Prvým krokom je odstránenie stop slov, teda bežných anglických slov, ktoré nemenia sentiment vety. Ich odstránením by sa mala analýza sentimentu zrýchliť bez zníženia presnosti, (pretože stop slová nemajú na sentiment vplyv, no spomaľujú analýzu). 

Najdlhšia negatívna recenzia mala 395 slov, no po odstránení stop slov ich má 195.

Odstránenie stop slov je tiež rýchla operácia: odstránenie stop slov z 2 stĺpcov s recenziami v 515 000 riadkoch trvalo na testovacom zariadení 3,3 sekundy. V závislosti od rýchlosti procesora, veľkosti pamäte RAM, prítomnosti disku SSD a ďalších faktorov to môže trvať o niečo kratšie alebo dlhšie. Keďže táto operácia trvá pomerne krátko, oplatí sa ju vykonať, ak tým zrýchlite analýzu sentimentu.

```python
from nltk.corpus import stopwords

# Load the hotel reviews from CSV
df = pd.read_csv("../../data/Hotel_Reviews_Filtered.csv")

# Remove stop words - can be slow for a lot of text!
# Ryan Han (ryanxjhan on Kaggle) has a great post measuring performance of different stop words removal approaches
# https://www.kaggle.com/ryanxjhan/fast-stop-words-removal # using the approach that Ryan recommends
start = time.time()
cache = set(stopwords.words("english"))
def remove_stopwords(review):
    text = " ".join([word for word in review.split() if word not in cache])
    return text

# Remove the stop words from both columns
df.Negative_Review = df.Negative_Review.apply(remove_stopwords)   
df.Positive_Review = df.Positive_Review.apply(remove_stopwords)
```

### Vykonanie analýzy sentimentu

Teraz by ste mali vypočítať sentiment pre stĺpce s negatívnymi aj pozitívnymi recenziami a výsledok uložiť do 2 nových stĺpcov. Výsledok analýzy sentimentu porovnáte so skóre, ktoré recenzent priradil tej istej recenzii. Napríklad, ak analýza sentimentu vyhodnotí negatívnu recenziu ako (extrémne pozitívnu) a pozitívnu recenziu tiež so sentimentom 1, no recenzent udelil hotelu najnižšie možné skóre, potom buď text recenzie nezodpovedá skóre, alebo analyzátor sentimentu nedokázal sentiment správne rozpoznať. Očakávajte, že niektoré skóre sentimentu budú úplne nesprávne, a často sa to bude dať vysvetliť. Recenzia môže byť napríklad mimoriadne sarkastická: „Samozrejme, že som MILOVAL/-A spánok v izbe bez kúrenia“, no analyzátor sentimentu ju vyhodnotí ako pozitívnu, hoci človek by pri čítaní rozpoznal sarkazmus. 

NLTK ponúka rôzne analyzátory sentimentu, s ktorými sa môžete oboznámiť. Môžete ich zamieňať a zisťovať, či je analýza sentimentu viac alebo menej presná. Tu sa používa analýza sentimentu VADER.

> Hutto, C.J. a Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, Michigan, jún 2014.

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Create the vader sentiment analyser (there are others in NLTK you can try too)
vader_sentiment = SentimentIntensityAnalyzer()
# Hutto, C.J. & Gilbert, E.E. (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. Eighth International Conference on Weblogs and Social Media (ICWSM-14). Ann Arbor, MI, June 2014.

# There are 3 possibilities of input for a review:
# It could be "No Negative", in which case, return 0
# It could be "No Positive", in which case, return 0
# It could be a review, in which case calculate the sentiment
def calc_sentiment(review):    
    if review == "No Negative" or review == "No Positive":
        return 0
    return vader_sentiment.polarity_scores(review)["compound"]    
```

Keď budete neskôr vo svojom programe pripravení vypočítať sentiment, môžete ho použiť na každú recenziu takto:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na mojom počítači to trvá približne 120 sekúnd, no čas sa môže na jednotlivých počítačoch líšiť. Ak si chcete výsledky vytlačiť a zistiť, či sentiment zodpovedá recenzii:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Úplne posledná vec, ktorú treba so súborom urobiť pred jeho použitím vo výzve, je uložiť ho! Mali by ste tiež zvážiť zmenu poradia všetkých nových stĺpcov, aby sa s nimi ľahko pracovalo (pre človeka; ide len o kozmetickú úpravu).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Mali by ste spustiť celý kód v [analytickom notebooku](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (po tom, ako spustíte [svoj notebook na filtrovanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) na vytvorenie Hotel_Reviews_Filtered.csv súboru).

Pre rekapituláciu, jednotlivé kroky sú:

1. Súbor pôvodnej množiny údajov **Hotel_Reviews.csv** sa preskúmava v predchádzajúcej lekcii pomocou [prieskumného notebooku](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv sa filtruje pomocou [notebooku na filtrovanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a výsledkom je **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv sa spracúva pomocou [notebooku na analýzu sentimentu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) a výsledkom je **Hotel_Reviews_NLP.csv**
4. Použite Hotel_Reviews_NLP.csv vo výzve NLP uvedenej nižšie

### Záver

Na začiatku ste mali množinu údajov so stĺpcami a údajmi, no nie všetko sa dalo overiť alebo použiť. Preskúmali ste údaje, odfiltrovali to, čo nepotrebujete, previedli značky na niečo užitočné, vypočítali vlastné priemery, pridali niekoľko stĺpcov so sentimentom a dúfajme, že ste sa dozvedeli niečo zaujímavé o spracovaní prirodzeného jazyka.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Výzva

Teraz, keď ste analyzovali sentiment vo svojej množine údajov, skúste zistiť, či dokážete využiť stratégie, ktoré ste sa naučili v tomto učebnom programe ((napríklad zhlukovanie?)) na určenie vzorcov súvisiacich so sentimentom. 

## Opakovanie a samostatné štúdium

Absolvujte [tento modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) a dozviete sa viac a vyskúšate rôzne nástroje na skúmanie sentimentu v texte.
## Zadanie 

[Vyskúšajte inú množinu údajov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->