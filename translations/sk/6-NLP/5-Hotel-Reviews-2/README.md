# Analýza sentimentu recenzií hotelov

Teraz, keď ste si podrobne prezreli súbor údajov, je čas vyfiltrovať stĺpce a potom v ňom použiť techniky NLP, aby ste získali nové poznatky o hoteloch.

## [Kvíz pred prednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operácie filtrovania a analýzy sentimentu

Ako ste si pravdepodobne všimli, súbor údajov má niekoľko problémov. Niektoré stĺpce obsahujú zbytočné informácie, iné sa zdajú byť nesprávne. Ak sú správne, nie je jasné, ako boli vypočítané, a výsledky nemožno nezávisle overiť vlastnými výpočtami.

## Cvičenie: ešte trochu spracovania údajov

Ešte trochu vyčistite údaje. Pridajte stĺpce, ktoré sa vám budú hodiť neskôr, zmeňte hodnoty v iných stĺpcoch a niektoré stĺpce úplne odstráňte.

1. Úvodné spracovanie stĺpcov

   1. Odstráňte `lat` a `lng`

   2. Nahraďte `Hotel_Address` hodnoty nasledujúcimi hodnotami (ak adresa obsahuje názov mesta aj krajiny, zmeňte ju tak, aby obsahovala iba mesto a krajinu).

      Toto sú jediné mestá a krajiny v súbore údajov:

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

2. Spracujte stĺpce metarecenzií hotelov

  1. Odstráňte `Additional_Number_of_Scoring`

  1. Nahraďte `Total_Number_of_Reviews` celkovým počtom recenzií daného hotela, ktoré sa v skutočnosti nachádzajú v súbore údajov 

  1. Nahraďte `Average_Score` vlastným vypočítaným skóre

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Spracujte stĺpce recenzií

   1. Odstráňte `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` a `days_since_review`

   2. Ponechajte `Reviewer_Score`, `Negative_Review`, a `Positive_Review` tak, ako sú,
     
   3. Ponechajte `Tags` zatiaľ

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Spracujte stĺpce recenzentov

  1. Odstráňte `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Ponechajte `Reviewer_Nationality`

### Stĺpce so štítkami

Stĺpec `Tag` je problematický, pretože ide o zoznam (v textovej podobe) uložený v stĺpci. Žiaľ, poradie a počet podsekcií v tomto stĺpci nie sú vždy rovnaké. Pre človeka je ťažké určiť, ktoré frázy sú dôležité, pretože je tu 515 000 riadkov a 1 427 hotelov a každý z nich ponúka recenzentovi mierne odlišné možnosti výberu. Práve tu vyniká NLP. Môžete prehľadať text, nájsť najčastejšie frázy a spočítať ich.

Žiaľ, nezaujímajú nás jednotlivé slová, ale viacslovné frázy (napr. *Služobná cesta*). Spustenie algoritmu na výpočet frekvencie viacslovných fráz nad takým množstvom údajov (6 762 646 slov) by mohlo trvať mimoriadne dlho, no bez preskúmania údajov by sa zdalo, že ide o nevyhnutnú námahu. Tu sa hodí prieskumná analýza údajov, pretože ste už videli vzorku štítkov, napríklad `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , a môžete sa začať pýtať, či sa dá množstvo potrebného spracovania výrazne znížiť. Našťastie sa to dá, no najprv musíte vykonať niekoľko krokov, aby ste určili, ktoré štítky sú dôležité.

### Filtrovanie štítkov

Pamätajte, že cieľom súboru údajov je pridať analýzu sentimentu a stĺpce, ktoré vám pomôžu vybrať najlepší hotel (pre seba alebo prípadne pre klienta, ktorý vás poveril vytvorením robota na odporúčanie hotelov). Musíte zvážiť, či sú štítky užitočné v konečnom súbore údajov. Tu je jeden z možných pohľadov (ak by ste potrebovali súbor údajov na iný účel, mohli by ste ponechať aj iné štítky/z vybraných štítkov):

1. Typ cesty je relevantný, preto by mal zostať
2. Typ skupiny hostí je dôležitý, preto by mal zostať
3. Typ izby, apartmánu alebo štúdia, v ktorom bol hosť ubytovaný, nie je relevantný (všetky hotely majú v podstate rovnaké izby)
4. Zariadenie, z ktorého bola recenzia odoslaná, nie je relevantné
5. Počet nocí, počas ktorých bol recenzent ubytovaný *mohol* byť relevantný, ak by ste predpokladali, že pri dlhších pobytoch sa hosťovi hotel páčil viac, ale je to trochu pritiahnuté za vlasy a pravdepodobne to nie je relevantné

Zhrnutie: **ponechajte 2 druhy štítkov a ostatné odstráňte**.

Najprv nechcete počítať štítky, kým nebudú v lepšom formáte, čo znamená odstrániť hranaté zátvorky a úvodzovky. Dá sa to urobiť viacerými spôsobmi, ale vyberte si najrýchlejší, pretože spracovanie veľkého množstva údajov môže trvať dlho. Našťastie pandas ponúka jednoduchý spôsob, ako vykonať každý z týchto krokov.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Každý štítok bude vyzerať približne takto: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Ďalej narazíme na problém. Niektoré recenzie alebo riadky majú 5 stĺpcov, niektoré 3 a niektoré 6. Je to dôsledok spôsobu vytvorenia súboru údajov a ťažko sa to opravuje. Chcete spočítať frekvenciu jednotlivých fráz, ale v každej recenzii sú v inom poradí, takže výsledný počet môže byť nesprávny a hotel nemusí dostať štítok, ktorý by mu mal patriť.

Namiesto toho využijete rôzne poradie vo svoj prospech, pretože každý štítok pozostáva z viacerých slov, ktoré sú zároveň oddelené čiarkou! Najjednoduchší spôsob, ako to urobiť, je vytvoriť 6 dočasných stĺpcov a vložiť do každého štítok podľa jeho poradia. Potom môžete týchto 6 stĺpcov zlúčiť do jedného veľkého stĺpca a spustiť na výslednom stĺpci metódu `value_counts()` . Keď si ho vypíšete, uvidíte, že existovalo 2 428 jedinečných štítkov. Tu je malá ukážka:

| Štítok                            | Počet  |
| ------------------------------ | ------ |
| Voľnočasová cesta                   | 417778 |
| Odoslané z mobilného zariadenia | 307640 |
| Pár                         | 252294 |
| Pobyt na 1 noc                 | 193645 |
| Pobyt na 2 noci                | 133937 |
| Cestujúci sám                  | 108545 |
| Pobyt na 3 noci                | 95821  |
| Služobná cesta                  | 82939  |
| Skupina                          | 65392  |
| Rodina s malými deťmi     | 61015  |
| Pobyt na 4 noci                | 47817  |
| Dvojlôžková izba                    | 35207  |
| Štandardná dvojlôžková izba           | 32248  |
| Izba Superior s manželskou posteľou           | 31393  |
| Rodina so staršími deťmi     | 26349  |
| Izba Deluxe s manželskou posteľou             | 24823  |
| Izba s manželskou posteľou alebo oddelenými lôžkami            | 22393  |
| Pobyt na 5 nocí                | 20845  |
| Štandardná izba s manželskou posteľou alebo oddelenými lôžkami   | 17483  |
| Klasická dvojlôžková izba            | 16989  |
| Izba Superior s manželskou posteľou alebo oddelenými lôžkami   | 13570  |
| 2 izby                        | 12393  |

Niektoré bežné štítky, napríklad `Submitted from a mobile device` sú pre nás zbytočné, takže by bolo rozumné odstrániť ich pred počítaním výskytov fráz, ale táto operácia je taká rýchla, že ich môžete ponechať a ignorovať.

### Odstránenie štítkov s dĺžkou pobytu

Odstránenie týchto štítkov je prvým krokom a mierne zníži celkový počet štítkov, ktoré treba zvážiť. Upozorňujeme, že ich neodstraňujete zo súboru údajov, iba ich vynechávate z výberu hodnôt, ktoré sa majú počítať/a ponechávate ich v súbore údajov recenzií.

| Dĺžka pobytu   | Počet  |
| ---------------- | ------ |
| Pobyt na 1 noc   | 193645 |
| Pobyt na 2 noci | 133937 |
| Pobyt na 3 noci  | 95821  |
| Pobyt na 4 noci | 47817  |
| Pobyt na 5 nocí  | 20845  |
| Pobyt na 6 nocí | 9776   |
| Pobyt na 7 nocí  | 7399   |
| Pobyt na 8 nocí | 2502   |
| Pobyt na 9 nocí  | 1293   |
| ...              | ...    |

Existuje obrovské množstvo izieb, apartmánov, štúdií a podobne. Všetky znamenajú približne to isté a nie sú pre vás relevantné, preto ich vynechajte z výberu.

| Typ izby                  | Počet |
| ----------------------------- | ----- |
| Dvojlôžková izba                   | 35207 |
| Štandardná dvojlôžková izba         | 32248 |
| Izba Superior s manželskou posteľou          | 31393 |
| Izba Deluxe s manželskou posteľou           | 24823 |
| Izba s manželskou posteľou alebo oddelenými lôžkami           | 22393 |
| Štandardná izba s manželskou posteľou alebo oddelenými lôžkami | 17483 |
| Klasická dvojlôžková izba           | 16989 |
| Izba Superior s manželskou posteľou alebo oddelenými lôžkami | 13570 |

Napokon, a to je skvelé, (pretože to nevyžadovalo takmer žiadne spracovanie), zostanú vám nasledujúce *užitočné* štítky:

| Štítok                                           | Počet  |
| --------------------------------------------- | ------ |
| Voľnočasová cesta                                  | 417778 |
| Pár                                        | 252294 |
| Cestujúci sám                                | 108545 |
| Služobná cesta                                 | 82939  |
| Skupina (v kombinácii s Cestujúcimi s priateľmi) | 67535  |
| Rodina s malými deťmi                    | 61015  |
| Rodina so staršími deťmi                   | 26349  |
| S domácim zvieraťom                                   | 1405   |

Dalo by sa namietať, že `Travellers with friends` je viac-menej to isté ako `Group` , a to by bolo opodstatnené, takže tieto dve možnosti možno zlúčiť, ako je uvedené vyššie. Kód na rozpoznanie správnych štítkov nájdete v [zošite Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Posledným krokom je vytvoriť nové stĺpce pre každý z týchto štítkov. Potom pre každý riadok recenzie pridajte hodnotu 1, ak sa stĺpec `Tag` zhoduje s jedným z nových stĺpcov, a hodnotu 0, ak nie. Výsledkom bude počet recenzentov, ktorí si vybrali tento hotel (v súhrne) napríklad na služobnú alebo voľnočasovú cestu či na pobyt s domácim zvieraťom; ide o užitočné informácie pri odporúčaní hotela.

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

Nakoniec uložte súbor údajov v jeho súčasnej podobe pod novým názvom.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operácie analýzy sentimentu

V tejto záverečnej časti použijete analýzu sentimentu na stĺpce s recenziami a uložíte výsledky do súboru údajov.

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

### Odstraňovanie slov bez významu

Analýza sentimentu stĺpcov s negatívnymi a pozitívnymi recenziami by mohla trvať dlho. Pri testovaní na výkonnom testovacom notebooku s rýchlym procesorom to podľa použitej knižnice na analýzu sentimentu trvalo 12 až 14 minút. Je to (pomerne) dlho, preto sa oplatí preskúmať, či sa to dá urýchliť. 

Prvým krokom je odstránenie slov bez významu, teda bežných anglických slov, ktoré nemenia sentiment vety. Ich odstránením by sa analýza sentimentu mala zrýchliť bez zníženia presnosti (keďže slová bez významu sentiment neovplyvňujú, ale spomaľujú analýzu). 

Najdlhšia negatívna recenzia mala 395 slov, no po odstránení slov bez významu má 195 slov.

Odstraňovanie slov bez významu je tiež rýchla operácia: ich odstránenie z 2 stĺpcov s recenziami v 515 000 riadkoch trvalo na testovacom zariadení 3,3 sekundy. V závislosti od rýchlosti procesora, veľkosti pamäte RAM, toho, či máte SSD, a ďalších faktorov to u vás môže trvať o niečo dlhšie alebo kratšie. Keďže operácia trvá pomerne krátko, oplatí sa ju vykonať, ak tým urýchlite analýzu sentimentu.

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

Teraz by ste mali vypočítať analýzu sentimentu pre stĺpce s negatívnymi aj pozitívnymi recenziami a uložiť výsledok do 2 nových stĺpcov. Výsledok analýzy sentimentu porovnáte so skóre recenzenta pri tej istej recenzii. Napríklad, ak analýza sentimentu určí, že negatívna recenzia má sentiment 1, (teda mimoriadne pozitívny sentiment,) a sentiment pozitívnej recenzie je 1, no recenzent hotel ohodnotil najnižším možným skóre, potom text recenzie nezodpovedá hodnoteniu alebo analyzátor sentimentu nedokázal správne rozpoznať sentiment. Očakávajte, že niektoré skóre sentimentu bude úplne nesprávne; často sa to dá vysvetliť napríklad tým, že recenzia je mimoriadne sarkastická: „Samozrejme, že som MILOVAL spanie v izbe bez kúrenia“, no analyzátor sentimentu to vyhodnotí ako pozitívny sentiment, hoci človek by pri čítaní rozpoznal sarkazmus. 

NLTK ponúka rôzne analyzátory sentimentu, s ktorými sa môžete učiť; môžete ich zamieňať a sledovať, či je analýza sentimentu viac alebo menej presná. Tu sa používa analýza sentimentu VADER.

> Hutto, C.J. a Gilbert, E.E. (2014). VADER: Úsporný model založený na pravidlách na analýzu sentimentu textov zo sociálnych médií. Ôsma medzinárodná konferencia o weblogoch a sociálnych médiách (ICWSM-14). Ann Arbor, MI, jún 2014.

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

Neskôr v programe, keď budete pripravení vypočítať sentiment, môžete ho použiť na každú recenziu takto:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na mojom počítači to trvá približne 120 sekúnd, ale na každom počítači to bude iné. Ak chcete výsledky vypísať a zistiť, či sentiment zodpovedá recenzii:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Posledná vec, ktorú treba urobiť so súborom pred použitím vo výzve, je uložiť ho! Mali by ste tiež zvážiť zmenu poradia všetkých nových stĺpcov, aby sa s nimi ľahko pracovalo (pre človeka ide len o kozmetickú zmenu).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Mali by ste spustiť celý kód pre [poznámkový blok na analýzu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (po spustení [poznámkového bloku na filtrovanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) na vytvorenie súboru Hotel_Reviews_Filtered.csv).

Pre zopakovanie, postup je takýto:

1. Súbor pôvodnej množiny údajov **Hotel_Reviews.csv** sa skúma v predchádzajúcej lekcii pomocou [poznámkového bloku na prehliadanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv sa filtruje pomocou [poznámkového bloku na filtrovanie](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) čím vznikne **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv spracuje [poznámkový blok na analýzu sentimentu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) čím vznikne **Hotel_Reviews_NLP.csv**
4. Použite Hotel_Reviews_NLP.csv v nižšie uvedenej výzve NLP

### Záver

Na začiatku ste mali množinu údajov so stĺpcami a údajmi, no nie všetky sa dali overiť alebo použiť. Preskúmali ste údaje, odfiltrovali to, čo nepotrebujete, previedli značky na niečo užitočné, vypočítali vlastné priemery, pridali stĺpce so sentimentom a dúfame, že ste sa dozvedeli niečo zaujímavé o spracovaní prirodzeného textu.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Výzva

Teraz, keď ste analyzovali sentiment vo svojej množine údajov, skúste zistiť, či dokážete použiť stratégie, ktoré ste sa naučili v tomto kurze, (napríklad zhlukovanie,) na určenie vzorcov súvisiacich so sentimentom. 

## Opakovanie a samostatné štúdium

Prejdite si [tento modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) a dozviete sa viac a použijete rôzne nástroje na skúmanie sentimentu v texte.
## Zadanie 

[Skúste inú množinu údajov](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->