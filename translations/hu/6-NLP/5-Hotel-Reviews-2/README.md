# Hangulatelemzés szállodai értékelésekkel

Most, hogy részletesen megvizsgáltad az adathalmazt, ideje kiszűrni az oszlopokat, majd NLP-technikákkal új következtetéseket levonni a szállodákról.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Szűrési és hangulatelemzési műveletek

Valószínűleg észrevetted, hogy az adathalmazban van néhány probléma. Egyes oszlopok haszontalan információkkal vannak tele, mások pedig helytelennek tűnnek. Ha helyesek, nem világos, hogyan számították ki őket, és az eredmények saját számításokkal nem ellenőrizhetők függetlenül.

## Feladat: további adatfeldolgozás

Tisztítsd meg még egy kicsit az adatokat. Adj hozzá később hasznos oszlopokat, módosítsd más oszlopok értékeit, és teljesen távolíts el néhány oszlopot.

1. Kezdeti oszlopfeldolgozás

   1. Távolítsd el a `lat` és az `lng`

   2. Cseréld le a `Hotel_Address` értékeket a következőkre (ha a címben a város és az ország neve is szerepel, csak a város és az ország neve maradjon).

      Az adathalmazban csak ezek a városok és országok szerepelnek:

      Amszterdam, Hollandia

      Barcelona, Spanyolország

      London, Egyesült Királyság

      Milánó, Olaszország

      Párizs, Franciaország

      Bécs, Ausztria 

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

      Most már lekérdezheted az országok szerinti adatokat:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amszterdam, Hollandia |    105     |
      | Barcelona, Spanyolország       |    211     |
      | London, Egyesült Királyság |    400     |
      | Milánó, Olaszország           |    162     |
      | Párizs, Franciaország          |    458     |
      | Bécs, Ausztria        |    158     |

2. A szállodai metaértékelési oszlopok feldolgozása

  1. Távolítsd el a `Additional_Number_of_Scoring`

  1. Cseréld le a `Total_Number_of_Reviews` értékét az adott szállodáról az adathalmazban ténylegesen szereplő értékelések teljes számára 

  1. Cseréld le a `Average_Score` értékét a saját magunk által kiszámított pontszámra

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Az értékelési oszlopok feldolgozása

   1. Távolítsd el a `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` és a `days_since_review`

   2. Tartsd meg a `Reviewer_Score`, `Negative_Review`és a `Positive_Review` oszlopokat változatlanul,
     
   3. Egyelőre tartsd meg a `Tags` oszlopot

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Az értékelőkre vonatkozó oszlopok feldolgozása

  1. Távolítsd el a `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Tartsd meg a `Reviewer_Nationality`

### Címkeoszlopok

A `Tag` oszlop problémás, mert egy lista (szöveges formában) van tárolva az oszlopban. Sajnos az alrészek sorrendje és száma nem mindig azonos ebben az oszlopban. Az ember számára nehéz kiválasztani az érdekes kifejezéseket, mivel 515 000 sor és 1427 szálloda van az adathalmazban, és minden értékelő kissé eltérő lehetőségek közül választhat. Itt mutatkozik meg az NLP ereje. Átvizsgálhatod a szöveget, megkeresheted a leggyakoribb kifejezéseket, majd megszámolhatod őket.

Sajnos nem az egyes szavak, hanem a több szóból álló kifejezések érdekelnek minket (például *Üzleti út*). Ilyen mennyiségű adaton egy több szóból álló kifejezések gyakoriságát mérő algoritmus futtatása (6 762 646 szó) esetén rendkívül sokáig tarthatna, de az adatok vizsgálata nélkül szükséges ráfordításnak tűnne. Itt hasznos a feltáró adatelemzés: láttál már néhány címkét, például ezt `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , ezért felteheted a kérdést, hogy jelentősen csökkenthető-e az elvégzendő feldolgozás mennyisége. Szerencsére igen – de előbb néhány lépést kell követned, hogy megállapítsd, mely címkék érdekelnek.

### Címkék szűrése

Ne feledd, hogy az adathalmaz célja a hangulatot jelző oszlopok hozzáadása, amelyek segítenek kiválasztani a legjobb szállodát (saját magadnak, vagy esetleg egy olyan ügyfélnek, aki szállodát ajánló bot készítésével bízott meg). Tedd fel magadnak a kérdést, hogy a címkék hasznosak-e a végső adathalmazban. Íme egy lehetséges értelmezés (ha más célra lenne szükséged az adathalmazra, más címkéket is megtarthatnál/a kiválasztottak közül):

1. Az utazás típusa releváns, ezért ezt tartsd meg
2. A vendégcsoport típusa fontos, ezért ezt tartsd meg
3. A szoba, lakosztály vagy stúdió típusa, amelyben a vendég megszállt, nem releváns (mivel alapvetően minden szállodában ugyanolyan szobák vannak)
4. Az eszköz, amelyről az értékelést beküldték, nem releváns
5. Az éjszakák száma, amelyet az értékelő a szállodában töltött *lehet* releváns, ha a hosszabb tartózkodást azzal társítod, hogy a vendég jobban kedvelte a szállodát, de ez erőltetett következtetés, és valószínűleg nem releváns

Összefoglalva, **kétféle címkét tarts meg, a többit pedig távolítsd el**.

Először is ne számold meg a címkéket, amíg nincsenek megfelelő formátumban; ehhez el kell távolítani a szögletes zárójeleket és az idézőjeleket. Ezt többféleképpen is megteheted, de válaszd a leggyorsabbat, mert nagy mennyiségű adat feldolgozása sokáig tarthat. Szerencsére a pandas egyszerű módot kínál mindegyik lépés elvégzésére.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Minden címke valahogy így fog kinézni: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Ezután problémába ütközünk. Néhány értékelésnek, vagyis sornak 5 oszlopa van, másoknak 3, megint másoknak 6. Ez az adathalmaz létrehozásának módjából adódik, és nehéz kijavítani. Minden kifejezés gyakoriságát szeretnéd megszámolni, de az értékelésekben eltérő sorrendben szerepelnek, ezért a számolás pontatlan lehet, és előfordulhat, hogy egy szálloda nem kap meg egy neki járó címkét.

Ehelyett a változó sorrendet a magunk javára fordítjuk, mivel minden címke több szóból áll, és vessző választja el őket! Ennek legegyszerűbb módja, hogy létrehozol 6 ideiglenes oszlopot, és minden címkét a sorrendjének megfelelő oszlopba illesztesz. Ezután a 6 oszlopot egyetlen nagy oszloppá egyesítheted, és az így kapott oszlopon futtathatod a `value_counts()` metódust. Az eredményt kiíratva láthatod, hogy 2428 egyedi címke volt. Íme egy kis minta:

| Címke                            | Darabszám  |
| ------------------------------ | ------ |
| Szabadidős utazás                   | 417778 |
| Mobileszközről küldve | 307640 |
| Pár                         | 252294 |
| 1 éjszakát maradt                 | 193645 |
| 2 éjszakát maradt                | 133937 |
| Egyedül utazó                  | 108545 |
| 3 éjszakát maradt                | 95821  |
| Üzleti út                  | 82939  |
| Csoport                          | 65392  |
| Család kisgyermekekkel     | 61015  |
| 4 éjszakát maradt                | 47817  |
| Kétágyas szoba                    | 35207  |
| Standard kétágyas szoba           | 32248  |
| Superior kétágyas szoba           | 31393  |
| Család nagyobb gyermekekkel     | 26349  |
| Deluxe kétágyas szoba             | 24823  |
| Kétágyas vagy két külön ágyas szoba            | 22393  |
| 5 éjszakát maradt                | 20845  |
| Standard kétágyas vagy két külön ágyas szoba   | 17483  |
| Klasszikus kétágyas szoba            | 16989  |
| Superior kétágyas vagy két külön ágyas szoba   | 13570  |
| 2 szoba                        | 12393  |

Néhány gyakori címke, például a `Submitted from a mobile device` nem hasznos számunkra, ezért érdemes lehet eltávolítani őket a kifejezések gyakoriságának megszámolása előtt, de a művelet olyan gyors, hogy akár meg is tarthatod őket, és figyelmen kívül hagyhatod.

### A tartózkodás hosszát jelölő címkék eltávolítása

E címkék eltávolítása az első lépés, és kissé csökkenti a figyelembe veendő címkék teljes számát. Fontos, hogy nem távolítod el őket az adathalmazból, csak kizárod őket abból, hogy megszámolandó értékként/bennmaradjanak az értékeléseket tartalmazó adathalmazban.

| Tartózkodás hossza   | Darabszám  |
| ---------------- | ------ |
| 1 éjszakát maradt   | 193645 |
| 2 éjszakát maradt | 133937 |
| 3 éjszakát maradt  | 95821  |
| 4 éjszakát maradt | 47817  |
| 5 éjszakát maradt  | 20845  |
| 6 éjszakát maradt | 9776   |
| 7 éjszakát maradt  | 7399   |
| 8 éjszakát maradt | 2502   |
| 9 éjszakát maradt  | 1293   |
| ...              | ...    |

Rengetegféle szoba, lakosztály, stúdió, apartman és egyéb szállástípus létezik. Nagyjából mind ugyanazt jelentik, és számodra nem relevánsak, ezért zárd ki őket a vizsgálatból.

| Szobatípus                  | Darabszám |
| ----------------------------- | ----- |
| Kétágyas szoba                   | 35207 |
| Standard kétágyas szoba         | 32248 |
| Superior kétágyas szoba          | 31393 |
| Deluxe kétágyas szoba           | 24823 |
| Kétágyas vagy két külön ágyas szoba           | 22393 |
| Standard kétágyas vagy két külön ágyas szoba | 17483 |
| Klasszikus kétágyas szoba           | 16989 |
| Superior kétágyas vagy két külön ágyas szoba | 13570 |

Végül – és ez igazán örvendetes (– ehhez alig kellett feldolgozást végezni), és a következő *hasznos* címkék maradnak:

| Címke                                           | Darabszám  |
| --------------------------------------------- | ------ |
| Szabadidős utazás                                  | 417778 |
| Pár                                        | 252294 |
| Egyedül utazó                                | 108545 |
| Üzleti út                                 | 82939  |
| Csoport (az ismerősökkel utazókkal együtt) | 67535  |
| Család kisgyermekekkel                    | 61015  |
| Család nagyobb gyermekekkel                   | 26349  |
| Háziállattal                                   | 1405   |

Felmerülhet, hogy a `Travellers with friends` nagyjából ugyanazt jelenti, mint a `Group` , és jogosan lehetne a kettőt a fentiek szerint összevonni. A megfelelő címkék azonosítására szolgáló kód itt található: [a Tags jegyzetfüzetben](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Utolsó lépésként hozz létre egy-egy új oszlopot mindegyik címkéhez. Ezután minden értékelési sornál, ha a `Tag` oszlop értéke megegyezik valamelyik új oszlop nevével, adj hozzá 1-et, ha nem, akkor 0-t. Az eredmény azt mutatja meg, hány értékelő választotta ezt a szállodát (összesítve) például üzleti vagy szabadidős utazáshoz, illetve háziállattal való utazáshoz; ez hasznos információ egy szálloda ajánlásakor.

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

### Mentsd el a fájlt

Végül mentsd el az adathalmazt a jelenlegi állapotában, új néven.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Hangulatelemzési műveletek

Ebben az utolsó részben hangulatelemzést végzel az értékelési oszlopokon, majd az eredményeket egy adathalmazba mented.

## Feladat: a szűrt adatok betöltése és mentése

Vedd figyelembe, hogy most az előző részben mentett szűrt adathalmazt töltöd be, **nem** az eredeti adathalmazt.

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

### A stop szavak eltávolítása

Ha hangulatelemzést futtatnál a negatív és pozitív értékeléseket tartalmazó oszlopokon, az sokáig tarthatna. Egy nagy teljesítményű, gyors CPU-val rendelkező tesztlaptopon kipróbálva 12–14 percig tartott, a használt hangulatelemző könyvtártól függően. Ez (viszonylag) hosszú idő, ezért érdemes megvizsgálni, felgyorsítható-e a folyamat. 

Az első lépés a stop szavak, vagyis a mondat hangulatát nem módosító gyakori angol szavak eltávolítása. Eltávolításuk felgyorsíthatja a hangulatelemzést, de nem csökkentheti a pontosságát (mivel a stop szavak nem befolyásolják a hangulatot, viszont lassítják az elemzést). 

A leghosszabb negatív értékelés 395 szóból állt, a stop szavak eltávolítása után viszont már csak 195 szóból.

A stop szavak eltávolítása gyors művelet is: 515 000 sor két értékelési oszlopából 3,3 másodperc alatt távolította el őket a teszteszköz. A te eszközöd CPU-sebességétől, RAM-jától, SSD-jétől és más tényezőktől függően valamivel több vagy kevesebb időt vehet igénybe. Mivel a művelet viszonylag rövid, érdemes elvégezni, ha gyorsítja a hangulatelemzést.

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

### Hangulatelemzés végrehajtása

Most számítsd ki a negatív és a pozitív értékelési oszlopok hangulatelemzésének eredményét, és tárold azokat 2 új oszlopban. A hangulatelemzés eredményét ugyanazon értékelés értékelői pontszámával fogod összehasonlítani. Ha például az elemzés szerint a negatív értékelés hangulata 1-es (rendkívül pozitív hangulat) értékű, a pozitív értékelés hangulata pedig szintén 1-es, az értékelő viszont a lehető legalacsonyabb pontszámot adta a szállodának, akkor vagy az értékelés szövege nem illik a pontszámhoz, vagy a hangulatelemző nem ismerte fel helyesen a hangulatot. Számíts rá, hogy néhány hangulatpontszám teljesen téves lesz; ennek gyakran érthető oka van. Például az értékelés lehet rendkívül szarkasztikus: „Persze, IMÁDTAM fűtés nélküli szobában aludni”, és a hangulatelemző pozitívnak értékelheti, noha egy ember rögtön felismerné a szarkazmust. 

Az NLTK többféle hangulatelemzőt kínál kipróbálásra; lecserélheted őket, és megnézheted, hogy az eredmény többé-kevésbé pontos-e. Itt a VADER hangulatelemzését használjuk.

> Hutto, C.J. és Gilbert, E.E. (2014). VADER: Takarékos, szabályalapú modell a közösségimédia-szövegek hangulatelemzéséhez. Nyolcadik Nemzetközi Webnaplók és Közösségi Média Konferencia (ICWSM-14). Ann Arbor, MI, 2014. június.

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

Később, amikor a programban készen állsz a hangulat kiszámítására, minden értékelésre alkalmazhatod az alábbiak szerint:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Ez a számítógépemen körülbelül 120 másodpercig tart, de számítógépenként eltérő lehet. Ha ki szeretnéd íratni az eredményeket, és ellenőrizni szeretnéd, hogy a hangulatelemzés megfelel-e az értékelésnek:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

A fájllal utoljára azt kell tenned, mielőtt felhasználnád a kihívásban, hogy elmented! Érdemes az összes új oszlopot is átrendezned, hogy könnyen tudd használni őket (emberi szemmel ez csak kozmetikai változtatás).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Futtasd le a teljes kódot ehhez: [az elemző jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (miután lefuttattad [a szűrő jegyzetfüzetedet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) a létrehozásához Hotel_Reviews_Filtered.csv fájl).

Összefoglalva, a lépések a következők:

1. Eredeti adatkészletfájl **Hotel_Reviews.csv** az előző leckében kerül feltárásra a következővel: [az adatfeltáró jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv fájlt szűri a következő: [a szűrő jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) amelynek eredménye **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv fájlt dolgozza fel a következő: [a hangulatelemző jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) amelynek eredménye **Hotel_Reviews_NLP.csv**
4. Használd a Hotel_Reviews_NLP.csv fájlt az alábbi NLP-kihívásban

### Összegzés

Amikor elkezdted, egy oszlopokat és adatokat tartalmazó adatkészleted volt, de nem minden adatot lehetett ellenőrizni vagy felhasználni. Feltártad az adatokat, kiszűrted azt, amire nincs szükséged, a címkéket hasznos formátumra alakítottad, kiszámítottad a saját átlagértékeidet, hozzáadtál néhány hangulatelemzésre szolgáló oszlopot, és remélhetőleg érdekes dolgokat tanultál a természetes nyelvű szövegek feldolgozásáról.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Kihívás

Most, hogy elvégezted az adatkészleted hangulatelemzését, próbáld meg alkalmazni az ezen a tananyagon tanult stratégiákat (talán klaszterezést?) hogy mintázatokat találj a hangulatokban. 

## Áttekintés és önálló tanulás

Végezd el [ezt a Learn modult](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) hogy többet tudj meg, és különböző eszközökkel vizsgálhasd a szövegek hangulatát.
## Feladat 

[Próbálj ki egy másik adatkészletet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->