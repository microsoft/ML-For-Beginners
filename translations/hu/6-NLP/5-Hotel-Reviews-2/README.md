# Személyiségelemzés szállodai értékelések alapján

Most, hogy részletesen megismerkedtél az adathalmazzal, ideje szűrni az oszlopokat, majd NLP-technikákat alkalmazni az adathalmazon, hogy új összefüggéseket tárj fel a szállodákról.

## [Óra előtti kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Szűrési és személyiségelemzési műveletek

Amint valószínűleg észrevetted, az adathalmaznak van néhány problémája. Egyes oszlopok haszontalan információkkal vannak tele, mások pedig hibásnak tűnnek. Ha helyesek, nem világos, hogyan számították ki őket, és a válaszok saját számításokkal nem ellenőrizhetők függetlenül.

## Gyakorlat: még egy kis adatfeldolgozás

Tisztítsd meg még egy kicsit az adatokat. Adj hozzá később hasznos oszlopokat, módosítsd más oszlopok értékeit, és teljesen törölj bizonyos oszlopokat.

1. Kezdeti oszlopfeldolgozás

   1. Töröld a `lat` és `lng`

   2. Cseréld le a `Hotel_Address` értékeit a következő értékekre (ha a cím a város és az ország nevét tartalmazza, módosítsd úgy, hogy csak a város és az ország szerepeljen benne).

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

  1. Töröld a `Additional_Number_of_Scoring`

  1. Cseréld le a `Total_Number_of_Reviews` az adott szállodáról az adathalmazban ténylegesen szereplő értékelések teljes számára 

  1. Cseréld le a `Average_Score` a saját számításainkkal kapott pontszámra

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Az értékelési oszlopok feldolgozása

   1. Töröld a `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` és `days_since_review`

   2. Tartsd meg a `Reviewer_Score`, `Negative_Review`és a `Positive_Review` értékeit változatlanul,
     
   3. Egyelőre tartsd meg a `Tags` oszlopot

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Az értékelőkre vonatkozó oszlopok feldolgozása

  1. Töröld a `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Tartsd meg a `Reviewer_Nationality`

### Címkeoszlopok

A `Tag` oszlop problémás, mert egy lista (szöveges formában) van tárolva. Sajnos ebben az oszlopban az alrészek sorrendje és száma nem mindig azonos. Az ember nehezen tudja azonosítani azokat a kifejezéseket, amelyek érdekesek lehetnek, mivel 515 000 sor és 1427 szálloda van, és az értékelők mindegyiknél kissé eltérő lehetőségek közül választhatnak. Itt mutatkozik meg az NLP ereje. Átvizsgálhatod a szöveget, megkeresheted a leggyakoribb kifejezéseket, és megszámolhatod őket.

Sajnos nem az egyes szavak, hanem a több szóból álló kifejezések érdekelnek minket (például *üzleti út*). Ilyen mennyiségű adaton a több szóból álló kifejezések gyakoriságát vizsgáló algoritmus futtatása (6 762 646 szó) esetén rendkívül sokáig tarthatna, de az adatok megvizsgálása nélkül úgy tűnne, hogy ez elkerülhetetlen. Itt hasznos a feltáró adatelemzés, mert már láttál néhány címkét, például ezt: `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , és elkezdhetsz azon gondolkodni, hogy jelentősen csökkenthető-e a szükséges feldolgozás mennyisége. Szerencsére igen, de először néhány lépést kell követned, hogy megállapítsd, mely címkék érdekelnek.

### Címkék szűrése

Ne feledd, hogy az adathalmaz célja a személyiség és olyan oszlopok hozzáadása, amelyek segítenek kiválasztani a legjobb szállodát (magadnak, vagy esetleg egy olyan ügyfél számára, aki szállodát ajánló bot készítésével bízott meg). Tedd fel magadnak a kérdést, hogy a címkék hasznosak-e a végleges adathalmazban. Íme egy lehetséges értelmezés: (ha más célra lenne szükséged az adathalmazra, más címkéket is benne hagyhatnál/vagy kihagyhatnál a válogatásból):

1. Az utazás típusa releváns, ezért ezt tartsd meg
2. A vendégcsoport típusa fontos, ezért ezt tartsd meg
3. Nem releváns, hogy milyen szobában, lakosztályban vagy stúdióban szállt meg a vendég (mert lényegében minden szállodában ugyanolyan szobák vannak)
4. Nem releváns, hogy milyen eszközről küldték be az értékelést
5. Az értékelő által eltöltött éjszakák száma *lehet* releváns, ha a hosszabb tartózkodást a szállodával való nagyobb elégedettségnek tulajdonítod, de ez erőltetett következtetés, és valószínűleg nem releváns

Összefoglalva, **kétféle címkét tarts meg, a többit pedig távolítsd el**.

Először is ne számold meg a címkéket addig, amíg nincsenek megfelelő formátumban, vagyis el kell távolítani a szögletes zárójeleket és az idézőjeleket. Ezt többféleképpen is megteheted, de a leggyorsabb módszert érdemes választani, mert nagy mennyiségű adat feldolgozása sokáig tarthat. Szerencsére a pandas mindegyik lépéshez kínál egy egyszerű megoldást.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Mindegyik címke valahogy így néz ki: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Ezután egy problémába ütközünk. Egyes értékeléseknek, vagyis soroknak 5 oszlopuk van, másoknak 3, megint másoknak 6. Ez az adathalmaz létrehozásának módjából adódik, és nehéz kijavítani. Minden kifejezés előfordulását meg szeretnéd számolni, de az egyes értékelésekben eltérő sorrendben szerepelnek, ezért a számolás pontatlan lehet, és előfordulhat, hogy egy szállodához nem rendelünk hozzá egy neki járó címkét.

Ehelyett fordítsd az eltérő sorrendet az előnyünkre, mivel minden címke több szóból áll, és vessző választja el őket! Ennek legegyszerűbb módja, ha létrehozol 6 ideiglenes oszlopot, és mindegyik címkét a sorrendjének megfelelő oszlopba helyezed. Ezután a 6 oszlopot egyetlen nagy oszloppá egyesítheted, és az eredményül kapott oszlopon futtathatod a `value_counts()` metódust. Ha kiíratod az eredményt, láthatod, hogy 2428 egyedi címke volt. Íme egy rövid minta:

| Címke                            | Darabszám  |
| ------------------------------ | ------ |
| Szabadidős út                   | 417778 |
| Mobileszközről küldve | 307640 |
| Pár                         | 252294 |
| 1 éjszakát töltött ott                 | 193645 |
| 2 éjszakát töltött ott                | 133937 |
| Egyedül utazó                  | 108545 |
| 3 éjszakát töltött ott                | 95821  |
| Üzleti út                  | 82939  |
| Csoport                          | 65392  |
| Család kisgyermekekkel     | 61015  |
| 4 éjszakát töltött ott                | 47817  |
| Kétágyas szoba                    | 35207  |
| Standard kétágyas szoba           | 32248  |
| Superior kétágyas szoba           | 31393  |
| Család nagyobb gyermekekkel     | 26349  |
| Deluxe kétágyas szoba             | 24823  |
| Kétágyas vagy két külön ágyas szoba            | 22393  |
| 5 éjszakát töltött ott                | 20845  |
| Standard kétágyas vagy két külön ágyas szoba   | 17483  |
| Classic kétágyas szoba            | 16989  |
| Superior kétágyas vagy két külön ágyas szoba   | 13570  |
| 2 szoba                        | 12393  |

Néhány gyakori címke, például a `Submitted from a mobile device` nem hasznos számunkra, ezért célszerű lehet eltávolítani őket a kifejezések előfordulásának megszámlálása előtt. Mivel azonban ez a művelet nagyon gyors, benne is hagyhatod őket, és figyelmen kívül hagyhatod ezeket.

### A tartózkodás hosszát jelölő címkék eltávolítása

E címkék eltávolítása az első lépés, és kissé csökkenti a figyelembe veendő címkék teljes számát. Fontos, hogy nem törlöd őket az adathalmazból, csak nem veszed figyelembe őket megszámolandó értékként, miközben/megtartod őket az értékelések adathalmazában.

| Tartózkodás hossza   | Darabszám  |
| ---------------- | ------ |
| 1 éjszakát töltött ott   | 193645 |
| 2 éjszakát töltött ott | 133937 |
| 3 éjszakát töltött ott  | 95821  |
| 4 éjszakát töltött ott | 47817  |
| 5 éjszakát töltött ott  | 20845  |
| 6 éjszakát töltött ott | 9776   |
| 7 éjszakát töltött ott  | 7399   |
| 8 éjszakát töltött ott | 2502   |
| 9 éjszakát töltött ott  | 1293   |
| ...              | ...    |

Rengetegféle szoba, lakosztály, stúdió, apartman és hasonló van. Mind nagyjából ugyanazt jelentik, és számodra nem relevánsak, ezért hagyd ki őket a vizsgálatból.

| Szobatípus                  | Darabszám |
| ----------------------------- | ----- |
| Kétágyas szoba                   | 35207 |
| Standard kétágyas szoba         | 32248 |
| Superior kétágyas szoba          | 31393 |
| Deluxe kétágyas szoba           | 24823 |
| Kétágyas vagy két külön ágyas szoba           | 22393 |
| Standard kétágyas vagy két külön ágyas szoba | 17483 |
| Classic kétágyas szoba           | 16989 |
| Superior kétágyas vagy két külön ágyas szoba | 13570 |

Végül – és ez igazán nagyszerű – (mivel a művelet egyáltalán nem igényelt sok feldolgozást), a következő *hasznos* címkék maradnak:

| Címke                                           | Darabszám  |
| --------------------------------------------- | ------ |
| Szabadidős út                                  | 417778 |
| Pár                                        | 252294 |
| Egyedül utazó                                | 108545 |
| Üzleti út                                 | 82939  |
| Csoport (az ismerősökkel utazókkal összevonva) | 67535  |
| Család kisgyermekekkel                    | 61015  |
| Család nagyobb gyermekekkel                   | 26349  |
| Kisállattal                                   | 1405   |

Azt is mondhatnád, hogy a `Travellers with friends` ugyanaz, mint a `Group` többé-kevésbé, ezért jogos lenne a kettőt a fentiek szerint összevonni. A megfelelő címkék azonosítására szolgáló kód a [Tags notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Utolsó lépésként hozz létre egy-egy új oszlopot ezekhez a címkékhez. Ezután minden értékelési sorban, ha a `Tag` oszlop értéke megegyezik valamelyik új oszlop címkéjével, adj hozzá egy 1-est, ha nem, akkor egy 0-t. A végeredmény megmutatja, hány értékelő választotta ezt a szállodát (összesítve) például üzleti vagy szabadidős utazáshoz, illetve kisállattal való utazáshoz; ez hasznos információ, amikor szállodát ajánlasz.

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

Végül mentsd el az adathalmazt az aktuális állapotában, új néven.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Személyiségelemzési műveletek

Ebben az utolsó szakaszban végezz személyiségelemzést az értékelési oszlopokon, és mentsd az eredményeket egy adathalmazba.

## Gyakorlat: a szűrt adatok betöltése és mentése

Vedd figyelembe, hogy most a szűrt adathalmazt töltöd be, amelyet az előző szakaszban mentettél el, **nem pedig** az eredeti adathalmazt.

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

### A gyakori szavak eltávolítása

Ha személyiségelemzést futtatnál a negatív és pozitív értékeléseket tartalmazó oszlopokon, az sokáig tarthatna. Egy nagy teljesítményű tesztlaptopon, gyors processzorral, 12–14 percet vett igénybe attól függően, hogy melyik személyiségelemző könyvtárat használtuk. Ez (viszonylag) hosszú idő, ezért érdemes megvizsgálni, hogy fel lehet-e gyorsítani. 

A gyakori szavak, vagyis a mondat érzelmi töltetét nem módosító, gyakori angol szavak eltávolítása az első lépés. Eltávolításukkal gyorsabbá kell válnia a személyiségelemzésnek, pontosságvesztés nélkül (mivel ezek a szavak nem befolyásolják az érzelmi töltetet, viszont lassítják az elemzést). 

A leghosszabb negatív értékelés 395 szóból állt, de a gyakori szavak eltávolítása után már csak 195 szóból áll.

A gyakori szavak eltávolítása gyors művelet is: 515 000 sor két értékelési oszlopából 3,3 másodperc alatt távolította el őket a teszteszköz. A te eszközöd processzorának sebességétől, RAM-jától, attól, hogy SSD-vel rendelkezik-e, valamint más tényezőktől függően valamivel több vagy kevesebb ideig tarthat. Mivel a művelet viszonylag rövid, érdemes elvégezni, ha gyorsítja a személyiségelemzést.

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

### Személyiségelemzés végrehajtása

Most számítsd ki a személyiségelemzést a negatív és a pozitív értékeléseket tartalmazó oszlopokhoz, és tárold az eredményt két új oszlopban. Az elemzés eredményét az adott értékelés értékelői pontszámával kell összehasonlítani. Ha például az elemzés szerint a negatív értékelés érzelmi töltete 1-es, (vagyis rendkívül pozitív,) a pozitív értékelés érzelmi töltete pedig szintén 1-es, miközben az értékelő a lehető legalacsonyabb pontszámot adta a szállodának, akkor vagy az értékelés szövege nem felel meg a pontszámnak, vagy az elemző nem ismerte fel helyesen az érzelmi töltetet. Arra kell számítanod, hogy egyes érzelmi pontszámok teljesen hibásak lesznek, és ennek gyakran érthető oka lesz: például az értékelés lehet rendkívül szarkasztikus – „Persze, IMÁDTAM fűtés nélküli szobában aludni” –, az elemző mégis pozitívnak ítéli, noha az emberi olvasó felismerné a szarkazmust. 

Az NLTK különböző személyiségelemzőket kínál tanuláshoz; ezeket felcserélheted, és megvizsgálhatod, hogy az elemzés többé-kevésbé pontos-e. Itt a VADER személyiségelemzést használjuk.

> Hutto, C.J. és Gilbert, E.E. (2014). VADER: Takarékos, szabályalapú modell a közösségimédia-szövegek hangulatelemzésére. Nyolcadik Nemzetközi Webnaplók és Közösségi Média Konferencia (ICWSM-14). Ann Arbor, MI, 2014. június.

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

A program későbbi részében, amikor készen állsz a hangulatelemzésre, az alábbiak szerint alkalmazhatod azt az egyes értékelésekre:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Ez körülbelül 120 másodpercig tart a számítógépemen, de ez gépenként eltérő lehet. Ha ki szeretnéd nyomtatni az eredményeket, és megnézni, hogy a hangulatelemzés megfelel-e az értékelésnek:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Mielőtt a kihívásban használnád a fájlt, utolsó lépésként mentsd el! Érdemes lehet az összes új oszlopot is átrendezni, hogy könnyebb legyen velük dolgozni (emberként; ez csupán esztétikai változtatás).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Futtasd le a teljes kódot a(z) [elemző jegyzetfüzethez](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (miután lefuttattad a [szűrőjegyzetfüzetedet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) létrehozásához a Hotel_Reviews_Filtered.csv-fájlt).

Összefoglalva, a lépések a következők:

1. Eredeti adatkészlet-fájl **Hotel_Reviews.csv** feltárása az előző leckében a(z) segítségével történt [adatfeltáró jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv-t a következő szűri: [szűrőjegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) amelynek eredményeként létrejön a **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv-t a következő dolgozza fel: [hangulatelemző jegyzetfüzet](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) amelynek eredményeként létrejön a **Hotel_Reviews_NLP.csv**
4. Használd a Hotel_Reviews_NLP.csv-t az alábbi NLP-kihívásban

### Összegzés

Kezdetben egy oszlopokat és adatokat tartalmazó adatkészleted volt, de nem minden adatot lehetett ellenőrizni vagy felhasználni. Feltártad az adatokat, kiszűrted azt, amire nincs szükséged, a címkéket hasznos formátumra alakítottad, kiszámítottad a saját átlagértékeidet, hozzáadtál néhány hangulatelemzési oszlopot, és remélhetőleg érdekes dolgokat tanultál a természetes nyelvű szövegek feldolgozásáról.

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Kihívás

Most, hogy elvégezted az adatkészleted hangulatelemzését, nézd meg, hogy tudod-e alkalmazni az ezen a tananyagon elsajátított módszereket (talán klaszterezéssel?) a hangulati mintázatok meghatározására. 

## Áttekintés és önálló tanulás

Végezd el [ezt a Learn modult](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) hogy többet tanulj, és különféle eszközökkel vizsgáld a szövegek hangulatát.
## Feladat 

[Próbálj ki egy másik adatkészletet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->