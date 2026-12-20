# Sentimentų analizė pagal viešbučių atsiliepimus

Dabar, kai išsamiai išnagrinėjote duomenų rinkinį, metas filtruoti stulpelius ir pritaikyti duomenų rinkiniui NLP metodus, kad gautumėte naujų įžvalgų apie viešbučius.

## [Pasiruošimo paskaitai viktorina](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtravimo ir sentimentų analizės operacijos

Tikriausiai pastebėjote, kad duomenų rinkinys turi keletą problemų. Kai kuriuose stulpeliuose pateikta nenaudinga informacija, o kitų reikšmės atrodo neteisingos. Net jei jos teisingos, neaišku, kaip jos apskaičiuotos, todėl atsakymų negalite nepriklausomai patikrinti savo skaičiavimais.

## Pratimas: dar šiek tiek apdorokime duomenis

Dar šiek tiek išvalykite duomenis. Pridėkite vėliau naudingų stulpelių, pakeiskite reikšmes kituose stulpeliuose ir visiškai pašalinkite tam tikrus stulpelius.

1. Pradinis stulpelių apdorojimas

   1. Pašalinkite `lat` ir `lng`

   2. Pakeiskite `Hotel_Address` reikšmes šiomis reikšmėmis (jei adrese nurodytas tas pats miestas ir šalis, pakeiskite jį į miesto ir šalies pavadinimą).

      Tai vieninteliai duomenų rinkinyje esantys miestai ir šalys:

      Amsterdamas, Nyderlandai

      Barselona, Ispanija

      Londonas, Jungtinė Karalystė

      Milanas, Italija

      Paryžius, Prancūzija

      Viena, Austrija 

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

      Dabar galite pateikti šalies lygmens duomenų užklausą:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdamas, Nyderlandai |    105     |
      | Barselona, Ispanija       |    211     |
      | Londonas, Jungtinė Karalystė |    400     |
      | Milanas, Italija           |    162     |
      | Paryžius, Prancūzija          |    458     |
      | Viena, Austrija        |    158     |

2. Apdorokite viešbučių metarecenzijų stulpelius

  1. Pašalinkite `Additional_Number_of_Scoring`

  1. Pakeiskite `Total_Number_of_Reviews` bendru šio viešbučio atsiliepimų, kurie iš tikrųjų yra duomenų rinkinyje, skaičiumi 

  1. Pakeiskite `Average_Score` savo apskaičiuotu įverčiu

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Apdorokite atsiliepimų stulpelius

   1. Pašalinkite `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` ir `days_since_review`

   2. Palikite `Reviewer_Score`, `Negative_Review`, o `Positive_Review` tokius, kokie yra,
     
   3. Palikite `Tags` kol kas

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Apdorokite recenzentų stulpelius

  1. Pašalinkite `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Palikite `Reviewer_Nationality`

### Žymų stulpeliai

Šis `Tag` stulpelis kelia problemų, nes jame pateiktas sąrašas (tekstiniu formatu) saugomas stulpelyje. Deja, šio stulpelio poskyrių tvarka ir skaičius ne visada vienodi. Žmogui sunku nustatyti, kurios frazės yra svarbios, nes yra 515 000 eilučių ir 1427 viešbučiai, o kiekvienam jų recenzentai galėjo pasirinkti šiek tiek skirtingus variantus. Čia atsiskleidžia NLP privalumai. Galite peržiūrėti tekstą, rasti dažniausiai pasitaikančias frazes ir suskaičiuoti jų dažnį.

Deja, mus domina ne pavieniai žodžiai, o kelių žodžių frazės (pvz., *Verslo kelionė*). Tokio didelio duomenų kiekio kelių žodžių dažnių pasiskirstymo skaičiavimo algoritmas (6 762 646 žodžiai) galėtų veikti nepaprastai ilgai, tad iš pirmo žvilgsnio atrodytų, jog tokių sąnaudų neišvengsite. Čia praverčia tiriamoji duomenų analizė: jau matėte tokių žymų pavyzdžių kaip `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , todėl galite pradėti svarstyti, ar įmanoma gerokai sumažinti apdorojamų duomenų kiekį. Laimei, įmanoma, bet pirmiausia turite atlikti kelis veiksmus, kad nustatytumėte, kurios žymos jus domina.

### Žymų filtravimas

Atminkite, kad duomenų rinkinio tikslas – pridėti sentimentų ir stulpelių, kurie padėtų išsirinkti geriausią viešbutį (sau arba galbūt klientui, kuriam kuriate viešbučių rekomendavimo robotą). Turite apsvarstyti, ar žymos bus naudingos galutiniame duomenų rinkinyje. Štai viena interpretacija (jei duomenų rinkinio prireiktų kitiems tikslams, būtų galima palikti kitokias žymas/ir neįtraukti į atranką):

1. Kelionės tipas yra svarbus, todėl šią žymą reikėtų palikti
2. Svečių grupės tipas yra svarbus, todėl šią žymą reikėtų palikti
3. Kambario, apartamentų ar studijos, kurioje svečias apsistojo, tipas nėra svarbus (visuose viešbučiuose kambariai iš esmės vienodi)
4. Įrenginys, kuriuo pateiktas atsiliepimas, nėra svarbus
5. Naktų, kurias recenzentas apsistojo, skaičius *galėtų* būti svarbus, jei ilgesnį apsistojimą sietumėte su didesniu pasitenkinimu viešbučiu, tačiau tai būtų pernelyg drąsi prielaida ir greičiausiai nesvarbu

Apibendrinant, **palikite dviejų rūšių žymas, o kitas pašalinkite**.

Pirmiausia nereikėtų skaičiuoti žymų, kol jos nėra tinkamai suformatuotos, todėl reikia pašalinti laužtinius skliaustus ir kabutes. Tai galima padaryti keliais būdais, tačiau rinkitės greičiausią, nes didelio duomenų kiekio apdorojimas gali užtrukti. Laimei, pandas leidžia lengvai atlikti kiekvieną iš šių veiksmų.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Kiekviena žyma atrodys maždaug taip: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Toliau susiduriame su problema. Kai kuriuose atsiliepimuose, arba eilutėse, yra 5 stulpeliai, kai kuriuose – 3, o kituose – 6. Taip yra dėl to, kaip buvo sukurtas duomenų rinkinys, ir tai sunku ištaisyti. Norite suskaičiuoti kiekvienos frazės dažnį, tačiau kiekviename atsiliepime jos išdėstytos skirtinga tvarka, todėl rezultatas gali būti netikslus, o viešbučiui gali būti nepriskirta jam priklausanti žyma.

Vietoj to pasinaudosite skirtinga tvarka, nes kiekviena žyma sudaryta iš kelių žodžių ir atskirta kableliu! Paprasčiausia sukurti 6 laikinuosius stulpelius ir į kiekvieną įterpti žymą pagal jos eilės numerį. Tada galite sujungti 6 stulpelius į vieną didelį stulpelį ir pritaikyti `value_counts()` metodą gautam stulpeliui. Išspausdinę rezultatą pamatysite, kad yra 2428 unikalios žymos. Štai nedidelis pavyzdys:

| Žyma                            | Skaičius  |
| ------------------------------ | ------ |
| Poilsinė kelionė                   | 417778 |
| Pateikta iš mobiliojo įrenginio | 307640 |
| Pora                         | 252294 |
| Apsistojo 1 nakčiai                 | 193645 |
| Apsistojo 2 naktims                | 133937 |
| Keliavo vienas                  | 108545 |
| Apsistojo 3 naktims                | 95821  |
| Verslo kelionė                  | 82939  |
| Grupė                          | 65392  |
| Šeima su mažais vaikais     | 61015  |
| Apsistojo 4 naktims                | 47817  |
| Dvivietis kambarys                    | 35207  |
| Standartinis dvivietis kambarys           | 32248  |
| Geresnysis dvivietis kambarys           | 31393  |
| Šeima su vyresniais vaikais     | 26349  |
| Liukso klasės dvivietis kambarys             | 24823  |
| Dvivietis kambarys su viena arba dviem lovomis            | 22393  |
| Apsistojo 5 naktims                | 20845  |
| Standartinis dvivietis kambarys su viena arba dviem lovomis   | 17483  |
| Klasikinis dvivietis kambarys            | 16989  |
| Geresnysis dvivietis kambarys su viena arba dviem lovomis   | 13570  |
| 2 kambariai                        | 12393  |

Kai kurios dažnos žymos, pavyzdžiui, `Submitted from a mobile device` mums nenaudingos, todėl būtų protinga jas pašalinti prieš skaičiuojant frazių dažnį. Tačiau tai atliekama taip greitai, kad galite jas palikti ir tiesiog nepaisyti.

### Apsistojimo trukmės žymų pašalinimas

Šių žymų pašalinimas yra pirmasis žingsnis, kuris šiek tiek sumažina nagrinėtinų žymų skaičių. Atkreipkite dėmesį, kad jų nešalinate iš duomenų rinkinio, o tik nusprendžiate nelaikyti jų reikšmėmis, kurių dažnį reikia skaičiuoti/atsiliepimų duomenų rinkinyje.

| Apsistojimo trukmė   | Skaičius  |
| ---------------- | ------ |
| Apsistojo 1 nakčiai   | 193645 |
| Apsistojo 2 naktims | 133937 |
| Apsistojo 3 naktims  | 95821  |
| Apsistojo 4 naktims | 47817  |
| Apsistojo 5 naktims  | 20845  |
| Apsistojo 6 naktims | 9776   |
| Apsistojo 7 naktims  | 7399   |
| Apsistojo 8 naktims | 2502   |
| Apsistojo 9 naktims  | 1293   |
| ...              | ...    |

Yra daugybė kambarių, apartamentų, studijų, butų ir panašių variantų. Visi jie reiškia maždaug tą patį ir jums nėra svarbūs, todėl neįtraukite jų į nagrinėjimą.

| Kambario tipas                  | Skaičius |
| ----------------------------- | ----- |
| Dvivietis kambarys                   | 35207 |
| Standartinis dvivietis kambarys         | 32248 |
| Geresnysis dvivietis kambarys          | 31393 |
| Liukso klasės dvivietis kambarys           | 24823 |
| Dvivietis kambarys su viena arba dviem lovomis           | 22393 |
| Standartinis dvivietis kambarys su viena arba dviem lovomis | 17483 |
| Klasikinis dvivietis kambarys           | 16989 |
| Geresnysis dvivietis kambarys su viena arba dviem lovomis | 13570 |

Galiausiai, ir tai džiugina, (nes apdoroti reikėjo visai nedaug,), liks šios *naudingos* žymos:

| Žyma                                           | Skaičius  |
| --------------------------------------------- | ------ |
| Poilsinė kelionė                                  | 417778 |
| Pora                                        | 252294 |
| Keliavo vienas                                | 108545 |
| Verslo kelionė                                 | 82939  |
| Grupė (kartu su žyma „Keliavo su draugais“) | 67535  |
| Šeima su mažais vaikais                    | 61015  |
| Šeima su vyresniais vaikais                   | 26349  |
| Su augintiniu                                   | 1405   |

Galima teigti, kad `Travellers with friends` yra tas pats, kas `Group` daugmaž, ir būtų pagrįsta šias dvi žymas sujungti, kaip parodyta pirmiau. Tinkamoms žymoms nustatyti skirtas kodas pateiktas [nešiojamojoje knygoje „Tags“](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Paskutinis žingsnis – sukurti naujus stulpelius kiekvienai iš šių žymų. Tada kiekvienoje atsiliepimo eilutėje, jei `Tag` stulpelio reikšmė atitinka vieną iš naujų stulpelių, įrašykite 1, o jei ne – 0. Rezultatas parodys, kiek recenzentų pasirinko šį viešbutį (apibendrintai) pavyzdžiui, verslo ar poilsinei kelionei arba kelionei su augintiniu; ši informacija naudinga rekomenduojant viešbutį.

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

### Išsaugokite failą

Galiausiai išsaugokite dabartinį duomenų rinkinį nauju pavadinimu.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Sentimentų analizės operacijos

Šiame paskutiniame skyriuje atliksite atsiliepimų stulpelių sentimentų analizę ir išsaugosite rezultatus duomenų rinkinyje.

## Pratimas: įkelkite ir išsaugokite filtruotus duomenis

Atkreipkite dėmesį, kad dabar įkeliate filtruotą duomenų rinkinį, išsaugotą ankstesniame skyriuje, **o ne** pradinį duomenų rinkinį.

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

### Stabdymo žodžių pašalinimas

Jei atliktumėte neigiamų ir teigiamų atsiliepimų stulpelių sentimentų analizę, tai galėtų užtrukti ilgai. Bandymas galingame bandomajame nešiojamajame kompiuteryje su sparčiu procesoriumi, priklausomai nuo naudojamos sentimentų analizės bibliotekos, truko 12–14 minučių. Tai (palyginti) ilgai, todėl verta išsiaiškinti, ar šį procesą galima paspartinti. 

Pirmasis žingsnis – pašalinti stabdymo žodžius, arba dažnus anglų kalbos žodžius, kurie nekeičia sakinio sentimento. Juos pašalinus, sentimentų analizė turėtų vykti greičiau ir neprarasti tikslumo, (nes stabdymo žodžiai neturi įtakos sentimentui, bet lėtina analizę). 

Ilgiausiame neigiamame atsiliepime buvo 395 žodžiai, o pašalinus stabdymo žodžius liko 195 žodžiai.

Stabdymo žodžių šalinimas taip pat atliekamas greitai: bandomajame įrenginyje iš dviejų atsiliepimų stulpelių, apimančių 515 000 eilučių, jie pašalinti per 3,3 sekundės. Priklausomai nuo jūsų įrenginio procesoriaus spartos, RAM kiekio, ar naudojate SSD ir kitų veiksnių, tai gali užtrukti šiek tiek trumpiau arba ilgiau. Kadangi ši operacija trumpa, ją verta atlikti, jei ji paspartina sentimentų analizę.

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

### Sentimentų analizės atlikimas

Dabar turėtumėte apskaičiuoti abiejų teigiamų ir neigiamų atsiliepimų stulpelių sentimentus ir išsaugoti rezultatus 2 naujuose stulpeliuose. Sentimento rezultatus reikėtų palyginti su to paties atsiliepimo recenzento įverčiu. Pavyzdžiui, jei analizatorius mano, kad neigiamo atsiliepimo sentimentas yra 1 (itin teigiamas sentimentas) o teigiamo atsiliepimo sentimentas taip pat yra 1, tačiau recenzentas viešbučiui skyrė mažiausią galimą įvertį, vadinasi, atsiliepimo tekstas neatitinka įverčio arba sentimentų analizatorius neteisingai nustatė sentimentą. Kai kurie sentimentų įverčiai neišvengiamai bus visiškai klaidingi, ir dažnai tam bus paaiškinimas: pavyzdžiui, atsiliepimas gali būti itin sarkastiškas („Žinoma, man LABAI PATIKO miegoti kambaryje be šildymo“), o sentimentų analizatorius jį palaikys teigiamu, nors žmogus suprastų, kad tai sarkazmas. 

NLTK pateikia įvairių sentimentų analizatorių, su kuriais galite mokytis; galite juos keisti ir palyginti, ar sentimentai nustatomi daugiau ar mažiau tiksliai. Čia naudojama VADER sentimentų analizė.

> Hutto, C.J. ir Gilbert, E.E. (2014). VADER: taupus taisyklėmis pagrįstas socialinių tinklų tekstų nuotaikų analizės modelis. Aštuntoji tarptautinė tinklaraščių ir socialinės medijos konferencija (ICWSM-14). Ann Arbor, MI, 2014 m. birželį.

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

Vėliau programoje, kai būsite pasirengę apskaičiuoti nuotaiką, galite tai pritaikyti kiekvienai apžvalgai taip:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Mano kompiuteryje tai užtrunka maždaug 120 sekundžių, tačiau kiekviename kompiuteryje trukmė skirsis. Jei norite išspausdinti rezultatus ir patikrinti, ar nuotaika atitinka apžvalgą:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Paskutinis dalykas, kurį reikia padaryti su failu prieš naudojant jį iššūkyje, – išsaugoti jį! Taip pat turėtumėte apsvarstyti galimybę pertvarkyti visus naujus stulpelius, kad su jais būtų lengva dirbti (žmogui; tai tik kosmetinis pakeitimas).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Turėtumėte paleisti visą kodą [analizės užrašinėje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (po to, kai paleidote [filtravimo užrašinę](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) kad sugeneruotumėte Hotel_Reviews_Filtered.csv failą).

Apibendrinant, veiksmai yra tokie:

1. Pradinio duomenų rinkinio failas **Hotel_Reviews.csv** išnagrinėtas ankstesnėje pamokoje naudojant [duomenų tyrinėjimo užrašinę](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv failas filtruojamas naudojant [filtravimo užrašinę](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) taip gaunamas **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv failas apdorojamas naudojant [nuotaikų analizės užrašinę](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) taip gaunamas **Hotel_Reviews_NLP.csv**
4. Naudokite Hotel_Reviews_NLP.csv toliau pateiktame NLP iššūkyje

### Išvados

Pradžioje turėjote duomenų rinkinį su stulpeliais ir duomenimis, tačiau ne visus juos buvo galima patikrinti ar panaudoti. Išnagrinėjote duomenis, atmetėte nereikalingus, pavertėte žymas naudingais duomenimis, apskaičiavote savo vidurkius, pridėjote nuotaikų stulpelių ir, tikėkimės, sužinojote įdomių dalykų apie natūralios kalbos tekstų apdorojimą.

## [Paskaitos pabaigos viktorina](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Iššūkis

Dabar, kai išanalizavote savo duomenų rinkinio nuotaikas, pažiūrėkite, ar galite pasitelkti šiame kurse išmoktas strategijas (galbūt grupavimą?) kad nustatytumėte su nuotaikomis susijusius dėsningumus. 

## Apžvalga ir savarankiškas mokymasis

Išbandykite [šį Learn modulį](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) kad sužinotumėte daugiau ir pasitelktumėte įvairius įrankius tekstų nuotaikoms tirti.
## Užduotis 

[Išbandykite kitą duomenų rinkinį](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->