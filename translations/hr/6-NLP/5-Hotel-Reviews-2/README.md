# Analiza sentimenta recenzija hotela

Sada kada ste detaljno istražili skup podataka, vrijeme je da filtrirate stupce i zatim primijenite tehnike NLP-a na skup podataka kako biste stekli nove uvide o hotelima.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtriranje i operacije analize sentimenta

Kao što ste vjerojatno primijetili, skup podataka ima nekoliko problema. Neki stupci ispunjeni su beskorisnim informacijama, a drugi djeluju netočno. Ako su točni, nije jasno kako su izračunati, a odgovore nije moguće neovisno provjeriti vlastitim izračunima.

## Vježba: još malo obrade podataka

Još malo očistite podatke. Dodajte stupce koji će vam kasnije biti korisni, promijenite vrijednosti u drugim stupcima i potpuno uklonite određene stupce.

1. Početna obrada stupaca

   1. Uklonite `lat` i `lng`

   2. Zamijenite `Hotel_Address` vrijednosti sljedećim vrijednostima (ako adresa sadrži naziv grada i države, promijenite je tako da sadrži samo grad i državu).

      Ovo su jedini gradovi i države u skupu podataka:

      Amsterdam, Nizozemska

      Barcelona, Španjolska

      London, Ujedinjeno Kraljevstvo

      Milano, Italija

      Pariz, Francuska

      Beč, Austrija 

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

      Sada možete postavljati upite za podatke na razini države:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Nizozemska |    105     |
      | Barcelona, Španjolska       |    211     |
      | London, Ujedinjeno Kraljevstvo |    400     |
      | Milano, Italija           |    162     |
      | Pariz, Francuska          |    458     |
      | Beč, Austrija        |    158     |

2. Obradite stupce s metapregledima hotela

  1. Uklonite `Additional_Number_of_Scoring`

  1. Zamijenite `Total_Number_of_Reviews` ukupnim brojem recenzija za taj hotel koje se doista nalaze u skupu podataka 

  1. Zamijenite `Average_Score` vlastitim izračunatim rezultatom

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Obradite stupce s recenzijama

   1. Uklonite `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` i `days_since_review`

   2. Zadržite `Reviewer_Score`, `Negative_Review`, a `Positive_Review` kakvi jesu,
     
   3. Zadržite `Tags` zasad

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Obradite stupce s recenzentima

  1. Uklonite `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Zadržite `Reviewer_Nationality`

### Stupci s oznakama

Stupac `Tag` problematičan je jer je popis (u tekstualnom obliku) pohranjen u stupcu. Nažalost, redoslijed i broj pododjeljaka u tom stupcu nisu uvijek isti. Čovjeku je teško prepoznati izraze koji ga zanimaju jer postoji 515 000 redaka i 1427 hotela, a svaki nudi malo drukčiji izbor koji recenzent može odabrati. Upravo tu NLP dolazi do izražaja. Možete pregledati tekst, pronaći najčešće izraze i prebrojiti ih.

Nažalost, ne zanimaju nas pojedinačne riječi, nego izrazi sastavljeni od više riječi (npr. *Poslovno putovanje*). Pokretanje algoritma za izračun učestalosti višerječnih izraza na tolikoj količini podataka (6 762 646 riječi) moglo bi trajati iznimno dugo, ali bez uvida u podatke činilo bi se da je taj trošak neizbježan. Tu je korisna eksplorativna analiza podataka jer ste vidjeli neke oznake, primjerice `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , pa možete početi razmišljati o tome je li moguće znatno smanjiti količinu obrade koju morate obaviti. Srećom, moguće je — ali prvo trebate slijediti nekoliko koraka kako biste utvrdili koje vas oznake zanimaju.

### Filtriranje oznaka

Imajte na umu da je cilj skupa podataka dodati sentiment i stupce koji će vam pomoći da odaberete najbolji hotel (za sebe ili, možda, za klijenta koji vas je angažirao da izradite bota za preporuku hotela). Trebate se zapitati jesu li oznake korisne u konačnom skupu podataka. Evo jednog tumačenja (ako vam je skup podataka potreban iz drugih razloga, možda ćete zadržati drukčije oznake/od onih odabranih):

1. Vrsta putovanja je relevantna i treba je zadržati
2. Vrsta skupine gostiju je važna i treba je zadržati
3. Vrsta sobe, apartmana ili studija u kojem je gost boravio nije relevantna (svi hoteli uglavnom imaju iste sobe)
4. Uređaj s kojeg je poslana recenzija nije relevantan
5. Broj noćenja recenzenta *mogao bi* biti relevantan ako biste dulji boravak povezali s time da se gostu hotel više svidio, ali to je nategnuto i vjerojatno nevažno

Ukratko, **zadržite dvije vrste oznaka, a ostale uklonite**.

Prvo ne želite prebrojavati oznake dok ne budu u prikladnijem formatu, što znači da trebate ukloniti uglate zagrade i navodnike. To možete učiniti na nekoliko načina, ali želite odabrati najbrži jer obrada velike količine podataka može dugo trajati. Srećom, pandas nudi jednostavan način za svaki od tih koraka.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Svaka oznaka postaje nešto poput: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Zatim nailazimo na problem. Neke recenzije, odnosno retci, imaju 5 stupaca, neke 3, a neke 6. To je posljedica načina na koji je skup podataka izrađen i teško je to ispraviti. Želite izračunati učestalost svakog izraza, ali njihov je redoslijed drukčiji u svakoj recenziji, pa bi brojanje moglo biti netočno, a hotel možda neće dobiti oznaku koju zaslužuje.

Umjesto toga, različit redoslijed iskoristit ćete u svoju korist jer se svaka oznaka sastoji od više riječi, ali su oznake međusobno odvojene zarezom! Najjednostavniji je način izraditi 6 privremenih stupaca i svaku oznaku umetnuti u stupac koji odgovara njezinu redoslijedu. Zatim možete spojiti tih 6 stupaca u jedan veliki stupac i primijeniti metodu `value_counts()` na dobivenom stupcu. Kad ispišete rezultate, vidjet ćete da postoje 2428 jedinstvenih oznaka. Evo malog uzorka:

| Oznaka                            | Broj  |
| ------------------------------ | ------ |
| Putovanje u slobodno vrijeme                   | 417778 |
| Poslano s mobilnog uređaja | 307640 |
| Par                         | 252294 |
| Boravak od 1 noći                 | 193645 |
| Boravak od 2 noći                | 133937 |
| Putnik koji putuje sam                  | 108545 |
| Boravak od 3 noći                | 95821  |
| Poslovno putovanje                  | 82939  |
| Skupina                          | 65392  |
| Obitelj s malom djecom     | 61015  |
| Boravak od 4 noći                | 47817  |
| Dvokrevetna soba                    | 35207  |
| Standardna dvokrevetna soba           | 32248  |
| Superior dvokrevetna soba           | 31393  |
| Obitelj sa starijom djecom     | 26349  |
| Deluxe dvokrevetna soba             | 24823  |
| Dvokrevetna soba s bračnim ili odvojenim krevetima            | 22393  |
| Boravak od 5 noći                | 20845  |
| Standardna dvokrevetna soba s bračnim ili odvojenim krevetima   | 17483  |
| Klasična dvokrevetna soba            | 16989  |
| Superior dvokrevetna soba s bračnim ili odvojenim krevetima   | 13570  |
| 2 sobe                        | 12393  |

Neke česte oznake, kao što je `Submitted from a mobile device` , za nas nisu korisne, pa bi ih možda bilo pametno ukloniti prije brojanja pojavljivanja izraza. No, budući da je to vrlo brza operacija, možete ih ostaviti i zanemariti.

### Uklanjanje oznaka trajanja boravka

Uklanjanje tih oznaka prvi je korak i njime se malo smanjuje ukupan broj oznaka koje treba razmotriti. Imajte na umu da ih ne uklanjate iz skupa podataka, već samo izuzimate iz razmatranja pri brojanju vrijednosti koje/se zadržavaju u skupu podataka s recenzijama.

| Trajanje boravka   | Broj  |
| ---------------- | ------ |
| Boravak od 1 noći   | 193645 |
| Boravak od 2 noći | 133937 |
| Boravak od 3 noći  | 95821  |
| Boravak od 4 noći | 47817  |
| Boravak od 5 noći  | 20845  |
| Boravak od 6 noći | 9776   |
| Boravak od 7 noći  | 7399   |
| Boravak od 8 noći | 2502   |
| Boravak od 9 noći  | 1293   |
| ...              | ...    |

Postoji mnogo različitih soba, apartmana, studija i slično. Sve to uglavnom znači isto i nije vam relevantno, pa ih izuzmite iz razmatranja.

| Vrsta sobe                  | Broj |
| ----------------------------- | ----- |
| Dvokrevetna soba                   | 35207 |
| Standardna dvokrevetna soba         | 32248 |
| Superior dvokrevetna soba          | 31393 |
| Deluxe dvokrevetna soba           | 24823 |
| Dvokrevetna soba s bračnim ili odvojenim krevetima           | 22393 |
| Standardna dvokrevetna soba s bračnim ili odvojenim krevetima | 17483 |
| Klasična dvokrevetna soba           | 16989 |
| Superior dvokrevetna soba s bračnim ili odvojenim krevetima | 13570 |

Konačno, i to je sjajno (jer obrada uopće nije dugo trajala), ostat će vam sljedeće *korisne* oznake:

| Oznaka                                           | Broj  |
| --------------------------------------------- | ------ |
| Putovanje u slobodno vrijeme                                  | 417778 |
| Par                                        | 252294 |
| Putnik koji putuje sam                                | 108545 |
| Poslovno putovanje                                 | 82939  |
| Skupina (u kombinaciji s oznakom „Putnici s prijateljima”) | 67535  |
| Obitelj s malom djecom                    | 61015  |
| Obitelj sa starijom djecom                   | 26349  |
| S kućnim ljubimcem                                   | 1405   |

Mogli biste ustvrditi da je `Travellers with friends` isto što i `Group` u većoj ili manjoj mjeri, i bilo bi sasvim u redu spojiti te dvije oznake kao što je gore prikazano. Kod za prepoznavanje odgovarajućih oznaka nalazi se u [bilježnici Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Posljednji je korak izraditi nove stupce za svaku od tih oznaka. Zatim za svaki redak recenzije, ako se `Tag` stupac podudara s jednim od novih stupaca, dodajte 1, a ako se ne podudara, dodajte 0. Rezultat će biti broj recenzenata koji su odabrali ovaj hotel (ukupno) za, primjerice, poslovno ili turističko putovanje, odnosno za boravak s kućnim ljubimcem. To su korisne informacije pri preporučivanju hotela.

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

### Spremite datoteku

Na kraju spremite skup podataka u njegovu trenutačnom obliku pod novim nazivom.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operacije analize sentimenta

U ovom završnom odjeljku primijenit ćete analizu sentimenta na stupce s recenzijama i spremiti rezultate u skup podataka.

## Vježba: učitavanje i spremanje filtriranih podataka

Imajte na umu da sada učitavate filtrirani skup podataka koji je spremljen u prethodnom odjeljku, **a ne** izvorni skup podataka.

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

### Uklanjanje zaustavnih riječi

Analiza sentimenta stupaca s negativnim i pozitivnim recenzijama mogla bi potrajati dugo. Testiranje na snažnom prijenosnom računalu s brzim CPU-om trajalo je 12–14 minuta, ovisno o upotrijebljenoj biblioteci za analizu sentimenta. To je (relativno) dugo, pa vrijedi istražiti može li se postupak ubrzati. 

Uklanjanje zaustavnih riječi, odnosno uobičajenih engleskih riječi koje ne mijenjaju sentiment rečenice, prvi je korak. Njihovim uklanjanjem analiza sentimenta trebala bi se ubrzati, a da pritom ne bude manje točna (jer zaustavne riječi ne utječu na sentiment, ali usporavaju analizu). 

Najdulja negativna recenzija imala je 395 riječi, no nakon uklanjanja zaustavnih riječi ostalo ih je 195.

Uklanjanje zaustavnih riječi također je brza operacija: uklanjanje zaustavnih riječi iz 2 stupca s recenzijama u više od 515 000 redaka trajalo je 3,3 sekunde na testnom uređaju. Ovisno o brzini CPU-a vašeg uređaja, količini RAM-a, tome imate li SSD i drugim čimbenicima, postupak može trajati malo kraće ili dulje. Budući da operacija traje relativno kratko, isplati se ako ubrzava analizu sentimenta.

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

### Provođenje analize sentimenta

Sada biste trebali izračunati analizu sentimenta za stupce s negativnim i pozitivnim recenzijama te pohraniti rezultate u 2 nova stupca. Rezultat analize sentimenta usporedit ćete s ocjenom recenzenta za istu recenziju. Primjerice, ako analiza sentimenta zaključi da negativna recenzija ima sentiment 1 (izrazito pozitivan sentiment) i da pozitivna recenzija ima sentiment 1, ali recenzent je hotelu dao najnižu moguću ocjenu, tada se tekst recenzije ne podudara s ocjenom ili analizator sentimenta nije uspio ispravno prepoznati sentiment. Očekujte da će neke ocjene sentimenta biti potpuno pogrešne, a često će za to postojati objašnjenje. Primjerice, recenzija može biti izrazito sarkastična: „Naravno da sam OBOŽAVAO spavati u sobi bez grijanja”, a analizator sentimenta protumačit će je kao pozitivan sentiment, iako bi čovjek koji je pročita prepoznao sarkazam. 

NLTK nudi različite analizatore sentimenta za učenje, a možete ih zamijeniti i provjeriti je li analiza sentimenta više ili manje točna. Ovdje se upotrebljava VADER za analizu sentimenta.

> Hutto, C.J. & Gilbert, E.E. (2014). VADER: Štedljiv model temeljen na pravilima za analizu sentimenta tekstova na društvenim mrežama. Osma međunarodna konferencija o weblogovima i društvenim mrežama (ICWSM-14). Ann Arbor, MI, lipanj 2014.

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

Kasnije u programu, kada budete spremni izračunati sentiment, možete ga primijeniti na svaku recenziju ovako:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

To na mom računalu traje približno 120 sekundi, ali vrijeme će se razlikovati od računala do računala. Ako želite ispisati rezultate i provjeriti odgovara li sentiment recenziji:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Posljednje što trebate učiniti s datotekom prije nego što je upotrijebite u izazovu jest spremiti je! Trebali biste razmotriti i promjenu redoslijeda svih novih stupaca kako bi se s njima lakše radilo (za čovjeka; riječ je o kozmetičkoj promjeni).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Trebali biste pokrenuti cijeli kod za [bilježnicu za analizu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (nakon što pokrenete [svoju bilježnicu za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) da biste generirali Hotel_Reviews_Filtered.csv datoteku).

Ukratko, koraci su sljedeći:

1. Izvorna datoteka skupa podataka **Hotel_Reviews.csv** istražuje se u prethodnoj lekciji pomoću [bilježnice za istraživanje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv filtrira se pomoću [bilježnice za filtriranje](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) što daje **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv obrađuje se pomoću [bilježnice za analizu sentimenta](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) što daje **Hotel_Reviews_NLP.csv**
4. Upotrijebite Hotel_Reviews_NLP.csv u NLP izazovu u nastavku

### Zaključak

Na početku ste imali skup podataka sa stupcima i podacima, ali nije se sve moglo provjeriti ili upotrijebiti. Istražili ste podatke, izdvojili ono što vam nije potrebno, pretvorili oznake u nešto korisno, izračunali vlastite prosjeke, dodali stupce sa sentimentom i, nadamo se, naučili nešto zanimljivo o obradi prirodnog teksta.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Izazov

Sada kada ste analizirali sentiment u svojem skupu podataka, pokušajte primijeniti strategije koje ste naučili u ovom kurikulumu (možda grupiranje?) kako biste utvrdili obrasce povezane sa sentimentom. 

## Pregled i samostalno učenje

Prođite [ovaj modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) kako biste saznali više i upotrijebili različite alate za istraživanje sentimenta u tekstu.
## Zadatak 

[Isprobajte drugi skup podataka](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->