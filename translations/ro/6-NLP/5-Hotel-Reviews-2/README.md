# Analiza sentimentelor folosind recenziile hotelurilor

Acum că ai explorat setul de date în detaliu, este timpul să filtrezi coloanele și apoi să folosești tehnici NLP pe setul de date pentru a obține perspective noi despre hoteluri.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operațiuni de filtrare și analiză a sentimentelor

După cum probabil ai observat, setul de date are câteva probleme. Unele coloane sunt pline cu informații inutile, iar altele par incorecte. Dacă sunt corecte, nu este clar cum au fost calculate, iar rezultatele nu pot fi verificate independent prin propriile calcule.

## Exercițiu: puțină prelucrare suplimentară a datelor

Curăță datele puțin mai mult. Adaugă coloane care vor fi utile mai târziu, modifică valorile din alte coloane și elimină complet anumite coloane.

1. Prelucrarea inițială a coloanelor

   1. Elimină `lat` și `lng`

   2. Înlocuiește `Hotel_Address` valorile cu următoarele valori (dacă adresa conține numele orașului și al țării, înlocuiește-o doar cu orașul și țara).

      Acestea sunt singurele orașe și țări din setul de date:

      Amsterdam, Țările de Jos

      Barcelona, Spania

      Londra, Regatul Unit

      Milano, Italia

      Paris, Franța

      Viena, Austria 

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

      Acum poți interoga datele la nivel de țară:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Țările de Jos |    105     |
      | Barcelona, Spania       |    211     |
      | Londra, Regatul Unit |    400     |
      | Milano, Italia           |    162     |
      | Paris, Franța          |    458     |
      | Viena, Austria        |    158     |

2. Prelucrează coloanele de metadate ale hotelului

  1. Elimină `Additional_Number_of_Scoring`

  1. Înlocuiește `Total_Number_of_Reviews` cu numărul total de recenzii pentru hotelul respectiv care se află efectiv în setul de date 

  1. Înlocuiește `Average_Score` cu scorul calculat de noi

  ```python
  # Drop `Additional_Number_of_Scoring`
  df.drop(["Additional_Number_of_Scoring"], axis = 1, inplace=True)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Prelucrează coloanele recenziilor

   1. Elimină `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` și `days_since_review`

   2. Păstrează `Reviewer_Score`, `Negative_Review`, și `Positive_Review` așa cum sunt,
     
   3. Păstrează `Tags` pentru moment

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Prelucrează coloanele recenzenților

  1. Elimină `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Păstrează `Reviewer_Nationality`

### Coloanele etichetelor

Coloana `Tag` este problematică, deoarece este o listă (sub formă de text) stocată în coloană. Din păcate, ordinea și numărul subsecțiunilor din această coloană nu sunt întotdeauna aceleași. Este greu pentru o persoană să identifice expresiile relevante, deoarece există 515.000 de rânduri și 1427 de hoteluri, fiecare având opțiuni ușor diferite dintre care un recenzent poate alege. Aici excelează NLP. Poți scana textul, găsi expresiile cele mai frecvente și le poți număra.

Din păcate, nu ne interesează cuvintele individuale, ci expresiile formate din mai multe cuvinte (de exemplu, *Călătorie de afaceri*). Rularea unui algoritm de distribuție a frecvenței pentru expresii formate din mai multe cuvinte pe atâtea date (6.762.646 de cuvinte) ar putea dura foarte mult, dar fără să analizezi datele, ar părea o cheltuială necesară. Aici devine utilă analiza exploratorie a datelor, deoarece ai văzut un eșantion de etichete precum `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , poți începe să te întrebi dacă este posibil să reduci considerabil volumul de prelucrare necesar. Din fericire, se poate, dar mai întâi trebuie să urmezi câțiva pași pentru a stabili ce etichete te interesează.

### Filtrarea etichetelor

Amintește-ți că scopul setului de date este să adauge analiza sentimentelor și coloane care te vor ajuta să alegi cel mai bun hotel (pentru tine sau, poate, pentru un client care ți-a cerut să creezi un bot de recomandare a hotelurilor). Trebuie să te întrebi dacă etichetele sunt utile sau nu în setul de date final. Iată o interpretare (dacă ai avea nevoie de setul de date din alte motive, ar putea fi păstrate etichete diferite/din selecție):

1. Tipul călătoriei este relevant și ar trebui păstrat
2. Tipul grupului de oaspeți este important și ar trebui păstrat
3. Tipul camerei, al apartamentului sau al garsonierei în care a stat oaspetele nu este relevant (practic, toate hotelurile au aceleași tipuri de camere)
4. Dispozitivul de pe care a fost trimisă recenzia nu este relevant
5. Numărul de nopți petrecute de recenzent *ar putea* fi relevant dacă ai considera că șederile mai lungi înseamnă că le-a plăcut mai mult hotelul, dar este o presupunere forțată și probabil irelevantă

Pe scurt, **păstrează 2 tipuri de etichete și elimină-le pe celelalte**.

În primul rând, nu vrei să numeri etichetele până când nu au un format mai bun, ceea ce înseamnă eliminarea parantezelor pătrate și a ghilimelelor. Poți face acest lucru în mai multe moduri, dar vrei să alegi metoda cea mai rapidă, deoarece prelucrarea unei cantități mari de date poate dura mult. Din fericire, pandas oferă o metodă simplă pentru fiecare dintre acești pași.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Fiecare etichetă devine ceva de genul: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Apoi descoperim o problemă. Unele recenzii sau rânduri au 5 coloane, altele 3, iar altele 6. Acest lucru se datorează modului în care a fost creat setul de date și este greu de remediat. Vrei să obții numărul de apariții pentru fiecare expresie, dar ordinea lor diferă în fiecare recenzie, așa că numărătoarea poate fi incorectă, iar unui hotel i s-ar putea să nu i se atribuie o etichetă pe care o merita.

În schimb, vei folosi ordinea diferită în avantajul nostru, deoarece fiecare etichetă este formată din mai multe cuvinte, dar este și separată prin virgulă! Cel mai simplu mod de a face acest lucru este să creezi 6 coloane temporare, inserând fiecare etichetă în coloana corespunzătoare ordinii sale. Apoi poți uni cele 6 coloane într-o singură coloană mare și poți rula `value_counts()` metoda pe coloana rezultată. Dacă afișezi rezultatul, vei vedea că existau 2428 de etichete unice. Iată un eșantion mic:

| Etichetă                            | Număr  |
| ------------------------------ | ------ |
| Călătorie de agrement                   | 417778 |
| Trimis de pe un dispozitiv mobil | 307640 |
| Cuplu                         | 252294 |
| Ședere de 1 noapte                 | 193645 |
| Ședere de 2 nopți                | 133937 |
| Călător singur                  | 108545 |
| Ședere de 3 nopți                | 95821  |
| Călătorie de afaceri                  | 82939  |
| Grup                          | 65392  |
| Familie cu copii mici     | 61015  |
| Ședere de 4 nopți                | 47817  |
| Cameră dublă                    | 35207  |
| Cameră dublă standard           | 32248  |
| Cameră dublă superioară           | 31393  |
| Familie cu copii mai mari     | 26349  |
| Cameră dublă deluxe             | 24823  |
| Cameră dublă sau twin            | 22393  |
| Ședere de 5 nopți                | 20845  |
| Cameră dublă sau twin standard   | 17483  |
| Cameră dublă clasică            | 16989  |
| Cameră dublă sau twin superioară   | 13570  |
| 2 camere                        | 12393  |

Unele dintre etichetele frecvente, precum `Submitted from a mobile device` nu ne sunt de folos, așa că ar putea fi o idee bună să le eliminăm înainte de a număra aparițiile expresiilor, dar operațiunea este atât de rapidă încât le poți lăsa și le poți ignora.

### Eliminarea etichetelor privind durata șederii

Eliminarea acestor etichete este primul pas și reduce puțin numărul total de etichete luate în considerare. Reține că nu le elimini din setul de date, ci doar alegi să nu le iei în considerare ca valori de numărat/și păstrat în setul de date al recenziilor.

| Durata șederii   | Număr  |
| ---------------- | ------ |
| Ședere de 1 noapte   | 193645 |
| Ședere de 2 nopți | 133937 |
| Ședere de 3 nopți  | 95821  |
| Ședere de 4 nopți | 47817  |
| Ședere de 5 nopți  | 20845  |
| Ședere de 6 nopți | 9776   |
| Ședere de 7 nopți  | 7399   |
| Ședere de 8 nopți | 2502   |
| Ședere de 9 nopți  | 1293   |
| ...              | ...    |

Există o mare varietate de camere, apartamente, garsoniere și așa mai departe. Toate înseamnă aproximativ același lucru și nu sunt relevante pentru tine, așa că elimină-le din ceea ce iei în considerare.

| Tipul camerei                  | Număr |
| ----------------------------- | ----- |
| Cameră dublă                   | 35207 |
| Cameră dublă standard         | 32248 |
| Cameră dublă superioară          | 31393 |
| Cameră dublă deluxe           | 24823 |
| Cameră dublă sau twin           | 22393 |
| Cameră dublă sau twin standard | 17483 |
| Cameră dublă clasică           | 16989 |
| Cameră dublă sau twin superioară | 13570 |

În cele din urmă, și aceasta este o veste excelentă (pentru că nu a necesitat multă prelucrare), vei rămâne cu următoarele *utile* etichete:

| Etichetă                                           | Număr  |
| --------------------------------------------- | ------ |
| Călătorie de agrement                                  | 417778 |
| Cuplu                                        | 252294 |
| Călător singur                                | 108545 |
| Călătorie de afaceri                                 | 82939  |
| Grup (combinat cu Călători cu prietenii) | 67535  |
| Familie cu copii mici                    | 61015  |
| Familie cu copii mai mari                   | 26349  |
| Cu un animal de companie                                   | 1405   |

Ai putea susține că `Travellers with friends` este același lucru cu `Group` mai mult sau mai puțin, și ar fi rezonabil să le combini pe cele două, așa cum s-a făcut mai sus. Codul pentru identificarea etichetelor corecte se găsește în [notebookul Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Ultimul pas este să creezi coloane noi pentru fiecare dintre aceste etichete. Apoi, pentru fiecare rând de recenzie, dacă `Tag` coloana corespunde uneia dintre coloanele noi, adaugă 1; dacă nu, adaugă 0. Rezultatul final va indica numărul recenzenților care au ales acest hotel (în total) de exemplu, pentru călătorii de afaceri față de cele de agrement sau pentru a călători cu un animal de companie. Acestea sunt informații utile atunci când recomanzi un hotel.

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

### Salvează fișierul

În cele din urmă, salvează setul de date așa cum este acum, sub un nume nou.

```python
df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1, inplace=True)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operațiuni de analiză a sentimentelor

În această secțiune finală, vei aplica analiza sentimentelor coloanelor cu recenzii și vei salva rezultatele într-un set de date.

## Exercițiu: încarcă și salvează datele filtrate

Reține că acum încarci setul de date filtrat, salvat în secțiunea anterioară, **nu** setul de date original.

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

### Eliminarea cuvintelor de oprire

Dacă ai rula analiza sentimentelor pe coloanele Negative și Positive review, ar putea dura mult. Într-un test efectuat pe un laptop performant, cu un procesor rapid, a durat între 12 și 14 minute, în funcție de biblioteca de analiză a sentimentelor folosită. Este o durată (relativ) mare, așa că merită să verifici dacă procesul poate fi accelerat. 

Eliminarea cuvintelor de oprire, adică a cuvintelor frecvente din engleză care nu schimbă sentimentul unei propoziții, este primul pas. Eliminarea lor ar trebui să accelereze analiza sentimentelor, fără să-i reducă precizia (deoarece cuvintele de oprire nu afectează sentimentul, dar încetinesc analiza). 

Cea mai lungă recenzie negativă avea 395 de cuvinte, dar după eliminarea cuvintelor de oprire are 195 de cuvinte.

Eliminarea cuvintelor de oprire este, de asemenea, rapidă: eliminarea lor din 2 coloane de recenzii, în 515.000 de rânduri, a durat 3,3 secunde pe dispozitivul de testare. În funcție de viteza procesorului dispozitivului tău, de memoria RAM, de existența unui SSD și de alți factori, operațiunea poate dura puțin mai mult sau mai puțin. Deoarece durează relativ puțin, merită făcută dacă îmbunătățește timpul necesar analizei sentimentelor.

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

### Efectuarea analizei sentimentelor

Acum ar trebui să calculezi analiza sentimentelor pentru coloanele recenziilor negative și pozitive și să stochezi rezultatul în 2 coloane noi. Rezultatul analizei sentimentelor va fi comparat cu scorul acordat de recenzent pentru aceeași recenzie. De exemplu, dacă analiza sentimentelor consideră că recenzia negativă exprimă un sentiment de 1 (sentiment extrem de pozitiv) iar recenzia pozitivă exprimă un sentiment de 1, dar recenzentul a acordat hotelului cel mai mic scor posibil, atunci fie textul recenziei nu corespunde scorului, fie analizorul de sentimente nu a reușit să recunoască corect sentimentul. Este de așteptat ca unele scoruri de sentiment să fie complet greșite, iar acest lucru va putea fi adesea explicat; de exemplu, recenzia poate fi extrem de sarcastică: „Desigur că mi-a plăcut la nebunie să dorm într-o cameră fără încălzire”, iar analizorul de sentimente să creadă că exprimă un sentiment pozitiv, deși un om care o citește și-ar da seama că este sarcasm. 

NLTK oferă diferiți analizatori de sentimente pe care îi poți folosi pentru a învăța; îi poți înlocui și poți vedea dacă analiza sentimentelor este mai mult sau mai puțin precisă. Aici se folosește analiza sentimentelor VADER.

> Hutto, C.J. și Gilbert, E.E. (2014). VADER: Un model parcimonios, bazat pe reguli, pentru analiza sentimentului textelor din rețelele sociale. A opta Conferință Internațională despre Bloguri și Rețele Sociale (ICWSM-14). Ann Arbor, MI, iunie 2014.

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

Mai târziu, când vei fi gata să calculezi sentimentul în programul tău, îl poți aplica fiecărei recenzii astfel:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Pe computerul meu, acest lucru durează aproximativ 120 de secunde, dar durata va varia de la un computer la altul. Dacă vrei să afișezi rezultatele și să verifici dacă sentimentul corespunde recenziei:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Ultimul lucru pe care trebuie să-l faci cu fișierul înainte de a-l folosi în provocare este să-l salvezi! Ar trebui să iei în considerare și reordonarea tuturor coloanelor noi, ca să fie ușor de utilizat (pentru o persoană; este o modificare pur estetică).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Ar trebui să rulezi întregul cod pentru [notebookul de analiză](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (după ce ai rulat [notebookul de filtrare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) pentru a genera fișierul Hotel_Reviews_Filtered.csv).

În concluzie, pașii sunt:

1. Fișierul setului de date original **Hotel_Reviews.csv** este explorat în lecția anterioară cu ajutorul [notebookului de explorare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv este filtrat cu ajutorul [notebookului de filtrare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) ceea ce generează **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv este procesat cu ajutorul [notebookului de analiză a sentimentului](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) ceea ce generează **Hotel_Reviews_NLP.csv**
4. Folosește Hotel_Reviews_NLP.csv în Provocarea NLP de mai jos

### Concluzie

La început, aveai un set de date cu coloane și date, dar nu toate puteau fi verificate sau utilizate. Ai explorat datele, ai eliminat ceea ce nu-ți trebuie, ai transformat etichetele în ceva util, ți-ai calculat propriile medii, ai adăugat câteva coloane de sentiment și, sperăm, ai învățat lucruri interesante despre procesarea textului natural.

## [Chestionar de după curs](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Provocare

Acum că ai analizat sentimentul din setul tău de date, vezi dacă poți folosi strategiile învățate în acest curriculum (poate gruparea?) pentru a identifica tipare legate de sentiment. 

## Recapitulare și studiu individual

Parcurge [acest modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) pentru a afla mai multe și pentru a folosi instrumente diferite în explorarea sentimentului din texte.
## Temă 

[Încearcă un set de date diferit](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->