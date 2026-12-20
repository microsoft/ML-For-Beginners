# Analiza sentimentelor în recenziile hotelurilor

Acum că ai explorat setul de date în detaliu, este timpul să filtrezi coloanele și apoi să folosești tehnici NLP asupra setului de date pentru a obține informații noi despre hoteluri.

## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Operațiuni de filtrare și analiză a sentimentelor

După cum probabil ai observat, setul de date are câteva probleme. Unele coloane sunt completate cu informații inutile, iar altele par incorecte. Dacă sunt corecte, nu este clar cum au fost calculate, iar răspunsurile nu pot fi verificate independent prin propriile calcule.

## Exercițiu: puțin mai multă prelucrare a datelor

Curăță datele încă puțin. Adaugă coloane care vor fi utile mai târziu, modifică valorile din alte coloane și elimină complet anumite coloane.

1. Prelucrarea inițială a coloanelor

   1. Elimină `lat` și `lng`

   2. Înlocuiește `Hotel_Address` valorile cu următoarele valori (dacă adresa conține și numele orașului, și numele țării, înlocuiește-o cu doar orașul și țara).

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

2. Prelucrează coloanele cu metadatele recenziilor hotelurilor

  1. Elimină `Additional_Number_of_Scoring`

  1. Înlocuiește `Total_Number_of_Reviews` cu numărul total de recenzii pentru hotelul respectiv care se află efectiv în setul de date 

  1. Înlocuiește `Average_Score` cu scorul calculat de noi

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Prelucrează coloanele recenziilor

   1. Elimină `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` și `days_since_review`

   2. Păstrează `Reviewer_Score`, `Negative_Review`, iar `Positive_Review` așa cum sunt,
     
   3. Păstrează `Tags` pentru moment

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Prelucrează coloanele recenzenților

  1. Elimină `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Păstrează `Reviewer_Nationality`

### Coloanele cu etichete

Coloana `Tag` este problematică, deoarece este o listă (sub formă de text) stocată în coloană. Din păcate, ordinea și numărul subsecțiunilor din această coloană nu sunt întotdeauna aceleași. Este greu pentru o persoană să identifice expresiile relevante, deoarece există 515.000 de rânduri și 1.427 de hoteluri, iar fiecare are opțiuni ușor diferite pe care un recenzent le-ar putea selecta. Aici se remarcă NLP. Poți scana textul, găsi expresiile cele mai frecvente și le poți număra.

Din păcate, nu ne interesează cuvintele individuale, ci expresiile formate din mai multe cuvinte (de exemplu, *Călătorie de afaceri*). Rularea unui algoritm de distribuție a frecvenței pentru expresii formate din mai multe cuvinte pe atâtea date (6.762.646 de cuvinte) ar putea dura o perioadă extraordinar de lungă, dar, fără să analizăm datele, s-ar părea că acest cost este inevitabil. Aici este utilă analiza exploratorie a datelor, deoarece ai văzut un eșantion de etichete precum `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , poți începe să te întrebi dacă este posibil să reduci semnificativ volumul de procesare necesar. Din fericire, este posibil — dar mai întâi trebuie să urmezi câțiva pași pentru a identifica etichetele relevante.

### Filtrarea etichetelor

Amintește-ți că scopul setului de date este să adauge analiza sentimentelor și coloane care te vor ajuta să alegi cel mai bun hotel (pentru tine sau, poate, pentru un client care ți-a cerut să creezi un bot de recomandare a hotelurilor). Trebuie să te întrebi dacă etichetele sunt utile sau nu în setul de date final. Iată o interpretare (dacă ai avea nevoie de setul de date din alte motive, s-ar putea păstra alte etichete/din selecție):

1. Tipul călătoriei este relevant și ar trebui păstrat
2. Tipul grupului de oaspeți este important și ar trebui păstrat
3. Tipul camerei, suitei sau garsonierei în care a stat oaspetele nu este relevant (practic, toate hotelurile au aceleași tipuri de camere)
4. Dispozitivul de pe care a fost trimisă recenzia nu este relevant
5. Numărul de nopți petrecute de recenzent *ar putea* fi relevant dacă ai presupune că șederile mai lungi înseamnă că oaspeților le-a plăcut mai mult hotelul, dar este o concluzie forțată și probabil irelevantă

Pe scurt, **păstrează 2 tipuri de etichete și elimină-le pe celelalte**.

Mai întâi, nu vrei să numeri etichetele până când nu sunt într-un format mai potrivit, ceea ce înseamnă eliminarea parantezelor drepte și a ghilimelelor. Poți face acest lucru în mai multe moduri, dar vrei să alegi varianta cea mai rapidă, deoarece procesarea unei cantități mari de date poate dura mult. Din fericire, pandas oferă o modalitate simplă de a face fiecare dintre acești pași.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Fiecare etichetă devine ceva de genul: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Apoi observăm o problemă. Unele recenzii, adică rânduri, au 5 coloane, altele 3, iar altele 6. Acest lucru se datorează modului în care a fost creat setul de date și este greu de remediat. Vrei să numeri frecvența fiecărei expresii, dar acestea apar în ordine diferită în fiecare recenzie, așa că numărătoarea poate fi incorectă, iar un hotel ar putea să nu primească o etichetă pe care o merita.

În schimb, vei folosi ordinea diferită în avantajul nostru, deoarece fiecare etichetă este formată din mai multe cuvinte, dar este și separată prin virgulă! Cel mai simplu mod de a face acest lucru este să creezi 6 coloane temporare și să inserezi fiecare etichetă în coloana corespunzătoare poziției sale în listă. Apoi poți îmbina cele 6 coloane într-o singură coloană mare și poți aplica metoda `value_counts()` coloanei rezultate. Dacă afișezi rezultatul, vei vedea că existau 2.428 de etichete unice. Iată un mic eșantion:

| Etichetă                            | Număr  |
| ------------------------------ | ------ |
| Călătorie de agrement                   | 417778 |
| Trimisă de pe un dispozitiv mobil | 307640 |
| Cuplu                         | 252294 |
| A stat 1 noapte                 | 193645 |
| A stat 2 nopți                | 133937 |
| Călător singur                  | 108545 |
| A stat 3 nopți                | 95821  |
| Călătorie de afaceri                  | 82939  |
| Grup                          | 65392  |
| Familie cu copii mici     | 61015  |
| A stat 4 nopți                | 47817  |
| Cameră dublă                    | 35207  |
| Cameră dublă standard           | 32248  |
| Cameră dublă superioară           | 31393  |
| Familie cu copii mai mari     | 26349  |
| Cameră dublă deluxe             | 24823  |
| Cameră dublă sau twin            | 22393  |
| A stat 5 nopți                | 20845  |
| Cameră dublă sau twin standard   | 17483  |
| Cameră dublă clasică            | 16989  |
| Cameră dublă sau twin superioară   | 13570  |
| 2 camere                        | 12393  |

Unele dintre etichetele frecvente, precum `Submitted from a mobile device` nu ne sunt de folos, așa că ar putea fi o idee bună să le elimini înainte de a număra aparițiile expresiilor; totuși, operațiunea este atât de rapidă încât le poți lăsa și le poți ignora.

### Eliminarea etichetelor privind durata șederii

Eliminarea acestor etichete este primul pas și reduce ușor numărul total de etichete care trebuie luate în considerare. Reține că nu le elimini din setul de date, ci doar alegi să nu le iei în calcul ca valori de numărat/și să le păstrezi în setul de date al recenziilor.

| Durata șederii   | Număr  |
| ---------------- | ------ |
| A stat 1 noapte   | 193645 |
| A stat  2 nopți | 133937 |
| A stat 3 nopți  | 95821  |
| A stat  4 nopți | 47817  |
| A stat 5 nopți  | 20845  |
| A stat  6 nopți | 9776   |
| A stat 7 nopți  | 7399   |
| A stat  8 nopți | 2502   |
| A stat 9 nopți  | 1293   |
| ...              | ...    |

Există o mare varietate de camere, suite, garsoniere, apartamente și așa mai departe. În mare, toate înseamnă același lucru și nu sunt relevante pentru tine, așa că nu le mai lua în considerare.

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

În cele din urmă, și aceasta este partea plăcută (pentru că nu a necesitat multă procesare), vei rămâne cu următoarele *utile* etichete:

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

Ai putea susține că `Travellers with friends` este același lucru cu `Group` mai mult sau mai puțin, și ar fi rezonabil să le combini pe cele două, așa cum s-a făcut mai sus. Codul pentru identificarea etichetelor corecte se află în [notebookul Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Ultimul pas este să creezi coloane noi pentru fiecare dintre aceste etichete. Apoi, pentru fiecare rând de recenzie, dacă `Tag` coloana corespunde uneia dintre coloanele noi, adaugă 1; dacă nu, adaugă 0. Rezultatul final va indica de câți recenzenți a fost ales acest hotel (în total) de exemplu, pentru călătorii de afaceri față de cele de agrement sau pentru a aduce un animal de companie; acestea sunt informații utile când recomanzi un hotel.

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

În cele din urmă, salvează setul de date în forma sa actuală, atribuindu-i un nume nou.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operațiuni de analiză a sentimentelor

În această secțiune finală, vei aplica analiza sentimentelor coloanelor cu recenzii și vei salva rezultatele într-un set de date.

## Exercițiu: încarcă și salvează datele filtrate

Reține că acum încarci setul de date filtrat, care a fost salvat în secțiunea anterioară, **nu** setul de date original.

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

Dacă ai rula analiza sentimentelor pentru coloanele cu recenzii negative și pozitive, procesarea ar putea dura mult. Testarea pe un laptop de testare performant, cu un procesor rapid, a durat între 12 și 14 minute, în funcție de biblioteca de analiză a sentimentelor utilizată. Este un interval (relativ) lung, așa că merită să verifici dacă procesul poate fi accelerat. 

Eliminarea cuvintelor de oprire, adică a cuvintelor englezești comune care nu schimbă sentimentul unei propoziții, este primul pas. Eliminându-le, analiza sentimentelor ar trebui să ruleze mai repede, fără să fie mai puțin precisă (deoarece cuvintele de oprire nu afectează sentimentul, dar încetinesc analiza). 

Cea mai lungă recenzie negativă avea 395 de cuvinte, dar după eliminarea cuvintelor de oprire are 195 de cuvinte.

Eliminarea cuvintelor de oprire este și o operațiune rapidă: eliminarea lor din 2 coloane de recenzii, pe 515.000 de rânduri, a durat 3,3 secunde pe dispozitivul de testare. În funcție de viteza procesorului dispozitivului tău, de memoria RAM, de existența unui SSD și de alți factori, poate dura puțin mai mult sau mai puțin. Durata relativ scurtă a operațiunii înseamnă că merită să o faci dacă îmbunătățește timpul necesar analizei sentimentelor.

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

Acum ar trebui să calculezi analiza sentimentelor pentru coloanele cu recenzii negative și pozitive și să stochezi rezultatul în 2 coloane noi. Testul sentimentului va consta în compararea rezultatului cu scorul acordat de recenzent aceleiași recenzii. De exemplu, dacă analiza sentimentelor consideră că recenzia negativă exprimă un sentiment de 1 (un sentiment extrem de pozitiv) iar recenzia pozitivă exprimă un sentiment de 1, dar recenzentul a acordat hotelului cel mai mic scor posibil, atunci fie textul recenziei nu corespunde scorului, fie analizatorul de sentimente nu a putut recunoaște corect sentimentul. Este de așteptat ca unele scoruri ale sentimentelor să fie complet greșite, iar adesea acest lucru va putea fi explicat; de exemplu, recenzia ar putea fi extrem de sarcastică: „Desigur că mi-a plăcut la NEBUNIE să dorm într-o cameră fără încălzire”, iar analizatorul de sentimente ar putea considera că sentimentul este pozitiv, deși un om care citește textul și-ar da seama că este sarcasm. 

NLTK oferă diferiți analizatori de sentimente cu care poți învăța; îi poți înlocui și poți vedea dacă analiza sentimentelor este mai mult sau mai puțin precisă. Aici se folosește analiza sentimentelor VADER.

> Hutto, C.J. și Gilbert, E.E. (2014). VADER: un model parcimonios, bazat pe reguli, pentru analiza sentimentului în textele de pe rețelele sociale. A opta Conferință internațională despre webloguri și rețele sociale (ICWSM-14). Ann Arbor, MI, iunie 2014.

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

Mai târziu, când programul tău este gata să calculeze sentimentul, îl poți aplica fiecărei recenzii astfel:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Acest lucru durează aproximativ 120 de secunde pe computerul meu, dar durata va varia de la un computer la altul. Dacă vrei să afișezi rezultatele și să vezi dacă sentimentul corespunde recenziei:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Ultimul lucru pe care trebuie să-l faci cu fișierul înainte de a-l folosi în provocare este să-l salvezi! Ar trebui să iei în considerare și reordonarea tuturor coloanelor noi, ca să fie ușor de folosit (pentru o persoană, este o modificare pur cosmetică).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Ar trebui să rulezi întregul cod pentru [notebookul de analiză](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (după ce ai rulat [notebookul de filtrare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) pentru a genera fișierul Hotel_Reviews_Filtered.csv).

Recapitulând, pașii sunt:

1. Fișierul setului de date original **Hotel_Reviews.csv** este explorat în lecția anterioară cu ajutorul [notebookului de explorare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviews.csv este filtrat de [notebookul de filtrare](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) rezultând fișierul **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filtered.csv este procesat de [notebookul de analiză a sentimentului](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) rezultând fișierul **Hotel_Reviews_NLP.csv**
4. Folosește Hotel_Reviews_NLP.csv în Provocarea NLP de mai jos

### Concluzie

La început aveai un set de date cu coloane și date, dar nu toate puteau fi verificate sau folosite. Ai explorat datele, ai eliminat ceea ce nu îți trebuia, ai transformat etichetele în ceva util, ți-ai calculat propriile medii, ai adăugat câteva coloane pentru sentiment și, sperăm, ai învățat lucruri interesante despre procesarea limbajului natural.

## [Test de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Provocare

Acum că ai analizat sentimentul în setul tău de date, vezi dacă poți folosi strategiile învățate în acest curriculum (poate clustering?) pentru a identifica tipare legate de sentiment. 

## Recapitulare și studiu individual

Parcurge [acest modul Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) pentru a afla mai multe și a folosi instrumente diferite pentru a explora sentimentul din texte.
## Temă 

[Încearcă un alt set de date](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->