# Analiza nastrojów na podstawie opinii o hotelach

Po szczegółowym zapoznaniu się ze zbiorem danych pora odfiltrować kolumny, a następnie wykorzystać techniki NLP, aby uzyskać nowe informacje o hotelach.

## [Quiz przed zajęciami](https://ff-quizzes.netlify.app/en/ml/quiz/39)

### Filtrowanie i analiza nastrojów

Jak zapewne zauważono, zbiór danych ma kilka problemów. Niektóre kolumny zawierają bezużyteczne informacje, inne wydają się niepoprawne. Jeśli są poprawne, nie wiadomo, jak je obliczono, a wyników nie można niezależnie zweryfikować na podstawie własnych obliczeń.

## Ćwiczenie: dalsze przetwarzanie danych

Nieco dokładniej oczyść dane. Dodaj kolumny, które przydadzą się później, zmień wartości w innych kolumnach i całkowicie usuń niektóre kolumny.

1. Wstępne przetwarzanie kolumn

   1. Usuń `lat` i `lng`

   2. Zastąp `Hotel_Address` wartościami podanymi poniżej (jeśli adres zawiera nazwę miasta i kraju, zmień go na samą nazwę miasta i kraju).

      W zbiorze danych występują tylko następujące miasta i kraje:

      Amsterdam, Holandia

      Barcelona, Hiszpania

      Londyn, Zjednoczone Królestwo

      Mediolan, Włochy

      Paryż, Francja

      Wiedeń, Austria 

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

      Teraz możesz pobierać dane na poziomie kraju:

      ```python
      display(df.groupby("Hotel_Address").agg({"Hotel_Name": "nunique"}))
      ```

      | Hotel_Address          | Hotel_Name |
      | :--------------------- | :--------: |
      | Amsterdam, Holandia |    105     |
      | Barcelona, Hiszpania       |    211     |
      | Londyn, Zjednoczone Królestwo |    400     |
      | Mediolan, Włochy           |    162     |
      | Paryż, Francja          |    458     |
      | Wiedeń, Austria        |    158     |

2. Przetwórz kolumny z metadanymi i ocenami zbiorczymi hoteli

  1. Usuń `Additional_Number_of_Scoring`

  1. Zastąp `Total_Number_of_Reviews` łączną liczbą opinii o danym hotelu, które faktycznie znajdują się w zbiorze danych 

  1. Zastąp `Average_Score` własną obliczoną oceną

  ```python
  # Drop `Additional_Number_of_Scoring`
  df = df.drop(["Additional_Number_of_Scoring"], axis = 1)
  # Replace `Total_Number_of_Reviews` and `Average_Score` with our own calculated values
  df.Total_Number_of_Reviews = df.groupby('Hotel_Name').transform('count')
  df.Average_Score = round(df.groupby('Hotel_Name').Reviewer_Score.transform('mean'), 1)
  ```

3. Przetwórz kolumny z opiniami

   1. Usuń `Review_Total_Negative_Word_Counts`, `Review_Total_Positive_Word_Counts`, `Review_Date` i `days_since_review`

   2. Zachowaj `Reviewer_Score`, `Negative_Review`, a także `Positive_Review` bez zmian,
     
   3. Zachowaj `Tags` na razie

     - We'll be doing some additional filtering operations on the tags in the next section and then tags will be dropped

4. Przetwórz kolumny z informacjami o autorach opinii

  1. Usuń `Total_Number_of_Reviews_Reviewer_Has_Given`
  
  2. Zachowaj `Reviewer_Nationality`

### Kolumny z tagami

Kolumna `Tag` jest problematyczna, ponieważ zawiera listę (w postaci tekstu) przechowywaną w kolumnie. Niestety kolejność i liczba podsekcji w tej kolumnie nie zawsze są takie same. Człowiekowi trudno wskazać interesujące go wyrażenia, ponieważ zbiór zawiera 515 000 wierszy i 1427 hoteli, a dla każdego z nich autor opinii mógł wybrać nieco inne opcje. Właśnie w takich sytuacjach NLP sprawdza się doskonale. Można przeskanować tekst, znaleźć najczęściej występujące wyrażenia i policzyć ich wystąpienia.

Niestety interesują nas nie pojedyncze słowa, lecz wielowyrazowe wyrażenia (np. *Podróż służbowa*). Uruchomienie algorytmu obliczającego częstość wielowyrazowych wyrażeń na takiej ilości danych (6 762 646 słów) mogłoby zająć bardzo dużo czasu, ale bez sprawdzenia danych mogłoby się wydawać, że to konieczny koszt. W tym miejscu przydaje się eksploracyjna analiza danych: po zapoznaniu się z przykładowymi tagami, takimi jak `[' Business trip  ', ' Solo traveler ', ' Single Room ', ' Stayed 5 nights ', ' Submitted from  a mobile device ']` , można zacząć się zastanawiać, czy da się znacznie ograniczyć ilość potrzebnego przetwarzania. Na szczęście tak — najpierw trzeba jednak wykonać kilka kroków, aby ustalić, które tagi nas interesują.

### Filtrowanie tagów

Pamiętaj, że celem pracy ze zbiorem danych jest dodanie informacji o nastrojach oraz kolumn, które pomogą wybrać najlepszy hotel (dla siebie albo na potrzeby klienta, który zlecił Ci stworzenie bota polecającego hotele). Zastanów się, czy tagi będą przydatne w końcowym zbiorze danych. Oto jedna z możliwych interpretacji (jeśli zbiór danych miałby służyć innym celom, inne tagi mogłyby pozostać w/wyborze):

1. Rodzaj podróży jest istotny i ten tag należy zachować
2. Rodzaj grupy gości jest ważny i ten tag należy zachować
3. Rodzaj pokoju, apartamentu typu suite lub studia, w którym zatrzymał się gość, nie ma znaczenia (we wszystkich hotelach pokoje są zasadniczo takie same)
4. Urządzenie, z którego wysłano opinię, nie ma znaczenia
5. Liczba nocy, które autor opinii spędził w hotelu *może* mieć znaczenie, jeśli założymy, że dłuższy pobyt oznacza, iż hotel bardziej mu się podobał, ale to dość daleko idące założenie i prawdopodobnie nie ma to znaczenia

Podsumowując, **zachowaj 2 rodzaje tagów, a pozostałe usuń**.

Po pierwsze, nie należy zliczać tagów, dopóki nie zostaną przekształcone do lepszego formatu, co oznacza usunięcie nawiasów kwadratowych i cudzysłowów. Można to zrobić na kilka sposobów, ale warto wybrać najszybszy, ponieważ przetworzenie dużej ilości danych może zająć dużo czasu. Na szczęście pandas oferuje prosty sposób na wykonanie każdego z tych kroków.

```Python
# Remove opening and closing brackets
df.Tags = df.Tags.str.strip("[']")
# remove all quotes too
df.Tags = df.Tags.str.replace(" ', '", ",", regex = False)
```

Każdy tag będzie wyglądać mniej więcej tak: `Business trip, Solo traveler, Single Room, Stayed 5 nights, Submitted from a mobile device`. 

Następnie napotykamy problem. Niektóre opinie, czyli wiersze, mają 5 kolumn, inne 3, a jeszcze inne 6. Wynika to ze sposobu utworzenia zbioru danych i trudno to naprawić. Chcemy policzyć częstość występowania każdego wyrażenia, ale w każdej opinii wyrażenia występują w innej kolejności, więc wyniki zliczania mogą być niedokładne, a hotel może nie otrzymać tagu, na który zasłużył.

Zamiast tego wykorzystamy różną kolejność na swoją korzyść, ponieważ każdy tag składa się z wielu słów, ale jest też oddzielony przecinkiem! Najprościej utworzyć 6 tymczasowych kolumn i wstawić każdy tag do kolumny odpowiadającej jego kolejności w tagu. Następnie można połączyć 6 kolumn w jedną dużą kolumnę i uruchomić metodę `value_counts()` na wynikowej kolumnie. Po wyświetleniu wyników zobaczysz, że wystąpiły 2428 unikatowe tagi. Oto niewielka próbka:

| Tag                            | Liczba  |
| ------------------------------ | ------ |
| Podróż wypoczynkowa                   | 417778 |
| Wysłano z urządzenia mobilnego | 307640 |
| Para                         | 252294 |
| Pobyt: 1 noc                 | 193645 |
| Pobyt: 2 noce                | 133937 |
| Podróżujący samotnie                  | 108545 |
| Pobyt: 3 noce                | 95821  |
| Podróż służbowa                  | 82939  |
| Grupa                          | 65392  |
| Rodzina z małymi dziećmi     | 61015  |
| Pobyt: 4 noce                | 47817  |
| Pokój dwuosobowy                    | 35207  |
| Standardowy pokój dwuosobowy           | 32248  |
| Pokój dwuosobowy typu superior           | 31393  |
| Rodzina ze starszymi dziećmi     | 26349  |
| Pokój dwuosobowy typu deluxe             | 24823  |
| Pokój dwuosobowy z łóżkiem podwójnym lub dwoma pojedynczymi            | 22393  |
| Pobyt: 5 nocy                | 20845  |
| Standardowy pokój dwuosobowy z łóżkiem podwójnym lub dwoma pojedynczymi   | 17483  |
| Klasyczny pokój dwuosobowy            | 16989  |
| Pokój dwuosobowy typu superior z łóżkiem podwójnym lub dwoma pojedynczymi   | 13570  |
| 2 pokoje                        | 12393  |

Niektóre popularne tagi, takie jak `Submitted from a mobile device` są nam niepotrzebne, więc rozsądnie byłoby usunąć je przed zliczaniem wystąpień wyrażeń. Operacja jest jednak tak szybka, że można je pozostawić i zignorować.

### Usuwanie tagów dotyczących długości pobytu

Usunięcie tych tagów to pierwszy krok. Nieznacznie zmniejsza liczbę tagów branych pod uwagę. Pamiętaj, że nie usuwasz ich ze zbioru danych — jedynie pomijasz je przy zliczaniu wartości, które/pozostaną w zbiorze danych z opiniami.

| Długość pobytu   | Liczba  |
| ---------------- | ------ |
| Pobyt: 1 noc   | 193645 |
| Pobyt: 2 noce | 133937 |
| Pobyt: 3 noce  | 95821  |
| Pobyt: 4 noce | 47817  |
| Pobyt: 5 nocy  | 20845  |
| Pobyt: 6 nocy | 9776   |
| Pobyt: 7 nocy  | 7399   |
| Pobyt: 8 nocy | 2502   |
| Pobyt: 9 nocy  | 1293   |
| ...              | ...    |

Istnieje ogromna różnorodność pokoi, apartamentów typu suite, studiów, apartamentów i tak dalej. Wszystkie oznaczają mniej więcej to samo i nie są dla nas istotne, więc pomiń je przy analizie.

| Rodzaj pokoju                  | Liczba |
| ----------------------------- | ----- |
| Pokój dwuosobowy                   | 35207 |
| Standardowy pokój dwuosobowy         | 32248 |
| Pokój dwuosobowy typu superior          | 31393 |
| Pokój dwuosobowy typu deluxe           | 24823 |
| Pokój dwuosobowy z łóżkiem podwójnym lub dwoma pojedynczymi           | 22393 |
| Standardowy pokój dwuosobowy z łóżkiem podwójnym lub dwoma pojedynczymi | 17483 |
| Klasyczny pokój dwuosobowy           | 16989 |
| Pokój dwuosobowy typu superior z łóżkiem podwójnym lub dwoma pojedynczymi | 13570 |

Na koniec — i to jest świetna wiadomość (bo przetwarzanie nie zajęło wiele czasu), otrzymasz następujące *przydatne* tagi:

| Tag                                           | Liczba  |
| --------------------------------------------- | ------ |
| Podróż wypoczynkowa                                  | 417778 |
| Para                                        | 252294 |
| Podróżujący samotnie                                | 108545 |
| Podróż służbowa                                 | 82939  |
| Grupa (łącznie z tagiem „Podróżujący ze znajomymi”) | 67535  |
| Rodzina z małymi dziećmi                    | 61015  |
| Rodzina ze starszymi dziećmi                   | 26349  |
| Podróż ze zwierzęciem                                   | 1405   |

Można argumentować, że `Travellers with friends` oznacza to samo co `Group` mniej więcej, i słusznie połączyć oba tagi, jak powyżej. Kod identyfikujący właściwe tagi znajduje się w [notatniku Tags](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb).

Ostatnim krokiem jest utworzenie nowych kolumn dla każdego z tych tagów. Następnie dla każdego wiersza z opinią, jeśli kolumna `Tag` zawiera jeden z tagów odpowiadających nowym kolumnom, wpisz 1, a jeśli nie — 0. W efekcie otrzymasz liczbę autorów opinii, którzy wybrali ten hotel (łącznie) na przykład w podróży służbowej lub wypoczynkowej albo podczas wyjazdu ze zwierzęciem. To przydatne informacje przy polecaniu hotelu.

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

### Zapisz plik

Na koniec zapisz zbiór danych w obecnej postaci pod nową nazwą.

```python
df = df.drop(["Review_Total_Negative_Word_Counts", "Review_Total_Positive_Word_Counts", "days_since_review", "Total_Number_of_Reviews_Reviewer_Has_Given"], axis = 1)

# Saving new data file with calculated columns
print("Saving results to Hotel_Reviews_Filtered.csv")
df.to_csv(r'../data/Hotel_Reviews_Filtered.csv', index = False)
```

## Operacje analizy nastrojów

W tej ostatniej sekcji zastosujesz analizę nastrojów do kolumn z opiniami i zapiszesz wyniki w zbiorze danych.

## Ćwiczenie: wczytywanie i zapisywanie przefiltrowanych danych

Zwróć uwagę, że teraz wczytujesz przefiltrowany zbiór danych zapisany w poprzedniej sekcji, **a nie** oryginalny zbiór danych.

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

### Usuwanie słów pomijanych

Przeprowadzenie analizy nastrojów na kolumnach z opiniami negatywnymi i pozytywnymi może zająć dużo czasu. Test przeprowadzony na wydajnym laptopie testowym z szybkim procesorem trwał od 12 do 14 minut, w zależności od użytej biblioteki do analizy nastrojów. To (stosunkowo) długo, dlatego warto sprawdzić, czy można przyspieszyć ten proces. 

Pierwszym krokiem jest usunięcie słów pomijanych, czyli często występujących angielskich słów, które nie zmieniają nastroju wyrażanego w zdaniu. Ich usunięcie powinno przyspieszyć analizę nastrojów, nie obniżając jej dokładności (ponieważ słowa pomijane nie wpływają na nastrój, ale spowalniają analizę). 

Najdłuższa opinia negatywna miała 395 słów, ale po usunięciu słów pomijanych ma ich 195.

Usuwanie słów pomijanych jest również szybkie: usunięcie ich z 2 kolumn z opiniami obejmującymi 515 000 wierszy zajęło na urządzeniu testowym 3,3 sekundy. W zależności od szybkości procesora, ilości pamięci RAM, obecności dysku SSD i innych czynników może to zająć nieco mniej lub więcej czasu. Operacja jest na tyle krótka, że warto ją wykonać, jeśli skróci czas analizy nastrojów.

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

### Przeprowadzanie analizy nastrojów

Teraz należy obliczyć wyniki analizy nastrojów dla obu kolumn z opiniami — negatywnymi i pozytywnymi — i zapisać je w 2 nowych kolumnach. Wynik analizy nastrojów można porównać z oceną wystawioną przez autora tej samej opinii. Na przykład, jeśli analiza przypisze opinii negatywnej nastrój o wartości 1, czyli (skrajnie pozytywny nastrój) a pozytywnej opinii nastrój o wartości 1, ale autor przyznał hotelowi najniższą możliwą ocenę, to albo tekst opinii nie odpowiada ocenie, albo narzędzie do analizy nastrojów nie rozpoznało nastroju poprawnie. Niektóre wyniki analizy nastrojów będą całkowicie błędne i często da się to wyjaśnić — na przykład opinia może być skrajnie sarkastyczna: „Oczywiście, że UWIELBIAŁEM spać w pokoju bez ogrzewania”, a narzędzie uzna ją za pozytywną, mimo że człowiek od razu rozpoznałby sarkazm. 

NLTK udostępnia różne narzędzia do analizy nastrojów, z którymi można eksperymentować. Można je podmieniać i sprawdzać, czy wyniki są mniej lub bardziej dokładne. W tym przykładzie wykorzystano analizę nastrojów VADER.

> Hutto, C.J. i Gilbert, E.E. (2014). VADER: oszczędny model oparty na regułach do analizy sentymentu tekstów z mediów społecznościowych. Ósma Międzynarodowa Konferencja na temat blogów i mediów społecznościowych (ICWSM-14). Ann Arbor, MI, czerwiec 2014.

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

Gdy później w programie będziesz gotowy obliczyć sentyment, możesz zastosować tę metodę do każdej recenzji w następujący sposób:

```python
# Add a negative sentiment and positive sentiment column
print("Calculating sentiment columns for both positive and negative reviews")
start = time.time()
df["Negative_Sentiment"] = df.Negative_Review.apply(calc_sentiment)
df["Positive_Sentiment"] = df.Positive_Review.apply(calc_sentiment)
end = time.time()
print("Calculating sentiment took " + str(round(end - start, 2)) + " seconds")
```

Na moim komputerze trwa to około 120 sekund, ale czas będzie się różnić w zależności od komputera. Jeśli chcesz wyświetlić wyniki i sprawdzić, czy sentyment odpowiada recenzji:

```python
df = df.sort_values(by=["Negative_Sentiment"], ascending=True)
print(df[["Negative_Review", "Negative_Sentiment"]])
df = df.sort_values(by=["Positive_Sentiment"], ascending=True)
print(df[["Positive_Review", "Positive_Sentiment"]])
```

Ostatnią rzeczą, którą należy zrobić z plikiem przed użyciem go w wyzwaniu, jest zapisanie go! Warto też rozważyć zmianę kolejności wszystkich nowych kolumn, aby łatwiej się na nich pracowało (dla człowieka to zmiana kosmetyczna).

```python
# Reorder the columns (This is cosmetic, but to make it easier to explore the data later)
df = df.reindex(["Hotel_Name", "Hotel_Address", "Total_Number_of_Reviews", "Average_Score", "Reviewer_Score", "Negative_Sentiment", "Positive_Sentiment", "Reviewer_Nationality", "Leisure_trip", "Couple", "Solo_traveler", "Business_trip", "Group", "Family_with_young_children", "Family_with_older_children", "With_a_pet", "Negative_Review", "Positive_Review"], axis=1)

print("Saving results to Hotel_Reviews_NLP.csv")
df.to_csv(r"../data/Hotel_Reviews_NLP.csv", index = False)
```

Uruchom cały kod z [notatnika analitycznego](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) (po uruchomieniu [notatnika filtrowania](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) aby wygenerować plik Hotel_Reviews_Filtered.csv).

Podsumowując, kolejne kroki to:

1. Plik oryginalnego zbioru danych **Hotel_Reviews.csv** został omówiony w poprzedniej lekcji za pomocą [notatnika eksploracyjnego](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb)
2. Hotel_Reviewsplik .csv jest filtrowany za pomocą [notatnika filtrowania](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb) w wyniku czego powstaje plik **Hotel_Reviews_Filtered.csv**
3. Hotel_Reviews_Filteredplik .csv jest przetwarzany przez [notatnik do analizy sentymentu](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb) w wyniku czego powstaje plik **Hotel_Reviews_NLP.csv**
4. Użyj pliku Hotel_Reviews_NLP.csv w poniższym wyzwaniu NLP

### Podsumowanie

Na początku dysponowałeś zbiorem danych zawierającym kolumny i dane, ale nie wszystkie z nich można było zweryfikować lub wykorzystać. Zbadałeś dane, odfiltrowałeś to, czego nie potrzebujesz, przekształciłeś tagi w coś użytecznego, obliczyłeś własne średnie, dodałeś kolumny dotyczące sentymentu i, miejmy nadzieję, dowiedziałeś się czegoś ciekawego o przetwarzaniu tekstu naturalnego.

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/40)

## Wyzwanie

Skoro Twój zbiór danych został już przeanalizowany pod kątem sentymentu, sprawdź, czy możesz wykorzystać strategie poznane w tym programie nauczania (może klasteryzację?) aby określić wzorce dotyczące sentymentu. 

## Przegląd i samodzielna nauka

Ukończ [ten moduł Learn](https://docs.microsoft.com/en-us/learn/modules/classify-user-feedback-with-the-text-analytics-api/?WT.mc_id=academic-77952-leestott) aby dowiedzieć się więcej i użyć różnych narzędzi do badania sentymentu w tekstach.
## Zadanie 

[Wypróbuj inny zbiór danych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->