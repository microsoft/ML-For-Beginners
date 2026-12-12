# Analiza sentymentu na podstawie opinii o hotelach — przetwarzanie danych

W tej sekcji wykorzystasz techniki z poprzednich lekcji do eksploracyjnej analizy dużego zbioru danych. Gdy dobrze poznasz przydatność poszczególnych kolumn, dowiesz się: 

- jak usunąć niepotrzebne kolumny
- jak obliczyć nowe dane na podstawie istniejących kolumn
- jak zapisać wynikowy zbiór danych do wykorzystania w końcowym wyzwaniu

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Wprowadzenie

Do tej pory dowiedziałeś się, że dane tekstowe znacznie różnią się od danych numerycznych. Tekst napisany lub wypowiedziany przez człowieka można analizować w poszukiwaniu wzorców i częstotliwości, sentymentu oraz znaczenia. W tej lekcji poznasz rzeczywisty zbiór danych i prawdziwe wyzwanie: **[515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** i obejmuje [licencję CC0: domena publiczna](https://creativecommons.org/publicdomain/zero/1.0/). Dane zostały pobrane z publicznych źródeł serwisu Booking.com. Twórcą zbioru danych jest Jiashen Liu.

### Przygotowanie

Potrzebne będą:

* możliwość uruchamiania notatników .ipynb w Pythonie 3
* pandas
* NLTK, [który należy zainstalować lokalnie](https://www.nltk.org/install.html)
* zbiór danych dostępny w serwisie Kaggle [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozpakowaniu zajmuje około 230 MB. Pobierz go do katalogu głównego `/data` powiązanego z tymi lekcjami NLP.

## Eksploracyjna analiza danych

W tym wyzwaniu zakładamy, że tworzysz bota polecającego hotele, który korzysta z analizy sentymentu i ocen gości. Używany zbiór danych zawiera opinie o 1493 różnych hotelach w 6 miastach. 

Korzystając z Pythona, zbioru opinii o hotelach i analizy sentymentu w NLTK, możesz ustalić:

* Jakie słowa i wyrażenia są najczęściej używane w opiniach?
* Czy oficjalne *tagi* opisujące hotel korelują z ocenami w opiniach (np. czy więcej negatywnych opinii o danym hotelu pochodzi od  *rodzin z małymi dziećmi* niż od *osób podróżujących samotnie*, co mogłoby wskazywać, że hotel lepiej nadaje się dla *osób podróżujących samotnie*?)
* Czy oceny sentymentu z NLTK „zgadzają się” z ocenami liczbowymi wystawionymi przez recenzentów hoteli?

#### Zbiór danych

Przyjrzyjmy się pobranemu zbiorowi danych zapisanemu lokalnie. Otwórz plik w edytorze, takim jak VS Code, lub nawet w programie Excel.

Nagłówki kolumn w zbiorze danych są następujące:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tags, days_since_review, lat, lng*

Poniżej pogrupowano je w sposób, który może ułatwić ich analizę: 
##### Kolumny dotyczące hoteli

* `Hotel_Name`, `Hotel_Address`, `lat` (szerokość geograficzna), `lng` (długość geograficzna)
  * Korzystając z *lat* i *lng* można utworzyć w Pythonie mapę pokazującą lokalizacje hoteli (być może z oznaczeniem kolorami opinii negatywnych i pozytywnych)
  * Hotel_Address nie wydaje się nam szczególnie przydatna, więc prawdopodobnie zastąpimy ją nazwą kraju, aby ułatwić sortowanie i wyszukiwanie

**Kolumny z metadanymi opinii o hotelach**

* `Average_Score`
  * Według twórcy zbioru danych ta kolumna zawiera *średnią ocenę hotelu obliczoną na podstawie najnowszego komentarza z ostatniego roku*. To dość nietypowy sposób obliczania oceny, ale takie dane zostały pobrane, więc na razie możemy przyjąć je za dobrą monetę. 
  
  ✅ Czy na podstawie pozostałych kolumn w tych danych potrafisz wymyślić inny sposób obliczenia średniej oceny?

* `Total_Number_of_Reviews`
  * Łączna liczba opinii otrzymanych przez hotel — nie jest jasne, (dopóki nie napiszemy kodu,) czy chodzi o opinie zawarte w tym zbiorze danych.
* `Additional_Number_of_Scoring`
  * Oznacza to, że wystawiono ocenę, ale recenzent nie napisał pozytywnej ani negatywnej opinii

**Kolumny dotyczące opinii**

- `Reviewer_Score`
  - To wartość liczbowa z maksymalnie jednym miejscem po przecinku, mieszcząca się w zakresie od 2,5 do 10
  - Nie wyjaśniono, dlaczego najniższa możliwa ocena wynosi 2,5
- `Negative_Review`
  - Jeśli recenzent nic nie napisał, w tym polu będzie widniał tekst "**No Negative**"
  - Zwróć uwagę, że recenzent może napisać pozytywną opinię w kolumnie dotyczącej opinii negatywnej (np. „nie ma niczego złego w tym hotelu”)
- `Review_Total_Negative_Word_Counts`
  - Większa liczba słów o negatywnym wydźwięku oznacza niższą ocenę (bez sprawdzania sentymentu)
- `Positive_Review`
  - Jeśli recenzent nic nie napisał, w tym polu będzie widniał tekst "**No Positive**"
  - Zwróć uwagę, że recenzent może napisać negatywną opinię w kolumnie dotyczącej opinii pozytywnej (np. „nie ma tu absolutnie niczego dobrego”)
- `Review_Total_Positive_Word_Counts`
  - Większa liczba słów o pozytywnym wydźwięku oznacza wyższą ocenę (bez sprawdzania sentymentu)
- `Review_Date` oraz `days_since_review`
  - Do opinii można zastosować miarę jej aktualności lub nieaktualności (starsze opinie mogą być mniej miarodajne niż nowsze, ponieważ zmieniło się kierownictwo hotelu, przeprowadzono remont lub dodano basen itp.)
- `Tags`
  - To krótkie określenia, które recenzent może wybrać, aby opisać rodzaj gościa (np. osobę podróżującą samotnie lub rodzinę), rodzaj zajmowanego pokoju, długość pobytu i sposób przesłania opinii. 
  - Niestety korzystanie z tych tagów nastręcza problemów. Sprawdź poniższą sekcję, w której omawiamy ich przydatność

**Kolumny dotyczące recenzentów**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Może to być czynnik uwzględniany w modelu rekomendacji — na przykład gdyby udało się ustalić, że bardziej aktywni recenzenci, którzy napisali setki opinii, częściej wystawiają oceny negatywne niż pozytywne. Nie można jednak zidentyfikować autora konkretnej opinii za pomocą unikatowego kodu, a zatem powiązać go z zestawem opinii. Jest 30 recenzentów, którzy napisali co najmniej 100 opinii, ale trudno stwierdzić, w jaki sposób może to pomóc modelowi rekomendacji.
- `Reviewer_Nationality`
  - Niektórzy mogą sądzić, że osoby o pewnych narodowościach częściej wystawiają pozytywne lub negatywne opinie ze względu na cechy narodowe. Zachowaj ostrożność, uwzględniając takie anegdotyczne przekonania w swoich modelach. Są to narodowe, (a czasami rasowe,) stereotypy, a każdy recenzent jest osobą, która napisała opinię na podstawie własnych doświadczeń. Na jej ocenę mogło wpłynąć wiele czynników, takich jak wcześniejsze pobyty w hotelach, długość przebytej drogi czy indywidualny temperament. Trudno uzasadnić przypisywanie oceny opinii narodowości recenzenta.

##### Przykłady

| Średnia ocena | Łączna liczba opinii | Ocena recenzenta | Negatywna <br />opinia                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozytywna opinia                 | Tagi                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | To obecnie nie hotel, lecz plac budowy. Od wczesnego rana i przez cały dzień, gdy odpoczywałem po długiej podróży i pracowałem w pokoju, byłem narażony na niedopuszczalny hałas budowlany. Ludzie pracowali cały dzień, używając np. młotów pneumatycznych w sąsiednich pokojach. Poprosiłem o zmianę pokoju, ale nie było dostępnego cichego pokoju. Na domiar złego pobrano ode mnie za wysoką opłatę. Wymeldowałem się wieczorem, ponieważ musiałem wyjechać bardzo wcześnie na lot, i otrzymałem prawidłowy rachunek. Dzień później hotel bez mojej zgody pobrał kolejną opłatę przekraczającą cenę rezerwacji. To okropne miejsce. Nie karz się, rezerwując tu pobyt. | Nic. Okropne miejsce. Trzymajcie się z daleka. | Podróż służbowa                                Para, standardowy pokój dwuosobowy                                Pobyt: 2 noce |

Jak widać, ten gość nie miał udanego pobytu w hotelu. Hotel ma dobrą średnią ocenę 7,8 i 1945 opinii, ale ten recenzent wystawił mu ocenę 2,5 i napisał 115 słów o tym, jak nieudany był jego pobyt. Gdyby nie napisał nic w kolumnie Positive_Review Pozytywna opinia

##### Tagi

Jak wspomniano powyżej, na pierwszy rzut oka pomysł wykorzystania `Tags` do kategoryzowania danych wydaje się sensowny. Niestety tagi nie są ustandaryzowane, co oznacza, że w jednym hotelu dostępne opcje mogą obejmować *pokój jednoosobowy*, *pokój z dwoma łóżkami*, i *pokój dwuosobowy*, a w kolejnym hotelu mogą to być *pokój jednoosobowy typu deluxe*, *klasyczny pokój z łóżkiem typu queen*, i *pokój typu executive z łóżkiem king*. Mogą one oznaczać to samo, ale wariantów jest tak wiele, że pozostają dwie możliwości:

1. Próba sprowadzenia wszystkich określeń do jednego standardu, co jest bardzo trudne, ponieważ nie wiadomo, jak w każdym przypadku należałoby przeprowadzić konwersję (np. *klasyczny pokój jednoosobowy* odpowiada *pokojowi jednoosobowemu* ale *pokój typu superior z widokiem na ogród na dziedzińcu lub miasto* znacznie trudniej jest przyporządkować)

1. Możemy zastosować podejście NLP i zmierzyć częstotliwość występowania określonych terminów, takich jak *osoba podróżująca samotnie*, *podróżujący służbowo*, lub *rodzina z małymi dziećmi* w odniesieniu do każdego hotelu, a następnie uwzględnić je w rekomendacji  

Tagi zwykle (choć nie zawsze) znajdują się w jednym polu zawierającym listę od 5 do 6 wartości oddzielonych przecinkami, odpowiadających kategoriom *Rodzaj podróży*, *Rodzaj gości*, *Rodzaj pokoju*, *Liczba nocy*, i *Rodzaj urządzenia, z którego przesłano opinię*. Ponieważ jednak niektórzy recenzenci nie wypełniają każdego pola, (mogą pozostawić jedno z nich puste), wartości nie zawsze występują w tej samej kolejności.

Weźmy na przykład *Rodzaj grupy*. W tym polu występuje 1025 unikatowych wartości w kolumnie `Tags` , a niestety tylko niektóre z nich dotyczą grupy (niektóre odnoszą się np. do rodzaju pokoju). Jeśli odfiltrujesz tylko wartości zawierające słowo „rodzina”, wyniki obejmą wiele *pokój rodzinny* wartości odnoszących się do rodzaju pokoju. Jeśli uwzględnisz wyrażenie *z*, czyli policzysz wartości *rodzina z* wyniki będą lepsze: ponad 80 000 z 515 000 wyników będzie zawierać wyrażenie „rodzina z małymi dziećmi” lub „rodzina ze starszymi dziećmi”.

Oznacza to, że kolumna z tagami nie jest całkowicie bezużyteczna, ale trzeba włożyć trochę pracy, aby można było z niej skorzystać.

##### Średnia ocena hotelu

W zbiorze danych występuje kilka osobliwości lub rozbieżności, których nie potrafię wyjaśnić. Pokazuję je tutaj, aby mieć je na uwadze podczas tworzenia modeli. Jeśli uda Ci się je wyjaśnić, daj nam znać w sekcji dyskusji!

Zbiór danych zawiera następujące kolumny dotyczące średniej oceny i liczby opinii: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel z największą liczbą opinii w tym zbiorze danych to *Britannia International Hotel Canary Wharf* z 4789 opiniami na 515 000. Jeśli jednak przyjrzymy się wartości `Total_Number_of_Reviews` , wynosi ona dla tego hotelu 9086. Można przypuszczać, że istnieje znacznie więcej ocen bez opinii, więc być może powinniśmy dodać wartość z kolumny `Additional_Number_of_Scoring` . Wynosi ona 2682, a po dodaniu jej do 4789 otrzymujemy 7471, czyli wciąż o 1615 mniej niż `Total_Number_of_Reviews`. 

Jeśli weźmiemy pod uwagę `Average_Score` kolumny, można przypuszczać, że chodzi o średnią ocen z opinii w zbiorze danych, ale opis w serwisie Kaggle brzmi: "*Średnia ocena hotelu obliczona na podstawie najnowszego komentarza z ostatniego roku*". To niezbyt przydatne, ale możemy obliczyć własną średnią na podstawie ocen opinii w zbiorze danych. W przypadku tego samego hotelu średnia ocena hotelu wynosi 7,1, natomiast obliczona ocena (średnia ocena recenzenta *w* zbiorze danych) wynosi 6,8. To wartość zbliżona, ale nie taka sama. Możemy jedynie przypuszczać, że oceny podane w `Additional_Number_of_Scoring` opiniach podniosły średnią do 7,1. Niestety, nie mając możliwości sprawdzenia ani udowodnienia tego przypuszczenia, trudno korzystać z tych danych lub im ufać: `Average_Score`, `Additional_Number_of_Scoring` i `Total_Number_of_Reviews` gdy są oparte na danych, których nie mamy, lub się do nich odnoszą.

Sprawę dodatkowo komplikuje fakt, że hotel z drugą największą liczbą opinii ma obliczoną średnią ocenę 8,12, a wartość w zbiorze danych `Average_Score` wynosi 8,1. Czy zgodność tych ocen jest przypadkowa, czy może rozbieżność dotyczy pierwszego hotelu? 

Zakładając, że te hotele mogą być wartościami odstającymi, a większość wartości może być zgodna (choć z jakiegoś powodu niektóre nie są) w następnym kroku napiszemy krótki program, który przeanalizuje wartości w zbiorze danych i ustali, jak należy ich używać (lub z nich nie korzystać) .

> 🚨 Uwaga
>
> Podczas pracy z tym zbiorem danych napiszesz kod, który oblicza coś na podstawie tekstu, bez konieczności samodzielnego czytania ani analizowania go. Na tym polega istota NLP: interpretowanie znaczenia lub sentymentu bez udziału człowieka. Możliwe jednak, że przeczytasz niektóre negatywne recenzje. Zachęcam, żeby tego nie robić, bo nie ma takiej potrzeby. Niektóre z nich są niedorzeczne albo dotyczą nieistotnych negatywnych opinii o hotelach, na przykład: „Pogoda nie dopisała” — na co hotel, ani zresztą nikt inny, nie ma wpływu. Niektóre recenzje mają jednak również mroczną stronę. Zdarza się, że negatywne opinie są rasistowskie, seksistowskie lub dyskryminują osoby ze względu na wiek. To przykre, ale należy się tego spodziewać w zbiorze danych pobranym z publicznej witryny internetowej. Niektórzy recenzenci piszą rzeczy, które mogą się wydać niesmaczne, krępujące lub przykre. Lepiej pozwolić kodowi ocenić sentyment, niż czytać te opinie i się denerwować. Warto jednak pamiętać, że takie rzeczy pisze mniejszość recenzentów, choć oczywiście się zdarzają. 

## Ćwiczenie — eksploracja danych
### Wczytaj dane

Wystarczy już oglądania danych — teraz napiszesz kod i uzyskasz odpowiedzi! W tej sekcji użyjemy biblioteki pandas. Twoim pierwszym zadaniem jest upewnienie się, że potrafisz wczytać dane CSV. Biblioteka pandas ma szybki mechanizm wczytywania plików CSV, a wynik jest umieszczany w ramce danych, tak jak w poprzednich lekcjach. Wczytywany przez nas plik CSV zawiera ponad pół miliona wierszy, ale tylko 17 kolumn. Pandas udostępnia wiele zaawansowanych sposobów pracy z ramką danych, w tym możliwość wykonywania operacji na każdym wierszu. 

Od tego miejsca w lekcji znajdziesz fragmenty kodu, wyjaśnienia dotyczące kodu oraz omówienie znaczenia uzyskanych wyników. Użyj dołączonego pliku _notebook.ipynb_ do napisania kodu.

Zacznijmy od wczytania pliku z danymi, którego będziesz używać:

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

Teraz, gdy dane są już wczytane, możemy wykonywać na nich różne operacje. Zachowaj ten kod na początku programu na potrzeby kolejnej części.

## Eksploracja danych

W tym przypadku dane są już *czyste*, co oznacza, że są gotowe do pracy i nie zawierają znaków w innych językach, które mogłyby sprawiać problemy algorytmom oczekującym wyłącznie znaków angielskich. 

✅ Być może będziesz pracować z danymi, które przed zastosowaniem technik NLP wymagają wstępnego przetworzenia i sformatowania, ale tym razem tak nie jest. Jak poradzisz sobie ze znakami spoza alfabetu angielskiego, jeśli zajdzie taka potrzeba?

Poświęć chwilę, aby upewnić się, że po wczytaniu danych potrafisz eksplorować je za pomocą kodu. Łatwo skupić się na kolumnach `Negative_Review` oraz `Positive_Review` . Zawierają one tekst naturalny, który będą przetwarzać Twoje algorytmy NLP. Ale chwileczkę! Zanim przejdziesz do NLP i analizy sentymentu, wykonaj poniższy kod, aby sprawdzić, czy wartości podane w zbiorze danych są zgodne z wartościami obliczonymi za pomocą pandas.

## Operacje na ramkach danych

Pierwsze zadanie w tej lekcji polega na sprawdzeniu, czy poniższe stwierdzenia są prawdziwe. Napisz kod, który zbada ramkę danych (bez jej zmieniania).

> Podobnie jak w przypadku wielu zadań programistycznych, można to zrobić na kilka sposobów. Dobrze jest jednak wybrać najprostszy, zwłaszcza jeśli dzięki temu łatwiej będzie zrozumieć kod, gdy wrócisz do niego w przyszłości. Ramki danych mają rozbudowane API, które często udostępnia wydajny sposób na wykonanie potrzebnej operacji.

Potraktuj poniższe pytania jako zadania programistyczne i spróbuj na nie odpowiedzieć bez zaglądania do rozwiązania. 

1. Wyświetl *kształt* wczytanej ramki danych (kształt oznacza liczbę wierszy i kolumn)
2. Oblicz liczebność poszczególnych narodowości recenzentów:
   1. Ile różnych wartości występuje w kolumnie `Reviewer_Nationality` i jakie to wartości?
   2. Jaka narodowość recenzentów występuje w zbiorze danych najczęściej (wyświetl kraj i liczbę recenzji)?
   3. Jakie są kolejne 10 najczęściej występujących narodowości i jaka jest liczebność każdej z nich?
3. Który hotel był najczęściej oceniany przez recenzentów należących do każdej z 10 najliczniej reprezentowanych narodowości?
4. Ile recenzji przypada na każdy hotel (liczebność recenzji hotelu) w zbiorze danych?
5. Chociaż w zbiorze danych znajduje się kolumna `Average_Score` dla każdego hotelu, możesz również obliczyć średnią ocenę (obliczając średnią ze wszystkich ocen recenzentów w zbiorze danych dla każdego hotelu). Dodaj do ramki danych nową kolumnę z nagłówkiem `Calc_Average_Score` zawierającą obliczoną średnią. 
6. Czy jakieś hotele mają taką samą (zaokrągloną do jednego miejsca po przecinku) `Average_Score` i `Calc_Average_Score`?
   1. Spróbuj napisać funkcję w Pythonie, która przyjmuje obiekt Series (wiersz) jako argument i porównuje wartości, wyświetlając komunikat, gdy nie są równe. Następnie użyj metody `.apply()` do przetworzenia każdego wiersza za pomocą tej funkcji.
7. Oblicz i wyświetl liczbę wierszy, w których kolumna `Negative_Review` ma wartość „No Negative” 
8. Oblicz i wyświetl liczbę wierszy, w których kolumna `Positive_Review` ma wartość „No Positive”
9. Oblicz i wyświetl liczbę wierszy, w których kolumna `Positive_Review` ma wartość „No Positive” **oraz** `Negative_Review` ma wartość „No Negative”
### Rozwiązania w kodzie

1. Wyświetl *kształt* wczytanej ramki danych (kształt oznacza liczbę wierszy i kolumn)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Oblicz liczebność poszczególnych narodowości recenzentów:

   1. Ile różnych wartości występuje w kolumnie `Reviewer_Nationality` i jakie to wartości?
   2. Jaka narodowość recenzentów występuje w zbiorze danych najczęściej (wyświetl kraj i liczbę recenzji)?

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

   3. Jakie są kolejne 10 najczęściej występujących narodowości i jaka jest liczebność każdej z nich?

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

3. Który hotel był najczęściej oceniany przez recenzentów należących do każdej z 10 najliczniej reprezentowanych narodowości?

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

4. Ile recenzji przypada na każdy hotel (liczebność recenzji hotelu) w zbiorze danych?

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
   
   Możesz zauważyć, że liczba *zliczona w zbiorze danych* nie zgadza się z wartością `Total_Number_of_Reviews`. Nie wiadomo, czy wartość ta oznaczała całkowitą liczbę recenzji hotelu, z których nie wszystkie zostały pobrane, czy wynikała z innego sposobu obliczeń. `Total_Number_of_Reviews` z tego powodu nie jest używana w modelu.

5. Chociaż w zbiorze danych znajduje się kolumna `Average_Score` dla każdego hotelu, możesz również obliczyć średnią ocenę (obliczając średnią ze wszystkich ocen recenzentów w zbiorze danych dla każdego hotelu). Dodaj do ramki danych nową kolumnę z nagłówkiem `Calc_Average_Score` zawierającą obliczoną średnią. Wyświetl kolumny `Hotel_Name`, `Average_Score`oraz `Calc_Average_Score`.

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

   Możesz się też zastanawiać nad wartością `Average_Score` i nad tym, dlaczego czasami różni się ona od obliczonej średniej oceny. Nie wiemy, dlaczego niektóre wartości są zgodne, a inne się różnią, dlatego w tym przypadku najbezpieczniej będzie samodzielnie obliczyć średnią na podstawie dostępnych ocen recenzji. Różnice są zwykle bardzo niewielkie. Poniżej znajdują się hotele, dla których odchylenie między średnią ze zbioru danych a obliczoną średnią jest największe:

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

   Tylko jeden hotel ma różnicę ocen większą niż 1, więc prawdopodobnie możemy zignorować te rozbieżności i użyć obliczonej średniej oceny.

6. Oblicz i wyświetl liczbę wierszy, w których kolumna `Negative_Review` ma wartość „No Negative” 

7. Oblicz i wyświetl liczbę wierszy, w których kolumna `Positive_Review` ma wartość „No Positive”

8. Oblicz i wyświetl liczbę wierszy, w których kolumna `Positive_Review` ma wartość „No Positive” **oraz** `Negative_Review` ma wartość „No Negative”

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

## Inny sposób

Inny sposób: policz elementy bez użycia lambd i użyj sum do zliczenia wierszy:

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

   Być może zauważyłeś, że 127 wierszy zawiera zarówno wartości „No Negative”, jak i „No Positive” w kolumnach `Negative_Review` oraz `Positive_Review` odpowiednio. Oznacza to, że recenzent przyznał hotelowi ocenę liczbową, ale nie napisał ani pozytywnej, ani negatywnej recenzji. Na szczęście takich wierszy jest niewiele (127 z 515738, czyli 0,02%), więc prawdopodobnie nie wpłyną znacząco na nasz model ani wyniki. Możesz się jednak nie spodziewać, że zbiór recenzji będzie zawierał wiersze bez recenzji, dlatego warto eksplorować dane i wyszukiwać takie przypadki.

Po zapoznaniu się ze zbiorem danych w następnej lekcji przefiltrujesz dane i dodasz analizę sentymentu.

---
## 🚀Wyzwanie

Ta lekcja pokazuje, podobnie jak poprzednie, jak niezwykle ważne jest zrozumienie danych i ich specyfiki przed rozpoczęciem operacji. Szczególnej uwagi wymagają dane tekstowe. Przejrzyj różne zbiory danych zawierające dużo tekstu i sprawdź, czy potrafisz znaleźć elementy, które mogą wprowadzać uprzedzenia lub zniekształcać sentyment w modelu. 

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Powtórka i samodzielna nauka

Przejdź [tę ścieżkę nauki NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) aby poznać narzędzia, które warto wypróbować podczas tworzenia modeli przetwarzających mowę i duże ilości tekstu.

## Zadanie 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->