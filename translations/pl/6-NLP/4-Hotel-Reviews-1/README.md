# Analiza sentymentu na podstawie opinii o hotelach — przetwarzanie danych

W tej sekcji wykorzystasz techniki poznane na poprzednich lekcjach do przeprowadzenia eksploracyjnej analizy dużego zbioru danych. Gdy dobrze poznasz przydatność poszczególnych kolumn, dowiesz się: 

- jak usunąć niepotrzebne kolumny
- jak obliczyć nowe dane na podstawie istniejących kolumn
- jak zapisać wynikowy zbiór danych, aby wykorzystać go w końcowym wyzwaniu

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/37)

### Wprowadzenie

Do tej pory poznano różnice między danymi tekstowymi a danymi liczbowymi. Tekst napisany lub wypowiedziany przez człowieka można analizować pod kątem wzorców i częstotliwości, sentymentu oraz znaczenia. W tej lekcji przyjrzysz się rzeczywistemu zbiorowi danych i zmierzysz się z prawdziwym wyzwaniem: **[515 tys. opinii o hotelach w Europie](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe)** na licencji [CC0: domena publiczna](https://creativecommons.org/publicdomain/zero/1.0/). Dane zebrano z publicznych źródeł serwisu Booking.com. Twórcą zbioru danych jest Jiashen Liu.

### Przygotowanie

Potrzebne będą:

* możliwość uruchamiania notesów .ipynb w Pythonie 3
* pandas
* NLTK, [który należy zainstalować lokalnie](https://www.nltk.org/install.html)
* zbiór danych dostępny w serwisie Kaggle [515 tys. opinii o hotelach w Europie](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe). Po rozpakowaniu zajmuje około 230 MB. Pobierz go do folderu głównego `/data` związanego z tymi lekcjami NLP.

## Eksploracyjna analiza danych

W tym wyzwaniu zakładamy, że tworzysz bota rekomendującego hotele na podstawie analizy sentymentu i ocen gości. Wykorzystany zbiór danych obejmuje opinie o 1493 różnych hotelach w 6 miastach. 

Korzystając z Pythona, zbioru opinii o hotelach i analizy sentymentu z NLTK, możesz sprawdzić:

* Jakie słowa i wyrażenia pojawiają się w opiniach najczęściej?
* Czy oficjalne *tagi* opisujące hotel są skorelowane z ocenami opinii (np. czy więcej negatywnych opinii o danym hotelu wystawiają  *rodziny z małymi dziećmi* niż *osoby podróżujące samotnie*, co może wskazywać, że hotel jest lepszy dla *osób podróżujących samotnie*?)
* Czy oceny sentymentu z NLTK „zgadzają się” z liczbową oceną wystawioną przez recenzenta hotelu?

#### Zbiór danych

Przyjrzyjmy się pobranemu i zapisanemu lokalnie zbiorowi danych. Otwórz plik w edytorze, takim jak VS Code, albo nawet w programie Excel.

Nagłówki w zbiorze danych są następujące:

*Hotel_Address, Additional_Number_of_Scoring, Review_Date, Average_Score, Hotel_Name, Reviewer_Nationality, Negative_Review, Review_Total_Negative_Word_Counts, Total_Number_of_Reviews, Positive_Review, Review_Total_Positive_Word_Counts, Total_Number_of_Reviews_Reviewer_Has_Given, Reviewer_Score, Tagi, days_since_review, szer., dł.*

Poniżej pogrupowano je w sposób, który może ułatwić ich analizę: 
##### Kolumny dotyczące hoteli

* `Hotel_Name`, `Hotel_Address`, `lat` (szerokość geograficzna), `lng` (długość geograficzna)
  * Korzystając z *szer.* i *dł.* można utworzyć w Pythonie mapę z lokalizacjami hoteli (i ewentualnie oznaczyć kolorem opinie negatywne i pozytywne)
  * Hotel_Address nie wydaje się nam szczególnie przydatna, więc prawdopodobnie zastąpimy ją nazwą kraju, co ułatwi sortowanie i wyszukiwanie

**Kolumny z metadanymi opinii o hotelu**

* `Average_Score`
  * Według twórcy zbioru danych ta kolumna zawiera *średnią ocenę hotelu, obliczoną na podstawie najnowszego komentarza z ostatniego roku*. To dość nietypowy sposób obliczania oceny, ale są to dane zebrane ze strony, więc na razie możemy przyjąć je za dobrą monetę. 
  
  ✅ Czy na podstawie pozostałych kolumn w tych danych potrafisz wymyślić inny sposób obliczenia średniej oceny?

* `Total_Number_of_Reviews`
  * Łączna liczba opinii otrzymanych przez ten hotel — nie jest jasne, (dopóki nie napiszemy kodu,) czy chodzi o opinie zawarte w tym zbiorze danych.
* `Additional_Number_of_Scoring`
  * Oznacza to, że wystawiono ocenę, ale recenzent nie napisał ani pozytywnej, ani negatywnej opinii

**Kolumny dotyczące opinii**

- `Reviewer_Score`
  - Jest to wartość liczbowa z maksymalnie jednym miejscem po przecinku, mieszcząca się w przedziale od 2,5 do 10
  - Nie wyjaśniono, dlaczego najniższa możliwa ocena to 2,5
- `Negative_Review`
  - Jeśli recenzent nic nie napisał, w tym polu będzie widnieć wartość "**Brak negatywnej opinii**"
  - Pamiętaj, że recenzent może napisać pozytywną opinię w kolumnie dotyczącej opinii negatywnej (np. „nie ma nic złego w tym hotelu”)
- `Review_Total_Negative_Word_Counts`
  - Większa liczba negatywnych słów oznacza niższą ocenę (bez sprawdzania sentymentu)
- `Positive_Review`
  - Jeśli recenzent nic nie napisał, w tym polu będzie widnieć wartość "**Brak pozytywnej opinii**"
  - Pamiętaj, że recenzent może napisać negatywną opinię w kolumnie dotyczącej opinii pozytywnej (np. „w tym hotelu nie ma absolutnie nic dobrego”)
- `Review_Total_Positive_Word_Counts`
  - Większa liczba pozytywnych słów oznacza wyższą ocenę (bez sprawdzania sentymentu)
- `Review_Date` oraz `days_since_review`
  - Do opinii można zastosować miarę aktualności lub nieaktualności (starsze opinie mogą być mniej trafne niż nowsze, ponieważ mogło zmienić się kierownictwo hotelu, przeprowadzono remont albo dodano basen itp.)
- `Tags`
  - Są to krótkie opisy, które recenzent może wybrać, aby określić, jakim typem gościa był (np. osobą podróżującą samotnie lub rodziną), jaki miał pokój, jak długo trwał pobyt i w jaki sposób przesłano opinię. 
  - Niestety korzystanie z tych tagów jest problematyczne. Więcej informacji o ich przydatności znajdziesz w poniższej sekcji

**Kolumny dotyczące recenzentów**

- `Total_Number_of_Reviews_Reviewer_Has_Given`
  - Może to być czynnik uwzględniany przez model rekomendacji. Można na przykład ustalić, czy bardziej aktywni recenzenci, którzy napisali setki opinii, częściej wystawiają oceny negatywne niż pozytywne. Jednak nie ma unikatowego kodu identyfikującego autora konkretnej opinii, dlatego nie można powiązać go z zestawem opinii. Jest 30 recenzentów, którzy napisali co najmniej 100 opinii, ale trudno stwierdzić, jak można to wykorzystać w modelu rekomendacji.
- `Reviewer_Nationality`
  - Niektórzy mogą sądzić, że przedstawiciele pewnych narodowości częściej wystawiają pozytywne lub negatywne opinie ze względu na cechy narodowe. Zachowaj ostrożność i nie opieraj modeli na takich anegdotycznych przekonaniach. Są to narodowe (a czasami rasowe) stereotypy, a każdy recenzent jest osobą, która napisała opinię na podstawie własnych doświadczeń. Na jej treść mogło wpłynąć wiele czynników, takich jak wcześniejsze pobyty w hotelach, długość podróży czy temperament. Trudno uzasadnić założenie, że przyczyną wystawionej oceny była narodowość recenzenta.

##### Przykłady

| Średnia ocena | Łączna liczba opinii | Ocena recenzenta | Negatywna <br />opinia                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Pozytywna opinia                 | Tagi                                                                                      |
| -------------- | ---------------------- | ---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ----------------------------------------------------------------------------------------- |
| 7.8            | 1945                   | 2.5              | Obecnie to nie hotel, lecz plac budowy. Od wczesnego rana i przez cały dzień byłem nękany nieakceptowalnym hałasem budowlanym, gdy odpoczywałem po długiej podróży i pracowałem w pokoju. Przez cały dzień pracowano, np. używając młotów pneumatycznych w sąsiednich pokojach. Poprosiłem o zmianę pokoju, ale nie było dostępnego cichego pokoju. Na domiar złego naliczono mi zawyżoną opłatę. Wymeldowałem się wieczorem, ponieważ musiałem wyjechać bardzo wcześnie na lot, i otrzymałem prawidłowy rachunek. Dzień później hotel bez mojej zgody pobrał dodatkową opłatę przekraczającą zarezerwowaną cenę. To okropne miejsce. Nie karz się, rezerwując tutaj pobyt | Nic. Okropne miejsce. Trzymaj się z dala | Podróż służbowa                                Para, standardowy pokój dwuosobowy, pobyt 2 noce |

Jak widać, ten gość nie miał udanego pobytu w tym hotelu. Hotel ma dobrą średnią ocenę 7,8 i 1945 opinii, ale ten recenzent wystawił mu 2,5 i napisał 115 słów o tym, jak negatywnie ocenił swój pobyt. Gdyby nie napisał nic w kolumnie Positive_Review opinii pozytywnej, można by sądzić, że nie było niczego pozytywnego, ale napisał aż 7 słów ostrzeżenia. Gdybyśmy liczyli same słowa zamiast ich znaczenia czy sentymentu, moglibyśmy błędnie ocenić intencje recenzenta. Dziwne, że ocena 2,5 budzi wątpliwości: jeśli pobyt w hotelu był tak zły, dlaczego przyznano mu jakiekolwiek punkty? Po dokładnym zbadaniu zbioru danych widać, że najniższa możliwa ocena to 2,5, a nie 0. Najwyższa możliwa ocena to 10.

##### Tagi

Jak wspomniano wyżej, na pierwszy rzut oka pomysł wykorzystania `Tags` do kategoryzowania danych wydaje się sensowny. Niestety tagi nie są ustandaryzowane, co oznacza, że w jednym hotelu dostępne mogą być opcje *pokój jednoosobowy*, *pokój dwuosobowy z dwoma łóżkami*, oraz *pokój dwuosobowy*, a w innym hotelu *pokój jednoosobowy typu deluxe*, *pokój typu classic queen*, oraz *pokój typu executive king*. Mogą one oznaczać to samo, ale istnieje tak wiele wariantów, że pozostają dwie możliwości:

1. Spróbować sprowadzić wszystkie określenia do jednego standardu. Jest to bardzo trudne, ponieważ nie wiadomo, jaką regułę konwersji zastosować w każdym przypadku (np. *klasyczny pokój jednoosobowy* odpowiada *pokojowi jednoosobowemu* ale *pokój typu superior queen z widokiem na dziedziniec lub miasto* znacznie trudniej dopasować)

1. Możemy zastosować podejście NLP i zmierzyć częstotliwość występowania określonych terminów, takich jak *osoba podróżująca samotnie*, *osoba podróżująca służbowo*, lub *rodzina z małymi dziećmi* w odniesieniu do poszczególnych hoteli, a następnie uwzględnić te informacje w rekomendacji  

Tagi zwykle stanowią (choć nie zawsze) jedno pole zawierające listę od 5 do 6 wartości oddzielonych przecinkami, odpowiadających kategoriom *Rodzaj podróży*, *Typ gości*, *Rodzaj pokoju*, *Liczba nocy*, oraz *Rodzaj urządzenia, z którego przesłano opinię*. Jednak niektórzy recenzenci nie wypełniają każdego pola (i mogą pozostawić jedno z nich puste), więc wartości nie zawsze występują w tej samej kolejności.

Jako przykład rozważmy *Typ grupy*. W tym polu w `Tags` kolumnie (występuje 1025 unikatowych możliwości i niestety tylko niektóre z nich odnoszą się do grupy)niektóre dotyczą np. rodzaju pokoju. Jeśli odfiltrujesz tylko te, w których jest mowa o rodzinie, wyniki będą zawierać wiele *pokoi rodzinnych* typów wyników. Jeśli uwzględnisz wyrażenie *z*, czyli zliczysz wartości zawierające wyrażenie *rodzina z* wyniki będą lepsze: ponad 80 000 z 515 000 wyników będzie zawierać frazę „Rodzina z małymi dziećmi” lub „Rodzina ze starszymi dziećmi”.

Oznacza to, że kolumna z tagami nie jest całkowicie bezużyteczna, ale trzeba włożyć trochę pracy, aby stała się przydatna.

##### Średnia ocena hotelu

W zbiorze danych występuje kilka osobliwości lub rozbieżności, których nie potrafię wyjaśnić. Przedstawiono je tutaj, aby mieć je na uwadze podczas tworzenia modeli. Jeśli uda Ci się je wyjaśnić, daj nam znać w sekcji dyskusji!

Zbiór danych zawiera następujące kolumny dotyczące średniej oceny i liczby opinii: 

1. Hotel_Name
2. Additional_Number_of_Scoring
3. Average_Score
4. Total_Number_of_Reviews
5. Reviewer_Score  

Hotel z największą liczbą opinii w tym zbiorze danych to *Britannia International Hotel Canary Wharf* mający 4789 opinii na 515 000. Jeśli jednak sprawdzimy wartość `Total_Number_of_Reviews` dla tego hotelu, wynosi ona 9086. Można przypuszczać, że istnieje znacznie więcej ocen bez opinii, więc być może należy dodać wartość z kolumny `Additional_Number_of_Scoring` . Wynosi ona 2682, a po dodaniu jej do 4789 otrzymujemy 7471, czyli nadal o 1615 mniej niż `Total_Number_of_Reviews`. 

Jeśli przyjrzysz się `Average_Score` kolumnom, możesz przypuszczać, że jest to średnia ocen z opinii w zbiorze danych, ale opis w serwisie Kaggle brzmi: "*Średnia ocena hotelu, obliczona na podstawie najnowszego komentarza z ostatniego roku*". Nie wydaje się to szczególnie przydatne, ale możemy obliczyć własną średnią na podstawie ocen z opinii w zbiorze danych. Weźmy ten sam hotel jako przykład: podana średnia ocena hotelu wynosi 7,1, ale obliczona (średnia ocena recenzentów *w* zbiorze danych) wynosi 6,8. To zbliżona, ale nie taka sama wartość. Możemy jedynie przypuszczać, że oceny wystawione w `Additional_Number_of_Scoring` opiniach podniosły średnią do 7,1. Niestety, ponieważ nie ma sposobu, aby sprawdzić lub udowodnić to założenie, trudno korzystać z tych danych lub im ufać `Average_Score`, `Additional_Number_of_Scoring` oraz `Total_Number_of_Reviews` gdy opierają się na danych, których nie posiadamy, lub się do nich odnoszą.

Sprawy dodatkowo komplikuje fakt, że hotel z drugą największą liczbą opinii ma obliczoną średnią ocenę 8,12, a w zbiorze danych `Average_Score` podana jest wartość 8,1. Czy ta prawidłowa ocena to przypadek, czy też w przypadku pierwszego hotelu występuje rozbieżność? 

Zakładając, że te hotele mogą być wartościami odstającymi, a większość wartości być może się zgadza (ale z jakiegoś powodu niektóre się nie zgadzają) napiszemy w następnej kolejności krótki program, który pozwoli zbadać wartości w zbiorze danych i ustalić, jak należy z nich korzystać (lub z nich nie korzystać) .

> 🚨 Uwaga
>
> Pracując z tym zbiorem danych, napiszesz kod, który oblicza coś na podstawie tekstu, bez konieczności samodzielnego czytania go ani analizowania. Na tym właśnie polega NLP: interpretowaniu znaczenia lub sentymentu bez udziału człowieka. Możliwe jednak, że przeczytasz niektóre negatywne recenzje. Zachęcam, by tego nie robić, bo nie musisz. Niektóre są niedorzeczne albo zawierają nieistotne negatywne opinie o hotelach, na przykład: „Pogoda nie była najlepsza” — na co hotel ani nikt inny nie ma wpływu. Niektóre recenzje mają jednak również mroczną stronę. Zdarza się, że negatywne opinie są rasistowskie, seksistowskie lub dyskryminujące ze względu na wiek. To przykre, ale należy się tego spodziewać w zbiorze danych pobranym z publicznej witryny. Niektórzy recenzenci piszą rzeczy, które mogą wydawać się niesmaczne, wprawiać w dyskomfort lub przygnębiać. Lepiej pozwolić kodowi zmierzyć sentyment, niż czytać je samodzielnie i się denerwować. Warto jednak pamiętać, że takich osób jest niewiele, choć oczywiście się zdarzają. 

## Ćwiczenie — eksploracja danych
### Wczytywanie danych

Wystarczy już oglądania danych — teraz napiszesz kod i uzyskasz kilka odpowiedzi! W tej sekcji używana jest biblioteka pandas. Pierwszym zadaniem jest sprawdzenie, czy potrafisz wczytać i odczytać dane CSV. Biblioteka pandas ma szybki moduł wczytujący pliki CSV, a wynik umieszczany jest w ramce danych, tak jak w poprzednich lekcjach. Wczytywany plik CSV zawiera ponad pół miliona wierszy, ale tylko 17 kolumn. Pandas oferuje wiele zaawansowanych sposobów pracy z ramką danych, w tym możliwość wykonywania operacji na każdym wierszu. 

Od tej chwili w lekcji pojawiać się będą fragmenty kodu wraz z objaśnieniami i omówieniem znaczenia wyników. Do pisania kodu użyj dołączonego pliku _notebook.ipynb_ .

Zacznijmy od wczytania pliku danych, z którego będziesz korzystać:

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

Teraz, gdy dane są już wczytane, możemy wykonać na nich kilka operacji. W następnej części umieść ten kod na początku swojego programu.

## Eksploracja danych

W tym przypadku dane są już *oczyszczone*, co oznacza, że są gotowe do pracy i nie zawierają znaków z innych języków, które mogłyby zakłócić działanie algorytmów oczekujących wyłącznie znaków angielskich. 

✅ Możesz pracować z danymi, które wymagają wstępnego przetworzenia i sformatowania przed zastosowaniem technik NLP, ale tym razem tak nie jest. Jak poradzisz sobie ze znakami spoza alfabetu angielskiego, jeśli zajdzie taka potrzeba?

Poświęć chwilę, aby upewnić się, że po wczytaniu danych potrafisz eksplorować je za pomocą kodu. Łatwo skupić się na kolumnach `Negative_Review` i `Positive_Review` . Zawierają one tekst naturalny, który będą przetwarzać Twoje algorytmy NLP. Ale chwileczkę! Zanim przejdziesz do NLP i analizy sentymentu, wykonaj poniższy kod, aby sprawdzić, czy wartości podane w zbiorze danych zgadzają się z wartościami obliczonymi za pomocą pandas.

## Operacje na ramce danych

Pierwsze zadanie w tej lekcji polega na sprawdzeniu, czy poniższe stwierdzenia są prawdziwe. Napisz kod, który przeanalizuje ramkę danych (bez jej modyfikowania).

> Podobnie jak w przypadku wielu zadań programistycznych, można je rozwiązać na kilka sposobów, ale warto wybrać najprostszy, zwłaszcza jeśli dzięki temu łatwiej będzie zrozumieć kod, gdy wrócisz do niego w przyszłości. Ramki danych mają rozbudowane API, które często udostępnia wydajny sposób na wykonanie potrzebnych operacji.

Potraktuj poniższe pytania jako zadania programistyczne i spróbuj na nie odpowiedzieć bez zaglądania do rozwiązania. 

1. Wyświetl *shape* wczytanej właśnie ramki danych (shape oznacza liczbę wierszy i kolumn)
2. Oblicz częstość występowania narodowości recenzentów:
   1. Ile różnych wartości występuje w kolumnie `Reviewer_Nationality` i jakie to wartości?
   2. Która narodowość recenzentów występuje w zbiorze danych najczęściej (wyświetl kraj i liczbę recenzji)?
   3. Jakie są kolejne 10 najczęściej występujących narodowości i jaka jest częstość ich występowania?
3. Który hotel był najczęściej recenzowany przez przedstawicieli każdej z 10 najczęściej występujących narodowości?
4. Ile recenzji przypada na każdy hotel (częstość występowania hotelu) w zbiorze danych?
5. Chociaż istnieje kolumna `Average_Score` dla każdego hotelu w zbiorze danych, możesz też obliczyć średnią ocenę (obliczając średnią ze wszystkich ocen recenzentów w zbiorze danych dla każdego hotelu). Dodaj do ramki danych nową kolumnę o nagłówku `Calc_Average_Score` zawierającą obliczoną średnią. 
6. Czy jakieś hotele mają taką samą (zaokrągloną do jednego miejsca po przecinku) `Average_Score` i `Calc_Average_Score`?
   1. Spróbuj napisać funkcję w Pythonie, która przyjmuje jako argument serię (wiersz) i porównuje wartości, wyświetlając komunikat, gdy nie są równe. Następnie użyj metody `.apply()` do przetworzenia każdego wiersza za pomocą tej funkcji.
7. Oblicz i wyświetl, ile wierszy ma w kolumnie `Negative_Review` wartość „No Negative” 
8. Oblicz i wyświetl, ile wierszy ma w kolumnie `Positive_Review` wartość „No Positive”
9. Oblicz i wyświetl, ile wierszy ma w kolumnie `Positive_Review` wartość „No Positive” **oraz** `Negative_Review` wartość „No Negative”
### Rozwiązania kodu

1. Wyświetl *shape* wczytanej właśnie ramki danych (shape oznacza liczbę wierszy i kolumn)

   ```python
   print("The shape of the data (rows, cols) is " + str(df.shape))
   > The shape of the data (rows, cols) is (515738, 17)
   ```

2. Oblicz częstość występowania narodowości recenzentów:

   1. Ile różnych wartości występuje w kolumnie `Reviewer_Nationality` i jakie to wartości?
   2. Która narodowość recenzentów występuje w zbiorze danych najczęściej (wyświetl kraj i liczbę recenzji)?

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

   3. Jakie są kolejne 10 najczęściej występujących narodowości i jaka jest częstość ich występowania?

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

3. Który hotel był najczęściej recenzowany przez przedstawicieli każdej z 10 najczęściej występujących narodowości?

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

4. Ile recenzji przypada na każdy hotel (częstość występowania hotelu) w zbiorze danych?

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
   
   Możesz zauważyć, że liczba *zliczona w zbiorze danych* nie zgadza się z wartością `Total_Number_of_Reviews`. Nie wiadomo, czy ta wartość w zbiorze danych oznaczała łączną liczbę recenzji hotelu, z których nie wszystkie zostały pobrane, czy też wynikała z innego obliczenia. `Total_Number_of_Reviews` Z tego powodu nie wykorzystujemy jej w modelu.

5. Chociaż istnieje kolumna `Average_Score` dla każdego hotelu w zbiorze danych, możesz też obliczyć średnią ocenę (obliczając średnią ze wszystkich ocen recenzentów w zbiorze danych dla każdego hotelu). Dodaj do ramki danych nową kolumnę o nagłówku `Calc_Average_Score` zawierającą obliczoną średnią. Wyświetl kolumny `Hotel_Name`, `Average_Score`, i `Calc_Average_Score`.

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

   Możesz też zastanawiać się nad wartością `Average_Score` i nad tym, dlaczego czasami różni się od obliczonej średniej oceny. Nie możemy wiedzieć, dlaczego niektóre wartości są zgodne, a inne się różnią, więc w tym przypadku najbezpieczniej jest samodzielnie obliczyć średnią na podstawie dostępnych ocen recenzji. Różnice są jednak zazwyczaj bardzo niewielkie. Oto hotele, w przypadku których rozbieżność między średnią ze zbioru danych a obliczoną średnią jest największa:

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

   Różnicę w ocenie większą niż 1 ma tylko jeden hotel, więc prawdopodobnie możemy zignorować te rozbieżności i korzystać z obliczonej średniej oceny.

6. Oblicz i wyświetl, ile wierszy ma w kolumnie `Negative_Review` wartość „No Negative” 

7. Oblicz i wyświetl, ile wierszy ma w kolumnie `Positive_Review` wartość „No Positive”

8. Oblicz i wyświetl, ile wierszy ma w kolumnie `Positive_Review` wartość „No Positive” **oraz** `Negative_Review` wartość „No Negative”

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

Inny sposób to zliczenie elementów bez używania lambd i wykorzystanie sum do policzenia wierszy:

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

   Być może zauważysz, że 127 wierszy ma jednocześnie wartości „No Negative” i „No Positive” w kolumnach `Negative_Review` i `Positive_Review` odpowiednio. Oznacza to, że recenzent przyznał hotelowi ocenę liczbową, ale nie napisał ani pozytywnej, ani negatywnej recenzji. Na szczęście takich wierszy jest niewiele (127 z 515738, czyli 0,02%), więc prawdopodobnie nie wpłynie to w żadnym konkretnym kierunku na nasz model ani wyniki. Możesz jednak nie spodziewać się w zbiorze recenzji wierszy bez recenzji, dlatego warto eksplorować dane i wyszukiwać takie przypadki.

Teraz, gdy znasz już zbiór danych, w następnej lekcji przefiltrujesz dane i dodasz analizę sentymentu.

---
## 🚀 Wyzwanie

Ta lekcja pokazuje, podobnie jak poprzednie, jak ważne jest dokładne poznanie danych i ich specyfiki przed wykonaniem na nich operacji. Szczególnie starannie należy analizować dane tekstowe. Przejrzyj różne zbiory danych zawierające dużo tekstu i sprawdź, czy potrafisz znaleźć elementy, które mogą wprowadzić stronniczość lub zniekształcić sentyment w modelu. 

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/38)

## Powtórka i samodzielna nauka

Przejdź [tę ścieżkę edukacyjną dotyczącą NLP](https://docs.microsoft.com/learn/paths/explore-natural-language-processing/?WT.mc_id=academic-77952-leestott) aby poznać narzędzia, które warto wypróbować podczas tworzenia modeli przetwarzających mowę i duże ilości tekstu.

## Zadanie 

[NLTK](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->