# Zbuduj model regresji za pomocą Scikit-learn: przygotowanie i wizualizacja danych

![Infografika dotycząca wizualizacji danych](../../../../translated_images/pl/data-visualization.54e56dded7c1a804.webp)

Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Wprowadzenie

Skoro masz już skonfigurowane narzędzia potrzebne do rozpoczęcia pracy nad modelami uczenia maszynowego za pomocą Scikit-learn, możesz zacząć zadawać pytania dotyczące swoich danych. Podczas pracy z danymi i stosowania rozwiązań ML bardzo ważne jest, aby wiedzieć, jak zadawać właściwe pytania i w pełni wykorzystać potencjał zbioru danych.

W tej lekcji dowiesz się:

- Jak przygotować dane do budowy modelu.
- Jak używać Matplotlib do wizualizacji danych.
- Jak używać Seaborn do bardziej wyrazistej wizualizacji danych.

## Zadawanie właściwych pytań dotyczących danych

Pytanie, na które chcesz uzyskać odpowiedź, określi, jakich algorytmów ML użyjesz. Jakość uzyskanej odpowiedzi będzie w dużej mierze zależeć od charakteru danych.

Przyjrzyj się [danym](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) udostępnionym na potrzeby tej lekcji. Możesz otworzyć ten plik .csv w VS Code. Już pobieżne przejrzenie pokazuje, że występują w nim puste pola oraz mieszanka ciągów znaków i danych liczbowych. Jest też dziwna kolumna o nazwie „Package”, w której dane obejmują wartości takie jak „sacks”, „bins” i inne. Dane są, mówiąc wprost, nieco chaotyczne.

[![ML dla początkujących — analiza i czyszczenie zbioru danych](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący przygotowanie danych do tej lekcji.

W rzeczywistości rzadko otrzymuje się zbiór danych całkowicie gotowy do użycia przy tworzeniu modelu ML. W tej lekcji dowiesz się, jak przygotować surowy zbiór danych za pomocą standardowych bibliotek Pythona. Poznasz również różne techniki wizualizacji danych.

## Studium przypadku: „rynek dyń”

W tym folderze, w katalogu głównym, znajdziesz plik .csv `data` o nazwie [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) zawierający 1757 wierszy danych o rynku dyń, pogrupowanych według miast. Są to surowe dane pobrane z [Standardowych raportów rynkowych dotyczących specjalistycznych upraw](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) udostępnianych przez Departament Rolnictwa Stanów Zjednoczonych.

### Przygotowywanie danych

Dane te są w domenie publicznej. Można je pobrać ze strony internetowej USDA w wielu osobnych plikach, po jednym dla każdego miasta. Aby uniknąć nadmiaru osobnych plików, połączyliśmy dane ze wszystkich miast w jednym arkuszu kalkulacyjnym, a zatem już nieco _przygotowaliśmy_ dane. Przyjrzyjmy się im teraz bliżej.

### Dane o dyniach — wstępne wnioski

Co zauważasz w tych danych? Wiesz już, że występuje w nich mieszanka ciągów znaków, liczb, pustych pól i dziwnych wartości, które trzeba zinterpretować.

Na jakie pytanie dotyczące tych danych możesz odpowiedzieć za pomocą techniki regresji? Może: „Przewidzieć cenę dyni sprzedawanej w danym miesiącu”. Ponowne przyjrzenie się danym pokazuje, że trzeba wprowadzić kilka zmian, aby utworzyć strukturę danych potrzebną do tego zadania.
## Ćwiczenie — analiza danych o dyniach

Użyjmy [Pandas](https://pandas.pydata.org/), (ta nazwa oznacza `Python Data Analysis`) narzędzia bardzo przydatnego do przekształcania danych, aby przeanalizować i przygotować te dane o dyniach.

### Najpierw sprawdź, czy brakuje dat

Najpierw musisz wykonać kilka czynności, aby sprawdzić, czy brakuje dat:

1. Przekształć daty do formatu miesiąca (są to daty w formacie amerykańskim, więc format to `MM/DD/YYYY`).
2. Wyodrębnij miesiąc do nowej kolumny.

Otwórz plik _notebook.ipynb_ w Visual Studio Code i zaimportuj arkusz kalkulacyjny do nowej ramki danych Pandas.

1. Użyj funkcji `head()` aby wyświetlić pięć pierwszych wierszy.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Jakiej funkcji użyjesz, aby wyświetlić pięć ostatnich wierszy?

1. Sprawdź, czy w bieżącej ramce danych brakuje jakichś danych:

    ```python
    pumpkins.isnull().sum()
    ```

    Brakuje niektórych danych, ale być może nie będzie to miało znaczenia w tym zadaniu.

1. Aby ułatwić pracę z ramką danych, wybierz tylko potrzebne kolumny za pomocą funkcji `loc` która wyodrębnia z pierwotnej ramki danych grupę wierszy (przekazaną jako pierwszy parametr) oraz kolumny (przekazane jako drugi parametr). Wyrażenie `:` w poniższym przykładzie oznacza „wszystkie wiersze”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Po drugie, oblicz średnią cenę dyni

Zastanów się, jak obliczyć średnią cenę dyni w danym miesiącu. Które kolumny wybierzesz do tego zadania? Wskazówka: potrzebne będą 3 kolumny.

Rozwiązanie: oblicz średnią z kolumn `Low Price` i `High Price` i umieść ją w nowej kolumnie Price, a następnie zmień kolumnę Date tak, aby zawierała tylko miesiąc. Na szczęście, jak wynika z powyższego sprawdzenia, nie brakuje żadnych dat ani cen.

1. Aby obliczyć średnią, dodaj następujący kod:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Możesz wyświetlić dowolne dane do sprawdzenia za pomocą `print(month)`.

2. Teraz skopiuj przekształcone dane do nowej ramki danych Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Wyświetlenie ramki danych pokaże czysty, uporządkowany zbiór, na podstawie którego możesz zbudować nowy model regresji.

### Ale chwileczkę! Coś tu się nie zgadza

Jeśli spojrzysz na kolumnę `Package` dynie sprzedaje się w wielu różnych jednostkach. Niektóre są sprzedawane w miarach „1 1/9 buszli”, inne w miarach „1/2 buszli”, niektóre na sztuki, niektóre na funty, a jeszcze inne w dużych skrzyniach o różnej szerokości.

> Wygląda na to, że dynie bardzo trudno ważyć w spójny sposób

Po dokładniejszym przejrzeniu pierwotnych danych widać, że pozycje, w których `Unit of Sale` ma wartość „EACH” lub „PER BIN”, mają również typ `Package` „na cal”, „na pojemnik” lub „na sztukę”. Wygląda na to, że dynie bardzo trudno ważyć w spójny sposób, więc odfiltrujmy je, wybierając tylko dynie, których kolumna `Package` zawiera ciąg „bushel”.

1. Dodaj filtr na górze pliku, poniżej początkowego importu pliku .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jeśli teraz wyświetlisz dane, zobaczysz, że otrzymujesz tylko około 415 wierszy danych dotyczących dyń sprzedawanych na buszele.

### Ale chwileczkę! Pozostała jeszcze jedna rzecz do zrobienia

Czy zauważyłeś, że liczba buszli różni się w poszczególnych wierszach? Musisz ujednolicić ceny, aby pokazywały cenę za buszel, więc wykonaj obliczenia, które to umożliwią.

1. Dodaj te wiersze po bloku tworzącym ramkę danych new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Według [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), waga buszla zależy od rodzaju produktów, ponieważ jest to miara objętości. „Buszel pomidorów powinien na przykład ważyć 56 funtów... Liście i warzywa liściaste zajmują więcej miejsca przy mniejszej wadze, więc buszel szpinaku waży tylko 20 funtów”. To dość skomplikowane! Nie zawracajmy sobie głowy przeliczaniem buszli na funty, tylko obliczmy cenę za buszel. Cała ta analiza buszli dyń pokazuje jednak, jak ważne jest zrozumienie charakteru danych!

Teraz możesz analizować ceny jednostkowe na podstawie miary buszla. Jeśli jeszcze raz wyświetlisz dane, zobaczysz, że zostały ujednolicone.

✅ Czy zauważyłeś, że dynie sprzedawane po pół buszla są bardzo drogie? Czy potrafisz wyjaśnić dlaczego? Wskazówka: małe dynie są znacznie droższe niż duże, prawdopodobnie dlatego, że mieści się ich znacznie więcej w jednym buszlu, ze względu na niewykorzystane miejsce zajmowane przez jedną dużą, pustą w środku dynię na ciasto.

## Strategie wizualizacji

Do zadań analityka danych należy przedstawianie jakości i charakteru analizowanych danych. W tym celu często tworzy on interesujące wizualizacje, wykresy i diagramy ukazujące różne aspekty danych. Dzięki temu można wizualnie przedstawić zależności i luki, które w innym przypadku trudno byłoby wykryć.

[![ML dla początkujących — wizualizacja danych za pomocą Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący wizualizację danych z tej lekcji.

Wizualizacje mogą również pomóc w określeniu, która technika uczenia maszynowego będzie najbardziej odpowiednia dla danych. Na przykład wykres punktowy, na którym punkty układają się wzdłuż linii, wskazuje, że dane nadają się do regresji liniowej.

Jedną z bibliotek do wizualizacji danych, która dobrze współpracuje z notatnikami Jupyter, jest [Matplotlib](https://matplotlib.org/) (którą poznano również w poprzedniej lekcji).

> Więcej informacji o wizualizacji danych znajdziesz w [tych samouczkach](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Ćwiczenie — eksperymentowanie z Matplotlib

Spróbuj utworzyć kilka podstawowych wykresów, aby przedstawić nowo utworzoną ramkę danych. Co pokazałby prosty wykres liniowy?

1. Zaimportuj Matplotlib na początku pliku, poniżej importu Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Uruchom ponownie cały notatnik, aby odświeżyć dane.
1. Na dole notatnika dodaj komórkę, aby przedstawić dane w postaci wykresu pudełkowego:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Wykres punktowy przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Zadbaj o użyteczność wykresu

Aby wykresy przedstawiały przydatne dane, zwykle trzeba je jakoś pogrupować. Spróbujmy utworzyć wykres, na którym oś y przedstawia miesiące, a dane pokazują rozkład wartości.

1. Dodaj komórkę, aby utworzyć grupowany wykres słupkowy:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Wykres słupkowy przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Ćwiczenie — eksperymentowanie z Seaborn

Matplotlib to potężne narzędzie, ale utworzenie dopracowanego wykresu może wymagać sporej ilości kodu. [Seaborn](https://seaborn.pydata.org/) to biblioteka zbudowana _na bazie_ Matplotlib, przeznaczona do statystycznej wizualizacji danych. Działa bezpośrednio z ramkami danych Pandas, stosuje atrakcyjne style domyślne i pozwala tworzyć czytelne wykresy przy użyciu znacznie mniejszej ilości kodu. Ponieważ Seaborn zwraca obiekty Matplotlib, nadal możesz wykorzystać całą swoją dotychczasową wiedzę o Matplotlib, aby dopracować wynik.

> Jeśli nie masz jeszcze zainstalowanej biblioteki Seaborn, zainstaluj ją za pomocą `pip install seaborn`.

1. Zaimportuj Seaborn na początku notatnika, poniżej pozostałych importów. Zgodnie z przyjętą konwencją importuje się ją jako `sns`:

    ```python
    import seaborn as sns
    ```

### Wykresy punktowe do przedstawiania zależności

Ważnym elementem eksploracji danych przed zbudowaniem modelu jest poszukiwanie _zależności_ między zmiennymi. Jednym z najlepszych narzędzi do tego jest [wykres punktowy](https://en.wikipedia.org/wiki/Scatter_plot) : jeśli punkty układają się wzdłuż linii, te dwie zmienne mogą być skorelowane, co dobrze rokuje dla modelu regresji liniowej.

1. Odtwórz wcześniej utworzony wykres punktowy zależności ceny od miesiąca, tym razem używając funkcji Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (wykresu zależności), która działa bezpośrednio na kolumnach ramki danych:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Wykres punktowy Seaborn przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Możesz przełączyć się na wykres liniowy, przekazując `kind="line"`. Seaborn narysuje nawet zacieniony obszar przedstawiający przedział ufności wokół linii:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Wykres liniowy Seaborn przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Wykresy słupkowe do przedstawiania rozkładów

Wcześniej ręcznie grupowałeś dane, aby utworzyć wykres słupkowy za pomocą Matplotlib. Funkcja Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (wykres kategorialny) może wykonać grupowanie i agregację za Ciebie. Domyślnie `kind="bar"` pokazuje średnią dla każdej kategorii wraz z czarną linią wskazującą przedział ufności.

1. Utwórz wykres słupkowy przedstawiający średnią cenę w poszczególnych miesiącach:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Wykres słupkowy Seaborn przedstawiający rozkład cen w poszczególnych miesiącach](../../../../translated_images/pl/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mapy cieplne do przedstawiania korelacji

Wykresy punktowe porównują jednocześnie dwie zmienne. Jeśli masz kilka kolumn liczbowych, [mapa cieplna](https://en.wikipedia.org/wiki/Heat_map) pozwala zobaczyć siłę zależności między _każdą_ parą kolumn jednocześnie. To popularny sposób na znalezienie cech o najsilniejszych korelacjach przed wyborem tych, które zostaną przekazane do modelu (a ten sam typ wykresu jest później używany do przedstawiania macierzy pomyłek w klasyfikacji).

1. Utwórz macierz korelacji za pomocą Pandas, a następnie narysuj ją przy użyciu funkcji Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Opcja `annot=True` wyświetla wartości korelacji w każdej komórce:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Mapa cieplna Seaborn przedstawiająca korelacje między kolumnami liczbowymi](../../../../translated_images/pl/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib czy Seaborn?

Warto poznać obie biblioteki:

- **Matplotlib** daje szczegółową kontrolę nad każdym elementem wykresu i stanowi podstawę, na której opiera się niemal każda inna biblioteka do tworzenia wykresów w Pythonie.
- **Seaborn** udostępnia funkcje wyższego poziomu i atrakcyjne ustawienia domyślne dla wykresów statystycznych, działa bezpośrednio z ramkami danych i często przyspiesza eksploracyjną analizę danych.

Często warto zacząć od Seaborn, aby szybko zbadać dane, a następnie sięgnąć po Matplotlib, gdy trzeba dostosować szczegóły.

---

## 🚀Wyzwanie

Poznaj różne typy wizualizacji oferowane przez Matplotlib i Seaborn. Które z nich najlepiej nadają się do problemów regresji?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Powtórka i samodzielna nauka

Przyjrzyj się wielu sposobom wizualizacji danych. Sporządź listę dostępnych bibliotek i zanotuj, które najlepiej sprawdzają się w konkretnych rodzajach zadań, na przykład w wizualizacjach 2D i 3D. Co uda Ci się odkryć?

## Zadanie

[Poznawanie wizualizacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->