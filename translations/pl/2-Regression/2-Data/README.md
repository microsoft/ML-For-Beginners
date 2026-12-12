# Tworzenie modelu regresji za pomocą Scikit-learn: przygotowywanie i wizualizacja danych

![Infografika o wizualizacji danych](../../../../translated_images/pl/data-visualization.54e56dded7c1a804.webp)

Infografika autorstwa [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Wprowadzenie

Teraz, gdy masz już potrzebne narzędzia, by rozpocząć tworzenie modeli uczenia maszynowego za pomocą Scikit-learn, możesz zacząć zadawać pytania dotyczące swoich danych. Podczas pracy z danymi i stosowania rozwiązań uczenia maszynowego bardzo ważne jest, by wiedzieć, jak zadawać właściwe pytania i w pełni wykorzystać potencjał zbioru danych.

W tej lekcji dowiesz się:

- Jak przygotować dane do budowania modeli.
- Jak używać Matplotlib do wizualizacji danych.
- Jak używać Seaborn do tworzenia bardziej wyrazistych wizualizacji danych.

## Zadawanie właściwych pytań dotyczących danych

To, na jakie pytanie chcesz uzyskać odpowiedź, określi rodzaj algorytmów uczenia maszynowego, których użyjesz. Jakość uzyskanej odpowiedzi będzie w dużej mierze zależeć od charakteru danych.

Przyjrzyj się [danym](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) udostępnionym na potrzeby tej lekcji. Możesz otworzyć ten plik .csv w VS Code. Już pobieżne spojrzenie pokazuje, że są w nim puste pola oraz mieszanka ciągów znaków i danych liczbowych. Jest też dziwna kolumna o nazwie „Package”, w której znajdują się różne wartości, takie jak „sacks”, „bins” i inne. Dane są w rzeczywistości nieco chaotyczne.

[![Uczenie maszynowe dla początkujących — jak analizować i czyścić zbiór danych](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący przygotowanie danych do tej lekcji.

W rzeczywistości rzadko otrzymuje się zbiór danych, który jest od razu w pełni gotowy do wykorzystania przy tworzeniu modelu uczenia maszynowego. W tej lekcji dowiesz się, jak przygotować surowy zbiór danych za pomocą standardowych bibliotek Pythona. Poznasz też różne techniki wizualizacji danych.

## Studium przypadku: „rynek dyń”

W tym folderze znajdziesz w katalogu głównym plik .csv `data` o nazwie [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) zawierający 1757 wierszy danych o rynku dyń, pogrupowanych według miast. Są to surowe dane pochodzące z [standardowych raportów rynków hurtowych produktów specjalnych](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) udostępnianych przez Departament Rolnictwa Stanów Zjednoczonych.

### Przygotowanie danych

Te dane są dostępne w domenie publicznej. Można je pobrać ze strony internetowej USDA w wielu osobnych plikach, po jednym dla każdego miasta. Aby uniknąć pracy z wieloma oddzielnymi plikami, połączyliśmy wszystkie dane miejskie w jednym arkuszu kalkulacyjnym, a więc już _wstępnie przygotowaliśmy_ dane. Teraz przyjrzyjmy się im dokładniej.

### Dane o dyniach — pierwsze wnioski

Co zauważasz w tych danych? Wiesz już, że zawierają mieszankę ciągów znaków, liczb, pustych pól i nietypowych wartości, które trzeba zinterpretować.

Jakie pytanie możesz zadać na podstawie tych danych, korzystając z techniki regresji? Co powiesz na: „Przewidzieć cenę dyni sprzedawanej w danym miesiącu”? Ponowne przyjrzenie się danym pokazuje, że trzeba wprowadzić pewne zmiany, aby utworzyć strukturę danych niezbędną do wykonania tego zadania.
## Ćwiczenie — analiza danych o dyniach

Użyjmy [Pandas](https://pandas.pydata.org/), (to nazwa oznacza `Python Data Analysis`) narzędzia bardzo przydatnego do przekształcania danych, ich analizy i przygotowania danych o dyniach.

### Najpierw sprawdź brakujące daty

Najpierw sprawdź, czy nie brakuje dat:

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

1. Sprawdź, czy w bieżącej ramce danych brakuje danych:

    ```python
    pumpkins.isnull().sum()
    ```

    Brakuje danych, ale być może nie będzie to miało znaczenia w tym zadaniu.

1. Aby ułatwić pracę z ramką danych, wybierz tylko potrzebne kolumny za pomocą funkcji `loc` która wyodrębnia z oryginalnej ramki danych grupę wierszy (przekazanych jako pierwszy parametr) oraz kolumn (przekazanych jako drugi parametr). Wyrażenie `:` w poniższym przykładzie oznacza „wszystkie wiersze”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Po drugie, oblicz średnią cenę dyni

Zastanów się, jak obliczyć średnią cenę dyni w danym miesiącu. Które kolumny wybierzesz do tego zadania? Wskazówka: potrzebne będą 3 kolumny.

Rozwiązanie: oblicz średnią z kolumn `Low Price` i `High Price` kolumn, aby wypełnić nową kolumnę Price, a następnie przekształć kolumnę Date tak, by zawierała tylko miesiąc. Na szczęście, jak wynika z powyższego sprawdzenia, nie brakuje dat ani cen.

1. Aby obliczyć średnią, dodaj poniższy kod:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Możesz wyświetlić dowolne dane do sprawdzenia, używając `print(month)`.

2. Teraz skopiuj przekształcone dane do nowej ramki danych Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Wyświetlenie ramki danych pokaże czysty, uporządkowany zbiór danych, na podstawie którego możesz zbudować nowy model regresji.

### Chwileczkę! Coś tu się nie zgadza

Jeśli spojrzysz na kolumnę `Package` widać, że dynie sprzedaje się w wielu różnych jednostkach. Niektóre są sprzedawane w miarach „1 1/9 buszli”, inne w miarach „1/2 buszli”, niektóre na sztuki, inne na funty, a jeszcze inne w dużych skrzyniach o różnej pojemności.

> Wygląda na to, że bardzo trudno jest ważyć dynie w sposób spójny

Po dokładniejszym przeanalizowaniu oryginalnych danych okazuje się, że gdy `Unit of Sale` ma wartość „EACH” lub „PER BIN”, w kolumnie `Package` type również występują wartości „per inch”, „per bin” lub „each”. Wygląda na to, że bardzo trudno jest ważyć dynie w sposób spójny, więc odfiltrujmy dane, wybierając tylko dynie, których kolumna `Package` zawiera ciąg znaków „bushel”.

1. Dodaj filtr na początku pliku, pod początkowym importem pliku .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jeśli teraz wyświetlisz dane, zobaczysz, że pozostaje około 415 wierszy zawierających dane o dyniach sprzedawanych na buszle.

### Chwileczkę! Jest jeszcze jedna rzecz do zrobienia

Czy zauważyłeś, że liczba buszli różni się w poszczególnych wierszach? Trzeba znormalizować ceny, aby wyświetlały cenę za buszel, więc wykonaj obliczenia, by ujednolicić tę miarę.

1. Dodaj te wiersze po bloku tworzącym ramkę danych new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Według [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), waga buszla zależy od rodzaju produktów, ponieważ jest to miara objętości. „Buszel pomidorów powinien na przykład ważyć 56 funtów… Liście i warzywa zajmują więcej miejsca, a ważą mniej, dlatego buszel szpinaku waży tylko 20 funtów”. To wszystko jest dość skomplikowane! Nie zajmujmy się przeliczaniem buszli na funty, tylko obliczmy cenę za buszel. Cała ta analiza buszli dyń pokazuje jednak, jak ważne jest zrozumienie charakteru danych!

Teraz możesz analizować ceny jednostkowe na podstawie miary buszla. Jeśli jeszcze raz wyświetlisz dane, zobaczysz, że zostały ujednolicone.

✅ Czy zauważyłeś, że dynie sprzedawane na pół buszla są bardzo drogie? Czy potrafisz wyjaśnić dlaczego? Wskazówka: małe dynie są znacznie droższe od dużych, prawdopodobnie dlatego, że mieści się ich dużo więcej w jednym buszlu ze względu na niewykorzystane miejsce zajmowane przez jedną dużą, pustą w środku dynię na ciasto.

## Strategie wizualizacji

Jednym z zadań analityka danych jest pokazanie jakości i charakteru analizowanych danych. W tym celu często tworzy on interesujące wizualizacje, wykresy i diagramy, które przedstawiają różne aspekty danych. Dzięki temu można wizualnie ukazać zależności i luki, które w innym przypadku trudno byłoby dostrzec.

[![Uczenie maszynowe dla początkujących — jak wizualizować dane za pomocą Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący wizualizację danych z tej lekcji.

Wizualizacje mogą również pomóc w wyborze techniki uczenia maszynowego najlepiej dopasowanej do danych. Na przykład wykres punktowy, którego punkty układają się wzdłuż linii, wskazuje, że dane dobrze nadają się do regresji liniowej.

Jedną z bibliotek do wizualizacji danych, która dobrze sprawdza się w notatnikach Jupyter, jest [Matplotlib](https://matplotlib.org/) (którą widziałeś również w poprzedniej lekcji).

> Zdobądź więcej doświadczenia w wizualizacji danych dzięki [tym samouczkom](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Ćwiczenie — eksperymentowanie z Matplotlib

Spróbuj utworzyć kilka podstawowych wykresów, aby przedstawić utworzoną właśnie ramkę danych. Co pokazałby podstawowy wykres liniowy?

1. Zaimportuj Matplotlib na początku pliku, pod importem Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Uruchom ponownie cały notatnik, aby odświeżyć dane.
1. Dodaj na końcu notatnika komórkę, która przedstawi dane w postaci wykresu pudełkowego:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Wykres punktowy przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Zadbaj o jego użyteczność

Aby wykresy przedstawiały przydatne dane, zwykle trzeba je w jakiś sposób pogrupować. Spróbujmy utworzyć wykres, na którym oś y będzie przedstawiać miesiące, a dane pokażą rozkład wartości.

1. Dodaj komórkę, aby utworzyć grupowany wykres słupkowy:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Wykres słupkowy przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Ćwiczenie — eksperymentowanie z Seaborn

Matplotlib to potężne narzędzie, ale utworzenie dopracowanego wykresu może wymagać napisania dużej ilości kodu. [Seaborn](https://seaborn.pydata.org/) to biblioteka zbudowana _na bazie_ Matplotlib, przeznaczona do statystycznej wizualizacji danych. Działa bezpośrednio z ramkami danych Pandas, stosuje atrakcyjne style domyślne i pozwala tworzyć czytelne wykresy przy użyciu znacznie mniejszej ilości kodu. Ponieważ Seaborn zwraca obiekty Matplotlib, nadal możesz korzystać ze wszystkiego, co już wiesz o Matplotlib, aby dopracować wynik.

> Jeśli Seaborn nie jest jeszcze zainstalowany, zainstaluj go za pomocą `pip install seaborn`.

1. Zaimportuj Seaborn na początku notatnika, pod pozostałymi importami. Zgodnie z przyjętą konwencją importuje się go jako `sns`:

    ```python
    import seaborn as sns
    ```

### Wykresy punktowe do przedstawiania zależności

Ważnym elementem eksploracji danych przed zbudowaniem modelu jest wyszukiwanie _zależności_ między zmiennymi. Jednym z najlepszych narzędzi do tego celu jest [wykres punktowy](https://en.wikipedia.org/wiki/Scatter_plot) : jeśli punkty układają się wzdłuż linii, zmienne mogą być skorelowane, co dobrze rokuje dla zastosowania modelu regresji liniowej.

1. Odtwórz wcześniej utworzony wykres punktowy zależności ceny od miesiąca, tym razem używając funkcji Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (wykresu relacyjnego), która działa bezpośrednio z kolumnami ramki danych:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Wykres punktowy Seaborn przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Możesz zmienić wykres na liniowy, przekazując `kind="line"`. Seaborn narysuje nawet zacieniony pas pokazujący przedział ufności wokół linii:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Wykres liniowy Seaborn przedstawiający zależność ceny od miesiąca](../../../../translated_images/pl/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Wykresy słupkowe do przedstawiania rozkładów

Wcześniej ręcznie grupowano dane, aby utworzyć wykres słupkowy za pomocą Matplotlib. Wykres [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorialny) może samodzielnie grupować i agregować dane. Domyślnie `kind="bar"` pokazuje średnią dla każdej kategorii oraz czarną linię wskazującą przedział ufności.

1. Utwórz wykres słupkowy średniej ceny dla każdego miesiąca:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Wykres słupkowy Seaborn przedstawiający rozkład cen w poszczególnych miesiącach](../../../../translated_images/pl/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mapy cieplne do przedstawiania korelacji

Wykresy punktowe porównują jednocześnie dwie zmienne. Jeśli masz kilka kolumn numerycznych, [mapa cieplna](https://en.wikipedia.org/wiki/Heat_map) pozwala zobaczyć siłę zależności między _każdą_ parą kolumn jednocześnie. To popularny sposób na sprawdzenie, które cechy są ze sobą najsilniej skorelowane, zanim zdecydujesz, które przekazać do modelu (a ten sam rodzaj wykresu jest później używany do przedstawiania macierzy pomyłek w klasyfikacji).

1. Utwórz macierz korelacji za pomocą Pandas, a następnie narysuj ją za pomocą [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Opcja `annot=True` wyświetla wartości korelacji w każdej komórce:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Mapa cieplna Seaborn przedstawiająca korelacje między kolumnami numerycznymi](../../../../translated_images/pl/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib czy Seaborn?

Warto znać obie biblioteki:

- **Matplotlib** zapewnia precyzyjną kontrolę nad każdym elementem wykresu i stanowi podstawę, na której opiera się większość pozostałych bibliotek do tworzenia wykresów w Pythonie.
- **Seaborn** oferuje funkcje wyższego poziomu i atrakcyjne ustawienia domyślne dla wykresów statystycznych, działa bezpośrednio z ramkami danych i często przyspiesza eksploracyjną analizę danych.

Często warto zacząć od Seaborn, aby szybko zbadać dane, a następnie przejść do Matplotlib, gdy trzeba dostosować szczegóły.

---

## 🚀Wyzwanie

Poznaj różne rodzaje wizualizacji oferowane przez Matplotlib i Seaborn. Które z nich najlepiej nadają się do problemów regresji?

## [Quiz po wykładzie](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Powtórka i samodzielna nauka

Przyjrzyj się wielu sposobom wizualizacji danych. Sporządź listę dostępnych bibliotek i zanotuj, które najlepiej sprawdzają się przy poszczególnych zadaniach, na przykład przy wizualizacjach 2D i 3D. Co udało Ci się odkryć?

## Zadanie

[Eksploracja wizualizacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->