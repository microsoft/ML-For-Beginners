# Zacznij pracę z Pythonem i Scikit-learn, tworząc modele regresji

![Podsumowanie regresji w formie sketchnotki](../../../../translated_images/pl/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnotka autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Wprowadzenie

W tych czterech lekcjach dowiesz się, jak tworzyć modele regresji. Wkrótce omówimy, do czego służą. Zanim jednak cokolwiek zrobisz, upewnij się, że masz odpowiednie narzędzia, aby rozpocząć pracę!

W tej lekcji dowiesz się, jak:

- skonfigurować komputer do lokalnych zadań związanych z uczeniem maszynowym.
- pracować z notatnikami Jupyter.
- korzystać z Scikit-learn, w tym zainstalować tę bibliotekę.
- poznać regresję liniową w praktycznym ćwiczeniu.

## Instalacja i konfiguracja

[![Uczenie maszynowe dla początkujących — przygotuj narzędzia do tworzenia modeli uczenia maszynowego](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący konfigurację komputera do uczenia maszynowego.

1. **Zainstaluj Pythona**. Upewnij się, że [Python](https://www.python.org/downloads/) jest zainstalowany na Twoim komputerze. Będziesz używać Pythona do wielu zadań związanych z nauką o danych i uczeniem maszynowym. Większość systemów komputerowych ma już zainstalowanego Pythona. Aby przejść przez konfigurację krok po kroku, skorzystaj z [samouczka Pythona dla Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Niektóre zastosowania Pythona wymagają jednak jednej wersji oprogramowania, a inne — innej. Dlatego warto pracować w [środowisku wirtualnym](https://docs.python.org/3/library/venv.html).

2. **Zainstaluj Visual Studio Code**. Upewnij się, że Visual Studio Code jest zainstalowany na Twoim komputerze. Postępuj zgodnie z instrukcjami, aby [zainstalować Visual Studio Code](https://code.visualstudio.com/) w podstawowej konfiguracji. W tym kursie będziesz używać Pythona w Visual Studio Code, więc warto dowiedzieć się, jak [używać Pythona w Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Poznaj lepiej Pythona, przerabiając ten zestaw [modułów edukacyjnych](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Konfiguracja Pythona w Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknij powyższy obraz, aby obejrzeć film o korzystaniu z Pythona w VS Code.

3. **Zainstaluj Scikit-learn**, postępując zgodnie z [tymi instrukcjami](https://scikit-learn.org/stable/install.html). Ponieważ musisz używać Pythona 3, zalecamy skorzystanie ze środowiska wirtualnego. Uwaga: jeśli instalujesz tę bibliotekę na komputerze Mac z układem M1, na stronie, do której prowadzi powyższy link, znajdziesz specjalne instrukcje.

1. **Zainstaluj Jupyter Notebook**. Musisz [zainstalować pakiet Jupyter](https://pypi.org/project/jupyter/).

## Środowisko do tworzenia rozwiązań ML

Będziesz używać **notatników** do tworzenia kodu w Pythonie i budowania modeli uczenia maszynowego. Ten typ pliku jest powszechnie używany przez specjalistów ds. nauki o danych. Można go rozpoznać po przyrostku lub rozszerzeniu `.ipynb`.

Notatniki to interaktywne środowisko, które pozwala programistom pisać kod, dodawać do niego notatki i tworzyć dokumentację. Jest to bardzo przydatne w projektach eksperymentalnych i badawczych.

[![Uczenie maszynowe dla początkujących — skonfiguruj notatniki Jupyter, aby zacząć tworzyć modele regresji](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący, jak wykonać to ćwiczenie.

### Ćwiczenie — praca z notatnikiem

W tym folderze znajdziesz plik _notebook.ipynb_.

1. Otwórz _notebook.ipynb_ w Visual Studio Code.

   Uruchomi się serwer Jupyter z Pythonem w wersji 3 lub nowszej. W notatniku znajdziesz obszary, które można `run`, czyli fragmenty kodu. Blok kodu możesz uruchomić, klikając ikonę przypominającą przycisk odtwarzania.

1. Wybierz `md` ikonę i dodaj fragment tekstu w formacie Markdown, a następnie wpisz tekst **# Witamy w notatniku**.

   Następnie dodaj kod w Pythonie.

1. Wpisz **print('hello notebook')** w bloku kodu.
1. Kliknij strzałkę, aby uruchomić kod.

   Powinien wyświetlić się komunikat:

    ```output
    hello notebook
    ```

![VS Code z otwartym notatnikiem](../../../../translated_images/pl/notebook.4a3ee31f396b8832.webp)

Kod możesz przeplatać komentarzami, aby samodokumentować notatnik.

✅ Zastanów się przez chwilę, jak bardzo środowisko pracy programisty stron internetowych różni się od środowiska pracy specjalisty ds. nauki o danych.

## Rozpoczęcie pracy ze Scikit-learn

Skoro Python jest już skonfigurowany w Twoim lokalnym środowisku, a Ty znasz już notatniki Jupyter, pora dobrze poznać również Scikit-learn (wymawia się `sci` jak `science`). Scikit-learn udostępnia [obszerne API](https://scikit-learn.org/stable/modules/classes.html#api-ref) pomagające wykonywać zadania związane z uczeniem maszynowym.

Jak podaje [strona internetowa](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn to biblioteka uczenia maszynowego typu open source, która obsługuje uczenie nadzorowane i nienadzorowane. Udostępnia także różne narzędzia do dopasowywania modeli, wstępnego przetwarzania danych, wyboru i oceny modeli oraz wiele innych przydatnych funkcji”.

W tym kursie będziesz używać Scikit-learn i innych narzędzi do tworzenia modeli uczenia maszynowego, które wykonują zadania określane jako „tradycyjne uczenie maszynowe”. Celowo pomijamy sieci neuronowe i uczenie głębokie, ponieważ tematy te zostaną lepiej omówione w naszym przyszłym programie „AI dla początkujących”.

Scikit-learn ułatwia tworzenie modeli i ocenę ich przydatności. Biblioteka skupia się głównie na danych liczbowych i zawiera kilka gotowych zbiorów danych, które można wykorzystać jako materiały do nauki. Udostępnia również gotowe modele, które studenci mogą wypróbować. Poznajmy proces wczytywania gotowych danych i używania wbudowanego estymatora do utworzenia pierwszego modelu uczenia maszynowego w Scikit-learn na podstawie prostych danych.

## Ćwiczenie — pierwszy notatnik Scikit-learn

> Ten samouczek powstał na podstawie [przykładu regresji liniowej](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na stronie Scikit-learn.


[![Uczenie maszynowe dla początkujących — pierwszy projekt regresji liniowej w Pythonie](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film pokazujący, jak wykonać to ćwiczenie.

W pliku _notebook.ipynb_ powiązanym z tą lekcją usuń wszystkie komórki, klikając ikonę kosza.

W tej sekcji będziesz pracować z niewielkim zbiorem danych dotyczącym cukrzycy, wbudowanym w Scikit-learn do celów edukacyjnych. Wyobraź sobie, że chcesz przetestować terapię dla pacjentów z cukrzycą. Modele uczenia maszynowego mogą pomóc Ci ustalić, którzy pacjenci lepiej zareagowaliby na terapię na podstawie różnych kombinacji zmiennych. Nawet bardzo podstawowy model regresji, przedstawiony na wykresie, może pokazać informacje o zmiennych, które pomogłyby zaplanować teoretyczne badania kliniczne.

✅ Istnieje wiele rodzajów metod regresji, a wybór odpowiedniej zależy od tego, jakiej odpowiedzi szukasz. Jeśli chcesz przewidzieć prawdopodobny wzrost osoby w określonym wieku, użyjesz regresji liniowej, ponieważ szukasz **wartości liczbowej**. Jeśli chcesz ustalić, czy daną kuchnię należy uznać za wegańską, czy nie, szukasz **przypisania do kategorii** więc użyjesz regresji logistycznej. Więcej na jej temat dowiesz się później. Zastanów się nad pytaniami, które możesz zadać na podstawie danych, i nad tym, która z tych metod będzie bardziej odpowiednia.

Zaczynajmy.

### Importowanie bibliotek

W tym zadaniu zaimportujemy kilka bibliotek:

- **matplotlib**. To przydatne [narzędzie do tworzenia wykresów](https://matplotlib.org/) którego użyjemy do utworzenia wykresu liniowego.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) to przydatna biblioteka do obsługi danych liczbowych w Pythonie.
- **sklearn**. To biblioteka [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Zaimportuj kilka bibliotek, które pomogą Ci wykonać zadania.

1. Dodaj instrukcje importu, wpisując następujący kod:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Powyżej importujesz `matplotlib`, `numpy` oraz importujesz `datasets`, `linear_model` i `model_selection` z `sklearn`. `model_selection` służy do podziału danych na zbiory treningowy i testowy.

### Zbiór danych dotyczący cukrzycy

Wbudowany [zbiór danych dotyczący cukrzycy](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) zawiera 442 próbki danych dotyczących cukrzycy i 10 zmiennych cech, wśród których są:

- age: wiek w latach
- bmi: wskaźnik masy ciała
- bp: średnie ciśnienie krwi
- s1 tc: limfocyty T (rodzaj białych krwinek)

✅ Ten zbiór danych uwzględnia „płeć” jako zmienną cech istotną dla badań nad cukrzycą. Wiele zbiorów danych medycznych zawiera tego typu klasyfikację binarną. Zastanów się, w jaki sposób takie kategoryzacje mogą wykluczać niektóre grupy osób z dostępu do terapii.

Teraz wczytaj dane X i y.

> 🎓 Pamiętaj, że jest to uczenie nadzorowane, więc potrzebujemy nazwanego celu „y”.

W nowej komórce kodu wczytaj zbiór danych dotyczący cukrzycy, wywołując `load_diabetes()`. Wejście `return_X_y=True` oznacza, że `X` będzie macierzą danych, a `y` będzie celem regresji.

1. Dodaj kilka poleceń print, aby wyświetlić kształt macierzy danych i jej pierwszy element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Wynikiem jest krotka. Przypisujesz dwie pierwsze wartości krotki do zmiennych `X` i `y` odpowiednio. Dowiedz się więcej [o krotkach](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Zastanów się nad związkiem między danymi a celem regresji. Regresja liniowa przewiduje zależności między cechą X a zmienną docelową y. Czy potrafisz znaleźć [cel](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) dla zbioru danych dotyczącego cukrzycy w dokumentacji? Co pokazuje ten zbiór danych, jeśli weźmiemy pod uwagę ten cel?

2. Następnie wybierz fragment tego zbioru danych do wykreślenia, wybierając trzecią kolumnę. Możesz to zrobić za pomocą operatora `:` aby wybrać wszystkie wiersze, a następnie wybrać trzecią kolumnę za pomocą indeksu (2). Możesz też zmienić kształt danych na tablicę 2D — wymaganą do tworzenia wykresów — za pomocą `reshape(n_rows, n_columns)`. Jeśli jeden z parametrów ma wartość -1, odpowiedni wymiar zostanie obliczony automatycznie.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ W każdej chwili możesz wyświetlić dane, aby sprawdzić ich kształt.

3. Teraz, gdy dane są gotowe do wykreślenia, możesz sprawdzić, czy maszyna potrafi wyznaczyć logiczny podział między liczbami w tym zbiorze. W tym celu podziel zarówno dane (X) jak i cel (y) na zbiory testowy i treningowy. Scikit-learn umożliwia to w prosty sposób; możesz podzielić dane testowe w wybranym miejscu.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Teraz możesz wytrenować swój model! Wczytaj model regresji liniowej i wytrenuj go przy użyciu treningowych zbiorów X i y za pomocą `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` to funkcja, którą spotkasz w wielu bibliotekach ML, takich jak TensorFlow

5. Następnie utwórz predykcję na podstawie danych testowych za pomocą funkcji `predict()`. Posłuży ona do narysowania linii między grupami danych

    ```python
    y_pred = model.predict(X_test)
    ```

6. Teraz pora przedstawić dane na wykresie. Matplotlib to bardzo przydatne narzędzie do tego zadania. Utwórz wykres punktowy wszystkich testowych danych X i y, a następnie użyj predykcji, aby narysować linię w najodpowiedniejszym miejscu między grupami danych wyznaczonymi przez model.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![wykres punktowy przedstawiający punkty danych dotyczące cukrzycy](../../../../translated_images/pl/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Zastanów się, co tu się dzieje. Prosta linia przebiega przez wiele małych punktów danych, ale co dokładnie robi? Czy widzisz, jak można użyć tej linii, aby przewidzieć, gdzie względem osi y na wykresie powinien znaleźć się nowy, wcześniej niewidziany punkt danych? Spróbuj opisać praktyczne zastosowanie tego modelu.

Gratulacje! Utworzono pierwszy model regresji liniowej, wygenerowano za jego pomocą predykcję i przedstawiono ją na wykresie!

---
## 🚀Wyzwanie

Narysuj wykres innej zmiennej z tego zbioru danych. Wskazówka: edytuj ten wiersz: `X = X[:,2]`. Biorąc pod uwagę cel tego zbioru danych, czego możesz się dowiedzieć o postępie cukrzycy jako choroby?
## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Powtórka i samodzielna nauka

W tym samouczku pracowałeś z prostą regresją liniową, a nie z regresją jednowymiarową ani wielokrotną. Przeczytaj o różnicach między tymi metodami lub obejrzyj [ten film](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Przeczytaj więcej o pojęciu regresji i zastanów się, na jakie rodzaje pytań można odpowiedzieć za pomocą tej techniki. Skorzystaj z tego [samouczka](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) aby pogłębić swoją wiedzę.

## Zadanie

[Inny zbiór danych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->