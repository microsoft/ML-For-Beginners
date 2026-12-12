# Pierwsze kroki z Pythonem i Scikit-learn przy tworzeniu modeli regresji

![Podsumowanie regresji w formie notatki wizualnej](../../../../translated_images/pl/ml-regression.4e4f70e3b3ed446e.webp)

> Notatka wizualna autorstwa [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Ta lekcja jest dostępna w języku R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Wprowadzenie

W tych czterech lekcjach dowiesz się, jak tworzyć modele regresji. Za chwilę omówimy, do czego służą. Zanim jednak zaczniesz, upewnij się, że masz odpowiednie narzędzia, aby rozpocząć pracę!

W tej lekcji dowiesz się, jak:

- Skonfigurować komputer do lokalnych zadań uczenia maszynowego.
- Pracować z notatnikami Jupyter.
- Korzystać z Scikit-learn, w tym zainstalować tę bibliotekę.
- Poznać regresję liniową w ramach praktycznego ćwiczenia.

## Instalacja i konfiguracja

[![Uczenie maszynowe dla początkujących — przygotuj narzędzia do tworzenia modeli uczenia maszynowego](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film, w którym pokazano konfigurację komputera do uczenia maszynowego.

1. **Zainstaluj Pythona**. Upewnij się, że [Python](https://www.python.org/downloads/) jest zainstalowany na Twoim komputerze. Będziesz używać Pythona do wielu zadań związanych z analizą danych i uczeniem maszynowym. Większość systemów komputerowych ma już zainstalowanego Pythona. Dostępne są również przydatne [zestawy narzędzi do programowania w Pythonie](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) które ułatwiają konfigurację niektórym użytkownikom.

   Niektóre zastosowania Pythona wymagają jednak określonej wersji oprogramowania, a inne — innej. Dlatego warto pracować w [środowisku wirtualnym](https://docs.python.org/3/library/venv.html).

2. **Zainstaluj Visual Studio Code**. Upewnij się, że na komputerze jest zainstalowany Visual Studio Code. Postępuj zgodnie z instrukcjami, aby [zainstalować Visual Studio Code](https://code.visualstudio.com/) w podstawowej konfiguracji. W tym kursie będziesz używać Pythona w Visual Studio Code, warto więc przypomnieć sobie, jak [skonfigurować Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) do programowania w Pythonie.

   > Poznaj lepiej Pythona, wykonując ćwiczenia z tego zestawu [modułów do nauki](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Konfiguracja Pythona w Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Kliknij powyższy obraz, aby obejrzeć film o korzystaniu z Pythona w VS Code.

3. **Zainstaluj Scikit-learn**, postępując zgodnie z [tymi instrukcjami](https://scikit-learn.org/stable/install.html). Ponieważ musisz używać Pythona 3, zalecamy korzystanie ze środowiska wirtualnego. Uwaga: jeśli instalujesz tę bibliotekę na komputerze Mac z procesorem M1, na stronie podlinkowanej powyżej znajdziesz specjalne instrukcje.

1. **Zainstaluj Jupyter Notebook**. Musisz [zainstalować pakiet Jupyter](https://pypi.org/project/jupyter/).

## Środowisko do tworzenia rozwiązań uczenia maszynowego

Będziesz używać **notatników** do tworzenia kodu w Pythonie i budowania modeli uczenia maszynowego. Ten typ plików jest powszechnie używany przez analityków danych i można go rozpoznać po przyrostku lub rozszerzeniu `.ipynb`.

Notatniki to interaktywne środowisko, które pozwala programistom pisać kod, dodawać do niego notatki i dokumentować go — co jest bardzo przydatne w projektach eksperymentalnych i badawczych.

[![Uczenie maszynowe dla początkujących — skonfiguruj notatniki Jupyter i zacznij tworzyć modele regresji](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film z instrukcjami do tego ćwiczenia.

### Ćwiczenie — praca z notatnikiem

W tym folderze znajdziesz plik _notebook.ipynb_.

1. Otwórz _notebook.ipynb_ w Visual Studio Code.

   Uruchomi się serwer Jupyter z Pythonem w wersji 3 lub nowszej. W notatniku znajdziesz obszary, które można `run`, czyli fragmenty kodu. Możesz uruchomić blok kodu, klikając ikonę przypominającą przycisk odtwarzania.

1. Wybierz `md` ikonę i dodaj trochę tekstu Markdown, a następnie wpisz poniższy tekst **# Witamy w notatniku**.

   Następnie dodaj kod w Pythonie.

1. Wpisz **print('hello notebook')** w bloku kodu.
1. Kliknij strzałkę, aby uruchomić kod.

   Powinien zostać wyświetlony komunikat:

    ```output
    hello notebook
    ```

![VS Code z otwartym notatnikiem](../../../../translated_images/pl/notebook.4a3ee31f396b8832.webp)

Możesz przeplatać kod komentarzami, aby udokumentować notatnik.

✅ Zastanów się przez chwilę, czym różni się środowisko pracy programisty stron internetowych od środowiska pracy analityka danych.

## Pierwsze kroki ze Scikit-learn

Skoro Python jest już skonfigurowany w Twoim lokalnym środowisku i potrafisz korzystać z notatników Jupyter, czas równie dobrze poznać Scikit-learn (wymawiaj `sci` jak `science`). Scikit-learn oferuje [rozbudowane API](https://scikit-learn.org/stable/modules/classes.html#api-ref) pomagające wykonywać zadania związane z uczeniem maszynowym.

Jak podaje ich [strona internetowa](https://scikit-learn.org/stable/getting_started.html), „Scikit-learn to biblioteka uczenia maszynowego typu open source, która obsługuje uczenie nadzorowane i nienadzorowane. Udostępnia również różne narzędzia do dopasowywania modeli, przetwarzania wstępnego danych, wyboru i oceny modeli oraz wiele innych funkcji”.

W tym kursie będziesz używać Scikit-learn i innych narzędzi do tworzenia modeli uczenia maszynowego, które wykonują zadania określane jako „tradycyjne uczenie maszynowe”. Celowo pomijamy sieci neuronowe i uczenie głębokie, ponieważ zostaną one omówione dokładniej w naszym nadchodzącym programie nauczania „AI dla początkujących”.

Scikit-learn ułatwia tworzenie modeli i ocenianie ich przydatności. Biblioteka ta koncentruje się przede wszystkim na danych liczbowych i zawiera kilka gotowych zestawów danych, które można wykorzystać do nauki. Udostępnia także gotowe modele, z których mogą korzystać uczniowie. Przyjrzyjmy się procesowi wczytywania gotowych danych i używania wbudowanego estymatora do utworzenia pierwszego modelu uczenia maszynowego w Scikit-learn na podstawie prostych danych.

## Ćwiczenie — Twój pierwszy notatnik Scikit-learn

> Ten samouczek powstał na podstawie [przykładu regresji liniowej](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) na stronie Scikit-learn.


[![Uczenie maszynowe dla początkujących — pierwszy projekt regresji liniowej w Pythonie](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film z instrukcjami do tego ćwiczenia.

W pliku _notebook.ipynb_ powiązanym z tą lekcją usuń wszystkie komórki, klikając ikonę kosza.

W tej części będziesz pracować z niewielkim zestawem danych dotyczącym cukrzycy, wbudowanym w Scikit-learn do celów edukacyjnych. Wyobraź sobie, że chcesz przetestować metodę leczenia pacjentów z cukrzycą. Modele uczenia maszynowego mogą pomóc określić, którzy pacjenci lepiej zareagują na leczenie, na podstawie kombinacji zmiennych. Nawet bardzo prosty model regresji, przedstawiony na wykresie, może ujawnić informacje o zmiennych, które pomogą zaplanować teoretyczne badania kliniczne.

✅ Istnieje wiele rodzajów metod regresji, a wybór zależy od tego, jakiej odpowiedzi szukasz. Jeśli chcesz przewidzieć prawdopodobny wzrost osoby w określonym wieku, zastosujesz regresję liniową, ponieważ szukasz **wartości liczbowej**. Jeśli chcesz ustalić, czy daną potrawę należy uznać za wegańską, czy nie, szukasz **przypisania do kategorii** więc zastosujesz regresję logistyczną. Więcej o regresji logistycznej dowiesz się później. Zastanów się nad pytaniami, które możesz zadać, analizując dane, i nad tym, która z tych metod będzie odpowiedniejsza.

Zacznijmy pracę nad tym zadaniem.

### Importowanie bibliotek

W tym zadaniu zaimportujemy kilka bibliotek:

- **matplotlib**. To przydatne [narzędzie do tworzenia wykresów](https://matplotlib.org/) którego użyjemy do utworzenia wykresu liniowego.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) to przydatna biblioteka do obsługi danych liczbowych w Pythonie.
- **sklearn**. To [biblioteka Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Zaimportuj kilka bibliotek, które pomogą Ci wykonać zadania.

1. Dodaj importy, wpisując poniższy kod:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Powyżej importujesz `matplotlib`, `numpy` oraz importujesz `datasets`, `linear_model` i `model_selection` z `sklearn`. `model_selection` służy do podziału danych na zbiory treningowe i testowe.

### Zestaw danych dotyczących cukrzycy

Wbudowany [zestaw danych dotyczących cukrzycy](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) zawiera 442 próbki dotyczące cukrzycy i 10 zmiennych cech, w tym:

- age: wiek w latach
- bmi: wskaźnik masy ciała
- bp: średnie ciśnienie krwi
- s1 tc: limfocyty T (rodzaj białych krwinek)

✅ Ten zestaw danych uwzględnia „płeć” jako zmienną cechy istotną w badaniach nad cukrzycą. Wiele zbiorów danych medycznych zawiera tego rodzaju klasyfikację binarną. Zastanów się, w jaki sposób takie kategoryzacje mogą wykluczać niektóre grupy populacji z dostępu do leczenia.

Teraz wczytaj dane X i y.

> 🎓 Pamiętaj, że jest to uczenie nadzorowane, dlatego potrzebujemy oznaczonego celu „y”.

W nowej komórce kodu wczytaj zestaw danych dotyczących cukrzycy, wywołując `load_diabetes()`. Dane wejściowe `return_X_y=True` oznacza, że `X` będzie macierzą danych, a `y` będzie celem regresji.

1. Dodaj kilka poleceń print, aby wyświetlić kształt macierzy danych i jej pierwszy element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Odpowiedzią jest krotka. Przypisujesz dwie pierwsze wartości tej krotki do `X` i `y` odpowiednio. Dowiedz się więcej [o krotkach](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Zastanów się nad zależnością między danymi a celem regresji. Regresja liniowa przewiduje zależności między cechą X a zmienną docelową y. Czy w dokumentacji możesz znaleźć [zmienną docelową](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) dla zestawu danych dotyczących cukrzycy? Co pokazuje ten zestaw danych, jeśli weźmiemy pod uwagę tę zmienną docelową?

2. Następnie wybierz część tego zestawu danych do przedstawienia na wykresie, wybierając trzecią kolumnę. Możesz to zrobić za pomocą operatora `:` aby wybrać wszystkie wiersze, a następnie wybrać trzecią kolumnę za pomocą indeksu (2). Możesz też zmienić kształt danych na tablicę dwuwymiarową — wymaganą do tworzenia wykresów — używając `reshape(n_rows, n_columns)`. Jeśli jeden z parametrów ma wartość -1, odpowiadający mu wymiar zostanie obliczony automatycznie.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ W dowolnej chwili wyświetl dane, aby sprawdzić ich kształt.

3. Teraz, gdy masz już dane gotowe do przedstawienia na wykresie, sprawdź, czy maszyna może pomóc wyznaczyć logiczny podział między liczbami w tym zestawie danych. W tym celu musisz podzielić zarówno dane (X) jak i zmienną docelową (y) na zbiory testowe i treningowe. Scikit-learn umożliwia to w prosty sposób; możesz podzielić dane testowe w wybranym miejscu.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Teraz możesz już trenować swój model! Wczytaj model regresji liniowej i wytrenuj go przy użyciu treningowych zbiorów X i y, korzystając z `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` to funkcja, którą spotkasz w wielu bibliotekach uczenia maszynowego, takich jak TensorFlow

5. Następnie utwórz prognozę na podstawie danych testowych, używając funkcji `predict()`. Posłuży ona do narysowania linii między grupami danych

    ```python
    y_pred = model.predict(X_test)
    ```

6. Teraz czas przedstawić dane na wykresie. Matplotlib to bardzo przydatne narzędzie do tego zadania. Utwórz wykres punktowy wszystkich testowych danych X i y, a następnie wykorzystaj prognozę, aby narysować linię w najbardziej odpowiednim miejscu, między grupami danych wyznaczonymi przez model.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![wykres punktowy przedstawiający punkty danych dotyczące cukrzycy](../../../../translated_images/pl/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Zastanów się, co się tutaj dzieje. Prosta linia przebiega przez wiele małych punktów danych — ale co dokładnie oznacza? Czy widzisz, jak można wykorzystać tę linię do przewidzenia, gdzie na wykresie znajdzie się nowy, wcześniej niewidziany punkt danych, względem osi y? Spróbuj opisać praktyczne zastosowanie tego modelu.

Gratulacje! Udało Ci się zbudować pierwszy model regresji liniowej, utworzyć za jego pomocą prognozę i przedstawić ją na wykresie!

---
## 🚀Wyzwanie

Przedstaw na wykresie inną zmienną z tego zestawu danych. Wskazówka: zmień ten wiersz: `X = X[:,2]`. Biorąc pod uwagę zmienną docelową tego zestawu danych, co możesz odkryć na temat postępu cukrzycy?
## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Powtórka i samodzielna nauka

W tym samouczku pracowałeś z prostą regresją liniową, a nie regresją jednowymiarową ani wielokrotną. Przeczytaj o różnicach między tymi metodami lub obejrzyj [ten film](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Przeczytaj więcej o koncepcji regresji i zastanów się, na jakie pytania można odpowiedzieć za pomocą tej techniki. Skorzystaj z tego [samouczka](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) aby pogłębić swoją wiedzę.

## Zadanie

[Inny zbiór danych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->