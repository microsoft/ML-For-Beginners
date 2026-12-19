# Wprowadzenie do klasyfikacji

W tych czterech lekcjach poznasz jeden z podstawowych obszarów klasycznego uczenia maszynowego — _klasyfikację_. Pokażemy, jak korzystać z różnych algorytmów klasyfikacji, używając zbioru danych o wspaniałych kuchniach Azji i Indii. Mamy nadzieję, że zgłodnieliście!

![tylko szczypta!](../../../../translated_images/pl/pinch.1b035ec9ba7e0d40.webp)

> Świętuj kuchnie całej Azji w tych lekcjach! Obraz autorstwa [Jen Looper](https://twitter.com/jenlooper)

Klasyfikacja jest formą [uczenia nadzorowanego](https://wikipedia.org/wiki/Supervised_learning) mającą wiele wspólnego z technikami regresji. Jeśli uczenie maszynowe polega na przewidywaniu wartości lub nazw na podstawie zbiorów danych, klasyfikacja zazwyczaj dzieli się na dwie kategorie: _klasyfikację binarną_ oraz _klasyfikację wieloklasową_.

[![Wprowadzenie do klasyfikacji](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: John Guttag z MIT przedstawia klasyfikację

Pamiętaj:

- **Regresja liniowa** pomogła ci przewidywać zależności między zmiennymi i dokładnie określać, gdzie względem tej linii znajdzie się nowy punkt danych. Można więc na przykład przewidzieć, _ile będzie kosztować dynia we wrześniu, a ile w grudniu_, na przykład.
- **Regresja logistyczna** pomogła ci odkryć „kategorie binarne”: przy danym poziomie cenowym, _czy ta dynia jest pomarańczowa, czy nie_?

Klasyfikacja wykorzystuje różne algorytmy do określania etykiety lub klasy punktu danych. Przyjrzyjmy się tym danym o kuchniach i sprawdźmy, czy na podstawie grupy składników możemy ustalić, z jakiej kuchni pochodzą.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ta lekcja jest dostępna w języku R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Wprowadzenie

Klasyfikacja jest jednym z podstawowych zadań badacza uczenia maszynowego i analityka danych. Od prostej klasyfikacji wartości binarnej („czy ta wiadomość e-mail to spam, czy nie?”), po złożoną klasyfikację i segmentację obrazów z wykorzystaniem wizji komputerowej — umiejętność porządkowania danych w klasy i zadawania im pytań jest zawsze przydatna.

Mówiąc bardziej naukowo, metoda klasyfikacji tworzy model predykcyjny, który pozwala odwzorować zależność między zmiennymi wejściowymi a wyjściowymi.

![klasyfikacja binarna a wieloklasowa](../../../../translated_images/pl/binary-multiclass.b56d0c86c81105a6.webp)

> Problemy klasyfikacji binarnej i wieloklasowej rozwiązywane przez algorytmy klasyfikacji. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

Zanim zaczniemy czyścić i wizualizować dane oraz przygotowywać je do zadań uczenia maszynowego, poznajmy różne sposoby wykorzystania uczenia maszynowego do klasyfikowania danych.

Wywodząca się ze [statystyki](https://wikipedia.org/wiki/Statistical_classification), klasyfikacja w klasycznym uczeniu maszynowym wykorzystuje cechy, takie jak `smoker`, `weight`, oraz `age` do określania _prawdopodobieństwa zachorowania na chorobę X_. Podobnie jak w poznanych wcześniej ćwiczeniach z regresji, jest to technika uczenia nadzorowanego: dane są oznaczone etykietami, których algorytmy uczenia maszynowego używają do klasyfikowania i przewidywania klas (lub „cech”) zbioru danych i przypisywania ich do grupy lub wyniku.

✅ Zastanów się przez chwilę nad zbiorem danych o kuchniach. Na jakie pytanie mógłby odpowiedzieć model wieloklasowy? A na jakie model binarny? A co, jeśli chcesz ustalić, czy w danej kuchni prawdopodobnie używa się kozieradki? Albo sprawdzić, czy z torby pełnej anyżu gwiazdkowego, karczochów, kalafiora i chrzanu da się przygotować typowe danie indyjskie?

[![Szalony kosz pełen tajemnic](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film. Cała koncepcja programu „Chopped” opiera się na „tajemniczym koszu”, z którego kucharze muszą przygotować danie z losowo wybranych składników. Z pewnością model uczenia maszynowego by im pomógł!

## Poznajmy „klasyfikator”

Pytanie, które chcemy zadać na podstawie tego zbioru danych o kuchniach, jest w rzeczywistości pytaniem **wieloklasowym**, ponieważ mamy do wyboru kilka kuchni narodowych. Do której z tych wielu klas będzie pasować zbiór składników?

Scikit-learn oferuje kilka różnych algorytmów klasyfikowania danych, zależnie od rodzaju problemu, który chcesz rozwiązać. W kolejnych dwóch lekcjach poznasz kilka z tych algorytmów.

## Ćwiczenie — oczyść i zrównoważ dane

Pierwszym zadaniem przed rozpoczęciem projektu jest oczyszczenie danych i sprawdzenie, jak je **zrównoważyć** . Zacznij od pustego pliku _notebook.ipynb_ w katalogu głównym tego folderu.

Najpierw zainstaluj [imblearn](https://imbalanced-learn.org/stable/). To pakiet Scikit-learn, który pozwoli lepiej zrównoważyć dane (o tym zadaniu dowiesz się więcej za chwilę).

1. Aby zainstalować `imblearn`, uruchom `pip install`, na przykład:

    ```python
    pip install imblearn
    ```

1. Zaimportuj pakiety potrzebne do wczytania i wizualizacji danych, a także zaimportuj `SMOTE` z `imblearn`.

    ```python
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import numpy as np
    from imblearn.over_sampling import SMOTE
    ```

    Teraz możesz wczytać dane.

1. Następnie zaimportuj dane:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Używając `read_csv()` wczytasz zawartość pliku csv _cusines.csv_ i umieścisz ją w zmiennej `df`.

1. Sprawdź kształt danych:

    ```python
    df.head()
    ```

   Pierwsze pięć wierszy wygląda tak:

    ```output
    |     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
    | --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
    | 0   | 65         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 1   | 66         | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 2   | 67         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 3   | 68         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
    | 4   | 69         | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
    ```

1. Uzyskaj informacje o tych danych, wywołując `info()`:

    ```python
    df.info()
    ```

    Wynik wygląda tak:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Ćwiczenie — poznaj kuchnie

Teraz zaczyna się ciekawsza część. Sprawdźmy rozkład danych dla poszczególnych kuchni 

1. Narysuj wykres słupkowy danych, wywołując `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![rozkład danych o kuchniach](../../../../translated_images/pl/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Sprawdź, ile danych jest dostępnych dla każdej kuchni, i wyświetl wyniki:

    ```python
    thai_df = df[(df.cuisine == "thai")]
    japanese_df = df[(df.cuisine == "japanese")]
    chinese_df = df[(df.cuisine == "chinese")]
    indian_df = df[(df.cuisine == "indian")]
    korean_df = df[(df.cuisine == "korean")]
    
    print(f'thai df: {thai_df.shape}')
    print(f'japanese df: {japanese_df.shape}')
    print(f'chinese df: {chinese_df.shape}')
    print(f'indian df: {indian_df.shape}')
    print(f'korean df: {korean_df.shape}')
    ```

    wynik wygląda następująco:

    ```output
    thai df: (289, 385)
    japanese df: (320, 385)
    chinese df: (442, 385)
    indian df: (598, 385)
    korean df: (799, 385)
    ```

## Poznaj składniki

Teraz możesz dokładniej przyjrzeć się danym i poznać typowe składniki używane w poszczególnych kuchniach. Warto usunąć powtarzające się dane, które utrudniają rozróżnianie kuchni, więc przyjrzyjmy się temu problemowi.

1. Utwórz funkcję `create_ingredient()` w języku Python, aby utworzyć ramkę danych ze składnikami. Funkcja zacznie od usunięcia nieprzydatnej kolumny i uporządkuje składniki według liczby wystąpień:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Teraz możesz użyć tej funkcji, aby poznać dziesięć najpopularniejszych składników w każdej kuchni.

1. Wywołaj `create_ingredient()` i narysuj wykres, wywołując `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tajska](../../../../translated_images/pl/thai.0269dbab2e78bd38.webp)

1. Zrób to samo dla danych o kuchni japońskiej:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japońska](../../../../translated_images/pl/japanese.30260486f2a05c46.webp)

1. Teraz składniki kuchni chińskiej:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chińska](../../../../translated_images/pl/chinese.e62cafa5309f111a.webp)

1. Narysuj wykres składników kuchni indyjskiej:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indyjska](../../../../translated_images/pl/indian.2c4292002af1a1f9.webp)

1. Na koniec narysuj wykres składników kuchni koreańskiej:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreańska](../../../../translated_images/pl/korean.4a4f0274f3d9805a.webp)

1. Teraz usuń najczęściej występujące składniki, które utrudniają rozróżnianie poszczególnych kuchni, wywołując `drop()`: 

   Wszyscy uwielbiają ryż, czosnek i imbir!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Zrównoważ zbiór danych

Po oczyszczeniu danych użyj [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — „Synthetic Minority Over-sampling Technique” (techniki nadpróbkowania klas mniejszościowych) — aby je zrównoważyć.

To tylko demonstracja: zapiszemy oczyszczone dane źródłowe, a nie te syntetyczne próbki. W kolejnych lekcjach najpierw podziel dane, a następnie zastosuj SMOTE wyłącznie do zbioru treningowego. Ponowne próbkowanie przed podziałem powoduje przeciek informacji między próbkami treningowymi i testowymi oraz może zawyżyć wyniki oceny. Zbiór testowy powinien zawierać wyłącznie oryginalne próbki o naturalnym rozkładzie klas. Przy walidacji krzyżowej użyj `imblearn` potoku, aby SMOTE był uruchamiany wyłącznie wewnątrz każdego podziału treningowego.

1. Wywołaj `fit_resample()`, ta strategia generuje nowe próbki przez interpolację.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Zrównoważenie danych pozwoli uzyskać lepsze wyniki klasyfikacji. Pomyśl o klasyfikacji binarnej. Jeśli większość danych należy do jednej klasy, model uczenia maszynowego będzie częściej przewidywał tę klasę po prostu dlatego, że jest dla niej więcej danych. Zrównoważenie danych pomaga skorygować ich rozkład i usunąć tę nierównowagę. 

1. Teraz możesz sprawdzić liczbę etykiet dla każdego składnika:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Wynik wygląda tak:

    ```output
    new label count: korean      799
    chinese     799
    indian      799
    japanese    799
    thai        799
    Name: cuisine, dtype: int64
    old label count: korean      799
    indian      598
    chinese     442
    japanese    320
    thai        289
    Name: cuisine, dtype: int64
    ```

    Dane są czyste, zrównoważone i bardzo smaczne! 

1. Ostatnim krokiem jest połączenie oryginalnych etykiet z oczyszczonymi cechami i zachowanie niezrównoważonych danych na potrzeby kolejnych lekcji:

    ```python
    cleaned_df = pd.concat([labels_df,feature_df],axis=1, join='outer')
    ```

1. Możesz jeszcze raz przyjrzeć się danym, używając `cleaned_df.head()` oraz `cleaned_df.info()`. Zapisz kopię tych danych do wykorzystania w kolejnych lekcjach:

    ```python
    cleaned_df.head()
    cleaned_df.info()
    cleaned_df.to_csv("../data/cleaned_cuisines.csv")
    ```

    Ten świeży plik CSV znajdziesz teraz w głównym folderze danych.

---

## 🚀Wyzwanie

Ten program nauczania zawiera kilka interesujących zbiorów danych. Przejrzyj `data` foldery i sprawdź, czy znajdują się w nich zbiory danych odpowiednie do klasyfikacji binarnej lub wieloklasowej. Jakie pytania zadasz na podstawie tych danych?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Powtórka i samodzielna nauka

Poznaj API SMOTE. W jakich zastosowaniach sprawdza się najlepiej? Jakie problemy rozwiązuje?

## Zadanie 

[Poznaj metody klasyfikacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->