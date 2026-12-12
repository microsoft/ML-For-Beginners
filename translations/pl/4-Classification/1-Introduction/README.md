# Wprowadzenie do klasyfikacji

W tych czterech lekcjach poznasz jeden z podstawowych obszarów klasycznego uczenia maszynowego — _klasyfikację_. Pokażemy, jak stosować różne algorytmy klasyfikacji na zbiorze danych dotyczącym wspaniałych kuchni Azji i Indii. Mamy nadzieję, że apetyt dopisuje!

![tylko szczypta!](../../../../translated_images/pl/pinch.1b035ec9ba7e0d40.webp)

> Świętuj kuchnie całej Azji w tych lekcjach! Obraz autorstwa [Jen Looper](https://twitter.com/jenlooper)

Klasyfikacja jest formą [uczenia nadzorowanego](https://wikipedia.org/wiki/Supervised_learning) mającą wiele wspólnego z metodami regresji. Jeśli uczenie maszynowe polega na przewidywaniu wartości lub nazw na podstawie zbiorów danych, klasyfikacja zazwyczaj dzieli się na dwie kategorie: _klasyfikację binarną_ i _klasyfikację wieloklasową_.

[![Wprowadzenie do klasyfikacji](https://img.youtube.com/vi/eg8DJYwdMyg/0.jpg)](https://youtu.be/eg8DJYwdMyg "Introduction to classification")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film: John Guttag z MIT przedstawia klasyfikację

Pamiętaj:

- **Regresja liniowa** pomogła Ci przewidywać zależności między zmiennymi i dokładnie określać, gdzie względem tej linii znajdzie się nowy punkt danych. Dzięki temu można było na przykład przewidzieć, _jaka będzie cena dyni we wrześniu, a jaka w grudniu_, na przykład.
- **Regresja logistyczna** pomogła Ci odkrywać „kategorie binarne”: przy tej cenie _czy ta dynia jest pomarańczowa, czy nie_?

Klasyfikacja wykorzystuje różne algorytmy, aby określić inne sposoby wyznaczania etykiety lub klasy punktu danych. Przyjrzyjmy się danym o kuchniach i sprawdźmy, czy na podstawie grupy składników możemy ustalić, z jakiej kuchni pochodzą.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/19)

> ### [Ta lekcja jest dostępna w języku R!](../../../../4-Classification/1-Introduction/solution/R/lesson_10.html)

### Wprowadzenie

Klasyfikacja to jedno z podstawowych zadań badaczy uczenia maszynowego i analityków danych. Od prostej klasyfikacji wartości binarnej („czy ten e-mail to spam, czy nie?”)po złożoną klasyfikację i segmentację obrazów z użyciem widzenia komputerowego — zawsze warto móc porządkować dane w klasy i zadawać im pytania.

Mówiąc bardziej naukowo, metoda klasyfikacji tworzy model predykcyjny, który pozwala odwzorować zależność między zmiennymi wejściowymi a wyjściowymi.

![klasyfikacja binarna a wieloklasowa](../../../../translated_images/pl/binary-multiclass.b56d0c86c81105a6.webp)

> Problemy binarne i wieloklasowe, z którymi mierzą się algorytmy klasyfikacji. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper)

Zanim zaczniemy oczyszczać i wizualizować dane oraz przygotowywać je do zadań uczenia maszynowego, poznajmy różne sposoby wykorzystania uczenia maszynowego do klasyfikowania danych.

Wywodząca się ze [statystyki](https://wikipedia.org/wiki/Statistical_classification)klasyfikacja z użyciem klasycznego uczenia maszynowego wykorzystuje cechy, takie jak `smoker`, `weight`oraz `age` aby określić _prawdopodobieństwo zachorowania na chorobę X_. Podobnie jak w przypadku poznanych wcześniej ćwiczeń z regresji, jest to metoda uczenia nadzorowanego: dane mają etykiety, których algorytmy uczenia maszynowego używają do klasyfikowania i przewidywania klas (lub „cech”) zbioru danych oraz przypisywania ich do grupy lub wyniku.

✅ Zastanów się przez chwilę nad zbiorem danych dotyczącym kuchni. Na jakie pytanie mogłaby odpowiedzieć wieloklasowa klasyfikacja? A na jakie binarna? A gdyby chcieć ustalić, czy w danej kuchni prawdopodobnie używa się kozieradki? Albo sprawdzić, czy z torby pełnej anyżu gwiazdkowego, karczochów, kalafiora i chrzanu dałoby się przygotować typowe danie kuchni indyjskiej?

[![Szalone tajemnicze koszyki](https://img.youtube.com/vi/GuTeDbaNoEU/0.jpg)](https://youtu.be/GuTeDbaNoEU "Crazy mystery baskets")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film. Cały pomysł programu „Chopped” opiera się na „tajemniczym koszyku”, z którego kucharze muszą przygotować potrawę z losowo wybranych składników. Z pewnością model uczenia maszynowego mógłby im pomóc!

## Witaj, „klasyfikatorze”

Pytanie, które chcemy zadać na podstawie tego zbioru danych o kuchniach, jest w rzeczywistości **pytaniem wieloklasowym**, ponieważ mamy do wyboru kilka kuchni narodowych. Do której z tych wielu klas będą pasować dane o danej grupie składników?

Scikit-learn oferuje kilka różnych algorytmów klasyfikacji danych, zależnie od rodzaju problemu, który chcesz rozwiązać. W kolejnych dwóch lekcjach poznasz kilka z nich.

## Ćwiczenie — oczyść i zrównoważ dane

Pierwszym zadaniem przed rozpoczęciem projektu jest oczyszczenie danych i sprawdzenie, jak je **zrównoważyć** Zacznij od pustego pliku _notebook.ipynb_ w katalogu głównym tego folderu.

Najpierw zainstaluj pakiet [imblearn](https://imbalanced-learn.org/stable/). To pakiet Scikit-learn, który pomoże lepiej zrównoważyć dane (więcej o tym zadaniu dowiesz się za chwilę).

1. Aby zainstalować `imblearn`uruchom `pip install`na przykład tak:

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

1. Następnie wczytaj dane:

    ```python
    df  = pd.read_csv('../data/cuisines.csv')
    ```

   Użycie `read_csv()` spowoduje odczytanie zawartości pliku csv _cusines.csv_ i zapisanie jej w zmiennej `df`.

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

    Wynik będzie wyglądać następująco:

    ```output
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 2448 entries, 0 to 2447
    Columns: 385 entries, Unnamed: 0 to zucchini
    dtypes: int64(384), object(1)
    memory usage: 7.2+ MB
    ```

## Ćwiczenie — poznajemy kuchnie

Teraz zaczyna się ciekawsza część. Przyjrzyjmy się rozkładowi danych dla poszczególnych kuchni 

1. Narysuj wykres słupkowy danych, wywołując `barh()`:

    ```python
    df.cuisine.value_counts().plot.barh()
    ```

    ![rozkład danych według kuchni](../../../../translated_images/pl/cuisine-dist.d0cc2d551abe5c25.webp)

    There are a finite number of cuisines, but the distribution of data is uneven. You can fix that! Before doing so, explore a little more. 

1. Sprawdź, ile danych jest dostępnych dla każdej kuchni, i wyświetl te informacje:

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

## Odkrywanie składników

Teraz możesz dokładniej przyjrzeć się danym i poznać typowe składniki dla poszczególnych kuchni. Warto usunąć powtarzające się dane, które wprowadzają niejasności między kuchniami. Przyjrzyjmy się temu problemowi.

1. Utwórz funkcję `create_ingredient()` w języku Python, która utworzy ramkę danych składników. Funkcja zacznie od usunięcia nieprzydatnej kolumny i uporządkowania składników według liczby wystąpień:

    ```python
    def create_ingredient_df(df):
        ingredient_df = df.T.drop(['cuisine','Unnamed: 0']).sum(axis=1).to_frame('value')
        ingredient_df = ingredient_df[(ingredient_df.T != 0).any()]
        ingredient_df = ingredient_df.sort_values(by='value', ascending=False,
        inplace=False)
        return ingredient_df
    ```

   Teraz możesz użyć tej funkcji, aby sprawdzić dziesięć najpopularniejszych składników w każdej kuchni.

1. Wywołaj `create_ingredient()` i narysuj wykres, wywołując `barh()`:

    ```python
    thai_ingredient_df = create_ingredient_df(thai_df)
    thai_ingredient_df.head(10).plot.barh()
    ```

    ![tajskie](../../../../translated_images/pl/thai.0269dbab2e78bd38.webp)

1. Zrób to samo dla danych dotyczących kuchni japońskiej:

    ```python
    japanese_ingredient_df = create_ingredient_df(japanese_df)
    japanese_ingredient_df.head(10).plot.barh()
    ```

    ![japońskie](../../../../translated_images/pl/japanese.30260486f2a05c46.webp)

1. Teraz składniki kuchni chińskiej:

    ```python
    chinese_ingredient_df = create_ingredient_df(chinese_df)
    chinese_ingredient_df.head(10).plot.barh()
    ```

    ![chińskie](../../../../translated_images/pl/chinese.e62cafa5309f111a.webp)

1. Narysuj wykres składników kuchni indyjskiej:

    ```python
    indian_ingredient_df = create_ingredient_df(indian_df)
    indian_ingredient_df.head(10).plot.barh()
    ```

    ![indyjskie](../../../../translated_images/pl/indian.2c4292002af1a1f9.webp)

1. Na koniec narysuj wykres składników kuchni koreańskiej:

    ```python
    korean_ingredient_df = create_ingredient_df(korean_df)
    korean_ingredient_df.head(10).plot.barh()
    ```

    ![koreańskie](../../../../translated_images/pl/korean.4a4f0274f3d9805a.webp)

1. Teraz usuń najczęściej występujące składniki, które wprowadzają niejasności między poszczególnymi kuchniami, wywołując `drop()`: 

   Wszyscy lubią ryż, czosnek i imbir!

    ```python
    feature_df= df.drop(['cuisine','Unnamed: 0','rice','garlic','ginger'], axis=1)
    labels_df = df.cuisine #.unique()
    feature_df.head()
    ```

## Zrównoważ zbiór danych

Teraz, gdy dane są już oczyszczone, użyj [SMOTE](https://imbalanced-learn.org/dev/references/generated/imblearn.over_sampling.SMOTE.html) — „techniki nadpróbkowania mniejszości syntetycznymi próbkami” — aby je zrównoważyć.

To tylko demonstracja: zapiszemy oczyszczone, oryginalne dane, a nie te syntetyczne próbki. W kolejnych lekcjach najpierw podziel dane, a następnie zastosuj SMOTE wyłącznie do zbioru treningowego. Resampling przed podziałem powoduje wyciek informacji między próbkami treningowymi i testowymi oraz może zawyżyć wyniki oceny. Zbiór testowy powinien zawierać wyłącznie oryginalne próbki z naturalnym rozkładem klas. W przypadku walidacji krzyżowej użyj `imblearn` potoku, aby SMOTE działało wyłącznie wewnątrz każdego folda treningowego.

1. Wywołaj `fit_resample()`, a ta strategia wygeneruje nowe próbki przez interpolację.

    ```python
    oversample = SMOTE()
    transformed_feature_df, transformed_label_df = oversample.fit_resample(feature_df, labels_df)
    ```

    Zrównoważenie danych pozwoli uzyskać lepsze wyniki klasyfikacji. Rozważmy klasyfikację binarną. Jeśli większość danych należy do jednej klasy, model uczenia maszynowego będzie częściej przewidywać tę klasę po prostu dlatego, że ma dla niej więcej danych. Zrównoważenie danych pomaga skorygować ten rozkład i usunąć nierównowagę. 

1. Teraz możesz sprawdzić liczebność etykiet dla poszczególnych składników:

    ```python
    print(f'new label count: {transformed_label_df.value_counts()}')
    print(f'old label count: {df.cuisine.value_counts()}')
    ```

    Wynik wygląda następująco:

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

    Dane są czyste i zrównoważone — i bardzo smaczne! 

1. Na koniec połącz oryginalne etykiety z oczyszczonymi cechami, zachowując niezrównoważone dane na potrzeby kolejnych lekcji:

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

Ten program nauczania zawiera kilka interesujących zbiorów danych. Przejrzyj `data` foldery i sprawdź, czy któryś zawiera zbiory danych odpowiednie do klasyfikacji binarnej lub wieloklasowej. Jakie pytania zadasz na podstawie tych danych?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/20)

## Powtórka i samodzielna nauka

Poznaj interfejs API SMOTE. Do jakich zastosowań najlepiej się nadaje? Jakie problemy rozwiązuje?

## Zadanie 

[Poznaj metody klasyfikacji](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->