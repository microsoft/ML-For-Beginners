# Wprowadzenie do prognozowania szeregów czasowych

![Podsumowanie dotyczące szeregów czasowych w formie sketchnotki](../../../../translated_images/pl/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnotka autorstwa [Tomomi Imury](https://www.twitter.com/girlie_mac)

W tej lekcji i następnej dowiesz się nieco o prognozowaniu szeregów czasowych — interesującym i cennym obszarze wiedzy w repertuarze naukowca zajmującego się uczeniem maszynowym, który jest mniej znany niż inne tematy. Prognozowanie szeregów czasowych przypomina „kryształową kulę”: na podstawie wcześniejszych wyników zmiennej, takiej jak cena, można przewidzieć jej potencjalną przyszłą wartość.

[![Wprowadzenie do prognozowania szeregów czasowych](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film o prognozowaniu szeregów czasowych

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/41)

To użyteczna i interesująca dziedzina, mająca rzeczywistą wartość dla biznesu ze względu na bezpośrednie zastosowanie w rozwiązywaniu problemów związanych z cenami, zapasami i łańcuchem dostaw. Choć techniki głębokiego uczenia zaczęto stosować, by uzyskiwać więcej informacji i lepiej przewidywać przyszłe wyniki, prognozowanie szeregów czasowych nadal w dużym stopniu opiera się na klasycznych technikach uczenia maszynowego.

> Przydatny program nauczania Penn State dotyczący szeregów czasowych znajdziesz [tutaj](https://online.stat.psu.edu/stat510/lesson/1)

## Wprowadzenie

Załóżmy, że zarządzasz siecią inteligentnych parkomatów, które dostarczają dane o tym, jak często i jak długo są używane.

> A gdyby można było na podstawie wcześniejszych wyników parkomatu przewidzieć jego przyszłą wartość, uwzględniając prawa podaży i popytu?

Dokładne przewidzenie, kiedy należy podjąć działanie, aby osiągnąć cel, to wyzwanie, któremu można sprostać dzięki prognozowaniu szeregów czasowych. Pobieranie wyższych opłat w godzinach szczytu, gdy ludzie szukają miejsca parkingowego, nie spotkałoby się z ich aprobatą, ale byłby to pewny sposób na uzyskanie przychodów na sprzątanie ulic!

Przyjrzyjmy się niektórym algorytmom szeregów czasowych i rozpocznijmy pracę w notatniku, aby oczyścić i przygotować dane. Dane, które przeanalizujesz, pochodzą z konkursu prognozowania GEFCom2014. Obejmują 3 lata godzinowych wartości zużycia energii elektrycznej i temperatury z okresu od 2012 do 2014 roku. Na podstawie historycznych wzorców zużycia energii elektrycznej i temperatury można przewidzieć przyszłe wartości zużycia energii elektrycznej.

W tym przykładzie dowiesz się, jak prognozować o jeden krok czasowy naprzód, korzystając wyłącznie z historycznych danych o zużyciu energii. Zanim jednak zaczniesz, warto zrozumieć, co dzieje się za kulisami.

## Kilka definicji

Spotykając się z terminem „szereg czasowy”, trzeba rozumieć jego zastosowanie w kilku różnych kontekstach.

🎓 **Szereg czasowy**

W matematyce „szereg czasowy to ciąg punktów danych indeksowanych (lub uporządkowanych bądź przedstawionych na wykresie) w porządku chronologicznym. Najczęściej szereg czasowy to sekwencja zebrana w kolejnych, równoodległych punktach czasu”. Przykładem szeregu czasowego jest dzienna wartość zamknięcia indeksu [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Wykresy szeregów czasowych i modelowanie statystyczne są często wykorzystywane w przetwarzaniu sygnałów, prognozowaniu pogody, przewidywaniu trzęsień ziemi i innych dziedzinach, w których zachodzą zdarzenia, a punkty danych można nanieść na wykres w czasie.

🎓 **Analiza szeregów czasowych**

Analiza szeregów czasowych to analiza wspomnianych wyżej danych w postaci szeregów czasowych. Dane takie mogą przyjmować różne formy, w tym „przerywanego szeregu czasowego”, który pozwala wykrywać wzorce w rozwoju szeregu przed zdarzeniem zakłócającym i po nim. Rodzaj analizy potrzebnej dla szeregu czasowego zależy od charakteru danych. Same dane szeregów czasowych mogą mieć postać ciągów liczb lub znaków.

Analiza, którą należy przeprowadzić, wykorzystuje różne metody, w tym metody w dziedzinie częstotliwości i czasu, liniowe i nieliniowe, a także inne. [Dowiedz się więcej](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o wielu sposobach analizowania tego rodzaju danych.

🎓 **Prognozowanie szeregów czasowych**

Prognozowanie szeregów czasowych polega na użyciu modelu do przewidywania przyszłych wartości na podstawie wzorców widocznych w danych zebranych wcześniej. Choć do badania danych szeregów czasowych można używać modeli regresji, traktując indeksy czasu jako zmienne x na wykresie, takie dane najlepiej analizować za pomocą specjalnych rodzajów modeli.

Dane szeregów czasowych to uporządkowana lista obserwacji, w odróżnieniu od danych analizowanych za pomocą regresji liniowej. Najczęściej stosowanym modelem jest ARIMA — skrót od „Autoregressive Integrated Moving Average” (autoregresyjna zintegrowana średnia ruchoma).

[Modele ARIMA](https://online.stat.psu.edu/stat510/lesson/1/1.1) „łączą bieżącą wartość szeregu z wartościami wcześniejszymi i wcześniejszymi błędami prognoz”. Najlepiej nadają się do analizy danych w dziedzinie czasu, w której dane są uporządkowane chronologicznie.

> Istnieje kilka rodzajów modeli ARIMA. Więcej na ich temat dowiesz się [tutaj](https://people.duke.edu/~rnau/411arim.htm) i poznasz je bliżej w następnej lekcji.

W następnej lekcji zbudujesz model ARIMA, korzystając z [jednowymiarowego szeregu czasowego](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), który dotyczy jednej zmiennej zmieniającej swoją wartość w czasie. Przykładem takich danych jest [ten zbiór danych](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , w którym rejestrowane jest miesięczne stężenie CO2 w obserwatorium Mauna Loa:

|  CO2   | RokMiesiąc | Rok  | Miesiąc |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Wskaż zmienną, która zmienia się w czasie w tym zbiorze danych

## Cechy danych szeregów czasowych, które warto uwzględnić

Analizując dane szeregów czasowych, możesz zauważyć, że mają [pewne cechy](https://online.stat.psu.edu/stat510/lesson/1/1.1) które należy uwzględnić i zniwelować, aby lepiej zrozumieć widoczne w nich wzorce. Jeśli potraktujesz dane szeregów czasowych jako potencjalny „sygnał” do analizy, te cechy można uznać za „szum”. Często trzeba ograniczyć ten „szum”, kompensując niektóre z tych cech za pomocą technik statystycznych.

Oto kilka pojęć, które warto znać, aby pracować z szeregami czasowymi:

🎓 **Trendy**

Trendy definiuje się jako mierzalne wzrosty i spadki zachodzące w czasie. [Czytaj więcej](https://machinelearningmastery.com/time-series-trends-in-python). W kontekście szeregów czasowych chodzi o to, jak uwzględniać trendy w szeregu i w razie potrzeby je usuwać.

🎓 **[Sezonowość](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonowość to okresowe wahania, takie jak wzrost ruchu w okresie świątecznym, który może na przykład wpływać na sprzedaż. [Przyjrzyj się](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) temu, jak różne rodzaje wykresów przedstawiają sezonowość w danych.

🎓 **Wartości odstające**

Wartości odstające znacznie odbiegają od typowego rozrzutu danych.

🎓 **Cykl długookresowy**

Niezależnie od sezonowości dane mogą wykazywać długookresowy cykl, taki jak spowolnienie gospodarcze trwające dłużej niż rok.

🎓 **Stała wariancja**

Niektóre dane wykazują w czasie stałe wahania, takie jak zużycie energii w dzień i w nocy.

🎓 **Nagłe zmiany**

Dane mogą wykazywać nagłą zmianę, która może wymagać dalszej analizy. Na przykład nagłe zamknięcie firm z powodu COVID spowodowało zmiany w danych.

✅ Oto [przykładowy wykres szeregu czasowego](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) przedstawiający wydatki na walutę w grze w kolejnych dniach na przestrzeni kilku lat. Czy potrafisz rozpoznać w tych danych którąś z wymienionych wyżej cech?

![Wydatki na walutę w grze](../../../../translated_images/pl/currency.e7429812bfc8c608.webp)

## Ćwiczenie — rozpoczęcie pracy z danymi o zużyciu energii

Zacznijmy tworzyć model szeregu czasowego, który będzie przewidywał przyszłe zużycie energii na podstawie wcześniejszego zużycia.

> Dane w tym przykładzie pochodzą z konkursu prognozowania GEFCom2014. Obejmują 3 lata godzinowych wartości zużycia energii elektrycznej i temperatury z okresu od 2012 do 2014 roku.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli i Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond”, International Journal of Forecasting, t. 32, nr 3, s. 896–913, lipiec–wrzesień 2016.

1. W `working` folderze tej lekcji otwórz _notebook.ipynb_ plik. Zacznij od dodania bibliotek, które pomogą wczytać i zwizualizować dane

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Uwaga: korzystasz z plików z dołączonego `common` folderu, które konfigurują środowisko i obsługują pobieranie danych.

2. Następnie przejrzyj dane jako ramkę danych, wywołując `load_data()` oraz `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Widać, że są tu dwie kolumny: data i zużycie energii:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Teraz narysuj wykres danych, wywołując `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![wykres zużycia energii](../../../../translated_images/pl/energy-plot.5fdac3f397a910bc.webp)

4. Teraz narysuj wykres pierwszego tygodnia lipca 2014 roku, przekazując go jako dane wejściowe do `energy` w `[from date]: [to date]` wzorcu:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![lipiec](../../../../translated_images/pl/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

W następnej lekcji utworzysz model ARIMA, aby przygotować prognozy.

---

## 🚀Wyzwanie

Wymień wszystkie branże i obszary badań, które przychodzą Ci do głowy i w których przydatne byłoby prognozowanie szeregów czasowych. Czy potrafisz wskazać zastosowanie tych technik w sztuce? Ekonometrii? Ekologii? Handlu detalicznym? Przemyśle? Finansach? Gdzie jeszcze?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Powtórka i samodzielna nauka

Choć nie będziemy omawiać ich tutaj, sieci neuronowe bywają wykorzystywane do udoskonalania klasycznych metod prognozowania szeregów czasowych. Więcej na ich temat przeczytasz [w tym artykule](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadanie

[Przedstaw więcej szeregów czasowych na wykresach](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->