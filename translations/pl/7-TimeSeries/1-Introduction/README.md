# Wprowadzenie do prognozowania szeregów czasowych

![Podsumowanie dotyczące szeregów czasowych w formie sketchnotki](../../../../translated_images/pl/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnotka autorstwa [Tomomi Imury](https://www.twitter.com/girlie_mac)

W tej lekcji i kolejnej poznasz podstawy prognozowania szeregów czasowych — interesującej i przydatnej dziedziny, która należy do zestawu umiejętności specjalisty ds. uczenia maszynowego, choć jest mniej znana niż inne tematy. Prognozowanie szeregów czasowych przypomina wróżenie z kryształowej kuli: na podstawie dotychczasowych wartości zmiennej, takiej jak cena, możesz przewidzieć jej przyszłą wartość.

[![Wprowadzenie do prognozowania szeregów czasowych](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film o prognozowaniu szeregów czasowych

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/41)

To przydatna i interesująca dziedzina, mająca realne znaczenie dla biznesu ze względu na bezpośrednie zastosowanie w rozwiązywaniu problemów związanych z ustalaniem cen, zapasami i łańcuchem dostaw. Chociaż zaczęto wykorzystywać techniki głębokiego uczenia, aby uzyskać więcej informacji i lepiej przewidywać przyszłe wyniki, prognozowanie szeregów czasowych nadal w dużej mierze opiera się na klasycznych technikach uczenia maszynowego.

> Przydatny program nauczania dotyczący szeregów czasowych na Penn State znajdziesz [tutaj](https://online.stat.psu.edu/stat510/Lesson01)

## Wprowadzenie

Załóżmy, że zarządzasz siecią inteligentnych parkometrów, które dostarczają dane o tym, jak często są używane i jak długo, w kolejnych przedziałach czasu.

> A gdyby można było przewidzieć przyszłą wartość na podstawie dotychczasowego działania parkometru i praw podaży i popytu?

Dokładne przewidzenie, kiedy podjąć działanie, aby osiągnąć cel, to wyzwanie, któremu można sprostać dzięki prognozowaniu szeregów czasowych. Pobieranie wyższych opłat w godzinach szczytu, gdy ludzie szukają miejsca parkingowego, nie byłoby dla nich przyjemne, ale stanowiłoby pewny sposób na zdobycie środków na sprzątanie ulic!

Przyjrzyjmy się kilku rodzajom algorytmów szeregów czasowych i rozpocznijmy pracę w notatniku, aby oczyścić i przygotować dane. Dane, które przeanalizujesz, pochodzą z konkursu prognozowania GEFCom2014. Obejmują one godzinowe wartości zużycia energii elektrycznej i temperatury z okresu 3 lat, od 2012 do 2014 roku. Na podstawie historycznych wzorców zużycia energii elektrycznej i temperatury możesz przewidywać przyszłe wartości zużycia energii elektrycznej.

W tej lekcji utworzysz wykres historycznego zużycia energii, zamiast sporządzać prognozę. Aby prosto przewidzieć zużycie energii na godzinę naprzód, możesz użyć zużycia z tej godziny jako prognozy dla następnej godziny. To daje **wartość bazową**: czyli prostą prognozę, z którą można porównać model.

## Kilka definicji

Termin „szereg czasowy” ma kilka różnych znaczeń, z którymi warto się zapoznać.

🎓 **Szereg czasowy**

W matematyce „szereg czasowy to ciąg punktów danych indeksowanych (lub wymienionych albo przedstawionych na wykresie) w porządku chronologicznym. Najczęściej szereg czasowy to sekwencja danych zebranych w kolejnych, równomiernie rozmieszczonych odstępach czasu”. Przykładem szeregu czasowego są dzienne wartości zamknięcia indeksu [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Wykresy szeregów czasowych i modelowanie statystyczne są często stosowane w przetwarzaniu sygnałów, prognozowaniu pogody, przewidywaniu trzęsień ziemi i innych dziedzinach, w których zachodzą zdarzenia, a punkty danych można przedstawić na osi czasu.

🎓 **Analiza szeregów czasowych**

Analiza szeregów czasowych to analiza opisanych wyżej danych tego typu. Dane szeregów czasowych mogą przyjmować różne formy, w tym postać „przerywanego szeregu czasowego”, który wykrywa wzorce w ewolucji szeregu przed zdarzeniem przerywającym i po nim. Rodzaj analizy potrzebnej dla szeregu czasowego zależy od charakteru danych. Same dane szeregów czasowych mogą mieć postać ciągów liczb lub znaków.

Analiza może wykorzystywać różne metody, w tym metody z dziedziny częstotliwości i czasu, liniowe i nieliniowe oraz inne. [Dowiedz się więcej](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o wielu sposobach analizowania tego typu danych.

🎓 **Prognozowanie szeregów czasowych**

Prognozowanie szeregów czasowych polega na wykorzystaniu modelu do przewidywania przyszłych wartości na podstawie wzorców widocznych w danych zebranych w przeszłości. Choć do analizy danych szeregów czasowych można używać modeli regresji, przedstawiając indeksy czasu na wykresie jako zmienne x, dane te najlepiej analizować za pomocą specjalnych typów modeli.

Dane szeregów czasowych to uporządkowana lista obserwacji, w przeciwieństwie do danych analizowanych za pomocą regresji liniowej. Najczęściej stosowanym modelem jest ARIMA, skrót od „Autoregressive Integrated Moving Average” (autoregresyjna zintegrowana średnia ruchoma).

[Modele ARIMA](https://online.stat.psu.edu/stat510/Lesson01) „łączą bieżącą wartość szeregu z jego wartościami z przeszłości i błędami wcześniejszych prognoz”. Najlepiej nadają się do analizy danych w dziedzinie czasu, w której dane są uporządkowane chronologicznie.

> Istnieje kilka typów modeli ARIMA, o których możesz dowiedzieć się więcej [tutaj](https://people.duke.edu/~rnau/411arim.htm) i które omówisz w kolejnej lekcji.

W kolejnej lekcji zbudujesz model ARIMA wykorzystujący [jednowymiarowy szereg czasowy](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), skupiający się na jednej zmiennej, której wartość zmienia się w czasie. Przykładem takich danych jest [ten zbiór danych](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) zawierający miesięczne stężenie CO2 rejestrowane w obserwatorium Mauna Loa:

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

Analizując dane szeregów czasowych, możesz zauważyć, że mają [pewne cechy](https://online.stat.psu.edu/stat510/Lesson01) które należy wziąć pod uwagę i uwzględnić, aby lepiej zrozumieć występujące w nich wzorce. Jeśli potraktujesz dane szeregów czasowych jako potencjalny „sygnał”, który chcesz analizować, te cechy można uznać za „szum”. Często trzeba ograniczyć ten „szum”, kompensując niektóre z tych cech za pomocą metod statystycznych.

Oto kilka pojęć, które warto znać, aby pracować z szeregami czasowymi:

🎓 **Trendy**

Trendy to mierzalne wzrosty i spadki zachodzące w czasie. [Przeczytaj więcej](https://machinelearningmastery.com/time-series-trends-in-python). W kontekście szeregów czasowych chodzi o to, jak wykorzystywać trendy i w razie potrzeby usuwać je z szeregu czasowego.

🎓 **[Sezonowość](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezonowość to okresowe wahania, takie jak wzmożony ruch w okresie świątecznym, który może na przykład wpływać na sprzedaż. [Przyjrzyj się](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) temu, jak różne rodzaje wykresów przedstawiają sezonowość w danych.

🎓 **Wartości odstające**

Wartości odstające znacznie odbiegają od standardowego rozrzutu danych.

🎓 **Cykl długookresowy**

Niezależnie od sezonowości dane mogą wykazywać długookresowy cykl, na przykład spowolnienie gospodarcze trwające dłużej niż rok.

🎓 **Stała wariancja**

Niektóre dane wykazują stałe wahania w czasie, na przykład dzienne zużycie energii w dzień i w nocy.

🎓 **Nagłe zmiany**

W danych może wystąpić nagła zmiana wymagająca dalszej analizy. Na przykład nagłe zamknięcie firm z powodu COVID spowodowało zmiany w danych.

✅ Oto [przykładowy wykres szeregu czasowego](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) przedstawiający dzienne wydatki w walucie używanej w grze z kilku lat. Czy potrafisz wskazać w tych danych którąś z wymienionych wcześniej cech?

![Wydatki w walucie używanej w grze](../../../../translated_images/pl/currency.e7429812bfc8c608.webp)

## Ćwiczenie — rozpoczęcie pracy z danymi dotyczącymi zużycia energii

Poszukajmy wzorców w historycznym zużyciu energii, które mogą pomóc nam przewidzieć przyszłe zużycie.

> Dane w tym przykładzie pochodzą z konkursu prognozowania GEFCom2014. Obejmują godzinowe wartości zużycia energii elektrycznej i temperatury z okresu 3 lat, od 2012 do 2014 roku.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli i Rob J. Hyndman, „Probabilistyczne prognozowanie energii: Global Energy Forecasting Competition 2014 i dalsze perspektywy”, International Journal of Forecasting, t. 32, nr 3, s. 896–913, lipiec–wrzesień 2016.

1. W `working` folderze tej lekcji otwórz _notebook.ipynb_ plik. Zacznij od dodania bibliotek, które pomogą wczytać i zwizualizować dane

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Uwaga: korzystasz z plików z dołączonego `common` folderu, który konfiguruje środowisko i obsługuje pobieranie danych.

2. Następnie sprawdź dane jako ramkę danych, wywołując `load_data()` i `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Jak widać, są tu dwie kolumny zawierające datę i zużycie energii:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Teraz utwórz wykres danych, wywołując `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![wykres energii](../../../../translated_images/pl/energy-plot.5fdac3f397a910bc.webp)

4. Teraz utwórz wykres dla pierwszego tygodnia lipca 2014 roku, przekazując go jako dane wejściowe do `energy` w `[from date]: [to date]` wzorcu:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![lipiec](../../../../translated_images/pl/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

W kolejnej lekcji utworzysz model ARIMA, aby sporządzić prognozy.

---

## 🚀 Wyzwanie

Wymień wszystkie branże i obszary badań, które przychodzą Ci do głowy i które mogłyby skorzystać z prognozowania szeregów czasowych. Czy potrafisz wskazać zastosowanie tych technik w sztuce? Ekonometrii? Ekologii? Handlu detalicznym? Przemyśle? Finansach? Gdzie jeszcze?

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Powtórka i samodzielna nauka

Nie będziemy ich tutaj omawiać, ale sieci neuronowe bywają wykorzystywane do ulepszania klasycznych metod prognozowania szeregów czasowych. Przeczytaj o nich więcej [w tym artykule](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadanie

[Zwizualizuj więcej szeregów czasowych](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->