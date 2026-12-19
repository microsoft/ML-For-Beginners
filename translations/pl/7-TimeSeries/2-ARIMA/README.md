# Prognozowanie szeregów czasowych za pomocą ARIMA

W poprzedniej lekcji poznano podstawy prognozowania szeregów czasowych i wczytano zbiór danych pokazujący wahania obciążenia elektrycznego w pewnym okresie.

[![Wprowadzenie do ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: Krótkie wprowadzenie do modeli ARIMA. Przykład wykonano w języku R, ale omówione koncepcje są uniwersalne.

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Wprowadzenie

W tej lekcji poznasz konkretny sposób budowania modeli za pomocą [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modele ARIMA szczególnie dobrze nadają się do dopasowywania danych wykazujących [niestacjonarność](https://wikipedia.org/wiki/Stationary_process).

## Pojęcia ogólne

Aby móc pracować z ARIMA, trzeba poznać kilka pojęć:

- 🎓 **Stacjonarność**. W kontekście statystycznym stacjonarność oznacza, że rozkład danych nie zmienia się wraz z przesunięciem w czasie. Dane niestacjonarne wykazują natomiast wahania spowodowane trendami, które należy przekształcić, aby można je było analizować. Na przykład sezonowość może powodować wahania danych, które można wyeliminować przez proces „różnicowania sezonowego”.

- 🎓 **[Różnicowanie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Różnicowanie danych, również w kontekście statystycznym, to proces przekształcania danych niestacjonarnych w stacjonarne przez usunięcie zmiennego trendu. „Różnicowanie usuwa zmiany poziomu szeregu czasowego, eliminując trend i sezonowość, a tym samym stabilizując średnią szeregu czasowego”. [Artykuł Shixionga i in.](https://arxiv.org/abs/1904.07632)

## ARIMA w kontekście szeregów czasowych

Przyjrzyjmy się poszczególnym elementom ARIMA, aby lepiej zrozumieć, jak pomaga modelować szeregi czasowe i tworzyć dla nich prognozy.

- **AR — autoregresja**. Modele autoregresyjne, jak wskazuje ich nazwa, sięgają „wstecz” w czasie, aby analizować wcześniejsze wartości danych i formułować na ich podstawie założenia. Te wcześniejsze wartości nazywane są „opóźnieniami”. Przykładem mogą być dane przedstawiające miesięczną sprzedaż ołówków. Łączna sprzedaż z każdego miesiąca byłaby w zbiorze danych uznawana za „zmienną ewoluującą”. Model ten buduje się tak, że „interesującą nas zmienną ewoluującą poddaje się regresji względem jej własnych opóźnionych (czyli wcześniejszych) wartości”. [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — różnicowanie**. W odróżnieniu od podobnych modeli „ARMA”, litera „I” w ARIMA odnosi się do aspektu *[całkowania](https://wikipedia.org/wiki/Order_of_integration)* . Dane są „całkowane”, gdy stosuje się kolejne kroki różnicowania, aby wyeliminować niestacjonarność.

- **MA — średnia ruchoma**. Aspekt [średniej ruchomej](https://wikipedia.org/wiki/Moving-average_model) tego modelu odnosi się do zmiennej wyjściowej, która jest wyznaczana na podstawie bieżących i wcześniejszych wartości opóźnień.

Podsumowując: ARIMA służy do jak najdokładniejszego dopasowania modelu do specyficznej postaci danych szeregów czasowych.

## Ćwiczenie — zbuduj model ARIMA

Otwórz folder [_/roboczy_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) tej lekcji i znajdź plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Uruchom notebook, aby wczytać bibliotekę `statsmodels` Python; będzie potrzebna do modeli ARIMA.

1. Wczytaj wymagane biblioteki

1. Teraz wczytaj kilka dodatkowych bibliotek przydatnych do tworzenia wykresów danych:

    ```python
    import os
    import warnings
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import datetime as dt
    import math

    from pandas.plotting import autocorrelation_plot
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.preprocessing import MinMaxScaler
    from common.utils import load_data, mape
    from IPython.display import Image

    %matplotlib inline
    pd.options.display.float_format = '{:,.2f}'.format
    np.set_printoptions(precision=2)
    warnings.filterwarnings("ignore") # specify to ignore warning messages
    ```

1. Wczytaj dane z pliku `/data/energy.csv` do ramki danych Pandas i przyjrzyj się im:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Narysuj wykres wszystkich dostępnych danych o energii od stycznia 2012 do grudnia 2014. Nie powinno być niespodzianek, ponieważ widzieliśmy te dane w poprzedniej lekcji:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Teraz zbudujmy model!

### Utwórz zbiory treningowy i testowy

Podziel odczyty godzinowe według czasu, nie tasując ich. Zacznij od wcześniejszych odczytów użytych do trenowania, a następnie sprawdź prognozy względem późniejszych odczytów, które nie były jeszcze dostępne w chwili tworzenia każdej prognozy.

1. Do trenowania użyj okresu od 1 listopada do 29 grudnia 2014 roku. Ostatnie 48 godzin, 30 i 31 grudnia, pozostaw do testowania:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Wizualizuj różnice:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![dane treningowe i testowe](../../../../translated_images/pl/train-test.8928d14e5b91fc94.webp)

### Przygotuj dane do trenowania

Teraz przygotuj dane do trenowania, filtrując je i skalując. Odfiltruj zbiór danych tak, aby zawierał tylko potrzebne przedziały czasu i kolumny, a następnie przeskaluj dane, aby mieściły się w przedziale od 0 do 1.

1. Odfiltruj pierwotny zbiór danych tak, aby dla każdego zestawu zawierał tylko wspomniane przedziały czasu oraz potrzebną kolumnę „load” i datę:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Możesz zobaczyć kształt danych:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Przeskaluj dane do zakresu (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Zwizualizuj dane oryginalne i przeskalowane:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![oryginalne](../../../../translated_images/pl/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/pl/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Po skalibrowaniu przeskalowanych danych możesz przeskalować dane testowe:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Zaimplementuj ARIMA

Czas zaimplementować ARIMA! Teraz użyjesz biblioteki `statsmodels` zainstalowanej wcześniej.

Teraz wykonaj kilka kroków

   1. Zdefiniuj model, wywołując `SARIMAX()` i przekazując parametry modelu: p, d i q oraz P, D i Q.
   2. Przygotuj model na danych treningowych, wywołując funkcję fit() .
   3. Utwórz prognozy, wywołując funkcję `forecast()` i określając liczbę kroków (do `horizon`) prognozowania.

> 🎓 Do czego służą te wszystkie parametry? W modelu ARIMA są 3 parametry pomagające modelować główne cechy szeregu czasowego: sezonowość, trend i szum. Są to:

`p`: parametr związany z autoregresyjnym aspektem modelu, który uwzględnia *wcześniejsze* wartości.
`d`: parametr związany z częścią zintegrowaną modelu, który wpływa na zakres *różnicowania* (🎓 pamiętasz różnicowanie 👆?) stosowanego do szeregu czasowego.
`q`: parametr związany z częścią modelu dotyczącą średniej ruchomej.

> Uwaga: jeśli dane mają charakter sezonowy — a te dane go mają — używamy sezonowego modelu ARIMA (SARIMA). W takim przypadku należy użyć dodatkowego zestawu parametrów: `P`, `D`oraz `Q` opisujących te same zależności co `p`, `d`oraz `q`, ale odpowiadających sezonowym składowym modelu.

1. Zacznij od ustawienia preferowanej wartości horyzontu. Spróbujmy 3 godzin:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Wybór najlepszych wartości parametrów modelu ARIMA może być trudny, ponieważ jest częściowo subiektywny i czasochłonny. Możesz rozważyć użycie funkcji `auto_arima()` z biblioteki [`pyramid` biblioteki](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Na razie spróbuj ręcznie dobrać wartości, aby znaleźć dobry model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Zostanie wyświetlona tabela wyników.

Zbudowano pierwszy model! Teraz musimy znaleźć sposób, aby go ocenić.

### Oceń swój model

Powyższe podsumowanie opisuje dopasowanie do danych treningowych. Aby sprawdzić, jak dobrze model prognozuje kolejne godziny, użyj **oceny kroczącej**. Poniższa pętla dopasowuje model do 720 najnowszych odczytów godzinowych i prognozuje kolejne trzy godziny, zanim pozna wartości ich obciążenia.

Po każdej prognozie dodaj tylko pierwszy nowo zaobserwowany odczyt obciążenia i usuń najstarszy odczyt. Następna prognoza zaczyna się godzinę później, a nie trzy godziny później. Dzięki temu okno treningowe zachowuje ten sam rozmiar, choć ponowne dopasowywanie modelu na każdym kroku zajmuje czas.

1. Najpierw utwórz punkt danych testowych dla każdego kroku HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | obciążenie | obciążenie+1 | obciążenie+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Utwórz prognozy dla danych testowych, stosując podejście z przesuwanym oknem w pętli o długości równej długości danych testowych:

    ```python
    %%time
    training_window = 720 # dedicate 30 days (720 hours) for training

    train_ts = train['load']
    test_ts = test_shifted

    history = [x for x in train_ts]
    history = history[(-training_window):]

    predictions = list()

    order = (2, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    for t in range(test_ts.shape[0]):
        model = SARIMAX(endog=history, order=order, seasonal_order=seasonal_order)
        model_fit = model.fit()
        yhat = model_fit.forecast(steps = HORIZON)
        predictions.append(yhat)
        obs = list(test_ts.iloc[t])
        # move the training window
        history.append(obs[0])
        history.pop(0)
        print(test_ts.index[t])
        print(t+1, ': predicted =', yhat, 'expected =', obs)
    ```

    Możesz obserwować przebieg trenowania:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Porównaj prognozy z rzeczywistym obciążeniem:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Wynik
    |     |            | znacznik czasu | godz.   | prognoza | wartość rzeczywista   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Sprawdź dokładność modelu

Sprawdź dokładność modelu, obliczając średni bezwzględny błąd procentowy (MAPE) dla wszystkich prognoz.

> **🧮 Pokaż mi obliczenia**
>
> ![MAPE](../../../../translated_images/pl/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) służy do przedstawiania dokładności prognoz jako stosunku zdefiniowanego powyższym wzorem. Różnicę między wartością rzeczywistą<sub>t</sub> a prognozowaną<sub>t</sub> dzieli się przez wartość rzeczywistą<sub>t</sub>. „Wartości bezwzględne w tym obliczeniu sumuje się dla każdego prognozowanego punktu w czasie, a następnie dzieli przez liczbę dopasowanych punktów n”. [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Zapisz równanie w kodzie:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Oblicz MAPE dla jednego kroku:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE prognozy jednoetapowej: 0.5570581332313952 %

1. Wyświetl MAPE prognozy wieloetapowej:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Im niższy MAPE, tym lepiej. Jako punkt odniesienia spróbuj przewidywać ostatnie zaobserwowane obciążenie dla wszystkich trzech godzin każdej prognozy. Porównaj błąd tej metody z błędem modelu dla tych samych godzin testowych, analizując osobno każdy horyzont prognozy.

1. Jak zawsze, taki pomiar dokładności łatwiej ocenić na wykresie, więc go narysujmy:

    ```python
    if(HORIZON == 1):
        ## Plotting single step forecast
        eval_df.plot(x='timestamp', y=['actual', 'prediction'], style=['r', 'b'], figsize=(15, 8))

    else:
        ## Plotting multi step forecast
        plot_df = eval_df[(eval_df.h=='t+1')][['timestamp', 'actual']]
        for t in range(1, HORIZON+1):
            plot_df['t+'+str(t)] = eval_df[(eval_df.h=='t+'+str(t))]['prediction'].values

        fig = plt.figure(figsize=(15, 8))
        ax = fig.add_subplot(111)
        ax.plot(plot_df['timestamp'], plot_df['actual'], color='red', linewidth=4.0)
        for t in range(1, HORIZON+1):
            x = plot_df['timestamp'][(t-1):]
            y = plot_df['t+'+str(t)][0:len(x)]
            ax.plot(x, y, color='blue', linewidth=4*math.pow(.9,t), alpha=math.pow(0.8,t))

        ax.legend(loc='best')

    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![modelu szeregów czasowych](../../../../translated_images/pl/accuracy.2c47fe1bf15f44b3.webp)

W których miejscach prognoza dobrze odzwierciedla obciążenie, a gdzie nie trafia w szczyt?

---

## 🚀 Wyzwanie

Poznaj sposoby testowania dokładności modelu szeregów czasowych. W tej lekcji omawiamy MAPE, ale czy można zastosować inne metody? Wyszukaj je i opisz. Przydatny dokument znajdziesz [tutaj](https://otexts.com/fpp2/accuracy.html)

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Powtórka i nauka własna

Ta lekcja obejmuje tylko podstawy prognozowania szeregów czasowych za pomocą ARIMA. Poświęć trochę czasu na pogłębienie wiedzy, zagłębiając się w [to repozytorium](https://microsoft.github.io/forecasting/) i jego różne typy modeli, aby poznać inne sposoby tworzenia modeli szeregów czasowych.

## Zadanie

[Nowy model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->