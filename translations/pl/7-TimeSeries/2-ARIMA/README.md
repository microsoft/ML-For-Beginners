# Prognozowanie szeregów czasowych za pomocą ARIMA

W poprzedniej lekcji dowiedziałeś się nieco o prognozowaniu szeregów czasowych i wczytałeś zbiór danych przedstawiający wahania obciążenia elektrycznego w pewnym okresie.

[![Wprowadzenie do ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film: krótkie wprowadzenie do modeli ARIMA. Przykład przedstawiono w języku R, ale omówione pojęcia są uniwersalne.

## [Quiz przed wykładem](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Wprowadzenie

W tej lekcji poznasz konkretny sposób tworzenia modeli za pomocą [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modele ARIMA szczególnie dobrze nadają się do dopasowywania danych wykazujących [niestacjonarność](https://wikipedia.org/wiki/Stationary_process).

## Podstawowe pojęcia

Aby móc pracować z ARIMA, musisz znać kilka pojęć:

- 🎓 **Stacjonarność**. W kontekście statystycznym stacjonarność oznacza, że rozkład danych nie zmienia się wraz z przesunięciem w czasie. Dane niestacjonarne wykazują zatem wahania wynikające z trendów, które należy przekształcić, aby można je było analizować. Na przykład sezonowość może powodować wahania danych, które można wyeliminować za pomocą procesu „różnicowania sezonowego”.

- 🎓 **[Różnicowanie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Różnicowanie danych, również w kontekście statystycznym, to proces przekształcania danych niestacjonarnych w stacjonarne poprzez usunięcie ich zmiennego trendu. „Różnicowanie usuwa zmiany poziomu szeregu czasowego, eliminując trend i sezonowość, a tym samym stabilizując średnią szeregu czasowego”. [Artykuł Shixionga i in.](https://arxiv.org/abs/1904.07632)

## ARIMA w kontekście szeregów czasowych

Przyjrzyjmy się poszczególnym elementom ARIMA, aby lepiej zrozumieć, jak pomaga nam modelować szeregi czasowe i tworzyć na ich podstawie prognozy.

- **AR — od AutoRegressive (autoregresyjny)**. Modele autoregresyjne, jak sama nazwa wskazuje, analizują „wstecz” wcześniejsze wartości danych i na ich podstawie formułują założenia. Te wcześniejsze wartości nazywane są „opóźnieniami”. Przykładem mogą być dane przedstawiające miesięczną sprzedaż ołówków. Łączna sprzedaż w każdym miesiącu byłaby uznawana za „zmienną ewoluującą” w zbiorze danych. Model ten konstruuje się tak, że „zmienna ewoluująca, która nas interesuje, jest regresowana względem własnych opóźnionych (czyli wcześniejszych) wartości”. [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I — od Integrated (zintegrowany)**. W odróżnieniu od podobnych modeli „ARMA”, litera „I” w ARIMA odnosi się do jej *[zintegrowanego](https://wikipedia.org/wiki/Order_of_integration)* aspektu. Dane są „zintegrowane”, gdy stosuje się różnicowanie w celu wyeliminowania niestacjonarności.

- **MA — od Moving Average (średnia ruchoma)**. Aspekt [średniej ruchomej](https://wikipedia.org/wiki/Moving-average_model) tego modelu odnosi się do zmiennej wyjściowej określanej na podstawie bieżących i wcześniejszych wartości opóźnień.

Podsumowując: ARIMA służy do jak najdokładniejszego dopasowywania modelu do specyficznej postaci danych szeregów czasowych.

## Ćwiczenie — zbuduj model ARIMA

Otwórz [_/roboczy_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) folder z tej lekcji i znajdź plik [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Uruchom notatnik, aby wczytać bibliotekę `statsmodels` Python; będzie potrzebna do tworzenia modeli ARIMA.

1. Wczytaj niezbędne biblioteki

1. Teraz wczytaj jeszcze kilka bibliotek przydatnych do tworzenia wykresów danych:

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

1. Narysuj wykres wszystkich dostępnych danych dotyczących energii od stycznia 2012 do grudnia 2014. Nie powinno być niespodzianek — te dane widzieliśmy już w poprzedniej lekcji:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Teraz zbudujmy model!

### Utwórz zbiory treningowy i testowy

Dane są już wczytane, więc możesz podzielić je na zbiory treningowy i testowy. Model będzie trenowany na zbiorze treningowym. Jak zwykle, po zakończeniu trenowania ocenisz jego dokładność za pomocą zbioru testowego. Zadbaj o to, aby zbiór testowy obejmował późniejszy okres niż zbiór treningowy, dzięki czemu model nie uzyska informacji z przyszłych okresów.

1. Przeznacz okres dwóch miesięcy, od 1 września do 31 października 2014 r., na zbiór treningowy. Zbiór testowy obejmie okres dwóch miesięcy, od 1 listopada do 31 grudnia 2014 r.:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Ponieważ te dane odzwierciedlają dzienne zużycie energii, widać w nich silny wzorzec sezonowy, ale zużycie jest najbardziej zbliżone do tego z ostatnich dni.

1. Zwizualizuj różnice:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![dane treningowe i testowe](../../../../translated_images/pl/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Przygotuj dane do trenowania

Teraz przygotuj dane do trenowania, filtrując je i skalując. Odfiltruj zbiór danych tak, aby zawierał tylko potrzebne okresy i kolumny, a następnie przeskaluj dane, aby ich wartości mieściły się w przedziale 0–1.

1. Odfiltruj oryginalny zbiór danych, aby dla każdego zestawu uwzględnić tylko wspomniane okresy oraz potrzebną kolumnę „load” i datę:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Możesz sprawdzić kształt danych:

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

1. Po przeskalowaniu danych możesz przeskalować dane testowe:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementacja ARIMA

Czas zaimplementować ARIMA! Teraz użyjesz biblioteki `statsmodels` zainstalowanej wcześniej.

Wykonaj teraz kilka kroków

   1. Zdefiniuj model, wywołując `SARIMAX()` i przekazując parametry modelu: p, d i q oraz P, D i Q.
   2. Przygotuj model do pracy z danymi treningowymi, wywołując funkcję fit() ()
   3. Twórz prognozy, wywołując funkcję `forecast()` i określając liczbę kroków (do `horizon`) prognozowania.

> 🎓 Do czego służą te wszystkie parametry? Model ARIMA wykorzystuje 3 parametry, które pomagają modelować główne cechy szeregu czasowego: sezonowość, trend i szum. Są to:

`p`: parametr związany z autoregresyjnym aspektem modelu, który uwzględnia *wcześniejsze* wartości.
`d`: parametr związany ze zintegrowaną częścią modelu, który wpływa na liczbę zastosowanych operacji *różnicowania* (🎓 pamiętasz różnicowanie 👆?) w szeregu czasowym.
`q`: parametr związany z częścią modelu opartą na średniej ruchomej.

> Uwaga: jeśli dane mają charakter sezonowy — a tak jest w tym przypadku — używamy sezonowego modelu ARIMA (SARIMA). W takim przypadku trzeba użyć dodatkowego zestawu parametrów: `P`, `D`, oraz `Q` które opisują te same zależności co `p`, `d`, oraz `q`, ale odnoszą się do sezonowych składników modelu.

1. Zacznij od ustawienia wybranego horyzontu prognozy. Spróbujmy 3 godzin:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Dobór najlepszych wartości parametrów modelu ARIMA może być trudny, ponieważ jest częściowo subiektywny i czasochłonny. Możesz rozważyć użycie funkcji `auto_arima()` z biblioteki [`pyramid` biblioteki](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Na razie spróbuj ręcznie dobrać parametry, aby znaleźć dobry model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Wyświetli się tabela wyników.

Utworzyłeś swój pierwszy model! Teraz musimy znaleźć sposób, aby go ocenić.

### Oceń swój model

Aby ocenić model, możesz przeprowadzić tak zwaną `walk forward` walidację. W praktyce modele szeregów czasowych są ponownie trenowane za każdym razem, gdy pojawiają się nowe dane. Dzięki temu model może tworzyć najlepszą prognozę dla każdego kroku czasowego.

Korzystając z tej techniki, zacznij od początku szeregu czasowego i wytrenuj model na zbiorze treningowym. Następnie utwórz prognozę dla kolejnego kroku czasowego. Porównaj prognozę ze znaną wartością. Potem rozszerz zbiór treningowy o znaną wartość i powtórz cały proces.

> Uwaga: Aby trenowanie było wydajniejsze, należy utrzymywać stałą długość okna zbioru treningowego. Za każdym razem, gdy dodajesz do niego nową obserwację, usuwaj obserwację z początku zbioru.

Proces ten pozwala uzyskać bardziej wiarygodną ocenę tego, jak model będzie działał w praktyce. Wiąże się jednak z kosztem obliczeniowym, ponieważ trzeba utworzyć wiele modeli. Jest to dopuszczalne w przypadku niewielkich danych lub prostego modelu, ale przy dużej skali może stanowić problem.

Walidacja krocząca to złoty standard oceny modeli szeregów czasowych i zalecana metoda w Twoich własnych projektach.

1. Najpierw utwórz testowy punkt danych dla każdego kroku HORIZON.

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

1. Utwórz prognozy dla danych testowych za pomocą podejścia z przesuwanym oknem, w pętli o liczbie iteracji równej długości zbioru testowego:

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
    |     |            | znacznik czasu | h   | prognoza | wartość rzeczywista   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Sprawdź dokładność modelu

Sprawdź dokładność modelu, testując jego średni bezwzględny błąd procentowy (MAPE) dla wszystkich prognoz.

> **🧮 Pokaż mi obliczenia**
>
> ![MAPE](../../../../translated_images/pl/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) służy do przedstawiania dokładności prognoz jako ilorazu zdefiniowanego powyższym wzorem. Różnica między wartością rzeczywistą<sub>t</sub> a wartością prognozowaną<sub>t</sub> jest dzielona przez wartość rzeczywistą<sub>t</sub>. „Wartość bezwzględna z tego obliczenia jest sumowana dla każdego prognozowanego punktu w czasie i dzielona przez liczbę dopasowanych punktów n” [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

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

    MAPE prognozy dla jednego kroku:  0.5570581332313952 %

1. Wyświetl MAPE prognozy wielokrokowej:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Im niższa wartość, tym lepiej: prognoza z MAPE równym 10 różni się od rzeczywistych wartości o 10%.

1. Ale jak zwykle, taki pomiar dokładności łatwiej ocenić na wykresie, więc narysujmy go:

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

    ![model szeregów czasowych](../../../../translated_images/pl/accuracy.2c47fe1bf15f44b3.webp)

🏆 Bardzo ładny wykres, pokazujący model o dobrej dokładności. Dobra robota!

---

## 🚀Wyzwanie

Zgłęb sposoby testowania dokładności modelu szeregów czasowych. W tej lekcji omawiamy MAPE, ale czy istnieją inne metody, których można użyć? Zbadaj je i opisz. Przydatny dokument znajdziesz [tutaj](https://otexts.com/fpp2/accuracy.html)

## [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Powtórka i samodzielna nauka

Ta lekcja omawia jedynie podstawy prognozowania szeregów czasowych za pomocą ARIMA. Poświęć trochę czasu na poszerzenie wiedzy, zapoznając się z [tym repozytorium](https://microsoft.github.io/forecasting/) i jego różnymi typami modeli, aby poznać inne sposoby tworzenia modeli szeregów czasowych.

## Zadanie

[Nowy model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->