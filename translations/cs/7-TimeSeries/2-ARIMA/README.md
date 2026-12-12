# Prognózování časových řad pomocí ARIMA

V předchozí lekci jste se dozvěděli něco o prognózování časových řad a načetli datovou sadu zachycující kolísání elektrického zatížení v průběhu určitého období.

[![Úvod do ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknutím na obrázek výše přehrajete video: Stručný úvod do modelů ARIMA. Příklad je zpracován v jazyce R, ale koncepty jsou univerzální.

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Úvod

V této lekci se seznámíte s konkrétním způsobem tvorby modelů pomocí [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modely ARIMA se obzvlášť hodí k modelování dat, která vykazují [nestacionaritu](https://wikipedia.org/wiki/Stationary_process).

## Obecné koncepty

Abyste mohli pracovat s ARIMA, měli byste znát několik konceptů:

- 🎓 **Stacionarita**. Ze statistického hlediska označuje stacionarita data, jejichž rozdělení se při časovém posunu nemění. Nestacionární data tedy vykazují kolísání způsobené trendy, které je třeba před analýzou transformovat. Kolísání dat může například způsobit sezónnost, kterou lze odstranit procesem „sezónního diferencování“.

- 🎓 **[Diferencování](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Diferencování dat ze statistického hlediska označuje proces transformace nestacionárních dat na stacionární odstraněním jejich proměnlivého trendu. „Diferencování odstraňuje změny úrovně časové řady, eliminuje trend a sezónnost, a tím stabilizuje průměr časové řady.“ [Článek autorů Shixiong a kol.](https://arxiv.org/abs/1904.07632)

## ARIMA v kontextu časových řad

Rozeberme si jednotlivé části ARIMA, abychom lépe pochopili, jak nám pomáhá modelovat časové řady a vytvářet jejich předpovědi.

- **AR – autoregresivní část**. Autoregresivní modely, jak napovídá jejich název, se při analýze předchozích hodnot v datech a vytváření předpokladů o nich dívají do minulosti. Tyto předchozí hodnoty se nazývají „zpoždění“. Příkladem mohou být data zachycující měsíční prodeje tužek. Celkový prodej za každý měsíc by se považoval za „proměnnou vývoje“ v datové sadě. Tento model je sestaven tak, že „proměnná vývoje, která nás zajímá, je regresována na vlastní zpožděné (tj. předchozí) hodnoty“. [Wikipedie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integrovaná část**. Na rozdíl od podobných modelů „ARMA“ označuje písmeno „I“ v ARIMA jeho *[integrovanou](https://wikipedia.org/wiki/Order_of_integration)* složku. Data jsou „integrovaná“, když se použijí kroky diferencování, které odstraní nestacionaritu.

- **MA – klouzavý průměr**. Složka [klouzavého průměru](https://wikipedia.org/wiki/Moving-average_model) tohoto modelu označuje výstupní proměnnou, která se určuje pozorováním aktuálních a minulých hodnot zpoždění.

Stručně řečeno: ARIMA se používá k tomu, aby model co nejpřesněji odpovídal specifické formě dat časové řady.

## Cvičení – sestavení modelu ARIMA

Otevřete [_/pracovní_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) složku v této lekci a najděte soubor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Spusťte notebook, abyste načetli knihovnu `statsmodels` Pythonu; budete ji potřebovat pro modely ARIMA.

1. Načtěte potřebné knihovny

1. Nyní načtěte několik dalších knihoven užitečných pro vykreslování dat:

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

1. Načtěte data ze souboru `/data/energy.csv` do datového rámce Pandas a prohlédněte si je:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Vykreslete všechna dostupná data o energii od ledna 2012 do prosince 2014. Nemělo by vás nic překvapit, protože tato data jsme viděli v minulé lekci:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Nyní sestavíme model!

### Vytvoření trénovací a testovací datové sady

Nyní jsou data načtena, takže je můžete rozdělit na trénovací a testovací sadu. Model budete trénovat na trénovací sadě. Jako obvykle po dokončení trénování vyhodnotíte jeho přesnost pomocí testovací sady. Zajistěte, aby testovací sada zahrnovala pozdější časové období než trénovací sada, a model tak nemohl získat informace z budoucích období.

1. Vyhraďte pro trénovací sadu dvouměsíční období od 1. září do 31. října 2014. Testovací sada bude zahrnovat dvouměsíční období od 1. listopadu do 31. prosince 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Protože tato data zachycují denní spotřebu energie, mají výrazný sezónní vzorec, ale spotřeba se nejvíce podobá spotřebě z nedávných dnů.

1. Znázorněte rozdíly:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![trénovací a testovací data](../../../../translated_images/cs/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Příprava dat k trénování

Nyní je třeba připravit data k trénování filtrováním a škálováním. Odfiltrujte z datové sady všechny časové úseky a sloupce, které nepotřebujete, a data škálujte tak, aby ležela v intervalu 0 až 1.

1. Odfiltrujte původní datovou sadu tak, aby pro každou sadu obsahovala pouze výše uvedená časová období a jen potřebný sloupec „load“ spolu s datem:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Můžete si prohlédnout rozměry dat:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Škálujte data do rozsahu (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Znázorněte původní a škálovaná data:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![původní](../../../../translated_images/cs/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/cs/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nyní, když jste škálovaná data kalibrovali, můžete škálovat testovací data:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementace ARIMA

Je čas implementovat ARIMA! Nyní použijete knihovnu `statsmodels` , kterou jste nainstalovali dříve.

Nyní je třeba provést několik kroků

   1. Definujte model voláním `SARIMAX()` a předáním parametrů modelu: parametrů p, d a q a parametrů P, D a Q.
   2. Připravte model pro trénovací data zavoláním funkce fit() .
   3. Vytvářejte předpovědi voláním funkce `forecast()` a určením počtu kroků (které má `horizon`) předpovědět.

> 🎓 K čemu všechny tyto parametry slouží? Model ARIMA používá 3 parametry, které pomáhají modelovat hlavní aspekty časové řady: sezónnost, trend a šum. Těmito parametry jsou:

`p`: parametr související s autoregresivní složkou modelu, která zahrnuje *minulé* hodnoty.
`d`: parametr související s integrovanou složkou modelu, který ovlivňuje míru *diferencování* (🎓 Pamatujete si na diferencování 👆?) použitou u časové řady.
`q`: parametr související se složkou klouzavého průměru modelu.

> Poznámka: Pokud mají vaše data sezónní složku – jako je tomu v tomto případě –, použijeme sezónní model ARIMA (SARIMA). V takovém případě je třeba použít další sadu parametrů: `P`, `D`a `Q` které vyjadřují stejné vztahy jako `p`, `d`a `q`, ale odpovídají sezónním složkám modelu.

1. Nejprve nastavte preferovaný horizont. Zkusme 3 hodiny:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Výběr nejlepších hodnot parametrů modelu ARIMA může být náročný, protože je do jisté míry subjektivní a časově náročný. Můžete zvážit použití funkce `auto_arima()` z knihovny [`pyramid` .](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Prozatím zkuste ručně vybrat několik hodnot a najít vhodný model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Vytiskne se tabulka výsledků.

Vytvořili jste svůj první model! Nyní musíme najít způsob, jak jej vyhodnotit.

### Vyhodnocení modelu

K vyhodnocení modelu můžete provést takzvanou `walk forward` validaci. V praxi se modely časových řad znovu trénují pokaždé, když jsou k dispozici nová data. Díky tomu může model v každém časovém kroku vytvořit co nejlepší předpověď.

Pomocí této techniky začněte na počátku časové řady a natrénujte model na trénovací datové sadě. Poté předpovězte následující časový krok. Předpověď se porovná se známou hodnotou. Trénovací sada se pak rozšíří o tuto známou hodnotu a postup se opakuje.

> Poznámka: Pro efektivnější trénování udržujte velikost trénovacího okna pevnou. Pokaždé, když do trénovací sady přidáte nové pozorování, odeberte pozorování z jejího začátku.

Tento postup poskytuje spolehlivější odhad toho, jak si model povede v praxi. Jeho nevýhodou jsou však výpočetní náklady spojené s vytvářením velkého množství modelů. To je přijatelné, pokud jsou data malá nebo je model jednoduchý, ale při větším rozsahu to může být problém.

Validace postupným posunem okna je zlatým standardem vyhodnocování modelů časových řad a doporučujeme ji používat ve vlastních projektech.

1. Nejprve vytvořte pro každý krok HORIZON jeden testovací datový bod.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | zatížení | zatížení+1 | zatížení+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Pomocí tohoto přístupu s posuvným oknem vytvořte předpovědi pro testovací data ve smyčce, jejíž počet iterací odpovídá délce testovacích dat:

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

    Můžete sledovat průběh trénování:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Porovnejte předpovědi se skutečným zatížením:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Výstup
    |     |            | časové razítko | h   | předpověď | skutečnost   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Ověřte přesnost modelu

Ověřte přesnost svého modelu výpočtem střední absolutní procentuální chyby (MAPE) u všech predikcí.

> **🧮 Ukaž mi matematiku**
>
> ![MAPE](../../../../translated_images/cs/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) se používá k vyjádření přesnosti predikce jako poměru definovaného výše uvedeným vzorcem. Rozdíl mezi skutečnou<sub>t</sub> a predikovanou<sub>t</sub> se vydělí skutečnou<sub>t</sub>. „Absolutní hodnota v tomto výpočtu se sečte pro každý předpovídaný časový bod a vydělí počtem proložených bodů n.“ [Wikipedie](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Vyjádřete rovnici v kódu:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Vypočítejte MAPE pro jeden krok:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE jednokrokové předpovědi: 0.5570581332313952 %

1. Vypište MAPE vícekrokové předpovědi:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Čím nižší číslo, tím lépe: mějte na paměti, že předpověď s MAPE 10 se mýlí o 10 %.

1. Jako vždy je ale tento druh měření přesnosti snazší pochopit vizuálně, tak si ho vykresleme:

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

    ![model časové řady](../../../../translated_images/cs/accuracy.2c47fe1bf15f44b3.webp)

🏆 Velmi pěkný graf, který ukazuje model s dobrou přesností. Výborně!

---

## 🚀Výzva

Prozkoumejte způsoby, jak ověřovat přesnost modelu časové řady. V této lekci se věnujeme MAPE, ale existují i jiné metody, které byste mohli použít? Prozkoumejte je a opatřete poznámkami. Užitečný dokument najdete [zde](https://otexts.com/fpp2/accuracy.html)

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Opakování a samostudium

Lekce se věnuje pouze základům předpovídání časových řad pomocí ARIMA. Věnujte nějaký čas prohloubení svých znalostí a prostudujte [tento repozitář](https://microsoft.github.io/forecasting/) a jeho různé typy modelů, abyste se naučili další způsoby vytváření modelů časových řad.

## Zadání

[Nový model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->