# Predpovedanie časových radov pomocou ARIMA

V predchádzajúcej lekcii ste sa dozvedeli niečo o predpovedaní časových radov a načítali ste súbor údajov znázorňujúci kolísanie elektrického zaťaženia v priebehu určitého obdobia.

[![Úvod do ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknutím na obrázok vyššie si pozrite video: Stručný úvod do modelov ARIMA. Príklad je vytvorený v jazyku R, no uvedené koncepty sú univerzálne.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Úvod

V tejto lekcii sa oboznámite s konkrétnym spôsobom tvorby modelov pomocou [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modely ARIMA sú obzvlášť vhodné na prispôsobenie údajom, ktoré vykazujú [nestacionaritu](https://wikipedia.org/wiki/Stationary_process).

## Všeobecné pojmy

Aby ste mohli pracovať s ARIMA, mali by ste poznať niekoľko pojmov:

- 🎓 **Stacionarita**. Zo štatistického hľadiska stacionarita označuje údaje, ktorých rozdelenie sa pri posune v čase nemení. Nestacionárne údaje teda vykazujú kolísanie spôsobené trendmi, ktoré treba pred analýzou transformovať. Kolísanie údajov môže napríklad spôsobovať sezónnosť, ktorú možno odstrániť procesom „sezónneho diferencovania“.

- 🎓 **[Diferencovanie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Diferencovanie údajov zo štatistického hľadiska označuje proces transformácie nestacionárnych údajov na stacionárne odstránením ich nekonštantného trendu. „Diferencovanie odstraňuje zmeny úrovne časového radu, čím eliminuje trend a sezónnosť a následne stabilizuje priemer časového radu.“ [Článok od Shixionga a kol.](https://arxiv.org/abs/1904.07632)

## ARIMA v kontexte časových radov

Rozoberme si jednotlivé časti ARIMA, aby sme lepšie pochopili, ako nám pomáha modelovať časové rady a predpovedať ich hodnoty.

- **AR – autoregresia**. Autoregresívne modely, ako naznačuje ich názov, sa pri analýze predchádzajúcich hodnôt v údajoch a vytváraní predpokladov o nich pozerajú do minulosti. Tieto predchádzajúce hodnoty sa nazývajú oneskorenia. Príkladom môžu byť údaje o mesačnom predaji ceruziek. Celkový predaj za každý mesiac by sa v súbore údajov považoval za „vyvíjajúcu sa premennú“. Tento model je zostavený tak, že „vyvíjajúca sa premenná, ktorá nás zaujíma, sa regresuje na vlastné oneskorené (t. j. predchádzajúce) hodnoty“. [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integrovaná zložka**. Na rozdiel od podobných modelov „ARMA“ sa písmeno „I“ v skratke ARIMA vzťahuje na jej *[integrovanú](https://wikipedia.org/wiki/Order_of_integration)* zložku. Údaje sú „integrované“, keď sa na odstránenie nestacionarity použijú kroky diferencovania.

- **MA – kĺzavý priemer**. Zložka [kĺzavého priemeru](https://wikipedia.org/wiki/Moving-average_model) tohto modelu označuje výstupnú premennú určenú na základe pozorovania aktuálnych a minulých hodnôt oneskorení.

Zhrnutie: ARIMA sa používa na čo najpresnejšie prispôsobenie modelu špecifickej forme údajov časového radu.

## Cvičenie – zostavenie modelu ARIMA

Otvorte [_/pracovný_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) priečinok v tejto lekcii a nájdite súbor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Spustením notebooku načítajte `statsmodels` knižnicu Pythonu; budete ju potrebovať pre modely ARIMA.

1. Načítajte potrebné knižnice

1. Teraz načítajte niekoľko ďalších knižníc užitočných na vykresľovanie údajov:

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

1. Načítajte údaje zo súboru `/data/energy.csv` do dátového rámca Pandas a prezrite si ich:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Vykreslite všetky dostupné údaje o energii za obdobie od januára 2012 do decembra 2014. Nemalo by vás nič prekvapiť, keďže tieto údaje sme videli v predchádzajúcej lekcii:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Teraz zostavme model!

### Vytvorenie tréningovej a testovacej množiny údajov

Údaje sú teraz načítané, takže ich môžete rozdeliť na tréningovú a testovaciu množinu. Model natrénujete na tréningovej množine. Ako zvyčajne po dokončení trénovania vyhodnotíte jeho presnosť pomocou testovacej množiny. Uistite sa, že testovacia množina pokrýva neskoršie obdobie než tréningová množina, aby model nezískal informácie z budúcich časových období.

1. Do tréningovej množiny vyčleňte dvojmesačné obdobie od 1. septembra do 31. októbra 2014. Testovacia množina bude zahŕňať dvojmesačné obdobie od 1. novembra do 31. decembra 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Keďže tieto údaje vyjadrujú dennú spotrebu energie, vykazujú výraznú sezónnosť, no spotreba sa najviac podobá spotrebe v posledných dňoch.

1. Vizualizujte rozdiely:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![tréningové a testovacie údaje](../../../../translated_images/sk/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Príprava údajov na trénovanie

Teraz treba údaje pripraviť na trénovanie filtrovaním a škálovaním. Filtrujte súbor údajov tak, aby obsahoval iba potrebné časové obdobia a stĺpce, a škálujte ho, aby sa hodnoty nachádzali v intervale 0 až 1.

1. Filtrujte pôvodný súbor údajov tak, aby pre každú množinu obsahoval iba uvedené časové obdobia a len potrebný stĺpec „load“ a dátum:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Môžete si pozrieť tvar údajov:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Škálujte údaje tak, aby boli v rozsahu (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Vizualizujte pôvodné a škálované údaje:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![pôvodné](../../../../translated_images/sk/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/sk/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Po úprave škálovaných údajov môžete škálovať aj testovacie údaje:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementácia ARIMA

Je čas implementovať ARIMA! Teraz použijete knižnicu `statsmodels` ktorú ste nainštalovali skôr.

Teraz treba vykonať niekoľko krokov

   1. Definujte model volaním `SARIMAX()` a zadaním parametrov modelu: p, d a q, ako aj P, D a Q.
   2. Pripravte model na tréningové údaje volaním funkcie fit() .
   3. Vytvorte predpovede volaním funkcie `forecast()` a zadaním počtu krokov (ktoré `horizon`) sa majú predpovedať.

> 🎓 Na čo slúžia všetky tieto parametre? Model ARIMA používa tri parametre, ktoré pomáhajú modelovať hlavné vlastnosti časového radu: sezónnosť, trend a šum. Tieto parametre sú:

`p`: parameter súvisiaci s autoregresívnou zložkou modelu, ktorá zahŕňa *minulé* hodnoty.
`d`: parameter súvisiaci s integrovanou zložkou modelu, ktorý ovplyvňuje mieru *diferencovania* (🎓 Pamätáte si na diferencovanie 👆?) použitého na časový rad.
`q`: parameter súvisiaci so zložkou kĺzavého priemeru modelu.

> Poznámka: Ak vaše údaje vykazujú sezónnosť – ako je to aj v tomto prípade –, použijeme sezónny model ARIMA (SARIMA). V takom prípade treba použiť ďalšiu skupinu parametrov: `P`, `D`, a `Q` ktoré vyjadrujú rovnaké vzťahy ako `p`, `d`, a `q`, no zodpovedajú sezónnym zložkám modelu.

1. Najprv nastavte požadovanú hodnotu horizontu. Skúsme 3 hodiny:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Výber najlepších hodnôt parametrov modelu ARIMA môže byť náročný, pretože je do istej miery subjektívny a časovo náročný. Môžete zvážiť použitie funkcie `auto_arima()` z knižnice [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Zatiaľ skúste manuálne vybrať niekoľko hodnôt a nájsť vhodný model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Vypíše sa tabuľka výsledkov.

Vytvorili ste svoj prvý model! Teraz musíme nájsť spôsob, ako ho vyhodnotiť.

### Vyhodnotenie modelu

Pri vyhodnocovaní modelu môžete vykonať takzvané `walk forward` overovanie. V praxi sa modely časových radov znova trénujú vždy, keď sú k dispozícii nové údaje. Model tak môže v každom časovom kroku vytvoriť čo najlepšiu predpoveď.

Pomocou tejto techniky začnite na začiatku časového radu a natrénujte model na tréningovej množine údajov. Potom predpovedzte hodnotu v nasledujúcom časovom kroku. Predpoveď sa porovná so známou hodnotou. Tréningová množina sa následne rozšíri o túto známu hodnotu a postup sa zopakuje.

> Poznámka: Aby bolo trénovanie efektívnejšie, ponechajte okno tréningovej množiny pevne veľké. Zakaždým, keď do nej pridáte nové pozorovanie, odstráňte pozorovanie zo začiatku množiny.

Tento postup poskytuje spoľahlivejší odhad toho, ako sa bude model správať v praxi. Vyžaduje si však vytvorenie veľkého počtu modelov, čo je výpočtovo náročné. Pri malom objeme údajov alebo jednoduchom modeli to neprekáža, pri veľkom rozsahu však môže ísť o problém.

Postupné overovanie vpred je zlatým štandardom vyhodnocovania modelov časových radov a odporúčame ho aj vo vašich projektoch.

1. Najprv vytvorte testovací dátový bod pre každý krok HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | load | load+1 | load+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Pomocou tohto prístupu s posuvným oknom vytvárajte predpovede pre testovacie údaje v cykle, ktorého počet opakovaní zodpovedá dĺžke testovacích údajov:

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

    Môžete sledovať priebeh trénovania:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Porovnajte predpovede so skutočným zaťažením:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Výstup
    |     |            | timestamp | h   | predpoveď | skutočná hodnota   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Skontrolujte presnosť modelu

Presnosť modelu skontrolujete testovaním jeho priemernej absolútnej percentuálnej chyby (MAPE) vo všetkých predikciách.

> **🧮 Ukážte mi matematiku**
>
> ![MAPE](../../../../translated_images/sk/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) sa používa na vyjadrenie presnosti predikcie ako pomeru definovaného vyššie uvedeným vzorcom. Rozdiel medzi skutočnou<sub>t</sub> a predikovanou<sub>t</sub> sa vydelí skutočnou<sub>t</sub>. „Absolútna hodnota v tomto výpočte sa sčíta pre každý predikovaný časový bod a vydelí počtom prispôsobených bodov n.“ [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Vyjadrite rovnicu v kóde:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Vypočítajte MAPE pre jeden krok:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE predikcie na jeden krok:  0.5570581332313952 %

1. Vypíšte MAPE viacstupňovej predikcie:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Čím nižšie číslo, tým lepšie: predikcia s MAPE 10 sa v priemere líši o 10 %.

1. Ako vždy, tento druh merania presnosti sa však ľahšie posudzuje vizuálne, preto si ho znázornime v grafe:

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

    ![model časového radu](../../../../translated_images/sk/accuracy.2c47fe1bf15f44b3.webp)

🏆 Veľmi pekný graf zobrazujúci model s dobrou presnosťou. Výborne!!

---

## 🚀Výzva

Preskúmajte rôzne spôsoby testovania presnosti modelu časového radu. V tejto lekcii sme sa venovali MAPE, ale existujú aj iné metódy? Vyhľadajte ich a urobte si o nich poznámky. Užitočný dokument nájdete [tu](https://otexts.com/fpp2/accuracy.html)

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Opakovanie a samostatné štúdium

Táto lekcia sa zaoberá iba základmi predpovedania časových radov pomocou ARIMA. Nájdite si čas na prehĺbenie svojich vedomostí a preskúmajte [tento repozitár](https://microsoft.github.io/forecasting/) a jeho rôzne typy modelov, aby ste sa dozvedeli o ďalších spôsoboch tvorby modelov časových radov.

## Zadanie

[Nový model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->