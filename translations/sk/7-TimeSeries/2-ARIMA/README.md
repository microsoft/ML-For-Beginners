# Predpovedanie časových radov pomocou ARIMA

V predchádzajúcej lekcii ste sa dozvedeli niečo o predpovedaní časových radov a načítali ste súbor údajov zobrazujúci kolísanie elektrického zaťaženia v určitom časovom období.

[![Úvod do ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: Stručný úvod do modelov ARIMA. Príklad je spracovaný v jazyku R, ale koncepty sú univerzálne.

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Úvod

V tejto lekcii sa oboznámite s konkrétnym spôsobom vytvárania modelov pomocou [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modely ARIMA sú obzvlášť vhodné na prispôsobenie údajom, ktoré vykazujú [nestacionaritu](https://wikipedia.org/wiki/Stationary_process).

## Všeobecné pojmy

Aby ste mohli pracovať s ARIMA, mali by ste poznať niekoľko pojmov:

- 🎓 **Stacionarita**. Zo štatistického hľadiska sa stacionarita vzťahuje na údaje, ktorých rozdelenie sa pri časovom posune nemení. Nestacionárne údaje teda vykazujú kolísanie spôsobené trendmi, ktoré je pred analýzou potrebné transformovať. Kolísanie údajov môže napríklad spôsobovať sezónnosť, ktorú možno odstrániť procesom „sezónneho diferencovania“.

- 🎓 **[Diferencovanie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Diferencovanie údajov zo štatistického hľadiska označuje proces transformácie nestacionárnych údajov na stacionárne odstránením ich nekonštantného trendu. „Diferencovanie odstraňuje zmeny úrovne časového radu, čím eliminuje trend a sezónnosť a následne stabilizuje priemer časového radu.“ [Článok od Shixionga a kol.](https://arxiv.org/abs/1904.07632)

## ARIMA v kontexte časových radov

Rozoberme si jednotlivé časti ARIMA, aby sme lepšie pochopili, ako nám pomáha modelovať časové rady a vytvárať ich predpovede.

- **AR – autoregresívny model**. Autoregresívne modely, ako napovedá ich názov, sa pri analýze predchádzajúcich hodnôt údajov a vytváraní predpokladov o nich pozerajú „do minulosti“. Tieto predchádzajúce hodnoty sa nazývajú „oneskorenia“. Príkladom môžu byť údaje o mesačnom predaji ceruziek. Celkový predaj za každý mesiac by sa v súbore údajov považoval za „premennú, ktorá sa vyvíja“. Tento model je zostavený tak, že „premenná, ktorá nás zaujíma, sa regresuje na svoje vlastné oneskorené (t. j. predchádzajúce) hodnoty.“ [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integrovaný model**. Na rozdiel od podobných modelov „ARMA“ sa písmeno „I“ v modeli ARIMA vzťahuje na jeho *[integrovanú](https://wikipedia.org/wiki/Order_of_integration)* zložku. Údaje sú „integrované“, keď sa použijú kroky diferencovania na odstránenie nestacionarity.

- **MA – model kĺzavého priemeru**. Zložka [kĺzavého priemeru](https://wikipedia.org/wiki/Moving-average_model) tohto modelu označuje výstupnú premennú, ktorá sa určuje na základe aktuálnych a minulých hodnôt oneskorení.

Stručne povedané: ARIMA sa používa na čo najpresnejšie prispôsobenie modelu špecifickému tvaru údajov časového radu.

## Cvičenie – vytvorenie modelu ARIMA

Otvorte [_/pracovný_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) priečinok tejto lekcie a nájdite súbor [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Spustením poznámkového bloku načítajte `statsmodels` knižnicu Pythonu; budete ju potrebovať pre modely ARIMA.

1. Načítajte potrebné knižnice

1. Teraz načítajte niekoľko ďalších knižníc, ktoré sa hodia na vykresľovanie údajov:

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

1. Vykreslite všetky dostupné údaje o energii od januára 2012 do decembra 2014. Nemalo by vás nič prekvapiť, keďže tieto údaje sme videli v predchádzajúcej lekcii:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Teraz vytvorme model!

### Vytvorenie tréningovej a testovacej množiny údajov

Rozdeľte hodinové merania podľa času bez premiešania ich poradia. Na trénovanie najskôr použite staršie merania a potom overte predpovede na neskorších meraniach, ktoré v čase vytvorenia jednotlivých predpovedí ešte neboli dostupné.

1. Na trénovanie použite obdobie od 1. novembra do 29. decembra 2014. Posledných 48 hodín, teda 30. a 31. december, ponechajte na testovanie:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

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

### Príprava údajov na trénovanie

Teraz musíte pripraviť údaje na trénovanie ich filtrovaním a škálovaním. Filtrujte súbor údajov tak, aby obsahoval iba potrebné časové obdobia a stĺpce, a škálujte ho, aby sa hodnoty premietli do intervalu 0 až 1.

1. Filtrujte pôvodný súbor údajov tak, aby každá množina obsahovala iba uvedené časové obdobia a potrebný stĺpec „load“ spolu s dátumom:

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

1. Škálujte údaje do rozsahu (0, 1).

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

1. Teraz, keď ste škálované údaje kalibrovali, môžete škálovať aj testovacie údaje:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementácia modelu ARIMA

Je čas implementovať model ARIMA! Teraz použijete knižnicu `statsmodels` ktorú ste nainštalovali predtým.

Teraz musíte vykonať niekoľko krokov

   1. Definujte model volaním `SARIMAX()` a zadaním parametrov modelu: parametrov p, d a q a parametrov P, D a Q.
   2. Pripravte model na tréningové údaje volaním funkcie fit() .
   3. Vytvorte predpovede volaním funkcie `forecast()` a zadaním počtu krokov (ktoré má model `horizon`) predpovedať.

> 🎓 Na čo slúžia všetky tieto parametre? V modeli ARIMA sa používajú 3 parametre, ktoré pomáhajú modelovať hlavné vlastnosti časového radu: sezónnosť, trend a šum. Tieto parametre sú:

`p`: parameter súvisiaci s autoregresívnou zložkou modelu, ktorá zahŕňa *minulé* hodnoty.
`d`: parameter súvisiaci s integrovanou zložkou modelu, ktorý ovplyvňuje mieru *diferencovania* (🎓 Pamätáte si na diferencovanie 👆?) použitú v časovom rade.
`q`: parameter súvisiaci so zložkou kĺzavého priemeru modelu.

> Poznámka: Ak majú vaše údaje sezónnu zložku – a v tomto prípade ju majú –, použijeme sezónny model ARIMA (SARIMA). V takom prípade treba použiť ďalšiu skupinu parametrov: `P`, `D`, a `Q` ktoré opisujú rovnaké vzťahy ako parametre `p`, `d`, a `q`, ale zodpovedajú sezónnym zložkám modelu.

1. Najskôr nastavte požadovaný horizont. Skúsme 3 hodiny:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Výber najvhodnejších hodnôt parametrov modelu ARIMA môže byť náročný, pretože je do istej miery subjektívny a časovo náročný. Môžete zvážiť použitie funkcie `auto_arima()` z knižnice [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Zatiaľ skúste ručne vybrať niekoľko hodnôt a nájsť vhodný model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Vypíše sa tabuľka s výsledkami.

Vytvorili ste svoj prvý model! Teraz musíme nájsť spôsob, ako ho vyhodnotiť.

### Vyhodnotenie modelu

Vyššie uvedený súhrn opisuje prispôsobenie modelu tréningovým údajom. Ak chcete zistiť, ako dobre model predpovedá nasledujúce hodiny, použite **vyhodnocovanie posúvaním vpred**. Nasledujúca slučka prispôsobí model najnovším 720 hodinovým meraniam a predpovie nasledujúce tri hodiny ešte predtým, než budú známe ich hodnoty zaťaženia.

Po každej predpovedi pridajte iba prvú novo pozorovanú hodnotu zaťaženia a odstráňte najstaršie meranie. Ďalšia predpoveď sa začne o hodinu neskôr, nie o tri hodiny. Veľkosť tréningového okna tak zostane rovnaká, hoci opätovné prispôsobenie modelu v každom kroku zaberie určitý čas.

1. Najskôr vytvorte testovací dátový bod pre každý krok HORIZON.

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

1. Vytvorte predpovede pre testovacie údaje pomocou tohto prístupu s posúvajúcim sa oknom v slučke, ktorej počet opakovaní zodpovedá dĺžke testovacích údajov:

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
    |     |            | timestamp | h   | prediction | actual   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Overenie presnosti modelu

Overte presnosť modelu výpočtom strednej absolútnej percentuálnej chyby (MAPE) pre všetky predpovede.

> **🧮 Ukážte mi výpočet**
>
> ![MAPE](../../../../translated_images/sk/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) sa používa na vyjadrenie presnosti predpovedí ako pomer definovaný vyššie uvedeným vzorcom. Rozdiel medzi skutočnou hodnotou<sub>t</sub> a predpovedanou hodnotou<sub>t</sub> sa vydelí skutočnou hodnotou<sub>t</sub>. „Absolútna hodnota tohto výpočtu sa sčíta pre každý predpovedaný časový bod a vydelí počtom prispôsobených bodov n.“ [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Zapíšte rovnicu do kódu:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Vypočítajte MAPE pre jeden krok:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE predpovede na jeden krok:  0.5570581332313952 %

1. Vypíšte MAPE pre viacstupňovú predpoveď:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Nižšia hodnota MAPE je lepšia. Ako základnú referenciu skúste predpovedať posledné pozorované zaťaženie pre všetky tri hodiny každej predpovede. Porovnajte chybu tejto metódy s chybou modelu pre tie isté testovacie hodiny, vždy po jednom predikčnom horizonte.

1. Ako vždy, tento typ merania presnosti si najľahšie predstavíme vizuálne, preto ho vykreslime:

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

V ktorých prípadoch predpoveď dobre sleduje zaťaženie a kedy nezachytí jeho maximum?

---

## 🚀Výzva

Preskúmajte spôsoby testovania presnosti modelu časového radu. V tejto lekcii sme sa venovali MAPE, ale existujú aj iné metódy, ktoré by ste mohli použiť? Preskúmajte ich a doplňte k nim poznámky. Užitočný dokument nájdete [tu](https://otexts.com/fpp2/accuracy.html)

## [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Opakovanie a samostatné štúdium

Táto lekcia sa venuje iba základom prognózovania časových radov pomocou ARIMA. Nájdite si čas na prehĺbenie svojich znalostí tým, že preskúmate [tento repozitár](https://microsoft.github.io/forecasting/) a jeho rôzne typy modelov, aby ste sa naučili ďalšie spôsoby vytvárania modelov časových radov.

## Zadanie

[Nový model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->