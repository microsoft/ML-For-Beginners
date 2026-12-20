# Napovedovanje časovnih vrst z ARIMA

V prejšnji lekciji ste se naučili nekaj o napovedovanju časovnih vrst in naložili nabor podatkov, ki prikazuje nihanje električne obremenitve v določenem časovnem obdobju.

[![Uvod v ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknite zgornjo sliko za ogled videoposnetka: Kratek uvod v modele ARIMA. Primer je prikazan v R, vendar so koncepti univerzalni.

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Uvod

V tej lekciji boste spoznali poseben način gradnje modelov z uporabo [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modeli ARIMA so posebej primerni za prilagajanje podatkom, ki kažejo [nestacionarnost](https://wikipedia.org/wiki/Stationary_process).

## Splošni pojmi

Za delo z ARIMA morate poznati nekaj pojmov:

- 🎓 **Stacionarnost**. V statističnem smislu se stacionarnost nanaša na podatke, katerih porazdelitev se pri časovnem premiku ne spremeni. Nestacionarni podatki pa kažejo nihanja zaradi trendov, ki jih je treba preoblikovati, da jih lahko analiziramo. Sezonskost lahko na primer povzroči nihanja v podatkih, ki jih je mogoče odpraviti s postopkom »sezonskega diferenciranja«.

- 🎓 **[Diferenciranje](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Diferenciranje podatkov se v statističnem smislu nanaša na postopek preoblikovanja nestacionarnih podatkov v stacionarne z odstranjevanjem njihovega nekonstantnega trenda. »Diferenciranje odstrani spremembe ravni časovne vrste, s čimer odpravi trend in sezonskost ter posledično stabilizira povprečje časovne vrste.« [Članek avtorjev Shixiong in sod.](https://arxiv.org/abs/1904.07632)

## ARIMA v kontekstu časovnih vrst

Razčlenimo posamezne dele ARIMA, da bomo bolje razumeli, kako nam pomaga modelirati časovne vrste in na njihovi podlagi napovedovati.

- **AR – za AutoRegressive (avtoregresijski)**. Avtoregresijski modeli, kot pove že ime, pogledajo v preteklost in analizirajo prejšnje vrednosti v podatkih ter o njih oblikujejo predpostavke. Te prejšnje vrednosti se imenujejo »zamiki«. Primer so podatki o mesečni prodaji svinčnikov. Skupna prodaja v posameznem mesecu bi bila v naboru podatkov »spreminjajoča se spremenljivka«. Model je zgrajen tako, da se »spreminjajoča se spremenljivka, ki nas zanima, regresira glede na lastne zamaknjene ((tj. predhodne)) vrednosti.« [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – za Integrated (integriran)**. V nasprotju s podobnimi modeli »ARMA« se črka »I« v ARIMA nanaša na njegov *[integrirani](https://wikipedia.org/wiki/Order_of_integration)* vidik. Podatki so »integrirani«, kadar se uporabijo koraki diferenciranja za odpravo nestacionarnosti.

- **MA – za Moving Average (drseče povprečje)**. Vidik [drsečega povprečja](https://wikipedia.org/wiki/Moving-average_model) tega modela se nanaša na izhodno spremenljivko, določeno z opazovanjem trenutnih in preteklih vrednosti zamikov.

Skratka: ARIMA se uporablja za čim boljše prilagajanje modela posebni obliki podatkov časovnih vrst.

## Vaja – izdelava modela ARIMA

Odprite [_/delovno_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) mapo v tej lekciji in poiščite datoteko [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Zaženite zvezek, da naložite knjižnico `statsmodels` Python; potrebovali jo boste za modele ARIMA.

1. Naložite potrebne knjižnice

1. Zdaj naložite še nekaj knjižnic, uporabnih za prikaz podatkov:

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

1. Naložite podatke iz datoteke `/data/energy.csv` v podatkovni okvir Pandas in si jih oglejte:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Prikažite vse razpoložljive podatke o energiji od januarja 2012 do decembra 2014. Ne bi smelo biti presenečenj, saj smo te podatke videli že v prejšnji lekciji:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Zdaj izdelajmo model!

### Ustvarite učne in testne nabore podatkov

Razdelite urne odčitke po času, ne da bi jih premešali. Za učenje najprej uporabite starejše odčitke, nato pa napovedi preverite glede na poznejše odčitke, ki v času posamezne napovedi še niso bili na voljo.

1. Za učenje uporabite obdobje od 1. novembra do 29. decembra 2014. Zadnjih 48 ur, 30. in 31. december, prihranite za testiranje:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Vizualizirajte razlike:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![učni in testni podatki](../../../../translated_images/sl/train-test.8928d14e5b91fc94.webp)

### Pripravite podatke za učenje

Zdaj morate podatke pripraviti za učenje, tako da jih filtrirate in skalirate. Nabor podatkov filtrirajte tako, da vključuje le potrebna časovna obdobja in stolpce, nato pa ga skalirajte, da bodo vrednosti v intervalu od 0 do 1.

1. Izvirni nabor podatkov filtrirajte tako, da za vsak nabor vključuje samo zgoraj navedena časovna obdobja ter samo potrebni stolpec »load« in datum:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Ogledate si lahko obliko podatkov:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skalirajte podatke na razpon (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Vizualizirajte izvirne in skalirane podatke:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![izvirni](../../../../translated_images/sl/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/sl/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Zdaj, ko ste skalirane podatke umerili, lahko skalirate še testne podatke:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementacija ARIMA

Čas je za implementacijo ARIMA! Zdaj boste uporabili knjižnico `statsmodels` ki ste jo namestili prej.

Zdaj morate izvesti več korakov

   1. Določite model tako, da pokličete `SARIMAX()` in podate parametre modela: parametre p, d in q ter parametre P, D in Q.
   2. Pripravite model za učne podatke tako, da pokličete funkcijo fit() .
   3. Ustvarite napovedi tako, da pokličete funkcijo `forecast()` in določite število korakov (za `horizon`) napovedovanje.

> 🎓 Čemu so namenjeni vsi ti parametri? V modelu ARIMA so trije parametri, ki pomagajo modelirati glavne vidike časovne vrste: sezonskost, trend in šum. Ti parametri so:

`p`: parameter, povezan z avtoregresijskim vidikom modela, ki vključuje *pretekle* vrednosti.
`d`: parameter, povezan z integriranim delom modela, ki vpliva na količino *diferenciranja* (🎓 Se spomnite diferenciranja 👆?) ki ga je treba uporabiti za časovno vrsto.
`q`: parameter, povezan z delom modela za drseče povprečje.

> Opomba: če imajo vaši podatki sezonski vidik – naši ga imajo – uporabimo sezonski model ARIMA (SARIMA). V tem primeru morate uporabiti še en nabor parametrov: `P`, `D`, in `Q` ki opisujejo enake povezave kot `p`, `d`, in `q`, vendar ustrezajo sezonskim komponentam modela.

1. Najprej nastavite želeno vrednost horizonta. Poskusimo s 3 urami:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Izbira najprimernejših vrednosti parametrov modela ARIMA je lahko zahtevna, saj je nekoliko subjektivna in časovno potratna. Razmislite lahko o uporabi funkcije `auto_arima()` iz knjižnice [`pyramid` ;](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Za zdaj poskusite ročno izbrati nekaj vrednosti in poiskati dober model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Izpiše se tabela rezultatov.

Izdelali ste svoj prvi model! Zdaj moramo poiskati način, kako ga ovrednotiti.

### Ocenite svoj model

Zgornji povzetek opisuje prileganje učnim podatkom. Če želite preveriti, kako dobro model napoveduje poznejše ure, uporabite **vrednotenje z drsečim izvorom napovedi**. Spodnja zanka prilagodi model najnovejšim 720 urnim odčitkom in napove naslednje tri ure, preden so njihove obremenitve znane.

Po vsaki napovedi dodajte samo prvo na novo opaženo obremenitev in odstranite najstarejši odčitek. Naslednja napoved se začne eno uro pozneje, ne tri ure pozneje. Tako ostane učno okno enako veliko, čeprav ponovno prilagajanje modela na vsakem koraku vzame nekaj časa.

1. Najprej ustvarite testno podatkovno točko za vsak korak HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | obremenitev | obremenitev+1 | obremenitev+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Napovedi za testne podatke ustvarite s tem pristopom drsečega okna v zanki, katere velikost je enaka dolžini testnih podatkov:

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

    Opazujete lahko potek učenja:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Primerjajte napovedi z dejansko obremenitvijo:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Izhod
    |     |            | časovni žig | h   | napoved | dejanska vrednost   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Preverite natančnost modela

Natančnost modela preverite z izračunom njegove povprečne absolutne odstotne napake (MAPE) za vse napovedi.

> **🧮 Pokaži mi matematiko**
>
> ![MAPE](../../../../translated_images/sl/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) se uporablja za prikaz natančnosti napovedi kot razmerja, opredeljenega z zgornjo formulo. Razlika med dejansko vrednostjo<sub>t</sub> in napovedano vrednostjo<sub>t</sub> se deli z dejansko vrednostjo<sub>t</sub>. »Absolutna vrednost v tem izračunu se sešteje za vsako napovedano časovno točko in deli s številom prilagojenih točk n.« [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Zapišite enačbo v kodi:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Izračunajte MAPE za en korak:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE napovedi za en korak:  0.5570581332313952 %

1. Izpišite MAPE večkoračne napovedi:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Nižja vrednost MAPE je boljša. Za primerjavo poskusite napovedati zadnjo opaženo obremenitev za vse tri ure vsake napovedi. Primerjajte njeno napako z napako modela za iste testne ure, eno napovedno obdobje naenkrat.

1. Kot vedno pa je tovrstno meritev natančnosti lažje razumeti, če jo prikažemo, zato jo prikažimo na grafu:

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

    ![model časovne vrste](../../../../translated_images/sl/accuracy.2c47fe1bf15f44b3.webp)

Kje napoved dobro sledi obremenitvi in kje zgreši vrh?

---

## 🚀Izziv

Raziščite načine preverjanja natančnosti modela časovne vrste. V tej lekciji smo obravnavali MAPE, vendar ali lahko uporabite tudi druge metode? Raziščite jih in jih opišite. Uporaben dokument je na voljo [tukaj](https://otexts.com/fpp2/accuracy.html)

## [Kviz po lekciji](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ponavljanje in samostojno učenje

Ta lekcija obravnava le osnove napovedovanja časovnih vrst z ARIMA. Vzemite si nekaj časa za poglobitev znanja tako, da raziščete [ta repozitorij](https://microsoft.github.io/forecasting/) in njegove različne vrste modelov, da se naučite drugih načinov gradnje modelov časovnih vrst.

## Naloga

[Nov model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->