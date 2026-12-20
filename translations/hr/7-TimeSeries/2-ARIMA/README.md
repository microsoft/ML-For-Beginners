# Prognoziranje vremenskih nizova pomoću ARIMA-e

U prethodnoj ste lekciji naučili nešto o prognoziranju vremenskih nizova i učitali skup podataka koji prikazuje promjene električnog opterećenja tijekom određenog razdoblja.

[![Uvod u ARIMA-u](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kliknite gornju sliku da biste pogledali videozapis: Kratak uvod u ARIMA modele. Primjer je prikazan u R-u, no koncepti su univerzalni.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Uvod

U ovoj ćete lekciji otkriti poseban način izrade modela pomoću [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA modeli osobito su prikladni za prilagodbu podacima koji pokazuju [nestacionarnost](https://wikipedia.org/wiki/Stationary_process).

## Opći koncepti

Da biste mogli raditi s ARIMA-om, morate poznavati neke koncepte:

- 🎓 **Stacionarnost**. U statističkom kontekstu stacionarnost se odnosi na podatke čija se distribucija ne mijenja pomakom u vremenu. Nestacionarni podaci pokazuju promjene uzrokovane trendovima koje je potrebno transformirati kako bi se mogli analizirati. Primjerice, sezonalnost može uzrokovati promjene u podacima, a može se ukloniti postupkom „sezonskog diferenciranja”.

- 🎓 **[Diferenciranje](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Diferenciranje podataka, također u statističkom kontekstu, postupak je transformacije nestacionarnih podataka u stacionarne uklanjanjem njihova promjenjivog trenda. „Diferenciranje uklanja promjene razine vremenskog niza, čime se uklanjaju trend i sezonalnost te posljedično stabilizira srednja vrijednost vremenskog niza.” [Rad autora Shixionga i sur.](https://arxiv.org/abs/1904.07632)

## ARIMA u kontekstu vremenskih nizova

Razložimo dijelove ARIMA-e kako bismo bolje razumjeli kako nam pomaže modelirati vremenske nizove i na temelju njih izrađivati prognoze.

- **AR – za autoregresiju**. Autoregresivni modeli, kao što im ime govori, gledaju unatrag u vremenu kako bi analizirali prethodne vrijednosti u podacima i izveli pretpostavke o njima. Te prethodne vrijednosti nazivaju se „pomacima”. Primjer bi bili podaci koji prikazuju mjesečnu prodaju olovaka. Ukupna prodaja za svaki mjesec smatrala bi se „promjenjivom varijablom” u skupu podataka. Ovaj se model izrađuje tako da se „promjenjiva varijabla od interesa regresira na vlastite pomaknute ((tj. prethodne) vrijednosti.” [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – za integraciju**. Za razliku od sličnih modela „ARMA”, slovo „I” u ARIMA-i odnosi se na njezin *[integrirani](https://wikipedia.org/wiki/Order_of_integration)* aspekt. Podaci su „integrirani” kada se primjenjuju koraci diferenciranja kako bi se uklonila nestacionarnost.

- **MA – za pomični prosjek**. Aspekt [pomičnog prosjeka](https://wikipedia.org/wiki/Moving-average_model) ovog modela odnosi se na izlaznu varijablu koja se određuje promatranjem trenutačnih i prethodnih vrijednosti pomaka.

Ukratko: ARIMA se upotrebljava za što bolju prilagodbu modela posebnom obliku podataka vremenskih nizova.

## Vježba – izradite ARIMA model

Otvorite [_/radnu_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) mapu u ovoj lekciji i pronađite datoteku [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Pokrenite bilježnicu da biste učitali `statsmodels` Pythonovu biblioteku; trebat će vam za ARIMA modele.

1. Učitajte potrebne biblioteke

1. Sada učitajte još nekoliko biblioteka korisnih za crtanje podataka:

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

1. Učitajte podatke iz datoteke `/data/energy.csv` u Pandasov DataFrame i pogledajte ih:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Prikažite sve dostupne podatke o energiji od siječnja 2012. do prosinca 2014. Ne bi trebalo biti iznenađenja jer smo te podatke vidjeli u prethodnoj lekciji:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Sada izradimo model!

### Izradite skupove za treniranje i testiranje

Podijelite satna očitanja prema vremenu, bez njihova miješanja. Za treniranje najprije upotrijebite ranija očitanja, a zatim provjerite prognoze u odnosu na kasnija očitanja koja još nisu bila dostupna u trenutku izrade svake prognoze.

1. Za treniranje upotrijebite razdoblje od 1. studenoga do 29. prosinca 2014. Posljednjih 48 sati, 30. i 31. prosinca, ostavite za testiranje:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Prikažite razlike:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![podaci za treniranje i testiranje](../../../../translated_images/hr/train-test.8928d14e5b91fc94.webp)

### Pripremite podatke za treniranje

Sada pripremite podatke za treniranje filtriranjem i skaliranjem. Filtrirajte skup podataka tako da obuhvaća samo potrebna vremenska razdoblja i stupce, a skaliranjem osigurajte da se podaci preslikaju u interval od 0 do 1.

1. Filtrirajte izvorni skup podataka tako da za svaki skup obuhvaća samo prethodno navedena vremenska razdoblja te samo potrebni stupac „load” i datum:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Možete vidjeti oblik podataka:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skalirajte podatke tako da budu u rasponu (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Prikažite izvorne i skalirane podatke:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![izvorni](../../../../translated_images/hr/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/hr/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Sada kada ste skalirane podatke prilagodili, možete skalirati testne podatke:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementirajte ARIMA

Vrijeme je za implementaciju ARIMA-e! Sada ćete upotrijebiti `statsmodels` biblioteku koju ste ranije instalirali.

Sada trebate slijediti nekoliko koraka

   1. Definirajte model pozivom funkcije `SARIMAX()` i prosljeđivanjem parametara modela: parametara p, d i q te parametara P, D i Q.
   2. Pripremite model za podatke za treniranje pozivom funkcije fit() funkciju.
   3. Izradite prognoze pozivom funkcije `forecast()` i odredite broj koraka (koje `horizon`) treba prognozirati.

> 🎓 Čemu služe svi ti parametri? U ARIMA modelu upotrebljavaju se 3 parametra za modeliranje glavnih značajki vremenskog niza: sezonalnosti, trenda i šuma. Ti su parametri:

`p`: parametar povezan s autoregresivnim dijelom modela, koji uključuje *prošle* vrijednosti.
`d`: parametar povezan s integriranim dijelom modela, koji utječe na količinu *diferenciranja* (🎓 Sjećate se diferenciranja 👆?) koje treba primijeniti na vremenski niz.
`q`: parametar povezan s dijelom modela koji se odnosi na pomični prosjek.

> Napomena: ako vaši podaci imaju sezonsku značajku — a ovi je imaju — upotrijebite sezonski ARIMA model (SARIMA). U tom slučaju morate upotrijebiti drugi skup parametara: `P`, `D`, i `Q` koji opisuju iste odnose kao parametri `p`, `d`, i `q`, ali odgovaraju sezonskim komponentama modela.

1. Najprije postavite željenu vrijednost horizonta. Pokušajmo s 3 sata:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Odabir najboljih vrijednosti parametara ARIMA modela može biti zahtjevan jer je donekle subjektivan i dugotrajan. Možete razmotriti upotrebu funkcije `auto_arima()` biblioteke [`pyramid` biblioteka](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Zasad pokušajte ručno odabrati neke vrijednosti kako biste pronašli dobar model.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Ispisat će se tablica rezultata.

Izradili ste svoj prvi model! Sada trebamo pronaći način da ga procijenimo.

### Procijenite svoj model

Gornji sažetak opisuje prilagodbu podacima za treniranje. Da biste vidjeli koliko dobro model prognozira sljedeće sate, upotrijebite **evaluaciju pomicanjem unaprijed**. Petlja u nastavku prilagođava model najnovijim 720 satnim očitanjima i prognozira sljedeća tri sata prije nego što vidi njihova očitanja opterećenja.

Nakon svake prognoze dodajte samo prvo novoopaženo očitanje opterećenja i uklonite najstarije očitanje. Sljedeća prognoza počinje sat vremena kasnije, a ne tri sata kasnije. Tako se veličina prozora za treniranje ne mijenja, premda prilagodba modela u svakom koraku oduzima vrijeme.

1. Najprije izradite jednu točku testnih podataka za svaki korak HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | opterećenje | opterećenje+1 | opterećenje+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Prognozirajte testne podatke pristupom s kliznim prozorom u petlji čija je duljina jednaka duljini testnih podataka:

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

    Možete pratiti kako se odvija treniranje:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Usporedite prognoze sa stvarnim opterećenjem:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Izlaz
    |     |            | vremenska oznaka | h   | prognoza | stvarno   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Provjerite točnost modela

Provjerite točnost modela izračunom srednje apsolutne postotne pogreške (MAPE) za sve prognoze.

> **🧮 Pokažite mi matematiku**
>
> ![MAPE](../../../../translated_images/hr/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) upotrebljava se za prikaz točnosti prognoze kao omjera definiranog gornjom formulom. Razlika između stvarne vrijednosti<sub>t</sub> i prognozirane vrijednosti<sub>t</sub> dijeli se stvarnom vrijednošću<sub>t</sub>. „Apsolutna vrijednost u ovom se izračunu zbraja za svaku prognoziranu vremensku točku i dijeli brojem prilagođenih točaka n.” [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Zapišite jednadžbu u kodu:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Izračunajte MAPE za jedan korak:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE prognoze za jedan korak:  0.5570581332313952 %

1. Ispišite MAPE prognoze za više koraka:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Niža vrijednost MAPE-a je bolja. Kao početnu vrijednost pokušajte prognozirati posljednje zabilježeno opterećenje za sva tri sata svake prognoze. Usporedite pogrešku te metode s pogreškom modela za iste testne sate, jedan horizont prognoze po jedan.

1. No, kao i uvijek, ovakvu je mjeru točnosti lakše razumjeti kad je vidimo prikazanu, pa je nacrtajmo:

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

    ![model vremenskih nizova](../../../../translated_images/hr/accuracy.2c47fe1bf15f44b3.webp)

U kojim dijelovima prognoza dobro prati opterećenje, a u kojima propušta vrhunac?

---

## 🚀Izazov

Istražite načine za testiranje točnosti modela vremenskih nizova. U ovoj smo se lekciji dotaknuli MAPE-a, no postoje li druge metode koje biste mogli upotrijebiti? Istražite ih i napravite bilješke. Koristan dokument možete pronaći [ovdje](https://otexts.com/fpp2/accuracy.html)

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ponavljanje i samostalno učenje

Ova lekcija dotiče se samo osnova predviđanja vremenskih nizova pomoću modela ARIMA. Odvojite malo vremena da produbite svoje znanje istražujući [ovaj repozitorij](https://microsoft.github.io/forecasting/) i njegove različite vrste modela da biste naučili druge načine izrade modela vremenskih nizova.

## Zadatak

[Novi model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->