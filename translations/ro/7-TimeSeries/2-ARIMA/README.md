# Prognoza seriilor temporale cu ARIMA

În lecția anterioară, ai aflat câte ceva despre prognoza seriilor temporale și ai încărcat un set de date care arată fluctuațiile sarcinii electrice într-o anumită perioadă.

[![Introducere în ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Dă clic pe imaginea de mai sus pentru a viziona un videoclip: o scurtă introducere în modelele ARIMA. Exemplul este realizat în R, dar conceptele sunt universale.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Introducere

În această lecție, vei descoperi o modalitate specifică de a construi modele cu [ARIMA: *A*uto*R*egresiv *I*ntegrat *M*obilă *A*medie](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Modelele ARIMA sunt deosebit de potrivite pentru ajustarea datelor care prezintă [nestacionaritate](https://wikipedia.org/wiki/Stationary_process).

## Concepte generale

Pentru a putea lucra cu ARIMA, trebuie să cunoști câteva concepte:

- 🎓 **Staționaritate**. Din punct de vedere statistic, staționaritatea se referă la date a căror distribuție nu se modifică în timp. Prin urmare, datele nestacionare prezintă fluctuații cauzate de tendințe, care trebuie transformate pentru a putea fi analizate. De exemplu, sezonalitatea poate introduce fluctuații în date, care pot fi eliminate printr-un proces de „diferențiere sezonieră”.

- 🎓 **[Diferențiere](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Din punct de vedere statistic, diferențierea datelor este procesul de transformare a datelor nestacionare în date staționare prin eliminarea tendinței lor neconstante. „Diferențierea elimină modificările nivelului unei serii temporale, înlăturând tendința și sezonalitatea și, prin urmare, stabilizând media seriei temporale.” [Articol de Shixiong și colab.](https://arxiv.org/abs/1904.07632)

## ARIMA în contextul seriilor temporale

Să analizăm componentele ARIMA pentru a înțelege mai bine cum ne ajută să modelăm seriile temporale și să facem predicții pe baza lor.

- **AR – autoregresiv**. Modelele autoregresive, după cum sugerează și numele, privesc „înapoi” în timp pentru a analiza valorile anterioare din datele tale și a face presupuneri pe baza lor. Aceste valori anterioare se numesc „decalaje”. Un exemplu ar fi un set de date care arată vânzările lunare de creioane. Totalul vânzărilor din fiecare lună ar fi considerat o „variabilă evolutivă” în setul de date. Acest model este construit astfel: „variabila evolutivă de interes este regresată în funcție de propriile valori decalate (adică, valorile) anterioare.” [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integrat**. Spre deosebire de modelele similare „ARMA”, litera „I” din ARIMA se referă la aspectul său *[integrat](https://wikipedia.org/wiki/Order_of_integration)* . Datele sunt „integrate” când se aplică pași de diferențiere pentru a elimina nestacionaritatea.

- **MA – medie mobilă**. Aspectul de [medie mobilă](https://wikipedia.org/wiki/Moving-average_model) al acestui model se referă la variabila de ieșire, determinată prin observarea valorilor actuale și anterioare ale decalajelor.

Pe scurt: ARIMA este utilizat pentru a ajusta un model cât mai bine posibil la forma specifică a datelor unei serii temporale.

## Exercițiu – construirea unui model ARIMA

Deschide folderul [_/de lucru_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) din această lecție și găsește fișierul [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Rulează notebookul pentru a încărca biblioteca `statsmodels` Python; vei avea nevoie de ea pentru modelele ARIMA.

1. Încarcă bibliotecile necesare

1. Acum, încarcă încă câteva biblioteci utile pentru reprezentarea grafică a datelor:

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

1. Încarcă datele din fișierul `/data/energy.csv` într-un dataframe Pandas și examinează-le:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Reprezintă grafic toate datele disponibile despre energie din ianuarie 2012 până în decembrie 2014. Nu ar trebui să existe surprize, deoarece am văzut aceste date în lecția anterioară:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Acum, să construim un model!

### Crearea seturilor de antrenare și testare

Datele sunt acum încărcate, așa că le poți împărți în seturi de antrenare și testare. Îți vei antrena modelul pe setul de antrenare. Ca de obicei, după ce modelul a terminat de antrenat, îi vei evalua acuratețea folosind setul de testare. Trebuie să te asiguri că setul de testare acoperă o perioadă ulterioară celei din setul de antrenare, astfel încât modelul să nu primească informații din perioade viitoare.

1. Alocă setului de antrenare o perioadă de două luni, de la 1 septembrie până la 31 octombrie 2014. Setul de testare va include perioada de două luni de la 1 noiembrie până la 31 decembrie 2014:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Deoarece aceste date reflectă consumul zilnic de energie, există un tipar sezonier puternic, dar consumul este cel mai asemănător cu cel din zilele recente.

1. Vizualizează diferențele:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![datele de antrenare și testare](../../../../translated_images/ro/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Pregătirea datelor pentru antrenare

Acum trebuie să pregătești datele pentru antrenare prin filtrarea și scalarea lor. Filtrează setul de date astfel încât să includă doar perioadele și coloanele de care ai nevoie, apoi scalează datele pentru a te asigura că valorile se încadrează în intervalul 0,1.

1. Filtrează setul de date original astfel încât să includă doar perioadele menționate pentru fiecare set și numai coloana necesară „load”, împreună cu data:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Poți vedea forma datelor:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Scalează datele astfel încât să se încadreze în intervalul (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Vizualizează datele originale și pe cele scalate:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![originale](../../../../translated_images/ro/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/ro/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Acum că ai calibrat datele scalate, poți scala datele de testare:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Implementarea ARIMA

A venit momentul să implementezi ARIMA! Vei folosi acum biblioteca `statsmodels` pe care ai instalat-o mai devreme.

Acum trebuie să urmezi câțiva pași

   1. Definește modelul apelând `SARIMAX()` și transmițându-i parametrii modelului: parametrii p, d și q, precum și parametrii P, D și Q.
   2. Pregătește modelul pentru datele de antrenare apelând funcția fit() .
   3. Fă predicții apelând funcția `forecast()` și specificând numărul de pași (pe care `horizon`) să îi prognozezi.

> 🎓 La ce folosesc toți acești parametri? Într-un model ARIMA, se folosesc 3 parametri pentru a modela principalele aspecte ale unei serii temporale: sezonalitatea, tendința și zgomotul. Acești parametri sunt:

`p`: parametrul asociat componentei autoregresive a modelului, care include valorile *anterioare* .
`d`: parametrul asociat componentei integrate a modelului, care influențează gradul de *diferențiere* (🎓 Îți amintești de diferențiere 👆?) aplicat unei serii temporale.
`q`: parametrul asociat componentei de medie mobilă a modelului.

> Notă: dacă datele tale au o componentă sezonieră — așa cum se întâmplă aici — folosim un model ARIMA sezonier (SARIMA). În acest caz, trebuie să folosești încă un set de parametri: `P`, `D`și `Q` care descriu aceleași asocieri ca parametrii `p`, `d`și `q`, dar corespund componentelor sezoniere ale modelului.

1. Începe prin a stabili orizontul preferat. Să încercăm 3 ore:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Alegerea celor mai potrivite valori pentru parametrii unui model ARIMA poate fi dificilă, deoarece este oarecum subiectivă și consumă mult timp. Ai putea lua în considerare utilizarea unei funcții `auto_arima()` din biblioteca [`pyramid` library](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Deocamdată, încearcă câteva selecții manuale pentru a găsi un model bun.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Se afișează un tabel cu rezultatele.

Ai construit primul tău model! Acum trebuie să găsim o modalitate de a-l evalua.

### Evaluează-ți modelul

Pentru a-ți evalua modelul, poți efectua așa-numita `walk forward` validare. În practică, modelele de serii temporale sunt reantrenate de fiecare dată când devin disponibile date noi. Astfel, modelul poate face cea mai bună prognoză la fiecare pas de timp.

Pornind de la începutul seriei temporale și folosind această tehnică, antrenează modelul pe setul de antrenare. Apoi fă o predicție pentru pasul de timp următor. Evaluează predicția comparând-o cu valoarea cunoscută. Extinde apoi setul de antrenare pentru a include valoarea cunoscută și repetă procesul.

> Notă: pentru o antrenare mai eficientă, ar trebui să păstrezi fixă fereastra setului de antrenare, astfel încât, de fiecare dată când adaugi o observație nouă în setul de antrenare, să elimini observația de la începutul setului.

Acest proces oferă o estimare mai robustă a performanței modelului în practică. Totuși, costul este unul computațional, deoarece trebuie create foarte multe modele. Acest lucru este acceptabil dacă setul de date este mic sau dacă modelul este simplu, dar poate deveni o problemă la scară mare.

Validarea cu avansare pas cu pas este standardul de aur pentru evaluarea modelelor de serii temporale și este recomandată pentru propriile proiecte.

1. Mai întâi, creează un punct de date de testare pentru fiecare pas din HORIZON.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | sarcină | sarcină+1 | sarcină+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Fă predicții pe datele de testare folosind această abordare cu fereastră glisantă, într-o buclă cu lungimea egală cu cea a datelor de testare:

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

    Poți urmări procesul de antrenare:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Compară predicțiile cu sarcina reală:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Rezultat
    |     |            | marcaj temporal | h   | predicție | real   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Verificarea acurateței modelului

Verifică acuratețea modelului calculând eroarea procentuală medie absolută (MAPE) pentru toate predicțiile.

> **🧮 Arată-mi matematica**
>
> ![MAPE](../../../../translated_images/ro/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) este folosită pentru a exprima acuratețea predicțiilor ca raport definit de formula de mai sus. Diferența dintre valoarea reală<sub>t</sub> și cea prezisă<sub>t</sub> este împărțită la valoarea reală<sub>t</sub>. „Valoarea absolută din acest calcul este însumată pentru fiecare moment prognozat și împărțită la numărul de puncte ajustate n.” [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Exprimă ecuația în cod:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Calculează MAPE pentru un singur pas:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE pentru prognoza unui singur pas:  0.5570581332313952 %

1. Afișează MAPE pentru prognoza pe mai mulți pași:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Cu cât numărul este mai mic, cu atât mai bine: reține că o prognoză cu o valoare MAPE de 10 are o abatere de 10%.

1. Dar, ca întotdeauna, este mai ușor să observi vizual acest tip de măsură a acurateței, așa că hai să reprezentăm grafic:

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

    ![un model de serii temporale](../../../../translated_images/ro/accuracy.2c47fe1bf15f44b3.webp)

🏆 Un grafic foarte reușit, care arată un model cu o acuratețe bună. Bravo!

---

## 🚀Provocare

Aprofundează metodele de verificare a acurateței unui model de serii temporale. În această lecție am abordat MAPE, dar ce alte metode ai putea folosi? Documentează-le și adaugă note. Poți găsi un document util [aici](https://otexts.com/fpp2/accuracy.html)

## [Chestionar de după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Recapitulare și studiu individual

Această lecție abordează doar noțiunile de bază ale prognozării seriilor temporale cu ARIMA. Alocă-ți timp pentru a-ți aprofunda cunoștințele explorând [acest depozit](https://microsoft.github.io/forecasting/) și diversele sale tipuri de modele, pentru a afla și alte modalități de a construi modele pentru serii temporale.

## Temă

[Un nou model ARIMA](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->