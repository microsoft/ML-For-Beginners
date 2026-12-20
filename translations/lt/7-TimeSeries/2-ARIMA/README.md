# Laiko eilučių prognozavimas naudojant ARIMA

Ankstesnėje pamokoje šiek tiek sužinojote apie laiko eilučių prognozavimą ir įkėlėte duomenų rinkinį, kuriame vaizduojami elektros energijos apkrovos svyravimai per tam tikrą laikotarpį.

[![Įvadas į ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Spustelėkite aukščiau esantį vaizdą, kad peržiūrėtumėte vaizdo įrašą: trumpą įvadą į ARIMA modelius. Pavyzdys pateiktas su R, tačiau sąvokos yra universalios.

## [Testas prieš paskaitą](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Įvadas

Šioje pamokoje sužinosite apie konkretų būdą kurti modelius naudojant [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA modeliai ypač tinka duomenims, kuriems būdingas [nestacionarumas](https://wikipedia.org/wiki/Stationary_process).

## Bendrosios sąvokos

Kad galėtumėte dirbti su ARIMA, turite žinoti kelias sąvokas:

- 🎓 **Stacionarumas**. Statistikoje stacionarumas reiškia, kad duomenų skirstinys nekinta, kai duomenys paslenkami laike. Taigi nestacionarių duomenų svyravimus lemia tendencijos, kurias reikia pašalinti, kad duomenis būtų galima analizuoti. Pavyzdžiui, sezoniškumas gali sukelti duomenų svyravimus, kuriuos galima pašalinti „sezoninio diferencijavimo“ procesu.

- 🎓 **[Diferencijavimas](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Statistikoje duomenų diferencijavimas – tai nestacionarių duomenų transformavimas į stacionarius pašalinant nekintančią tendenciją. „Diferencijavimas pašalina laiko eilutės lygio pokyčius, eliminuoja tendenciją ir sezoniškumą, todėl laiko eilutės vidurkis stabilizuojasi.“ [Shixiong ir kt. straipsnis](https://arxiv.org/abs/1904.07632)

## ARIMA laiko eilučių kontekste

Išskaidykime ARIMA dalis, kad geriau suprastume, kaip šis metodas padeda modeliuoti laiko eilutes ir pagal jas prognozuoti.

- **AR – autoregresinis modelis**. Autoregresiniai modeliai, kaip sufleruoja pavadinimas, analizuoja ankstesnes duomenų reikšmes, žvelgdami atgal laike, ir daro apie jas prielaidas. Šios ankstesnės reikšmės vadinamos vėliniais. Pavyzdžiui, duomenys gali rodyti mėnesinius pieštukų pardavimo rodiklius. Kiekvieno mėnesio bendras pardavimų skaičius duomenų rinkinyje būtų laikomas kintamuoju, kuris kinta laikui bėgant. Šis modelis sudaromas taip: „dominantis kintamasis regresuojamas pagal savo paties vėluojančias ((t. y. ankstesnes) reikšmes“. [Vikipedija](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – integruotasis modelis**. Skirtingai nei panašiuose ARMA modeliuose, ARIMA raidė I nurodo *[integruotąją](https://wikipedia.org/wiki/Order_of_integration)* modelio dalį. Duomenys yra integruoti, kai atliekami diferencijavimo veiksmai, siekiant pašalinti nestacionarumą.

- **MA – slenkamasis vidurkis**. Šio modelio [slenkamojo vidurkio](https://wikipedia.org/wiki/Moving-average_model) dalis nurodo išvesties kintamąjį, kuris nustatomas stebint dabartines ir ankstesnes vėlinių reikšmes.

Trumpai tariant, ARIMA naudojamas modelio pritaikymui prie specifinės laiko eilučių duomenų formos kuo tiksliau.

## Praktinė užduotis – sukurti ARIMA modelį

Atidarykite šios pamokos [_/darbinį_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) aplanką ir raskite failą [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Paleiskite bloknotą, kad įkeltumėte `statsmodels` Python biblioteką; jos reikės ARIMA modeliams.

1. Įkelkite reikiamas bibliotekas

1. Dabar įkelkite dar kelias bibliotekas, naudingas duomenims braižyti:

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

1. Įkelkite duomenis iš `/data/energy.csv` failo į Pandas duomenų rėmelį ir peržiūrėkite juos:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Pavaizduokite visus turimus energijos duomenis nuo 2012 m. sausio iki 2014 m. gruodžio. Staigmenų neturėtų būti, nes šiuos duomenis matėme ankstesnėje pamokoje:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Dabar sukurkime modelį!

### Sukurkite mokymo ir testavimo duomenų rinkinius

Padalykite valandinius rodmenis pagal laiką, jų nepermaišydami. Mokymui naudokite ankstesnius rodmenis, tada patikrinkite prognozes pagal vėlesnius rodmenis, kurie dar nebuvo prieinami prognozavimo metu.

1. Mokymui naudokite laikotarpį nuo 2014 m. lapkričio 1 d. iki gruodžio 29 d. Testavimui palikite paskutines 48 valandas – gruodžio 30 ir 31 d.:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Pavaizduokite skirtumus:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![mokymo ir testavimo duomenys](../../../../translated_images/lt/train-test.8928d14e5b91fc94.webp)

### Paruoškite duomenis mokymui

Dabar reikia paruošti duomenis mokymui – atlikti jų filtravimą ir mastelio keitimą. Išfiltruokite duomenų rinkinį, kad liktų tik reikiami laikotarpiai ir stulpeliai, o tada pakeiskite duomenų mastelį, kad reikšmės patektų į intervalą nuo 0 iki 1.

1. Išfiltruokite pradinį duomenų rinkinį, kad kiekvienam rinkiniui liktų tik minėti laikotarpiai ir reikiamas „load“ stulpelis bei data:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Matote duomenų formą:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Pakeiskite duomenų mastelį, kad reikšmės būtų intervale (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Pavaizduokite pradinius ir pakeisto mastelio duomenis:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![pradiniai duomenys](../../../../translated_images/lt/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/lt/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Dabar, kai pakeitėte mokymo duomenų mastelį, galite pakeisti ir testavimo duomenų mastelį:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Įgyvendinkite ARIMA

Laikas įgyvendinti ARIMA! Dabar naudosite `statsmodels` biblioteką, kurią įdiegėte anksčiau.

Dabar atlikite kelis veiksmus

   1. Apibrėžkite modelį iškviesdami `SARIMAX()` ir perduodami modelio parametrus: p, d ir q, taip pat P, D ir Q.
   2. Paruoškite modelį mokymo duomenims iškviesdami fit() funkciją.
   3. Pateikite prognozes iškviesdami `forecast()` funkciją ir nurodydami žingsnių skaičių (kurį `horizon`) prognozuoti.

> 🎓 Kam skirti visi šie parametrai? ARIMA modelyje naudojami 3 parametrai, padedantys modeliuoti pagrindinius laiko eilutės aspektus: sezoniškumą, tendenciją ir triukšmą. Šie parametrai yra:

`p`: parametras, susijęs su autoregresine modelio dalimi, į kurią įtraukiamos *ankstesnės* reikšmės.
`d`: parametras, susijęs su integruotąja modelio dalimi, nuo kurios priklauso, kiek kartų atlikti *diferencijavimą* (🎓 prisimenate diferencijavimą 👆?) laiko eilutei.
`q`: parametras, susijęs su slenkamojo vidurkio modelio dalimi.

> Pastaba. Jei jūsų duomenys pasižymi sezoniškumu, kaip ir šis duomenų rinkinys, naudojame sezoninį ARIMA modelį (SARIMA). Tokiu atveju reikia naudoti dar vieną parametrų rinkinį: `P`, `D`, ir `Q` kurie apibūdina tas pačias sąsajas kaip `p`, `d`, ir `q`, tačiau atitinka sezoninius modelio komponentus.

1. Pirmiausia nustatykite pageidaujamą prognozavimo horizontą. Pabandykime 3 valandas:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Parinkti tinkamiausias ARIMA modelio parametrų reikšmes gali būti sudėtinga, nes tai gana subjektyvus ir daug laiko užimantis darbas. Galite apsvarstyti galimybę naudoti `auto_arima()` funkciją iš [`pyramid` bibliotekos](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Kol kas pabandykite kelias reikšmes parinkti rankiniu būdu, kad rastumėte tinkamą modelį.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Išvedama rezultatų lentelė.

Sukūrėte savo pirmąjį modelį! Dabar reikia rasti būdą jį įvertinti.

### Įvertinkite savo modelį

Aukščiau pateikta suvestinė apibūdina mokymo duomenims pritaikytą modelį. Norėdami sužinoti, kaip gerai modelis prognozuoja vėlesnes valandas, naudokite **slenkamąjį vertinimą**. Toliau pateiktame cikle modelis pritaikomas pagal paskutinius 720 valandinių rodmenų ir prognozuojamos kitos trys valandos, dar nežinant nė vienos iš jų apkrovos reikšmės.

Po kiekvienos prognozės pridėkite tik pirmąją naujai stebėtą apkrovos reikšmę ir pašalinkite seniausią rodmenį. Kita prognozė pradedama po vienos, o ne trijų valandų. Taip mokymo lango dydis išlieka toks pats, nors kiekviename žingsnyje iš naujo pritaikyti modelį užtrunka.

1. Pirmiausia kiekvienam HORIZON žingsniui sukurkite po vieną testavimo duomenų tašką.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | apkrova | apkrova+1 | apkrova+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Atlikite testavimo duomenų prognozes naudodami šį slankiojo lango metodą ir ciklą, kurio ilgis lygus testavimo duomenų ilgiui:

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

    Galite stebėti, kaip vyksta mokymas:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Palyginkite prognozes su faktine apkrova:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Išvestis
    |     |            | laiko žyma | val.   | prognozė | faktinė reikšmė   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Patikrinkite modelio tikslumą

Patikrinkite modelio tikslumą apskaičiuodami vidutinę absoliutinę procentinę paklaidą (MAPE) pagal visas prognozes.

> **🧮 Parodykite matematiką**
>
> ![MAPE](../../../../translated_images/lt/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) naudojamas prognozės tikslumui parodyti kaip santykis, apibrėžtas aukščiau pateikta formule. Skirtumas tarp faktinės<sub>t</sub> ir prognozuotos<sub>t</sub> reikšmės dalijamas iš faktinės<sub>t</sub>. „Šio skaičiavimo absoliučiosios vertės susumuojamos kiekvienam prognozuotam laiko momentui ir padalijamos iš pritaikytų taškų skaičiaus n.“ [Vikipedija](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Užrašykite lygtį kode:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Apskaičiuokite vieno žingsnio MAPE:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Vieno žingsnio prognozės MAPE: 0.5570581332313952 %

1. Išveskite kelių žingsnių prognozės MAPE:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Kuo mažesnė MAPE reikšmė, tuo geriau. Palyginimui pabandykite visas tris kiekvienos prognozės valandas prognozuoti pagal paskutinę stebėtą apkrovą. Palyginkite šios prognozės paklaidą su modelio paklaida toms pačioms testavimo valandoms, po vieną prognozavimo horizontą.

1. Tačiau, kaip visada, tokį tikslumo matą lengviau suprasti jį pavaizdavus, tad nubraižykime jį:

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

    ![laiko eilučių modelis](../../../../translated_images/lt/accuracy.2c47fe1bf15f44b3.webp)

Kur prognozė tiksliai atitinka apkrovą, o kur nepataiko į piką?

---

## 🚀Iššūkis

Išsamiau panagrinėkite laiko eilučių modelio tikslumo testavimo būdus. Šioje pamokoje aptarėme MAPE, tačiau galbūt galima naudoti ir kitus metodus? Išsiaiškinkite ir aprašykite juos. Naudingą dokumentą rasite [čia](https://otexts.com/fpp2/accuracy.html)

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Apžvalga ir savarankiškas mokymasis

Šioje pamokoje aptariami tik ARIMA laiko eilučių prognozavimo pagrindai. Skirkite laiko pagilinti savo žinias, gilindamiesi į [šią saugyklą](https://microsoft.github.io/forecasting/) ir įvairius jos modelių tipus, kad sužinotumėte kitų būdų, kaip kurti laiko eilučių modelius.

## Užduotis

[Naujas ARIMA modelis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->