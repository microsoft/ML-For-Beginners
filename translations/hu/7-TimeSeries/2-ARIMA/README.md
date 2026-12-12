# Idősorelemzés ARIMA-val

Az előző leckében tanultál egy keveset az idősorelemzésről, és betöltöttél egy adathalmazt, amely egy adott időszak elektromos terhelésének ingadozásait mutatja.

[![Bevezetés az ARIMA-modellekbe](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 A videó megtekintéséhez kattints a fenti képre: Rövid bevezetés az ARIMA-modellekbe. A példa R-ben készült, de a fogalmak mindenhol érvényesek.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Bevezetés

Ebben a leckében megismerkedsz egy konkrét módszerrel, amellyel modelleket építhetsz a következővel: [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Az ARIMA-modellek különösen alkalmasak olyan adatok illesztésére, amelyek [nem stacionáriusak](https://wikipedia.org/wiki/Stationary_process).

## Általános fogalmak

Az ARIMA használatához ismerned kell néhány fogalmat:

- 🎓 **Stacionaritás**. Statisztikai értelemben a stacionaritás olyan adatokra utal, amelyek eloszlása időbeli eltolás esetén sem változik. A nem stacionárius adatok ingadozásait trendek okozzák, amelyeket az elemzés előtt transzformálni kell. A szezonalitás például ingadozásokat okozhat az adatokban, amelyeket „szezonális differenciálás” útján lehet megszüntetni.

- 🎓 **[Differenciálás](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Statisztikai értelemben az adatok differenciálása a nem stacionárius adatok stacionáriussá alakításának folyamata, amely során eltávolítjuk a nem állandó trendjüket. „A differenciálás eltávolítja az idősor szintjének változásait, megszüntetve a trendet és a szezonalitást, és ezáltal stabilizálva az idősor átlagát.” [Shixiong és munkatársai tanulmánya](https://arxiv.org/abs/1904.07632)

## Az ARIMA az idősorelemzés összefüggésében

Bontsuk részekre az ARIMA-t, hogy jobban megértsük, miként segít az idősorok modellezésében és az előrejelzések készítésében.

- **AR – az autoregresszív rész**. Az autoregresszív modellek – ahogy a nevük is sugallja – „visszatekintenek” az időben, elemzik az adataid korábbi értékeit, és feltételezéseket tesznek róluk. Ezeket a korábbi értékeket „késleltetéseknek” nevezzük. Példaként vegyünk egy adathalmazt, amely a ceruzák havi eladásait mutatja. Minden hónap összesített eladása „változóként” szerepelne az adathalmazban. Ezt a modellt úgy építik fel, hogy „az érdeklődésre számot tartó változót a saját késleltetett értékeire regresszálják (azaz korábbi) értékeire.” [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – az integrált rész**. A hasonló „ARMA”-modellektől eltérően az ARIMA „I” betűje a modell *[integrált](https://wikipedia.org/wiki/Order_of_integration)* jellegére utal. Az adatok „integráltak”, ha differenciálási lépéseket alkalmazunk a nem stacionaritás megszüntetésére.

- **MA – a mozgóátlag-rész**. A modell [mozgóátlag-](https://wikipedia.org/wiki/Moving-average_model) része arra a kimeneti változóra utal, amelyet a késleltetések aktuális és korábbi értékeinek megfigyelésével határozunk meg.

Összefoglalva: az ARIMA-val olyan modellt készítünk, amely a lehető legjobban illeszkedik az idősoradatok sajátos formájához.

## Gyakorlat – ARIMA-modell építése

Nyisd meg a lecke [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) mappáját, és keresd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) fájlt.

1. Futtasd a jegyzetfüzetet a következő betöltéséhez: `statsmodels` Python-könyvtár; erre az ARIMA-modellekhez lesz szükséged.

1. Szükséges könyvtárak betöltése

1. Most tölts be még néhány, az adatok ábrázolásához hasznos könyvtárat:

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

1. Töltsd be az adatokat a `/data/energy.csv` fájlból egy Pandas-adatkeretbe, majd tekintsd meg:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Ábrázold az összes elérhető energiadatot 2012 januárjától 2014 decemberéig. Nem érhet meglepetés, hiszen ezt az adatot már láttuk az előző leckében:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Most építsünk egy modellt!

### Tanító- és tesztadatkészletek létrehozása

Most, hogy betöltötted az adatokat, feloszthatod őket tanító- és tesztkészletre. A modellt a tanítókészleten tanítod be. A szokásos módon, a modell betanítása után a tesztkészlettel értékeled a pontosságát. Gondoskodj arról, hogy a tesztkészlet a tanítókészletnél későbbi időszakot fedjen le, így a modell nem juthat hozzá a jövőbeli időszakok információihoz.

1. A 2014. szeptember 1. és október 31. közötti két hónapot rendeld a tanítókészlethez. A tesztkészlet a 2014. november 1. és december 31. közötti két hónapot foglalja majd magában:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

    Mivel ezek az adatok a napi energiafogyasztást tükrözik, erős szezonális mintázat figyelhető meg, de a fogyasztás leginkább a közelmúlt napjainak fogyasztásához hasonlít.

1. Jelenítsd meg a különbségeket:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![tanító- és tesztadatok](../../../../translated_images/hu/train-test.8928d14e5b91fc94.webp)

    Therefore, using a relatively small window of time for training the data should be sufficient.

    > Note: Since the function we use to fit the ARIMA model uses in-sample validation during fitting, we will omit validation data.

### Az adatok előkészítése a tanításhoz

Most elő kell készítened az adatokat a tanításhoz szűréssel és skálázással. Szűrd az adathalmazt úgy, hogy csak a szükséges időszakok és oszlopok szerepeljenek benne, majd skálázd az adatokat, hogy a 0 és 1 közötti tartományba essenek.

1. Szűrd az eredeti adathalmazt úgy, hogy készletenként csak a fent említett időszakokat, valamint a szükséges „load” oszlopot és a dátumot tartalmazza:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Megtekintheted az adatok alakját:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skálázd az adatokat a következő tartományba: (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Jelenítsd meg az eredeti és a skálázott adatokat:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![eredeti](../../../../translated_images/hu/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/hu/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Most, hogy skáláztad az adatokat, a tesztadatokat is skálázhatod:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Az ARIMA megvalósítása

Ideje megvalósítani az ARIMA-t! Most a korábban telepített `statsmodels` könyvtárat fogod használni.

Most több lépést kell követned

   1. Határozd meg a modellt a következő meghívásával: `SARIMAX()` és add meg a modell paramétereit: a p, d és q paramétereket, valamint a P, D és Q paramétereket.
   2. Készítsd elő a modellt a tanítóadatokhoz a fit() függvény meghívásával.
   3. Készíts előrejelzéseket a `forecast()` függvény meghívásával, és add meg a lépések számát (amelyre a `horizon`) előrejelzést készítse.

> 🎓 Mire valók ezek a paraméterek? Az ARIMA-modellben három paraméter segít az idősor fő jellemzőinek modellezésében: a szezonalitás, a trend és a zaj. Ezek a paraméterek:

`p`: a modell autoregresszív részéhez tartozó paraméter, amely figyelembe veszi a *korábbi* értékeket.
`d`: a modell integrált részéhez tartozó paraméter, amely meghatározza az alkalmazandó *differenciálások* (🎓 Emlékszel a differenciálásra 👆?) számát az idősoron.
`q`: a modell mozgóátlag-részéhez tartozó paraméter.

> Megjegyzés: ha az adataid szezonális jellemzőkkel rendelkeznek – ahogy ezek is –, szezonális ARIMA-modellt használunk (SARIMA). Ebben az esetben egy másik paraméterkészletet kell megadnod: `P`, `D`, valamint `Q` amelyek ugyanazokat az összefüggéseket írják le, mint `p`, `d`, illetve `q`, de a modell szezonális összetevőire vonatkoznak.

1. Először állítsd be a kívánt előrejelzési időtávot. Próbáljunk ki 3 órát:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Az ARIMA-modell paramétereinek legjobb értékeit nehéz kiválasztani, mivel ez némileg szubjektív és időigényes. Érdemes lehet használni egy `auto_arima()` függvényt a következő [`pyramid` könyvtárból](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Most próbálj meg néhány értéket kézzel kiválasztani, hogy megtaláld a megfelelő modellt.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Megjelenik az eredményeket tartalmazó táblázat.

Felépítetted az első modelledet! Most meg kell találnunk a kiértékelésének módját.

### A modell kiértékelése

A modell kiértékeléséhez elvégezheted az úgynevezett `walk forward` validációt. A gyakorlatban az idősormodelleket minden alkalommal újratanítják, amikor új adat válik elérhetővé. Így a modell minden időlépésnél a lehető legjobb előrejelzést tudja készíteni.

Ezzel a módszerrel indulj az idősor elejéről, és tanítsd be a modellt a tanítóadatokon. Ezután készíts előrejelzést a következő időlépésre. Az előrejelzést a ténylegesen ismert értékkel vetjük össze. Ezután bővítsd a tanítókészletet az ismert értékkel, majd ismételd meg a folyamatot.

> Megjegyzés: A hatékonyabb tanítás érdekében tartsd rögzített méretűnek a tanítókészlet ablakát, hogy valahányszor új megfigyelést adsz hozzá, a készlet elejéről is eltávolíts egyet.

Ez a folyamat megbízhatóbb becslést ad arról, hogyan fog teljesíteni a modell a gyakorlatban. Ugyanakkor sok modell létrehozásának számítási költségével jár. Ez elfogadható, ha az adatok mennyisége kicsi vagy a modell egyszerű, de nagyobb léptékben problémát jelenthet.

Az idősormodellek kiértékelésének arany standardja a gördülő előrejelzéses validáció, és ezt ajánljuk a saját projektjeidhez is.

1. Először hozz létre egy tesztadatpontot minden egyes HORIZON-lépéshez.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | terhelés | terhelés+1 | terhelés+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Készíts előrejelzéseket a tesztadatokra ezzel a csúszóablakos módszerrel, a tesztadatok hosszával megegyező számú ciklusban:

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

    Megnézheted a tanítás folyamatát:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Hasonlítsd össze az előrejelzéseket a tényleges terheléssel:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Kimenet
    |     |            | időbélyeg | h   | előrejelzés | tényleges   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### A modell pontosságának ellenőrzése

Ellenőrizd a modelled pontosságát az átlagos abszolút százalékos hiba kiszámításával (MAPE) az összes előrejelzésre vonatkozóan.

> **🧮 Mutasd a matematikát**
>
> ![MAPE](../../../../translated_images/hu/mape.fd87bbaf4d346846.webp)
>
>  [A MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) az előrejelzés pontosságának arányként való megadására szolgál, amelyet a fenti képlet határoz meg. A tényleges<sub>t</sub> és az előre jelzett<sub>t</sub> közötti különbséget elosztjuk a tényleges<sub>t</sub>értékével. „A számítás során kapott abszolút értékeket összeadjuk minden előrejelzett időpontra, majd elosztjuk az illesztett pontok számával (n).” [Wikipédia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Írd fel a képletet kódként:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Számítsd ki az egy lépésre vonatkozó MAPE-t:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Egy lépéses előrejelzés MAPE-je:  0.5570581332313952 %

1. Írasd ki a többlépéses előrejelzés MAPE-jét:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Minél kisebb az érték, annál jobb: ha egy előrejelzés MAPE-je 10, akkor 10%-kal tér el a tényleges értéktől.

1. De mint mindig, ezt a fajta pontossági mérőszámot is könnyebb vizuálisan megítélni, ezért ábrázoljuk:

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

    ![egy idősoros modell](../../../../translated_images/hu/accuracy.2c47fe1bf15f44b3.webp)

🏆 Nagyszerű ábra, amely egy jó pontosságú modellt mutat. Szép munka!

---

## 🚀Kihívás

Járj utána, milyen módszerekkel lehet tesztelni egy idősormodell pontosságát. Ebben a leckében érintjük a MAPE-t, de vannak más használható módszerek is? Kutass utánuk, és készíts róluk jegyzeteket. Egy hasznos dokumentum itt található: [itt](https://otexts.com/fpp2/accuracy.html)

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ismétlés és önálló tanulás

Ez a lecke csak az ARIMA-alapú idősor-előrejelzés alapjait ismerteti. Szánj időt tudásod elmélyítésére, és nézz bele [ebbe az adattárba](https://microsoft.github.io/forecasting/) és annak különféle modelltípusaiba, hogy megismerd az idősormodellek létrehozásának más módjait.

## Feladat

[Egy új ARIMA-modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->