# Idősorelemzés ARIMA-val

Az előző leckében tanultál egy keveset az idősorok előrejelzéséről, és betöltöttél egy olyan adatkészletet, amely egy adott időszak elektromos terhelésének ingadozásait mutatja.

[![Bevezetés az ARIMA-ba](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Kattints a fenti képre a videóért: Rövid bevezetés az ARIMA-modellekbe. A példa R-ben készült, de a fogalmak általános érvényűek.

## [Előzetes kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Bevezetés

Ebben a leckében megismerkedsz egy konkrét módszerrel, amellyel modelleket építhetsz [ARIMA: *A*uto*R*egresszív *I*ntegrált *M*ozgó *A*tlag](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). Az ARIMA-modellek különösen alkalmasak olyan adatok illesztésére, amelyek [nem stacionáriusak](https://wikipedia.org/wiki/Stationary_process).

## Általános fogalmak

Az ARIMA használatához ismerned kell néhány fogalmat:

- 🎓 **Stacionaritás**. Statisztikai értelemben a stacionaritás olyan adatokra utal, amelyek eloszlása az időbeli eltolás hatására nem változik. A nem stacionárius adatok ezzel szemben trendekből eredő ingadozásokat mutatnak, ezért az elemzéshez transzformálni kell őket. A szezonalitás például ingadozásokat okozhat az adatokban, és „szezonális differenciálással” kiküszöbölhető.

- 🎓 **[Differenciálás](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Statisztikai értelemben az adatok differenciálása a nem stacionárius adatok stacionáriussá alakításának folyamata, amely során eltávolítjuk a nem állandó trendet. „A differenciálás megszünteti az idősor szintjének változásait, eltávolítja a trendet és a szezonalitást, ezáltal stabilizálja az idősor átlagát.” [Shixiong és munkatársai tanulmánya](https://arxiv.org/abs/1904.07632)

## Az ARIMA az idősorok kontextusában

Bontsuk részekre az ARIMA-t, hogy jobban megértsük, hogyan segít az idősorok modellezésében és az előrejelzések készítésében.

- **AR – az autoregresszív modell**. Az autoregresszív modellek – nevükhöz híven – visszatekintenek az időben, hogy elemezzék az adataid korábbi értékeit, és feltételezéseket tegyenek róluk. Ezeket a korábbi értékeket késleltetéseknek nevezik. Példaként szolgálhat egy olyan adatsor, amely a ceruzák havi eladásait mutatja. Az egyes hónapok teljes eladását az adatkészlet „változó értékének” tekintjük. Ez a modell úgy épül fel, hogy „az érdeklődésre számot tartó változó értékét a saját késleltetett (azaz korábbi) értékeire regresszáljuk.” [wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – az integrált modell**. A hasonló „ARMA”-modellektől eltérően az ARIMA-ban az „I” az *[integrált](https://wikipedia.org/wiki/Order_of_integration)* aspektusra utal. Az adatok akkor „integráltak”, ha differenciálási lépéseket alkalmazunk a nem stacionaritás megszüntetésére.

- **MA – a mozgóátlag-modell**. A modell [mozgóátlag](https://wikipedia.org/wiki/Moving-average_model) aspektusa arra a kimeneti változóra utal, amelyet a késleltetések jelenlegi és korábbi értékeinek megfigyelésével határozunk meg.

Röviden: az ARIMA segítségével az idősoradatok speciális formájához a lehető legjobban illeszkedő modellt készíthetünk.

## Feladat – ARIMA-modell készítése

Nyisd meg a lecke [_/working_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) mappáját, és keresd meg a [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) fájlt.

1. Futtasd a notebookot a `statsmodels` Python-könyvtár betöltéséhez; erre lesz szükséged az ARIMA-modellekhez.

1. Töltsd be a szükséges könyvtárakat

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

1. Ábrázold az összes rendelkezésre álló energiával kapcsolatos adatot 2012 januárjától 2014 decemberéig. Nem kell meglepődnöd, hiszen ezt az adatot már láttuk az előző leckében:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Most építsünk egy modellt!

### Tanító- és tesztadatkészletek létrehozása

Oszd fel az óránkénti leolvasásokat idő szerint, keverés nélkül. Kezdd a korábbi leolvasásokkal a tanításhoz, majd ellenőrizd az előrejelzéseket a későbbi adatokon, amelyek az előrejelzés készítésekor még nem álltak rendelkezésre.

1. A tanításhoz használd a 2014. november 1. és december 29. közötti adatokat. A teszteléshez tartsd meg az utolsó 48 órát, december 30-át és 31-ét:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Jelenítsd meg az eltéréseket:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![tanító- és tesztadatok](../../../../translated_images/hu/train-test.8928d14e5b91fc94.webp)

### Az adatok előkészítése a tanításhoz

Most elő kell készítened az adatokat a tanításhoz szűréssel és skálázással. Szűrd az adatkészletet úgy, hogy csak a szükséges időszakokat és oszlopokat tartalmazza, majd skálázd az adatokat, hogy a 0 és 1 közötti intervallumba kerüljenek.

1. Szűrd az eredeti adatkészletet úgy, hogy az csak a fent említett időszakokat tartalmazza adathalmazok szerint, és csak a szükséges „load” oszlopot, valamint a dátumot tartsa meg:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Láthatod az adatok alakját:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skálázd az adatokat a megadott tartományba (0, 1).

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

1. Most, hogy a skálázott adatokat beállítottad, a tesztadatokat is skálázhatod:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### Az ARIMA megvalósítása

Itt az ideje megvalósítani az ARIMA-t! Most a korábban telepített `statsmodels` könyvtárat fogod használni.

Most több lépést kell követned

   1. Határozd meg a modellt a `SARIMAX()` meghívásával, és add meg a modell paramétereit: a p, d és q paramétereket, valamint a P, D és Q paramétereket.
   2. Készítsd elő a modellt a tanítóadatokhoz a fit() függvény meghívásával.
   3. Készíts előrejelzéseket a `forecast()` függvény meghívásával, és add meg a lépések számát (amelyre `horizon`) előrejelzést készítesz.

> 🎓 Mire valók ezek a paraméterek? Az ARIMA-modellben 3 paraméter segít az idősor fő jellemzőinek – a szezonalitásnak, a trendnek és a zajnak – a modellezésében. Ezek a paraméterek:

`p`: a modell autoregresszív részéhez kapcsolódó paraméter, amely figyelembe veszi a *korábbi* értékeket.
`d`: a modell integrált részéhez kapcsolódó paraméter, amely a *differenciálás* (🎓 Emlékszel a differenciálásra 👆?) idősorra történő alkalmazásának mértékét befolyásolja.
`q`: a modell mozgóátlag-részéhez kapcsolódó paraméter.

> Megjegyzés: Ha az adataid szezonális jellemzőkkel rendelkeznek – ahogy ezek is –, szezonális ARIMA-modellt használunk (SARIMA). Ebben az esetben egy további paraméterkészletet kell megadnod: `P`, `D`, valamint `Q` amelyek ugyanazokat az összefüggéseket írják le, mint `p`, `d`, valamint `q`, de a modell szezonális összetevőinek felelnek meg.

1. Kezdésként állítsd be a kívánt előrejelzési horizontot. Próbáljunk ki 3 órát:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Az ARIMA-modell paramétereinek legjobb értékeit nehéz kiválasztani, mivel ez némileg szubjektív és időigényes feladat. Érdemes lehet egy `auto_arima()` függvényt használni a [`pyramid` könyvtárból](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Egyelőre próbálj ki néhány kézi beállítást, hogy megtaláld a megfelelő modellt.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Megjelenik egy eredménytáblázat.

Elkészítetted az első modelledet! Most meg kell találnunk a kiértékelés módját.

### A modell kiértékelése

A fenti összefoglaló a tanítóadatokra való illesztést írja le. Ha szeretnéd látni, mennyire jól jelez előre a modell a későbbi órákra, használj **lépésenkénti előrejelzéses kiértékelést**. Az alábbi ciklus a legutóbbi 720 óránkénti leolvasásra illeszti a modellt, és előrejelzi a következő három órát, mielőtt azok terhelési adatai rendelkezésre állnának.

Minden előrejelzés után csak az első újonnan megfigyelt terhelési értéket add hozzá, a legrégebbi leolvasást pedig távolítsd el. A következő előrejelzés egy órával később kezdődik, nem három órával később. Így a tanítóablak mérete állandó marad, bár a modell minden lépésnél történő újraillesztése időigényes.

1. Először hozz létre egy tesztadatpontot minden HORIZON-lépéshez.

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

1. Készíts előrejelzéseket a tesztadatokra ezzel a csúszóablakos módszerrel, a tesztadatok hosszának megfelelő számú ciklusban:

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

    Megfigyelheted a tanítás folyamatát:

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
    |     |            | időbélyeg | óra   | előrejelzés | tényleges   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### A modell pontosságának ellenőrzése

Ellenőrizd a modell pontosságát az átlagos abszolút százalékos hiba (MAPE) segítségével, az összes előrejelzésre vonatkozóan.

> **🧮 Mutasd a képletet**
>
> ![MAPE](../../../../translated_images/hu/mape.fd87bbaf4d346846.webp)
>
>  [A MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) az előrejelzés pontosságát a fenti képlettel meghatározott arányként mutatja meg. A tényleges<sub>t</sub> és az előrejelzett<sub>t</sub> érték közötti különbséget elosztjuk a tényleges<sub>t</sub>értékkel. „A számítás során az abszolút értéket összegezzük minden előrejelzett időpontra, majd elosztjuk az illesztett pontok n számával.” [wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Írd fel a képletet kódként:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Számítsd ki a MAPE-t egy lépésre:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    Az egylépéses előrejelzés MAPE-értéke: 0.5570581332313952 %

1. Írd ki a többlépéses előrejelzés MAPE-értékét:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Az alacsonyabb MAPE jobb. Alapértékként próbáld meg az egyes előrejelzések mindhárom órájára az utolsó megfigyelt terhelési értéket használni. Hasonlítsd össze a hibáját a modell hibájával ugyanazokra a tesztórákra, előrejelzési horizontonként.

1. Mint mindig, az ilyen pontosságmérést könnyebb vizuálisan áttekinteni, ezért ábrázoljuk:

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

    ![egy idősormodell](../../../../translated_images/hu/accuracy.2c47fe1bf15f44b3.webp)

Hol követi szorosan az előrejelzés a terhelést, és hol marad le egy csúcsértékről?

---

## 🚀Kihívás

Járj utána, hogyan lehet tesztelni egy idősormodell pontosságát. Ebben a leckében érintettük a MAPE-t, de vannak más módszerek is? Kutass utánuk, és jegyzeteld le őket. Egy hasznos dokumentumot [itt](https://otexts.com/fpp2/accuracy.html)

## [Lecke utáni kvíz](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Ismétlés és önálló tanulás

Ez a lecke csak az ARIMA-val végzett idősor-előrejelzés alapjaival foglalkozik. Szánj időt ismereteid elmélyítésére, és fedezd fel [ezt a kódtárat](https://microsoft.github.io/forecasting/) és annak különböző modelljeit, hogy megismerd az idősormodellek létrehozásának más módjait.

## Feladat

[Egy új ARIMA-modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Jogi nyilatkozat**:
Ez a dokumentum az AI fordítási szolgáltatás, a [Co-op Translator](https://github.com/Azure/co-op-translator) segítségével készült. Bár az pontosságra törekszünk, kérjük, vegye figyelembe, hogy az automatikus fordítások hibákat vagy pontatlanságokat tartalmazhatnak. Az eredeti dokumentum az anyanyelvén tekintendő hiteles forrásnak. Fontos információk esetén professzionális emberi fordítást javasolunk. Nem vállalunk felelősséget semmilyen félreértésért vagy téves értelmezésért, amely ebből a fordításból ered.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->