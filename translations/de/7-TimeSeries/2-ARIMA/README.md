# Zeitreihenprognosen mit ARIMA

In der vorherigen Lektion hast du etwas über Zeitreihenprognosen gelernt und einen Datensatz geladen, der die Schwankungen der elektrischen Last über einen bestimmten Zeitraum zeigt.

[![Einführung in ARIMA](https://img.youtube.com/vi/IUSk-YDau10/0.jpg)](https://youtu.be/IUSk-YDau10 "Introduction to ARIMA")

> 🎥 Klicke oben auf das Bild, um ein Video anzusehen: eine kurze Einführung in ARIMA-Modelle. Das Beispiel wird in R durchgeführt, aber die Konzepte sind universell.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/43)

## Einführung

In dieser Lektion lernst du eine spezielle Methode kennen, um Modelle zu erstellen mit [ARIMA: *A*uto*R*egressive *I*ntegrated *M*oving *A*verage](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average). ARIMA-Modelle eignen sich besonders gut, um Daten anzupassen, die [Nichtstationarität](https://wikipedia.org/wiki/Stationary_process).

## Allgemeine Konzepte

Um mit ARIMA arbeiten zu können, solltest du einige Konzepte kennen:

- 🎓 **Stationarität**. Aus statistischer Sicht bezeichnet Stationarität Daten, deren Verteilung sich bei einer Verschiebung in der Zeit nicht ändert. Nichtstationäre Daten weisen dagegen Schwankungen aufgrund von Trends auf, die vor einer Analyse transformiert werden müssen. Saisonalität kann beispielsweise Schwankungen in den Daten verursachen und lässt sich durch einen Prozess der „saisonalen Differenzierung“ beseitigen.

- 🎓 **[Differenzierung](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average#Differencing)**. Die Differenzierung von Daten bezeichnet, ebenfalls aus statistischer Sicht, den Prozess, nichtstationäre Daten durch Entfernen ihres nicht konstanten Trends in stationäre Daten umzuwandeln. „Durch Differenzierung werden Änderungen des Niveaus einer Zeitreihe entfernt, wodurch Trend und Saisonalität beseitigt und folglich der Mittelwert der Zeitreihe stabilisiert werden.“ [Artikel von Shixiong et al.](https://arxiv.org/abs/1904.07632)

## ARIMA im Kontext von Zeitreihen

Wir sehen uns die Bestandteile von ARIMA genauer an, um besser zu verstehen, wie es uns hilft, Zeitreihen zu modellieren und Prognosen dafür zu erstellen.

- **AR – für AutoRegressive**. Autoregressive Modelle betrachten, wie der Name schon sagt, frühere Zeitpunkte, um vorherige Werte in deinen Daten zu analysieren und Annahmen darüber zu treffen. Diese vorherigen Werte werden „Lags“ genannt. Ein Beispiel wären Daten zu monatlichen Bleistiftverkäufen. Die Verkaufssumme jedes Monats würde als „sich entwickelnde Variable“ im Datensatz betrachtet. Dieses Modell wird so gebildet, dass die „interessierende sich entwickelnde Variable auf ihre eigenen verzögerten (d. h. vorherigen) Werte regressiert wird.“ [Wikipedia](https://wikipedia.org/wiki/Autoregressive_integrated_moving_average)

- **I – für Integrated**. Im Gegensatz zu den ähnlichen „ARMA“-Modellen bezieht sich das „I“ in ARIMA auf den *[integrierten](https://wikipedia.org/wiki/Order_of_integration)* Aspekt. Die Daten sind „integriert“, wenn Differenzierungsschritte angewendet werden, um die Nichtstationarität zu beseitigen.

- **MA – für Moving Average**. Der [gleitende Mittelwert](https://wikipedia.org/wiki/Moving-average_model) dieses Modells bezieht sich auf die Ausgabevariable, die durch Beobachtung der aktuellen und vergangenen Werte der Lags bestimmt wird.

Kurz gesagt: ARIMA wird verwendet, um ein Modell so genau wie möglich an die besondere Form von Zeitreihendaten anzupassen.

## Übung – ein ARIMA-Modell erstellen

Öffne den [_/Arbeitsordner_](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries/2-ARIMA/working) dieser Lektion und suche die Datei [_notebook.ipynb_](https://github.com/microsoft/ML-For-Beginners/blob/main/7-TimeSeries/2-ARIMA/working/notebook.ipynb) .

1. Führe das Notebook aus, um die `statsmodels` Python-Bibliothek zu laden; du benötigst sie für ARIMA-Modelle.

1. Lade die erforderlichen Bibliotheken

1. Lade nun einige weitere Bibliotheken, die zum Darstellen von Daten nützlich sind:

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

1. Lade die Daten aus der Datei `/data/energy.csv` in einen Pandas-DataFrame und sieh sie dir an:

    ```python
    energy = load_data('./data')[['load']]
    energy.head(10)
    ```

1. Stelle alle verfügbaren Energiedaten von Januar 2012 bis Dezember 2014 dar. Das sollte keine Überraschung sein, denn wir haben diese Daten bereits in der letzten Lektion gesehen:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    Erstellen wir nun ein Modell!

### Trainings- und Testdatensätze erstellen

Teile die stündlichen Messwerte nach Zeit auf, ohne sie zu mischen. Verwende zuerst die früheren Messwerte zum Trainieren und überprüfe dann die Prognosen anhand späterer Messwerte, die zum Zeitpunkt der jeweiligen Prognose noch nicht verfügbar waren.

1. Verwende den Zeitraum vom 1. November bis zum 29. Dezember 2014 zum Trainieren. Die letzten 48 Stunden, den 30. und 31. Dezember, verwendest du zum Testen:

    ```python
    train_start_dt = '2014-11-01 00:00:00'
    test_start_dt = '2014-12-30 00:00:00'
    ```

1. Visualisiere die Unterschiede:

    ```python
    energy[(energy.index < test_start_dt) & (energy.index >= train_start_dt)][['load']].rename(columns={'load':'train'}) \
        .join(energy[test_start_dt:][['load']].rename(columns={'load':'test'}), how='outer') \
        .plot(y=['train', 'test'], figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![Trainings- und Testdaten](../../../../translated_images/de/train-test.8928d14e5b91fc94.webp)

### Daten für das Training vorbereiten

Nun musst du die Daten für das Training vorbereiten, indem du sie filterst und skalierst. Filtere deinen Datensatz so, dass er nur die benötigten Zeiträume und Spalten enthält, und skaliere die Daten, damit sie auf das Intervall 0 bis 1 abgebildet werden.

1. Filtere den ursprünglichen Datensatz so, dass er für jede Gruppe nur die oben genannten Zeiträume und die benötigte Spalte „load“ sowie das Datum enthält:

    ```python
    train = energy.copy()[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']]
    test = energy.copy()[energy.index >= test_start_dt][['load']]

    print('Training data shape: ', train.shape)
    print('Test data shape: ', test.shape)
    ```

    Du kannst die Form der Daten sehen:

    ```output
    Training data shape:  (1416, 1)
    Test data shape:  (48, 1)
    ```

1. Skaliere die Daten so, dass sie im Bereich (0, 1).

    ```python
    scaler = MinMaxScaler()
    train['load'] = scaler.fit_transform(train)
    train.head(10)
    ```

1. Visualisiere die ursprünglichen und die skalierten Daten:

    ```python
    energy[(energy.index >= train_start_dt) & (energy.index < test_start_dt)][['load']].rename(columns={'load':'original load'}).plot.hist(bins=100, fontsize=12)
    train.rename(columns={'load':'scaled load'}).plot.hist(bins=100, fontsize=12)
    plt.show()
    ```

    ![Original](../../../../translated_images/de/original.b2b15efe0ce92b87.webp)

    > The original data

    ![scaled](../../../../translated_images/de/scaled.e35258ca5cd3d43f.webp)

    > The scaled data

1. Nachdem du die skalierten Daten kalibriert hast, kannst du die Testdaten skalieren:

    ```python
    test['load'] = scaler.transform(test)
    test.head()
    ```

### ARIMA implementieren

Es ist Zeit, ARIMA zu implementieren! Du verwendest nun die `statsmodels` Bibliothek, die du zuvor installiert hast.

Nun musst du mehrere Schritte durchführen

   1. Definiere das Modell durch Aufrufen von `SARIMAX()` und übergib die Modellparameter: die Parameter p, d und q sowie die Parameter P, D und Q.
   2. Bereite das Modell für die Trainingsdaten vor, indem du die Funktion fit() aufrufst.
   3. Erstelle Prognosen durch Aufrufen der `forecast()` Funktion und gib die Anzahl der Schritte an (die `horizon`) prognostiziert werden sollen.

> 🎓 Wozu dienen all diese Parameter? In einem ARIMA-Modell gibt es drei Parameter, mit denen die wichtigsten Aspekte einer Zeitreihe modelliert werden: Saisonalität, Trend und Rauschen. Diese Parameter sind:

`p`: der Parameter für den autoregressiven Aspekt des Modells, der *vergangene* Werte einbezieht.
`d`: der Parameter für den integrierten Teil des Modells, der den Umfang der *Differenzierung* (🎓 Erinnerst du dich an die Differenzierung 👆?) bestimmt, die auf eine Zeitreihe angewendet werden soll.
`q`: der Parameter für den Teil des Modells mit gleitendem Mittelwert.

> Hinweis: Wenn deine Daten – wie in diesem Fall – einen saisonalen Aspekt aufweisen, verwenden wir ein saisonales ARIMA-Modell (SARIMA). In diesem Fall musst du einen weiteren Satz von Parametern verwenden: `P`, `D`, und `Q` die dieselben Zusammenhänge beschreiben wie `p`, `d`, und `q`, sich aber auf die saisonalen Komponenten des Modells beziehen.

1. Lege zunächst deinen bevorzugten Prognosehorizont fest. Versuchen wir es mit 3 Stunden:

    ```python
    # Specify the number of steps to forecast ahead
    HORIZON = 3
    print('Forecasting horizon:', HORIZON, 'hours')
    ```

    Die besten Werte für die Parameter eines ARIMA-Modells auszuwählen, kann schwierig sein, da es teilweise subjektiv ist und viel Zeit in Anspruch nimmt. Du könntest eine `auto_arima()` Funktion aus der [`pyramid` Bibliothek](https://alkaline-ml.com/pmdarima/0.9.0/modules/generated/pyramid.arima.auto_arima.html),

1. Versuche vorerst einige manuelle Auswahlen, um ein gutes Modell zu finden.

    ```python
    order = (4, 1, 0)
    seasonal_order = (1, 1, 0, 24)

    model = SARIMAX(endog=train, order=order, seasonal_order=seasonal_order)
    results = model.fit()

    print(results.summary())
    ```

    Eine Ergebnistabelle wird ausgegeben.

Du hast dein erstes Modell erstellt! Nun müssen wir eine Möglichkeit finden, es zu bewerten.

### Bewerte dein Modell

Die obige Zusammenfassung beschreibt eine Anpassung an die Trainingsdaten. Um zu sehen, wie gut das Modell spätere Stunden prognostiziert, verwende eine **Walk-Forward-Evaluierung**. Die Schleife unten passt ein Modell an die letzten 720 stündlichen Messwerte an und prognostiziert die nächsten drei Stunden, bevor die Lastwerte für diese Stunden bekannt sind.

Füge nach jeder Prognose nur den ersten neu beobachteten Lastwert hinzu und entferne den ältesten Messwert. Die nächste Prognose beginnt eine Stunde später, nicht drei Stunden später. Dadurch bleibt das Trainingsfenster gleich groß, auch wenn die erneute Anpassung bei jedem Schritt Zeit kostet.

1. Erstelle zunächst für jeden HORIZON-Schritt einen Testdatenpunkt.

    ```python
    test_shifted = test.copy()

    for t in range(1, HORIZON):
        test_shifted['load+'+str(t)] = test_shifted['load'].shift(-t, freq='H')

    test_shifted = test_shifted.dropna(how='any')
    test_shifted.head(5)
    ```

    |            |          | Last | Last+1 | Last+2 |
    | ---------- | -------- | ---- | ------ | ------ |
    | 2014-12-30 | 00:00:00 | 0.33 | 0.29   | 0.27   |
    | 2014-12-30 | 01:00:00 | 0.29 | 0.27   | 0.27   |
    | 2014-12-30 | 02:00:00 | 0.27 | 0.27   | 0.30   |
    | 2014-12-30 | 03:00:00 | 0.27 | 0.30   | 0.41   |
    | 2014-12-30 | 04:00:00 | 0.30 | 0.41   | 0.57   |

    The data is shifted horizontally according to its horizon point. Since `load` is already the first forecast target, shift only the remaining `HORIZON - 1` steps. For `HORIZON = 3`, the targets are `load`, `load+1`, and `load+2`.

1. Erstelle Prognosen für deine Testdaten mit diesem Ansatz eines gleitenden Fensters in einer Schleife, deren Länge der Länge der Testdaten entspricht:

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

    Du kannst beobachten, wie das Training abläuft:

    ```output
    2014-12-30 00:00:00
    1 : predicted = [0.32 0.29 0.28] expected = [0.32945389435989236, 0.2900626678603402, 0.2739480752014323]

    2014-12-30 01:00:00
    2 : predicted = [0.3  0.29 0.3 ] expected = [0.2900626678603402, 0.2739480752014323, 0.26812891674127126]

    2014-12-30 02:00:00
    3 : predicted = [0.27 0.28 0.32] expected = [0.2739480752014323, 0.26812891674127126, 0.3025962399283795]
    ```

1. Vergleiche die Prognosen mit der tatsächlichen Last:

    ```python
    eval_df = pd.DataFrame(predictions, columns=['t+'+str(t) for t in range(1, HORIZON+1)])
    eval_df['timestamp'] = test.index[0:len(test.index)-HORIZON+1]
    eval_df = pd.melt(eval_df, id_vars='timestamp', value_name='prediction', var_name='h')
    eval_df['actual'] = np.array(np.transpose(test_ts)).ravel()
    eval_df[['prediction', 'actual']] = scaler.inverse_transform(eval_df[['prediction', 'actual']])
    eval_df.head()
    ```

    Ausgabe
    |     |            | Zeitstempel | h   | Prognose | tatsächlich   |
    | --- | ---------- | --------- | --- | ---------- | -------- |
    | 0   | 2014-12-30 | 00:00:00  | t+1 | 3,008.74   | 3,023.00 |
    | 1   | 2014-12-30 | 01:00:00  | t+1 | 2,955.53   | 2,935.00 |
    | 2   | 2014-12-30 | 02:00:00  | t+1 | 2,900.17   | 2,899.00 |
    | 3   | 2014-12-30 | 03:00:00  | t+1 | 2,917.69   | 2,886.00 |
    | 4   | 2014-12-30 | 04:00:00  | t+1 | 2,946.99   | 2,963.00 |


    Observe the hourly data's prediction, compared to the actual load. How accurate is this?

### Modellgenauigkeit überprüfen

Überprüfe die Genauigkeit deines Modells, indem du den mittleren absoluten prozentualen Fehler (MAPE) für alle Prognosen berechnest.

> **🧮 Zeig mir die Mathematik**
>
> ![MAPE](../../../../translated_images/de/mape.fd87bbaf4d346846.webp)
>
>  [MAPE](https://www.linkedin.com/pulse/what-mape-mad-msd-time-series-allameh-statistics/) wird verwendet, um die Prognosegenauigkeit als Verhältnis darzustellen, das durch die obige Formel definiert ist. Die Differenz zwischen dem tatsächlichen Wert<sub>t</sub> und dem prognostizierten Wert<sub>t</sub> wird durch den tatsächlichen Wert<sub>t</sub>geteilt. „Der Absolutwert in dieser Berechnung wird für jeden prognostizierten Zeitpunkt summiert und durch die Anzahl der angepassten Punkte n geteilt.“ [Wikipedia](https://wikipedia.org/wiki/Mean_absolute_percentage_error)

1. Drücke die Gleichung als Code aus:

    ```python
    if(HORIZON > 1):
        eval_df['APE'] = (eval_df['prediction'] - eval_df['actual']).abs() / eval_df['actual']
        print(eval_df.groupby('h')['APE'].mean())
    ```

1. Berechne den MAPE für einen Schritt:

    ```python
    print('One step forecast MAPE: ', (mape(eval_df[eval_df['h'] == 't+1']['prediction'], eval_df[eval_df['h'] == 't+1']['actual']))*100, '%')
    ```

    MAPE für die Ein-Schritt-Prognose: 0.5570581332313952 %

1. Gib den MAPE für die mehrstufige Prognose aus:

    ```python
    print('Multi-step forecast MAPE: ', mape(eval_df['prediction'], eval_df['actual'])*100, '%')
    ```

    ```output
    Multi-step forecast MAPE:  1.1460048657704118 %
    ```

    Ein niedrigerer MAPE ist besser. Versuche als Basiswert, für alle drei Stunden jeder Prognose die zuletzt beobachtete Last vorherzusagen. Vergleiche den Fehler mit dem des Modells für dieselben Teststunden, jeweils für einen Prognosehorizont.

1. Wie immer lässt sich diese Art der Genauigkeitsmessung jedoch leichter visuell erfassen. Stellen wir sie also grafisch dar:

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

    ![ein Zeitreihenmodell](../../../../translated_images/de/accuracy.2c47fe1bf15f44b3.webp)

Wo folgt die Prognose der Last genau, und wo verfehlt sie einen Spitzenwert?

---

## 🚀Herausforderung

Untersuche die Möglichkeiten, die Genauigkeit eines Zeitreihenmodells zu testen. In dieser Lektion gehen wir auf MAPE ein, aber gibt es noch andere Methoden? Recherchiere sie und füge Anmerkungen hinzu. Ein hilfreiches Dokument findest du [hier](https://otexts.com/fpp2/accuracy.html)

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/44)

## Wiederholung und Selbststudium

Diese Lektion behandelt nur die Grundlagen der Zeitreihenprognose mit ARIMA. Nimm dir etwas Zeit, dein Wissen zu vertiefen, indem du dich in [dieses Repository](https://microsoft.github.io/forecasting/) und seine verschiedenen Modelltypen einarbeitest, um weitere Möglichkeiten zum Erstellen von Zeitreihenmodellen kennenzulernen.

## Aufgabe

[Ein neues ARIMA-Modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->