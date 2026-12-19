# Einführung in die Zeitreihenprognose

![Zusammenfassung zu Zeitreihen als Sketchnote](../../../../translated_images/de/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote von [Tomomi Imura](https://www.twitter.com/girlie_mac)

In dieser und der nächsten Lektion lernst du etwas über Zeitreihenprognosen – einen interessanten und wertvollen, aber weniger bekannten Teil des Repertoires von ML-Wissenschaftler*innen. Zeitreihenprognosen sind eine Art „Kristallkugel“: Auf Grundlage der bisherigen Entwicklung einer Variablen wie etwa eines Preises lässt sich ihr möglicher zukünftiger Wert vorhersagen.

[![Einführung in die Zeitreihenprognose](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Klicke auf das Bild oben, um ein Video über Zeitreihenprognosen anzusehen

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Es handelt sich um ein nützliches und interessantes Fachgebiet mit echtem geschäftlichem Nutzen, da es direkt auf Probleme bei der Preisgestaltung, der Lagerhaltung und in der Lieferkette angewendet werden kann. Zwar werden Deep-Learning-Verfahren zunehmend eingesetzt, um weitere Erkenntnisse zu gewinnen und die zukünftige Entwicklung besser vorherzusagen, doch die Zeitreihenprognose stützt sich nach wie vor stark auf klassische ML-Verfahren.

> Den nützlichen Lehrplan von Penn State zu Zeitreihen findest du [hier](https://online.stat.psu.edu/stat510/Lesson01)

## Einführung

Angenommen, du betreibst eine Reihe intelligenter Parkuhren, die im Zeitverlauf erfassen, wie oft und wie lange sie genutzt werden.

> Was wäre, wenn du anhand der bisherigen Entwicklung der Parkuhr ihren zukünftigen Wert nach den Gesetzen von Angebot und Nachfrage vorhersagen könntest?

Den richtigen Zeitpunkt für Maßnahmen genau vorherzusagen, um dein Ziel zu erreichen, ist eine Herausforderung, die sich mit Zeitreihenprognosen angehen lässt. Es würde die Menschen nicht erfreuen, in Zeiten hoher Nachfrage mehr bezahlen zu müssen, wenn sie gerade einen Parkplatz suchen. Doch so ließe sich sicherstellen, dass genügend Einnahmen erzielt werden, um die Straßen zu reinigen!

Sehen wir uns einige Arten von Zeitreihenalgorithmen an und beginnen wir mit einem Notebook, in dem wir Daten bereinigen und vorbereiten. Die Daten, die du analysieren wirst, stammen aus dem Prognosewettbewerb GEFCom2014. Sie umfassen stündliche Werte für Stromlast und Temperatur aus den drei Jahren von 2012 bis 2014. Anhand der historischen Muster bei Stromlast und Temperatur kannst du zukünftige Werte der Stromlast vorhersagen.

In dieser Lektion stellst du die historische Stromlast grafisch dar, statt eine Prognose zu erstellen. Für eine einfache Prognose eine Stunde im Voraus könntest du die Stromlast dieser Stunde als Vorhersage für die nächste Stunde verwenden. Das ergibt eine **Baseline**: einfache Prognose, mit der sich ein Modell vergleichen lässt.

## Einige Definitionen

Wenn dir der Begriff „Zeitreihe“ begegnet, musst du seine Verwendung in verschiedenen Zusammenhängen verstehen.

🎓 **Zeitreihe**

In der Mathematik ist „eine Zeitreihe eine Folge von Datenpunkten, die zeitlich geordnet, (oder aufgelistet oder grafisch dargestellt) sind. Am häufigsten ist eine Zeitreihe eine Folge von Datenpunkten, die zu aufeinanderfolgenden, gleich weit auseinanderliegenden Zeitpunkten erhoben werden.“ Ein Beispiel für eine Zeitreihe ist der tägliche Schlussstand des [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Zeitreihendiagramme und statistische Modellierung werden häufig in der Signalverarbeitung, der Wettervorhersage, der Erdbebenvorhersage und anderen Bereichen eingesetzt, in denen Ereignisse auftreten und Datenpunkte im Zeitverlauf dargestellt werden können.

🎓 **Zeitreihenanalyse**

Die Zeitreihenanalyse ist die Analyse der oben erwähnten Zeitreihendaten. Zeitreihendaten können verschiedene Formen annehmen, darunter „unterbrochene Zeitreihen“, mit denen Muster in der Entwicklung einer Zeitreihe vor und nach einem unterbrechenden Ereignis erkannt werden. Welche Analyse für eine Zeitreihe erforderlich ist, hängt von der Art der Daten ab. Zeitreihendaten selbst können aus Zahlen- oder Zeichenfolgen bestehen.

Für die Analyse kommen verschiedene Verfahren zum Einsatz, darunter solche im Frequenz- und Zeitbereich sowie lineare und nichtlineare Verfahren. [Erfahre mehr](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) über die vielen Möglichkeiten, diese Art von Daten zu analysieren.

🎓 **Zeitreihenprognose**

Bei der Zeitreihenprognose wird ein Modell verwendet, um zukünftige Werte anhand von Mustern vorherzusagen, die in zuvor erhobenen Daten aus der Vergangenheit zu erkennen sind. Zwar lassen sich Zeitreihendaten mithilfe von Regressionsmodellen untersuchen, indem Zeitindizes als x-Variablen in einem Diagramm verwendet werden, doch eignen sich für solche Daten spezielle Modelltypen am besten.

Zeitreihendaten sind eine geordnete Folge von Beobachtungen und unterscheiden sich damit von Daten, die sich mit linearer Regression analysieren lassen. Das bekannteste Verfahren ist ARIMA, eine Abkürzung für „Autoregressive Integrated Moving Average“.

[ARIMA-Modelle](https://online.stat.psu.edu/stat510/Lesson01) „setzen den aktuellen Wert einer Reihe mit vergangenen Werten und vergangenen Prognosefehlern in Beziehung“. Sie eignen sich besonders für die Analyse von Daten im Zeitbereich, bei denen die Daten zeitlich geordnet sind.

> Es gibt verschiedene Arten von ARIMA-Modellen. Mehr darüber erfährst du [hier](https://people.duke.edu/~rnau/411arim.htm) und wirst in der nächsten Lektion darauf eingehen.

In der nächsten Lektion erstellst du ein ARIMA-Modell mit [univariaten Zeitreihen](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), bei denen eine Variable ihren Wert im Laufe der Zeit ändert. Ein Beispiel für diese Art von Daten ist [dieser Datensatz](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , in dem die monatliche CO2-Konzentration am Mauna-Loa-Observatorium erfasst wird:

|  CO2   | YearMonth | Year  | Month |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Bestimme die Variable, die sich in diesem Datensatz im Zeitverlauf ändert

## Zu berücksichtigende Merkmale von Zeitreihendaten

Bei der Betrachtung von Zeitreihendaten fällt dir vielleicht auf, dass sie [bestimmte Merkmale](https://online.stat.psu.edu/stat510/Lesson01) aufweisen, die du berücksichtigen und ausgleichen musst, um ihre Muster besser zu verstehen. Wenn du Zeitreihendaten als mögliches „Signal“ betrachtest, das du analysieren möchtest, lassen sich diese Merkmale als „Rauschen“ auffassen. Oft musst du dieses „Rauschen“ verringern, indem du einige dieser Merkmale mithilfe statistischer Verfahren ausgleichst.

Hier sind einige Begriffe, die du kennen solltest, um mit Zeitreihen arbeiten zu können:

🎓 **Trends**

Trends sind messbare Zu- und Abnahmen im Zeitverlauf. [Lies mehr](https://machinelearningmastery.com/time-series-trends-in-python). Im Zusammenhang mit Zeitreihen geht es darum, Trends in deinen Zeitreihen zu nutzen und bei Bedarf zu entfernen.

🎓 **[Saisonalität](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Saisonalität bezeichnet regelmäßige Schwankungen, etwa die erhöhte Nachfrage während der Feiertage, die sich beispielsweise auf den Umsatz auswirken kann. [Sieh dir an](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) wie verschiedene Arten von Diagrammen die Saisonalität in Daten darstellen.

🎓 **Ausreißer**

Ausreißer liegen weit außerhalb der üblichen Datenstreuung.

🎓 **Langfristiger Zyklus**

Unabhängig von der Saisonalität können Daten einen langfristigen Zyklus aufweisen, etwa einen wirtschaftlichen Abschwung, der länger als ein Jahr anhält.

🎓 **Konstante Varianz**

Bei manchen Daten bleiben die Schwankungen im Zeitverlauf konstant, etwa beim Energieverbrauch tagsüber und nachts.

🎓 **Abrupte Veränderungen**

Daten können abrupte Veränderungen aufweisen, die möglicherweise genauer untersucht werden müssen. Die plötzliche Schließung von Unternehmen aufgrund von COVID führte beispielsweise zu Veränderungen in den Daten.

✅ Hier ist ein [Beispiel für ein Zeitreihendiagramm](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) das die täglich ausgegebene Spielwährung über mehrere Jahre hinweg zeigt. Kannst du in diesen Daten eines der oben aufgeführten Merkmale erkennen?

![Ausgaben von Spielwährung](../../../../translated_images/de/currency.e7429812bfc8c608.webp)

## Übung – Einstieg in die Daten zum Stromverbrauch

Suchen wir nach Mustern im vergangenen Stromverbrauch, die uns helfen könnten, den zukünftigen Verbrauch vorherzusagen.

> Die Daten in diesem Beispiel stammen aus dem Prognosewettbewerb GEFCom2014. Sie umfassen stündliche Werte für Stromlast und Temperatur aus den drei Jahren von 2012 bis 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli und Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond“, International Journal of Forecasting, Bd. 32, Nr. 3, S. 896–913, Juli–September 2016.

1. Öffne im `working` Ordner dieser Lektion die Datei _notebook.ipynb_ . Füge zunächst Bibliotheken hinzu, die dir beim Laden und Visualisieren der Daten helfen

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Hinweis: Du verwendest die Dateien aus dem mitgelieferten `common` Ordner, der deine Umgebung einrichtet und den Download der Daten übernimmt.

2. Untersuche als Nächstes die Daten als DataFrame mit dem Aufruf `load_data()` und `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Du siehst zwei Spalten für Datum und Stromlast:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Stelle nun die Daten grafisch dar, indem du `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![das Energie-Diagramm](../../../../translated_images/de/energy-plot.5fdac3f397a910bc.webp)

4. Stelle nun die erste Juliwoche 2014 grafisch dar, indem du sie als Eingabe für `energy` im `[from date]: [to date]` Muster verwendest:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![Juli](../../../../translated_images/de/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

In der nächsten Lektion erstellst du ein ARIMA-Modell, um Prognosen zu erstellen.

---

## 🚀 Herausforderung

Erstelle eine Liste aller Branchen und Forschungsbereiche, denen Zeitreihenprognosen deiner Meinung nach zugutekommen könnten. Fallen dir Anwendungen dieser Verfahren in der Kunst ein? In der Ökonometrie? Ökologie? Im Einzelhandel? In der Industrie? Im Finanzwesen? Wo sonst?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Rückblick und Selbststudium

Auch wenn wir sie hier nicht behandeln, werden manchmal neuronale Netze eingesetzt, um klassische Methoden der Zeitreihenprognose zu verbessern. Erfahre mehr darüber [in diesem Artikel](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Aufgabe

[Visualisiere weitere Zeitreihen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->