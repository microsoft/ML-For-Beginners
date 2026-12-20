# Erstellen eines Regressionsmodells mit Scikit-learn: Daten vorbereiten und visualisieren

![Infografik zur Datenvisualisierung](../../../../translated_images/de/data-visualization.54e56dded7c1a804.webp)

Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Diese Lektion ist in R verfügbar!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Einführung

Nachdem Sie nun die benötigten Tools eingerichtet haben, um mit Scikit-learn Modelle für maschinelles Lernen zu erstellen, können Sie damit beginnen, Fragen zu Ihren Daten zu stellen. Bei der Arbeit mit Daten und der Anwendung von ML-Lösungen ist es sehr wichtig, die richtigen Fragen zu stellen, um das Potenzial Ihres Datensatzes voll auszuschöpfen.

In dieser Lektion lernen Sie:

- Wie Sie Ihre Daten für die Modellerstellung vorbereiten.
- Wie Sie Matplotlib zur Datenvisualisierung verwenden.
- Wie Sie Seaborn für ausdrucksstärkere Datenvisualisierungen verwenden.

## Die richtigen Fragen an Ihre Daten stellen

Die Frage, auf die Sie eine Antwort benötigen, bestimmt, welche Arten von ML-Algorithmen Sie einsetzen. Und die Qualität der Antwort hängt stark von der Beschaffenheit Ihrer Daten ab.

Sehen Sie sich die [Daten](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) für diese Lektion an. Sie können diese .csv-Datei in VS Code öffnen. Schon ein kurzer Blick zeigt, dass es leere Felder und eine Mischung aus Zeichenketten und numerischen Daten gibt. Außerdem gibt es eine merkwürdige Spalte namens „Package“, deren Werte eine Mischung aus „sacks“, „bins“ und anderen Angaben sind. Tatsächlich sind die Daten ziemlich unübersichtlich.

[![ML für Anfänger – Datensatz analysieren und bereinigen](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Klicken Sie auf das Bild oben, um ein kurzes Video zur Vorbereitung der Daten für diese Lektion anzusehen.

Tatsächlich bekommt man nur selten einen Datensatz, der sofort vollständig für die Erstellung eines ML-Modells einsatzbereit ist. In dieser Lektion lernen Sie, wie Sie einen Rohdatensatz mithilfe gängiger Python-Bibliotheken vorbereiten. Außerdem lernen Sie verschiedene Techniken zur Visualisierung der Daten kennen.

## Fallstudie: „der Kürbismarkt“

In diesem Ordner finden Sie im Stammverzeichnis eine .csv-Datei `data` mit dem Namen [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) mit 1757 Datenzeilen zum Kürbismarkt, sortiert nach Städten. Die Rohdaten wurden aus den [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) des Landwirtschaftsministeriums der Vereinigten Staaten entnommen.

### Daten vorbereiten

Diese Daten sind gemeinfrei. Sie können von der USDA-Website in vielen einzelnen Dateien heruntergeladen werden, jeweils eine pro Stadt. Um die Anzahl der Dateien überschaubar zu halten, haben wir die Daten aller Städte in einer Tabelle zusammengeführt. Damit haben wir die Daten bereits ein wenig _aufbereitet_ . Sehen wir uns die Daten nun genauer an.

### Die Kürbisdaten – erste Schlussfolgerungen

Was fällt Ihnen an diesen Daten auf? Sie haben bereits gesehen, dass sie eine Mischung aus Zeichenketten, Zahlen, leeren Feldern und ungewöhnlichen Werten enthalten, die Sie einordnen müssen.

Welche Frage können Sie mithilfe einer Regression anhand dieser Daten beantworten? Wie wäre es mit „Den Preis eines Kürbisses vorhersagen, der in einem bestimmten Monat zum Verkauf steht“? Bei einem erneuten Blick auf die Daten erkennen Sie, dass Sie einige Änderungen vornehmen müssen, um die für diese Aufgabe erforderliche Datenstruktur zu erstellen.
## Übung – Kürbisdaten analysieren

Verwenden wir [Pandas](https://pandas.pydata.org/), (der Name steht für `Python Data Analysis`) ein sehr nützliches Werkzeug, um Daten aufzubereiten, und damit diese Kürbisdaten zu analysieren und vorzubereiten.

### Prüfen Sie zuerst, ob Datumsangaben fehlen

Zunächst müssen Sie prüfen, ob Datumsangaben fehlen:

1. Wandeln Sie die Datumsangaben in ein Monatsformat um (Es handelt sich um US-Datumsangaben, daher lautet das Format `MM/DD/YYYY`).
2. Extrahieren Sie den Monat in eine neue Spalte.

Öffnen Sie die Datei _notebook.ipynb_ in Visual Studio Code und importieren Sie die Tabelle in einen neuen Pandas-DataFrame.

1. Verwenden Sie die `head()` Funktion, um die ersten fünf Zeilen anzuzeigen.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Mit welcher Funktion würden Sie die letzten fünf Zeilen anzeigen?

1. Prüfen Sie, ob im aktuellen DataFrame Daten fehlen:

    ```python
    pumpkins.isnull().sum()
    ```

    Es fehlen zwar Daten, aber für die vorliegende Aufgabe spielt das möglicherweise keine Rolle.

1. Damit Ihr DataFrame einfacher zu bearbeiten ist, wählen Sie nur die benötigten Spalten aus und verwenden Sie die `loc` Funktion, die aus dem ursprünglichen DataFrame eine Gruppe von Zeilen extrahiert (die als erster Parameter übergeben werden) und Spalten, (die als zweiter Parameter übergeben werden). Der Ausdruck `:` bedeutet im folgenden Beispiel „alle Zeilen“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Zweitens: Ermitteln Sie den durchschnittlichen Kürbispreis

Überlegen Sie, wie Sie den durchschnittlichen Preis eines Kürbisses in einem bestimmten Monat ermitteln können. Welche Spalten würden Sie für diese Aufgabe auswählen? Hinweis: Sie benötigen drei Spalten.

Lösung: Berechnen Sie den Durchschnitt der `Low Price` und `High Price` Spalten, um die neue Spalte „Price“ zu füllen, und wandeln Sie die Spalte „Date“ so um, dass sie nur noch den Monat enthält. Glücklicherweise fehlen laut der obigen Prüfung keine Datums- oder Preisangaben.

1. Fügen Sie den folgenden Code hinzu, um den Durchschnitt zu berechnen:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Sie können beliebige Daten mit `print(month)`.

2. ausgeben und überprüfen.

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Kopieren Sie nun Ihre umgewandelten Daten in einen neuen Pandas-DataFrame:

### Aber Moment! Hier stimmt etwas nicht!

Wenn Sie sich die `Package` Spalte ansehen, werden Kürbisse in vielen verschiedenen Einheiten verkauft. Manche werden in Einheiten von „1 1/9 Bushel“ verkauft, andere in Einheiten von „1/2 Bushel“, pro Kürbis, pro Pfund oder in großen Kisten unterschiedlicher Größe.

> Kürbisse scheinen sich nur schwer einheitlich wiegen zu lassen

Bei einem genaueren Blick auf die Originaldaten fällt auf, dass bei allen Einträgen mit `Unit of Sale` dem Wert „EACH“ oder „PER BIN“ auch der `Package` Typ „per inch“, „per bin“ oder „each“ vorkommt. Kürbisse scheinen sich nur schwer einheitlich wiegen zu lassen. Filtern wir sie daher, indem wir nur Kürbisse auswählen, deren `Package` Spalte den Begriff „bushel“ enthält.

1. Fügen Sie am Anfang der Datei, unter dem ursprünglichen .csv-Import, einen Filter hinzu:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Wenn Sie die Daten jetzt ausgeben, sehen Sie, dass nur noch etwa 415 Zeilen mit Kürbissen übrig bleiben, die nach Bushel verkauft werden.

### Aber Moment! Eine Sache müssen Sie noch erledigen!

Ist Ihnen aufgefallen, dass die Bushel-Menge von Zeile zu Zeile variiert? Sie müssen die Preise normalisieren und pro Bushel angeben. Führen Sie also eine Berechnung durch, um sie zu standardisieren.

1. Fügen Sie diese Zeilen nach dem Codeblock hinzu, der den new_pumpkins DataFrame erstellt:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Laut [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)hängt das Gewicht eines Bushels von der Art des Erzeugnisses ab, da es sich um ein Volumenmaß handelt. „Ein Bushel Tomaten beispielsweise soll 56 Pfund wiegen ... Blätter und Grünzeug nehmen mehr Raum bei geringerem Gewicht ein, daher wiegt ein Bushel Spinat nur 20 Pfund.“ Das Ganze ist ziemlich kompliziert.! Wir verzichten auf die Umrechnung von Bushel in Pfund und geben stattdessen den Preis pro Bushel an. Die ganze Beschäftigung mit Bushels voller Kürbisse zeigt jedoch, wie wichtig es ist, die Beschaffenheit Ihrer Daten zu verstehen.!

Nun können Sie die Preise pro Einheit anhand der Bushel-Angabe analysieren. Wenn Sie die Daten noch einmal ausgeben, sehen Sie, wie sie standardisiert wurden.

✅ Ist Ihnen aufgefallen, dass Kürbisse, die nach halben Bushels verkauft werden, sehr teuer sind? Können Sie sich denken, warum? Hinweis: Kleine Kürbisse sind viel teurer als große, wahrscheinlich weil pro Bushel sehr viel mehr davon hineinpassen und ein großer, hohler Kürbis für Kuchen viel Platz einnimmt.

## Strategien zur Visualisierung

Zu den Aufgaben von Data Scientists gehört es, die Qualität und Beschaffenheit der Daten zu veranschaulichen, mit denen sie arbeiten. Dazu erstellen sie häufig aussagekräftige Visualisierungen wie Plots, Graphen und Diagramme, die verschiedene Aspekte der Daten zeigen. So können sie Zusammenhänge und Lücken visuell darstellen, die sich sonst nur schwer erkennen lassen.

[![ML für Anfänger – Daten mit Matplotlib visualisieren](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Klicken Sie auf das Bild oben, um ein kurzes Video zur Visualisierung der Daten für diese Lektion anzusehen.

Visualisierungen können auch dabei helfen, die für die Daten am besten geeignete Technik des maschinellen Lernens zu bestimmen. Ein Streudiagramm, dessen Punkte einer Linie zu folgen scheinen, deutet beispielsweise darauf hin, dass sich die Daten für eine lineare Regression eignen.

Eine Datenvisualisierungsbibliothek, die sich gut für Jupyter-Notebooks eignet, ist [Matplotlib](https://matplotlib.org/) (die Sie auch in der vorherigen Lektion kennengelernt haben).

> Weitere praktische Übungen zur Datenvisualisierung finden Sie in [diesen Tutorials](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Übung – Matplotlib ausprobieren

Versuchen Sie, einige einfache Diagramme zu erstellen, um den neuen DataFrame darzustellen. Was würde ein einfaches Liniendiagramm zeigen?

1. Importieren Sie Matplotlib am Anfang der Datei, unterhalb des Pandas-Imports:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Führen Sie das gesamte Notebook erneut aus, um die Daten zu aktualisieren.
1. Fügen Sie am Ende des Notebooks eine Zelle hinzu, um die Daten als Boxplot darzustellen:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Ein Streudiagramm zum Zusammenhang zwischen Preis und Monat](../../../../translated_images/de/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Machen Sie es aussagekräftig

Damit Diagramme nützliche Informationen darstellen, müssen Sie die Daten in der Regel zunächst gruppieren. Erstellen wir ein Diagramm, dessen y-Achse die Monate zeigt und das die Verteilung der Daten veranschaulicht.

1. Fügen Sie eine Zelle hinzu, um ein gruppiertes Balkendiagramm zu erstellen:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Ein Balkendiagramm zum Zusammenhang zwischen Preis und Monat](../../../../translated_images/de/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Übung – Seaborn ausprobieren

Matplotlib ist leistungsstark, aber für ein ansprechend gestaltetes Diagramm ist oft viel Code erforderlich. [Seaborn](https://seaborn.pydata.org/) ist eine Bibliothek, die _auf_ Matplotlib aufbaut und für die statistische Datenvisualisierung entwickelt wurde. Sie funktioniert direkt mit Pandas-DataFrames, wendet ansprechende Standardstile an und ermöglicht es Ihnen, mit deutlich weniger Code aussagekräftige Diagramme zu erstellen. Da Seaborn Matplotlib-Objekte zurückgibt, können Sie weiterhin alles, was Sie über Matplotlib wissen, zur Feinabstimmung des Ergebnisses verwenden.

> Falls Seaborn noch nicht installiert ist, installieren Sie es mit `pip install seaborn`.

1. Importieren Sie Seaborn am Anfang des Notebooks unterhalb der anderen Importe. Üblicherweise wird es unter dem Alias `sns`:

    ```python
    import seaborn as sns
    ```

### Streudiagramme zur Darstellung von Zusammenhängen

Ein wichtiger Teil der Untersuchung von Daten vor dem Erstellen eines Modells ist die Suche nach _Zusammenhängen_ zwischen Variablen. Ein [Streudiagramm](https://en.wikipedia.org/wiki/Scatter_plot) ist dafür eines der besten Werkzeuge: Wenn die Punkte einer Linie zu folgen scheinen, könnten die beiden Variablen korreliert sein – ein gutes Zeichen dafür, dass ein lineares Regressionsmodell funktionieren könnte.

1. Erstellen Sie das Streudiagramm zum Zusammenhang zwischen Preis und Monat von vorhin noch einmal, diesmal mit Seaborns [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (Beziehungsdiagramm), das direkt mit den Spalten Ihres DataFrames arbeitet:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Ein Seaborn-Streudiagramm zum Zusammenhang zwischen Preis und Monat](../../../../translated_images/de/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Sie können zu einem Liniendiagramm wechseln, indem Sie `kind="line"`übergeben. Seaborn zeichnet sogar ein schattiertes Band, das das Konfidenzintervall um die Linie herum darstellt:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Ein Seaborn-Liniendiagramm zum Zusammenhang zwischen Preis und Monat](../../../../translated_images/de/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Balkendiagramme zum Anzeigen von Verteilungen

Zuvor hast du die Daten von Hand gruppiert, um mit Matplotlib ein Balkendiagramm zu erstellen. Seaborns [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorialer Plot) übernimmt die Gruppierung und Aggregation für dich. Standardmäßig `kind="bar"` zeigt er den Mittelwert jeder Kategorie zusammen mit einer schwarzen Linie an, die das Konfidenzintervall angibt.

1. Erstelle ein Balkendiagramm des durchschnittlichen Preises pro Monat:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Ein Seaborn-Balkendiagramm mit der Preisverteilung pro Monat](../../../../translated_images/de/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Heatmaps zum Anzeigen von Korrelationen

Streudiagramme vergleichen jeweils zwei Variablen. Wenn du mehrere numerische Spalten hast, kannst du mit einer [Heatmap](https://en.wikipedia.org/wiki/Heat_map) die Stärke der Beziehung zwischen _jedem_ Spaltenpaar gleichzeitig anzeigen. Das ist eine gängige Methode, um herauszufinden, welche Merkmale am stärksten korrelieren, bevor du entscheidest, welche du einem Modell zuführst (und dieselbe Art von Diagramm wird später verwendet, um Konfusionsmatrizen bei der Klassifikation darzustellen).

1. Erstelle eine Korrelationsmatrix mit Pandas und zeichne sie anschließend mit Seaborns [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Die `annot=True` Option gibt die Korrelationswerte in jeder Zelle aus:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Eine Seaborn-Heatmap mit Korrelationen zwischen den numerischen Spalten](../../../../translated_images/de/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib oder Seaborn?

Es lohnt sich, beide Bibliotheken zu kennen:

- **Matplotlib** bietet dir präzise Kontrolle über jedes Element eines Diagramms und bildet die Grundlage, auf der fast alle anderen Python-Bibliotheken zur Diagrammerstellung aufbauen.
- **Seaborn** bietet Funktionen auf höherer Ebene und ansprechende Standardeinstellungen für statistische Diagramme, funktioniert direkt mit DataFrames und eignet sich oft besser für eine schnelle explorative Datenanalyse.

Ein gängiger Arbeitsablauf besteht darin, deine Daten zunächst mit Seaborn schnell zu erkunden und dann auf Matplotlib zurückzugreifen, wenn du Details anpassen möchtest.

---

## 🚀 Herausforderung

Erkunde die verschiedenen Arten von Visualisierungen, die Matplotlib und Seaborn bieten. Welche Arten eignen sich am besten für Regressionsprobleme?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Wiederholung und Selbststudium

Sieh dir die vielen Möglichkeiten zur Visualisierung von Daten an. Erstelle eine Liste der verschiedenen verfügbaren Bibliotheken und notiere, welche sich für bestimmte Arten von Aufgaben am besten eignen, zum Beispiel für 2D- oder 3D-Visualisierungen. Was findest du heraus?

## Aufgabe

[Visualisierungen erkunden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->