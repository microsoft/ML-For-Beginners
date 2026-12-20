# Erstellen eines Regressionsmodells mit Scikit-learn: Regression auf vier Arten

## Hinweis für Einsteiger

Lineare Regression wird verwendet, wenn wir einen **numerischen Wert** (vorhersagen möchten, zum Beispiel einen Hauspreis, die Temperatur oder den Umsatz).
Dabei wird eine Gerade ermittelt, die die Beziehung zwischen den Eingabemerkmalen und der Ausgabe bestmöglich darstellt.

In dieser Lektion konzentrieren wir uns darauf, das Konzept zu verstehen, bevor wir fortgeschrittenere Regressionstechniken untersuchen.
![Infografik zu linearer und polynomialer Regression](../../../../translated_images/de/linear-polynomial.5523c7cb6576ccab.webp)
> Infografik von [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Diese Lektion ist auf R verfügbar!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Einführung 

Bisher hast du anhand von Beispieldaten aus dem Kürbisdatenbestand zur Preisgestaltung untersucht, was Regression ist. Diesen Datenbestand verwenden wir während der gesamten Lektion. Außerdem hast du ihn mit Matplotlib visualisiert.

Jetzt kannst du dich eingehender mit Regression für ML befassen. Durch Visualisierungen kannst du Daten besser verstehen, doch die eigentliche Stärke des maschinellen Lernens liegt darin, _Modelle zu trainieren_. Modelle werden anhand historischer Daten trainiert, um Abhängigkeiten in den Daten automatisch zu erfassen. So können sie Ergebnisse für neue Daten vorhersagen, die das Modell noch nie zuvor gesehen hat.

In dieser Lektion lernst du mehr über zwei Arten der Regression: _einfache lineare Regression_ und _polynomiale Regression_, sowie die mathematischen Grundlagen dieser Verfahren. Mit diesen Modellen können wir Kürb preise anhand verschiedener Eingabedaten vorhersagen. 

[![ML für Einsteiger – Lineare Regression verstehen](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur linearen Regression anzusehen.

> In diesem Lehrplan setzen wir nur geringe mathematische Vorkenntnisse voraus und möchten die Inhalte auch für Lernende aus anderen Fachgebieten zugänglich machen. Achte daher auf Hinweise, 🧮 Infokästen, Diagramme und andere Lernhilfen, die das Verständnis erleichtern.

### Voraussetzungen

Inzwischen solltest du mit dem Aufbau der Kürbeldaten vertraut sein, die wir untersuchen. Sie sind in der begleitenden Lektion bereits vorab geladen und bereinigt und in der Datei _notebook.ipynb_ enthalten. In der Datei wird der Kürbispreis pro Bushel in einem neuen DataFrame angezeigt. Vergewissere dich, dass du diese Notebooks in Kernels in Visual Studio Code ausführen kannst.

### Vorbereitung

Zur Erinnerung: Du lädst diese Daten, um Fragen dazu zu stellen. 

- Wann ist der beste Zeitpunkt, um Kürbisse zu kaufen? 
- Welchen Preis kann ich für eine Kiste Miniaturkürbisse erwarten?
- Soll ich sie in halben Bushel-Körben oder in einer 1 1/9-Bushel-Kiste kaufen?
Untersuchen wir diese Daten weiter.

In der vorherigen Lektion hast du einen Pandas-DataFrame erstellt und mit einem Teil des ursprünglichen Datenbestands gefüllt. Dabei hast du die Preise auf den Bushel standardisiert. So konntest du allerdings nur etwa 400 Datenpunkte und nur für die Herbstmonate erfassen. 

Sieh dir die Daten an, die wir im begleitenden Notebook zu dieser Lektion bereits geladen haben. Die Daten sind vorab geladen, und ein erstes Streudiagramm zeigt die Monatsdaten. Vielleicht können wir die Daten noch genauer untersuchen, indem wir sie weiter bereinigen.

## Eine lineare Regressionsgerade

Wie du in Lektion 1 gelernt hast, besteht das Ziel einer linearen Regression darin, eine Gerade zu zeichnen, die:

- **Beziehungen zwischen Variablen aufzeigt**. die Beziehung zwischen Variablen aufzeigt
- **Vorhersagen ermöglicht**. genaue Vorhersagen darüber ermöglicht, wo ein neuer Datenpunkt im Verhältnis zu dieser Geraden liegen würde. 
 
Typischerweise wird bei der **Kleinste-Quadrate-Regression** eine solche Gerade gezeichnet. Der Begriff „Kleinste Quadrate“ bezieht sich auf das Verfahren, mit dem der Gesamtfehler unseres Modells minimiert wird. Für jeden Datenpunkt messen wir den vertikalen Abstand (Residuum genannt) zwischen dem tatsächlichen Punkt und unserer Regressionsgeraden.  

Wir quadrieren diese Abstände vor allem aus zwei Gründen:  

1. **Betrag statt Vorzeichen:** Ein Fehler von -5 soll genauso behandelt werden wie ein Fehler von +5. Durch das Quadrieren werden alle Werte positiv.  

2. **Ausreißer stärker gewichten:** Durch das Quadrieren fallen größere Fehler stärker ins Gewicht. Dadurch verläuft die Gerade näher an weiter entfernten Punkten.  

Anschließend addieren wir alle quadrierten Werte. Unser Ziel ist es, diejenige Gerade zu finden, bei der diese Summe möglichst klein ist (der kleinstmögliche Wert)– daher der Name „Kleinste Quadrate“.  

> **🧮 Zeig mir die Mathematik** 
> 
> Diese Gerade, die als _Ausgleichsgerade_ bezeichnet wird, lässt sich durch [eine Gleichung](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` ist die „erklärende Variable“. `Y` ist die „abhängige Variable“. Die Steigung der Geraden ist `b` und `a` ist der y-Achsenabschnitt, also der Wert von `Y` wenn `X = 0`. 
>
>![die Steigung berechnen](../../../../translated_images/de/slope.f3c9d5910ddbfcf9.webp)
>
> Berechne zuerst die Steigung `b`. Infografik von [Jen Looper](https://twitter.com/jenlooper)
>
> Anders ausgedrückt: Bezogen auf unsere ursprüngliche Frage zu den Kürbisdaten – „Den Kürbispreis pro Bushel anhand des Monats vorhersagen“ – steht `X` für den Preis und `Y` für den Verkaufsmonat. 
>
>![die Gleichung vervollständigen](../../../../translated_images/de/calculation.a209813050a1ddb1.webp)
>
> Berechne den Wert von Y. Wenn du ungefähr $4 zahlst, muss es April sein! Infografik von [Jen Looper](https://twitter.com/jenlooper)
>
> Die Berechnung der Geraden muss ihre Steigung berücksichtigen, die auch vom Achsenabschnitt abhängt, also davon, wo sich `Y` befindet, wenn `X = 0`.
>
> Die Berechnung dieser Werte kannst du auf [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) nachvollziehen. Besuche auch [diesen Kleinste-Quadrate-Rechner](https://www.mathsisfun.com/data/least-squares-calculator.html) und beobachte, wie sich die Zahlenwerte auf die Gerade auswirken.

## Korrelation

Ein weiterer Begriff, den du kennen solltest, ist der **Korrelationskoeffizient** zwischen den gegebenen Variablen X und Y. Mit einem Streudiagramm kannst du diesen Koeffizienten schnell veranschaulichen. Sind die Datenpunkte in einer ordentlichen Linie angeordnet, ist die Korrelation hoch. Sind sie hingegen überall im Diagramm verteilt, ist die Korrelation zwischen X und Y niedrig.

Ein gutes lineares Regressionsmodell hat einen hohen (näher an 1 als an 0) Korrelationskoeffizienten, wenn die Kleinste-Quadrate-Regression mit einer Regressionsgeraden verwendet wird.

✅ Führe das zu dieser Lektion gehörende Notebook aus und sieh dir das Streudiagramm für Monat und Preis an. Scheint es deiner visuellen Einschätzung nach eine hohe oder niedrige Korrelation zwischen Monat und Preis bei den Kürbisverkäufen zu geben? Ändert sich das, wenn du statt `Month`, zum Beispiel *den Tag des Jahres* (also die Anzahl der Tage seit Jahresbeginn)?

Im folgenden Code gehen wir davon aus, dass wir die Daten bereinigt und einen DataFrame namens `new_pumpkins`erhalten haben, ähnlich wie den folgenden:

ID | Monat | TagDesJahres | Sorte | Stadt | Packung | Niedrigster Preis | Höchster Preis | Preis
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | KUCHENTYP | BALTIMORE | 1 1/9-Bushel-Kartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | KUCHENTYP | BALTIMORE | 1 1/9-Bushel-Kartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | KUCHENTYP | BALTIMORE | 1 1/9-Bushel-Kartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | KUCHENTYP | BALTIMORE | 1 1/9-Bushel-Kartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | KUCHENTYP | BALTIMORE | 1 1/9-Bushel-Kartons | 15.0 | 15.0 | 13.636364

> Der Code zum Bereinigen der Daten ist verfügbar in [`notebook.ipynb`](notebook.ipynb). Wir haben dieselben Bereinigungsschritte wie in der vorherigen Lektion ausgeführt und die Spalte `DayOfYear` anhand des folgenden Ausdrucks berechnet: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nachdem du nun die mathematischen Grundlagen der linearen Regression verstanden hast, erstellen wir ein Regressionsmodell, um herauszufinden, ob wir vorhersagen können, welche Packung Kürbisse den besten Preis bietet. Wer Kürbisse für ein Kürbisfeld zu einem Feiertag kauft, könnte diese Information nutzen, um den Einkauf der Kürbispakete für das Feld zu optimieren.

## Auf der Suche nach Korrelation

[![ML für Einsteiger – Auf der Suche nach Korrelation: der Schlüssel zur linearen Regression](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur Korrelation anzusehen.

In der vorherigen Lektion hast du wahrscheinlich gesehen, dass der Durchschnittspreis in den verschiedenen Monaten etwa so aussieht:

<img alt="Average price by month" src="../../../../translated_images/de/barchart.a833ea9194346d76.webp" width="50%"/>

Das deutet auf eine gewisse Korrelation hin. Wir können versuchen, ein lineares Regressionsmodell zu trainieren, um die Beziehung zwischen `Month` und `Price`, oder zwischen `DayOfYear` und `Price`vorherzusagen. Das folgende Streudiagramm zeigt die letztgenannte Beziehung:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/de/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Prüfen wir mit der Funktion `corr` , ob eine Korrelation besteht:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Die Korrelation scheint mit `Month` recht gering zu sein: -0,15; mit `DayOfYear`liegt sie bei -0,17. Es könnte jedoch noch eine weitere wichtige Beziehung geben. Offenbar gibt es verschiedene Preisgruppen, die den unterschiedlichen Kürbissorten entsprechen. Um diese Vermutung zu überprüfen, stellen wir jede Kürbiskategorie in einer anderen Farbe dar. Indem wir einen Parameter an `ax` übergeben, können wir mit der `scatter` Plot-Funktion alle Punkte im selben Diagramm darstellen:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/de/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Unsere Untersuchung deutet darauf hin, dass die Sorte den Gesamtpreis stärker beeinflusst als der tatsächliche Verkaufstag. Das lässt sich an einem Balkendiagramm erkennen:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/de/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Betrachten wir zunächst nur eine Kürbissorte, den „Kuchentyp“, und untersuchen wir, wie sich das Datum auf den Preis auswirkt:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/de/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Wenn wir nun die Korrelation zwischen `Price` und `DayOfYear` mit der Funktion `corr` berechnen, erhalten wir etwa `-0.27` – das bedeutet, dass es sinnvoll ist, ein Vorhersagemodell zu trainieren.

> Bevor wir ein lineares Regressionsmodell trainieren, müssen wir sicherstellen, dass unsere Daten bereinigt sind. Lineare Regression funktioniert nicht gut mit fehlenden Werten. Daher ist es sinnvoll, alle leeren Zellen zu entfernen:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Alternativ könnten wir die leeren Werte durch Mittelwerte aus der entsprechenden Spalte ersetzen.

## Einfache lineare Regression

[![ML für Einsteiger – Lineare und polynomiale Regression mit Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klicke auf das Bild oben, um eine kurze Videoübersicht zur linearen und polynomialen Regression anzusehen.

Zum Trainieren unseres linearen Regressionsmodells verwenden wir die Bibliothek **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Zunächst trennen wir die Eingabewerte (Merkmale) und die erwartete Ausgabe (Zielvariable) in separate numpy-Arrays auf:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Beachte, dass wir auf die Eingabedaten `reshape` anwenden mussten, damit das Paket für lineare Regression sie korrekt verarbeiten kann. Die lineare Regression erwartet als Eingabe ein 2D-Array, in dem jede Zeile des Arrays einem Vektor aus Eingabemerkmalen entspricht. Da wir nur eine Eingabe haben, benötigen wir ein Array mit der Form N&times;1, wobei N der Größe des Datenbestands entspricht.

Anschließend müssen wir die Daten in Trainings- und Testdatensätze aufteilen, damit wir unser Modell nach dem Training überprüfen können:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Zum Schluss benötigt das eigentliche Training des linearen Regressionsmodells nur zwei Codezeilen. Wir definieren das Objekt `LinearRegression` und passen es mit der Methode `fit` an unsere Daten an:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Das `LinearRegression` Objekt nach `fit`enthält alle Regressionskoeffizienten, auf die mit der `.coef_` Eigenschaft zugegriffen werden kann. In unserem Fall gibt es nur einen Koeffizienten, der ungefähr `-0.017`betragen sollte. Das bedeutet, dass die Preise mit der Zeit leicht, aber nicht allzu stark sinken – um etwa 2 Cent pro Tag. Auch den Schnittpunkt der Regression mit der Y-Achse können wir mit `lin_reg.intercept_` abrufen – er wird ungefähr `21` betragen und gibt in unserem Fall den Preis zu Jahresbeginn an.

Um zu sehen, wie genau unser Modell ist, können wir Preise für einen Testdatensatz vorhersagen und anschließend messen, wie nahe unsere Vorhersagen an den erwarteten Werten liegen. Dazu können wir den quadratischen Mittelwertfehler (RMSE) verwenden. Er ist die Quadratwurzel aus dem Mittelwert aller quadrierten Differenzen zwischen erwartetem und vorhergesagtem Wert.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Unser Fehler beträgt offenbar etwa 2 Punkte, also ~17 %. Nicht besonders gut. Ein weiterer Indikator für die Modellqualität ist der **Bestimmtheitskoeffizient**, den wir wie folgt ermitteln können:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Wenn der Wert 0 beträgt, bedeutet das, dass das Modell die Eingabedaten nicht berücksichtigt und sich wie der *schlechteste lineare Prädiktor*, verhält, der einfach den Mittelwert des Ergebnisses zurückgibt. Ein Wert von 1 bedeutet, dass wir alle erwarteten Ausgaben perfekt vorhersagen können. In unserem Fall liegt der Koeffizient bei etwa 0,06 und ist damit ziemlich niedrig.

Wir können auch die Testdaten zusammen mit der Regressionsgeraden darstellen, um besser zu sehen, wie die Regression in unserem Fall funktioniert:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/de/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomiale Regression

Eine weitere Art der linearen Regression ist die polynomiale Regression. Zwar besteht manchmal ein linearer Zusammenhang zwischen Variablen – je größer der Kürbis vom Volumen her, desto höher der Preis –, doch lassen sich manche Zusammenhänge nicht als Ebene oder Gerade darstellen. 

✅ Hier sind [einige weitere Beispiele](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) für Daten, für die eine polynomiale Regression geeignet sein könnte

Betrachten Sie noch einmal den Zusammenhang zwischen Datum und Preis. Sieht dieses Streudiagramm so aus, als müsste es unbedingt mit einer Geraden analysiert werden? Können die Preise nicht schwanken? In diesem Fall können Sie die polynomiale Regression ausprobieren.

✅ Polynome sind mathematische Ausdrücke, die aus einer oder mehreren Variablen und Koeffizienten bestehen können

Bei der polynomialen Regression wird eine Kurve erstellt, die nichtlineare Daten besser abbildet. In unserem Fall können wir die Daten mit einer Parabel anpassen, die innerhalb des Jahres an einem bestimmten Punkt ihr Minimum erreicht, wenn wir ein quadriertes `DayOfYear` Merkmal in die Eingabedaten aufnehmen.

Scikit-learn enthält eine praktische [Pipeline-API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) zum Kombinieren verschiedener Datenverarbeitungsschritte. Eine **Pipeline** ist eine Kette von **Schätzern**. In unserem Fall erstellen wir eine Pipeline, die zunächst polynomiale Merkmale zu unserem Modell hinzufügt und anschließend die Regression trainiert:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Mit `PolynomialFeatures(2)` beziehen wir alle Polynome zweiten Grades aus den Eingabedaten ein. In unserem Fall bedeutet das lediglich `DayOfYear`<sup>2</sup>, aber bei zwei Eingabevariablen X und Y werden dadurch X<sup>2</sup>, XY und Y<sup>2</sup>hinzugefügt. Bei Bedarf können wir auch Polynome höheren Grades verwenden.

Pipelines lassen sich genauso verwenden wie das ursprüngliche `LinearRegression` Objekt, d. h. wir können `fit` die Pipeline `predict` verwenden, um die Vorhersageergebnisse zu erhalten:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Um die glatte Näherungskurve darzustellen, verwenden wir `np.linspace` und erstellen einen gleichmäßigen Bereich von Eingabewerten, statt die ungeordneten Testdaten direkt darzustellen (– das würde eine Zickzacklinie ergeben):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Hier ist das Diagramm mit den Testdaten und der Näherungskurve:

<img alt="Polynomial regression" src="../../../../translated_images/de/poly-results.ee587348f0f1f60b.webp" width="50%" />

Mit der polynomialen Regression erhalten wir einen etwas niedrigeren RMSE und einen höheren Bestimmtheitskoeffizienten, aber die Verbesserung ist nicht wesentlich. Wir müssen weitere Merkmale berücksichtigen!

> Sie sehen, dass die niedrigsten Kürbispreise etwa um Halloween herum zu beobachten sind. Wie lässt sich das erklären? 

🎃 Herzlichen Glückwunsch! Sie haben gerade ein Modell erstellt, mit dem sich der Preis von Speisekürbissen vorhersagen lässt. Wahrscheinlich könnten Sie dasselbe Verfahren für alle Kürbissorten wiederholen, aber das wäre mühsam. Wir lernen jetzt, wie wir die Kürbissorte in unserem Modell berücksichtigen können!

## Kategoriale Merkmale

Im Idealfall möchten wir mit demselben Modell Preise für verschiedene Kürbissorten vorhersagen können. Die `Variety` Spalte unterscheidet sich jedoch etwas von Spalten wie `Month`, da sie nicht numerische Werte enthält. Solche Spalten werden als **kategorial**.

[![ML für Anfänger – Vorhersagen mit kategorialen Merkmalen und linearer Regression](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Klicken Sie auf das Bild oben, um eine kurze Videoübersicht zur Verwendung kategorialer Merkmale anzusehen.

Hier sehen Sie, wie der Durchschnittspreis von der Sorte abhängt:

<img alt="Average price by variety" src="../../../../translated_images/de/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Um die Sorte zu berücksichtigen, müssen wir sie zunächst in eine numerische Form umwandeln, also **kodieren** . Dafür gibt es mehrere Möglichkeiten:

* Eine einfache **numerische Kodierung** erstellt eine Tabelle mit den verschiedenen Sorten und ersetzt anschließend den Sortennamen durch einen Index in dieser Tabelle. Für die lineare Regression ist das nicht optimal, da sie den tatsächlichen numerischen Wert des Index verwendet und ihn, multipliziert mit einem Koeffizienten, zum Ergebnis addiert. In unserem Fall ist der Zusammenhang zwischen Indexzahl und Preis eindeutig nichtlinear – selbst wenn wir darauf achten, die Indizes in einer bestimmten Reihenfolge anzuordnen.
* **Bei der One-Hot-Kodierung** wird die `Variety` Spalte durch 4 verschiedene Spalten ersetzt, eine für jede Sorte. Jede Spalte enthält `1` , wenn die entsprechende Zeile zu einer bestimmten Sorte gehört, und `0` andernfalls. Das bedeutet, dass die lineare Regression vier Koeffizienten erhält – einen für jede Kürbissorte, die jeweils für den „Ausgangspreis“ verantwortlich sind (oder genauer gesagt für den „zusätzlichen Preis“) der jeweiligen Sorte.

Der folgende Code zeigt, wie wir eine Sorte per One-Hot-Kodierung kodieren können:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | MÄRCHEN | MINIATUR | GEMISCHTE ERBSTÜCK-SORTEN | SPEISEKÜRBIS
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Um die lineare Regression mit der One-Hot-kodierten Sorte als Eingabe zu trainieren, müssen wir nur `X` initialisieren und die `y` Daten korrekt

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Der übrige Code ist derselbe wie oben zum Trainieren der linearen Regression. Wenn Sie ihn ausprobieren, werden Sie sehen, dass der mittlere quadratische Fehler ungefähr gleich bleibt, der Bestimmtheitskoeffizient aber deutlich höher ist (~77%). Noch genauere Vorhersagen erhalten wir, wenn wir weitere kategoriale Merkmale sowie numerische Merkmale wie `Month` oder `DayOfYear`berücksichtigen. Um ein großes Merkmalsarray zu erstellen, können wir `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Hier berücksichtigen wir außerdem `City` und den `Package` Typ. Damit erhalten wir einen RMSE von 2,84 (10.5%)und einen Bestimmtheitskoeffizienten von 0,94!

## Alles zusammenführen

Für das beste Modell können wir kombinierte (One-Hot-kodierte kategoriale und numerische) Daten aus dem obigen Beispiel zusammen mit der polynomialen Regression verwenden. Hier ist der vollständige Code, der Ihnen die Arbeit erleichtert:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Damit sollten wir einen Bestimmtheitskoeffizienten von fast 97 % und einen RMSE von 2,23 erreichen (~8 % Vorhersagefehler).

| Modell | RMSE | Bestimmtheitskoeffizient |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Linear mit allen Merkmalen | 2.84 (10.5%) | 0.94 |
| Polynomial mit allen Merkmalen | 2.23 (8.25%) | 0.97 |

🏆 Gut gemacht! Sie haben in einer Lektion vier Regressionsmodelle erstellt und die Modellqualität auf 97 % verbessert. Im letzten Abschnitt zur Regression lernen Sie die logistische Regression kennen, mit der sich Kategorien bestimmen lassen. 

---
## 🚀 Herausforderung

Testen Sie in diesem Notebook verschiedene Variablen, um zu sehen, wie die Korrelation mit der Modellgenauigkeit zusammenhängt.

## [Quiz nach der Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Wiederholung und Selbststudium

In dieser Lektion haben wir die lineare Regression kennengelernt. Es gibt weitere wichtige Arten der Regression. Lesen Sie über die Verfahren Stepwise, Ridge, Lasso und Elasticnet. Ein empfehlenswerter Kurs, um mehr darüber zu lernen, ist der [Stanford-Kurs zu statistischem Lernen](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Aufgabe 

[Erstellen Sie ein Modell](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->