# Techniken des maschinellen Lernens

Der Prozess der Entwicklung, Nutzung und Wartung von Machine-Learning-Modellen und der von ihnen verwendeten Daten unterscheidet sich deutlich von vielen anderen Entwicklungsabläufen. In dieser Lektion machen wir den Prozess verständlich und skizzieren die wichtigsten Techniken, die du kennen musst. Du wirst:

- Die grundlegenden Prozesse des maschinellen Lernens auf hoher Ebene verstehen.
- Grundlegende Konzepte wie „Modelle“, „Vorhersagen“ und „Trainingsdaten“ kennenlernen.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML für Anfänger – Techniken des maschinellen Lernens](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Klicke auf das Bild oben, um ein kurzes Video zu dieser Lektion anzusehen.

## Einführung

Auf hoher Ebene umfasst die Praxis der Entwicklung von Machine-Learning- (ML-) Prozessen mehrere Schritte:

1. **Die Fragestellung festlegen**. Die meisten ML-Prozesse beginnen mit einer Frage, die sich nicht durch ein einfaches Programm mit Bedingungen oder eine regelbasierte Engine beantworten lässt. Häufig geht es dabei um Vorhersagen auf Grundlage einer Datensammlung.
2. **Daten erfassen und aufbereiten**. Um deine Frage beantworten zu können, brauchst du Daten. Die Qualität und manchmal auch die Menge deiner Daten bestimmen, wie gut du deine ursprüngliche Frage beantworten kannst. Die Visualisierung der Daten ist ein wichtiger Teil dieser Phase. Dazu gehört auch, die Daten in eine Trainings- und eine Testgruppe aufzuteilen, um ein Modell zu erstellen.
3. **Eine Trainingsmethode auswählen**. Je nach Fragestellung und Art deiner Daten musst du entscheiden, wie du ein Modell trainieren möchtest, damit es deine Daten möglichst gut abbildet und darauf basierend präzise Vorhersagen trifft. Dieser Teil deines ML-Prozesses erfordert besondere Fachkenntnisse und oft umfangreiches Experimentieren.
4. **Das Modell trainieren**. Mithilfe deiner Trainingsdaten verwendest du verschiedene Algorithmen, um ein Modell darauf zu trainieren, Muster in den Daten zu erkennen. Das Modell kann interne Gewichtungen nutzen, die angepasst werden können, um bestimmte Teile der Daten stärker als andere zu berücksichtigen und so ein besseres Modell zu erstellen.
5. **Das Modell evaluieren**. Du verwendest bisher ungesehene Daten (deine Testdaten) aus deiner Datensammlung, um zu prüfen, wie gut das Modell funktioniert.
6. **Parameter abstimmen**. Je nachdem, wie gut dein Modell funktioniert, kannst du den Prozess mit anderen Parametern oder Variablen wiederholen, die das Verhalten der zum Trainieren des Modells verwendeten Algorithmen steuern.
7. **Vorhersagen treffen**. Verwende neue Eingaben, um die Genauigkeit deines Modells zu testen.

## Welche Frage soll gestellt werden?

Computer sind besonders gut darin, verborgene Muster in Daten aufzudecken. Diese Fähigkeit ist für Forschende sehr nützlich, die Fragen zu einem bestimmten Fachgebiet haben, die sich nicht ohne Weiteres durch eine regelbasierte Engine beantworten lassen. Bei einer versicherungsmathematischen Aufgabe könnte ein Data Scientist beispielsweise selbst erstellte Regeln zur Sterblichkeit von Rauchenden und Nichtrauchenden entwickeln.

Wenn jedoch viele weitere Variablen in die Berechnung einbezogen werden, kann ein ML-Modell vergangene Gesundheitsdaten möglicherweise effizienter nutzen, um zukünftige Sterberaten vorherzusagen. Ein erfreulicheres Beispiel wären Wettervorhersagen für den April an einem bestimmten Ort auf Grundlage von Daten zu Breitengrad, Längengrad, Klimawandel, Nähe zum Meer, Mustern des Jetstreams und vielem mehr.

✅ Diese [Folienpräsentation](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) zu Wettermodellen bietet einen historischen Überblick über den Einsatz von ML in der Wetteranalyse.  

## Vorbereitende Aufgaben

Bevor du mit der Erstellung deines Modells beginnst, musst du mehrere Aufgaben erledigen. Um deine Fragestellung zu testen und anhand der Vorhersagen eines Modells eine Hypothese aufzustellen, musst du mehrere Elemente bestimmen und konfigurieren.

### Daten

Um deine Frage zuverlässig beantworten zu können, brauchst du eine ausreichende Menge geeigneter Daten. An diesem Punkt sind zwei Dinge zu erledigen:

- **Daten erfassen**. Beachte die vorherige Lektion zur Fairness bei der Datenanalyse und erfasse deine Daten sorgfältig. Achte auf die Quellen der Daten, mögliche inhärente Verzerrungen und dokumentiere ihre Herkunft.
- **Daten aufbereiten**. Die Datenaufbereitung umfasst mehrere Schritte. Möglicherweise musst du Daten zusammenführen und normalisieren, wenn sie aus unterschiedlichen Quellen stammen. Du kannst Qualität und Umfang der Daten durch verschiedene Methoden verbessern, zum Beispiel indem du Zeichenfolgen in Zahlen umwandelst (wie wir es in [Clustering](../../5-Clustering/1-Visualize/README.md))tun. Vielleicht erzeugst du auch neue Daten auf Grundlage der ursprünglichen Daten, (wie wir es in [Klassifizierung](../../4-Classification/1-Introduction/README.md))tun. Du kannst die Daten bereinigen und bearbeiten, (wie wir es vor der [Web-App](../../3-Web-App/README.md) Lektion)tun. Je nach deinen Trainingstechniken musst du sie möglicherweise auch randomisieren und mischen.

✅ Nachdem du deine Daten erfasst und verarbeitet hast, prüfe kurz, ob ihre Struktur es dir ermöglicht, deine beabsichtigte Frage zu beantworten. Vielleicht eignen sich die Daten nicht gut für deine Aufgabe, wie wir in unseren [Clustering-](../../5-Clustering/1-Visualize/README.md) Lektionen feststellen!

### Features und Zielvariable

Ein [Merkmal](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) ist eine messbare Eigenschaft deiner Daten. In vielen Datensätzen wird es durch eine Spaltenüberschrift wie „Datum“, „Größe“ oder „Farbe“ dargestellt. Deine Feature-Variable, die üblicherweise als `X` im Code dargestellt wird, ist die Eingabevariable, die zum Trainieren eines Modells verwendet wird.

Ein Ziel ist etwas, das du vorherzusagen versuchst. Die Zielvariable, die üblicherweise als `y` im Code dargestellt wird, ist die Antwort auf die Frage, die du anhand deiner Daten stellen möchtest: Welche **Farbe** von Kürbissen wird im Dezember am günstigsten sein? Welche Stadtviertel in San Francisco haben die besten Immobilien- **preise**? Manchmal wird die Zielvariable auch als Label-Attribut bezeichnet.

### Die Feature-Variable auswählen

🎓 **Feature-Auswahl und Feature-Extraktion** Woher weißt du, welche Variable du beim Erstellen eines Modells auswählen solltest? Wahrscheinlich wirst du Features auswählen oder extrahieren, um die richtigen Variablen für das leistungsfähigste Modell zu finden. Das ist jedoch nicht dasselbe: „Bei der Feature-Extraktion werden aus Funktionen der ursprünglichen Features neue Features erstellt, während die Feature-Auswahl eine Teilmenge der Features zurückgibt.“ ([Quelle](https://wikipedia.org/wiki/Feature_selection))

### Daten visualisieren

Ein wichtiger Bestandteil des Werkzeugkastens eines Data Scientists ist die Möglichkeit, Daten mithilfe hervorragender Bibliotheken wie Seaborn oder MatPlotLib zu visualisieren. Eine visuelle Darstellung deiner Daten kann verborgene Korrelationen aufdecken, die du nutzen kannst. Deine Visualisierungen können dir auch dabei helfen, Verzerrungen oder unausgewogene Daten aufzudecken (wie wir in [Klassifizierung](../../4-Classification/2-Classifiers-1/README.md)).

### deiner Daten entdecken

Vor dem Training musst du deinen Datensatz in zwei oder mehr unterschiedlich große Teile aufteilen, die die Daten dennoch gut repräsentieren.

- **Training**. Dieser Teil des Datensatzes wird an dein Modell angepasst, um es zu trainieren. Er macht den Großteil des ursprünglichen Datensatzes aus.
- **Testen**. Ein Testdatensatz ist eine unabhängige Datengruppe, die oft aus den ursprünglichen Daten zusammengestellt wird und mit der du die Leistung des erstellten Modells überprüfst.
- **Validierung**. Ein Validierungsdatensatz ist eine kleinere, unabhängige Gruppe von Beispielen, mit der du die Hyperparameter oder die Architektur des Modells abstimmst, um es zu verbessern. Je nach Umfang deiner Daten und deiner Fragestellung musst du diesen dritten Datensatz möglicherweise nicht erstellen (wie wir in [Zeitreihenprognosen](../../7-TimeSeries/1-Introduction/README.md)).

## Ein Modell erstellen

Mithilfe deiner Trainingsdaten besteht dein Ziel darin, ein Modell – also eine statistische Repräsentation deiner Daten – mit verschiedenen Algorithmen zu erstellen und es zu **trainieren** . Beim Training wird das Modell mit Daten konfrontiert. Dadurch kann es Annahmen über erkannte Muster treffen, diese überprüfen und annehmen oder verwerfen.

### Eine Trainingsmethode auswählen

Je nach Fragestellung und Art deiner Daten wählst du eine Trainingsmethode aus. Wenn du die [Dokumentation von Scikit-learn](https://scikit-learn.org/stable/user_guide.html) durchgehst – die wir in diesem Kurs verwenden –, kannst du viele Möglichkeiten kennenlernen, ein Modell zu trainieren. Je nach deiner Erfahrung musst du möglicherweise mehrere Methoden ausprobieren, um das beste Modell zu erstellen. Wahrscheinlich durchläufst du einen Prozess, in dem Data Scientists die Leistung eines Modells bewerten, indem sie ihm ungesehene Daten zuführen, die Genauigkeit, Verzerrungen und andere qualitätsmindernde Probleme prüfen und die für die jeweilige Aufgabe am besten geeignete Trainingsmethode auswählen.

### Ein Modell trainieren

Mit deinen Trainingsdaten bist du nun bereit, es anzupassen, um ein Modell zu erstellen. In vielen ML-Bibliotheken wirst du auf den Code „model.fit“ stoßen. Dabei übergibst du deine Feature-Variable als Array von Werten (üblicherweise „X“) und eine Zielvariable (üblicherweise „y“).

### Das Modell evaluieren

Sobald der Trainingsprozess abgeschlossen ist (das Training eines großen Modells kann viele Iterationen oder „Epochen“ erfordern)kannst du die Qualität des Modells bewerten, indem du seine Leistung anhand von Testdaten überprüfst. Diese Daten sind eine Teilmenge der ursprünglichen Daten, die das Modell zuvor noch nicht analysiert hat. Du kannst eine Tabelle mit Kennzahlen zur Qualität deines Modells ausgeben.

🎓 **Modellanpassung**

Im Kontext des maschinellen Lernens bezeichnet die Modellanpassung die Genauigkeit der zugrunde liegenden Funktion des Modells, wenn es versucht, ihm unbekannte Daten zu analysieren.

🎓 **Unteranpassung** und **Überanpassung** sind häufige Probleme, die die Qualität eines Modells beeinträchtigen. Dabei passt sich das Modell entweder nicht gut genug oder zu stark an die Daten an. Dadurch weichen seine Vorhersagen entweder zu wenig oder zu stark von den Trainingsdaten ab. Ein überangepasstes Modell sagt die Trainingsdaten zu genau voraus, weil es deren Details und Rauschen zu stark gelernt hat. Ein unterangepasstes Modell ist ungenau, da es weder seine Trainingsdaten noch bisher ungesehene Daten präzise analysieren kann.

![überangepasstes Modell](../../../../translated_images/de/overfitting.1c132d92bfd93cb6.webp)
> Infografik von [Jen Looper](https://twitter.com/jenlooper)

## Parameter abstimmen

Wenn das erste Training abgeschlossen ist, beobachte die Qualität des Modells und überlege, ob du sie durch Anpassung der „Hyperparameter“ verbessern kannst. Mehr über diesen Prozess erfährst du [in der Dokumentation](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Vorhersage

Jetzt kannst du ganz neue Daten verwenden, um die Genauigkeit deines Modells zu testen. Bei der „angewandten“ ML-Entwicklung, bei der du Webanwendungen erstellst, die das Modell in der Produktion nutzen, kann dieser Prozess die Erfassung von Benutzereingaben umfassen (zum Beispiel einen Knopfdruck) um eine Variable festzulegen und sie zur Inferenz oder Auswertung an das Modell zu übergeben.

In diesen Lektionen lernst du, wie du diese Schritte zum Vorbereiten, Erstellen, Testen, Evaluieren und Vorhersagen durchführst – all die Tätigkeiten eines Data Scientists und noch mehr –, während du deinen Weg zum „Full-Stack“-ML-Ingenieur fortsetzt.

---

## 🚀Herausforderung

Zeichne ein Flussdiagramm, das die Schritte einer ML-Fachkraft darstellt. Wo stehst du gerade in diesem Prozess? Wo erwartest du Schwierigkeiten? Was erscheint dir einfach?

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Wiederholung und Selbststudium

Suche online nach Interviews mit Data Scientists, in denen sie über ihren Arbeitsalltag sprechen. Hier ist [eins](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Aufgabe

[Interviewe einen Data Scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->