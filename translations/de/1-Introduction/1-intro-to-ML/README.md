# Einführung in maschinelles Lernen

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![ML für Einsteiger – Einführung in maschinelles Lernen für Anfänger](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Klicke auf das Bild oben, um ein kurzes Video zu dieser Lektion anzusehen.

Willkommen zu diesem Kurs über klassisches maschinelles Lernen für Einsteiger! Ganz gleich, ob du dieses Thema zum ersten Mal erkundest oder als erfahrene ML-Fachkraft dein Wissen auffrischen möchtest – wir freuen uns, dass du dabei bist! Wir möchten einen freundlichen Einstieg in dein ML-Studium schaffen und freuen uns über dein [Feedback](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Einführung in ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Klicke auf das Bild oben, um ein Video anzusehen: John Guttag vom MIT stellt maschinelles Lernen vor

---
## Erste Schritte mit maschinellem Lernen

Bevor du mit diesem Lehrplan beginnst, musst du deinen Computer so einrichten, dass du Notebooks lokal ausführen kannst.

- **Richte deinen Computer mithilfe dieser Videos ein**. Nutze die folgenden Links, um zu erfahren, [wie du Python installierst](https://youtu.be/CXZYvNRIAKM) auf deinem System und [wie du einen Texteditor einrichtest](https://youtu.be/EU8eayHWoZg) für die Entwicklung.
- **Python lernen**. Außerdem empfehlen wir dir, Grundkenntnisse in [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott)zu haben. Diese Programmiersprache ist für Data Scientists nützlich und wird in diesem Kurs verwendet.
- **Node.js und JavaScript lernen**. Beim Erstellen von Web-Apps verwenden wir in diesem Kurs auch einige Male JavaScript. Daher benötigst du [node](https://nodejs.org) und [npm](https://www.npmjs.com/) installiert sowie [Visual Studio Code](https://code.visualstudio.com/) für die Entwicklung mit Python und JavaScript.
- **Ein GitHub-Konto erstellen**. Da du uns hier auf [GitHub](https://github.com)gefunden hast, hast du vielleicht bereits ein Konto. Falls nicht, erstelle eines und erstelle anschließend einen Fork dieses Lehrplans, um ihn selbst zu verwenden. (Gib uns gern auch einen Stern 😊)
- **Scikit-learn kennenlernen**. Mache dich vertraut mit [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), einer Sammlung von ML-Bibliotheken, auf die wir in diesen Lektionen verweisen.

---
## Was ist maschinelles Lernen?

Der Begriff „maschinelles Lernen“ gehört heute zu den beliebtesten und am häufigsten verwendeten Begriffen. Wenn du dich auch nur ein wenig mit Technologie auskennst – unabhängig davon, in welchem Bereich du arbeitest –, hast du diesen Begriff wahrscheinlich schon einmal gehört. Wie maschinelles Lernen funktioniert, ist den meisten Menschen jedoch ein Rätsel. Für Einsteiger kann das Thema manchmal überwältigend wirken. Deshalb ist es wichtig zu verstehen, was maschinelles Lernen eigentlich ist, und es Schritt für Schritt anhand praktischer Beispiele kennenzulernen.

---
## Der Hype-Zyklus

![ML-Hype-Zyklus](../../../../translated_images/de/hype.07183d711a17aafe.webp)

> Google Trends zeigt den jüngsten „Hype-Zyklus“ rund um den Begriff „maschinelles Lernen“.

---
## Ein geheimnisvolles Universum

Wir leben in einem Universum voller faszinierender Geheimnisse. Große Wissenschaftler wie Stephen Hawking, Albert Einstein und viele andere haben ihr Leben der Suche nach bedeutsamen Erkenntnissen gewidmet, die die Geheimnisse unserer Welt enthüllen. Das gehört zum Menschsein und zum Lernen: Ein menschliches Kind lernt mit jedem Jahr neue Dinge und entdeckt nach und nach die Strukturen seiner Welt, bis es erwachsen ist.

---
## Das Gehirn eines Kindes

Das Gehirn und die Sinne eines Kindes nehmen die Gegebenheiten seiner Umgebung wahr und lernen nach und nach die verborgenen Muster des Lebens kennen. Diese helfen dem Kind, logische Regeln zu entwickeln, um die erlernten Muster zu erkennen. Der Lernprozess des menschlichen Gehirns macht uns zu den komplexesten Lebewesen dieser Welt. Indem wir fortwährend verborgene Muster entdecken und auf ihnen aufbauen, können wir uns unser ganzes Leben lang weiterentwickeln. Diese Lernfähigkeit und die Fähigkeit zur Weiterentwicklung hängen mit einem Konzept namens [neuronale Plastizität](https://www.simplypsychology.org/brain-plasticity.html)zusammen. Oberflächlich betrachtet lassen sich einige motivierende Ähnlichkeiten zwischen dem Lernprozess des menschlichen Gehirns und den Konzepten des maschinellen Lernens ziehen.

---
## Das menschliche Gehirn

Das [menschliche Gehirn](https://www.livescience.com/29365-human-brain.html) nimmt Dinge aus der realen Welt wahr, verarbeitet die wahrgenommenen Informationen, trifft vernünftige Entscheidungen und führt je nach Situation bestimmte Handlungen aus. Das nennen wir intelligentes Verhalten. Wenn wir den Prozess intelligenten Verhaltens in einer Maschine nachbilden, nennt man das künstliche Intelligenz (KI).

---
## Einige Begriffe

Auch wenn die Begriffe verwechselt werden können, ist maschinelles Lernen (ML) ein wichtiger Teilbereich der künstlichen Intelligenz. **Beim ML werden spezialisierte Algorithmen eingesetzt, um aus wahrgenommenen Daten aussagekräftige Informationen zu gewinnen und verborgene Muster aufzudecken, die den Prozess rationaler Entscheidungsfindung unterstützen.**.

---
## KI, ML und Deep Learning

![KI, ML, Deep Learning und Data Science](../../../../translated_images/de/ai-ml-ds.537ea441b124ebf6.webp)

> Ein Diagramm, das die Beziehungen zwischen KI, ML, Deep Learning und Data Science zeigt. Infografik von [Jen Looper](https://twitter.com/jenlooper) inspiriert von [dieser Grafik](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Konzepte, die behandelt werden

In diesem Lehrplan behandeln wir nur die grundlegenden Konzepte des maschinellen Lernens, die Einsteiger kennen sollten. Wir beschäftigen uns mit dem sogenannten „klassischen maschinellen Lernen“, vor allem mithilfe von Scikit-learn, einer hervorragenden Bibliothek, die viele Lernende nutzen, um sich die Grundlagen anzueignen. Um weiter gefasste Konzepte der künstlichen Intelligenz oder des Deep Learning zu verstehen, sind fundierte Grundkenntnisse im maschinellen Lernen unverzichtbar. Deshalb möchten wir sie dir hier vermitteln.

---
## In diesem Kurs lernst du:

- Grundkonzepte des maschinellen Lernens
- die Geschichte von ML
- ML und Fairness
- ML-Verfahren für Regression
- ML-Verfahren für Klassifikation
- ML-Verfahren für Clustering
- ML-Verfahren für die Verarbeitung natürlicher Sprache
- ML-Verfahren für Zeitreihenprognosen
- bestärkendes Lernen
- Anwendungen von ML in der Praxis

---
## Was wir nicht behandeln

- Deep Learning
- neuronale Netze
- KI

Damit das Lernen leichter fällt, verzichten wir auf die komplexen Themen neuronale Netze, „Deep Learning“ – den Aufbau mehrschichtiger Modelle mithilfe neuronaler Netze – und KI. Diese behandeln wir in einem anderen Lehrplan. Außerdem werden wir demnächst einen Lehrplan zu Data Science anbieten, der sich auf diesen Aspekt des größeren Fachgebiets konzentriert.

---
## Warum maschinelles Lernen studieren?

Aus Systemsicht bezeichnet maschinelles Lernen die Entwicklung automatisierter Systeme, die aus Daten verborgene Muster erkennen und so intelligente Entscheidungen unterstützen können.

Diese Motivation ist lose davon inspiriert, wie das menschliche Gehirn anhand der Daten, die es aus der Außenwelt wahrnimmt, bestimmte Dinge lernt.

✅ Überlege kurz, warum ein Unternehmen maschinelle Lernverfahren einsetzen möchte, anstatt eine regelbasierte Engine mit fest programmierten Regeln zu entwickeln.

---
## Warum die Datenqualität wichtig ist

Hochwertige Daten verbessern die Leistung von Modellen. Schlechte oder verrauschte Daten können zu ungenauen Vorhersagen führen – selbst bei Verwendung fortschrittlicher Algorithmen für maschinelles Lernen.

---
## Anwendungen des maschinellen Lernens

Anwendungen des maschinellen Lernens finden sich heute fast überall und sind so allgegenwärtig wie die Daten, die in unseren Gesellschaften durch Smartphones, vernetzte Geräte und andere Systeme entstehen. Angesichts des enormen Potenzials hochmoderner Algorithmen für maschinelles Lernen untersuchen Forschende, wie sich damit multidimensionale und interdisziplinäre Probleme der realen Welt lösen lassen – mit äußerst positiven Ergebnissen.

---
## Beispiele für den Einsatz von ML

**Maschinelles Lernen lässt sich vielfältig einsetzen**:

- Um anhand der Krankengeschichte oder Befunde einer Patientin oder eines Patienten die Wahrscheinlichkeit einer Erkrankung vorherzusagen.
- Um Wetterdaten zu nutzen und Wetterereignisse vorherzusagen.
- Um die Stimmung eines Textes zu erkennen.
- Um Falschmeldungen zu erkennen und so die Verbreitung von Propaganda einzudämmen.

Finanzwesen, Wirtschaft, Geowissenschaften, Weltraumforschung, Biomedizintechnik, Kognitionswissenschaften und sogar die Geisteswissenschaften nutzen maschinelles Lernen, um die anspruchsvollen und datenintensiven Probleme ihrer Fachgebiete zu lösen.

---
## Fazit

Maschinelles Lernen automatisiert die Suche nach Mustern, indem es aussagekräftige Erkenntnisse aus realen oder generierten Daten gewinnt. Es hat sich unter anderem in Anwendungen aus Wirtschaft, Gesundheitswesen und Finanzwesen als äußerst wertvoll erwiesen.

In naher Zukunft werden die Grundlagen des maschinellen Lernens aufgrund seiner weiten Verbreitung für Menschen aus allen Fachgebieten unverzichtbar sein.

---
# 🚀 Herausforderung

Skizziere auf Papier oder in einer Online-App wie [Excalidraw](https://excalidraw.com/), wie du die Unterschiede zwischen KI, ML, Deep Learning und Data Science verstehst. Ergänze einige Beispiele für Probleme, die sich mit den jeweiligen Verfahren gut lösen lassen.

# [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Wiederholung und Selbststudium

Wenn du mehr darüber erfahren möchtest, wie du mit ML-Algorithmen in der Cloud arbeiten kannst, folge diesem [Lernpfad](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Absolviere einen [Lernpfad](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) zu den Grundlagen von ML.

---
# Aufgabe

[Erste Schritte machen](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->