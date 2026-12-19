# Eine realistischere Welt

In unserer Situation konnte Peter sich fast ohne Ermüdung oder Hunger fortbewegen. In einer realistischeren Welt müssen wir uns von Zeit zu Zeit hinsetzen und ausruhen und uns außerdem ernähren. Gestalten wir unsere Welt realistischer, indem wir die folgenden Regeln implementieren:

1. Wenn Peter sich von einem Ort zum anderen bewegt, verliert er **Energie** und bekommt etwas **Erschöpfung**.
2. Peter kann mehr Energie gewinnen, indem er Äpfel isst.
3. Peter kann seine Erschöpfung loswerden, indem er sich unter dem Baum oder auf dem Gras ausruht (d. h. indem er auf ein begehbares Feld mit einem Baum oder Gras – ein grünes Feld – geht)
4. Peter muss den Wolf finden und töten
5. Um den Wolf zu töten, muss Peter über bestimmte Energie- und Erschöpfungswerte verfügen, andernfalls verliert er den Kampf.
## Anleitung

Verwende das ursprüngliche [notebook.ipynb](notebook.ipynb) Notebook als Ausgangspunkt für deine Lösung.

Passe die obige Belohnungsfunktion entsprechend den Spielregeln an, führe den Reinforcement-Learning-Algorithmus aus, um die beste Strategie zum Gewinnen des Spiels zu erlernen, und vergleiche die Ergebnisse des zufälligen Umherlaufens mit denen deines Algorithmus hinsichtlich der Anzahl gewonnener und verlorener Spiele.

> **Hinweis**: In deiner neuen Welt ist der Zustand komplexer und umfasst neben der Position des Menschen auch die Erschöpfungs- und Energiewerte. Du kannst den Zustand als Tupel darstellen (Board,energy,fatigue)oder eine Klasse für den Zustand definieren (du kannst sie auch davon ableiten `Board`)oder sogar die ursprüngliche `Board` Klasse in [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Behalte in deiner Lösung bitte den Code bei, der für die Strategie des zufälligen Umherlaufens zuständig ist, und vergleiche am Ende die Ergebnisse deines Algorithmus mit dem zufälligen Umherlaufen.

> **Hinweis**: Möglicherweise musst du die Hyperparameter anpassen, damit es funktioniert, insbesondere die Anzahl der Epochen. Da der Erfolg des Spiels (Kampf gegen den Wolf) ein seltenes Ereignis ist, musst du mit einer deutlich längeren Trainingszeit rechnen.
## Bewertungskriterien

| Kriterien | Hervorragend                                                                                                                                                                                             | Angemessen                                                                                                                                                                                | Verbesserungsbedarf                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Ein Notebook mit der Definition neuer Weltregeln, dem Q-Learning-Algorithmus und einigen textlichen Erläuterungen wird vorgelegt. Q-Learning kann die Ergebnisse im Vergleich zum zufälligen Umherlaufen deutlich verbessern. | Ein Notebook wird vorgelegt, Q-Learning wird implementiert und verbessert die Ergebnisse im Vergleich zum zufälligen Umherlaufen, jedoch nicht deutlich; oder das Notebook ist schlecht dokumentiert und der Code ist nicht gut strukturiert. | Es wird versucht, die Regeln der Welt neu zu definieren, aber der Q-Learning-Algorithmus funktioniert nicht oder die Belohnungsfunktion ist nicht vollständig definiert. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->