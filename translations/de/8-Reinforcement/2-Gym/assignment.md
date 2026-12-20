# Mountain Car trainieren

[Gymnasium](https://gymnasium.farama.org/) wurde so konzipiert, dass alle Umgebungen dieselbe API bereitstellen – d. h. dieselben Methoden `reset`, `step` und `render`, sowie dieselben Abstraktionen für **Aktionsraum** und **Beobachtungsraum**. Insbesondere `reset()` liefert `(observation, info)`, `step(action)` liefert `(observation, reward, terminated, truncated, info)`, und das Rendering wird über `render_mode` beim Aufruf von `gym.make(...)`. Dadurch sollten sich dieselben Reinforcement-Learning-Algorithmen mit minimalen Codeänderungen an verschiedene Umgebungen anpassen lassen.

## Eine Mountain-Car-Umgebung

[Mountain-Car-Umgebung](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) enthält ein Auto, das in einem Tal feststeckt:

<img src="../../../../translated_images/de/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Das Ziel ist es, aus dem Tal herauszukommen und die Flagge zu erreichen, indem man bei jedem Schritt eine der folgenden Aktionen ausführt:

| Wert | Bedeutung |
|---|---|
| 0 | Nach links beschleunigen |
| 1 | Nicht beschleunigen |
| 2 | Nach rechts beschleunigen |

Der entscheidende Kniff bei diesem Problem ist jedoch, dass der Motor des Autos nicht stark genug ist, um den Berg in einem einzigen Anlauf zu erklimmen. Daher besteht die einzige Möglichkeit zum Erfolg darin, hin und her zu fahren, um Schwung aufzubauen.

Der Beobachtungsraum besteht aus nur zwei Werten:

| Nr. | Beobachtung  | Minimum | Maximum |
|-----|--------------|-----|-----|
|  0  | Position des Autos | -1.2| 0.6 |
|  1  | Geschwindigkeit des Autos | -0.07 | 0.07 |

Das Belohnungssystem für das Mountain Car ist ziemlich knifflig:

 * Der Agent erhält bei jedem Zeitschritt eine Belohnung von `-1` bis die Episode endet. Dadurch wird er dazu angehalten, die Flagge mit möglichst wenigen Schritten zu erreichen (der registrierte Belohnungsschwellenwert beträgt `-110`).

Die Episode endet, wenn das Auto die Flagge an der Position `>= 0.5` (`terminated=True`)erreicht oder das Zeitlimit von 200 Schritten abläuft (`truncated=True`).
## Anleitung

Passe unseren Reinforcement-Learning-Algorithmus an, um das Mountain-Car-Problem zu lösen. Beginne mit dem vorhandenen [notebook.ipynb](notebook.ipynb) Code, ersetze die Umgebung, ändere die Zustandsdiskretisierungsfunktionen und versuche, den vorhandenen Algorithmus mit möglichst wenigen Codeänderungen zu trainieren. Optimiere das Ergebnis durch Anpassung der Hyperparameter.

> **Hinweis**: Möglicherweise müssen die Hyperparameter angepasst werden, damit der Algorithmus konvergiert. 
## Bewertungskriterien

| Kriterien | Hervorragend | Ausreichend | Verbesserungsbedarf |
| -------- | --------- | -------- | ----------------- |
|          | Der Q-Learning-Algorithmus wurde erfolgreich mit minimalen Codeänderungen aus dem CartPole-Beispiel angepasst und kann das Problem lösen, die Flagge in weniger als 200 Schritten zu erreichen. | Ein neuer Q-Learning-Algorithmus wurde aus dem Internet übernommen, ist jedoch gut dokumentiert; oder ein vorhandener Algorithmus wurde angepasst, erzielt aber nicht die gewünschten Ergebnisse | Der Student konnte keinen Algorithmus erfolgreich übernehmen, hat aber erhebliche Fortschritte bei der Lösung gemacht (Zustandsdiskretisierung, Q-Table-Datenstruktur usw. implementiert) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->