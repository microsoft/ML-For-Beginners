# Einführung in das bestärkende Lernen

Bestärkendes Lernen (Reinforcement Learning, RL) gilt neben überwachtem und unüberwachtem Lernen als eines der grundlegenden Paradigmen des maschinellen Lernens. Beim bestärkenden Lernen dreht sich alles um Entscheidungen: die richtigen Entscheidungen zu treffen oder zumindest aus ihnen zu lernen.

Stell dir vor, du hast eine simulierte Umgebung wie etwa den Aktienmarkt. Was passiert, wenn du eine bestimmte Regelung einführst? Hat sie positive oder negative Auswirkungen? Wenn etwas Negatives passiert, musst du diese _negative Verstärkung_, daraus lernen und den Kurs ändern. Wenn das Ergebnis positiv ist, musst du darauf aufbauen: _positive Verstärkung_.

![Peter und der Wolf](../../../translated_images/de/peter.779730f9ba3a8a8d.webp)

> Peter und seine Freunde müssen dem hungrigen Wolf entkommen! Bild von [Jen Looper](https://twitter.com/jenlooper)

## Regionales Thema: Peter und der Wolf (Russland)

[Peter und der Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) ist ein musikalisches Märchen, das von dem russischen Komponisten [Sergei Prokofjew](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Es erzählt die Geschichte des jungen Pioniers Peter, der mutig sein Haus verlässt und auf eine Waldlichtung geht, um den Wolf zu jagen. In diesem Abschnitt trainieren wir Algorithmen des maschinellen Lernens, die Peter dabei helfen:

- **Erkunden** der Umgebung und Erstellen einer optimalen Navigationskarte
- **Lernen** wie man ein Skateboard benutzt und darauf das Gleichgewicht hält, um sich schneller fortzubewegen.

[![Peter und der Wolf](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klicke auf das Bild oben, um „Peter und der Wolf“ von Prokofjew anzuhören

## Bestärkendes Lernen

In den vorherigen Abschnitten hast du zwei Beispiele für Probleme des maschinellen Lernens kennengelernt:

- **Überwachtes Lernen**, bei dem uns Datensätze Beispielösungen für das Problem liefern, das wir lösen möchten. [Klassifikation](../4-Classification/README.md) und [Regression](../2-Regression/README.md) sind Aufgaben des überwachten Lernens.
- **Unüberwachtes Lernen**, bei dem uns keine gelabelten Trainingsdaten vorliegen. Das wichtigste Beispiel für unüberwachtes Lernen ist [Clustering](../5-Clustering/README.md).

In diesem Abschnitt stellen wir dir eine neue Art von Lernproblem vor, für die keine gelabelten Trainingsdaten erforderlich sind. Es gibt verschiedene Arten solcher Probleme:

- **[Teilüberwachtes Lernen](https://wikipedia.org/wiki/Semi-supervised_learning)**, bei dem uns viele ungelabelte Daten zur Verfügung stehen, mit denen das Modell vortrainiert werden kann.
- **[Bestärkendes Lernen](https://wikipedia.org/wiki/Reinforcement_learning)**, bei dem ein Agent lernt, sich durch Experimente in einer simulierten Umgebung zu verhalten.

### Beispiel – Computerspiel

Angenommen, du möchtest einem Computer beibringen, ein Spiel wie Schach oder [Super Mario](https://wikipedia.org/wiki/Super_Mario). spielen zu können. Damit der Computer ein Spiel spielen kann, muss er vorhersagen, welchen Zug er in jedem Spielzustand machen soll. Das mag wie ein Klassifikationsproblem erscheinen, ist es aber nicht – denn uns liegt kein Datensatz mit Zuständen und den zugehörigen Aktionen vor. Zwar verfügen wir möglicherweise über Daten wie bereits gespielte Schachpartien oder Aufzeichnungen von Spielern, die Super Mario spielen, aber diese Daten decken wahrscheinlich nicht genügend viele mögliche Zustände ab.

Anstatt nach bereits vorhandenen Spieldaten zu suchen, **bestärkendes Lernen** ((RL)) basiert auf der Idee, *den Computer spielen zu lassen,* und das Ergebnis zu beobachten. Für die Anwendung des bestärkenden Lernens benötigen wir also zwei Dinge:

- **Eine Umgebung** und **einen Simulator,** mit denen wir ein Spiel viele Male spielen können. Dieser Simulator würde alle Spielregeln sowie alle möglichen Zustände und Aktionen festlegen.

- **Eine Belohnungsfunktion,**, die uns mitteilt, wie gut wir uns bei jedem Zug oder in jeder Partie geschlagen haben.

Der Hauptunterschied zwischen anderen Arten des maschinellen Lernens und RL besteht darin, dass wir bei RL normalerweise erst nach dem Ende des Spiels wissen, ob wir gewonnen oder verloren haben. Daher können wir nicht sagen, ob ein einzelner Zug gut ist oder nicht – wir erhalten erst am Ende des Spiels eine Belohnung. Unser Ziel ist es, Algorithmen zu entwickeln, mit denen wir ein Modell unter unsicheren Bedingungen trainieren können. Wir werden einen RL-Algorithmus namens **Q-Learning**.

## Lektionen

1. [Einführung in das bestärkende Lernen und Q-Learning](1-QLearning/README.md)
2. [Eine Simulationsumgebung mit Gymnasium verwenden](2-Gym/README.md)

## Mitwirkende

„Einführung in das bestärkende Lernen“ wurde mit ♥️ verfasst von [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->