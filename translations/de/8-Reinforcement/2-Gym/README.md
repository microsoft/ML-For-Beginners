# CartPole-Skating

Das Problem, mit dem wir uns in der vorherigen Lektion beschäftigt haben, mag wie ein Spielzeugproblem wirken, das im wirklichen Leben kaum anwendbar ist. Das ist jedoch nicht der Fall, denn viele reale Probleme weisen ebenfalls dieses Szenario auf – darunter Schach oder Go. Sie sind ähnlich, weil wir ebenfalls ein Spielfeld mit vorgegebenen Regeln und einem **diskreten Zustand**.

## [Quiz vor der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Einführung

In dieser Lektion wenden wir dieselben Prinzipien des Q-Learning auf ein Problem mit **kontinuierlichem Zustand**, an, d. h. auf einen Zustand, der durch eine oder mehrere reelle Zahlen gegeben ist. Wir beschäftigen uns mit folgendem Problem:

> **Problem**: Wenn Peter dem Wolf entkommen will, muss er sich schneller bewegen können. Wir werden sehen, wie Peter mithilfe von Q-Learning Schlittschuhlaufen lernen kann, insbesondere das Gleichgewicht zu halten.

![Die große Flucht!](../../../../translated_images/de/escape.18862db9930337e3.webp)

> Peter und seine Freunde werden kreativ, um dem Wolf zu entkommen! Bild von [Jen Looper](https://twitter.com/jenlooper)

Wir verwenden eine vereinfachte Variante des Balancierens, bekannt als **CartPole** Problem. In der CartPole-Welt gibt es einen horizontalen Schlitten, der sich nach links oder rechts bewegen kann. Ziel ist es, einen senkrechten Stab auf dem Schlitten im Gleichgewicht zu halten.

<img alt="a cartpole" src="../../../../translated_images/de/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Voraussetzungen

In dieser Lektion verwenden wir **Gymnasium** (den gepflegten Nachfolger des früheren OpenAI Gym) zur Simulation verschiedener **Umgebungen**. Sie können den Code dieser Lektion lokal ausführen (z. B. in Visual Studio Code oder Jupyter Notebook), wobei das Erstellen einer Umgebung mit `render_mode="human"` öffnet die Simulation in einem neuen Fenster. Wenn Sie in einer Headless- oder Cloud-Umgebung ohne Bildschirm arbeiten, lassen Sie `render_mode` während des Trainings weg oder verwenden Sie `render_mode="rgb_array"` um Frames als Bilder aufzunehmen.

## Gymnasium

In der vorherigen Lektion wurden die Spielregeln und der Zustand durch die `Board` Klasse festgelegt, die wir selbst definiert haben. Hier verwenden wir eine spezielle **Simulationsumgebung**, die die Physik hinter dem balancierenden Stab simuliert. Eine der beliebtesten Simulationsbibliotheken zum Trainieren von Reinforcement-Learning-Algorithmen ist [Gymnasium](https://gymnasium.farama.org/), das von der [Farama Foundation](https://farama.org/)gepflegt wird. Mit Gymnasium können wir verschiedene **Umgebungen**, von klassischen Steuerungsproblemen wie CartPole bis hin zu Atari-Spielen erstellen.

> **Hinweis**: Weitere klassische Steuerungsumgebungen finden Sie in der [Gymnasium-Dokumentation](https://gymnasium.farama.org/environments/classic_control/).

Installieren wir zunächst Gymnasium (einschließlich des `classic-control` Zusatzpakets für das Rendern von CartPole) und importieren wir die benötigten Bibliotheken (Codeblock 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Übung – CartPole-Umgebung initialisieren

Für die Arbeit mit einem CartPole-Balancierungsproblem müssen wir die entsprechende Umgebung initialisieren. Jede Umgebung ist mit einem/einer verbunden:

- **Beobachtungsraum** der die Struktur der Informationen definiert, die wir von der Umgebung erhalten. Beim CartPole-Problem erhalten wir die Position des Stabs, seine Geschwindigkeit und einige weitere Werte.

- **Aktionsraum** der die möglichen Aktionen definiert. In unserem Fall ist der Aktionsraum diskret und besteht aus zwei Aktionen – **links** und **rechts**. (Codeblock 2)

1. Um die Umgebung mit einem lokalen Anzeigefenster zu initialisieren, übergeben Sie `render_mode="human"` an `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Um zu sehen, wie die Umgebung funktioniert, führen wir eine kurze Simulation mit 100 Schritten aus. Bei jedem Schritt geben wir eine der auszuführenden Aktionen vor – in dieser Simulation wählen wir einfach zufällig eine Aktion aus `action_space`. 

1. Führen Sie den folgenden Code aus und sehen Sie, was dabei herauskommt. Da die Umgebung mit `render_mode="human"`erstellt wurde, rendert Gymnasium jeden Schritt automatisch – Sie müssen `env.render()` nicht manuell aufrufen. Setzen Sie die Umgebung zurück, sobald eine Episode endet (`terminated or truncated`).

    ✅ Beachten Sie, dass es vorzuziehen ist, diesen Code in einer lokalen Python-Installation auszuführen! (Codeblock 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Sie sollten etwas sehen, das diesem Bild ähnelt:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Während der Simulation müssen wir Beobachtungen abrufen, um zu entscheiden, wie wir handeln. In Gymnasium `reset()` gibt zurück `(observation, info)`und `step()` gibt fünf Werte zurück: aktuelle Beobachtungen, eine Belohnung, ein `terminated` Flag (dafür, dass der Stab umgefallen ist oder der Wagen den Begrenzungsbereich verlassen hat), ein `truncated` Flag (dafür, dass die Episode das maximale Schrittlimit erreicht hat)sowie ein `info` Wörterbuch. Eine Episode endet, wenn entweder `terminated` oder `truncated` wahr ist `True`: (Codeblock 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    In der Notebook-Ausgabe sollte etwas Ähnliches erscheinen:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Der Beobachtungsvektor, der bei jedem Simulationsschritt zurückgegeben wird, enthält folgende Werte:
    - Position des Wagens
    - Geschwindigkeit des Wagens
    - Winkel des Stabs
    - Drehgeschwindigkeit des Stabs

1. Ermitteln Sie den Minimal- und Maximalwert dieser Zahlen: (Codeblock 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Vielleicht fällt Ihnen auch auf, dass der Belohnungswert bei jedem Simulationsschritt immer 1 beträgt. Das liegt daran, dass unser Ziel darin besteht, so lange wie möglich zu überleben, d. h. den Stab möglichst lange in einer annähernd senkrechten Position zu halten.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Zustandsdiskretisierung

Beim Q-Learning müssen wir eine Q-Tabelle erstellen, die festlegt, was in jedem Zustand zu tun ist. Dazu muss der Zustand **diskret sein**, genauer gesagt, sollte er eine endliche Anzahl diskreter Werte enthalten. Daher müssen wir unsere Beobachtungen irgendwie **diskretisieren** und sie einer endlichen Menge von Zuständen zuordnen.

Es gibt mehrere Möglichkeiten:

- **In Intervalle unterteilen**. Wenn wir das Intervall eines bestimmten Werts kennen, können wir dieses Intervall in eine Anzahl von **Bins**, unterteilen und den Wert dann durch die Nummer des Intervalls ersetzen, zu dem er gehört. Dies lässt sich mit der numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) Methode erreichen. In diesem Fall kennen wir die Zustandsgröße genau, da sie von der Anzahl der Bins abhängt, die wir für die Diskretisierung auswählen.
  
✅ Wir können lineare Interpolation verwenden, um Werte auf ein endliches Intervall abzubilden, (zum Beispiel von -20 bis 20), und Zahlen anschließend durch Runden in Ganzzahlen umwandeln. Dadurch haben wir etwas weniger Kontrolle über die Größe des Zustands, insbesondere wenn wir die genauen Wertebereiche der Eingabewerte nicht kennen. In unserem Fall haben beispielsweise 2 von 4 Werten keine obere/oder untere Grenze, was zu einer unendlichen Anzahl von Zuständen führen kann.

In unserem Beispiel verwenden wir den zweiten Ansatz. Wie Sie später sehen werden, liegen diese Werte trotz nicht definierter oberer/und unterer Grenzen selten außerhalb bestimmter endlicher Intervalle; Zustände mit Extremwerten sind daher sehr selten.

1. Hier ist die Funktion, die die Beobachtung unseres Modells entgegennimmt und ein Tupel aus 4 ganzzahligen Werten erzeugt: (Codeblock 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Sehen wir uns auch eine weitere Diskretisierungsmethode mit Bins an: (Codeblock 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Führen wir nun eine kurze Simulation aus und beobachten wir diese diskreten Umgebungswerte. Probieren Sie gerne sowohl `discretize` als auch `discretize_bins` aus und sehen Sie, ob es einen Unterschied gibt.

    ✅ discretize_bins gibt die Bin-Nummer zurück, die bei 0 beginnt. Daher gibt sie für Eingabewerte um 0 eine Zahl aus der Mitte des Intervalls zurück (10). Bei discretize haben wir uns nicht um den Wertebereich der Ausgabe gekümmert und negative Werte zugelassen, sodass die Zustandswerte nicht verschoben werden und 0 weiterhin 0 entspricht. (Codeblock 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Da wir `render_mode`weglassen, läuft diese Simulation ohne Fensteröffnung im Hintergrund, was deutlich schneller ist. Übergeben Sie `render_mode="human"` an `gym.make` , wenn Sie die Ausführung beobachten möchten. Diesen Headless-Modus verwenden wir während unserer Q-Learning-Trainingsschleife.

## Struktur der Q-Tabelle

In unserer vorherigen Lektion war der Zustand ein einfaches Zahlenpaar von 0 bis 8. Daher war es praktisch, die Q-Tabelle als NumPy-Tensor mit der Form 8x8x2 darzustellen. Wenn wir die Diskretisierung mit Bins verwenden, ist auch die Größe unseres Zustandsvektors bekannt. Wir können daher denselben Ansatz verwenden und den Zustand als Array der Form 20x20x10x10x2 darstellen (wobei 2 die Dimension des Aktionsraums ist und die ersten Dimensionen der Anzahl der Bins entsprechen, die wir für jeden Parameter im Beobachtungsraum ausgewählt haben).

Manchmal sind die genauen Dimensionen des Beobachtungsraums jedoch nicht bekannt. Im Fall der `discretize` Funktion können wir nie sicher sein, dass unser Zustand innerhalb bestimmter Grenzen bleibt, da einige der ursprünglichen Werte nicht begrenzt sind. Daher verwenden wir einen etwas anderen Ansatz und stellen die Q-Tabelle als Wörterbuch dar. 

1. Verwenden Sie das Paar *(Zustand, Aktion)* als Schlüssel des Wörterbuchs; der Wert entspricht dem Eintrag in der Q-Tabelle. (Codeblock 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Hier definieren wir auch eine Funktion `qvalues()`, die für einen gegebenen Zustand eine Liste der Q-Tabellenwerte für alle möglichen Aktionen zurückgibt. Falls der Eintrag nicht in der Q-Tabelle vorhanden ist, geben wir standardmäßig 0 zurück.

## Beginnen wir mit dem Q-Learning

Jetzt sind wir bereit, Peter das Balancieren beizubringen!

1. Zunächst legen wir einige Hyperparameter fest: (Codeblock 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Hier `alpha` ist die **Lernrate** , die festlegt, in welchem Umfang wir die aktuellen Werte der Q-Tabelle bei jedem Schritt anpassen sollten. In der vorherigen Lektion haben wir mit 1 begonnen und dann `alpha` während des Trainings auf niedrigere Werte verringert. In diesem Beispiel halten wir sie der Einfachheit halber konstant; Sie können später mit verschiedenen `alpha` Werten experimentieren.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Den Algorithmus verbessern

Außerdem können wir unseren Algorithmus aus der vorherigen Lektion auf zwei Arten verbessern:

- **Die durchschnittliche kumulative Belohnung berechnen**, über mehrere Simulationen hinweg. Wir geben den Fortschritt alle 5000 Episoden aus und berechnen die durchschnittliche kumulative Belohnung über jedes Fenster von 5000 Episoden. In der Gymnasium-Umgebung `CartPole-v1`können Episoden bis zu 500 Schritte dauern, und der registrierte Belohnungsschwellenwert beträgt **475**.
  
- **Das maximale durchschnittliche kumulative Ergebnis berechnen**, `Qmax`und eine Kopie der Q-Tabelle speichern, die diesem Ergebnis entspricht (`Qbest`). Beim Training werden Sie feststellen, dass das durchschnittliche kumulative Ergebnis manchmal zu sinken beginnt. Wir möchten die Q-Tabellenwerte beibehalten, die dem besten während des Trainings beobachteten Modell entsprechen.

1. Alle kumulativen Belohnungen jeder Simulation im `rewards` Vektor zur späteren Darstellung erfassen. (Codeblock 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Was Ihnen an diesen Ergebnissen auffallen könnte:

- **Trainingsdurchschnittswerte mit dem Schwellenwert vergleichen**. Während des Trainings führen wir weiterhin zufällige Explorationen durch (`1 - epsilon` der Zeit) und mitteln über 5000 Episoden. Daher können die Trainingsdurchschnittswerte niedriger sein als bei einer gierigen Auswertung der erlernten Policy. Um zu prüfen, ob die Policy den Belohnungsschwellenwert von `CartPole-v1`Gymnasium **475** (von maximal 500 Schritten)erreicht, werten Sie `Qbest` über 100 unabhängige Episoden ohne Exploration aus.
  
- **Die Belohnung beginnt zu sinken**. Manchmal beginnt die Belohnung zu sinken. Das bedeutet, dass wir bereits erlernte Werte in der Q-Tabelle durch Werte ersetzen können, die die Situation verschlechtern.

Diese Beobachtung wird deutlicher, wenn wir den Trainingsfortschritt grafisch darstellen.

## Trainingsfortschritt grafisch darstellen

Während des Trainings haben wir den kumulativen Belohnungswert für jede Iteration im `rewards` Vektor erfasst. So sieht es aus, wenn wir ihn gegen die Iterationsnummer auftragen:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![Rohfortschritt](../../../../translated_images/de/train_progress_raw.2adfdf2daea09c59.webp)

Aus diesem Diagramm lässt sich nichts ablesen, denn aufgrund der stochastischen Natur des Trainingsprozesses variiert die Dauer der Trainingseinheiten stark. Um dieses Diagramm besser interpretieren zu können, können wir den **gleitenden Durchschnitt** über eine Reihe von Experimenten berechnen, sagen wir 100. Das lässt sich bequem mithilfe eines `np.convolve`: (Codeblocks 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![Trainingsfortschritt](../../../../translated_images/de/train_progress_runav.c71694a8fa9ab359.webp)

## Hyperparameter anpassen

Um das Lernen stabiler zu machen, ist es sinnvoll, einige unserer Hyperparameter während des Trainings anzupassen. Insbesondere:

- **Für die Lernrate**, `alpha`, können wir mit Werten nahe 1 beginnen und den Parameter dann schrittweise verringern. Mit der Zeit erhalten wir gute Wahrscheinlichkeitswerte in der Q-Tabelle. Daher sollten wir diese nur leicht anpassen und nicht vollständig durch neue Werte überschreiben.

- **Epsilon erhöhen**. Wir möchten möglicherweise den Wert von `epsilon` langsam erhöhen, um weniger zu erkunden und mehr auszunutzen. Wahrscheinlich ist es sinnvoll, mit einem niedrigeren Wert für `epsilon`zu beginnen und ihn auf fast 1 zu erhöhen.

> **Aufgabe 1**: Experimentiere mit den Hyperparameterwerten und prüfe, ob du eine höhere kumulative Belohnung erzielen kannst. Wie nahe kommst du an den `CartPole-v1` Belohnungsschwellenwert von 475 (max. 500)?

> **Aufgabe 2**: Werte deine trainierte Policy aus (`Qbest`) über 100 unabhängige Episoden hinweg (bei ausgeschalteter Exploration) und prüfe, ob die durchschnittliche Belohnung den `CartPole-v1` Schwellenwert von 475 erreicht!

## Das Ergebnis in Aktion sehen

Es wäre interessant, zu sehen, wie sich das trainierte Modell tatsächlich verhält. Führen wir die Simulation aus und verwenden dieselbe Strategie zur Aktionsauswahl wie während des Trainings, indem wir gemäß der Wahrscheinlichkeitsverteilung in der Q-Tabelle Stichproben ziehen: (Codeblock 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Du solltest etwa Folgendes sehen:

![ein ausbalanciertes CartPole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Herausforderung

> **Aufgabe 3**: Hier haben wir die endgültige Kopie der Q-Tabelle verwendet, die möglicherweise nicht die beste ist. Denk daran, dass wir die leistungsstärkste Q-Tabelle in der `Qbest` Variablen!! Probiere dasselbe Beispiel mit der leistungsstärksten Q-Tabelle aus, indem du `Qbest` in `Q` kopierst und prüfst, ob du einen Unterschied bemerkst.

> **Aufgabe 4**: Hier haben wir nicht bei jedem Schritt die beste Aktion ausgewählt, sondern stattdessen gemäß der entsprechenden Wahrscheinlichkeitsverteilung eine Stichprobe gezogen. Wäre es sinnvoller, immer die beste Aktion mit dem höchsten Q-Tabellenwert auszuwählen? Das lässt sich mithilfe der `np.argmax` Funktion ermitteln, mit der du die Aktionsnummer zum höchsten Q-Tabellenwert findest. Implementiere diese Strategie und prüfe, ob sie das Balancieren verbessert.

## [Quiz nach der Lektion](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Aufgabe
[Ein Mountain Car trainieren](assignment.md)

## Fazit

Wir haben nun gelernt, wie man Agenten trainiert, damit sie gute Ergebnisse erzielen, indem man ihnen lediglich eine Belohnungsfunktion bereitstellt, die den gewünschten Spielzustand definiert, und ihnen die Möglichkeit gibt, den Suchraum intelligent zu erkunden. Wir haben den Q-Learning-Algorithmus erfolgreich auf diskrete und kontinuierliche Umgebungen mit diskreten Aktionen angewendet.

Es ist wichtig, auch Situationen zu untersuchen, in denen der Aktionsraum ebenfalls kontinuierlich und der Beobachtungsraum wesentlich komplexer ist, etwa bei einem Bild des Bildschirms eines Atari-Spiels. Für solche Probleme müssen wir oft leistungsfähigere Techniken des maschinellen Lernens wie neuronale Netze einsetzen, um gute Ergebnisse zu erzielen. Diese fortgeschritteneren Themen behandeln wir in unserem kommenden weiterführenden KI-Kurs.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->