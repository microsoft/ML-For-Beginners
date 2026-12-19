# Einführung in Reinforcement Learning und Q-Learning

![Zusammenfassung von Reinforcement Learning im maschinellen Lernen als Sketchnote](../../../../translated_images/de/ml-reinforcement.94024374d63348db.webp)
> Sketchnote von [Tomomi Imura](https://www.twitter.com/girlie_mac)

Beim Reinforcement Learning gibt es drei wichtige Konzepte: den Agenten, einige Zustände und eine Reihe von Aktionen pro Zustand. Führt der Agent in einem bestimmten Zustand eine Aktion aus, erhält er eine Belohnung. Stell dir wieder das Computerspiel Super Mario vor. Du bist Mario und befindest dich in einem Level neben einer Klippe. Über dir ist eine Münze. Dass du Mario bist, dich in einem Level befindest und an einer bestimmten Position stehst – das ist dein Zustand. Wenn du dich einen Schritt nach rechts bewegst (eine Aktion) stürzt du über die Klippe und erhältst dafür eine niedrige Punktzahl. Drückst du jedoch die Sprungtaste, kannst du einen Punkt erzielen und bleibst am Leben. Das ist ein positives Ergebnis und sollte mit einer positiven Punktzahl belohnt werden.

Mithilfe von Reinforcement Learning und einem Simulator (des Spiels)kannst du lernen, das Spiel so zu spielen, dass du die Belohnung maximierst – also am Leben bleibst und möglichst viele Punkte erzielst.

[![Einführung in Reinforcement Learning](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klicke auf das Bild oben, um Dmitry über Reinforcement Learning sprechen zu hören

## [Quiz vor der Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Voraussetzungen und Einrichtung

In dieser Lektion werden wir mit etwas Python-Code experimentieren. Du solltest den Jupyter-Notebook-Code aus dieser Lektion entweder auf deinem Computer oder in der Cloud ausführen können.

Du kannst [das Notebook zur Lektion](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) öffnen und die Lektion durcharbeiten.

> **Hinweis:** Wenn du diesen Code aus der Cloud öffnest, musst du außerdem die Datei [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) herunterladen, die im Notebook-Code verwendet wird. Lege sie im selben Verzeichnis wie das Notebook ab. Stelle sicher, dass `numpy`, `matplotlib`und `opencv-python` installiert sind (`pip install numpy matplotlib opencv-python`)da `rlboard.py` OpenCV verwendet (`cv2`) wird, um das Spielfeld darzustellen.

## Einführung

In dieser Lektion erkunden wir die Welt von **[Peter und der Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspiriert von einem musikalischen Märchen des russischen Komponisten [Sergei Prokofjew](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Wir verwenden **Reinforcement Learning** damit Peter seine Umgebung erkundet, leckere Äpfel sammelt und dem Wolf aus dem Weg geht.

**Reinforcement Learning** (RL) ist eine Lernmethode, mit der wir das optimale Verhalten eines **Agenten** in einer bestimmten **Umgebung** durch zahlreiche Experimente erlernen können. Ein Agent in dieser Umgebung sollte ein **Ziel**, haben, das durch eine **Belohnungsfunktion**.

## Die Umgebung

Der Einfachheit halber nehmen wir an, dass Peters Welt ein quadratisches Spielfeld der Größe `width` x `height`ist, etwa so:

![Peters Umgebung](../../../../translated_images/de/environment.40ba3cb66256c93f.webp)

Jedes Feld auf diesem Spielfeld kann Folgendes sein:

* **Boden**, auf dem Peter und andere Kreaturen laufen können.
* **Wasser**, auf dem man natürlich nicht laufen kann.
* ein **Baum** oder **Gras**, ein Ort, an dem man sich ausruhen kann.
* ein **Apfel**, der für etwas steht, das Peter gerne finden würde, um sich zu ernähren.
* ein **Wolf**, der gefährlich ist und dem man aus dem Weg gehen sollte.

Es gibt ein separates Python-Modul, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)das den Code für die Arbeit mit dieser Umgebung enthält. Da dieser Code für das Verständnis unserer Konzepte nicht wichtig ist, importieren wir das Modul und verwenden es, um das Beispiel-Spielfeld zu erstellen (Codeblock 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Dieser Code sollte ein Bild der Umgebung ausgeben, das dem obigen ähnelt.

## Aktionen und Richtlinie

In unserem Beispiel besteht Peters Ziel darin, einen Apfel zu finden und dabei dem Wolf und anderen Hindernissen auszuweichen. Dazu kann er im Grunde umherlaufen, bis er einen Apfel findet.

An jeder Position kann er daher eine der folgenden Aktionen auswählen: nach oben, unten, links oder rechts.

Wir definieren diese Aktionen als Wörterbuch und ordnen ihnen Paare der entsprechenden Koordinatenänderungen zu. Zum Beispiel entspricht eine Bewegung nach rechts (`R`) einem Paar `(1,0)`. (Codeblock 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Zusammengefasst sieht die Strategie und das Ziel dieses Szenarios folgendermaßen aus:

- **Die Strategie**, unseres Agenten (Peter) wird durch eine sogenannte **Richtlinie**. definiert. Eine Richtlinie ist eine Funktion, die für jeden gegebenen Zustand eine Aktion zurückgibt. In unserem Fall wird der Zustand des Problems durch das Spielfeld dargestellt, einschließlich der aktuellen Position des Spielers.

- **Das Ziel**, des Reinforcement Learning besteht darin, schließlich eine gute Richtlinie zu erlernen, mit der wir das Problem effizient lösen können. Als Ausgangspunkt betrachten wir jedoch die einfachste Richtlinie, den sogenannten **Zufallspfad**.

## Zufallspfad

Lösen wir unser Problem zunächst, indem wir eine Strategie mit zufälligen Schritten implementieren. Dabei wählen wir zufällig die nächste Aktion aus den erlaubten Aktionen aus, bis wir den Apfel erreichen (Codeblock 3).

1. Implementiere den Zufallspfad mit dem folgenden Code:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Der Aufruf von `walk` sollte die Länge des entsprechenden Pfads zurückgeben, die sich von einem Durchlauf zum nächsten unterscheiden kann. 

1. Führe das Pfad-Experiment mehrmals aus (zum Beispiel 100-mal)und gib die resultierenden Statistiken aus (Codeblock 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Beachte, dass ein Pfad im Durchschnitt etwa 30–40 Schritte lang ist. Das ist ziemlich viel, wenn man bedenkt, dass die durchschnittliche Entfernung zum nächsten Apfel etwa 5–6 Schritte beträgt.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Belohnungsfunktion

Damit unsere Richtlinie intelligenter wird, müssen wir verstehen, welche Züge „besser“ sind als andere. Dazu müssen wir unser Ziel definieren.

Das Ziel lässt sich mithilfe einer **Belohnungsfunktion**, definieren, die für jeden Zustand einen Punktwert zurückgibt. Je höher der Wert, desto besser ist die Belohnungsfunktion. (Codeblock 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Interessant an Belohnungsfunktionen ist, dass wir in den meisten Fällen *erst am Ende des Spiels eine nennenswerte Belohnung erhalten*. Das bedeutet, dass sich unser Algorithmus irgendwie „gute“ Schritte merken sollte, die am Ende zu einer positiven Belohnung führen, und ihre Bedeutung erhöhen muss. Ebenso sollten alle Züge, die zu schlechten Ergebnissen führen, entmutigt werden.

## Q-Learning

Ein Algorithmus, den wir hier besprechen, heißt **Q-Learning**. Bei diesem Algorithmus wird die Richtlinie durch eine Funktion (oder eine Datenstruktur) definiert, die **Q-Tabelle**. heißt. Sie speichert, wie „gut“ die einzelnen Aktionen in einem bestimmten Zustand sind.

Sie heißt Q-Tabelle, weil es oft praktisch ist, sie als Tabelle oder mehrdimensionales Array darzustellen. Da unser Spielfeld die Maße `width` x `height`hat, können wir die Q-Tabelle als NumPy-Array mit der Form `width` x `height` x `len(actions)`: (Codeblock 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Beachte, dass wir alle Werte der Q-Tabelle mit demselben Wert initialisieren, in unserem Fall mit 0,25. Das entspricht der Richtlinie „Zufallspfad“, da alle Züge in jedem Zustand gleich gut sind. Wir können die Q-Tabelle an die `plot` Funktion übergeben, um die Tabelle auf dem Spielfeld darzustellen: `m.plot(Q)`.

![Peters Umgebung](../../../../translated_images/de/env_init.04e8f26d2d60089e.webp)

In der Mitte jedes Feldes befindet sich ein „Pfeil“, der die bevorzugte Bewegungsrichtung anzeigt. Da alle Richtungen gleichwertig sind, wird ein Punkt dargestellt.

Nun müssen wir die Simulation ausführen, unsere Umgebung erkunden und eine bessere Verteilung der Q-Tabellenwerte erlernen. So können wir den Weg zum Apfel viel schneller finden.

## Das Wesen des Q-Learning: die Bellman-Gleichung

Sobald wir uns in Bewegung setzen, erhält jede Aktion eine entsprechende Belohnung. Theoretisch könnten wir also die nächste Aktion anhand der höchsten unmittelbaren Belohnung auswählen. In den meisten Zuständen bringt uns ein Zug jedoch nicht unserem Ziel näher, den Apfel zu erreichen, und deshalb können wir nicht sofort entscheiden, welche Richtung besser ist.

> Denke daran: Nicht das unmittelbare Ergebnis zählt, sondern das Endergebnis, das wir am Ende der Simulation erhalten.

Um diese verzögerte Belohnung zu berücksichtigen, müssen wir die Prinzipien der **[dynamischen Programmierung](https://en.wikipedia.org/wiki/Dynamic_programming)**, nutzen, mit denen wir unser Problem rekursiv betrachten können.

Angenommen, wir befinden uns jetzt im Zustand *s*, und möchten in den nächsten Zustand *s'*. übergehen. Dabei erhalten wir die unmittelbare Belohnung *r(s,a)*, die durch die Belohnungsfunktion definiert wird, zuzüglich einer zukünftigen Belohnung. Wenn unsere Q-Tabelle die „Attraktivität“ jeder Aktion korrekt widerspiegelt, wählen wir im Zustand *s'* die Aktion *a* mit dem maximalen Wert von *Q(s',a')*. Die bestmögliche zukünftige Belohnung, die wir im Zustand *s* erhalten können, ist somit definiert als `max`<sub>a'</sub>*Q(s',a')* (Dabei wird das Maximum über alle möglichen Aktionen *a'* im Zustand *s'*).

Daraus ergibt sich die **Bellman-Formel** zur Berechnung des Werts der Q-Tabelle im Zustand *s*, für die gegebene Aktion *a*:

<img src="../../../../translated_images/de/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Dabei ist γ der sogenannte **Diskontfaktor** der bestimmt, in welchem Maß die aktuelle Belohnung gegenüber der zukünftigen Belohnung bevorzugt werden sollte und umgekehrt.

## Lernalgorithmus

Ausgehend von der obigen Gleichung können wir nun Pseudocode für unseren Lernalgorithmus schreiben:

* Initialisiere die Q-Tabelle Q für alle Zustände und Aktionen mit gleichen Zahlen
* Setze die Lernrate α ← 1
* Wiederhole die Simulation viele Male
   1. Beginne an einer zufälligen Position
   1. Wiederhole
        1. Wähle eine Aktion *a* im Zustand *s*
        2. Führe die Aktion aus, indem du in einen neuen Zustand wechselst *s'*
        3. Wenn die Spielende-Bedingung eintritt oder die Gesamtbelohnung zu niedrig ist, beende die Simulation  
        4. Berechne die Belohnung *r* im neuen Zustand
        5. Aktualisiere die Q-Funktion gemäß der Bellman-Gleichung: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aktualisiere die Gesamtbelohnung und verringere α.

## Exploration vs. Exploitation

Im obigen Algorithmus haben wir nicht festgelegt, wie genau wir in Schritt 2.1 eine Aktion auswählen sollen. Wenn wir die Aktion zufällig auswählen, werden wir die Umgebung zufällig **erkunden** und sterben dabei wahrscheinlich oft. Außerdem erkunden wir möglicherweise Bereiche, in die wir normalerweise nicht gehen würden. Eine Alternative wäre, die bereits bekannten Werte der Q-Tabelle **auszunutzen** und so die beste Aktion auszuwählen (mit dem höheren Q-Tabellenwert) im Zustand *s*. Dadurch würden wir jedoch andere Zustände nicht erkunden und finden wahrscheinlich nicht die optimale Lösung.

Am besten ist es also, ein Gleichgewicht zwischen Exploration und Exploitation zu finden. Dazu können wir die Aktion im Zustand *s* mit Wahrscheinlichkeiten auswählen, die proportional zu den Werten in der Q-Tabelle sind. Zu Beginn, wenn alle Werte in der Q-Tabelle gleich sind, entspricht das einer zufälligen Auswahl. Wenn wir jedoch mehr über unsere Umgebung lernen, folgen wir eher der optimalen Route und ermöglichen dem Agenten zugleich, gelegentlich einen noch nicht erkundeten Weg auszuwählen.

## Python-Implementierung

Nun können wir den Lernalgorithmus implementieren. Zuvor benötigen wir noch eine Funktion, die beliebige Zahlen in der Q-Tabelle in einen Wahrscheinlichkeitsvektor für die entsprechenden Aktionen umwandelt.

1. Erstelle eine Funktion `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Wir addieren ein paar `eps` zum ursprünglichen Vektor, um im Anfangsfall eine Division durch 0 zu vermeiden, wenn alle Komponenten des Vektors identisch sind.

Führe den Lernalgorithmus in 5000 Experimenten aus, die auch als **Epochen**: (Codeblock 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Nach der Ausführung dieses Algorithmus sollte die Q-Tabelle mit Werten aktualisiert sein, die die Attraktivität der verschiedenen Aktionen in jedem Schritt festlegen. Wir können versuchen, die Q-Tabelle zu visualisieren, indem wir in jedem Feld einen Vektor einzeichnen, der in die gewünschte Bewegungsrichtung zeigt. Der Einfachheit halber zeichnen wir anstelle einer Pfeilspitze einen kleinen Kreis.

<img src="../../../../translated_images/de/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Überprüfung der Richtlinie

Da die Q-Tabelle die „Attraktivität“ jeder Aktion in jedem Zustand auflistet, lässt sich damit ganz einfach eine effiziente Navigation in unserer Welt festlegen. Im einfachsten Fall können wir die Aktion auswählen, die dem höchsten Wert in der Q-Tabelle entspricht: (Codeblock 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Wenn du den obigen Code mehrmals ausprobierst, bemerkst du vielleicht, dass er manchmal „hängen bleibt“ und du im Notebook auf die Schaltfläche STOP klicken musst, um ihn zu unterbrechen. Das geschieht, weil es Situationen geben kann, in denen zwei Zustände in Bezug auf den optimalen Q-Wert aufeinander „verweisen“. In diesem Fall bewegt sich der Agent unbegrenzt zwischen diesen Zuständen hin und her.

## 🚀Herausforderung

> **Aufgabe 1:** Ändere die `walk` Funktion, um die maximale Pfadlänge auf eine bestimmte Anzahl von Schritten zu begrenzen (zum Beispiel 100), und beobachte, wie der obige Code von Zeit zu Zeit diesen Wert zurückgibt.

> **Aufgabe 2:** Ändere die `walk` Funktion so, dass sie nicht zu Orten zurückkehrt, an denen sie bereits war. Dadurch wird verhindert, dass `walk` in einer Schleife läuft. Der Agent kann jedoch weiterhin an einem Ort „feststecken“, aus dem er nicht entkommen kann.

## Navigation

Eine bessere Navigationsstrategie wäre diejenige, die wir während des Trainings verwendet haben und die Ausnutzung und Erkundung miteinander kombiniert. Bei dieser Strategie wählen wir jede Aktion mit einer bestimmten Wahrscheinlichkeit aus, die proportional zu den Werten in der Q-Tabelle ist. Diese Strategie kann zwar weiterhin dazu führen, dass der Agent zu einer bereits erkundeten Position zurückkehrt, aber wie du am folgenden Code sehen kannst, ergibt sich dadurch ein sehr kurzer durchschnittlicher Weg zum gewünschten Ziel (denke daran, dass `print_statistics` die Simulation 100-mal ausführt): (Codeblock 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Nachdem du diesen Code ausgeführt hast, solltest du eine deutlich kürzere durchschnittliche Pfadlänge als zuvor erhalten, im Bereich von 3 bis 6.

## Den Lernprozess untersuchen

Wie bereits erwähnt, ist der Lernprozess ein Gleichgewicht zwischen dem Erkunden und dem Nutzen des erworbenen Wissens über die Struktur des Problemraums. Wir haben gesehen, dass sich die Ergebnisse des Lernens (die Fähigkeit, einem Agenten zu helfen, einen kurzen Weg zum Ziel zu finden) verbessert haben. Es ist aber auch interessant zu beobachten, wie sich die durchschnittliche Pfadlänge während des Lernprozesses verhält:

<img src="../../../../translated_images/de/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Die Erkenntnisse lassen sich wie folgt zusammenfassen:

- **Die durchschnittliche Pfadlänge nimmt zu**. Wie wir hier sehen, nimmt die durchschnittliche Pfadlänge zunächst zu. Das liegt vermutlich daran, dass wir, wenn wir noch nichts über die Umgebung wissen, leicht in ungünstigen Zuständen landen, etwa im Wasser oder beim Wolf. Wenn wir mehr lernen und beginnen, dieses Wissen zu nutzen, können wir die Umgebung länger erkunden, wissen aber noch nicht genau, wo sich die Äpfel befinden.

- **Die Pfadlänge nimmt ab, wenn wir mehr lernen**. Sobald wir genug gelernt haben, fällt es dem Agenten leichter, das Ziel zu erreichen, und die Pfadlänge beginnt abzunehmen. Da wir jedoch weiterhin die Umgebung erkunden, weichen wir oft vom besten Weg ab und probieren neue Möglichkeiten aus, wodurch der Weg länger als optimal wird.

- **Die Länge nimmt abrupt zu**. In diesem Diagramm sehen wir außerdem, dass die Länge irgendwann abrupt zunimmt. Das weist auf die stochastische Natur des Prozesses hin und darauf, dass wir die Koeffizienten der Q-Tabelle irgendwann „verschlechtern“ können, indem wir sie mit neuen Werten überschreiben. Idealerweise sollte dies minimiert werden, indem die Lernrate verringert wird (zum Beispiel passen wir gegen Ende des Trainings die Werte der Q-Tabelle nur noch geringfügig an).

Insgesamt ist es wichtig, daran zu denken, dass Erfolg und Qualität des Lernprozesses wesentlich von Parametern wie der Lernrate, dem Abklingen der Lernrate und dem Diskontfaktor abhängen. Diese werden häufig als **Hyperparameter**, bezeichnet, um sie von den **Parametern**, zu unterscheiden, die wir während des Trainings optimieren (zum Beispiel den Koeffizienten der Q-Tabelle). Der Prozess, die besten Hyperparameterwerte zu finden, wird als **Hyperparameteroptimierung**, bezeichnet und verdient ein eigenes Thema.

## [Quiz zur Vorlesung](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Aufgabe 
[Eine realistischere Welt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Haftungsausschluss**:
Dieses Dokument wurde mit dem KI-Übersetzungsdienst [Co-op Translator](https://github.com/Azure/co-op-translator) übersetzt. Obwohl wir uns um Genauigkeit bemühen, beachten Sie bitte, dass automatisierte Übersetzungen Fehler oder Ungenauigkeiten enthalten können. Das Originaldokument in seiner Ursprungssprache gilt als maßgebliche Quelle. Bei kritischen Informationen wird eine professionelle menschliche Übersetzung empfohlen. Wir übernehmen keine Haftung für Missverständnisse oder Fehlinterpretationen, die aus der Verwendung dieser Übersetzung entstehen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->