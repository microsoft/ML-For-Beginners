# Patinajul cu CartPole

Problema pe care am rezolvat-o în lecția anterioară poate părea o problemă-jucărie, fără aplicabilitate reală. Nu este cazul, deoarece multe probleme din lumea reală au același scenariu — inclusiv jocul de șah sau Go. Sunt asemănătoare, deoarece avem și noi o tablă cu reguli prestabilite și o **stare discretă**.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introducere

În această lecție vom aplica aceleași principii ale Q-Learning-ului unei probleme cu **stare continuă**, adică o stare reprezentată de unul sau mai multe numere reale. Ne vom ocupa de următoarea problemă:

> **Problemă**: Dacă Peter vrea să scape de lup, trebuie să se poată deplasa mai repede. Vom vedea cum poate Peter să învețe să patineze și, mai exact, să-și mențină echilibrul folosind Q-Learning.

![Marea evadare!](../../../../translated_images/ro/escape.18862db9930337e3.webp)

> Peter și prietenii lui își pun imaginația la contribuție pentru a scăpa de lup! Imagine realizată de [Jen Looper](https://twitter.com/jenlooper)

Vom folosi o versiune simplificată a menținerii echilibrului, cunoscută sub numele de problema **CartPole** În lumea CartPole, avem o platformă orizontală care se poate deplasa la stânga sau la dreapta, iar scopul este să menținem în echilibru un stâlp vertical deasupra platformei.

<img alt="a cartpole" src="../../../../translated_images/ro/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Cerințe preliminare

În această lecție, vom folosi **Gymnasium** (succesorul menținut al vechiului OpenAI Gym) pentru a simula diferite **medii**. Puteți rula local codul din această lecție (de exemplu, din Visual Studio Code sau Jupyter Notebook), caz în care crearea unui mediu cu `render_mode="human"` deschide simularea într-o fereastră nouă. Când rulați codul într-un mediu fără interfață grafică sau în cloud, fără un ecran, omiteți `render_mode` în timpul antrenării sau folosiți `render_mode="rgb_array"` pentru a captura cadrele ca imagini.

## Gymnasium

În lecția anterioară, regulile jocului și starea erau definite de clasa `Board` pe care am definit-o noi înșine. Aici vom folosi un **mediu de simulare special**, care va simula fizica din spatele stâlpului în echilibru. Una dintre cele mai populare biblioteci de simulare pentru antrenarea algoritmilor de învățare prin recompensă este [Gymnasium](https://gymnasium.farama.org/), care este întreținută de [Farama Foundation](https://farama.org/). Cu Gymnasium, putem crea diferite **medii**, pentru probleme de control clasice, precum CartPole, dar și pentru jocuri Atari.

> **Notă**: Puteți explora și alte medii de control clasice în [documentația Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Mai întâi, să instalăm Gymnasium (inclusiv `classic-control` suplimentul pentru redarea CartPole) și să importăm bibliotecile necesare (blocul de cod 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercițiu — inițializarea unui mediu CartPole

Pentru a lucra cu problema menținerii în echilibru a unui CartPole, trebuie să inițializăm mediul corespunzător. Fiecare mediu are asociat un:

- **Spațiu de observație** care definește structura informațiilor primite de la mediu. În problema CartPole, primim poziția stâlpului, viteza și alte câteva valori.

- **Spațiu de acțiuni** care definește acțiunile posibile. În cazul nostru, spațiul de acțiuni este discret și constă din două acțiuni — **stânga** și **dreapta**. (blocul de cod 2)

1. Pentru a inițializa mediul cu o fereastră de afișare locală, transmiteți `render_mode="human"` către `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Pentru a vedea cum funcționează mediul, să rulăm o simulare scurtă de 100 de pași. La fiecare pas, furnizăm una dintre acțiunile care trebuie efectuate — în această simulare, alegem o acțiune aleatorie din `action_space`. 

1. Rulați codul de mai jos și vedeți ce rezultat obțineți. Deoarece mediul a fost creat cu `render_mode="human"`, Gymnasium redă automat fiecare pas — nu este nevoie să apelați `env.render()` manual. Resetați mediul de fiecare dată când se încheie un episod (`terminated or truncated`).

    ✅ Rețineți că este de preferat să rulați acest cod într-o instalare locală de Python! (blocul de cod 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Ar trebui să vedeți ceva asemănător cu această imagine:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. În timpul simulării, trebuie să obținem observații pentru a decide cum să acționăm. În Gymnasium, `reset()` returnează `(observation, info)`iar `step()` returnează cinci valori: observațiile curente, o recompensă, un `terminated` indicator (care arată dacă stâlpul a căzut sau căruciorul a ieșit din limite), un `truncated` indicator (care arată dacă episodul a atins limita maximă de pași)și un `info` dicționar. Un episod se încheie atunci când fie `terminated` fie `truncated` este adevărat `True`: (blocul de cod 4)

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

    În rezultatul afișat de notebook, veți vedea ceva de genul:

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

    Vectorul de observații returnat la fiecare pas al simulării conține următoarele valori:
    - Poziția căruciorului
    - Viteza căruciorului
    - Unghiul stâlpului
    - Rata de rotație a stâlpului

1. Obțineți valorile minime și maxime ale acestor numere: (blocul de cod 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Este posibil să observați și că valoarea recompensei la fiecare pas al simulării este întotdeauna 1. Asta se întâmplă deoarece scopul nostru este să supraviețuim cât mai mult timp, adică să menținem stâlpul într-o poziție suficient de verticală pentru cât mai mult timp.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretizarea stării

În Q-Learning, trebuie să construim un Q-Table care definește ce trebuie făcut în fiecare stare. Pentru a putea face acest lucru, starea trebuie să fie **discretă**, mai exact, trebuie să conțină un număr finit de valori discrete. Prin urmare, trebuie să **discretizăm** observațiile, mapându-le la o mulțime finită de stări.

Există câteva moduri de a face acest lucru:

- **Împărțirea în intervale**. Dacă știm intervalul unei anumite valori, îl putem împărți într-un număr de **intervale**, și apoi înlocui valoarea cu numărul intervalului căruia îi aparține. Putem face acest lucru folosind metoda numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . În acest caz, vom cunoaște cu precizie dimensiunea stării, deoarece aceasta va depinde de numărul de intervale pe care îl alegem pentru discretizare.
  
✅ Putem folosi interpolarea liniară pentru a aduce valorile într-un interval finit (de exemplu, de la -20 la 20), apoi putem converti numerele în întregi prin rotunjire. Astfel avem ceva mai puțin control asupra dimensiunii stării, mai ales dacă nu cunoaștem intervalele exacte ale valorilor de intrare. De exemplu, în cazul nostru, 2 dintre cele 4 valori nu au limite superioare/inferioare pentru valorile lor, ceea ce poate duce la un număr infinit de stări.

În exemplul nostru, vom alege a doua abordare. După cum veți observa mai târziu, în ciuda limitelor superioare/inferioare nedefinite, aceste valori rareori ies din anumite intervale finite, așadar stările cu valori extreme vor fi foarte rare.

1. Iată funcția care preia observația modelului nostru și produce un tuplu de 4 valori întregi: (blocul de cod 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Să explorăm și o altă metodă de discretizare, folosind intervale: (blocul de cod 7)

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

1. Să rulăm acum o scurtă simulare și să observăm valorile discrete ale mediului. Nu ezitați să încercați atât `discretize` cât și `discretize_bins` și să vedeți dacă există vreo diferență.

    ✅ discretize_bins returnează numărul intervalului, numerotat de la 0. Astfel, pentru valorile variabilei de intrare din jurul lui 0, returnează numărul din mijlocul intervalului (10). În discretize, nu ne-a interesat intervalul valorilor de ieșire, permițându-le să fie negative; astfel, valorile stării nu sunt deplasate, iar 0 corespunde lui 0. (blocul de cod 8)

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

    ✅ Deoarece omitem `render_mode`, această simulare rulează în fundal, fără interfață grafică și fără a deschide o fereastră, ceea ce este mult mai rapid. Transmiteți `render_mode="human"` către `gym.make` dacă doriți să urmăriți execuția. Vom folosi acest mod fără interfață grafică în bucla de antrenare Q-Learning.

## Structura Q-Table

În lecția anterioară, starea era o pereche simplă de numere de la 0 la 8, așa că era convenabil să reprezentăm Q-Table printr-un tensor numpy cu dimensiunea 8x8x2. Dacă folosim discretizarea în intervale, dimensiunea vectorului de stare este și ea cunoscută, așa că putem folosi aceeași abordare și reprezenta starea printr-un tablou cu dimensiunea 20x20x10x10x2 (unde 2 este dimensiunea spațiului de acțiuni, iar primele dimensiuni corespund numărului de intervale pe care am ales să le folosim pentru fiecare parametru din spațiul de observație).

Totuși, uneori dimensiunile exacte ale spațiului de observație nu sunt cunoscute. În cazul funcției `discretize` , s-ar putea să nu știm niciodată sigur dacă starea noastră rămâne în anumite limite, deoarece unele dintre valorile inițiale nu sunt limitate. Prin urmare, vom folosi o abordare ușor diferită și vom reprezenta Q-Table printr-un dicționar. 

1. Folosiți perechea *(stare, acțiune)* drept cheie a dicționarului, iar valoarea va corespunde valorii unei intrări din Q-Table. (blocul de cod 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Aici definim și o funcție `qvalues()`, care returnează o listă cu valorile Q-Table pentru o anumită stare, corespunzătoare tuturor acțiunilor posibile. Dacă intrarea nu există în Q-Table, vom returna 0 ca valoare implicită.

## Să începem Q-Learning

Acum suntem gata să-l învățăm pe Peter să-și mențină echilibrul!

1. Mai întâi, să stabilim câțiva hiperparametri: (blocul de cod 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aici, `alpha` este **rata de învățare** care definește în ce măsură trebuie să ajustăm valorile curente din Q-Table la fiecare pas. În lecția anterioară am început cu 1, apoi am redus `alpha` la valori mai mici în timpul antrenării. În acest exemplu, o vom menține constantă, pentru simplitate; puteți experimenta ulterior ajustând valorile `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Îmbunătățirea algoritmului

Putem aduce și două îmbunătățiri algoritmului din lecția anterioară:

- **Calcularea recompensei cumulative medii**, pentru mai multe simulări. Vom afișa progresul la fiecare 5000 de episoade și vom calcula recompensa cumulativă medie pentru fiecare interval de 5000 de episoade. În Gymnasium, pentru `CartPole-v1`episoadele pot ajunge până la 500 de pași, iar pragul de recompensă înregistrat este **475**.
  
- **Calcularea recompensei cumulative medii maxime**, `Qmax`și vom stoca o copie a Q-Table corespunzătoare acestui rezultat (`Qbest`). La rularea antrenării, veți observa că uneori recompensa cumulativă medie începe să scadă; vrem să păstrăm valorile Q-Table care corespund celui mai bun model observat în timpul antrenării.

1. Colectați toate recompensele cumulative pentru fiecare simulare în vectorul `rewards` pentru a le reprezenta grafic ulterior. (blocul de cod 11)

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

Iată ce puteți observa în rezultate:

- **Compararea mediilor din timpul antrenării cu pragul**. În timpul antrenării continuăm să explorăm aleatoriu în (`1 - epsilon` dintre cazuri) și calculăm media pentru 5000 de episoade, așa că mediile din timpul antrenării pot fi mai mici decât cele obținute evaluând lacom politica învățată. Pentru a verifica dacă politica atinge pragul de recompensă al `CartPole-v1`de **475** (din maximum 500 de pași), evaluați `Qbest` în 100 de episoade independente, fără explorare.
  
- **Recompensa începe să scadă**. Uneori recompensa începe să scadă, ceea ce înseamnă că putem „distruge” valorile deja învățate din Q-Table, înlocuindu-le cu valori care înrăutățesc situația.

Această observație se vede mai clar dacă reprezentăm grafic progresul antrenării.

## Reprezentarea grafică a progresului antrenării

În timpul antrenării, am colectat în vectorul `rewards` valorile recompensei cumulative pentru fiecare iterație. Iată cum arată reprezentarea grafică în funcție de numărul iterației:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progres brut](../../../../translated_images/ro/train_progress_raw.2adfdf2daea09c59.webp)

Din acest grafic nu se poate deduce nimic, deoarece, din cauza naturii stocastice a procesului de antrenare, durata sesiunilor de antrenare variază foarte mult. Pentru a înțelege mai bine acest grafic, putem calcula **media mobilă** pe parcursul unei serii de experimente, să zicem 100. Acest lucru se poate face cu ușurință folosind `np.convolve`: (blocul de cod 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progresul antrenării](../../../../translated_images/ro/train_progress_runav.c71694a8fa9ab359.webp)

## Modificarea hiperparametrilor

Pentru a face învățarea mai stabilă, are sens să ajustăm unii dintre hiperparametrii noștri în timpul antrenării. În special:

- **În ceea ce privește rata de învățare**, `alpha`, putem începe cu valori apropiate de 1, apoi să continuăm să micșorăm parametrul. În timp, vom obține valori bune ale probabilităților în Q-Table și, prin urmare, ar trebui să le ajustăm ușor, nu să le suprascriem complet cu valori noi.

- **Creșteți epsilon**. Poate dorim să creștem valoarea lui `epsilon` treptat, pentru a explora mai puțin și a exploata mai mult. Probabil că are sens să începem cu o valoare mai mică a `epsilon`, apoi să o mărim până aproape de 1.

> **Sarcina 1**: Jucați-vă cu valorile hiperparametrilor și vedeți dacă puteți obține o recompensă cumulativă mai mare. Cât de aproape puteți ajunge de `CartPole-v1` pragul de recompensă de 475 (maximum 500)?

> **Sarcina 2**: Evaluați politica antrenată (`Qbest`) pe parcursul a 100 de episoade independente (cu explorarea dezactivată) și verificați dacă recompensa medie atinge `CartPole-v1` pragul de 475!

## Vedeți rezultatul în acțiune

Ar fi interesant să vedem cum se comportă efectiv modelul antrenat. Să rulăm simularea și să urmăm aceeași strategie de selectare a acțiunilor ca în timpul antrenării, eșantionând conform distribuției de probabilitate din Q-Table: (blocul de cod 13)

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

Ar trebui să vedeți ceva de genul acesta:

![un cărucior cu pendul în echilibru](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Provocare

> **Sarcina 3**: Aici am folosit copia finală a Q-Table, care poate să nu fie cea mai bună. Rețineți că am stocat Q-Table cu cele mai bune performanțe în `Qbest` variabila! Încercați același exemplu cu Q-Table cu cele mai bune performanțe, copiind `Qbest` în `Q` și vedeți dacă observați diferența.

> **Sarcina 4**: Aici nu am selectat cea mai bună acțiune la fiecare pas, ci am eșantionat conform distribuției de probabilitate corespunzătoare. Ar avea mai mult sens să selectăm întotdeauna cea mai bună acțiune, cu cea mai mare valoare Q-Table? Acest lucru se poate face folosind `np.argmax` funcția pentru a afla numărul acțiunii corespunzătoare celei mai mari valori din Q-Table. Implementați această strategie și vedeți dacă îmbunătățește echilibrarea.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Temă
[Antrenați un Mountain Car](assignment.md)

## Concluzie

Am învățat cum să antrenăm agenți să obțină rezultate bune, oferindu-le doar o funcție de recompensă care definește starea dorită a jocului și dându-le ocazia să exploreze inteligent spațiul de căutare. Am aplicat cu succes algoritmul Q-Learning în medii discrete și continue, dar cu acțiuni discrete.

Este important să studiem și situațiile în care starea acțiunii este, de asemenea, continuă, iar spațiul de observație este mult mai complex, cum ar fi imaginea de pe ecranul unui joc Atari. În astfel de probleme, trebuie adesea să folosim tehnici de învățare automată mai puternice, cum ar fi rețelele neuronale, pentru a obține rezultate bune. Aceste subiecte mai avansate fac parte din cursul nostru viitor, mai avansat, de inteligență artificială.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->