# Drsanje s CartPole

Težava, ki smo jo reševali v prejšnji lekciji, se morda zdi zgolj igrača in neuporabna za resnične življenjske scenarije. Vendar ni tako, saj se s tem scenarijem srečujejo tudi številne resnične težave, med drugim igranje šaha ali igre Go. Podobne so si, ker imamo tudi v teh primerih igralno ploščo z določenimi pravili in **diskretno stanje**.

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Uvod

V tej lekciji bomo enaka načela algoritma Q-Learning uporabili za težavo z **zveznim stanjem**, tj. stanjem, ki ga določajo eno ali več realnih števil. Obravnavali bomo naslednjo težavo:

> **Težava**: Če želi Peter pobegniti volku, se mora znati premikati hitreje. Spoznali bomo, kako se lahko Peter nauči drsati, predvsem pa ohranjati ravnotežje z algoritmom Q-Learning.

![Veliki pobeg!](../../../../translated_images/sl/escape.18862db9930337e3.webp)

> Peter in njegovi prijatelji se domislijo ustvarjalnega načina, kako pobegniti volku! Slika: [Jen Looper](https://twitter.com/jenlooper)

Uporabili bomo poenostavljeno različico ohranjanja ravnotežja, znano kot težavo **CartPole** V svetu CartPole imamo vodoravni drsnik, ki se lahko premika levo ali desno, cilj pa je ohranjati navpično palico uravnoteženo na vrhu drsnika.

<img alt="a cartpole" src="../../../../translated_images/sl/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Predpogoji

V tej lekciji bomo uporabili **Gymnasium** (vzdrževanega naslednika starega OpenAI Gym) za simulacijo različnih **okolij**. Kodo te lekcije lahko zaženete lokalno (na primer v Visual Studio Code ali Jupyter Notebook), v tem primeru se bo simulacija odprla v novem oknu, če ustvarite okolje z `render_mode="human"` . Če kodo izvajate v okolju brez zaslona ali v oblaku, izpustite `render_mode` med učenjem ali uporabite `render_mode="rgb_array"` za zajemanje sličic kot slik.

## Gymnasium

V prejšnji lekciji so bila pravila igre in stanje določena z `Board` razredom, ki smo ga definirali sami. Tukaj bomo uporabili posebno **simulacijsko okolje**, ki bo simuliralo fiziko uravnotežene palice. Ena najbolj priljubljenih simulacijskih knjižnic za učenje algoritmov spodbujevalnega učenja je [Gymnasium](https://gymnasium.farama.org/), ki ga vzdržuje [Fundacija Farama](https://farama.org/). Z uporabo Gymnasiuma lahko ustvarimo različna **okolja**, za klasične nadzorne težave, kot je CartPole, pa tudi za igre Atari.

> **Opomba**: V dokumentaciji za [Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Najprej namestimo Gymnasium (vključno z dodatkom `classic-control` za izris CartPole) in uvozimo potrebne knjižnice (blok kode 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Vaja – inicializacija okolja CartPole

Za delo s težavo uravnoteženja CartPole moramo inicializirati ustrezno okolje. Vsako okolje ima:

- **prostor opazovanj** ki določa strukturo informacij, ki jih prejmemo iz okolja. Pri težavi CartPole prejmemo položaj palice, hitrost in še nekaj drugih vrednosti.

- **prostor dejanj** ki določa možna dejanja. V našem primeru je prostor dejanj diskreten in vsebuje dve dejanji – **levo** in **desno**. (blok kode 2)

1. Če želite okolje inicializirati z lokalnim prikaznim oknom, podajte `render_mode="human"` v `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Da bi videli, kako okolje deluje, zaženimo kratko simulacijo s 100 koraki. Pri vsakem koraku podamo eno od dejanj, ki jih je treba izvesti – v tej simulaciji dejanje izberemo naključno iz `action_space`. 

1. Zaženite spodnjo kodo in si oglejte rezultat. Ker je bilo okolje ustvarjeno z `render_mode="human"`, Gymnasium samodejno izriše vsak korak, zato ni treba ročno klicati `env.render()` . Okolje ponastavite, ko se epizoda konča (`terminated or truncated`).

    ✅ To kodo je priporočljivo zagnati v lokalni namestitvi Pythona! (blok kode 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Videti bi morali nekaj podobnega tej sliki:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Med simulacijo moramo pridobivati opazovanja, da se lahko odločimo, kako ravnati. V Gymnasiumu `reset()` vrne `(observation, info)`in `step()` vrne pet vrednosti: trenutna opazovanja, nagrado, `terminated` zastavico (palica pade ali voziček zapusti meje), `truncated` zastavico (epizoda doseže največje število korakov)in `info` slovar. Epizoda se konča, ko je izpolnjeno bodisi `terminated` bodisi `truncated` je `True`: (blok kode 4)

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

    V izpisu beležnice bi morali videti nekaj takega:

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

    Vektor opazovanj, vrnjen pri vsakem koraku simulacije, vsebuje naslednje vrednosti:
    - Položaj vozička
    - Hitrost vozička
    - Kot palice
    - Hitrost vrtenja palice

1. Pridobimo najmanjšo in največjo vrednost teh števil: (blok kode 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Morda boste opazili tudi, da je vrednost nagrade pri vsakem koraku simulacije vedno 1. To je zato, ker je naš cilj preživeti čim dlje, tj. čim dlje ohranjati palico v približno navpičnem položaju.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretizacija stanja

Pri algoritmu Q-Learning moramo sestaviti tabelo Q, ki določa, kaj storiti v posameznem stanju. Da bi to lahko naredili, mora biti stanje **diskretno**, natančneje, vsebovati mora končno število diskretnih vrednosti. Zato moramo na nek način **diskretizirati** naša opazovanja in jih preslikati v končno množico stanj.

To lahko naredimo na več načinov:

- **Razdelitev na intervale**. Če poznamo interval določene vrednosti, ga lahko razdelimo na več **intervalov**, in nato vrednost nadomestimo s številko intervala, v katerega spada. To lahko naredimo z metodo numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . V tem primeru bomo natančno poznali velikost stanja, saj bo odvisna od števila intervalov, ki jih izberemo za diskretizacijo.
  
✅ Z linearno interpolacijo lahko vrednosti preslikamo v neki končni interval (na primer od -20 do 20), nato pa števila z zaokroževanjem pretvorimo v cela števila. Tako imamo nekoliko manj nadzora nad velikostjo stanja, zlasti če ne poznamo natančnih razponov vhodnih vrednosti. V našem primeru na primer 2 od 4 vrednosti nimata zgornjih/ali spodnjih mej, zato je lahko število stanj neskončno.

V našem primeru bomo uporabili drugi pristop. Kot boste morda pozneje opazili, te vrednosti kljub nedoločenim zgornjim/in spodnjim mejam le redko presegajo določene končne intervale, zato bodo stanja z ekstremnimi vrednostmi zelo redka.

1. Tukaj je funkcija, ki bo prevzela opazovanje našega modela in ustvarila terko štirih celih vrednosti: (blok kode 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Raziščimo še eno metodo diskretizacije z uporabo intervalov: (blok kode 7)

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

1. Zdaj zaženimo kratko simulacijo in opazujmo te diskretne vrednosti okolja. Preizkusite obe možnosti `discretize` in `discretize_bins` preverite, ali je med njima kakšna razlika.

    ✅ discretize_bins vrne številko intervala, ki se začne z 0. Zato za vhodne vrednosti spremenljivke okoli 0 vrne številko iz sredine intervala (10). Pri funkciji discretize nismo upoštevali razpona izhodnih vrednosti in smo dovolili tudi negativne vrednosti, zato vrednosti stanja niso premaknjene in 0 ustreza 0. (blok kode 8)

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

    ✅ Ker izpustimo `render_mode`, simulacija teče v ozadju brez prikaznega okna, zato je precej hitrejša. Podajte `render_mode="human"` v `gym.make` če si želite ogledati izvajanje. Ta način brez prikaza bomo uporabljali med zanko učenja z algoritmom Q-Learning.

## Struktura tabele Q

V prejšnji lekciji je bilo stanje preprost par števil od 0 do 8, zato je bilo priročno tabelo Q predstaviti z NumPyjevim tenzorjem oblike 8x8x2. Če uporabimo diskretizacijo z intervali, poznamo tudi velikost vektorja stanja, zato lahko uporabimo enak pristop in stanje predstavimo z matriko oblike 20x20x10x10x2 (pri čemer je 2 dimenzija prostora dejanj, prve dimenzije pa ustrezajo številu intervalov, ki smo jih izbrali za posamezne parametre v prostoru opazovanj).

Vendar včasih natančne dimenzije prostora opazovanj niso znane. Pri funkciji `discretize` morda nikoli ne moremo biti prepričani, da stanje ostane znotraj določenih meja, ker nekatere prvotne vrednosti niso omejene. Zato bomo uporabili nekoliko drugačen pristop in tabelo Q predstavili s slovarjem. 

1. Kot ključ slovarja uporabimo par *(stanje, dejanje)* , vrednost pa bo ustrezala vrednosti vnosa v tabeli Q. (blok kode 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Tukaj definiramo tudi funkcijo `qvalues()`, ki za dano stanje vrne seznam vrednosti v tabeli Q, ki ustrezajo vsem možnim dejanjem. Če vnosa v tabeli Q ni, bomo kot privzeto vrednost vrnili 0.

## Začnimo z algoritmom Q-Learning

Zdaj smo pripravljeni Petra naučiti ohranjati ravnotežje!

1. Najprej določimo nekaj hiperparametrov: (blok kode 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tukaj `alpha` pomeni **stopnjo učenja** , ki določa, v kolikšni meri prilagodimo trenutne vrednosti tabele Q pri vsakem koraku. V prejšnji lekciji smo začeli z 1 in jo nato med učenjem zmanjševali `alpha` na manjše vrednosti. V tem primeru jo bomo zaradi preprostosti pustili nespremenjeno, pozneje pa lahko preizkusite prilagajanje `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Izboljšanje algoritma

Algoritem iz prejšnje lekcije lahko izboljšamo na dva načina:

- **Izračun povprečne kumulativne nagrade**, v več simulacijah. Napredek bomo izpisali vsakih 5000 epizod, kumulativno nagrado pa povprečili za vsako okno 5000 epizod. V Gymnasiumu lahko `CartPole-v1`epizode trajajo do 500 korakov, registrirani prag nagrade pa je **475**.
  
- **Izračun največjega povprečnega kumulativnega rezultata**, `Qmax`in shranjevanje kopije tabele Q, ki ustreza temu rezultatu (`Qbest`). Med učenjem boste opazili, da začne povprečni kumulativni rezultat včasih padati. Želimo ohraniti vrednosti tabele Q, ki ustrezajo najboljšemu modelu, opaženemu med učenjem.

1. Zbiranje vseh kumulativnih nagrad pri vsaki simulaciji v vektor `rewards` za poznejši prikaz. (blok kode 11)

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

Iz teh rezultatov boste morda opazili naslednje:

- **Primerjava povprečij med učenjem s pragom**. Med učenjem še vedno naključno raziskujemo (`1 - epsilon` časa) in izračunamo povprečje za 5000 epizod, zato so lahko povprečne nagrade med učenjem nižje kot pri požrešnem vrednotenju naučene politike. Če želite preveriti, ali politika doseže `CartPole-v1`Gymnasiumov prag nagrade **475** (475 od največ 500 korakov), jo ovrednotite `Qbest` v 100 neodvisnih epizodah brez raziskovanja.
  
- **Nagrada začne padati**. Včasih začne nagrada padati, kar pomeni, da lahko že naučene vrednosti v tabeli Q »uničimo« z vrednostmi, zaradi katerih se položaj poslabša.

To je še jasneje vidno, če prikažemo napredek učenja.

## Prikaz napredka učenja

Med učenjem smo kumulativno nagrado pri vsaki iteraciji zbrali v vektor `rewards` . Takole je videti, ko jo prikažemo glede na številko iteracije:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![surovi napredek](../../../../translated_images/sl/train_progress_raw.2adfdf2daea09c59.webp)

Iz tega grafa ni mogoče razbrati ničesar, saj se zaradi narave stohastičnega učnega procesa dolžina učnih sej zelo razlikuje. Da bi graf lažje razumeli, lahko izračunamo **tekoče povprečje** za več poskusov, recimo 100. To lahko preprosto naredimo z uporabo `np.convolve`: (kodnega bloka 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![napredek učenja](../../../../translated_images/sl/train_progress_runav.c71694a8fa9ab359.webp)

## Spreminjanje hiperparametrov

Da bo učenje stabilnejše, je smiselno nekatere hiperparametre med učenjem prilagajati. Zlasti:

- **Za stopnjo učenja**, `alpha`, lahko začnemo z vrednostmi blizu 1, nato pa parameter še naprej zmanjšujemo. Sčasoma bomo v tabeli Q dobili dobre vrednosti verjetnosti, zato jih moramo le nekoliko prilagajati, ne pa v celoti prepisovati z novimi vrednostmi.

- **Povečajte epsilon**. Morda želimo počasi povečevati `epsilon` , da bi manj raziskovali in več izkoriščali. Verjetno je smiselno začeti z nižjo vrednostjo parametra `epsilon`, nato pa jo povečati skoraj do 1.

> **Naloga 1**: Preizkusite različne vrednosti hiperparametrov in preverite, ali lahko dosežete višjo skupno nagrado. Kako blizu lahko pridete do `CartPole-v1` praga nagrade 475 (največ 500)?

> **Naloga 2**: Ocenite naučeno strategijo (`Qbest`) v 100 neodvisnih epizodah (z izklopljenim raziskovanjem) in preverite, ali povprečna nagrada doseže `CartPole-v1` prag 475!

## Oglejmo si rezultat v praksi

Zanimivo bi bilo videti, kako se naučeni model dejansko obnaša. Zaženimo simulacijo in uporabimo isto strategijo izbire dejanj kot med učenjem, pri čemer vzorčimo glede na porazdelitev verjetnosti v tabeli Q: (kodni blok 13)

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

Videti bi morali nekaj takega:

![uravnotežen voziček z nihalom](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Izziv

> **Naloga 3**: Tukaj smo uporabili zadnjo kopijo tabele Q, ki morda ni najboljša. Spomnite se, da smo najboljšo tabelo Q shranili v `Qbest` spremenljivko! Poskusite isti primer z najboljšo tabelo Q tako, da jo kopirate `Qbest` v `Q` in preverite, ali opazite razliko.

> **Naloga 4**: Tukaj pri vsakem koraku nismo izbrali najboljšega dejanja, temveč smo vzorčili glede na ustrezno porazdelitev verjetnosti. Bi bilo smiselneje vedno izbrati najboljše dejanje, ki ima najvišjo vrednost v tabeli Q? To lahko naredite s funkcijo `np.argmax` in poiščete številko dejanja, ki ustreza najvišji vrednosti v tabeli Q. Izvedite to strategijo in preverite, ali izboljša uravnoteženje.

## [Preizkus znanja po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Naloga
[Naučite se igre Mountain Car](assignment.md)

## Zaključek

Zdaj smo se naučili, kako agente naučiti dosegati dobre rezultate zgolj tako, da jim podamo funkcijo nagrajevanja, ki določa želeno stanje igre, in jim omogočimo, da inteligentno raziskujejo prostor iskanja. Algoritem Q-učenja smo uspešno uporabili v diskretnih in zveznih okoljih, vendar z diskretnimi dejanji.

Pomembno je preučiti tudi primere, v katerih je prostor dejanj zvezen, prostor opazovanj pa je veliko kompleksnejši, na primer ko gre za sliko zaslona igre Atari. Pri teh težavah moramo za doseganje dobrih rezultatov pogosto uporabiti zmogljivejše tehnike strojnega učenja, kot so nevronske mreže. Te naprednejše teme bodo obravnavane v našem prihodnjem, naprednejšem tečaju umetne inteligence.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->