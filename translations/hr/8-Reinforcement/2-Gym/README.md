# Klizanje s CartPoleom

Problem koji smo rješavali u prethodnoj lekciji može djelovati kao jednostavan problem koji nije baš primjenjiv u stvarnim situacijama. To nije tako jer i mnogi problemi iz stvarnog svijeta imaju isti scenarij – uključujući igranje šaha ili igre Go. Slični su jer i mi imamo ploču s određenim pravilima i **diskretno stanje**.

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Uvod

U ovoj ćemo lekciji primijeniti ista načela Q-učenja na problem s **kontinuiranim stanjem**, odnosno stanjem zadanim jednim ili više realnih brojeva. Bavit ćemo se sljedećim problemom:

> **Problem**: Ako Peter želi pobjeći od vuka, mora se moći brže kretati. Vidjet ćemo kako Peter može naučiti klizati, a posebice održavati ravnotežu, koristeći Q-učenje.

![Veliki bijeg!](../../../../translated_images/hr/escape.18862db9930337e3.webp)

> Peter i njegovi prijatelji smišljaju kako pobjeći od vuka! Slika autora [Jen Looper](https://twitter.com/jenlooper)

Upotrijebit ćemo pojednostavljenu verziju održavanja ravnoteže poznatu kao problem **CartPole** . U svijetu CartPolea imamo vodoravni klizač koji se može pomicati ulijevo ili udesno, a cilj je održavati okomiti štap na klizaču.

<img alt="a cartpole" src="../../../../translated_images/hr/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Preduvjeti

U ovoj ćemo lekciji koristiti **Gymnasium** (nasljednika zastarjele biblioteke OpenAI Gym koji se i dalje održava) za simuliranje različitih **okruženja**. Kôd iz ove lekcije možete pokrenuti lokalno (npr. iz Visual Studio Codea ili Jupyter Notebooka), a u tom slučaju stvaranjem okruženja pomoću `render_mode="human"` simulacija će se otvoriti u novom prozoru. Ako je pokrećete u okruženju bez grafičkog sučelja ili u oblaku, izostavite `render_mode` tijekom treniranja ili upotrijebite `render_mode="rgb_array"` za spremanje kadrova kao slika.

## Gymnasium

U prethodnoj lekciji pravila igre i stanje zadavali su `Board` klasa koju smo sami definirali. Ovdje ćemo koristiti posebno **simulacijsko okruženje**, koje će simulirati fiziku štapa za održavanje ravnoteže. Jedna od najpopularnijih simulacijskih biblioteka za treniranje algoritama učenja s potkrepljenjem jest [Gymnasium](https://gymnasium.farama.org/), koji održava [Zaklada Farama](https://farama.org/). Pomoću Gymnasiuma možemo izraditi različita **okruženja**, za klasične upravljačke probleme poput CartPolea i igre Atari.

> **Napomena**: U dokumentaciji za [Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Najprije instalirajmo Gymnasium (uključujući `classic-control` dodatak za iscrtavanje CartPolea) i uvezimo potrebne biblioteke (blok koda 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Vježba – inicijalizacija okruženja CartPole

Za rad s problemom održavanja ravnoteže u CartPoleu moramo inicijalizirati odgovarajuće okruženje. Svako je okruženje povezano s:

- **Prostorom opažanja** koji definira strukturu informacija koje primamo iz okruženja. U problemu CartPole primamo položaj štapa, brzinu i neke druge vrijednosti.

- **Prostorom akcija** koji definira moguće akcije. U našem je slučaju prostor akcija diskretan i sastoji se od dviju akcija – **ulijevo** i **udesno**. (blok koda 2)

1. Za inicijalizaciju okruženja s lokalnim prozorom za prikaz proslijedite `render_mode="human"` u `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Da bismo vidjeli kako okruženje funkcionira, pokrenimo kratku simulaciju od 100 koraka. U svakom koraku zadajemo jednu od akcija koje treba izvršiti – u ovoj simulaciji samo nasumično odabiremo akciju iz `action_space`. 

1. Pokrenite kôd u nastavku i pogledajte što će se dogoditi. Budući da je okruženje stvoreno pomoću `render_mode="human"`, Gymnasium automatski prikazuje svaki korak – nije potrebno ručno pozivati `env.render()` . Ponovno postavite okruženje svaki put kad epizoda završi (`terminated or truncated`).

    ✅ Ne zaboravite da je ovaj kôd poželjno pokrenuti u lokalnoj instalaciji Pythona! (blok koda 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Trebali biste vidjeti nešto slično ovoj slici:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Tijekom simulacije moramo dohvatiti opažanja kako bismo odlučili što učiniti. U Gymnasiumu, `reset()` vraća `(observation, info)`, a `step()` vraća pet vrijednosti: trenutačna opažanja, nagradu, `terminated` zastavicu (je li štap pao ili su kolica izašla iz granica), `truncated` zastavicu (je li epizoda dosegla najveći dopušteni broj koraka)i `info` rječnik. Epizoda završava kad je bilo koji od uvjeta `terminated` ili `truncated` ispunjen `True`: (blok koda 4)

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

    U izlazu bilježnice trebali biste vidjeti nešto poput ovoga:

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

    Vektor opažanja koji se vraća u svakom koraku simulacije sadrži sljedeće vrijednosti:
    - Položaj kolica
    - Brzina kolica
    - Kut štapa
    - Brzina rotacije štapa

1. Dohvatimo najmanju i najveću vrijednost tih brojeva: (blok koda 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Možda ćete primijetiti i da je vrijednost nagrade u svakom koraku simulacije uvijek 1. To je zato što nam je cilj preživjeti što je dulje moguće, odnosno što dulje održavati štap u dovoljno okomitom položaju.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretizacija stanja

U Q-učenju moramo izraditi Q-tablicu koja određuje što učiniti u svakom stanju. Da bismo to mogli, stanje mora biti **diskretno**, točnije, mora sadržavati konačan broj diskretnih vrijednosti. Zato moramo nekako **diskretizirati** naša opažanja i preslikati ih u konačan skup stanja.

To možemo učiniti na nekoliko načina:

- **Podijeliti u binove**. Ako znamo interval neke vrijednosti, možemo ga podijeliti u određeni broj **binova**, i zatim vrijednost zamijeniti brojem bina kojem pripada. To možemo učiniti pomoću metode numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . U tom ćemo slučaju točno znati veličinu stanja jer će ovisiti o broju binova koji odaberemo za diskretizaciju.
  
✅ Možemo upotrijebiti linearnu interpolaciju kako bismo vrijednosti preslikali u neki konačni interval (primjerice, od -20 do 20), a zatim zaokruživanjem pretvoriti brojeve u cijele brojeve. Tako imamo nešto manje kontrole nad veličinom stanja, pogotovo ako ne znamo točne raspone ulaznih vrijednosti. Primjerice, u našem slučaju 2 od 4 vrijednosti nemaju gornje/ni donje granice, što može rezultirati beskonačnim brojem stanja.

U našem ćemo se primjeru odlučiti za drugi pristup. Kao što ćete poslije primijetiti, unatoč nedefiniranim gornjim/i donjim granicama, te vrijednosti rijetko izlaze izvan određenih konačnih intervala pa će stanja s ekstremnim vrijednostima biti vrlo rijetka.

1. Evo funkcije koja će uzeti opažanje iz našeg modela i vratiti torku od četiri cjelobrojne vrijednosti: (blok koda 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Istražimo i drugu metodu diskretizacije koja koristi binove: (blok koda 7)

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

1. Sada pokrenimo kratku simulaciju i promotrimo te diskretne vrijednosti okruženja. Slobodno isprobajte i `discretize` i `discretize_bins` pa provjerite postoji li razlika.

    ✅ discretize_bins vraća broj bina, koji počinje od 0. Stoga za vrijednosti ulazne varijable oko 0 vraća broj iz sredine intervala (10). U funkciji discretize nismo uzimali u obzir raspon izlaznih vrijednosti pa one mogu biti negativne; stoga vrijednosti stanja nisu pomaknute, a 0 odgovara nuli. (blok koda 8)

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

    ✅ Budući da izostavljamo `render_mode`, ova se simulacija izvršava neprimjetno u pozadini, bez otvaranja prozora, što je mnogo brže. Proslijedite `render_mode="human"` u `gym.make` ako želite pratiti njezino izvođenje. Ovaj način rada bez grafičkog sučelja koristit ćemo u petlji treniranja Q-učenjem.

## Struktura Q-tablice

U prethodnoj lekciji stanje je bilo jednostavan par brojeva od 0 do 8 pa je Q-tablicu bilo praktično prikazati numpy tenzorom oblika 8x8x2. Ako diskretiziramo pomoću binova, poznata je i veličina vektora stanja pa možemo primijeniti isti pristup i prikazati stanje poljem oblika 20x20x10x10x2 (pri čemu je 2 dimenzija prostora akcija, a prve dimenzije odgovaraju broju binova koje smo odabrali za svaki od parametara u prostoru opažanja).

Međutim, ponekad točne dimenzije prostora opažanja nisu poznate. U slučaju funkcije `discretize` možda nikad nećemo moći biti sigurni da će naše stanje ostati unutar određenih granica jer neke izvorne vrijednosti nisu ograničene. Zato ćemo primijeniti nešto drukčiji pristup i prikazati Q-tablicu rječnikom. 

1. Upotrijebite par *(stanje,akcija)* kao ključ rječnika, a vrijednost će odgovarati vrijednosti unosa u Q-tablici. (blok koda 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Ovdje definiramo i funkciju `qvalues()`, koja za zadano stanje vraća popis vrijednosti Q-tablice koje odgovaraju svim mogućim akcijama. Ako unos ne postoji u Q-tablici, kao zadanu vrijednost vratit ćemo 0.

## Započnimo Q-učenje

Sada smo spremni naučiti Petera održavati ravnotežu!

1. Najprije postavimo nekoliko hiperparametara: (blok koda 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Ovdje `alpha` je **stopa učenja** koja određuje koliko trebamo prilagoditi trenutačne vrijednosti Q-tablice u svakom koraku. U prethodnoj smo lekciji počeli s vrijednošću 1, a zatim je smanjivali `alpha` na manje vrijednosti tijekom treniranja. U ovom ćemo je primjeru radi jednostavnosti zadržati konstantnom, a poslije možete eksperimentirati s prilagodbom vrijednosti `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Poboljšanje algoritma

Možemo i poboljšati algoritam iz prethodne lekcije na dva načina:

- **Izračunati prosječnu kumulativnu nagradu**, tijekom više simulacija. Napredak ćemo ispisivati svakih 5000 epizoda, a kumulativnu nagradu prosječiti za svaki niz od 5000 epizoda. U Gymnasiumovu `CartPole-v1`okruženju epizode mogu trajati do 500 koraka, a registrirani prag nagrade iznosi **475**.
  
- **Izračunati najveću prosječnu kumulativnu nagradu**, `Qmax`, a zatim pohraniti kopiju Q-tablice koja odgovara tom rezultatu (`Qbest`). Tijekom treniranja primijetit ćete da prosječna kumulativna nagrada ponekad počne padati, pa želimo sačuvati vrijednosti Q-tablice koje odgovaraju najboljem modelu zabilježenom tijekom treniranja.

1. Prikupite sve kumulativne nagrade svake simulacije u `rewards` vektor za naknadno iscrtavanje. (blok koda 11)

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

Iz tih rezultata možete primijetiti sljedeće:

- **Usporedba prosjeka treniranja s pragom**. Tijekom treniranja i dalje nasumično istražujemo (`1 - epsilon` vremena) i računamo prosjek za 5000 epizoda, pa prosječne nagrade tijekom treniranja mogu biti niže od onih dobivenih pohlepnim vrednovanjem naučene politike. Da bismo provjerili doseže li politika `CartPole-v1`Gymnasiumov prag nagrade od **475** (od najviše 500 koraka), vrednujte `Qbest` tijekom 100 neovisnih epizoda bez istraživanja.
  
- **Nagrada počinje padati**. Ponekad nagrada počne padati, što znači da već naučene vrijednosti u Q-tablici možemo „uništiti” vrijednostima koje pogoršavaju situaciju.

To se jasnije vidi kad prikažemo napredak treniranja.

## Prikaz napretka treniranja

Tijekom treniranja prikupili smo vrijednost kumulativne nagrade u svakoj iteraciji u `rewards` vektor. Ovako izgleda kad ga prikažemo u odnosu na broj iteracije:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![neobrađeni napredak](../../../../translated_images/hr/train_progress_raw.2adfdf2daea09c59.webp)

Iz ovog grafa ne možemo ništa zaključiti jer se trajanje treninga uvelike razlikuje zbog prirode stohastičkog procesa učenja. Da bismo bolje razumjeli ovaj graf, možemo izračunati **pokretni prosjek** za niz eksperimenata, recimo 100. To se jednostavno može učiniti pomoću `np.convolve`: (bloka koda 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![napredak treniranja](../../../../translated_images/hr/train_progress_runav.c71694a8fa9ab359.webp)

## Promjena hiperparametara

Kako bi učenje bilo stabilnije, ima smisla prilagođavati neke hiperparametre tijekom treniranja. Konkretno:

- **Za stopu učenja**, `alpha`, možemo početi s vrijednostima bliskima 1, a zatim nastaviti smanjivati taj parametar. S vremenom ćemo dobivati dobre vrijednosti vjerojatnosti u Q-tablici pa bismo ih trebali neznatno prilagođavati, a ne potpuno prepisivati novim vrijednostima.

- **Povećajte epsilon**. Možda bismo željeli polako povećavati `epsilon` kako bismo manje istraživali, a više iskorištavali. Vjerojatno ima smisla početi s nižom vrijednošću `epsilon`i povećavati je do gotovo 1.

> **Zadatak 1**: Eksperimentirajte s vrijednostima hiperparametara i provjerite možete li postići veću kumulativnu nagradu. Koliko se možete približiti pragu nagrade od `CartPole-v1` 475 (najviše 500)?

> **Zadatak 2**: Procijenite naučenu politiku (`Qbest`) tijekom 100 neovisnih epizoda (uz isključeno istraživanje) i provjerite doseže li prosječna nagrada `CartPole-v1` prag od 475!!

## Pogledajmo rezultat u akciji

Bilo bi zanimljivo vidjeti kako se naučeni model ponaša. Pokrenimo simulaciju i slijedimo istu strategiju odabira akcija kao tijekom treniranja, uzorkujući prema distribuciji vjerojatnosti u Q-tablici: (bloka koda 13)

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

Trebali biste vidjeti nešto poput ovoga:

![cartpole s uravnoteženim štapom](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Izazov

> **Zadatak 3**: Ovdje smo koristili konačnu kopiju Q-tablice, koja možda nije najbolja. Sjetite se da smo Q-tablicu s najboljim rezultatima spremili u `Qbest` varijablu! Pokušajte isti primjer s Q-tablicom s najboljim rezultatima tako da kopirate `Qbest` u `Q` i provjerite primjećujete li razliku.

> **Zadatak 4**: Ovdje nismo odabirali najbolju akciju u svakom koraku, nego smo uzorkovali prema odgovarajućoj distribuciji vjerojatnosti. Bi li imalo više smisla uvijek odabrati najbolju akciju, onu s najvećom vrijednošću u Q-tablici? To se može učiniti pomoću `np.argmax` za pronalaženje broja akcije koji odgovara najvećoj vrijednosti u Q-tablici. Primijenite ovu strategiju i provjerite poboljšava li se time održavanje ravnoteže.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Zadatak
[Naučite Mountain Car](assignment.md)

## Zaključak

Naučili smo kako trenirati agente da postignu dobre rezultate tako da im zadamo funkciju nagrade koja definira željeno stanje igre i omogućimo im da inteligentno istražuju prostor pretraživanja. Uspješno smo primijenili algoritam Q-Learning u diskretnim i kontinuiranim okruženjima, ali s diskretnim akcijama.

Važno je proučiti i situacije u kojima je stanje akcije također kontinuirano, a prostor opažanja mnogo složeniji, primjerice slika zaslona igre Atari. U takvim problemima često moramo primijeniti naprednije tehnike strojnog učenja, poput neuronskih mreža, kako bismo postigli dobre rezultate. Te su naprednije teme predmet našeg nadolazećeg, naprednijeg tečaja o umjetnoj inteligenciji.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->