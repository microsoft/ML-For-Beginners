# CartPole-skøjteløb

Problemet, vi har arbejdet med i den forrige lektion, kan virke som et legetøjsproblem, der ikke rigtig kan anvendes i virkelige situationer. Det er ikke tilfældet, for mange problemer fra den virkelige verden følger også dette mønster – herunder skak eller Go. De ligner hinanden, fordi vi også har et bræt med bestemte regler og en **diskret tilstand**.

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduktion

I denne lektion anvender vi de samme principper for Q-Learning på et problem med **kontinuerlig tilstand**, dvs. en tilstand, der angives med et eller flere reelle tal. Vi skal arbejde med følgende problem:

> **Problem**: Hvis Peter vil undslippe ulven, skal han kunne bevæge sig hurtigere. Vi vil se, hvordan Peter kan lære at stå på skøjter, især at holde balancen, ved hjælp af Q-Learning.

![Den store flugt!](../../../../translated_images/da/escape.18862db9930337e3.webp)

> Peter og hans venner er kreative for at undslippe ulven! Billede af [Jen Looper](https://twitter.com/jenlooper)

Vi bruger en forenklet version af balancering, der kaldes et **CartPole-** problem. I CartPole-verdenen har vi en vandret skinne, der kan bevæge sig til venstre eller højre, og målet er at balancere en lodret stang oven på skinnen.

<img alt="a cartpole" src="../../../../translated_images/da/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Forudsætninger

I denne lektion bruger vi **Gymnasium** (den vedligeholdte efterfølger til det gamle OpenAI Gym) til at simulere forskellige **miljøer**. Du kan køre koden fra denne lektion lokalt (f.eks. fra Visual Studio Code eller Jupyter Notebook), og i så fald vil oprettelse af et miljø med `render_mode="human"` åbne simuleringen i et nyt vindue. Når du kører i et headless- eller cloudmiljø uden en skærm, skal du udelade `render_mode` under træningen eller bruge `render_mode="rgb_array"` til at gemme billeder af rammerne.

## Gymnasium

I den forrige lektion blev spillets regler og tilstanden angivet af `Board` klassen, som vi selv definerede. Her bruger vi et særligt **simuleringsmiljø**, der simulerer fysikken bag balancering af stangen. Et af de mest populære simuleringsbiblioteker til træning af algoritmer for forstærkningslæring er [Gymnasium](https://gymnasium.farama.org/), som vedligeholdes af [Farama Foundation](https://farama.org/). Med Gymnasium kan vi oprette forskellige **miljøer**, til klassiske kontrolproblemer som CartPole og Atari-spil.

> **Bemærk**: Du kan udforske andre klassiske kontrolmiljøer i [Gymnasiums dokumentation](https://gymnasium.farama.org/environments/classic_control/).

Lad os først installere Gymnasium (inklusive `classic-control` det ekstra modul til CartPole-gengivelse) og importere de nødvendige biblioteker (kodeblok 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Øvelse – initialisér et CartPole-miljø

For at arbejde med et CartPole-balanceringsproblem skal vi initialisere det tilsvarende miljø. Hvert miljø har et:

- **observationsrum** der definerer strukturen af de oplysninger, vi modtager fra miljøet. I CartPole-problemet modtager vi stangens position, hastighed og nogle andre værdier.

- **handlingsrum** der definerer de mulige handlinger. I vores tilfælde er handlingsrummet diskret og består af to handlinger – **venstre** og **højre**. (kodeblok 2)

1. For at initialisere miljøet med et lokalt visningsvindue skal du angive `render_mode="human"` til `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

For at se, hvordan miljøet fungerer, kan vi køre en kort simulering på 100 trin. Ved hvert trin angiver vi en handling, der skal udføres – i denne simulering vælger vi blot en handling tilfældigt fra `action_space`. 

1. Kør koden nedenfor, og se, hvad der sker. Fordi miljøet blev oprettet med `render_mode="human"`, gengiver Gymnasium automatisk hvert trin – du behøver ikke at kalde `env.render()` manuelt. Nulstil miljøet, hver gang en episode slutter (`terminated or truncated`).

    ✅ Husk, at det foretrækkes at køre denne kode i en lokal Python-installation! (kodeblok 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Du bør se noget, der ligner dette billede:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Under simuleringen skal vi hente observationer for at afgøre, hvordan vi skal handle. I Gymnasium `reset()` returnerer `(observation, info)`, og `step()` returnerer fem værdier: aktuelle observationer, en belønning, et `terminated` flag (for om stangen faldt, eller vognen kørte uden for grænserne), et `truncated` flag (for om episoden nåede det maksimale antal trin)og en `info` ordbog. En episode slutter, når enten `terminated` eller `truncated` er `True`: (kodeblok 4)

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

    Du vil se noget i stil med dette i outputtet fra notebooken:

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

    Observationsvektoren, der returneres ved hvert trin i simuleringen, indeholder følgende værdier:
    - Vognens position
    - Vognens hastighed
    - Stangens vinkel
    - Stangens rotationshastighed

1. Hent mindste- og maksimumværdien for disse tal: (kodeblok 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Du vil måske også bemærke, at belønningsværdien ved hvert simuleringstrin altid er 1. Det skyldes, at vores mål er at overleve så længe som muligt, dvs. at holde stangen nogenlunde lodret i længst mulig tid.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretisering af tilstanden

I Q-Learning skal vi opbygge en Q-tabel, der angiver, hvad vi skal gøre i hver tilstand. For at kunne gøre det skal tilstanden være **diskret**, mere præcist skal den indeholde et endeligt antal diskrete værdier. Derfor skal vi på en eller anden måde **diskretisere** vores observationer og afbilde dem på et endeligt sæt tilstande.

Det kan vi gøre på flere måder:

- **Opdeling i intervaller**. Hvis vi kender intervallet for en bestemt værdi, kan vi opdele intervallet i et antal **intervaller**, og derefter erstatte værdien med nummeret på det interval, den tilhører. Det kan gøres ved hjælp af numpy- [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) metoden. I dette tilfælde kender vi tilstandens størrelse præcist, fordi den afhænger af antallet af intervaller, vi vælger til diskretiseringen.
  
✅ Vi kan bruge lineær interpolation til at føre værdierne ind i et endeligt interval (for eksempel fra -20 til 20), og derefter konvertere tallene til heltal ved at afrunde dem. Det giver os lidt mindre kontrol over tilstandens størrelse, især hvis vi ikke kender inputværdiernes nøjagtige intervaller. I vores tilfælde har 2 ud af 4 værdier for eksempel ingen øvre/eller nedre grænser, hvilket kan resultere i et uendeligt antal tilstande.

I vores eksempel vælger vi den anden tilgang. Som du måske senere vil bemærke, tager værdierne sjældent værdier uden for bestemte endelige intervaller, selvom de øvre/og nedre grænser ikke er definerede. Derfor vil tilstande med ekstreme værdier være meget sjældne.

1. Her er funktionen, der tager observationen fra vores model og producerer en tupel med 4 heltalsværdier: (kodeblok 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Lad os også undersøge en anden diskretiseringsmetode, der bruger intervaller: (kodeblok 7)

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

1. Lad os nu køre en kort simulering og se på disse diskrete miljøværdier. Prøv gerne både `discretize` og `discretize_bins` for at se, om der er forskel.

    ✅ discretize_bins returnerer intervalnummeret, som starter ved 0. For inputvariabelværdier omkring 0 returneres derfor nummeret midt i intervallet (10). I discretize tog vi ikke hensyn til intervallet for outputværdierne og lod dem være negative. Derfor forskydes tilstandsværdierne ikke, og 0 svarer til 0. (kodeblok 8)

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

    ✅ Fordi vi udelader `render_mode`, kører denne simulering headless i baggrunden uden at åbne et vindue, hvilket går meget hurtigere. Angiv `render_mode="human"` til `gym.make` hvis du vil se den køre. Vi bruger denne headless-tilstand under vores Q-Learning-træningsløkke.

## Q-tabellens struktur

I den forrige lektion var tilstanden et simpelt talpar fra 0 til 8, og derfor var det praktisk at repræsentere Q-tabellen som en numpy-tensor med formen 8x8x2. Hvis vi bruger diskretisering med intervaller, kender vi også størrelsen på tilstandsvektoren, så vi kan bruge samme tilgang og repræsentere tilstanden som et array med formen 20x20x10x10x2 (hvor 2 er dimensionen af handlingsrummet, og de første dimensioner svarer til antallet af intervaller, vi har valgt for hver parameter i observationsrummet).

Nogle gange kender vi dog ikke observationsrummets præcise dimensioner. Hvis vi bruger `discretize` funktionen, kan vi aldrig være sikre på, at vores tilstand holder sig inden for bestemte grænser, fordi nogle af de oprindelige værdier ikke er begrænsede. Derfor bruger vi en lidt anderledes tilgang og repræsenterer Q-tabellen som en ordbog. 

1. Brug parret *(tilstand, handling)* som ordbogens nøgle, og værdien svarer til indgangens værdi i Q-tabellen. (kodeblok 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Her definerer vi også en funktion `qvalues()`, som returnerer en liste over Q-tabelværdier for en given tilstand, svarende til alle mulige handlinger. Hvis indgangen ikke findes i Q-tabellen, returnerer vi 0 som standardværdi.

## Lad os begynde på Q-Learning

Nu er vi klar til at lære Peter at holde balancen!

1. Først angiver vi nogle hyperparametre: (kodeblok 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Her `alpha` er **indlæringshastigheden** der bestemmer, hvor meget vi skal justere Q-tabellens aktuelle værdier ved hvert trin. I den forrige lektion begyndte vi med 1 og reducerede derefter `alpha` til lavere værdier under træningen. I dette eksempel holder vi den konstant for enkelhedens skyld, men du kan eksperimentere med at justere `alpha` værdierne senere.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Forbedring af algoritmen

Vi kan også foretage to forbedringer af algoritmen fra den forrige lektion:

- **Beregn den gennemsnitlige kumulative belønning**, over et antal simuleringer. Vi udskriver status for hver 5000 episoder og beregner den gennemsnitlige kumulative belønning for hvert vindue på 5000 episoder. I Gymnasiums `CartPole-v1`kan episoder vare op til 500 trin, og den registrerede belønningstærskel er **475**.
  
- **Beregn den maksimale gennemsnitlige kumulative belønning**, `Qmax`, og gem en kopi af Q-tabellen, der svarer til dette resultat (`Qbest`). Når du kører træningen, vil du bemærke, at den gennemsnitlige kumulative belønning nogle gange begynder at falde. Vi vil gerne beholde de Q-tabelværdier, der svarer til den bedste model, som er observeret under træningen.

1. Saml alle kumulative belønninger fra hver simulering i `rewards` vektoren til videre visualisering. (kodeblok 11)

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

Dette kan du bemærke ud fra resultaterne:

- **Sammenligning af træningsgennemsnit med tærsklen**. Under træningen udforsker vi stadig tilfældigt (`1 - epsilon` af tiden) og beregner gennemsnittet over 5000 episoder. Derfor kan træningsgennemsnittene være lavere end ved en grådig evaluering af den indlærte politik. For at kontrollere, om politikken når `CartPole-v1`s belønningstærskel på **475** (ud af maksimalt 500 trin), skal du evaluere `Qbest` over 100 uafhængige episoder uden udforskning.
  
- **Belønningen begynder at falde**. Nogle gange begynder belønningen at falde, hvilket betyder, at vi kan »ødelægge« allerede indlærte værdier i Q-tabellen ved at erstatte dem med værdier, der gør situationen værre.

Denne observation bliver tydeligere, hvis vi afbilder træningsforløbet.

## Visualisering af træningsforløbet

Under træningen har vi samlet den kumulative belønningsværdi ved hver iteration i `rewards` vektoren. Sådan ser det ud, når vi afbilder den i forhold til iterationsnummeret:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![råt forløb](../../../../translated_images/da/train_progress_raw.2adfdf2daea09c59.webp)

Ud fra denne graf er det ikke muligt at sige noget, fordi træningssessionernes længde varierer meget på grund af den stokastiske træningsproces. For at få mere mening ud af denne graf kan vi beregne det **løbende gennemsnit** over en række eksperimenter, lad os sige 100. Dette kan nemt gøres ved hjælp af `np.convolve`: (kodeblok 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![træningsfremskridt](../../../../translated_images/da/train_progress_runav.c71694a8fa9ab359.webp)

## Variering af hyperparametre

For at gøre indlæringen mere stabil giver det mening at justere nogle af vores hyperparametre under træningen. Især:

- **For indlæringshastigheden**, `alpha`, kan vi starte med værdier tæt på 1 og derefter blive ved med at sænke parameteren. Med tiden får vi gode sandsynlighedsværdier i Q-Table, og derfor bør vi justere dem lidt i stedet for at overskrive dem helt med nye værdier.

- **Øg epsilon**. Vi vil måske gerne øge den `epsilon` langsomt for at udforske mindre og udnytte mere. Det giver sandsynligvis mening at starte med en lavere værdi af `epsilon`, og bevæge os op mod næsten 1.

> **Opgave 1**: Prøv dig frem med hyperparameterværdierne, og se, om du kan opnå en højere kumulativ belønning. Hvor tæt kan du komme på `CartPole-v1` belønningstærsklen på 475 (maks. 500)?

> **Opgave 2**: Evaluer din trænede politik (`Qbest`) over 100 uafhængige episoder (med udforskning slået fra) og kontrollér, om den gennemsnitlige belønning når `CartPole-v1` tærsklen på 475!

## Se resultatet i praksis

Det kunne være interessant rent faktisk at se, hvordan den trænede model opfører sig. Lad os køre simuleringen og følge den samme strategi for valg af handlinger som under træningen, hvor vi sampler ud fra sandsynlighedsfordelingen i Q-Table: (kodeblok 13)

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

Du skulle gerne se noget i stil med dette:

![en balancerende cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Udfordring

> **Opgave 3**: Her brugte vi den sidste kopi af Q-Table, som måske ikke er den bedste. Husk, at vi har gemt den bedst præsterende Q-Table i `Qbest` variablen! Prøv det samme eksempel med den bedst præsterende Q-Table ved at kopiere `Qbest` over til `Q` og se, om du kan mærke forskellen.

> **Opgave 4**: Her valgte vi ikke den bedste handling ved hvert trin, men samplede i stedet ud fra den tilsvarende sandsynlighedsfordeling. Ville det give mere mening altid at vælge den bedste handling, altså den med den højeste Q-Table-værdi? Det kan gøres ved at bruge `np.argmax` funktionen til at finde handlingsnummeret, der svarer til den højeste Q-Table-værdi. Implementér denne strategi, og se, om den forbedrer balanceringen.

## [Quiz efter forelæsningen](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Opgave
[Træn en Mountain Car](assignment.md)

## Konklusion

Vi har nu lært, hvordan man træner agenter til at opnå gode resultater ved blot at give dem en belønningsfunktion, der definerer spillets ønskede tilstand, og ved at give dem mulighed for intelligent at udforske søgeområdet. Vi har med succes anvendt Q-Learning-algoritmen i tilfælde med diskrete og kontinuerte miljøer, men med diskrete handlinger.

Det er også vigtigt at undersøge situationer, hvor handlingstilstanden også er kontinuert, og hvor observationsrummet er langt mere komplekst, f.eks. et billede fra skærmen i et Atari-spil. I sådanne problemer er vi ofte nødt til at bruge mere effektive maskinlæringsteknikker, såsom neurale netværk, for at opnå gode resultater. Disse mere avancerede emner behandles på vores kommende, mere avancerede AI-kursus.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->