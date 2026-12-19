# CartPole-schaatsen

Het probleem dat we in de vorige les hebben opgelost, lijkt misschien een speelgoedprobleem dat niet echt toepasbaar is in praktijksituaties. Dat is niet het geval, want veel problemen uit de echte wereld volgen hetzelfde patroon, waaronder schaken en Go. Ze zijn vergelijkbaar omdat we ook een bord met vastgestelde regels hebben en een **discrete toestand**.

## [Quiz vóór de les](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Inleiding

In deze les passen we dezelfde principes van Q-Learning toe op een probleem met een **continue toestand**, oftewel een toestand die wordt weergegeven door een of meer reële getallen. We behandelen het volgende probleem:

> **Probleem**: Als Peter aan de wolf wil ontsnappen, moet hij sneller kunnen bewegen. We zullen zien hoe Peter kan leren schaatsen en daarbij met name zijn evenwicht kan bewaren met behulp van Q-Learning.

![De grote ontsnapping!](../../../../translated_images/nl/escape.18862db9930337e3.webp)

> Peter en zijn vrienden bedenken een creatieve manier om aan de wolf te ontsnappen! Afbeelding van [Jen Looper](https://twitter.com/jenlooper)

We gebruiken een vereenvoudigde versie van evenwicht bewaren, bekend als een **CartPole** probleem. In de CartPole-wereld hebben we een horizontale schuif die naar links of rechts kan bewegen. Het doel is om een verticale paal boven op de schuif in evenwicht te houden.

<img alt="a cartpole" src="../../../../translated_images/nl/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Vereisten

In deze les gebruiken we **Gymnasium** (de onderhouden opvolger van het verouderde OpenAI Gym) om verschillende **omgevingen**. Je kunt de code van deze les lokaal uitvoeren (bijvoorbeeld in Visual Studio Code of Jupyter Notebook), in dat geval opent het aanmaken van een omgeving met `render_mode="human"` de simulatie in een nieuw venster. Laat dit weg wanneer je in een headless- of cloudomgeving zonder beeldscherm werkt `render_mode` tijdens de training, of gebruik `render_mode="rgb_array"` om frames als afbeeldingen vast te leggen.

## Gymnasium

In de vorige les werden de spelregels en de toestand bepaald door de `Board` klasse die we zelf hebben gedefinieerd. Hier gebruiken we een speciale **simulatieomgeving**, die de fysica achter de evenwichtige paal simuleert. Een van de populairste simulatiebibliotheken voor het trainen van algoritmen voor reinforcement learning is [Gymnasium](https://gymnasium.farama.org/), dat wordt onderhouden door de [Farama Foundation](https://farama.org/). Met Gymnasium kunnen we verschillende **omgevingen**, maken, van klassieke besturingsproblemen zoals CartPole tot Atari-spellen.

> **Opmerking**: Je kunt andere klassieke besturingsomgevingen verkennen in de [Gymnasium-documentatie](https://gymnasium.farama.org/environments/classic_control/).

Laten we eerst Gymnasium installeren (inclusief de `classic-control` extra optie voor CartPole-weergave) en de benodigde bibliotheken importeren (codeblok 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Oefening - een CartPole-omgeving initialiseren

Om met een CartPole-evenwichtsprobleem te werken, moeten we de bijbehorende omgeving initialiseren. Elke omgeving heeft een:

- **Observatieruimte** die de structuur bepaalt van de informatie die we van de omgeving ontvangen. Bij het CartPole-probleem ontvangen we de positie van de paal, de snelheid en enkele andere waarden.

- **Actieruimte** die de mogelijke acties bepaalt. In ons geval is de actieruimte discreet en bestaat deze uit twee acties: **links** en **rechts**. (codeblok 2)

1. Geef door om de omgeving met een lokaal weergavevenster te initialiseren `render_mode="human"` aan `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Laten we een korte simulatie van 100 stappen uitvoeren om te zien hoe de omgeving werkt. Bij elke stap geven we een van de uit te voeren acties op; in deze simulatie kiezen we gewoon willekeurig een actie uit `action_space`. 

1. Voer de onderstaande code uit en kijk wat er gebeurt. Omdat de omgeving is aangemaakt met `render_mode="human"`, geeft Gymnasium elke stap automatisch weer; je hoeft dus niet handmatig `env.render()` aan te roepen. Reset de omgeving telkens wanneer een episode eindigt (`terminated or truncated`).

    ✅ Het is aan te raden deze code uit te voeren met een lokale Python-installatie! (codeblok 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Je zou iets moeten zien dat lijkt op deze afbeelding:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Tijdens de simulatie moeten we observaties ophalen om te bepalen wat we doen. In Gymnasium `reset()` geeft terug `(observation, info)`en `step()` geeft vijf waarden terug: de huidige observaties, een beloning, een `terminated` vlag (die aangeeft dat de paal is gevallen of de kar buiten de grenzen is gekomen), een `truncated` vlag (die aangeeft dat de episode de maximale staplimiet heeft bereikt)en een `info` woordenboek. Een episode eindigt zodra `terminated` of `truncated` waar is `True`: (codeblok 4)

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

    In de uitvoer van de notebook zou je ongeveer het volgende moeten zien:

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

    De observatievector die bij elke simulat stap wordt teruggegeven, bevat de volgende waarden:
    - Positie van de kar
    - Snelheid van de kar
    - Hoek van de paal
    - Rotatiesnelheid van de paal

1. Haal de minimum- en maximumwaarde van deze getallen op: (codeblok 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Je merkt misschien ook dat de beloning bij elke simulatiestap altijd 1 is. Dat komt doordat ons doel is om zo lang mogelijk te overleven, oftewel de paal zo lang mogelijk redelijk verticaal te houden.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretisatie van toestanden

Bij Q-Learning moeten we een Q-Table opbouwen die bepaalt wat we in elke toestand moeten doen. Om dat te kunnen doen, moet de toestand **discreet zijn**, of preciezer: een eindig aantal discrete waarden bevatten. Daarom moeten we onze observaties op de een of andere manier **discretiseren** en ze toewijzen aan een eindige verzameling toestanden.

Er zijn een paar manieren om dit te doen:

- **Verdelen in bins**. Als we het interval van een bepaalde waarde kennen, kunnen we dit interval verdelen in een aantal **bins**, en de waarde vervolgens vervangen door het nummer van de bin waartoe deze behoort. Dit kan met de numpy- [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) methode. In dat geval kennen we de omvang van de toestandsruimte precies, omdat die afhangt van het aantal bins dat we voor de discretisatie kiezen.
  
✅ We kunnen lineaire interpolatie gebruiken om waarden binnen een eindig interval te brengen (bijvoorbeeld van -20 tot 20), en de getallen vervolgens door afronding omzetten naar gehele getallen. Zo hebben we iets minder controle over de omvang van de toestandsruimte, vooral als we de exacte bereiken van de invoerwaarden niet kennen. In ons geval hebben 2 van de 4 waarden bijvoorbeeld geen bovengrens/ondergrens voor hun waarden, wat kan leiden tot een oneindig aantal toestanden.

In ons voorbeeld kiezen we voor de tweede aanpak. Zoals je later zult zien, vallen deze waarden ondanks de ongedefinieerde bovengrens/ondergrens zelden buiten bepaalde eindige intervallen. Toestanden met extreme waarden zullen dus zeer zeldzaam zijn.

1. Dit is de functie die de observatie van ons model omzet in een tuple met 4 gehele getallen: (codeblok 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Laten we ook een andere discretisatiemethode met bins verkennen: (codeblok 7)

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

1. Laten we nu een korte simulatie uitvoeren en de discrete omgevingswaarden bekijken. Probeer gerust zowel `discretize` als `discretize_bins` uit en kijk of er een verschil is.

    ✅ discretize_bins geeft het bin-nummer terug, dat begint bij 0. Voor invoerwaarden rond 0 geeft deze functie dus het nummer in het midden van het interval terug (10). Bij discretize hielden we geen rekening met het bereik van de uitvoerwaarden, zodat die negatief mochten zijn. De toestandswaarden zijn daardoor niet verschoven en 0 komt overeen met 0. (codeblok 8)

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

    ✅ Omdat we `render_mode`weglaten, wordt deze simulatie headless op de achtergrond uitgevoerd zonder een venster te openen, wat veel sneller is. Geef `render_mode="human"` door `gym.make` als je de uitvoering wilt bekijken. Tijdens onze Q-Learning-trainingslus gebruiken we deze headless modus.

## De structuur van de Q-Table

In onze vorige les was de toestand een eenvoudig paar getallen van 0 tot 8. Daarom konden we de Q-Table gemakkelijk weergeven als een numpy-tensor met de vorm 8x8x2. Als we discretisatie met bins gebruiken, is de grootte van onze toestandsvector ook bekend. We kunnen dus dezelfde aanpak gebruiken en de toestand weergeven als een array met de vorm 20x20x10x10x2 (waarbij 2 de dimensie van de actieruimte is en de eerste dimensies overeenkomen met het aantal bins dat we voor elk van de parameters in de observatieruimte hebben gekozen).

Soms zijn de precieze dimensies van de observatieruimte echter niet bekend. Bij de functie `discretize` kunnen we er nooit zeker van zijn dat onze toestand binnen bepaalde grenzen blijft, omdat sommige oorspronkelijke waarden geen begrenzing hebben. Daarom gebruiken we een iets andere aanpak en geven we de Q-Table weer als een woordenboek. 

1. Gebruik het paar *(toestand, actie)* als sleutel van het woordenboek; de waarde komt dan overeen met de waarde van het Q-Table-item. (codeblok 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Hier definiëren we ook een functie `qvalues()`, die voor een bepaalde toestand een lijst met Q-Table-waarden voor alle mogelijke acties teruggeeft. Als het item niet in de Q-Table voorkomt, geven we standaard 0 terug.

## Laten we beginnen met Q-Learning

Nu zijn we klaar om Peter te leren zijn evenwicht te bewaren!

1. Laten we eerst enkele hyperparameters instellen: (codeblok 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Hier `alpha` is **de leersnelheid** die bepaalt in welke mate we de huidige waarden van de Q-Table bij elke stap aanpassen. In de vorige les begonnen we met 1 en verlaagden we deze vervolgens `alpha` tot lagere waarden tijdens de training. In dit voorbeeld houden we de waarde voor de eenvoud constant; je kunt later experimenteren met het aanpassen van de `alpha` waarden.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Het algoritme verbeteren

We kunnen het algoritme uit de vorige les ook op twee manieren verbeteren:

- **De gemiddelde cumulatieve beloning berekenen**, over een aantal simulaties. We drukken elke 5000 episodes de voortgang af en berekenen de gemiddelde cumulatieve beloning over elk venster van 5000 episodes. In Gymnasium kunnen episodes `CartPole-v1`maximaal 500 stappen duren en is de geregistreerde beloningsdrempel **475**.
  
- **De maximale gemiddelde cumulatieve beloning berekenen**, `Qmax`en een kopie van de Q-Table opslaan die bij dat resultaat hoort (`Qbest`). Tijdens de training zul je merken dat de gemiddelde cumulatieve beloning soms begint te dalen. We willen de waarden van de Q-Table bewaren die horen bij het beste model dat tijdens de training is gevonden.

1. Verzamel alle cumulatieve beloningen van elke simulatie in de `rewards` vector, zodat we ze later kunnen plotten. (codeblok 11)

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

Wat je aan deze resultaten kunt opmerken:

- **De trainingsgemiddelden vergelijken met de drempel**. Tijdens de training verkennen we nog steeds willekeurig (`1 - epsilon` van de tijd) en nemen we het gemiddelde over 5000 episodes. Daardoor kunnen de trainingsgemiddelden lager zijn dan wanneer we het geleerde beleid gulzig evalueren. Controleer of het beleid de beloningsdrempel van `CartPole-v1`van **475** (binnen 500 maximale stappen)haalt door het `Qbest` gedurende 100 onafhankelijke episodes zonder exploratie te evalueren.
  
- **De beloning begint te dalen**. Soms begint de beloning te dalen. Dat betekent dat we reeds geleerde waarden in de Q-Table kunnen 'vernietigen' met waarden die de situatie verslechteren.

Deze waarneming wordt duidelijker als we de trainingsvoortgang plotten.

## De trainingsvoortgang plotten

Tijdens de training hebben we bij elke iteratie de cumulatieve beloning verzameld in een `rewards` vector. Zo ziet die eruit wanneer we deze uitzetten tegen het iteratienummer:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![ruwe voortgang](../../../../translated_images/nl/train_progress_raw.2adfdf2daea09c59.webp)

Op basis van deze grafiek is niets met zekerheid te zeggen, omdat de trainingssessies door de aard van het stochastische trainingsproces sterk in lengte variëren. Om meer uit deze grafiek te kunnen afleiden, kunnen we het **voortschrijdend gemiddelde** berekenen over een reeks experimenten, bijvoorbeeld 100. Dit kan eenvoudig met `np.convolve`: (codeblok 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![voortgang van de training](../../../../translated_images/nl/train_progress_runav.c71694a8fa9ab359.webp)

## Hyperparameters aanpassen

Om het leren stabieler te maken, is het zinvol om tijdens de training enkele hyperparameters aan te passen. In het bijzonder:

- **Voor de leersnelheid**, `alpha`, kunnen we beginnen met waarden dicht bij 1 en de parameter vervolgens steeds verder verlagen. Na verloop van tijd krijgen we goede waarschijnlijkheidswaarden in de Q-Table. Daarom moeten we die waarden slechts een beetje aanpassen en ze niet volledig overschrijven met nieuwe waarden.

- **Epsilon verhogen**. We willen mogelijk de `epsilon` geleidelijk verhogen, zodat we minder verkennen en meer benutten. Het is waarschijnlijk verstandig om met een lagere waarde van `epsilon`te beginnen en die op te voeren tot bijna 1.

> **Opdracht 1**: Experimenteer met de waarden van de hyperparameters en kijk of je een hogere cumulatieve beloning kunt behalen. Hoe dicht kun je bij de `CartPole-v1` beloningsdrempel van 475 (max. 500)?

> **Opdracht 2**: Evalueer je getrainde beleid (`Qbest`) gedurende 100 onafhankelijke episodes (met uitgeschakelde verkenning) en controleer of de gemiddelde beloning de `CartPole-v1` drempel van 475!

## Het resultaat in actie zien

Het zou interessant zijn om te zien hoe het getrainde model zich daadwerkelijk gedraagt. Laten we de simulatie uitvoeren en dezelfde strategie voor actieselectie volgen als tijdens de training: steekproeven nemen volgens de kansverdeling in de Q-Table: (codeblok 13)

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

Je zou ongeveer dit moeten zien:

![een balanceerkar met paal](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Uitdaging

> **Opdracht 3**: Hier gebruikten we de laatste kopie van de Q-Table, die mogelijk niet de beste is. Weet je nog dat we de best presterende Q-Table hebben opgeslagen in de `Qbest` variabele! Probeer hetzelfde voorbeeld met de best presterende Q-Table door die te kopiëren `Qbest` naar `Q` en kijk of je het verschil merkt.

> **Opdracht 4**: Hier selecteerden we niet bij elke stap de beste actie, maar namen we een steekproef volgens de bijbehorende kansverdeling. Zou het niet beter zijn om altijd de beste actie te selecteren, met de hoogste Q-Table-waarde? Dit kan met behulp van de `np.argmax` functie om het actienummer te vinden dat overeenkomt met de hoogste Q-Table-waarde. Implementeer deze strategie en kijk of de balans hierdoor verbetert.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Opdracht
[Een Mountain Car trainen](assignment.md)

## Conclusie

We hebben nu geleerd hoe we agents goede resultaten kunnen laten behalen door ze alleen een beloningsfunctie te geven die de gewenste toestand van het spel definieert, en ze de mogelijkheid te bieden de zoekruimte op intelligente wijze te verkennen. We hebben het Q-Learning-algoritme met succes toegepast in discrete en continue omgevingen, maar met discrete acties.

Het is ook belangrijk om situaties te bestuderen waarin de actietoestand continu is en de observatieruimte veel complexer is, zoals een afbeelding van het scherm van een Atari-spel. Voor deze problemen moeten we vaak krachtigere machinelearningtechnieken gebruiken, zoals neurale netwerken, om goede resultaten te behalen. Deze meer geavanceerde onderwerpen komen aan bod in onze aankomende, meer geavanceerde AI-cursus.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->