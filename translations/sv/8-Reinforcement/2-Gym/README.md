# CartPole-skating

Problemet som vi löste i föregående lektion kan verka som ett leksaksproblem, som inte riktigt går att tillämpa på verkliga situationer. Så är inte fallet, eftersom många verkliga problem också har samma upplägg – däribland att spela schack eller Go. De liknar varandra eftersom vi också har ett bräde med givna regler och ett **diskret tillstånd**.

## [Frågesport före lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introduktion

I den här lektionen tillämpar vi samma principer för Q-Learning på ett problem med **kontinuerligt tillstånd**, det vill säga ett tillstånd som anges av ett eller flera reella tal. Vi ska behandla följande problem:

> **Problem**: Om Peter vill fly från vargen måste han kunna röra sig snabbare. Vi ska se hur Peter kan lära sig att åka skridskor och i synnerhet att hålla balansen med hjälp av Q-Learning.

![Den stora flykten!](../../../../translated_images/sv/escape.18862db9930337e3.webp)

> Peter och hans vänner kommer på ett kreativt sätt att fly från vargen! Bild av [Jen Looper](https://twitter.com/jenlooper)

Vi använder en förenklad version av balansproblemet, som kallas **CartPole** problem. I CartPole-världen har vi en horisontell skena som kan röra sig åt vänster eller höger, och målet är att balansera en lodrät stång ovanpå skenan.

<img alt="a cartpole" src="../../../../translated_images/sv/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Förkunskaper

I den här lektionen använder vi **Gymnasium** (den underhållna efterföljaren till det äldre OpenAI Gym) för att simulera olika **miljöer**. Du kan köra koden i den här lektionen lokalt (till exempel i Visual Studio Code eller Jupyter Notebook), i så fall öppnar det att skapa en miljö med `render_mode="human"` simuleringen i ett nytt fönster. Om du kör i en miljö utan grafiskt gränssnitt, till exempel i molnet, utelämnar du `render_mode` under träningen eller använder `render_mode="rgb_array"` för att fånga bildrutor som bilder.

## Gymnasium

I föregående lektion angavs spelets regler och tillstånd av `Board` klassen som vi definierade själva. Här använder vi en särskild **simuleringsmiljö**, som simulerar fysiken bakom balansstången. Ett av de mest populära simuleringsbiblioteken för träning av algoritmer för förstärkningsinlärning är [Gymnasium](https://gymnasium.farama.org/), som underhålls av [Farama Foundation](https://farama.org/). Med Gymnasium kan vi skapa olika **miljöer**, för allt från klassiska kontrollproblem som CartPole till Atari-spel.

> **Obs!**: Du kan utforska andra klassiska kontrollmiljöer i [Gymnasiums dokumentation](https://gymnasium.farama.org/environments/classic_control/).

Först installerar vi Gymnasium (inklusive `classic-control` tillägget för rendering av CartPole) och importerar de bibliotek som behövs (kodblock 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Övning – initiera en CartPole-miljö

För att arbeta med ett balansproblem med CartPole behöver vi initiera motsvarande miljö. Varje miljö har ett:

- **Observationsutrymme** som definierar strukturen på den information vi får från miljön. I CartPole-problemet får vi stångens position, hastighet och några andra värden.

- **Åtgärdsutrymme** som definierar möjliga åtgärder. I vårt fall är åtgärdsutrymmet diskret och består av två åtgärder – **vänster** och **höger**. (kodblock 2)

1. För att initiera miljön med ett lokalt visningsfönster skickar du `render_mode="human"` till `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

För att se hur miljön fungerar kör vi en kort simulering med 100 steg. Vid varje steg anger vi en av åtgärderna som ska utföras – i den här simuleringen väljer vi en åtgärd slumpmässigt från `action_space`. 

1. Kör koden nedan och se vad resultatet blir. Eftersom miljön skapades med `render_mode="human"`, återger Gymnasium automatiskt varje steg – du behöver inte anropa `env.render()` manuellt. Återställ miljön när ett avsnitt tar slut (`terminated or truncated`).

    ✅ Kom ihåg att det är bäst att köra den här koden med en lokal Python-installation! (kodblock 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Du bör se något som liknar den här bilden:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Under simuleringen behöver vi hämta observationer för att avgöra hur vi ska agera. I Gymnasium `reset()` returnerar `(observation, info)`, och `step()` returnerar fem värden: aktuella observationer, en belöning, en `terminated` flagga (som anger om stången föll eller vagnen hamnade utanför gränserna), en `truncated` flagga (som anger om avsnittet nådde det maximala antalet steg)samt en `info` ordbok. Ett avsnitt avslutas när antingen `terminated` eller `truncated` är `True`: (kodblock 4)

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

    Du bör se något i stil med detta i anteckningsbokens utdata:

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

    Observationsvektorn som returneras vid varje simuleringssteg innehåller följande värden:
    - Vagnens position
    - Vagnens hastighet
    - Stångens vinkel
    - Stångens rotationshastighet

1. Hämta minimivärdet och maximivärdet för dessa tal: (kodblock 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Du kanske också märker att belöningsvärdet vid varje simuleringssteg alltid är 1. Det beror på att målet är att överleva så länge som möjligt, det vill säga hålla stången någorlunda lodrät så länge som möjligt.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretisering av tillstånd

I Q-Learning behöver vi skapa en Q-Table som anger vad vi ska göra i varje tillstånd. För att kunna göra det måste tillståndet vara **diskret**, mer exakt bör det innehålla ett ändligt antal diskreta värden. Därför behöver vi på något sätt **diskretisera** våra observationer och avbilda dem till en ändlig mängd tillstånd.

Det finns några olika sätt att göra det på:

- **Dela upp i intervall**. Om vi känner till intervallet för ett visst värde kan vi dela upp intervallet i ett antal **intervall**, och sedan ersätta värdet med numret på det intervall det tillhör. Det går att göra med numpy-metoden [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . I så fall vet vi exakt hur stort tillståndet är, eftersom det beror på antalet intervall vi väljer för diskretiseringen.
  
✅ Vi kan använda linjär interpolation för att omvandla värden till ett visst ändligt intervall (säg från -20 till 20), och sedan omvandla talen till heltal genom avrundning. Det ger oss lite mindre kontroll över tillståndets storlek, särskilt om vi inte känner till de exakta intervallen för indatavärdena. I vårt fall saknar till exempel 2 av 4 värden övre/och nedre gränser, vilket kan leda till ett oändligt antal tillstånd.

I vårt exempel använder vi den andra metoden. Som du kanske märker senare ligger värdena sällan utanför vissa ändliga intervall, trots att det saknas övre/och nedre gränser. Därför kommer tillstånd med extrema värden att vara mycket ovanliga.

1. Här är funktionen som hämtar observationen från vår modell och skapar en tupel med fyra heltalsvärden: (kodblock 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Vi utforskar också en annan diskretiseringsmetod med intervall: (kodblock 7)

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

1. Nu kör vi en kort simulering och observerar dessa diskreta miljövärden. Prova gärna både `discretize` och `discretize_bins` och se om det blir någon skillnad.

    ✅ discretize_bins returnerar intervallets nummer, som börjar på 0. Därför returneras ett tal från mitten av intervallet för indatavärden nära 0 (10). I discretize tog vi inte hänsyn till utdataintervallet och tillät negativa värden. Därför förskjuts inte tillståndsvärdena, och 0 motsvarar 0. (kodblock 8)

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

    ✅ Eftersom vi utelämnar `render_mode`körs simuleringen i bakgrunden utan grafiskt gränssnitt och utan att öppna ett fönster, vilket går mycket snabbare. Skicka `render_mode="human"` till `gym.make` om du vill se hur den körs. Vi använder det här läget utan grafiskt gränssnitt i vår Q-Learning-träningsloop.

## Q-Table-strukturen

I föregående lektion var tillståndet ett enkelt par tal mellan 0 och 8, och därför var det praktiskt att representera Q-Table med en numpy-tensor med formen 8x8x2. Om vi använder intervallsdiskretisering är storleken på tillståndsvektorn också känd, så vi kan använda samma metod och representera tillståndet med en matris med formen 20x20x10x10x2 (där 2 är dimensionen på åtgärdsutrymmet och de första dimensionerna motsvarar antalet intervall vi har valt för varje parameter i observationsutrymmet).

Ibland känner vi dock inte till observationsutrymmets exakta dimensioner. När vi använder funktionen `discretize` kan vi aldrig vara säkra på att vårt tillstånd håller sig inom vissa gränser, eftersom vissa ursprungliga värden saknar begränsning. Därför använder vi en något annorlunda metod och representerar Q-Table med en ordlista. 

1. Använd paret *(tillstånd, åtgärd)* som nyckel i ordlistan; värdet motsvarar Q-Table-postens värde. (kodblock 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Här definierar vi också en funktion `qvalues()`, som returnerar en lista med Q-Table-värden för ett givet tillstånd och alla möjliga åtgärder. Om posten inte finns i Q-Table returnerar vi 0 som standardvärde.

## Nu börjar vi med Q-Learning

Nu är vi redo att lära Peter att hålla balansen!

1. Först anger vi några hyperparametrar: (kodblock 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Här är `alpha` den **inlärningshastighet** som avgör i vilken utsträckning vi ska justera de aktuella Q-Table-värdena vid varje steg. I föregående lektion började vi med 1 och minskade sedan `alpha` till lägre värden under träningen. I det här exemplet håller vi den konstant för enkelhets skull, men du kan experimentera med att justera `alpha` värden senare.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Förbättra algoritmen

Vi kan också göra två förbättringar av algoritmen från föregående lektion:

- **Beräkna den genomsnittliga kumulativa belöningen**, över ett antal simuleringar. Vi skriver ut förloppet var 5 000:e avsnitt och beräknar den kumulativa belöningens medelvärde för varje fönster på 5 000 avsnitt. I Gymnasium kan `CartPole-v1`avsnitten vara upp till 500 steg långa, och den registrerade belöningströskeln är **475**.
  
- **Beräkna den högsta genomsnittliga kumulativa belöningen**, `Qmax`och spara en kopia av Q-Table som motsvarar det resultatet (`Qbest`). När du kör träningen märker du att den genomsnittliga kumulativa belöningen ibland börjar sjunka. Då vill vi behålla Q-Table-värdena som hör till den bästa modellen vi har sett under träningen.

1. Samla in alla kumulativa belöningar för varje simulering i `rewards` vektorn för att kunna rita upp dem senare. (kodblock 11)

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

Det här kan du lägga märke till i resultaten:

- **Jämförelse mellan träningsmedelvärdena och tröskelvärdet**. Under träningen utforskar vi fortfarande slumpmässigt (`1 - epsilon` av tiden) och beräknar medelvärdet över 5 000 avsnitt. Därför kan träningsmedelvärdena vara lägre än vid en girig utvärdering av den inlärda policyn. För att kontrollera om policyn når `CartPole-v1`Gymnasiums belöningströskel på **475** (av maximalt 500 steg), utvärderar du `Qbest` under 100 oberoende avsnitt utan utforskning.
  
- **Belöningen börjar sjunka**. Ibland börjar belöningen sjunka, vilket innebär att vi kan ”förstöra” redan inlärda värden i Q-Table genom att ersätta dem med värden som försämrar situationen.

Det här syns tydligare om vi ritar upp träningsförloppet.

## Rita upp träningsförloppet

Under träningen har vi samlat in det kumulativa belöningsvärdet för varje iteration i `rewards` vektorn. Så här ser den ut när vi ritar upp den mot iterationsnumret:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![råa förloppet](../../../../translated_images/sv/train_progress_raw.2adfdf2daea09c59.webp)

Utifrån den här grafen går det inte att dra några slutsatser, eftersom träningssessionernas längd varierar kraftigt på grund av den stokastiska träningsprocessens natur. För att få en bättre bild av grafen kan vi beräkna det **glidande medelvärdet** över en serie experiment, säg 100. Detta kan enkelt göras med hjälp av `np.convolve`: (kodblock 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![träningsförlopp](../../../../translated_images/sv/train_progress_runav.c71694a8fa9ab359.webp)

## Variera hyperparametrarna

För att göra inlärningen stabilare är det rimligt att justera några av våra hyperparametrar under träningen. I synnerhet:

- **För inlärningshastigheten**, `alpha`, kan vi börja med värden nära 1 och sedan fortsätta att sänka parametern. Med tiden får vi bra sannolikhetsvärden i Q-Table, och därför bör vi justera dem lite i taget i stället för att helt skriva över dem med nya värden.

- **Öka epsilon**. Vi kanske vill öka `epsilon` långsamt för att utforska mindre och utnyttja mer. Det är förmodligen rimligt att börja med ett lägre värde på `epsilon`, och gå upp till nästan 1.

> **Uppgift 1**: Prova olika värden på hyperparametrarna och se om du kan uppnå en högre kumulativ belöning. Hur nära kan du komma `CartPole-v1` belöningströskeln på 475 (max 500)?

> **Uppgift 2**: Utvärdera din tränade policy (`Qbest`) under 100 oberoende episoder (med utforskningen avstängd) och kontrollera om den genomsnittliga belöningen når `CartPole-v1` tröskeln på 475!

## Se resultatet i praktiken

Det vore intressant att faktiskt se hur den tränade modellen beter sig. Låt oss köra simuleringen och följa samma strategi för val av åtgärder som under träningen, genom att sampla enligt sannolikhetsfördelningen i Q-Table: (kodblock 13)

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

Du bör se något i stil med detta:

![en balanserande vagn med pendel](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Utmaning

> **Uppgift 3**: Här använde vi den slutliga kopian av Q-Table, som kanske inte är den bästa. Kom ihåg att vi sparade den Q-Table som presterade bäst i `Qbest` variabeln! Prova samma exempel med den Q-Table som presterade bäst genom att kopiera `Qbest` över till `Q` och se om du märker någon skillnad.

> **Uppgift 4**: Här valde vi inte den bästa åtgärden i varje steg, utan samplade i stället enligt motsvarande sannolikhetsfördelning. Skulle det vara bättre att alltid välja den bästa åtgärden, med det högsta värdet i Q-Table? Det går att göra genom att använda `np.argmax` en funktion för att hitta numret på den åtgärd som motsvarar det högsta värdet i Q-Table. Implementera den här strategin och se om den förbättrar balanseringen.

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Uppgift
[Träna en Mountain Car](assignment.md)

## Slutsats

Vi har nu lärt oss hur man tränar agenter så att de uppnår goda resultat genom att ge dem en belöningsfunktion som definierar spelets önskade tillstånd och låta dem utforska sökutrymmet på ett intelligent sätt. Vi har framgångsrikt tillämpat Q-Learning-algoritmen i både diskreta och kontinuerliga miljöer, men med diskreta åtgärder.

Det är också viktigt att studera situationer där åtgärdstillståndet är kontinuerligt och observationsutrymmet är mycket mer komplext, till exempel en bild från spelskärmen i Atari. I sådana problem behöver vi ofta använda kraftfullare maskininlärningstekniker, såsom neurala nätverk, för att uppnå goda resultat. Dessa mer avancerade ämnen behandlas i vår kommande, mer avancerade AI-kurs.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->