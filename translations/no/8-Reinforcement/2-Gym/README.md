# CartPole på skøyter

Problemet vi har løst i forrige leksjon, kan virke som et leketøyproblem som ikke egentlig er relevant for virkelige situasjoner. Det stemmer ikke, for mange virkelige problemer har også dette scenariet – blant annet å spille sjakk eller Go. De ligner fordi vi også har et brett med gitte regler og en **diskret tilstand**.

## [Quiz før leksjonen](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Innledning

I denne leksjonen skal vi bruke de samme prinsippene for Q-Learning på et problem med **kontinuerlig tilstand**, det vil si en tilstand som består av ett eller flere reelle tall. Vi skal se på følgende problem:

> **Problem**: Hvis Peter vil unnslippe ulven, må han kunne bevege seg raskere. Vi skal se hvordan Peter kan lære å gå på skøyter, og særlig å holde balansen, ved hjelp av Q-Learning.

![Den store flukten!](../../../../translated_images/no/escape.18862db9930337e3.webp)

> Peter og vennene hans finner på kreative måter å unnslippe ulven på! Bilde av [Jen Looper](https://twitter.com/jenlooper)

Vi skal bruke en forenklet versjon av balansering, kjent som et **CartPole-** problem. I CartPole-verdenen har vi en horisontal vogn som kan bevege seg til venstre eller høyre, og målet er å balansere en vertikal stang oppå vognen.

<img alt="a cartpole" src="../../../../translated_images/no/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Forutsetninger

I denne leksjonen skal vi bruke **Gymnasium** (den vedlikeholdte etterfølgeren til det eldre OpenAI Gym) til å simulere ulike **miljøer**. Du kan kjøre koden i denne leksjonen lokalt (for eksempel i Visual Studio Code eller Jupyter Notebook), og da vil oppretting av et miljø med `render_mode="human"` åpne simuleringen i et nytt vindu. Når du kjører i et hodeløst miljø eller et skymiljø uten skjerm, utelater du `render_mode` under treningen eller bruker `render_mode="rgb_array"` til å ta bilder av rammer.

## Gymnasium

I forrige leksjon ble spillereglene og tilstanden gitt av `Board` klassen som vi definerte selv. Her skal vi bruke et spesielt **simuleringsmiljø**, som simulerer fysikken bak balansering av stangen. Et av de mest populære simuleringsbibliotekene for trening av forsterkningslæringsalgoritmer er [Gymnasium](https://gymnasium.farama.org/), som vedlikeholdes av [Farama Foundation](https://farama.org/). Med Gymnasium kan vi opprette ulike **miljøer**, for klassiske kontrollproblemer som CartPole og Atari-spill.

> **Merk**: Du kan utforske andre klassiske kontrollmiljøer i [Gymnasium-dokumentasjonen](https://gymnasium.farama.org/environments/classic_control/).

La oss først installere Gymnasium (inkludert `classic-control` tillegget for CartPole-gjengivelse) og importere de nødvendige bibliotekene (kodeblokk 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Øvelse – initialiser et CartPole-miljø

For å arbeide med et CartPole-balanseringsproblem må vi initialisere det tilhørende miljøet. Hvert miljø har et:

- **Observasjonsrom** som definerer strukturen til informasjonen vi mottar fra miljøet. For CartPole-problemet mottar vi stangens posisjon, hastighet og noen andre verdier.

- **Handlingsrom** som definerer mulige handlinger. I vårt tilfelle er handlingsrommet diskret og består av to handlinger – **venstre** og **høyre**. (kodeblokk 2)

1. For å initialisere miljøet med et lokalt visningsvindu, sender du `render_mode="human"` til `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

For å se hvordan miljøet fungerer, kjører vi en kort simulering på 100 trinn. Ved hvert trinn oppgir vi en handling som skal utføres – i denne simuleringen velger vi bare en handling tilfeldig fra `action_space`. 

1. Kjør koden nedenfor og se hva den fører til. Fordi miljøet ble opprettet med `render_mode="human"`, gjengir Gymnasium hvert trinn automatisk – du trenger ikke å kalle `env.render()` manuelt. Tilbakestill miljøet hver gang en episode avsluttes (`terminated or truncated`).

    ✅ Husk at det er best å kjøre denne koden med en lokal Python-installasjon! (kodeblokk 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Du bør se noe som ligner på dette bildet:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Under simuleringen må vi hente observasjoner for å avgjøre hva vi skal gjøre. I Gymnasium `reset()` returnerer `(observation, info)`og `step()` returnerer fem verdier: gjeldende observasjoner, en belønning, et `terminated` flagg (stangen falt eller vognen forlot grensene), et `truncated` flagg (episoden nådde den maksimale grensen for antall trinn)og en `info` ordbok. En episode avsluttes når enten `terminated` eller `truncated` er `True`: (kodeblokk 4)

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

    Du vil ende opp med å se noe slikt i notatblokkens utdata:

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

    Observasjonsvektoren som returneres ved hvert simuleringstrinn, inneholder følgende verdier:
    - Vognens posisjon
    - Vognens hastighet
    - Stangens vinkel
    - Stangens rotasjonshastighet

1. Hent minste og største verdi for disse tallene: (kodeblokk 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Du vil kanskje også legge merke til at belønningsverdien ved hvert simuleringstrinn alltid er 1. Det skyldes at målet vårt er å overleve så lenge som mulig, det vil si å holde stangen i en rimelig vertikal posisjon så lenge som mulig.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Diskretisering av tilstanden

I Q-Learning må vi bygge en Q-tabell som angir hva vi skal gjøre i hver tilstand. For å kunne gjøre dette må tilstanden være **diskret**, mer presist må den inneholde et endelig antall diskrete verdier. Derfor må vi på en eller annen måte **diskretisere** observasjonene våre og tilordne dem til et endelig sett med tilstander.

Det finnes noen måter å gjøre dette på:

- **Del inn i intervaller**. Hvis vi kjenner intervallet til en bestemt verdi, kan vi dele dette intervallet inn i et antall **intervaller**, og deretter erstatte verdien med nummeret på intervallet den tilhører. Dette kan gjøres ved hjelp av NumPy- [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) metoden. I så fall kjenner vi nøyaktig størrelsen på tilstandsrommet, siden den avhenger av antallet intervaller vi velger for diskretiseringen.
  
✅ Vi kan bruke lineær interpolasjon for å føre verdiene til et endelig intervall (for eksempel fra -20 til 20), og deretter konvertere tallene til heltall ved å runde dem av. Dette gir oss litt mindre kontroll over størrelsen på tilstandsrommet, særlig hvis vi ikke kjenner de nøyaktige områdene for inndataverdiene. I vårt tilfelle har for eksempel 2 av 4 verdier ingen øvre/eller nedre grenser, noe som kan føre til et uendelig antall tilstander.

I eksempelet vårt velger vi den andre tilnærmingen. Som du kanskje vil legge merke til senere, tar disse verdiene sjelden verdier utenfor bestemte endelige intervaller, selv om de øvre/og nedre grensene ikke er definert. Derfor vil tilstander med ekstreme verdier forekomme svært sjelden.

1. Her er funksjonen som henter observasjonen fra modellen vår og lager en tuppel med 4 heltallsverdier: (kodeblokk 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. La oss også utforske en annen diskretiseringsmetode som bruker intervaller: (kodeblokk 7)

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

1. La oss nå kjøre en kort simulering og se på disse diskrete miljøverdiene. Prøv gjerne både `discretize` og `discretize_bins` for å se om det er noen forskjell.

    ✅ discretize_bins returnerer nummeret på intervallet, som er nullbasert. For inndataverdier rundt 0 returnerer den derfor nummeret fra midten av intervallet (10). I discretize tok vi ikke hensyn til verdiområdet for utdataene og lot dem være negative. Dermed forskyves ikke tilstandsverdiene, og 0 tilsvarer 0. (kodeblokk 8)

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

    ✅ Siden vi utelater `render_mode`, kjører denne simuleringen hodeløst i bakgrunnen uten å åpne et vindu, noe som går mye raskere. Send `render_mode="human"` til `gym.make` hvis du vil se den kjøre. Vi skal bruke denne hodeløse modusen under treningsløkken for Q-Learning.

## Strukturen til Q-tabellen

I forrige leksjon var tilstanden et enkelt par med tall fra 0 til 8, og derfor var det praktisk å representere Q-tabellen med en NumPy-tensor med formen 8x8x2. Hvis vi bruker diskretisering med intervaller, kjenner vi også størrelsen på tilstandsvektoren. Da kan vi bruke samme tilnærming og representere tilstanden som en matrise med formen 20x20x10x10x2 (her er 2 dimensjonen til handlingsrommet, og de første dimensjonene tilsvarer antallet intervaller vi har valgt å bruke for hver av parameterne i observasjonsrommet).

Noen ganger kjenner vi imidlertid ikke de nøyaktige dimensjonene til observasjonsrommet. Når det gjelder funksjonen `discretize` er vi kanskje aldri sikre på at tilstanden holder seg innenfor bestemte grenser, fordi noen av de opprinnelige verdiene ikke er avgrenset. Derfor bruker vi en litt annen tilnærming og representerer Q-tabellen med en ordbok. 

1. Bruk paret *(tilstand,handling)* som nøkkel i ordboken, og la verdien tilsvare oppføringsverdien i Q-tabellen. (kodeblokk 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Her definerer vi også en funksjon `qvalues()`, som returnerer en liste med Q-tabellverdier for en gitt tilstand, tilsvarende alle mulige handlinger. Hvis oppføringen ikke finnes i Q-tabellen, returnerer vi 0 som standardverdi.

## La oss starte med Q-Learning

Nå er vi klare til å lære Peter å holde balansen!

1. La oss først angi noen hyperparametere: (kodeblokk 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Her er `alpha` den **læringsraten** som angir i hvilken grad vi skal justere de gjeldende verdiene i Q-tabellen ved hvert trinn. I forrige leksjon startet vi med 1 og reduserte deretter `alpha` til lavere verdier under treningen. I dette eksempelet holder vi den konstant for enkelhets skyld, men du kan eksperimentere med å justere `alpha` verdiene senere.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Forbedre algoritmen

Vi kan også gjøre to forbedringer av algoritmen fra forrige leksjon:

- **Beregn den gjennomsnittlige kumulative belønningen**, over et antall simuleringer. Vi skriver ut fremdriften hvert 5000. episode og beregner gjennomsnittet av den kumulative belønningen for hvert vindu på 5000 episoder. I Gymnasium kan `CartPole-v1`episoder vare opptil 500 trinn, og den registrerte belønningsterskelen er **475**.
  
- **Beregn den maksimale gjennomsnittlige kumulative belønningen**, `Qmax`, og lagre en kopi av Q-tabellen som tilsvarer dette resultatet (`Qbest`). Når du kjører treningen, vil du legge merke til at den gjennomsnittlige kumulative belønningen noen ganger begynner å synke. Da vil vi beholde Q-tabellverdiene som tilsvarer den beste modellen vi har sett under treningen.

1. Samle inn alle kumulative belønninger fra hver simulering i `rewards` vektoren for videre plotting. (kodeblokk 11)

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

Dette kan du legge merke til i resultatene:

- **Sammenligning av treningsgjennomsnitt med terskelen**. Under treningen utforsker vi fortsatt tilfeldig (`1 - epsilon` av tiden) og beregner gjennomsnittet over 5000 episoder. Derfor kan treningsgjennomsnittene være lavere enn når vi evaluerer den lærte policyen grådig. For å kontrollere om policyen når belønningsterskelen til `CartPole-v1`på **475** (av maksimalt 500 trinn), evaluer `Qbest` over 100 uavhengige episoder uten utforskning.
  
- **Belønningen begynner å synke**. Noen ganger begynner belønningen å synke. Det betyr at vi kan «ødelegge» allerede innlærte verdier i Q-tabellen med verdier som gjør situasjonen verre.

Dette blir tydeligere når vi plotter treningsfremgangen.

## Plotting av treningsfremgangen

Under treningen har vi samlet den kumulative belønningsverdien for hver iterasjon i `rewards` vektoren. Slik ser den ut når vi plotter den mot iterasjonsnummeret:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![rå fremdrift](../../../../translated_images/no/train_progress_raw.2adfdf2daea09c59.webp)

Ut fra denne grafen er det ikke mulig å si noe, fordi lengden på treningsøktene varierer sterkt på grunn av den stokastiske treningsprosessens natur. For å få mer mening ut av denne grafen kan vi beregne et **løpende gjennomsnitt** over en serie eksperimenter, la oss si 100. Dette kan enkelt gjøres ved hjelp av `np.convolve`: (kodeblokk 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![treningsforløp](../../../../translated_images/no/train_progress_runav.c71694a8fa9ab359.webp)

## Varierende hyperparametere

For å gjøre læringen mer stabil kan det være lurt å justere noen av hyperparametrene våre under treningen. Særlig:

- **For læringsraten**, `alpha`, kan vi starte med verdier nær 1 og deretter fortsette å senke parameteren. Etter hvert vil vi få gode sannsynlighetsverdier i Q-Table, og derfor bør vi justere dem litt, i stedet for å overskrive dem fullstendig med nye verdier.

- **Øk epsilon**. Det kan være lurt å øke `epsilon` gradvis, for å utforske mindre og utnytte mer. Det gir sannsynligvis mening å starte med en lavere verdi av `epsilon`, og øke den til nesten 1.

> **Oppgave 1**: Prøv deg fram med hyperparameterverdiene og se om du kan oppnå en høyere kumulativ belønning. Hvor nær kan du komme `CartPole-v1` belønningsterskelen på 475 (maks. 500)?

> **Oppgave 2**: Evaluer den trente policyen (`Qbest`) over 100 uavhengige episoder (med utforskning slått av) og sjekk om den gjennomsnittlige belønningen når `CartPole-v1` terskelen på 475!

## Se resultatet i praksis

Det hadde vært interessant å se hvordan den trente modellen oppfører seg. La oss kjøre simuleringen og følge den samme strategien for valg av handling som under treningen, ved å trekke i henhold til sannsynlighetsfordelingen i Q-Table: (kodeblokk 13)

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

Du bør se noe slikt:

![en balanserende vognstang](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Utfordring

> **Oppgave 3**: Her brukte vi den siste kopien av Q-Table, som kanskje ikke er den beste. Husk at vi lagret Q-Table med best ytelse i `Qbest` !! Prøv det samme eksempelet med Q-Table-en med best ytelse ved å kopiere `Qbest` over til `Q` og se om du merker forskjellen.

> **Oppgave 4**: Her valgte vi ikke den beste handlingen ved hvert steg, men trakk i stedet en handling fra den tilsvarende sannsynlighetsfordelingen. Ville det være mer fornuftig å alltid velge den beste handlingen, med den høyeste Q-Table-verdien? Dette kan gjøres ved å bruke `np.argmax` funksjonen til å finne handlingsnummeret som tilsvarer den høyeste Q-Table-verdien. Implementer denne strategien og se om den forbedrer balanseringen.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Oppgave
[Tren en Mountain Car](assignment.md)

## Konklusjon

Vi har nå lært hvordan vi kan trene agenter til å oppnå gode resultater ved bare å gi dem en belønningsfunksjon som definerer den ønskede spilltilstanden, og ved å gi dem mulighet til å utforske søkeområdet på en intelligent måte. Vi har brukt Q-Learning-algoritmen med gode resultater i både diskrete og kontinuerlige miljøer, men med diskrete handlinger.

Det er også viktig å studere situasjoner der handlingstilstanden er kontinuerlig, og der observasjonsrommet er mye mer komplekst, for eksempel et bilde av skjermen i et Atari-spill. I slike problemer må vi ofte bruke kraftigere maskinlæringsteknikker, som nevrale nettverk, for å oppnå gode resultater. Disse mer avanserte emnene er temaet for vårt kommende videregående AI-kurs.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->