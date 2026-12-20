# CartPole-luistelu

Edellisessä oppitunnissa käsittelemämme ongelma saattaa vaikuttaa leikkiongelmalta, jota ei voi oikeastaan soveltaa todellisen maailman tilanteisiin. Näin ei kuitenkaan ole, sillä monissa todellisen maailman ongelmissa on sama lähtökohta – esimerkiksi shakissa tai go-pelissä. Ne ovat samankaltaisia, koska niissäkin on pelilauta, jolla on tietyt säännöt, ja **diskreetti tila**.

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Johdanto

Tässä oppitunnissa sovellamme samoja Q-Learning-periaatteita ongelmaan, jossa on **jatkuva tila**, eli tila, joka annetaan yhdellä tai useammalla reaaliluvulla. Käsittelemme seuraavaa ongelmaa:

> **Ongelma**: Jos Peter haluaa paeta sutta, hänen täytyy pystyä liikkumaan nopeammin. Katsomme, miten Peter voi oppia luistelemaan ja erityisesti säilyttämään tasapainonsa Q-Learningin avulla.

![Suuri pako!](../../../../translated_images/fi/escape.18862db9930337e3.webp)

> Peter ja hänen ystävänsä keksivät luovia tapoja paeta sutta! Kuvan tekijä [Jen Looper](https://twitter.com/jenlooper)

Käytämme yksinkertaistettua versiota tasapainoilusta, joka tunnetaan nimellä **CartPole** -ongelma. CartPole-maailmassa on vaakasuuntainen liukukisko, joka voi liikkua vasemmalle tai oikealle. Tavoitteena on pitää pystysuora tanko tasapainossa liukukiskon päällä.

<img alt="a cartpole" src="../../../../translated_images/fi/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Esitiedot

Tässä oppitunnissa käytämme **Gymnasiumia** (vanhan OpenAI Gymin ylläpidettyä seuraajaa) erilaisten **ympäristöjen**. Voit suorittaa tämän oppitunnin koodin paikallisesti (esimerkiksi Visual Studio Codessa tai Jupyter Notebookissa), jolloin ympäristön luominen parametrilla `render_mode="human"` avaa simulaation uuteen ikkunaan. Jos käytät näyttöä vailla olevaa tai pilviympäristöä, jätä parametri pois `render_mode` koulutuksen aikana tai käytä parametria `render_mode="rgb_array"` ruutujen tallentamiseen kuvina.

## Gymnasium

Edellisessä oppitunnissa pelin säännöt ja tila määriteltiin itse tekemässämme `Board` -luokassa. Tässä käytämme erityistä **simulointiympäristöä**, joka simuloi tasapainottelevan tangon fysiikkaa. Yksi suosituimmista vahvistusoppimisalgoritmien kouluttamiseen käytettävistä simulaatiokirjastoista on [Gymnasium](https://gymnasium.farama.org/), jota ylläpitää [Farama Foundation](https://farama.org/)ympäristöjä **ympäristöistä**, klassisten ohjausongelmien, kuten CartPolen, lisäksi myös Atari-peleihin.

> **Huomautus**: Voit tutustua muihin klassisiin ohjausympäristöihin [Gymnasiumin dokumentaatiossa](https://gymnasium.farama.org/environments/classic_control/).

Asennetaan ensin Gymnasium (mukaan lukien `classic-control` CartPolen renderöintiin tarvittava lisäosa) ja tuodaan tarvittavat kirjastot (koodilohko 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Harjoitus – alusta CartPole-ympäristö

CartPole-tasapainotusongelman käsittelemiseksi meidän on alustettava vastaava ympäristö. Jokaiseen ympäristöön liittyy:

- **Havaintotila** joka määrittelee ympäristöstä saamamme tiedon rakenteen. CartPole-ongelmassa saamme tangon sijainnin, nopeuden ja joitakin muita arvoja.

- **Toimintatila** joka määrittelee mahdolliset toiminnot. Meidän tapauksessamme toimintatila on diskreetti ja koostuu kahdesta toiminnosta – **vasemmalle** ja **oikealle**. (koodilohko 2)

1. Alusta ympäristö paikalliseen näyttöikkunaan välittämällä `render_mode="human"` parametriksi `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Katsotaan, miten ympäristö toimii, suorittamalla lyhyt simulaatio 100 askeleen ajan. Jokaisella askeleella annamme suoritettavan toiminnon – tässä simulaatiossa valitsemme toiminnon satunnaisesti `action_space`. 

1. Suorita alla oleva koodi ja katso, mitä tapahtuu. Koska ympäristö luotiin parametrilla `render_mode="human"`, Gymnasium renderöi jokaisen askeleen automaattisesti, joten kutsua ei tarvitse tehdä `env.render()` erikseen. Nollaa ympäristö aina, kun jakso päättyy (`terminated or truncated`).

    ✅ Tämä koodi kannattaa suorittaa paikallisessa Python-asennuksessa! (koodilohko 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Sinun pitäisi nähdä jotakin tämän kuvan kaltaista:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Simulaation aikana meidän on saatava havaintoja, jotta voimme päättää, miten toimimme. Gymnasiumissa `reset()` palauttaa `(observation, info)`ja `step()` palauttaa viisi arvoa: nykyiset havainnot, palkkion, `terminated` lipun (joka ilmaisee, onko tanko kaatunut tai vaunu poistunut rajojen ulkopuolelle)-lipun `truncated` joka ilmaisee (onko jakso saavuttanut enimmäisaskelmäärän)sekä `info` sanakirjan. Jakso päättyy, kun joko `terminated` tai `truncated` on `True`: (koodilohko 4)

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

    Näet notebookin tulosteessa jotakin tämän kaltaista:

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

    Kunkin simulaatioaskeleen aikana palautettu havaintovektori sisältää seuraavat arvot:
    - Vaunun sijainti
    - Vaunun nopeus
    - Tangon kulma
    - Tangon pyörimisnopeus

1. Selvitetään näiden lukujen minimi- ja maksimiarvot: (koodilohko 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Saatat myös huomata, että palkkioarvo on jokaisella simulaatioaskeleella aina 1. Tämä johtuu siitä, että tavoitteena on selviytyä mahdollisimman pitkään eli pitää tanko kohtuullisen pystysuorassa asennossa mahdollisimman kauan.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Tilan diskretisointi

Q-Learningissa meidän on muodostettava Q-taulukko, joka määrittää, mitä kussakin tilassa tehdään. Jotta se onnistuisi, tilan on oltava **diskreetti**, tarkemmin sanottuna sen tulee sisältää äärellinen määrä diskreettejä arvoja. Siksi meidän on jotenkin **diskretisoitava** havaintomme ja kuvattava ne äärellisenä tilajoukkona.

Tämän voi tehdä muutamalla tavalla:

- **Jaa osaväleihin**. Jos tiedämme jonkin arvon vaihteluvälin, voimme jakaa sen useisiin **osaväleihin**, ja korvata arvon osavälin numerolla, johon se kuuluu. Tämä onnistuu numpyn [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) menetelmällä. Tässä tapauksessa tiedämme tilan koon tarkasti, sillä se riippuu diskretisointiin valitsemiemme osavälien määrästä.
  
✅ Voimme käyttää lineaarista interpolointia arvojen muuntamiseen jollekin äärelliselle välille, (esimerkiksi välille -20–20), ja muuntaa sitten luvut kokonaisluvuiksi pyöristämällä. Näin tilan kokoon voi vaikuttaa hieman vähemmän tarkasti, etenkin jos syötearvojen tarkkoja vaihteluvälejä ei tunneta. Esimerkiksi tapauksessamme kahdella neljästä arvosta ei ole ylä-/eikä alarajaa, mikä voi johtaa äärettömään tilamäärään.

Esimerkissämme käytämme toista lähestymistapaa. Kuten saatat huomata myöhemmin, vaikka ylä-/ja alarajoja ei ole määritelty, nämä arvot pysyvät harvoin tiettyjen äärellisten vaihteluvälien ulkopuolella. Siksi tilat, joiden arvot ovat ääriarvoja, ovat hyvin harvinaisia.

1. Tässä on funktio, joka ottaa malliltamme havainnon ja tuottaa neljän kokonaisluvun monikon: (koodilohko 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Tutustutaan myös toiseen osaväleihin perustuvaan diskretisointimenetelmään: (koodilohko 7)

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

1. Suoritetaan nyt lyhyt simulaatio ja tarkastellaan ympäristön diskreettejä arvoja. Kokeile vapaasti sekä `discretize` että `discretize_bins` ja katso, onko niissä eroa.

    ✅ discretize_bins palauttaa osavälin numeron, joka alkaa nollasta. Siksi se palauttaa syötemuuttujan nollan lähellä oleville arvoille välin keskikohdan numeron (10). Funktiossa discretize emme huomioineet tulosarvojen vaihteluväliä, joten ne voivat olla negatiivisia. Siksi tila-arvoja ei siirretä, ja 0 vastaa nollaa. (koodilohko 8)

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

    ✅ Koska jätämme parametrin `render_mode`pois, simulaatio suoritetaan taustalla ilman ikkunaa, mikä on paljon nopeampaa. Välitä parametri `render_mode="human"` funktiolle `gym.make` jos haluat seurata sen suorittamista. Käytämme tätä näyttöä vailla olevaa tilaa Q-Learningin koulutussilmukassa.

## Q-taulukon rakenne

Edellisessä oppitunnissamme tila oli yksinkertainen lukupari väliltä 0–8, joten Q-taulukko oli kätevää esittää numpy-taulukkona, jonka muoto oli 8x8x2. Jos käytämme osavälidiskretisointia, myös tilavektorimme koko tunnetaan, joten voimme käyttää samaa lähestymistapaa ja esittää tilan taulukkona, jonka muoto on 20x20x10x10x2 (Tässä 2 on toimintatilan ulottuvuus, ja ensimmäiset ulottuvuudet vastaavat kullekin havaintotilan parametrille valitsemiemme osavälien määrää).

Havaintotilan tarkkoja ulottuvuuksia ei kuitenkaan aina tunneta. Jos käytämme `discretize` -funktiota, emme välttämättä voi koskaan olla varmoja siitä, että tila pysyy tietyissä rajoissa, sillä joillakin alkuperäisillä arvoilla ei ole rajoja. Siksi käytämme hieman erilaista lähestymistapaa ja esitämme Q-taulukon sanakirjana. 

1. Käytä paria *(tila,toiminto)* sanakirjan avaimena, jolloin arvo vastaa Q-taulukon alkion arvoa. (koodilohko 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Määrittelemme tässä myös funktion `qvalues()`, joka palauttaa annetun tilan Q-taulukon arvojen luettelon kaikkia mahdollisia toimintoja varten. Jos alkiota ei ole Q-taulukossa, palautamme oletusarvona 0.

## Aloitetaan Q-Learning

Nyt voimme opettaa Peterin tasapainoilemaan!!

1. Asetetaan ensin hyperparametrit: (koodilohko 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Tässä `alpha` on **oppimisnopeus** , joka määrittää, kuinka paljon Q-taulukon nykyisiä arvoja säädetään kullakin askeleella. Edellisessä oppitunnissa aloitimme arvolla 1 ja pienensimme sitten `alpha` arvoja koulutuksen aikana. Tässä esimerkissä pidämme arvon yksinkertaisuuden vuoksi vakiona, mutta voit kokeilla `alpha` arvoja myöhemmin.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Algoritmin parantaminen

Voimme myös parantaa edellisen oppitunnin algoritmiamme kahdella tavalla:

- **Laske kumulatiivisen palkkion keskiarvo**, usean simulaation ajalta. Tulostamme edistymisen 5000 jakson välein ja laskemme kumulatiivisen palkkion keskiarvon kunkin 5000 jakson ikkunassa. Gymnasiumissa `CartPole-v1`jaksot voivat kestää enintään 500 askelta, ja rekisteröity palkkiokynnys on **475**.
  
- **Laske kumulatiivisen palkkion enimmäiskeskiarvo**, `Qmax`, ja tallenna tätä tulosta vastaava Q-taulukon kopio (`Qbest`). Kun suoritat koulutuksen, huomaat, että kumulatiivinen keskiarvo alkaa joskus laskea. Haluamme säilyttää koulutuksen aikana havaitun parhaan mallin arvot sisältävän Q-taulukon.

1. Kerää kaikkien simulaatioiden kumulatiiviset palkkiot muuttujaan `rewards` myöhempää kuvaajan piirtämistä varten. (koodilohko 11)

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

Näistä tuloksista voi huomata seuraavaa:

- **Koulutuksen keskiarvojen vertaaminen kynnysarvoon**. Koulutuksen aikana tutkimme edelleen satunnaisesti (`1 - epsilon` osan ajasta) ja laskemme keskiarvon 5000 jakson ajalta, joten koulutuksen keskiarvot voivat olla pienempiä kuin opitun toimintapolitiikan ahneessa arvioinnissa. Tarkista, saavuttaako toimintapolitiikka `CartPole-v1`Gymnasiumin palkkiokynnyksen, joka on **475** (enintään 500 askeleesta)arvioimalla sitä `Qbest` 100 toisistaan riippumattoman jakson ajan ilman tutkimista.
  
- **Palkkio alkaa laskea**. Palkkio alkaa joskus laskea, mikä tarkoittaa, että voimme ”tuhota” Q-taulukon jo opitut arvot arvoilla, jotka pahentavat tilannetta.

Tämä havainto näkyy selvemmin, kun koulutuksen edistyminen piirretään kuvaajaksi.

## Koulutuksen edistymisen kuvaaminen

Koulutuksen aikana keräsimme kumulatiivisen palkkion arvon jokaisella iteraatiokerralla muuttujaan `rewards` vektoriksi. Tältä se näyttää, kun piirrämme sen iteraationumeron mukaan:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![raaka edistyminen](../../../../translated_images/fi/train_progress_raw.2adfdf2daea09c59.webp)

Tästä kuvaajasta ei voi päätellä mitään, koska stokastisen koulutusprosessin luonteen vuoksi koulutuskertojen pituudet vaihtelevat suuresti. Jotta kuvaajasta saisi enemmän irti, voimme laskea **liukuvan keskiarvon** kokeiden sarjasta, esimerkiksi sadasta kokeesta. Tämä onnistuu kätevästi käyttämällä `np.convolve`: (koodilohkoa 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![koulutuksen edistyminen](../../../../translated_images/fi/train_progress_runav.c71694a8fa9ab359.webp)

## Hyperparametrien muuttaminen

Jotta oppiminen olisi vakaampaa, kannattaa muuttaa joitakin hyperparametrejamme koulutuksen aikana. Erityisesti:

- **Oppimisnopeuden**, `alpha`, voimme aloittaa lähellä arvoa 1 olevilla arvoilla ja pienentää parametria sitten jatkuvasti. Ajan myötä saamme Q-Tableen hyviä todennäköisyysarvoja, joten niitä kannattaa säätää hieman eikä korvata kokonaan uusilla arvoilla.

- **Kasvata epsilonia**. Voimme haluta kasvattaa arvoa `epsilon` hitaasti, jotta tutkimme vähemmän ja hyödynnämme enemmän. Kannattaa luultavasti aloittaa pienemmällä `epsilon`arvolla ja nostaa se lähelle yhtä.

> **Tehtävä 1**: Kokeile erilaisia hyperparametriarvoja ja katso, pystytkö saavuttamaan suuremman kumulatiivisen palkkion. Kuinka lähelle pääset `CartPole-v1` 475 pisteen palkkiorajaa (enintään 500)?

> **Tehtävä 2**: Arvioi koulutettua käytäntöäsi (`Qbest`) sadassa riippumattomassa episodissa (kun tutkiminen on poistettu käytöstä) ja tarkista, saavuttaako keskimääräinen palkkio `CartPole-v1` 475 pisteen kynnysarvon!

## Tuloksen näkeminen käytännössä

Olisi kiinnostavaa nähdä, miten koulutettu malli todella käyttäytyy. Suoritetaan simulaatio ja noudatetaan samaa toimintojen valintastrategiaa kuin koulutuksen aikana eli valitaan toiminto Q-Tablen todennäköisyysjakauman mukaisesti: (koodilohko 13)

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

Näet jotakin tämänkaltaista:

![tasapainoileva cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Haaste

> **Tehtävä 3**: Tässä käytimme Q-Tablen viimeisintä kopiota, joka ei välttämättä ole paras. Muista, että tallensimme parhaiten toimivan Q-Tablen muuttujaan `Qbest` muuttuja! Kokeile samaa esimerkkiä parhaiten toimivalla Q-Tablella kopioimalla `Qbest` muuttujaan `Q` ja katso, huomaatko eron.

> **Tehtävä 4**: Tässä emme valinneet jokaisella askeleella parasta toimintoa, vaan arvoimme toiminnon vastaavan todennäköisyysjakauman mukaan. Olisiko järkevämpää valita aina paras toiminto eli se, jolla on suurin Q-Table-arvo? Tämä onnistuu käyttämällä `np.argmax` funktiota, jolla selvitetään suurinta Q-Table-arvoa vastaavan toiminnon numero. Toteuta tämä strategia ja katso, parantaako se tasapainoilua.

## [Luennon jälkeinen tietovisa](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tehtävä
[Kouluta Mountain Car](assignment.md)

## Yhteenveto

Olemme nyt oppineet kouluttamaan agentteja saavuttamaan hyviä tuloksia antamalla niille pelin tavoitetilan määrittelevän palkkiofunktion ja mahdollisuuden tutkia hakuavaruutta älykkäästi. Olemme soveltaneet Q-Learning-algoritmia menestyksekkäästi sekä diskreeteissä että jatkuvissa ympäristöissä, joissa toiminnot ovat kuitenkin olleet diskreettejä.

On tärkeää tutkia myös tilanteita, joissa toimintatila on jatkuva ja havaintoavaruus paljon monimutkaisempi, kuten Atari-pelin ruudusta otettu kuva. Näissä ongelmissa hyvien tulosten saavuttamiseen tarvitaan usein tehokkaampia koneoppimismenetelmiä, kuten neuroverkkoja. Näitä edistyneempiä aiheita käsitellään tulevalla syventävällä tekoälykurssillamme.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->