# Johdanto vahvistusoppimiseen ja Q-oppimiseen

![Yhteenveto vahvistusoppimisesta koneoppimisessa sketchnoten muodossa](../../../../translated_images/fi/ml-reinforcement.94024374d63348db.webp)
> Sketchnote-kuvitus: [Tomomi Imura](https://www.twitter.com/girlie_mac)

Vahvistusoppimiseen liittyy kolme tärkeää käsitettä: agentti, tilat ja kussakin tilassa käytettävissä olevat toiminnot. Suorittamalla toiminnon tietyssä tilassa agentti saa palkkion. Kuvitellaan jälleen Super Mario -tietokonepeli. Olet Mario pelitasolla ja seisot jyrkänteen reunalla. Yläpuolellasi on kolikko. Se, että olet Mario tietyssä kohdassa pelitasoa, määrittää tilasi. Yhden askeleen siirtyminen oikealle (toiminto) veisi sinut reunan yli, mikä antaisi sinulle matalan pistemäärän. Hyppynapin painaminen sen sijaan antaisi pisteen ja pitäisi sinut hengissä. Tämä on myönteinen lopputulos, josta pitäisi saada positiivinen pistemäärä.

Vahvistusoppimisen ja simulaattorin avulla (pelin)voit oppia pelaamaan peliä niin, että palkkio eli hengissä pysyminen ja mahdollisimman monen pisteen kerääminen maksimoituu.

[![Johdanto vahvistusoppimiseen](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kuuntele Dmitryn puhuvan vahvistusoppimisesta napsauttamalla yllä olevaa kuvaa

## [Ennakkokysely](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Esitiedot ja käyttöönotto

Tällä oppitunnilla kokeilemme Python-koodia. Sinun pitäisi pystyä suorittamaan oppitunnin Jupyter Notebook -koodi joko omalla tietokoneellasi tai pilvipalvelussa.

Voit avata [oppitunnin muistikirjan](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) ja käydä tämän oppitunnin läpi rakentamalla.

> **Huomautus:** Jos avaat tämän koodin pilvipalvelusta, sinun on myös noudettava [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) tiedosto, jota muistikirjan koodi käyttää. Lisää se samaan hakemistoon kuin muistikirja. Varmista, että `numpy`, `matplotlib`ja `opencv-python` on asennettu (`pip install numpy matplotlib opencv-python`)koska `rlboard.py` käyttää OpenCV:tä (`cv2`) pelilaudan piirtämiseen.

## Johdanto

Tällä oppitunnilla tutustumme maailmaan, jonka päähenkilö on **[Pietari ja susi](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, jonka innoittajana on venäläisen säveltäjän musiikillinen satu, [Sergei Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Käytämme **vahvistusoppimista** ja annamme Pietarin tutkia ympäristöään, kerätä maukkaita omenoita ja välttää suden kohtaamista.

**Vahvistusoppiminen** (VO) on oppimistekniikka, jonka avulla voimme oppia agentille optimaalisen toimintatavan **agentti** jossakin **ympäristössä** suorittamalla useita kokeita. Tämän ympäristön agentilla pitäisi olla jokin **tavoite**, jonka määrittää **palkkiofunktio**.

## Ympäristö

Yksinkertaisuuden vuoksi oletetaan, että Pietarin maailma on neliönmuotoinen pelilauta, jonka koko on `width` kertaa `height`, kuten tässä:

![Pietarin ympäristö](../../../../translated_images/fi/environment.40ba3cb66256c93f.webp)

Jokainen tämän pelilaudan ruutu voi olla jokin seuraavista:

* **maata**, jolla Pietari ja muut olennot voivat kävellä.
* **vettä**, jolla ei tietenkään voi kävellä.
* puu **puu** tai **ruohoa**, paikka, jossa voi levätä.
* omena **omena**, joka tarkoittaa jotain, jonka Pietari mielellään löytäisi ravinnokseen.
* susi **susi**, joka on vaarallinen ja jota pitäisi välttää.

Käytössä on erillinen Python-moduuli, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), joka sisältää tämän ympäristön kanssa toimivan koodin. Koska tämän koodin ymmärtäminen ei ole käsitteidemme kannalta tärkeää, tuomme moduulin käyttöön ja luomme sen avulla esimerkkipelilaudan (koodilohko 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Tämän koodin pitäisi tulostaa ympäristöstä kuva, joka muistuttaa yllä olevaa.

## Toiminnot ja toimintatapa

Esimerkissämme Pietarin tavoitteena on löytää omena ja välttää sutta sekä muita esteitä. Tätä varten hän voi yksinkertaisesti kulkea ympäriinsä, kunnes löytää omenan.

Hän voi siis valita missä tahansa kohdassa yhden seuraavista toiminnoista: ylös, alas, vasemmalle ja oikealle.

Määrittelemme nämä toiminnot sanakirjana ja yhdistämme ne vastaaviin koordinaattimuutospareihin. Esimerkiksi oikealle siirtyminen (`R`) vastaisi paria `(1,0)`. (koodilohko 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Yhteenvetona tämän tilanteen strategia ja tavoite ovat seuraavat:

- **Agenttimme**, strategia (Pietarin) määrittää niin sanottu **toimintatapa**. Toimintatapa on funktio, joka palauttaa toiminnon missä tahansa tilassa. Meidän tapauksessamme ongelman tila esitetään pelilaudalla, johon sisältyy pelaajan nykyinen sijainti.

- **Vahvistusoppimisen**, tavoitteena on lopulta oppia hyvä toimintatapa, jonka avulla ongelma voidaan ratkaista tehokkaasti. Vertailukohdaksi tarkastellaan kuitenkin yksinkertaisinta toimintatapaa, jota kutsutaan **satunnaiskävelyksi**.

## Satunnaiskävely

Ratkaistaan ongelma ensin toteuttamalla satunnaiskävelyyn perustuva strategia. Satunnaiskävelyssä valitsemme sallituista toiminnoista seuraavan satunnaisesti, kunnes saavutamme omenan (koodilohko 3).

1. Toteuta satunnaiskävely alla olevalla koodilla:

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

    Kutsun `walk` pitäisi palauttaa vastaavan reitin pituus, joka voi vaihdella ajokerroittain. 

1. Suorita kävelykoe useita kertoja (esimerkiksi 100 kertaa)ja tulosta saadut tilastot (koodilohko 4):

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

    Huomaa, että reitin keskipituus on noin 30–40 askelta, mikä on melko paljon, kun otetaan huomioon, että lähimpään omenaan on keskimäärin noin 5–6 askeleen matka.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Palkkiofunktio

Jotta toimintatapamme olisi älykkäämpi, meidän on ymmärrettävä, mitkä siirrot ovat toisia parempia. Tätä varten meidän täytyy määritellä tavoitteemme.

Tavoite voidaan määritellä **palkkiofunktion**, avulla. Se palauttaa kullekin tilalle pistemäärän. Mitä suurempi luku, sitä parempi palkkio. (koodilohko 5)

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

Palkkiofunktioissa on kiinnostavaa se, että useimmiten *saamme merkittävän palkkion vasta pelin lopussa*. Tämä tarkoittaa, että algoritmimme pitäisi jotenkin muistaa hyvät siirrot, jotka johtavat lopussa positiiviseen palkkioon, ja kasvattaa niiden merkitystä. Samoin kaikkia huonoihin tuloksiin johtavia siirtoja pitäisi välttää.

## Q-oppiminen

Tässä käsittelemämme algoritmi on nimeltään **Q-oppiminen**. Tässä algoritmissa toimintatapa määritellään funktiolla (tai tietorakenteella) nimeltään **Q-taulukko**. Se tallentaa kussakin tilassa käytettävissä olevien toimintojen hyvyyden.

Nimi Q-taulukko tulee siitä, että se on usein kätevää esittää taulukkona tai moniulotteisena taulukkona. Koska pelilautamme mitat ovat `width` kertaa `height`, voimme esittää Q-taulukon numpy-taulukkona, jonka muoto on `width` kertaa `height` kertaa `len(actions)`: (koodilohko 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Huomaa, että alustamme Q-taulukon kaikki arvot samoiksi, tässä tapauksessa arvolla 0,25. Tämä vastaa satunnaiskävelyn toimintatapaa, sillä kaikki siirrot ovat kussakin tilassa yhtä hyviä. Voimme välittää Q-taulukon `plot` funktiolle, jotta taulukko voidaan havainnollistaa pelilaudalla: `m.plot(Q)`.

![Pietarin ympäristö](../../../../translated_images/fi/env_init.04e8f26d2d60089e.webp)

Jokaisen ruudun keskellä on nuoli, joka osoittaa ensisijaisen liikkumissuunnan. Koska kaikki suunnat ovat yhtä hyviä, ruudussa näkyy piste.

Nyt meidän on suoritettava simulaatio, tutkittava ympäristöämme ja opittava parempi Q-taulukon arvojen jakauma, jonka avulla löydämme reitin omenalle paljon nopeammin.

## Q-oppimisen ydin: Bellman-yhtälö

Kun alamme liikkua, jokaiseen toimintoon liittyy palkkio. Voisimme siis teoriassa valita seuraavan toiminnon suurimman välittömän palkkion perusteella. Useimmissa tiloissa siirto ei kuitenkaan vie tavoitteeseemme eli omenan luo, joten emme voi heti päätellä, mikä suunta on parempi.

> Muista, ettei ratkaisevaa ole välitön tulos vaan lopputulos, jonka saamme simulaation päättyessä.

Jotta voimme ottaa huomioon viivästyneen palkkion, meidän on käytettävä **[dynaamisen ohjelmoinnin](https://en.wikipedia.org/wiki/Dynamic_programming)**, periaatteita, joiden avulla ongelmaa voidaan käsitellä rekursiivisesti.

Oletetaan, että olemme nyt tilassa *s*, ja haluamme siirtyä seuraavaan tilaan *s'*. Näin saamme välittömän palkkion *r(s,a)*, jonka palkkiofunktio määrittää, sekä tulevan palkkion. Jos oletamme, että Q-taulukkomme kuvaa oikein kunkin toiminnon houkuttelevuutta, valitsemme tilassa *s'* toiminnon *a* jota vastaa arvon *Q(s',a')*. suurin mahdollinen arvo. Näin ollen paras tuleva palkkio, jonka voimme saada tilassa *s* määritellään arvolla `max`<sub>a'</sub>*Q(s',a')* (maksimi lasketaan tässä kaikkien mahdollisten toimintojen yli *a'* tilassa *s'*).

Tästä saadaan **Bellmanin kaava** Q-taulukon tilan arvon laskemiseen *s*, annetulle toiminnolle *a*:

<img src="../../../../translated_images/fi/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Tässä γ on niin sanottu **diskonttokerroin** joka määrittää, kuinka paljon nykyistä palkkiota pitäisi suosia tulevaan palkkioon nähden ja päinvastoin.

## Oppimisalgoritmi

Edellä olevan yhtälön perusteella voimme nyt kirjoittaa oppimisalgoritmille pseudokoodin:

* Alusta Q-taulukko Q samoilla luvuilla kaikille tiloille ja toiminnoille
* Aseta oppimisnopeudeksi α ← 1
* Toista simulaatio monta kertaa
   1. Aloita satunnaisesta sijainnista
   1. Toista
        1. Valitse toiminto *a* tilassa *s*
        2. Suorita toiminto siirtymällä uuteen tilaan *s'*
        3. Jos kohtaamme pelin päättävän ehdon tai kokonaispalkkio on liian pieni, lopeta simulaatio  
        4. Laske palkkio *r* uudessa tilassa
        5. Päivitä Q-funktio Bellman-yhtälön mukaisesti: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Päivitä kokonaispalkkiota ja pienennä α:aa.

## Hyödyntäminen ja tutkiminen

Edellä olevassa algoritmissa emme määritelleet, miten toiminto tarkalleen valitaan vaiheessa 2.1. Jos valitsemme toiminnon satunnaisesti, tutkimme ympäristöä sattumanvaraisesti **tutkimme** ympäristöä ja kuolemme luultavasti usein sekä kuljemme alueilla, joille emme tavallisesti menisi. Vaihtoehtoinen tapa olisi **hyödyntää** jo tuntemiamme Q-taulukon arvoja ja valita näin paras toiminto (jonka Q-taulukon arvo on suurempi) tilassa *s*. Tämä kuitenkin estäisi meitä tutkimasta muita tiloja, emmekä luultavasti löytäisi optimaalista ratkaisua.

Paras tapa on siis löytää tasapaino tutkimisen ja hyödyntämisen välillä. Tämä onnistuu valitsemalla tilassa *s* toiminto todennäköisyyksillä, jotka ovat suhteessa Q-taulukon arvoihin. Alussa, kun Q-taulukon kaikki arvot ovat samoja, valinta on satunnainen. Kun opimme lisää ympäristöstämme, agentti noudattaa todennäköisemmin optimaalista reittiä mutta valitsee silti silloin tällöin tutkimattoman reitin.

## Python-toteutus

Olemme nyt valmiita toteuttamaan oppimisalgoritmin. Ennen sitä tarvitsemme myös funktion, joka muuntaa Q-taulukon mielivaltaiset luvut vastaavien toimintojen todennäköisyysvektoriksi.

1. Luo funktio `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Lisäämme muutaman `eps` alkuperäisen vektorin arvoihin, jotta vältymme nollalla jakamiselta alkuperäisessä tilanteessa, jossa vektorin kaikki komponentit ovat samoja.

Suorita oppimisalgoritmi 5000 kokeen ajan. Näitä kokeita kutsutaan myös **epookeiksi**: (koodilohko 8)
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

Kun algoritmi on suoritettu, Q-taulukon arvojen pitäisi olla päivittyneet niin, että ne kuvaavat eri toimintojen houkuttelevuutta kussakin tilassa. Voimme havainnollistaa Q-taulukkoa piirtämällä jokaiseen ruutuun vektorin, joka osoittaa haluttuun liikkumissuuntaan. Yksinkertaisuuden vuoksi piirrämme nuolenkärjen sijasta pienen ympyrän.

<img src="../../../../translated_images/fi/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Toimintatavan tarkistaminen

Koska Q-Table-taulukossa luetellaan kunkin toiminnon ”houkuttelevuus” kussakin tilassa, sen avulla on melko helppo määrittää tehokas navigointi maailmassamme. Yksinkertaisimmassa tapauksessa voimme valita toiminnon, jota vastaa Q-Table-taulukon suurin arvo: (koodilohko 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jos kokeilet yllä olevaa koodia useita kertoja, saatat huomata, että se joskus ”jumittuu”, jolloin sinun on keskeytettävä se muistikirjan STOP-painikkeella. Näin voi käydä, koska kaksi tilaa voi optimaalisen Q-arvon näkökulmasta ”osoittaa” toisiinsa, jolloin agentti päätyy liikkumaan loputtomasti näiden tilojen välillä.

## 🚀Haaste

> **Tehtävä 1:** Muokkaa `walk` -funktiota siten, että se rajoittaa polun enimmäispituuden tiettyyn askelmäärään (esimerkiksi 100), ja katso, kuinka yllä oleva koodi palauttaa tämän arvon silloin tällöin.

> **Tehtävä 2:** Muokkaa `walk` -funktiota niin, ettei se palaa paikkoihin, joissa se on jo aiemmin käynyt. Tämä estää `walk` sitä joutumasta silmukkaan, mutta agentti voi silti jäädä ”jumiin” paikkaan, josta se ei pääse pois.

## Navigointi

Parempi navigointikäytäntö olisi sellainen, jota käytimme koulutuksen aikana ja jossa yhdistyvät hyödyntäminen ja tutkiminen. Tässä käytännössä valitsemme kunkin toiminnon tietyllä todennäköisyydellä, joka on suhteessa Q-Table-taulukon arvoihin. Tämä strategia voi edelleen johtaa siihen, että agentti palaa jo tutkimaanansa sijaintiin, mutta kuten alla olevasta koodista näet, sen avulla päästään haluttuun paikkaan keskimäärin hyvin lyhyttä reittiä pitkin (muista, että `print_statistics` suorittaa simulaation 100 kertaa): (koodilohko 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Kun olet suorittanut tämän koodin, keskimääräisen polun pituuden pitäisi olla paljon aiempaa pienempi, noin 3–6.

## Oppimisprosessin tarkastelu

Kuten olemme maininneet, oppimisprosessissa tasapainotellaan tutkimisen ja ongelma-avaruuden rakenteesta saadun tiedon hyödyntämisen välillä. Olemme nähneet, että oppimisen tulokset (agentin kyky löytää lyhyt reitti tavoitteeseen) ovat parantuneet, mutta on myös kiinnostavaa tarkastella, miten keskimääräinen polun pituus muuttuu oppimisprosessin aikana:

<img src="../../../../translated_images/fi/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Oppimisen tulokset voidaan tiivistää seuraavasti:

- **Keskimääräinen polun pituus kasvaa**. Näemme tässä, että keskimääräinen polun pituus kasvaa aluksi. Tämä johtuu luultavasti siitä, että kun emme vielä tiedä ympäristöstä mitään, jäämme helposti jumiin huonoihin tiloihin, kuten veteen tai suden luo. Kun opimme lisää ja alamme hyödyntää tätä tietoa, voimme tutkia ympäristöä pidempään, mutta emme vielä tiedä kovin hyvin, missä omenat ovat.

- **Polun pituus pienenee oppimisen myötä**. Kun olemme oppineet tarpeeksi, agentin on helpompi saavuttaa tavoite, ja polun pituus alkaa pienentyä. Olemme kuitenkin edelleen valmiita tutkimaan ympäristöä, joten poikkeamme usein parhaalta reitiltä ja kokeilemme uusia vaihtoehtoja, jolloin polusta tulee optimaalista pidempi.

- **Pituus kasvaa äkillisesti**. Kaaviosta näkyy myös, että jossain vaiheessa pituus kasvoi äkillisesti. Tämä osoittaa prosessin stokastisen luonteen ja sen, että voimme joskus ”pilata” Q-Table-kertoimet korvaamalla ne uusilla arvoilla. Tätä pitäisi mieluiten vähentää pienentämällä oppimisnopeutta (esimerkiksi koulutuksen loppupuolella muutamme Q-Table-arvoja vain vähän).

Kaiken kaikkiaan on tärkeää muistaa, että oppimisprosessin onnistuminen ja laatu riippuvat merkittävästi parametreista, kuten oppimisnopeudesta, oppimisnopeuden vaimenemisesta ja diskonttauskertoimesta. Näitä kutsutaan usein **hyperparametreiksi**, erottamaan ne **parametreista**, joita optimoimme koulutuksen aikana (esimerkiksi Q-Table-kertoimista). Parhaiden hyperparametriarvojen löytämistä kutsutaan **hyperparametrien optimoinniksi**, ja se ansaitsee oman aihekokonaisuutensa.

## [Luentokysely](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Tehtävä 
[Realistisempi maailma](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->