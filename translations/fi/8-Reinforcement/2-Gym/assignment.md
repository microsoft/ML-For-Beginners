# Harjoittele Mountain Car -ympäristössä

[Gymnasium](https://gymnasium.farama.org/) on suunniteltu siten, että kaikki ympäristöt tarjoavat saman API:n eli samat metodit `reset`, `step` ja `render`, sekä samat abstraktiot **toiminta-avaruus** ja **havaintoavaruus**. Erityisesti `reset()` palauttaa `(observation, info)`, `step(action)` palauttaa `(observation, reward, terminated, truncated, info)`, ja renderöinti määritetään parametrilla `render_mode` kutsuttaessa `gym.make(...)`. Näin ollen samoja vahvistusoppimisalgoritmeja pitäisi voida mukauttaa eri ympäristöihin pienin koodimuutoksin.

## Mountain Car -ympäristö

[Mountain Car -ympäristö](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) sisältää laaksoon jumiin jääneen auton:

<img src="../../../../translated_images/fi/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Tavoitteena on päästä pois laaksosta ja saavuttaa lippu tekemällä kullakin askeleella jokin seuraavista toimista:

| Arvo | Merkitys |
|---|---|
| 0 | Kiihdytä vasemmalle |
| 1 | Älä kiihdytä |
| 2 | Kiihdytä oikealle |

Tämän ongelman juju on kuitenkin siinä, ettei auton moottori ole tarpeeksi tehokas, jotta auto pääsisi vuoren huipulle yhdellä yrityksellä. Siksi ainoa tapa onnistua on ajaa edestakaisin vauhdin keräämiseksi.

Havaintoavaruus koostuu vain kahdesta arvosta:

| Nro | Havainto  | Min | Maks. |
|-----|--------------|-----|-----|
|  0  | Auton sijainti | -1.2| 0.6 |
|  1  | Auton nopeus | -0.07 | 0.07 |

Mountain Carin palkkiojärjestelmä on melko hankala:

 * Agentti saa palkkion `-1` jokaisella aika-askeleella jakson päättymiseen asti, mikä kannustaa sitä saavuttamaan lipun mahdollisimman vähillä askelilla (rekisteröity palkkiokynnys on `-110`).

Jakso päättyy, kun auto saavuttaa lipun sijainnissa `>= 0.5` (`terminated=True`), tai kun 200 askeleen aikaraja tulee vastaan (`truncated=True`).
## Ohjeet

Mukauta vahvistusoppimisalgoritmiamme ratkaisemaan Mountain Car -ongelma. Aloita olemassa olevasta [notebook.ipynb](notebook.ipynb) koodista, vaihda ympäristö, muuta tilan diskretointifunktioita ja yritä saada olemassa oleva algoritmi oppimaan mahdollisimman pienin koodimuutoksin. Optimoi tulosta säätämällä hyperparametreja.

> **Huomautus**: Hyperparametrien säätäminen on todennäköisesti tarpeen, jotta algoritmi konvergoi. 
## Arviointiperusteet

| Kriteerit | Erinomainen | Tyydyttävä | Parannettavaa |
| -------- | --------- | -------- | ----------------- |
|          | Q-Learning-algoritmi on mukautettu onnistuneesti CartPole-esimerkistä mahdollisimman pienin koodimuutoksin, ja sillä pystytään ratkaisemaan lipun saavuttamisen ongelma alle 200 askeleessa. | Internetistä on otettu käyttöön uusi Q-Learning-algoritmi, joka on kuitenkin dokumentoitu hyvin; tai olemassa olevaa algoritmia on mukautettu, mutta se ei saavuta haluttuja tuloksia | Opiskelija ei onnistunut ottamaan mitään algoritmia käyttöön, mutta on edennyt merkittävästi kohti ratkaisua (toteuttanut tilan diskretoinnin, Q-Table-tietorakenteen jne.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->