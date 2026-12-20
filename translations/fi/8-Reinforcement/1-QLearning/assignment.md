# Realistisempi maailma

Meidän tilanteessamme Peter pystyi liikkumaan lähes väsymättä ja nälkää tuntematta. Realistisemmassa maailmassa meidän on istuttava välillä alas lepäämään ja myös ruokittava itseämme. Tehdään maailmastamme realistisempi toteuttamalla seuraavat säännöt:

1. Siirtyessään paikasta toiseen Peter menettää **energiaa** ja saa lisää **väsymystä**.
2. Peter voi saada lisää energiaa syömällä omenoita.
3. Peter voi päästä eroon väsymyksestä lepäämällä puun alla tai ruohikolla (eli siirtymällä pelilaudan ruutuun, jossa on puu tai ruohoa – vihreälle alueelle)
4. Peterin täytyy löytää susi ja tappaa se
5. Tappaakseen suden Peterillä täytyy olla riittävästi energiaa ja väsymystä, muuten hän häviää taistelun.
## Ohjeet

Käytä alkuperäistä [notebook.ipynb](notebook.ipynb) -muistikirjaa ratkaisusi lähtökohtana.

Muokkaa yllä olevaa palkkiofunktiota pelin sääntöjen mukaisesti, suorita vahvistusoppimisalgoritmi oppiaksesi parhaan strategian pelin voittamiseen ja vertaa satunnaiskävelyn tuloksia algoritmiisi sen perusteella, kuinka monta peliä voitetaan ja hävitään.

> **Huomautus**: Uudessa maailmassasi tila on monimutkaisempi, ja ihmisen sijainnin lisäksi siihen sisältyvät myös väsymys- ja energiatasot. Voit esittää tilan esimerkiksi monikkona (Board,energy,fatigue), tai määritellä tilaa varten luokan (joka voi myös periä luokan `Board`), tai jopa muokata alkuperäistä `Board` luokkaa tiedostossa [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Säilytä ratkaisussasi satunnaiskävelystrategiasta vastaava koodi ja vertaa algoritmisi tuloksia satunnaiskävelyyn lopuksi.

> **Huomautus**: Saatat joutua säätämään hyperparametreja, jotta algoritmi toimii, erityisesti epookkien määrää. Koska pelin onnistuminen (suden kanssa taisteleminen) on harvinainen tapahtuma, voit odottaa huomattavasti pidempää koulutusaikaa.
## Arviointiperusteet

| Kriteerit | Erinomainen                                                                                                                                                                                             | Tyydyttävä                                                                                                                                                                                | Parantamisen varaa                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Muistikirjassa esitellään uuden maailman säännöt, Q-Learning-algoritmi ja joitakin sanallisia selityksiä. Q-Learning parantaa tuloksia merkittävästi satunnaiskävelyyn verrattuna. | Muistikirja on esitetty, Q-Learning on toteutettu ja se parantaa tuloksia satunnaiskävelyyn verrattuna, mutta ei merkittävästi; tai muistikirjan dokumentointi on puutteellista eikä koodi ole hyvin jäsenneltyä | Maailman sääntöjä yritetään määritellä uudelleen, mutta Q-Learning-algoritmi ei toimi tai palkkiofunktiota ei ole määritelty kokonaan |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->