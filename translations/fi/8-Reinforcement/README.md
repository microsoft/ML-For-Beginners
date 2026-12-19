# Johdanto vahvistusoppimiseen

Vahvistusoppiminen (RL) nähdään yhtenä koneoppimisen perusparadigmoista ohjatun ja ohjaamattoman oppimisen rinnalla. RL:ssä on kyse päätöksistä: oikeiden päätösten tekemisestä tai ainakin niistä oppimisesta.

Kuvittele simuloitu ympäristö, kuten osakemarkkinat. Mitä tapahtuu, jos asetat voimaan tietyn sääntelyn? Onko sillä myönteinen vai kielteinen vaikutus? Jos tapahtuu jotain kielteistä, sinun on otettava tämä _negatiivinen vahvistaminen_, opittava siitä ja muutettava suuntaa. Jos tulos on myönteinen, sinun on hyödynnettävä tätä _positiivista vahvistamista_.

![Pekka ja susi](../../../translated_images/fi/peter.779730f9ba3a8a8d.webp)

> Pekan ja hänen ystäviensä on paettava nälkäistä sutta! Kuvan tekijä [Jen Looper](https://twitter.com/jenlooper)

## Alueellinen aihe: Pekka ja susi (Venäjä)

[Pekka ja susi](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) on venäläisen säveltäjän kirjoittama musiikillinen satu [Sergei Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Se kertoo nuoresta pioneerista Pekasta, joka lähtee rohkeasti kotoaan metsänaukiolle jahtaamaan sutta. Tässä osiossa koulutamme koneoppimisalgoritmeja, jotka auttavat Pekkaa:

- **Tutkimaan** ympäristöä ja laatimaan optimaalisen navigointikartan
- **Oppimaan** käyttämään rullalautaa ja tasapainoilemaan sen päällä, jotta hän voi liikkua nopeammin.

[![Pekka ja susi](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kuuntele Prokofjevin Pekka ja susi napsauttamalla yllä olevaa kuvaa

## Vahvistusoppiminen

Edellisissä osioissa olet tutustunut kahteen koneoppimisongelmaan:

- **Ohjatussa oppimisessa**, meillä on aineistoja, jotka tarjoavat esimerkkiratkaisuja ongelmaan, jonka haluamme ratkaista. [Luokittelu](../4-Classification/README.md) ja [regressio](../2-Regression/README.md) ovat ohjatun oppimisen tehtäviä.
- **Ohjaamattomassa oppimisessa**, meillä ei ole merkittyjä opetusdata-aineistoja. Ohjaamattoman oppimisen tärkein esimerkki on [klusterointi](../5-Clustering/README.md).

Tässä osiossa esittelemme uudenlaisen oppimisongelman, joka ei edellytä merkittyjä opetusdata-aineistoja. Tällaisia ongelmia on useita tyyppejä:

- **[Puoliohjattu oppiminen](https://wikipedia.org/wiki/Semi-supervised_learning)**, jossa meillä on paljon merkitsemätöntä dataa, jota voidaan käyttää mallin esikouluttamiseen.
- **[Vahvistusoppiminen](https://wikipedia.org/wiki/Reinforcement_learning)**, jossa agentti oppii toimimaan tekemällä kokeita simuloidussa ympäristössä.

### Esimerkki – tietokonepeli

Oletetaan, että haluat opettaa tietokoneen pelaamaan peliä, kuten shakkia tai [Super Mariota](https://wikipedia.org/wiki/Super_Mario). Jotta tietokone voi pelata peliä, sen on ennustettava, mikä siirto kussakin pelitilanteessa pitäisi tehdä. Tämä saattaa vaikuttaa luokitteluongelmalta, mutta sitä se ei ole, sillä meillä ei ole aineistoa, joka sisältäisi pelitilanteita ja niitä vastaavia toimintoja. Meillä saattaa olla jonkin verran dataa, kuten aiempia shakkipartioita tai tallenteita Super Marioa pelaavista pelaajista, mutta se ei todennäköisesti kata riittävän suurta määrää mahdollisia pelitilanteita.

Sen sijaan, että etsisimme valmiita pelidataa, **vahvistusoppiminen** ((RL)) perustuu ajatukseen, että *annetaan tietokoneen pelata* monta kertaa ja tarkkaillaan tulosta. Vahvistusoppimisen soveltamiseen tarvitaan siis kaksi asiaa:

- **ympäristö** ja **simulaattori,** joiden avulla voimme pelata peliä monta kertaa. Simulaattori määrittää kaikki pelin säännöt sekä mahdolliset pelitilanteet ja toiminnot.

- **palkkiofunktio,**, joka kertoo, miten hyvin suoriuduimme kunkin siirron tai pelin aikana.

Muiden koneoppimisen tyyppien ja vahvistusoppimisen tärkein ero on se, että vahvistusoppimisessa emme yleensä tiedä, voitimmeko vai hävisimmekö, ennen kuin peli on päättynyt. Siksi emme voi sanoa, onko jokin yksittäinen siirto hyvä vai ei – saamme palkkion vasta pelin lopussa. Tavoitteenamme on suunnitella algoritmeja, joiden avulla voimme kouluttaa mallia epävarmoissa olosuhteissa. Tutustumme erääseen vahvistusoppimisalgoritmiin, jonka nimi on **Q-oppiminen**.

## Oppitunnit

1. [Johdanto vahvistusoppimiseen ja Q-oppimiseen](1-QLearning/README.md)
2. [Gymnasium-simulointiympäristön käyttäminen](2-Gym/README.md)

## Tekijät

”Johdanto vahvistusoppimiseen” on kirjoittanut ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vastuuvapauslauseke**:
Tämä asiakirja on käännetty käyttämällä tekoälypohjaista käännöspalvelua [Co-op Translator](https://github.com/Azure/co-op-translator). Vaikka pyrimme tarkkuuteen, otathan huomioon, että automaattiset käännökset saattavat sisältää virheitä tai epätarkkuuksia. Alkuperäinen asiakirja sen alkuperäiskielellä on virallinen lähde. Tärkeissä asioissa suositellaan ammattimaista ihmiskäännöstä. Emme ole vastuussa tämän käännöksen käytöstä aiheutuvista väärinymmärryksistä tai tulkinnoista.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->