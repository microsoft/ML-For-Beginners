# Uvod u učenje potkrepljenjem

Učenje potkrepljenjem (RL) smatra se jednom od osnovnih paradigmi strojnog učenja, uz nadzirano i nenadzirano učenje. RL se bavi odlukama: donošenjem ispravnih odluka ili barem učenjem iz njih.

Zamislite da imate simulirano okruženje, primjerice burzu. Što se događa ako uvedete određenu regulativu? Ima li ona pozitivan ili negativan učinak? Ako se dogodi nešto negativno, morate to shvatiti kao _negativno potkrepljenje_, učiti iz toga i promijeniti smjer. Ako je ishod pozitivan, trebate graditi na tom _pozitivnom potkrepljenju_.

![Petar i vuk](../../../translated_images/hr/peter.779730f9ba3a8a8d.webp)

> Petar i njegovi prijatelji moraju pobjeći od gladnog vuka! Autor slike [Jen Looper](https://twitter.com/jenlooper)

## Regionalna tema: Petar i vuk (Rusija)

[Petar i vuk](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) glazbena je bajka koju je napisao ruski skladatelj [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Riječ je o mladom pioniru Petru, koji hrabro izlazi iz kuće na šumski proplanak kako bi potjerao vuka. U ovom ćemo odjeljku trenirati algoritme strojnog učenja koji će pomoći Petru:

- **Istraživati** okolno područje i izraditi optimalnu navigacijsku kartu
- **Naučiti** kako koristiti skejtbord i održavati ravnotežu na njemu kako bi se brže kretao.

[![Petar i vuk](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kliknite gornju sliku kako biste poslušali Prokofjevljeva Petra i vuka

## Učenje potkrepljenjem

U prethodnim ste odjeljcima vidjeli dva primjera problema strojnog učenja:

- **Nadzirano učenje**, pri kojem imamo skupove podataka s oglednim rješenjima problema koji želimo riješiti. [Klasifikacija](../4-Classification/README.md) i [regresija](../2-Regression/README.md) zadaci su nadziranog učenja.
- **Nenadzirano učenje**, pri kojem nemamo označene podatke za treniranje. Glavni primjer nenadziranog učenja jest [Klasteriranje](../5-Clustering/README.md).

U ovom ćemo vam odjeljku predstaviti novu vrstu problema učenja za koju nisu potrebni označeni podaci za treniranje. Postoji nekoliko vrsta takvih problema:

- **[Polunadzirano učenje](https://wikipedia.org/wiki/Semi-supervised_learning)**, pri kojem imamo mnogo neoznačenih podataka koji se mogu upotrijebiti za prethodno treniranje modela.
- **[Učenje potkrepljenjem](https://wikipedia.org/wiki/Reinforcement_learning)**, pri kojem agent uči kako se ponašati izvodeći pokuse u nekom simuliranom okruženju.

### Primjer – računalna igra

Pretpostavimo da želite naučiti računalo igrati igru, primjerice šah ili [Super Mario](https://wikipedia.org/wiki/Super_Mario). Da bi računalo igralo igru, potrebno je predvidjeti koji potez treba odigrati u svakom stanju igre. Iako se to može činiti kao problem klasifikacije, nije tako jer nemamo skup podataka sa stanjima i odgovarajućim radnjama. Premda možda imamo neke podatke, poput postojećih šahovskih partija ili snimki igrača koji igraju Super Mario, ti podaci vjerojatno neće obuhvaćati dovoljno velik broj mogućih stanja.

Umjesto da tražimo postojeće podatke o igrama, **učenje potkrepljenjem** (RL) temelji se na ideji da *natjeramo računalo da igra* mnogo puta i promatramo rezultat. Stoga su nam za primjenu učenja potkrepljenjem potrebne dvije stvari:

- **Okruženje** i **simulator** koji nam omogućuju da igramo igru mnogo puta. Taj bi simulator definirao sva pravila igre, kao i moguća stanja i poteze.

- **Funkcija nagrade**, koja bi nam rekla koliko smo dobro odigrali svaki potez ili partiju.

Glavna razlika između drugih vrsta strojnog učenja i RL-a jest u tome što u RL-u obično ne znamo jesmo li pobijedili ili izgubili dok ne završimo igru. Stoga ne možemo reći je li neki pojedinačni potez dobar ili nije — nagradu dobivamo tek na kraju igre. Naš je cilj osmisliti algoritme koji će nam omogućiti treniranje modela u uvjetima neizvjesnosti. Naučit ćemo o jednom algoritmu RL-a koji se zove **Q-learning**.

## Lekcije

1. [Uvod u učenje potkrepljenjem i Q-Learning](1-QLearning/README.md)
2. [Korištenje simulacijskog okruženja Gymnasium](2-Gym/README.md)

## Zasluge

„Uvod u učenje potkrepljenjem” napisao je s ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->