# Įvadas į pastiprinamąjį mokymąsi

Pastiprinamasis mokymasis (RL) laikomas viena pagrindinių mašininio mokymosi paradigmų greta prižiūrimojo ir neprižiūrimojo mokymosi. RL esmė – priimti sprendimus: priimti tinkamus sprendimus arba bent jau iš jų mokytis.

Įsivaizduokite, kad turite imituojamą aplinką, pavyzdžiui, akcijų rinką. Kas nutiktų, jei pritaikytumėte tam tikrą reguliavimą? Ar jis turėtų teigiamą, ar neigiamą poveikį? Jei nutinka kas nors neigiamo, turite tai laikyti _neigiamu pastiprinimu_, iš to mokytis ir keisti kryptį. Jei rezultatas teigiamas, turite remtis šiuo _teigiamu pastiprinimu_.

![Petras ir vilkas](../../../translated_images/lt/peter.779730f9ba3a8a8d.webp)

> Petras ir jo draugai turi pabėgti nuo alkano vilko! Vaizdas: [Jen Looper](https://twitter.com/jenlooper)

## Regioninė tema: „Petras ir vilkas“ (Rusija)

[„Petras ir vilkas“](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) yra rusų kompozitoriaus parašyta muzikinė pasaka [Sergejaus Prokofjevo](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Tai pasakojimas apie jaunąjį pionierių Petrą, kuris drąsiai išeina iš namų į miško aikštelę vytis vilko. Šiame skyriuje mokysime mašininio mokymosi algoritmus, kurie padės Petrui:

- **Tyrinėti** apylinkes ir sudaryti optimalų navigacijos žemėlapį
- **Išmokti** naudotis riedlente ir išlaikyti ant jos pusiausvyrą, kad galėtų greičiau judėti.

[![Petras ir vilkas](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir pasiklausykite Prokofjevo „Petro ir vilko“

## Pastiprinamasis mokymasis

Ankstesniuose skyriuose susipažinote su dviem mašininio mokymosi uždavinių pavyzdžiais:

- **Prižiūrimasis mokymasis**, kai turime duomenų rinkinių, kuriuose pateikiami norimo išspręsti uždavinio sprendinių pavyzdžiai. [Klasifikavimas](../4-Classification/README.md) ir [regresija](../2-Regression/README.md) yra prižiūrimojo mokymosi uždaviniai.
- **Neprižiūrimasis mokymasis**, kai neturime pažymėtų mokymo duomenų. Pagrindinis neprižiūrimojo mokymosi pavyzdys yra [Klasterizavimas](../5-Clustering/README.md).

Šiame skyriuje supažindinsime jus su naujo tipo mokymosi uždaviniu, kuriam nereikia pažymėtų mokymo duomenų. Yra keli tokių uždavinių tipai:

- **[Pusiau prižiūrimasis mokymasis](https://wikipedia.org/wiki/Semi-supervised_learning)**, kai turime daug nepažymėtų duomenų, kuriuos galima panaudoti išankstiniam modelio mokymui.
- **[Pastiprinamasis mokymasis](https://wikipedia.org/wiki/Reinforcement_learning)**, kai agentas išmoksta elgtis atlikdamas bandymus tam tikroje imituojamoje aplinkoje.

### Pavyzdys – kompiuterinis žaidimas

Tarkime, norite išmokyti kompiuterį žaisti žaidimą, pavyzdžiui, šachmatais arba [„Super Mario“](https://wikipedia.org/wiki/Super_Mario). Kad kompiuteris galėtų žaisti, turime išmokyti jį numatyti, kokį ėjimą atlikti kiekvienoje žaidimo būsenoje. Nors tai gali atrodyti kaip klasifikavimo uždavinys, taip nėra, nes neturime duomenų rinkinio su būsenomis ir atitinkamais veiksmais. Nors galime turėti tam tikrų duomenų, pavyzdžiui, ankstesnių šachmatų partijų arba įrašų, kuriuose žaidėjai žaidžia „Super Mario“, tikėtina, kad šie duomenys neapims pakankamai daug galimų būsenų.

Užuot ieškoję esamų žaidimų duomenų, **pastiprinamasis mokymasis** (RL) grindžiamas idėja *leisti kompiuteriui žaisti* daug kartų ir stebėti rezultatą. Taigi, norint taikyti pastiprinamąjį mokymąsi, reikia dviejų dalykų:

- **Aplinkos** ir **simuliatoriaus** kurie leistų žaisti daug kartų. Šis simuliatorius apibrėžtų visas žaidimo taisykles, taip pat galimas būsenas ir veiksmus.

- **Atlygio funkcijos**, kuri mums nurodytų, kaip gerai sekėsi atliekant kiekvieną ėjimą arba žaidžiant partiją.

Pagrindinis skirtumas tarp kitų mašininio mokymosi tipų ir RL yra tas, kad taikydami RL paprastai nežinome, ar laimėjome, ar pralaimėjome, kol nebaigiame žaidimo. Todėl negalime pasakyti, ar vienas konkretus ėjimas yra geras, ar ne – atlygį gauname tik žaidimo pabaigoje. Mūsų tikslas – sukurti algoritmus, kurie leistų mokyti modelį neapibrėžtomis sąlygomis. Susipažinsime su vienu RL algoritmu, vadinamu **Q-learning**.

## Pamokos

1. [Įvadas į pastiprinamąjį mokymąsi ir Q-Learning](1-QLearning/README.md)
2. [„Gymnasium“ simuliavimo aplinkos naudojimas](2-Gym/README.md)

## Padėkos

„Įvadas į pastiprinamąjį mokymąsi“ parašė ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->