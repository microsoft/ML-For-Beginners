# Mountain Car aplinkos mokymas

[Gymnasium](https://gymnasium.farama.org/) sukurta taip, kad visos aplinkos teiktų tą pačią API, t. y. tuos pačius metodus `reset`, `step` ir `render`ir tas pačias **veiksmų erdvės** ir **stebėjimų erdvės**. Konkrečiai, `reset()` grąžina `(observation, info)`, `step(action)` grąžina `(observation, reward, terminated, truncated, info)`, o atvaizdavimas konfigūruojamas naudojant `render_mode` kviečiant `gym.make(...)`. Taigi turėtų būti įmanoma pritaikyti tuos pačius mokymosi pastiprinimu algoritmus skirtingoms aplinkoms, atlikus minimalius kodo pakeitimus.

## Mountain Car aplinka

[Mountain Car aplinkoje](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) yra automobilis, įstrigęs slėnyje:

<img src="../../../../translated_images/lt/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Tikslas – išvažiuoti iš slėnio ir pasiekti vėliavą, kiekviename žingsnyje atliekant vieną iš šių veiksmų:

| Reikšmė | Aprašymas |
|---|---|
| 0 | Greitėti į kairę |
| 1 | Nespartėti |
| 2 | Greitėti į dešinę |

Tačiau pagrindinis šios užduoties keblumas tas, kad automobilio variklis nėra pakankamai galingas, kad vienu bandymu įveiktų kalną. Todėl vienintelis būdas pasiekti tikslą – važiuoti pirmyn ir atgal, kad būtų sukauptas pagreitis.

Stebėjimų erdvę sudaro tik dvi reikšmės:

| Nr. | Stebėjimas  | Min. | Maks. |
|-----|--------------|-----|-----|
|  0  | Automobilio padėtis | -1.2| 0.6 |
|  1  | Automobilio greitis | -0.07 | 0.07 |

Atlygio sistema kalnų automobiliui yra gana kebli:

 * Agentas gauna atlygį, lygų `-1` kiekvienu laiko žingsniu, kol epizodas baigiasi, taip skatinamas pasiekti vėliavą per kuo mažiau žingsnių (registruota atlygio riba yra `-110`).

Epizodas baigiasi, kai automobilis pasiekia vėliavą padėtyje `>= 0.5` (`terminated=True`), arba kai pasiekiama 200 žingsnių laiko riba (`truncated=True`).
## Instrukcijos

Pritaikykite mūsų mokymosi pastiprinimu algoritmą kalnų automobilio problemai išspręsti. Pradėkite nuo esamo [notebook.ipynb](notebook.ipynb) kodo, pakeiskite aplinką, pakeiskite būsenų diskretizavimo funkcijas ir pamėginkite išmokyti esamą algoritmą atlikę kuo mažiau kodo pakeitimų. Optimizuokite rezultatą koreguodami hiperparametrus.

> **Pastaba**: Gali tekti koreguoti hiperparametrus, kad algoritmas konverguotų. 
## Vertinimo kriterijai

| Kriterijai | Puikiai | Pakankamai | Reikia tobulinti |
| -------- | --------- | -------- | ----------------- |
|          | Q-Learning algoritmas sėkmingai pritaikytas pagal CartPole pavyzdį, atlikus minimalius kodo pakeitimus, ir geba išspręsti vėliavos pasiekimo problemą per mažiau nei 200 žingsnių. | Iš interneto paimtas naujas Q-Learning algoritmas, tačiau jis gerai dokumentuotas; arba pritaikytas esamas algoritmas, bet juo nepasiekiami norimi rezultatai | Mokiniui nepavyko sėkmingai pritaikyti jokio algoritmo, tačiau jis žengė reikšmingų žingsnių sprendimo link (įgyvendino būsenų diskretizavimą, Q lentelės duomenų struktūrą ir kt.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->