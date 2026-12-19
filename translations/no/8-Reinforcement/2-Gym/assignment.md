# Tren Mountain Car

[Gymnasium](https://gymnasium.farama.org/) er utformet slik at alle miljøer har det samme API-et – det vil si de samme metodene `reset`, `step` og `render`, og de samme abstraksjonene for **handlingsrom** og **observasjonsrom**. Nærmere bestemt `reset()` returnerer `(observation, info)`, `step(action)` returnerer `(observation, reward, terminated, truncated, info)`, og gjengivelsen konfigureres via `render_mode` ved kall til `gym.make(...)`. Det bør derfor være mulig å tilpasse de samme algoritmene for forsterkende læring til ulike miljøer med minimale kodeendringer.

## Et Mountain Car-miljø

[Mountain Car-miljøet](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) inneholder en bil som sitter fast i en dal:

<img src="../../../../translated_images/no/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Målet er å komme seg ut av dalen og fange flagget ved å utføre én av følgende handlinger ved hvert steg:

| Verdi | Betydning |
|---|---|
| 0 | Akselerer mot venstre |
| 1 | Ikke akselerer |
| 2 | Akselerer mot høyre |

Hovedutfordringen med dette problemet er imidlertid at bilmotoren ikke er sterk nok til å kjøre opp fjellet i ett forsøk. Den eneste måten å lykkes på er derfor å kjøre fram og tilbake for å bygge opp fart.

Observasjonsrommet består av bare to verdier:

| Nummer | Observasjon  | Min | Maks |
|-----|--------------|-----|-----|
|  0  | Bilens posisjon | -1.2| 0.6 |
|  1  | Bilens hastighet | -0.07 | 0.07 |

Belønningssystemet for Mountain Car er ganske vrient:

 * Agenten får en belønning på `-1` ved hvert tidssteg helt til episoden avsluttes, noe som oppmuntrer den til å nå flagget på så få steg som mulig (den registrerte belønningsgrensen er `-110`).

Episoden avsluttes når bilen når flagget ved posisjonen `>= 0.5` (`terminated=True`), eller når tidsgrensen på 200 steg nås (`truncated=True`).
## Instruksjoner

Tilpass algoritmen vår for forsterkende læring slik at den løser Mountain Car-problemet. Ta utgangspunkt i den eksisterende [notebook.ipynb](notebook.ipynb) koden, bytt ut miljøet, endre funksjonene for diskretisering av tilstanden, og prøv å få den eksisterende algoritmen til å trenes med minimale kodeendringer. Optimaliser resultatet ved å justere hyperparametere.

> **Merk**: Det kan være nødvendig å justere hyperparametrene for å få algoritmen til å konvergere. 
## Vurderingskriterier

| Kriterier | Fremragende | Tilfredsstillende | Trenger forbedring |
| -------- | --------- | -------- | ----------------- |
|          | Q-Learning-algoritmen er tilpasset fra CartPole-eksemplet med minimale kodeendringer, og klarer å løse problemet med å fange flagget på under 200 steg. | En ny Q-Learning-algoritme er hentet fra internett, men er godt dokumentert, eller en eksisterende algoritme er tilpasset, men oppnår ikke de ønskede resultatene | Studenten klarte ikke å ta i bruk noen algoritme på en vellykket måte, men har gjort betydelige fremskritt mot en løsning (implementerte tilstandsdiskretisering, Q-tabellens datastruktur osv.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->