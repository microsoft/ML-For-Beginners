# Træn Mountain Car

[Gymnasium](https://gymnasium.farama.org/) er designet på en sådan måde, at alle miljøer har samme API, dvs. de samme metoder `reset`, `step` og `render`, samt de samme abstraktioner for **handlingsrum** og **observationsrum**. Specifikt, `reset()` returnerer `(observation, info)`, `step(action)` returnerer `(observation, reward, terminated, truncated, info)`, og rendering konfigureres via `render_mode` når der kaldes `gym.make(...)`. Derfor bør det være muligt at tilpasse de samme forstærkningslæringsalgoritmer til forskellige miljøer med minimale kodeændringer.

## Et Mountain Car-miljø

[Mountain Car-miljøet](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) indeholder en bil, der sidder fast i en dal:

<img src="../../../../translated_images/da/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Målet er at komme ud af dalen og nå flaget ved ved hvert trin at udføre en af følgende handlinger:

| Værdi | Betydning |
|---|---|
| 0 | Accelerér mod venstre |
| 1 | Accelerér ikke |
| 2 | Accelerér mod højre |

Hovedudfordringen ved dette problem er dog, at bilens motor ikke er stærk nok til at bestige bjerget i ét forsøg. Derfor er den eneste måde at lykkes på at køre frem og tilbage for at opbygge momentum.

Observationsrummet består kun af to værdier:

| Nr. | Observation  | Min. | Maks. |
|-----|--------------|-----|-----|
|  0  | Bilens position | -1.2| 0.6 |
|  1  | Bilens hastighed | -0.07 | 0.07 |

Belønningssystemet for Mountain Car er ret vanskeligt:

 * Agenten modtager en belønning på `-1` ved hvert tidstrin, indtil episoden slutter, hvilket tilskynder den til at nå flaget på så få trin som muligt (den registrerede belønningstærskel er `-110`).

Episoden slutter, når bilen når flaget ved positionen `>= 0.5` (`terminated=True`), eller når tidsgrænsen på 200 trin nås (`truncated=True`).
## Instruktioner

Tilpas vores forstærkningslæringsalgoritme til at løse Mountain Car-problemet. Start med den eksisterende [notebook.ipynb](notebook.ipynb) kode, udskift miljøet, ændr funktionerne til diskretisering af tilstande, og forsøg at få den eksisterende algoritme til at træne med minimale kodeændringer. Optimér resultatet ved at justere hyperparametrene.

> **Bemærk**: Det kan være nødvendigt at justere hyperparametrene for at få algoritmen til at konvergere. 
## Bedømmelseskriterier

| Kriterier | Fremragende | Tilstrækkeligt | Skal forbedres |
| -------- | --------- | -------- | ----------------- |
|          | Q-Learning-algoritmen er blevet tilpasset fra CartPole-eksemplet med minimale kodeændringer og kan løse opgaven med at nå flaget på under 200 trin. | En ny Q-Learning-algoritme er blevet taget fra internettet, men er veldokumenteret; eller en eksisterende algoritme er blevet tilpasset, men opnår ikke de ønskede resultater | Den studerende kunne ikke tilpasse nogen algoritme med succes, men har gjort betydelige fremskridt mod en løsning ((har implementeret diskretisering af tilstande, Q-Table-datastruktur osv.)) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->