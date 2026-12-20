# En mer realistisk verden

I vår situasjon kunne Peter bevege seg rundt nesten uten å bli sliten eller sulten. I en mer realistisk verden må vi sette oss ned og hvile fra tid til annen, og også sørge for å få i oss mat. La oss gjøre verdenen vår mer realistisk ved å innføre følgende regler:

1. Når Peter beveger seg fra ett sted til et annet, mister han **energi** og blir litt **mer sliten**.
2. Peter kan få mer energi ved å spise epler.
3. Peter kan bli kvitt tretthet ved å hvile under treet eller på gresset (dvs. ved å gå til en rute på spillebrettet med et tre eller gress – et grønt felt)
4. Peter må finne og drepe ulven
5. For å drepe ulven må Peter ha bestemte nivåer av energi og tretthet, ellers taper han kampen.
## Instruksjoner

Bruk den opprinnelige [notebook.ipynb](notebook.ipynb) notatboken som utgangspunkt for løsningen din.

Endre belønningsfunksjonen ovenfor i samsvar med spillereglene, kjør forsterkningslæringsalgoritmen for å finne den beste strategien for å vinne spillet, og sammenlign resultatene av tilfeldig vandring med algoritmen din når det gjelder antall vunne og tapte spill.

> **Merk**: I den nye verdenen din er tilstanden mer kompleks, og omfatter i tillegg til menneskets posisjon også nivåene for tretthet og energi. Du kan velge å representere tilstanden som en tuppel (Board,energy,fatigue), eller definere en klasse for tilstanden ((det kan også være lurt å avlede den fra `Board`), eller til og med endre den opprinnelige `Board` klassen i [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

I løsningen din må du beholde koden som er ansvarlig for strategien med tilfeldig vandring, og sammenligne resultatene av algoritmen din med tilfeldig vandring til slutt.

> **Merk**: Det kan hende du må justere hyperparametere for å få det til å fungere, særlig antallet epoker. Fordi det å vinne spillet ved å (kjempe mot ulven) er en sjelden hendelse, kan du regne med betydelig lengre treningstid.
## Vurderingskriterier

| Kriterier | Fremragende                                                                                                                                                                                             | Tilfredsstillende                                                                                                                                                                                | Trenger forbedring                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | En notatbok presenteres med en definisjon av nye regler for verdenen, en Q-Learning-algoritme og noen tekstlige forklaringer. Q-Learning klarer å forbedre resultatene betydelig sammenlignet med tilfeldig vandring. | En notatbok presenteres, Q-Learning er implementert og forbedrer resultatene sammenlignet med tilfeldig vandring, men ikke betydelig; eller notatboken er dårlig dokumentert og koden er ikke godt strukturert. | Det gjøres et visst forsøk på å omdefinere reglene for verdenen, men Q-Learning-algoritmen fungerer ikke, eller belønningsfunksjonen er ikke fullstendig definert. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->