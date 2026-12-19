# En mere realistisk verden

I vores situation kunne Peter bevæge sig rundt næsten uden at blive træt eller sulten. I en mere realistisk verden er vi nødt til at sætte os ned og hvile fra tid til anden og også sørge for at få noget at spise. Lad os gøre vores verden mere realistisk ved at implementere følgende regler:

1. Når Peter bevæger sig fra ét sted til et andet, mister han **energi** og får noget **træthed**.
2. Peter kan få mere energi ved at spise æbler.
3. Peter kan slippe af med træthed ved at hvile under træet eller på græsset (dvs. ved at gå ind på et felt på brættet med et træ eller græs – et grønt felt)
4. Peter skal finde og dræbe ulven
5. For at dræbe ulven skal Peter have bestemte niveauer af energi og træthed, ellers taber han kampen.
## Instruktioner

Brug den oprindelige [notebook.ipynb](notebook.ipynb) notebook som udgangspunkt for din løsning.

Tilpas belønningsfunktionen ovenfor efter spillets regler, kør forstærkningslæringsalgoritmen for at lære den bedste strategi til at vinde spillet, og sammenlign resultaterne af tilfældig vandring med din algoritme målt på antallet af vundne og tabte spil.

> **Bemærk**: I din nye verden er tilstanden mere kompleks og omfatter ud over personens position også niveauerne af træthed og energi. Du kan vælge at repræsentere tilstanden som en tupel (Board,energy,fatigue), eller definere en klasse for tilstanden (du kan også vælge at nedarve den fra `Board`), eller endda ændre den oprindelige `Board` klasse i [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Behold i din løsning den kode, der står for strategien med tilfældig vandring, og sammenlign resultaterne af din algoritme med tilfældig vandring til sidst.

> **Bemærk**: Du skal muligvis justere hyperparametrene for at få det til at fungere, især antallet af epoker. Da det er sjældent at vinde spillet ved at (kæmpe mod ulven) , kan du forvente en meget længere træningstid.
## Bedømmelseskriterier

| Kriterier | Fremragende                                                                                                                                                                                             | Tilstrækkeligt                                                                                                                                                                                | Skal forbedres                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Der er fremlagt en notebook med definitionen af nye verdensregler, Q-Learning-algoritmen og nogle tekstforklaringer. Q-Learning forbedrer resultaterne markant sammenlignet med tilfældig vandring. | Der er fremlagt en notebook, Q-Learning er implementeret og forbedrer resultaterne sammenlignet med tilfældig vandring, men ikke markant; eller notebooken er dårligt dokumenteret, og koden er ikke velstruktureret | Der er gjort et forsøg på at omdefinere verdens regler, men Q-Learning-algoritmen fungerer ikke, eller belønningsfunktionen er ikke fuldt defineret |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->