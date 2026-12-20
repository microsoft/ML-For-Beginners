# Een realistischere wereld

In onze situatie kon Peter zich bijna zonder moe of hongerig te worden verplaatsen. In een realistischere wereld moeten we af en toe gaan zitten en uitrusten, en ook eten. Laten we onze wereld realistischer maken door de volgende regels in te voeren:

1. Door van de ene plaats naar de andere te gaan, verliest Peter **energie** en krijgt hij wat **vermoeidheid**.
2. Peter kan meer energie krijgen door appels te eten.
3. Peter kan zijn vermoeidheid kwijtraken door onder de boom of op het gras te rusten (d.w.z. door naar een vakje op het bord met een boom of gras te lopen — een groen veld)
4. Peter moet de wolf vinden en doden
5. Om de wolf te doden, moet Peter over bepaalde energie- en vermoeidheidsniveaus beschikken; anders verliest hij het gevecht.
## Instructies

Gebruik het oorspronkelijke [notebook.ipynb](notebook.ipynb) notebook als uitgangspunt voor je oplossing.

Pas de bovenstaande beloningsfunctie aan volgens de spelregels, voer het reinforcementlearning-algoritme uit om de beste strategie te leren om het spel te winnen, en vergelijk de resultaten van een willekeurige wandeling met die van je algoritme aan de hand van het aantal gewonnen en verloren spellen.

> **Opmerking**: In je nieuwe wereld is de toestand complexer en omvat deze naast de positie van de mens ook de vermoeidheids- en energieniveaus. Je kunt de toestand weergeven als een tuple (Board,energy,fatigue), of een klasse voor de toestand definiëren (je kunt die ook laten afleiden van `Board`), of zelfs de oorspronkelijke `Board` klasse in [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Houd in je oplossing de code voor de strategie van de willekeurige wandeling intact en vergelijk aan het einde de resultaten van je algoritme met die van de willekeurige wandeling.

> **Opmerking**: Mogelijk moet je de hyperparameters aanpassen om het te laten werken, met name het aantal epochs. Omdat het succes van het spel (het gevecht met de wolf) zeldzaam is, kun je rekenen op een veel langere trainingstijd.
## Beoordelingsrubriek

| Criteria | Uitstekend                                                                                                                                                                                             | Voldoende                                                                                                                                                                                | Moet worden verbeterd                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Er is een notebook met een definitie van de nieuwe wereldregels, het Q-Learning-algoritme en enkele tekstuele toelichtingen. Q-Learning verbetert de resultaten aanzienlijk ten opzichte van de willekeurige wandeling. | Er is een notebook, Q-Learning is geïmplementeerd en verbetert de resultaten ten opzichte van de willekeurige wandeling, maar niet aanzienlijk; of de notebook is slecht gedocumenteerd en de code is niet goed gestructureerd | Er is een poging gedaan om de wereldregels opnieuw te definiëren, maar het Q-Learning-algoritme werkt niet of de beloningsfunctie is niet volledig gedefinieerd |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->