# Mountain Car trainen

[Gymnasium](https://gymnasium.farama.org/) is zo ontworpen dat alle omgevingen dezelfde API bieden, d.w.z. dezelfde methoden `reset`, `step` en `render`, en dezelfde abstracties van **actieruimte** en **observatieruimte**. In het bijzonder, `reset()` retourneert `(observation, info)`, `step(action)` retourneert `(observation, reward, terminated, truncated, info)`, en renderen wordt geconfigureerd via `render_mode` bij het aanroepen van `gym.make(...)`. Het zou dus mogelijk moeten zijn om dezelfde reinforcement-learningalgoritmen aan te passen aan verschillende omgevingen met minimale codewijzigingen.

## Een Mountain Car-omgeving

[Mountain Car-omgeving](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) bevat een auto die vastzit in een dal:

<img src="../../../../translated_images/nl/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Het doel is om uit het dal te komen en de vlag te bereiken door bij elke stap een van de volgende acties uit te voeren:

| Waarde | Betekenis |
|---|---|
| 0 | Versnel naar links |
| 1 | Niet versnellen |
| 2 | Versnel naar rechts |

De belangrijkste uitdaging van dit probleem is echter dat de motor van de auto niet sterk genoeg is om in één keer de berg op te rijden. De enige manier om te slagen is daarom heen en weer te rijden om vaart op te bouwen.

De observatieruimte bestaat uit slechts twee waarden:

| Nr. | Observatie  | Min. | Max. |
|-----|--------------|-----|-----|
|  0  | Positie van de auto | -1.2| 0.6 |
|  1  | Snelheid van de auto | -0.07 | 0.07 |

Het beloningssysteem voor de Mountain Car is nogal lastig:

 * De agent ontvangt een beloning van `-1` bij elke tijdstap totdat de episode eindigt, zodat hij wordt aangemoedigd de vlag in zo weinig mogelijk stappen te bereiken (de geregistreerde beloningsdrempel is `-110`).

De episode eindigt wanneer de auto de vlag bereikt op positie `>= 0.5` (`terminated=True`), of wanneer de tijdslimiet van 200 stappen wordt bereikt (`truncated=True`).
## Instructies

Pas ons reinforcement-learningalgoritme aan om het Mountain Car-probleem op te lossen. Begin met bestaande [notebook.ipynb](notebook.ipynb) code, vervang de omgeving, wijzig de toestandsdiscretisatiefuncties en probeer het bestaande algoritme met minimale codewijzigingen te trainen. Optimaliseer het resultaat door de hyperparameters aan te passen.

> **Opmerking**: Mogelijk moeten de hyperparameters worden aangepast om het algoritme te laten convergeren. 
## Beoordelingsrubriek

| Criteria | Uitstekend | Voldoende | Verbetering nodig |
| -------- | --------- | -------- | ----------------- |
|          | Het Q-learning-algoritme is met minimale codewijzigingen succesvol aangepast aan het CartPole-voorbeeld en kan het probleem oplossen door de vlag binnen 200 stappen te bereiken. | Er is een nieuw Q-learning-algoritme van internet overgenomen, maar dit is goed gedocumenteerd; of er is een bestaand algoritme aangepast, maar dit levert niet het gewenste resultaat op | De student heeft geen enkel algoritme succesvol kunnen aanpassen, maar heeft wel aanzienlijke stappen richting een oplossing gezet (implementatie van toestandsdiscretisatie, Q-Table-gegevensstructuur, enz.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->