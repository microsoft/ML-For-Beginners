# Träna Mountain Car

[Gymnasium](https://gymnasium.farama.org/) har utformats så att alla miljöer tillhandahåller samma API, dvs. samma metoder `reset`, `step` och `render`, och samma abstraktioner för **handlingsutrymme** och **observationsutrymme**. Mer specifikt `reset()` returnerar `(observation, info)`, `step(action)` returnerar `(observation, reward, terminated, truncated, info)`, och rendering konfigureras via `render_mode` när `gym.make(...)`. Därför bör det vara möjligt att anpassa samma förstärkningsinlärningsalgoritmer till olika miljöer med minimala kodändringar.

## En Mountain Car-miljö

[Mountain Car-miljön](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) innehåller en bil som sitter fast i en dal:

<img src="../../../../translated_images/sv/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

Målet är att ta sig ut ur dalen och nå flaggan genom att vid varje steg utföra en av följande åtgärder:

| Värde | Betydelse |
|---|---|
| 0 | Accelerera åt vänster |
| 1 | Accelerera inte |
| 2 | Accelerera åt höger |

Det största problemet med den här uppgiften är dock att bilens motor inte är tillräckligt stark för att ta sig uppför berget i ett enda försök. Därför är det enda sättet att lyckas att köra fram och tillbaka för att bygga upp rörelsemängd.

Observationsutrymmet består av endast två värden:

| Nr | Observation  | Min | Max |
|-----|--------------|-----|-----|
|  0  | Bilens position | -1.2| 0.6 |
|  1  | Bilens hastighet | -0.07 | 0.07 |

Belöningssystemet för Mountain Car är ganska klurigt:

 * Agenten får en belöning på `-1` vid varje tidssteg tills episoden avslutas, vilket uppmuntrar den att nå flaggan på så få steg som möjligt (den registrerade belöningströskeln är `-110`).

Episoden avslutas när bilen når flaggan vid position `>= 0.5` (`terminated=True`), eller när tidsgränsen på 200 steg har nåtts (`truncated=True`).
## Instruktioner

Anpassa vår förstärkningsinlärningsalgoritm för att lösa Mountain Car-problemet. Börja med den befintliga [notebook.ipynb](notebook.ipynb) koden, byt ut miljön, ändra funktionerna för tillståndsdiskretisering och försök få den befintliga algoritmen att tränas med minimala kodändringar. Optimera resultatet genom att justera hyperparametrarna.

> **Obs**: Hyperparametrarna kan behöva justeras för att få algoritmen att konvergera. 
## Bedömningsmatris

| Kriterier | Utmärkt | Godtagbart | Behöver förbättras |
| -------- | --------- | -------- | ----------------- |
|          | Q-learning-algoritmen har anpassats framgångsrikt från CartPole-exemplet med minimala kodändringar och kan lösa uppgiften att fånga flaggan på under 200 steg. | En ny Q-learning-algoritm har hämtats från internet och dokumenterats väl, eller så har en befintlig algoritm anpassats men når inte önskat resultat | Studenten kunde inte använda någon algoritm framgångsrikt, men har gjort betydande framsteg mot en lösning (implementerat tillståndsdiskretisering, Q-tabellens datastruktur osv.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->