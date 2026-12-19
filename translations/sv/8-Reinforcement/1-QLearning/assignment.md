# En mer realistisk värld

I vår situation kunde Peter röra sig nästan utan att bli trött eller hungrig. I en mer realistisk värld måste vi sätta oss ner och vila då och då, och också äta. Låt oss göra vår värld mer realistisk genom att implementera följande regler:

1. När Peter förflyttar sig från en plats till en annan förlorar han **energi** och blir lite mer **trött**.
2. Peter kan få mer energi genom att äta äpplen.
3. Peter kan bli av med sin trötthet genom att vila under trädet eller på gräset (dvs. genom att gå till en ruta på spelplanen med ett träd eller gräs – ett grönt fält)
4. Peter behöver hitta och döda vargen
5. För att döda vargen behöver Peter ha vissa nivåer av energi och trötthet, annars förlorar han striden.
## Instruktioner

Använd den ursprungliga [notebook.ipynb](notebook.ipynb) notebooken som utgångspunkt för din lösning.

Ändra belöningsfunktionen ovan enligt spelets regler, kör förstärkningsinlärningsalgoritmen för att lära dig den bästa strategin för att vinna spelet och jämför resultaten av slumpmässig vandring med din algoritm utifrån antalet vunna och förlorade spel.

> **Obs**: I din nya värld är tillståndet mer komplext och omfattar, utöver människans position, även nivåerna av trötthet och energi. Du kan välja att representera tillståndet som en tupel (Board,energy,fatigue), eller definiera en klass för tillståndet (du kan också vilja härleda det från `Board`), eller till och med ändra den ursprungliga `Board` klassen i [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

I din lösning ska du behålla koden som ansvarar för strategin med slumpmässig vandring och jämföra resultaten av din algoritm med resultaten av slumpmässig vandring i slutet.

> **Obs**: Du kan behöva justera hyperparametrarna för att få det att fungera, särskilt antalet epoker. Eftersom framgång i spelet (striden mot vargen) är en sällsynt händelse kan du räkna med en betydligt längre träningstid.
## Bedömningsmatris

| Kriterier | Utmärkt                                                                                                                                                                                             | Godtagbart                                                                                                                                                                                | Behöver förbättras                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | En notebook presenteras med en definition av de nya världsreglerna, en Q-Learning-algoritm och några textförklaringar. Q-Learning förbättrar resultaten avsevärt jämfört med slumpmässig vandring. | En notebook presenteras, Q-Learning har implementerats och förbättrar resultaten jämfört med slumpmässig vandring, men inte avsevärt; eller så är notebooken bristfälligt dokumenterad och koden har en dålig struktur | Ett försök görs att omdefiniera världens regler, men Q-Learning-algoritmen fungerar inte eller så är belöningsfunktionen inte fullständigt definierad |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->