# Introduktion till förstärkningsinlärning

Förstärkningsinlärning, RL, ses som ett av de grundläggande paradigmen inom maskininlärning, vid sidan av övervakad och oövervakad inlärning. RL handlar helt och hållet om beslut: att fatta rätt beslut eller åtminstone lära sig av dem.

Tänk dig att du har en simulerad miljö, till exempel aktiemarknaden. Vad händer om du inför en viss reglering? Får den en positiv eller negativ effekt? Om något negativt händer behöver du ta till dig den här _negativa förstärkningen_, lära dig av det och ändra kurs. Om resultatet är positivt behöver du bygga vidare på den här _positiva förstärkningen_.

![Peter och vargen](../../../translated_images/sv/peter.779730f9ba3a8a8d.webp)

> Peter och hans vänner måste fly från den hungriga vargen! Bild av [Jen Looper](https://twitter.com/jenlooper)

## Regionalt ämne: Peter och vargen (Ryssland)

[Peter och vargen](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) är en musikalisk saga skriven av den ryske tonsättaren [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Det är en berättelse om den unge pionjären Peter, som modigt går ut från sitt hus till skogsgläntan för att jaga vargen. I det här avsnittet tränar vi algoritmer för maskininlärning som hjälper Peter att:

- **Utforska** omgivningen och skapa en optimal navigeringskarta
- **Lära sig** att använda en skateboard och hålla balansen på den för att ta sig fram snabbare.

[![Peter och vargen](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klicka på bilden ovan för att lyssna på Peter och vargen av Prokofjev

## Förstärkningsinlärning

I tidigare avsnitt har du sett två exempel på problem inom maskininlärning:

- **Övervakad inlärning**, där vi har datauppsättningar med exempel på lösningar till problemet vi vill lösa. [Klassificering](../4-Classification/README.md) och [regression](../2-Regression/README.md) är uppgifter inom övervakad inlärning.
- **Oövervakad inlärning**, där vi inte har märkta träningsdata. Det främsta exemplet på oövervakad inlärning är [klustring](../5-Clustering/README.md).

I det här avsnittet introducerar vi en ny typ av inlärningsproblem som inte kräver märkta träningsdata. Det finns flera typer av sådana problem:

- **[Halvövervakad inlärning](https://wikipedia.org/wiki/Semi-supervised_learning)**, där vi har mycket omärkta data som kan användas för att förträna modellen.
- **[Förstärkningsinlärning](https://wikipedia.org/wiki/Reinforcement_learning)**, där en agent lär sig hur den ska bete sig genom att utföra experiment i en simulerad miljö.

### Exempel – datorspel

Anta att du vill lära en dator att spela ett spel, till exempel schack eller [Super Mario](https://wikipedia.org/wiki/Super_Mario). För att datorn ska kunna spela ett spel måste vi få den att förutsäga vilket drag den ska göra i varje speltillstånd. Även om det kan verka som ett klassificeringsproblem är det inte det, eftersom vi inte har någon datauppsättning med tillstånd och motsvarande handlingar. Även om vi kanske har vissa data, till exempel befintliga schackpartier eller inspelningar av spelare som spelar Super Mario, täcker dessa data troligen inte tillräckligt många av de möjliga tillstånden.

I stället för att leta efter befintliga speldata **förstärkningsinlärning** (RL) bygger på idén att *låta datorn spela* många gånger och observera resultatet. För att tillämpa förstärkningsinlärning behöver vi alltså två saker:

- **En miljö** och **en simulator** som låter oss spela ett spel många gånger. Simulatorn definierar alla spelregler samt alla möjliga tillstånd och handlingar.

- **En belöningsfunktion**, som talar om för oss hur bra det gick för oss under varje drag eller spel.

Den största skillnaden mellan andra typer av maskininlärning och RL är att vi inom RL oftast inte vet om vi vinner eller förlorar förrän spelet är slut. Därför kan vi inte säga om ett visst drag i sig är bra eller inte – vi får bara en belöning i slutet av spelet. Vårt mål är att utforma algoritmer som låter oss träna en modell under osäkra förhållanden. Vi kommer att lära oss om en RL-algoritm som kallas **Q-inlärning**.

## Lektioner

1. [Introduktion till förstärkningsinlärning och Q-inlärning](1-QLearning/README.md)
2. [Använda en Gymnasium-simuleringsmiljö](2-Gym/README.md)

## Erkännanden

”Introduktion till förstärkningsinlärning” skrevs med ♥️ av [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->