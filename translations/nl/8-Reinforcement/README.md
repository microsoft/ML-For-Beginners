# Inleiding tot reinforcement learning

Reinforcement learning (RL) wordt gezien als een van de basisparadigma's van machine learning, naast supervised learning en unsupervised learning. Bij RL draait alles om beslissingen: de juiste beslissingen nemen of er op zijn minst van leren.

moet je deze _negatieve bekrachtiging accepteren_, ervan leren en van koers veranderen. Bij een positieve uitkomst moet je voortbouwen op die _positieve bekrachtiging_.

![peter en de wolf](../../../translated_images/nl/peter.779730f9ba3a8a8d.webp)

> Peter en zijn vrienden moeten ontsnappen aan de hongerige wolf! Afbeelding van [Jen Looper](https://twitter.com/jenlooper)

## Regionaal onderwerp: Peter en de wolf (Rusland)

[Peter en de wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) is een muzikaal sprookje, geschreven door de Russische componist [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Het is een verhaal over de jonge pionier Peter, die dapper zijn huis verlaat en naar de open plek in het bos gaat om de wolf te achtervolgen. In dit onderdeel trainen we machinelearningalgoritmen die Peter helpen om:

- **Verken** de omgeving en maak een optimale navigatiekaart
- **Leer** een skateboard te gebruiken en erop te balanceren, zodat je je sneller kunt verplaatsen.

[![Peter en de wolf](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klik op de afbeelding hierboven om naar Peter en de wolf van Prokofjev te luisteren

## Reinforcement learning

In eerdere onderdelen heb je twee voorbeelden van machinelearningproblemen gezien:

- **Supervised learning**, waarbij we datasets hebben met voorbeeldoplossingen voor het probleem dat we willen oplossen. [Classificatie](../4-Classification/README.md) en [regressie](../2-Regression/README.md) zijn taken voor supervised learning.
- **Unsupervised learning**, waarbij we geen gelabelde trainingsgegevens hebben. Het belangrijkste voorbeeld van unsupervised learning is [clustering](../5-Clustering/README.md).

In dit onderdeel laten we je kennismaken met een nieuw type leerprobleem waarvoor geen gelabelde trainingsgegevens nodig zijn. Er zijn verschillende soorten van zulke problemen:

- **[Semi-supervised learning](https://wikipedia.org/wiki/Semi-supervised_learning)**, waarbij we veel ongelabelde gegevens hebben die kunnen worden gebruikt om het model vooraf te trainen.
- **[Reinforcement learning](https://wikipedia.org/wiki/Reinforcement_learning)**, waarbij een agent leert hoe hij zich moet gedragen door experimenten uit te voeren in een gesimuleerde omgeving.

### Voorbeeld - computerspel

Stel dat je een computer een spel wilt leren spelen, zoals schaken of [Super Mario](https://wikipedia.org/wiki/Super_Mario). Om de computer een spel te laten spelen, moeten we hem laten voorspellen welke zet hij in elke speltoestand moet doen. Dit lijkt misschien een classificatieprobleem, maar dat is het niet: we hebben geen dataset met speltoestanden en bijbehorende acties. Hoewel we misschien gegevens hebben, zoals bestaande schaakpartijen of opnamen van spelers die Super Mario spelen, zullen die gegevens waarschijnlijk niet voldoende verschillende mogelijke toestanden omvatten.

In plaats van bestaande spelgegevens te zoeken, **is reinforcement learning** ((RL)) gebaseerd op het idee om *de computer te laten spelen* en de uitkomst vaak te observeren. Om reinforcement learning toe te passen, hebben we dus twee dingen nodig:

- **Een omgeving** en **een simulator** waarmee we een spel vaak kunnen spelen. Deze simulator definieert alle spelregels en ook de mogelijke toestanden en acties.

- **Een beloningsfunctie**, die ons vertelt hoe goed we het bij elke zet of elk spel hebben gedaan.

Het belangrijkste verschil tussen andere vormen van machine learning en RL is dat we bij RL meestal pas weten of we winnen of verliezen als het spel is afgelopen. We kunnen dus niet zeggen of een bepaalde zet op zichzelf goed is; we ontvangen alleen aan het einde van het spel een beloning. Ons doel is algoritmen te ontwerpen waarmee we een model kunnen trainen onder onzekere omstandigheden. We leren over een RL-algoritme dat **Q-learning**.

## Lessen

1. [Inleiding tot reinforcement learning en Q-Learning](1-QLearning/README.md)
2. [Een Gymnasium-simulatieomgeving gebruiken](2-Gym/README.md)

## Colofon

‘Introduction to Reinforcement Learning’ is met ♥️ geschreven door [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->