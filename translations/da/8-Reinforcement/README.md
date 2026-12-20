# Introduktion til forstærkningslæring

Forstærkningslæring, RL, betragtes som et af de grundlæggende paradigmer inden for maskinlæring, ved siden af superviseret læring og usuperviseret læring. RL handler om beslutninger: at træffe de rigtige beslutninger eller i det mindste lære af dem.

Forestil dig, at du har et simuleret miljø, såsom aktiemarkedet. Hvad sker der, hvis du indfører en given regulering? Har den en positiv eller negativ effekt? Hvis der sker noget negativt, skal du tage denne _negative forstærkning_, lære af den og ændre kurs. Hvis resultatet er positivt, skal du bygge videre på denne _positive forstærkning_.

![Peter og ulven](../../../translated_images/da/peter.779730f9ba3a8a8d.webp)

> Peter og hans venner skal undslippe den sultne ulv! Billede af [Jen Looper](https://twitter.com/jenlooper)

## Regionalt emne: Peter og ulven (Rusland)

[Peter og ulven](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) er et musikalsk eventyr skrevet af den russiske komponist [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Det er en historie om den unge pioner Peter, som modigt går ud af sit hus og ind i skovlysningen for at jage ulven. I dette afsnit træner vi maskinlæringsalgoritmer, der hjælper Peter med at:

- **Udforske** området omkring sig og udarbejde et optimalt navigationskort
- **Lære** at bruge et skateboard og holde balancen på det for at komme hurtigere rundt.

[![Peter og ulven](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klik på billedet ovenfor for at lytte til Prokofjevs Peter og ulven

## Forstærkningslæring

I de foregående afsnit har du set to eksempler på maskinlæringsproblemer:

- **Superviseret**, hvor vi har datasæt, der indeholder eksempler på løsninger til det problem, vi vil løse. [Klassifikation](../4-Classification/README.md) og [regression](../2-Regression/README.md) er opgaver inden for superviseret læring.
- **Usuperviseret**, hvor vi ikke har mærkede træningsdata. Det vigtigste eksempel på usuperviseret læring er [Klyngedannelse](../5-Clustering/README.md).

I dette afsnit præsenterer vi dig for en ny type læringsproblem, der ikke kræver mærkede træningsdata. Der findes flere typer af sådanne problemer:

- **[Semi-superviseret læring](https://wikipedia.org/wiki/Semi-supervised_learning)**, hvor vi har en stor mængde umærkede data, som kan bruges til at fortræne modellen.
- **[Forstærkningslæring](https://wikipedia.org/wiki/Reinforcement_learning)**, hvor en agent lærer, hvordan den skal opføre sig, ved at udføre eksperimenter i et simuleret miljø.

### Eksempel – computerspil

Forestil dig, at du vil lære en computer at spille et spil, såsom skak eller [Super Mario](https://wikipedia.org/wiki/Super_Mario). For at computeren kan spille et spil, skal den forudsige, hvilket træk den skal foretage i hver af spillets tilstande. Det kan ligne et klassifikationsproblem, men det er det ikke, fordi vi ikke har et datasæt med tilstande og tilhørende handlinger. Selvom vi måske har data såsom eksisterende skakpartier eller optagelser af spillere, der spiller Super Mario, dækker dataene sandsynligvis ikke et tilstrækkeligt stort antal mulige tilstande.

I stedet for at lede efter eksisterende spildata **forstærkningslæring** (RL) bygger på idéen om at *lade computeren spille* mange gange og observere resultatet. Derfor skal vi bruge to ting for at anvende forstærkningslæring:

- **Et miljø** og **en simulator** som gør det muligt for os at spille et spil mange gange. Denne simulator definerer alle spillets regler samt mulige tilstande og handlinger.

- **En belønningsfunktion**, som fortæller os, hvor godt vi klarede os under hvert træk eller i hvert spil.

Den største forskel mellem andre typer maskinlæring og RL er, at vi i RL typisk ikke ved, om vi vinder eller taber, før spillet er slut. Derfor kan vi ikke sige, om et bestemt træk i sig selv er godt eller ej – vi får først en belønning, når spillet er slut. Vores mål er at udforme algoritmer, der gør det muligt at træne en model under usikre forhold. Vi skal lære om en RL-algoritme, der hedder **Q-learning**.

## Lektioner

1. [Introduktion til forstærkningslæring og Q-Learning](1-QLearning/README.md)
2. [Brug af et Gymnasium-simuleringsmiljø](2-Gym/README.md)

## Krediteringer

"Introduktion til forstærkningslæring" er skrevet med ♥️ af [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->