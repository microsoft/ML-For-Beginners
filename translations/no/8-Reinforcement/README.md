# Introduksjon til forsterkningslæring

Forsterkningslæring, RL, regnes som et av de grunnleggende paradig­mene innen maskinlæring, ved siden av veiledet og ikke-veiledet læring. RL handler om beslutninger: å ta de riktige beslutningene, eller i det minste lære av dem.

Tenk deg at du har et simulert miljø, for eksempel aksjemarkedet. Hva skjer hvis du innfører en bestemt regulering? Har den en positiv eller negativ effekt? Hvis noe negativt skjer, må du ta imot denne _negative forsterkningen_, lære av den og endre kurs. Hvis resultatet er positivt, må du bygge videre på den _positive forsterkningen_.

![Peter og ulven](../../../translated_images/no/peter.779730f9ba3a8a8d.webp)

> Peter og vennene hans må unnslippe den sultne ulven! Bilde av [Jen Looper](https://twitter.com/jenlooper)

## Regionalt tema: Peter og ulven (Russland)

[Peter og ulven](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) er et musikalsk eventyr skrevet av den russiske komponisten [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Det er en historie om den unge pioneren Peter, som modig går ut av huset sitt og ut på en lysning i skogen for å jage ulven. I denne delen skal vi trene maskinlæringsalgoritmer som hjelper Peter med å:

- **Utforske** området rundt seg og lage et optimalt navigasjonskart
- **Lære** å bruke et skateboard og holde balansen på det, slik at han kan komme seg raskere rundt.

[![Peter og ulven](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Klikk på bildet ovenfor for å lytte til Peter og ulven av Prokofjev

## Forsterkningslæring

I de foregående delene har du sett to eksempler på maskinlæringsproblemer:

- **Veiledet læring**, der vi har datasett som foreslår eksempelløsninger på problemet vi ønsker å løse. [Klassifisering](../4-Classification/README.md) og [regresjon](../2-Regression/README.md) er oppgaver innen veiledet læring.
- **Ikke-veiledet læring**, der vi ikke har merkede treningsdata. Det viktigste eksempelet på ikke-veiledet læring er [klyngedannelse](../5-Clustering/README.md).

I denne delen introduserer vi en ny type læringsproblem som ikke krever merkede treningsdata. Det finnes flere typer slike problemer:

- **[Halvveiledet læring](https://wikipedia.org/wiki/Semi-supervised_learning)**, der vi har mye umerkede data som kan brukes til å forhåndstrene modellen.
- **[Forsterkningslæring](https://wikipedia.org/wiki/Reinforcement_learning)**, der en agent lærer hvordan den skal oppføre seg ved å utføre eksperimenter i et simulert miljø.

### Eksempel – dataspill

Tenk deg at du vil lære en datamaskin å spille et spill, for eksempel sjakk eller [Super Mario](https://wikipedia.org/wiki/Super_Mario). For at datamaskinen skal kunne spille et spill, må vi få den til å forutsi hvilket trekk den skal gjøre i hver spilltilstand. Selv om dette kan virke som et klassifiseringsproblem, er det ikke det – fordi vi ikke har et datasett med tilstander og tilhørende handlinger. Selv om vi kan ha data som eksisterende sjakkpartier eller opptak av spillere som spiller Super Mario, vil disse dataene sannsynligvis ikke dekke et tilstrekkelig stort antall mulige tilstander.

I stedet for å lete etter eksisterende spilldata **forsterkningslæring** (RL) bygger på ideen om å *la datamaskinen spille* mange ganger og observere resultatet. For å bruke forsterkningslæring trenger vi altså to ting:

- **Et miljø** og **en simulator** som lar oss spille et spill mange ganger. Denne simulatoren definerer alle spillereglene, samt mulige tilstander og handlinger.

- **En belønningsfunksjon**, som forteller oss hvor godt vi gjorde det under hvert trekk eller spill.

Hovedforskjellen mellom andre typer maskinlæring og RL er at vi i RL vanligvis ikke vet om vi vinner eller taper før vi er ferdige med spillet. Derfor kan vi ikke si om et bestemt trekk alene er bra eller ikke – vi får bare en belønning når spillet er over. Målet vårt er å utforme algoritmer som gjør det mulig å trene en modell under usikre forhold. Vi skal lære om en RL-algoritme som heter **Q-learning**.

## Leksjoner

1. [Introduksjon til forsterkningslæring og Q-Learning](1-QLearning/README.md)
2. [Bruke et simuleringsmiljø fra Gymnasium](2-Gym/README.md)

## Kreditering

«Introduksjon til forsterkningslæring» er skrevet med ♥️ av [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->