# Introduksjon til forsterkende læring og Q-læring

![Sammendrag av forsterkning i maskinlæring i en sketchnote](../../../../translated_images/no/ml-reinforcement.94024374d63348db.webp)
> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

Forsterkende læring omfatter tre viktige begreper: agenten, noen tilstander og et sett med handlinger for hver tilstand. Når agenten utfører en handling i en angitt tilstand, får den en belønning. Tenk igjen på dataspillet Super Mario. Du er Mario, og du står i et spillnivå ved kanten av et stup. Over deg er det en mynt. At du er Mario i et spillnivå på en bestemt posisjon ... det er tilstanden din. Hvis du beveger deg ett steg mot høyre (en handling) faller du utfor kanten, og det gir deg en lav numerisk poengsum. Men hvis du trykker på hoppknappen, får du et poeng og overlever. Det er et positivt resultat, og det bør gi deg en positiv numerisk poengsum.

Ved å bruke forsterkende læring og en simulator (spillet), kan du lære å spille spillet slik at du maksimerer belønningen, det vil si å overleve og få så mange poeng som mulig.

[![Introduksjon til forsterkende læring](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klikk på bildet ovenfor for å høre Dmitry snakke om forsterkende læring

## [Quiz før forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Forutsetninger og oppsett

I denne leksjonen skal vi eksperimentere med kode i Python. Du bør kunne kjøre Jupyter Notebook-koden fra denne leksjonen, enten på datamaskinen din eller i skyen.

Du kan åpne [leksjonens notatbok](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) og følge denne leksjonen for å bygge.

> **Merk:** Hvis du åpner denne koden fra skyen, må du også hente [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) filen, som brukes i notatbokskoden. Legg den i samme katalog som notatboken. Sørg for at `numpy`, `matplotlib`, og `opencv-python` er installert (`pip install numpy matplotlib opencv-python`), ettersom `rlboard.py` bruker OpenCV (`cv2`) til å gjengi brettet.

## Introduksjon

I denne leksjonen skal vi utforske verdenen til **[Peter og ulven](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, som er inspirert av et musikalsk eventyr av den russiske komponisten [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vi skal bruke **forsterkende læring** til å la Peter utforske omgivelsene sine, samle smakfulle epler og unngå å møte ulven.

**Forsterkende læring** (FL) er en læringsteknikk som gjør det mulig for oss å lære optimal atferd hos en **agent** i et **miljø** ved å gjennomføre mange eksperimenter. En agent i dette miljøet bør ha et **mål**, som defineres av en **belønningsfunksjon**.

## Miljøet

For enkelhets skyld kan vi si at Peters verden er et kvadratisk brett med størrelse `width` x `height`, slik som dette:

![Peters miljø](../../../../translated_images/no/environment.40ba3cb66256c93f.webp)

Hver rute på brettet kan være én av følgende:

* **bakke**, som Peter og andre skapninger kan gå på.
* **vann**, som du selvsagt ikke kan gå på.
* et **tre** eller **gress**, et sted der du kan hvile.
* et **eple**, som representerer noe Peter gjerne vil finne for å få mat.
* en **ulv**, som er farlig og bør unngås.

Det finnes en egen Python-modul [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), som inneholder koden for å arbeide med dette miljøet. Siden denne koden ikke er viktig for å forstå konseptene våre, importerer vi modulen og bruker den til å opprette eksempelbrettet (kodeblokk 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Denne koden skal skrive ut et bilde av miljøet som ligner på bildet ovenfor.

## Handlinger og policy

I eksempelet vårt er målet til Peter å finne et eple samtidig som han unngår ulven og andre hindringer. For å gjøre dette kan han ganske enkelt gå rundt til han finner et eple.

Derfor kan han på enhver posisjon velge mellom én av følgende handlinger: opp, ned, venstre og høyre.

Vi definerer disse handlingene som en ordliste og knytter dem til par med tilsvarende koordinatendringer. For eksempel vil det å bevege seg mot høyre (`R`) tilsvare et par `(1,0)`. (kodeblokk 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Kort oppsummert er strategien og målet i dette scenariet som følger:

- **Strategien**, til agenten vår (Peter) er definert av en såkalt **policy**. En policy er en funksjon som returnerer handlingen for enhver gitt tilstand. I vårt tilfelle er problemets tilstand representert av brettet, inkludert spillerens nåværende posisjon.

- **Målet**, med forsterkende læring er å etter hvert lære en god policy som gjør at vi kan løse problemet effektivt. Som et utgangspunkt kan vi imidlertid se på den enkleste policyen, som kalles **tilfeldig vandring**.

## Tilfeldig vandring

La oss først løse problemet ved å implementere en strategi med tilfeldig vandring. Med tilfeldig vandring velger vi tilfeldig den neste handlingen blant de tillatte handlingene, helt til vi når eplet (kodeblokk 3).

1. Implementer tilfeldig vandring med koden nedenfor:

    ```python
    def random_policy(m):
        return random.choice(list(actions))
    
    def walk(m,policy,start_position=None):
        n = 0 # number of steps
        # set initial position
        if start_position:
            m.human = start_position 
        else:
            m.random_start()
        while True:
            if m.at() == Board.Cell.apple:
                return n # success!
            if m.at() in [Board.Cell.wolf, Board.Cell.water]:
                return -1 # eaten by wolf or drowned
            while True:
                a = actions[policy(m)]
                new_pos = m.move_pos(m.human,a)
                if m.is_valid(new_pos) and m.at(new_pos)!=Board.Cell.water:
                    m.move(a) # do the actual move
                    break
            n+=1
    
    walk(m,random_policy)
    ```

    Kallet til `walk` skal returnere lengden på den tilsvarende banen, som kan variere fra én kjøring til en annen. 

1. Kjør vandringseksperimentet flere ganger (for eksempel 100 ganger), og skriv ut statistikken for resultatene (kodeblokk 4):

    ```python
    def print_statistics(policy):
        s,w,n = 0,0,0
        for _ in range(100):
            z = walk(m,policy)
            if z<0:
                w+=1
            else:
                s += z
                n += 1
        print(f"Average path length = {s/n}, eaten by wolf: {w} times")
    
    print_statistics(random_policy)
    ```

    Merk at gjennomsnittslengden på en bane er rundt 30–40 steg, noe som er ganske mye, med tanke på at den gjennomsnittlige avstanden til nærmeste eple er rundt 5–6 steg.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Belønningsfunksjon

For å gjøre policyen vår mer intelligent må vi forstå hvilke trekk som er «bedre» enn andre. For å gjøre dette må vi definere målet vårt.

Målet kan defineres ved hjelp av en **belønningsfunksjon**, som returnerer en poengverdi for hver tilstand. Jo høyere tallet er, desto bedre er belønningen. (kodeblokk 5)

```python
move_reward = -0.1
goal_reward = 10
end_reward = -10

def reward(m,pos=None):
    pos = pos or m.human
    if not m.is_valid(pos):
        return end_reward
    x = m.at(pos)
    if x==Board.Cell.water or x == Board.Cell.wolf:
        return end_reward
    if x==Board.Cell.apple:
        return goal_reward
    return move_reward
```

Et interessant poeng ved belønningsfunksjoner er at vi i de fleste tilfeller *bare får en betydelig belønning på slutten av spillet*. Dette betyr at algoritmen vår på en eller annen måte bør huske «gode» steg som fører til en positiv belønning til slutt, og øke betydningen deres. Tilsvarende bør alle trekk som fører til dårlige resultater, motvirkes.

## Q-læring

En algoritme vi skal diskutere her, kalles **Q-læring**. I denne algoritmen defineres policyen av en funksjon (eller en datastruktur) som kalles en **Q-tabell**. Den registrerer hvor «gode» de ulike handlingene er i en gitt tilstand.

Den kalles en Q-tabell fordi det ofte er praktisk å representere den som en tabell eller en flerdimensjonal matrise. Siden brettet vårt har dimensjonene `width` x `height`, kan vi representere Q-tabellen med en numpy-matrise med formen `width` x `height` x `len(actions)`: (kodeblokk 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Legg merke til at vi initialiserer alle verdiene i Q-tabellen med den samme verdien, i vårt tilfelle 0,25. Dette tilsvarer policyen «tilfeldig vandring», fordi alle trekk i hver tilstand er like gode. Vi kan sende Q-tabellen til `plot` funksjonen for å visualisere tabellen på brettet: `m.plot(Q)`.

![Peters miljø](../../../../translated_images/no/env_init.04e8f26d2d60089e.webp)

Midt i hver rute er det en «pil» som viser den foretrukne bevegelsesretningen. Siden alle retningene er like gode, vises det en prikk.

Nå må vi kjøre simuleringen, utforske miljøet vårt og lære en bedre fordeling av Q-tabellverdier. Da kan vi finne veien til eplet mye raskere.

## Kjernen i Q-læring: Bellman-ligningen

Når vi begynner å bevege oss, får hver handling en tilhørende belønning, det vil si at vi i teorien kan velge den neste handlingen basert på den høyeste umiddelbare belønningen. I de fleste tilstander vil trekket imidlertid ikke føre oss til målet om å nå eplet, og derfor kan vi ikke umiddelbart avgjøre hvilken retning som er best.

> Husk at det ikke er det umiddelbare resultatet som betyr noe, men sluttresultatet som vi får ved slutten av simuleringen.

For å ta hensyn til denne forsinkede belønningen må vi bruke prinsippene for **[dynamisk programmering](https://en.wikipedia.org/wiki/Dynamic_programming)**, som gjør at vi kan tenke rekursivt om problemet vårt.

Anta at vi nå er i tilstanden *s*, og ønsker å gå til den neste tilstanden *s'*. Når vi gjør det, får vi den umiddelbare belønningen *r(s,a)*, som defineres av belønningsfunksjonen, pluss en fremtidig belønning. Hvis vi antar at Q-tabellen gjenspeiler «attraktiviteten» til hver handling korrekt, vil vi i tilstanden *s'* velge en handling *a* som tilsvarer den høyeste verdien av *Q(s',a')*. Dermed er den best mulige fremtidige belønningen vi kan få i tilstanden *s* definert som `max`<sub>a'</sub>*Q(s',a')* (maksimum beregnes her over alle mulige handlinger *a'* i tilstanden *s'*).

Dette gir **Bellman-formelen** for å beregne verdien av Q-tabellen i tilstanden *s*, for den gitte handlingen *a*:

<img src="../../../../translated_images/no/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Her er γ den såkalte **diskonteringsfaktoren** som bestemmer i hvilken grad du bør foretrekke den nåværende belønningen fremfor den fremtidige belønningen, og omvendt.

## Læringsalgoritme

Med utgangspunkt i ligningen ovenfor kan vi nå skrive pseudokode for læringsalgoritmen vår:

* Initialiser Q-tabellen Q med like tall for alle tilstander og handlinger
* Sett læringsraten α ← 1
* Gjenta simuleringen mange ganger
   1. Start på en tilfeldig posisjon
   1. Gjenta
        1. Velg en handling *a* i tilstanden *s*
        2. Utfør handlingen ved å gå til en ny tilstand *s'*
        3. Hvis vi møter en betingelse for slutten av spillet, eller den samlede belønningen er for lav, avslutter vi simuleringen  
        4. Beregn belønningen *r* i den nye tilstanden
        5. Oppdater Q-funksjonen i henhold til Bellman-ligningen: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ maks<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Oppdater den samlede belønningen og reduser α.

## Utnytte eller utforske

I algoritmen ovenfor spesifiserte vi ikke nøyaktig hvordan vi skal velge en handling i trinn 2.1. Hvis vi velger handlingen tilfeldig, vil vi utforske **miljøet** tilfeldig, og det er også ganske sannsynlig at vi dør ofte og utforsker områder vi vanligvis ikke ville gått til. Et alternativ er å **utnytte** verdiene i Q-tabellen som vi allerede kjenner, og dermed velge den beste handlingen (med høyere Q-tabellverdi) i tilstanden *s*. Dette hindrer oss imidlertid i å utforske andre tilstander, og det er sannsynlig at vi ikke finner den optimale løsningen.

Den beste tilnærmingen er derfor å finne en balanse mellom utforskning og utnyttelse. Dette kan gjøres ved å velge handlingen i tilstanden *s* med sannsynligheter som står i forhold til verdiene i Q-tabellen. I begynnelsen, når alle verdiene i Q-tabellen er like, tilsvarer dette et tilfeldig valg. Etter hvert som vi lærer mer om miljøet, vil vi imidlertid oftere følge den optimale ruten, samtidig som vi av og til lar agenten velge en sti den ikke har utforsket.

## Implementering i Python

Nå er vi klare til å implementere læringsalgoritmen. Før vi gjør det, trenger vi også en funksjon som konverterer vilkårlige tall i Q-tabellen til en sannsynlighetsvektor for de tilsvarende handlingene.

1. Opprett en funksjon `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Vi legger til noen få `eps` i den opprinnelige vektoren for å unngå divisjon med 0 i starttilfellet, når alle komponentene i vektoren er identiske.

Kjør læringsalgoritmen gjennom 5000 eksperimenter, også kalt **epoker**: (kodeblokk 8)
```python
for epoch in range(5000):

    # Pick initial point
    m.random_start()

    # Start travelling
    n = 0
    cum_reward = 0
    while True:
        x, y = m.human
        v = probs(Q[x, y])
        a = random.choices(list(actions), weights=v)[0]
        dpos = actions[a]
        m.move(dpos, check_correctness=False) # we allow player to move outside the board, which terminates episode
        r = reward(m)
        cum_reward += r
        if r == end_reward or cum_reward < -1000:
            lpath.append(n)
            break
        alpha = np.exp(-n / 10e5)
        gamma = 0.5
        ai = action_idx[a]
        Q[x, y, ai] = (1 - alpha) * Q[x, y, ai] + alpha * (r + gamma * Q[x + dpos[0], y + dpos[1]].max())
        n += 1
```

Når denne algoritmen er kjørt, skal Q-tabellen være oppdatert med verdier som angir hvor attraktive de ulike handlingene er i hvert steg. Vi kan prøve å visualisere Q-tabellen ved å tegne en vektor i hver rute som peker i den ønskede bevegelsesretningen. For enkelhets skyld tegner vi en liten sirkel i stedet for pilspissen.

<img src="../../../../translated_images/no/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kontrollere policyen

Siden Q-Table viser hvor «attraktiv» hver handling er i hver tilstand, er det ganske enkelt å bruke den til å definere effektiv navigasjon i verdenen vår. I det enkleste tilfellet kan vi velge handlingen som svarer til den høyeste verdien i Q-Table: (kodeblokk 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Hvis du prøver koden ovenfor flere ganger, vil du kanskje legge merke til at den noen ganger «henger», og at du må trykke på STOPP-knappen i notatblokken for å avbryte den. Dette skjer fordi det kan oppstå situasjoner der to tilstander «peker» på hverandre når det gjelder optimal Q-verdi. Da ender agenten opp med å bevege seg mellom disse tilstandene på ubestemt tid.

## 🚀Utfordring

> **Oppgave 1:** Endre `walk` funksjonen slik at den begrenser den maksimale banelengden til et visst antall steg (for eksempel 100), og se at koden ovenfor av og til returnerer denne verdien.

> **Oppgave 2:** Endre `walk` funksjonen slik at den ikke går tilbake til steder den allerede har vært. Dette vil hindre `walk` i å gå i løkker, men agenten kan likevel ende opp med å bli «fanget» på et sted den ikke klarer å komme seg ut fra.

## Navigasjon

En bedre navigeringsstrategi ville være den vi brukte under treningen, som kombinerer utnyttelse og utforskning. Med denne strategien velger vi hver handling med en viss sannsynlighet, proporsjonal med verdiene i Q-Table. Denne strategien kan fortsatt føre til at agenten vender tilbake til en posisjon den allerede har utforsket, men som du kan se av koden nedenfor, gir den en svært kort gjennomsnittlig bane til ønsket sted (husk at `print_statistics` kjører simuleringen 100 ganger): (kodeblokk 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Når du har kjørt denne koden, bør du få en mye kortere gjennomsnittlig banelengde enn før, i området 3–6.

## Undersøkelse av læringsprosessen

Som vi har nevnt, handler læringsprosessen om å balansere utforskning med utnyttelse av kunnskapen vi har fått om strukturen i problemområdet. Vi har sett at læringsresultatene (evnen til å hjelpe en agent med å finne en kort vei til målet) har blitt bedre, men det er også interessant å se hvordan den gjennomsnittlige banelengden utvikler seg under læringsprosessen:

<img src="../../../../translated_images/no/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Lærdommen kan oppsummeres slik:

- **Den gjennomsnittlige banelengden øker**. Her ser vi at den gjennomsnittlige banelengden først øker. Dette skyldes sannsynligvis at vi, når vi ikke vet noe om omgivelsene, lett kan bli fanget i dårlige tilstander, som vann eller ulv. Etter hvert som vi lærer mer og begynner å bruke denne kunnskapen, kan vi utforske omgivelsene lenger, men vi vet fortsatt ikke så godt hvor eplene er.

- **Banelengden avtar etter hvert som vi lærer mer**. Når vi har lært nok, blir det enklere for agenten å nå målet, og banelengden begynner å avta. Vi er imidlertid fortsatt åpne for utforskning, så vi avviker ofte fra den beste banen og utforsker nye muligheter, noe som gjør banen lengre enn optimalt.

- **Lengden øker brått**. Det vi også ser i denne grafen, er at lengden på et tidspunkt økte brått. Dette viser at prosessen er stokastisk, og at vi på et tidspunkt kan «ødelegge» koeffisientene i Q-Table ved å overskrive dem med nye verdier. Ideelt sett bør dette minimeres ved å redusere læringsraten (for eksempel ved at vi mot slutten av treningen bare justerer verdiene i Q-Table litt).

Alt i alt er det viktig å huske at hvor vellykket og god læringsprosessen er, i stor grad avhenger av parametere som læringsrate, reduksjon av læringsraten og diskonteringsfaktor. Disse kalles ofte **hyperparametere**, for å skille dem fra **parametere**, som vi optimaliserer under treningen (for eksempel koeffisientene i Q-Table). Prosessen med å finne de beste verdiene for hyperparametrene kalles **hyperparameteroptimalisering**, og fortjener et eget tema.

## [Quiz etter forelesningen](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Oppgave 
[En mer realistisk verden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokumentet er oversatt ved hjelp av AI-oversettelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selv om vi streber etter nøyaktighet, vær oppmerksom på at automatiske oversettelser kan inneholde feil eller unøyaktigheter. Det opprinnelige dokumentet på originalspråket skal betraktes som den autoritative kilden. For kritisk informasjon anbefales profesjonell menneskelig oversettelse. Vi er ikke ansvarlige for eventuelle misforståelser eller feiltolkninger som oppstår ved bruk av denne oversettelsen.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->