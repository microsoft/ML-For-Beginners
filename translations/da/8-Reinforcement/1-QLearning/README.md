# Introduktion til forstærkningslæring og Q-læring

![Oversigt over forstærkningslæring i maskinlæring i en sketchnote](../../../../translated_images/da/ml-reinforcement.94024374d63348db.webp)
> Sketchnote af [Tomomi Imura](https://www.twitter.com/girlie_mac)

Forstærkningslæring omfatter tre vigtige begreber: agenten, nogle tilstande og et sæt handlinger for hver tilstand. Når agenten udfører en handling i en bestemt tilstand, får den en belønning. Forestil dig igen computerspillet Super Mario. Du er Mario, og du befinder dig på et niveau i spillet lige ved kanten af en klippe. Over dig er der en mønt. At du er Mario på et spilniveau og befinder dig på en bestemt position ... det er din tilstand. Hvis du bevæger dig et skridt til højre (en handling) vil du falde ud over kanten, og det vil give dig en lav numerisk score. Hvis du derimod trykker på hoppeknappen, kan du score et point og overleve. Det er et positivt udfald, som bør give dig en positiv numerisk score.

Ved hjælp af forstærkningslæring og en simulator (spillet), kan du lære at spille spillet, så du maksimerer belønningen, som er at overleve og score så mange point som muligt.

[![Introduktion til forstærkningslæring](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klik på billedet ovenfor for at høre Dmitry fortælle om forstærkningslæring

## [Quiz før lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Forudsætninger og opsætning

I denne lektion skal vi eksperimentere med noget Python-kode. Du skal kunne køre Jupyter Notebook-koden fra denne lektion, enten på din computer eller i skyen.

Du kan åbne [lektionsnotebooken](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) og gennemgå lektionen for at bygge.

> **Bemærk:** Hvis du åbner denne kode fra skyen, skal du også hente [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) filen, som bruges i notebook-koden. Læg den i samme mappe som notebooken. Sørg for, at `numpy`, `matplotlib`og `opencv-python` er installeret (`pip install numpy matplotlib opencv-python`)da `rlboard.py` bruger OpenCV (`cv2`) til at gengive brættet.

## Introduktion

I denne lektion udforsker vi verdenen i **[Peter og ulven](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspireret af et musikalsk eventyr af den russiske komponist [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vi bruger **forstærkningslæring** til at lade Peter udforske sine omgivelser, samle lækre æbler og undgå at møde ulven.

**Forstærkningslæring** (FL) er en læringsteknik, der gør det muligt for os at lære en optimal adfærd for en **agent** i et **miljø** ved at udføre mange eksperimenter. En agent i dette miljø bør have et **mål**, defineret af en **belønningsfunktion**.

## Miljøet

For nemheds skyld antager vi, at Peters verden er et kvadratisk bræt med størrelsen `width` x `height`, som dette:

![Peters miljø](../../../../translated_images/da/environment.40ba3cb66256c93f.webp)

Hvert felt på brættet kan være:

* **jord**, som Peter og de andre væsner kan gå på.
* **vand**, som man naturligvis ikke kan gå på.
* et **træ** eller **græs**, et sted, hvor man kan hvile sig.
* et **æble**, som repræsenterer noget, Peter gerne vil finde for at få mad.
* en **ulv**, som er farlig og bør undgås.

Der findes et separat Python-modul, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), som indeholder koden til at arbejde med dette miljø. Da denne kode ikke er vigtig for forståelsen af vores begreber, importerer vi modulet og bruger det til at oprette eksempelbrættet (kodeblok 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Denne kode bør udskrive et billede af miljøet, der ligner det ovenfor.

## Handlinger og politik

I vores eksempel er Peters mål at finde et æble, samtidig med at han undgår ulven og andre forhindringer. For at gøre det kan han gå rundt, indtil han finder et æble.

På enhver position kan han derfor vælge mellem følgende handlinger: op, ned, venstre og højre.

Vi definerer disse handlinger som en ordbog og knytter dem til par af tilsvarende koordinatændringer. For eksempel vil en bevægelse til højre (`R`) svare til et par `(1,0)`. (kodeblok 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Sammenfattende er strategien og målet i dette scenarie følgende:

- **Strategien**, for vores agent (Peter) defineres af en såkaldt **politik**. En politik er en funktion, der returnerer handlingen for en given tilstand. I vores tilfælde repræsenteres problemets tilstand af brættet, inklusive spillerens aktuelle position.

- **Målet**, med forstærkningslæring er til sidst at lære en god politik, som gør det muligt at løse problemet effektivt. Som udgangspunkt betragter vi dog den enkleste politik, der kaldes **tilfældig vandring**.

## Tilfældig vandring

Lad os først løse problemet ved at implementere en strategi med tilfældig vandring. Med denne strategi vælger vi tilfældigt den næste handling blandt de tilladte handlinger, indtil vi når æblet (kodeblok 3).

1. Implementer den tilfældige vandring med koden nedenfor:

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

    Kaldet til `walk` bør returnere længden af den tilsvarende rute, som kan variere fra én kørsel til en anden. 

1. Kør vandringseksperimentet flere gange (for eksempel 100), og udskriv den resulterende statistik (kodeblok 4):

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

    Bemærk, at den gennemsnitlige rutelængde er omkring 30-40 trin, hvilket er en hel del, når man tager i betragtning, at den gennemsnitlige afstand til det nærmeste æble er omkring 5-6 trin.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Belønningsfunktion

For at gøre vores politik mere intelligent skal vi forstå, hvilke træk der er »bedre« end andre. For at gøre det skal vi definere vores mål.

Målet kan defineres ved hjælp af en **belønningsfunktion**, som returnerer en scoreværdi for hver tilstand. Jo højere tallet er, desto bedre er belønningsfunktionen. (kodeblok 5)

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

Et interessant forhold ved belønningsfunktioner er, at vi i de fleste tilfælde *kun får en betydelig belønning ved spillets afslutning*. Det betyder, at vores algoritme på en eller anden måde bør huske »gode« trin, der fører til en positiv belønning til sidst, og øge deres betydning. Tilsvarende bør alle træk, der fører til dårlige resultater, frarådes.

## Q-læring

En algoritme, vi skal gennemgå her, kaldes **Q-læring**. I denne algoritme defineres politikken af en funktion (eller en datastruktur) kaldet en **Q-tabel**. Den registrerer, hvor »gode« de forskellige handlinger er i en given tilstand.

Den kaldes en Q-tabel, fordi det ofte er praktisk at repræsentere den som en tabel eller et multidimensionalt array. Da vores bræt har dimensionerne `width` x `height`, kan vi repræsentere Q-tabellen med et numpy-array med formen `width` x `height` x `len(actions)`: (kodeblok 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Bemærk, at vi initialiserer alle værdierne i Q-tabellen med den samme værdi, i vores tilfælde - 0.25. Det svarer til politikken med »tilfældig vandring«, fordi alle træk i hver tilstand er lige gode. Vi kan sende Q-tabellen til `plot` funktionen for at visualisere tabellen på brættet: `m.plot(Q)`.

![Peters miljø](../../../../translated_images/da/env_init.04e8f26d2d60089e.webp)

Midt i hvert felt er der en »pil«, der angiver den foretrukne bevægelsesretning. Da alle retninger er lige gode, vises der en prik.

Nu skal vi køre simuleringen, udforske miljøet og lære en bedre fordeling af Q-tabelværdier, som gør det muligt for os at finde vejen til æblet meget hurtigere.

## Essensen af Q-læring: Bellman-ligningen

Når vi først begynder at bevæge os, har hver handling en tilhørende belønning, dvs. at vi teoretisk kan vælge den næste handling ud fra den højeste øjeblikkelige belønning. I de fleste tilstande vil trækket dog ikke føre os til målet om at nå æblet, så vi kan ikke straks afgøre, hvilken retning der er bedst.

> Husk, at det ikke er det øjeblikkelige resultat, der betyder noget, men derimod det endelige resultat, som vi får ved simuleringens afslutning.

For at tage højde for denne forsinkede belønning skal vi bruge principperne for **[dynamisk programmering](https://en.wikipedia.org/wiki/Dynamic_programming)**, som gør det muligt at tænke rekursivt over problemet.

Antag, at vi nu befinder os i tilstanden *s*, og ønsker at bevæge os til den næste tilstand *s'*. Når vi gør det, får vi den øjeblikkelige belønning *r(s,a)*, defineret af belønningsfunktionen, plus en fremtidig belønning. Hvis vi antager, at vores Q-tabel korrekt afspejler, hvor »attraktiv« hver handling er, vil vi i tilstanden *s'* vælge en handling *a* der svarer til den maksimale værdi af *Q(s',a')*. Den bedst mulige fremtidige belønning, vi kan få i tilstanden *s* vil således være defineret som `max`<sub>a'</sub>*Q(s',a')* (maksimum beregnes her over alle mulige handlinger *a'* i tilstanden *s'*).

Dette giver **Bellman-formlen** til beregning af værdien i Q-tabellen for tilstanden *s*, givet handlingen *a*:

<img src="../../../../translated_images/da/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Her er γ den såkaldte **diskonteringsfaktor** som bestemmer, i hvilken grad man bør foretrække den aktuelle belønning frem for den fremtidige belønning og omvendt.

## Læringsalgoritme

Med udgangspunkt i ligningen ovenfor kan vi nu skrive pseudokode for vores læringsalgoritme:

* Initialiser Q-tabellen Q med ens værdier for alle tilstande og handlinger
* Sæt læringsraten α ← 1
* Gentag simuleringen mange gange
   1. Start på en tilfældig position
   1. Gentag
        1. Vælg en handling *a* i tilstanden *s*
        2. Udfør handlingen ved at bevæge dig til en ny tilstand *s'*
        3. Hvis vi møder en betingelse for spillets afslutning, eller den samlede belønning er for lille, afsluttes simuleringen  
        4. Beregn belønningen *r* i den nye tilstand
        5. Opdater Q-funktionen i henhold til Bellman-ligningen: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Opdater den samlede belønning, og sænk α.

## Udnytte eller udforske

I algoritmen ovenfor præciserede vi ikke, hvordan vi skal vælge en handling i trin 2.1. Hvis vi vælger handlingen tilfældigt, vil vi udforske **miljøet** tilfældigt, og vi vil sandsynligvis også ofte dø samt udforske områder, hvor vi normalt ikke ville komme. En alternativ tilgang ville være at **udnytte** de Q-tabelværdier, vi allerede kender, og dermed vælge den bedste handling (med den højeste Q-tabelværdi) i tilstanden *s*. Det vil dog forhindre os i at udforske andre tilstande, og det er sandsynligt, at vi ikke finder den optimale løsning.

Den bedste tilgang er derfor at finde en balance mellem udforskning og udnyttelse. Det kan man gøre ved at vælge handlingen i tilstanden *s* med sandsynligheder, der er proportionale med værdierne i Q-tabellen. I begyndelsen, når alle værdier i Q-tabellen er ens, svarer det til et tilfældigt valg. Efterhånden som vi lærer mere om miljøet, vil vi dog oftere følge den optimale rute, samtidig med at agenten indimellem får mulighed for at vælge en uudforsket vej.

## Python-implementering

Nu er vi klar til at implementere læringsalgoritmen. Før vi gør det, skal vi også bruge en funktion, der konverterer vilkårlige tal i Q-tabellen til en sandsynlighedsvektor for de tilsvarende handlinger.

1. Opret en funktion `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Vi tilføjer et par `eps` til den oprindelige vektor for at undgå division med 0 i starttilfældet, hvor alle vektorens komponenter er identiske.

Kør læringsalgoritmen gennem 5000 eksperimenter, også kaldet **epoker**: (kodeblok 8)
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

Når denne algoritme er kørt, bør Q-tabellen være opdateret med værdier, der angiver, hvor attraktive de forskellige handlinger er ved hvert trin. Vi kan forsøge at visualisere Q-tabellen ved at tegne en vektor i hvert felt, der peger i den ønskede bevægelsesretning. For nemheds skyld tegner vi en lille cirkel i stedet for en pilespids.

<img src="../../../../translated_images/da/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kontrol af politikken

Da Q-tabellen angiver, hvor "attraktiv" hver handling er i hver tilstand, er det ret nemt at bruge den til at definere en effektiv navigation i vores verden. I det enkleste tilfælde kan vi vælge den handling, der svarer til den højeste værdi i Q-tabellen: (kodeblok 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Hvis du prøver koden ovenfor flere gange, vil du måske bemærke, at den nogle gange "hænger", og at du er nødt til at trykke på STOP-knappen i notesbogen for at afbryde den. Det sker, fordi der kan opstå situationer, hvor to tilstande "peger" på hinanden med hensyn til den optimale Q-værdi. I så fald ender agenten med at bevæge sig mellem disse tilstande i det uendelige.

## 🚀Udfordring

> **Opgave 1:** Rediger den `walk` funktion for at begrænse rutens maksimale længde til et bestemt antal trin (for eksempel 100), og se, hvordan koden ovenfor fra tid til anden returnerer denne værdi.

> **Opgave 2:** Rediger den `walk` funktion, så den ikke vender tilbage til steder, den allerede har været. Dette vil forhindre `walk` i at gå i ring. Agenten kan dog stadig ende med at være "fanget" et sted, hvorfra den ikke kan slippe væk.

## Navigation

En bedre navigationsstrategi ville være den, vi brugte under træningen, hvor udnyttelse kombineres med udforskning. Med denne strategi vælger vi hver handling med en bestemt sandsynlighed, der er proportional med værdierne i Q-tabellen. Strategien kan stadig føre til, at agenten vender tilbage til en position, den allerede har udforsket, men som du kan se i koden nedenfor, giver den en meget kort gennemsnitlig rute til den ønskede position (husk, at `print_statistics` kører simuleringen 100 gange): (kodeblok 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Når du har kørt denne kode, bør du få en meget kortere gennemsnitlig rutelængde end før, i intervallet 3-6.

## Undersøgelse af læringsprocessen

Som vi har nævnt, er læringsprocessen en balance mellem udforskning og udnyttelse af den opnåede viden om problemområdets struktur. Vi har set, at resultaterne af læringen (evnen til at hjælpe en agent med at finde en kort rute til målet) er blevet forbedret, men det er også interessant at observere, hvordan den gennemsnitlige rutelængde udvikler sig under læringsprocessen:

<img src="../../../../translated_images/da/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Læringen kan opsummeres således:

- **Den gennemsnitlige rutelængde stiger**. Her ser vi, at den gennemsnitlige rutelængde først stiger. Det skyldes sandsynligvis, at vi, når vi intet ved om miljøet, let bliver fanget i dårlige tilstande, såsom vand eller en ulv. Efterhånden som vi lærer mere og begynder at bruge denne viden, kan vi udforske miljøet i længere tid, men vi ved stadig ikke særlig godt, hvor æblerne er.

- **Rutens længde falder, efterhånden som vi lærer mere**. Når vi har lært nok, bliver det lettere for agenten at nå målet, og rutens længde begynder at falde. Vi er dog stadig åbne for at udforske, så vi afviger ofte fra den bedste rute og undersøger nye muligheder, hvilket gør ruten længere end den optimale.

- **Længden stiger pludseligt**. På denne graf ser vi også, at længden på et tidspunkt steg pludseligt. Det viser, at processen er stokastisk, og at vi på et tidspunkt kan "forringe" Q-tabellens koefficienter ved at overskrive dem med nye værdier. Dette bør ideelt set minimeres ved at sænke læringsraten (for eksempel kan vi mod slutningen af træningen kun justere Q-tabelværdierne en smule).

Overordnet er det vigtigt at huske, at læringsprocessens succes og kvalitet i høj grad afhænger af parametre som læringsrate, læringsrateforfald og diskonteringsfaktor. Disse kaldes ofte **hyperparametre**, for at skelne dem fra **parametre**, som vi optimerer under træningen (for eksempel Q-tabelkoefficienter). Processen med at finde de bedste værdier for hyperparametrene kaldes **hyperparameteroptimering**, og fortjener et særskilt emne.

## [Quiz efter lektionen](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Opgave 
[En mere realistisk verden](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfraskrivelse**:
Dette dokument er blevet oversat ved hjælp af AI-oversættelsestjenesten [Co-op Translator](https://github.com/Azure/co-op-translator). Selvom vi bestræber os på nøjagtighed, skal du være opmærksom på, at automatiserede oversættelser kan indeholde fejl eller unøjagtigheder. Det originale dokument på dets oprindelige sprog bør betragtes som den autoritative kilde. For kritisk information anbefales professionel menneskelig oversættelse. Vi påtager os intet ansvar for misforståelser eller fejltolkninger, der opstår som følge af brugen af denne oversættelse.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->