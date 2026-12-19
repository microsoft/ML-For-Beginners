# Inleiding tot reinforcement learning en Q-learning

![Overzicht van reinforcement learning in machine learning in een sketchnote](../../../../translated_images/nl/ml-reinforcement.94024374d63348db.webp)
> Sketchnote door [Tomomi Imura](https://www.twitter.com/girlie_mac)

Bij reinforcement learning spelen drie belangrijke concepten een rol: de agent, een aantal toestanden en een reeks acties per toestand. Door een actie uit te voeren in een bepaalde toestand, krijgt de agent een beloning. Denk nog eens aan het computerspel Super Mario. Jij bent Mario en bevindt je in een level naast de rand van een afgrond. Boven je hangt een munt. Jij bent Mario, in een level, op een bepaalde positie ... dat is jouw toestand. Eén stap naar rechts zetten (een actie) brengt je over de rand, en dat levert je een lage numerieke score op. Als je echter op de springknop drukt, scoor je een punt en blijf je in leven. Dat is een positief resultaat en daarvoor zou je een positieve numerieke score moeten krijgen.

Door reinforcement learning en een simulator te gebruiken (het spel), kun je leren hoe je het spel speelt om de beloning te maximaliseren: in leven blijven en zo veel mogelijk punten scoren.

[![Inleiding tot reinforcement learning](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klik op de afbeelding hierboven om Dmitry over reinforcement learning te horen vertellen

## [Quiz voorafgaand aan de les](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Vereisten en installatie

In deze les gaan we experimenteren met Python-code. Je moet de Jupyter Notebook-code uit deze les kunnen uitvoeren, op je computer of ergens in de cloud.

Je kunt [het lesnotitieboek](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) openen en deze les doorlopen om het te bouwen.

> **Opmerking:** Als je deze code vanuit de cloud opent, moet je ook het volgende ophalen: het [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) bestand, dat in de notebookcode wordt gebruikt. Plaats het in dezelfde map als de notebook. Zorg ervoor dat `numpy`, `matplotlib`, en `opencv-python` zijn geïnstalleerd (`pip install numpy matplotlib opencv-python`), omdat `rlboard.py` OpenCV gebruikt (`cv2`) om het bord weer te geven.

## Inleiding

In deze les verkennen we de wereld van **[Peter en de Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, geïnspireerd op een muzikaal sprookje van de Russische componist [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). We gebruiken **reinforcement learning** om Peter zijn omgeving te laten verkennen, smakelijke appels te laten verzamelen en een ontmoeting met de wolf te laten vermijden.

**Reinforcement learning** (RL) is een leertechniek waarmee we het optimale gedrag van een **agent** in een bepaalde **omgeving** kunnen leren door veel experimenten uit te voeren. Een agent in deze omgeving moet een **doel**, hebben dat wordt gedefinieerd door een **beloningsfunctie**.

## De omgeving

Laten we voor de eenvoud aannemen dat Peters wereld een vierkant bord is met een afmeting van `width` x `height`, zoals dit:

![Peters omgeving](../../../../translated_images/nl/environment.40ba3cb66256c93f.webp)

Elke cel op dit bord kan een van de volgende zijn:

* **grond**, waarop Peter en andere wezens kunnen lopen.
* **water**, waarop je uiteraard niet kunt lopen.
* een **boom** of **gras**, een plek waar je kunt uitrusten.
* een **appel**, die staat voor iets wat Peter graag zou vinden om zichzelf te voeden.
* een **wolf**, die gevaarlijk is en vermeden moet worden.

Er is een aparte Python-module, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), met de code om met deze omgeving te werken. Omdat deze code niet belangrijk is om onze concepten te begrijpen, importeren we de module en gebruiken we die om het voorbeeldbord te maken (codeblok 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Deze code zou een afbeelding van de omgeving moeten weergeven die lijkt op de afbeelding hierboven.

## Acties en beleid

In ons voorbeeld zou Peters doel zijn om een appel te vinden en daarbij de wolf en andere obstakels te vermijden. Hiervoor kan hij in feite rondlopen totdat hij een appel vindt.

Daarom kan hij op elke positie kiezen uit de volgende acties: omhoog, omlaag, naar links en naar rechts.

We definiëren die acties als een woordenboek en koppelen ze aan paren van bijbehorende coördinaatveranderingen. Naar rechts gaan (`R`) komt overeen met een paar `(1,0)`. (codeblok 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Samengevat zijn de strategie en het doel van dit scenario als volgt:

- **De strategie**, van onze agent (Peter) wordt bepaald door een zogenoemd **beleid**. Een beleid is een functie die voor elke gegeven toestand de bijbehorende actie retourneert. In ons geval wordt de toestand van het probleem weergegeven door het bord, inclusief de huidige positie van de speler.

- **Het doel**, van reinforcement learning is uiteindelijk een goed beleid te leren waarmee we het probleem efficiënt kunnen oplossen. Laten we als uitgangspunt echter het eenvoudigste beleid nemen, dat een **willekeurige wandeling**.

## Willekeurige wandeling

Laten we ons probleem eerst oplossen door een strategie voor een willekeurige wandeling te implementeren. Daarbij kiezen we willekeurig de volgende actie uit de toegestane acties, totdat we de appel bereiken (codeblok 3).

1. Implementeer de willekeurige wandeling met de onderstaande code:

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

    De aanroep van `walk` zou de lengte van het bijbehorende pad moeten retourneren. Die kan per uitvoering verschillen. 

1. Voer het wandelingsexperiment meerdere keren uit (bijvoorbeeld 100 keer), en druk de resulterende statistieken af (codeblok 4):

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

    Houd er rekening mee dat de gemiddelde padlengte ongeveer 30-40 stappen is. Dat is behoorlijk veel, aangezien de gemiddelde afstand tot de dichtstbijzijnde appel ongeveer 5-6 stappen is.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Beloningsfunctie

Om ons beleid intelligenter te maken, moeten we begrijpen welke zetten "beter" zijn dan andere. Daarvoor moeten we ons doel definiëren.

Het doel kan worden gedefinieerd aan de hand van een **beloningsfunctie**, die voor elke toestand een score retourneert. Hoe hoger het getal, hoe beter de beloningsfunctie. (codeblok 5)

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

Interessant aan beloningsfuncties is dat we in de meeste gevallen *pas aan het einde van het spel een aanzienlijke beloning krijgen*. Dit betekent dat ons algoritme op de een of andere manier "goede" stappen moet onthouden die aan het einde tot een positieve beloning leiden, en hun belang moet vergroten. Ook moeten alle zetten die tot slechte resultaten leiden, worden ontmoedigd.

## Q-learning

Een algoritme dat we hier bespreken, heet **Q-learning**. In dit algoritme wordt het beleid gedefinieerd door een functie (of een gegevensstructuur) die **Q-tabel**. wordt genoemd. Deze registreert hoe "goed" elk van de acties in een gegeven toestand is.

De naam Q-tabel komt doordat het vaak handig is om deze weer te geven als een tabel of een multidimensionale array. Omdat ons bord de afmetingen `width` x `height`heeft, kunnen we de Q-tabel weergeven met een numpy-array met de vorm `width` x `height` x `len(actions)`: (codeblok 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Merk op dat we alle waarden in de Q-tabel met dezelfde waarde initialiseren, in ons geval 0,25. Dit komt overeen met het beleid voor een "willekeurige wandeling", omdat alle zetten in elke toestand even goed zijn. We kunnen de Q-tabel doorgeven aan de `plot` functie om de tabel op het bord weer te geven: `m.plot(Q)`.

![Peters omgeving](../../../../translated_images/nl/env_init.04e8f26d2d60089e.webp)

In het midden van elke cel staat een "pijl" die de voorkeursrichting van de beweging aangeeft. Omdat alle richtingen gelijkwaardig zijn, wordt er een stip weergegeven.

Nu moeten we de simulatie uitvoeren, onze omgeving verkennen en een betere verdeling van Q-tabelwaarden leren. Zo kunnen we het pad naar de appel veel sneller vinden.

## De essentie van Q-learning: de Bellman-vergelijking

Zodra we beginnen te bewegen, levert elke actie een bijbehorende beloning op. In theorie kunnen we de volgende actie dus kiezen op basis van de hoogste directe beloning. In de meeste toestanden brengt een zet ons echter niet dichter bij ons doel, de appel bereiken, en daarom kunnen we niet meteen bepalen welke richting beter is.

> Onthoud dat niet het directe resultaat van belang is, maar het eindresultaat dat we aan het einde van de simulatie behalen.

Om rekening te houden met deze vertraagde beloning moeten we de principes van **[dynamisch programmeren](https://en.wikipedia.org/wiki/Dynamic_programming)**, gebruiken, waarmee we recursief over ons probleem kunnen redeneren.

Stel dat we ons nu in de toestand *s*, bevinden en naar de volgende toestand *s'*. willen gaan. We ontvangen dan de directe beloning *r(s,a)*, die door de beloningsfunctie is gedefinieerd, plus een toekomstige beloning. Als we aannemen dat onze Q-tabel de "aantrekkelijkheid" van elke actie correct weergeeft, kiezen we in toestand *s'* een actie *a* die overeenkomt met de maximale waarde van *Q(s',a')*. De best mogelijke toekomstige beloning die we in toestand *s* kunnen krijgen, wordt dus gedefinieerd als `max`<sub>a'</sub>*Q(s',a')* (hier wordt het maximum berekend over alle mogelijke acties *a'* in toestand *s'*).

Dit levert de **Bellman-formule** op voor het berekenen van de waarde van de Q-tabel in toestand *s*, bij de actie *a*:

<img src="../../../../translated_images/nl/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Hier is γ de zogenoemde **disconteringsfactor** die bepaalt in hoeverre je de huidige beloning verkiest boven de toekomstige beloning, en omgekeerd.

## Leeralgoritme

Op basis van de bovenstaande vergelijking kunnen we nu pseudocode voor ons leeralgoritme schrijven:

* Initialiseer Q-tabel Q met gelijke getallen voor alle toestanden en acties
* Stel de leersnelheid in op α ← 1
* Herhaal de simulatie vele keren
   1. Begin op een willekeurige positie
   1. Herhaal
        1. Selecteer een actie *a* in toestand *s*
        2. Voer de actie uit door naar een nieuwe toestand te gaan *s'*
        3. Als we het einde van het spel bereiken of de totale beloning te laag is, beëindig dan de simulatie  
        4. Bereken de beloning *r* in de nieuwe toestand
        5. Werk de Q-functie bij volgens de Bellman-vergelijking: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Werk de totale beloning bij en verlaag α.

## Exploiteren versus verkennen

In het bovenstaande algoritme hebben we niet precies aangegeven hoe we bij stap 2.1 een actie moeten kiezen. Als we de actie willekeurig kiezen, zullen we de omgeving willekeurig **verkennen** en lopen we een grote kans om vaak dood te gaan en gebieden te verkennen waar we normaal gesproken niet zouden komen. Een alternatieve aanpak is om de waarden in de Q-tabel die we al kennen te **exploiteren** en zo de beste actie te kiezen (met de hoogste Q-tabelwaarde) in toestand *s*. Dit verhindert ons echter om andere toestanden te verkennen, en het is waarschijnlijk dat we de optimale oplossing niet vinden.

De beste aanpak is daarom een evenwicht te vinden tussen verkennen en exploiteren. Dit kan door de actie in toestand *s* te kiezen met kansen die evenredig zijn aan de waarden in de Q-tabel. In het begin, wanneer alle Q-tabelwaarden gelijk zijn, komt dit neer op een willekeurige keuze. Naarmate we echter meer over onze omgeving leren, zullen we waarschijnlijker de optimale route volgen, terwijl we de agent af en toe een onverkend pad laten kiezen.

## Python-implementatie

We zijn nu klaar om het leeralgoritme te implementeren. Daarvoor hebben we ook een functie nodig die willekeurige getallen in de Q-tabel omzet in een vector met kansen voor de bijbehorende acties.

1. Maak een functie `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    We voegen een paar `eps` toe aan de oorspronkelijke vector om delen door 0 te voorkomen in het begingeval, wanneer alle componenten van de vector identiek zijn.

Voer het leeralgoritme uit gedurende 5000 experimenten, ook wel **epochs**: (codeblok 8)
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

Na uitvoering van dit algoritme zou de Q-tabel moeten zijn bijgewerkt met waarden die de aantrekkelijkheid van verschillende acties bij elke stap aangeven. We kunnen proberen de Q-tabel te visualiseren door in elke cel een vector te tekenen die in de gewenste bewegingsrichting wijst. Voor de eenvoud tekenen we een kleine cirkel in plaats van een pijlpunt.

<img src="../../../../translated_images/nl/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Het beleid controleren

Omdat de Q-Table de ‘aantrekkelijkheid’ van elke actie in elke toestand weergeeft, kunnen we die vrij eenvoudig gebruiken om de efficiënte navigatie in onze wereld te bepalen. In het eenvoudigste geval selecteren we de actie die overeenkomt met de hoogste waarde in de Q-Table: (codeblok 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Als je de bovenstaande code meerdere keren uitvoert, merk je misschien dat deze soms ‘vastloopt’ en dat je in het notebook op de knop STOP moet drukken om de uitvoering te onderbreken. Dit gebeurt omdat er situaties kunnen zijn waarin twee toestanden elkaar aanwijzen wat betreft de optimale Q-waarde. In dat geval blijven de agenten onbeperkt tussen die toestanden heen en weer bewegen.

## 🚀Uitdaging

> **Taak 1:** Pas de `walk` functie aan om de maximale padlengte te beperken tot een bepaald aantal stappen (bijvoorbeeld 100), en kijk hoe de bovenstaande code af en toe deze waarde teruggeeft.

> **Taak 2:** Pas de `walk` functie aan zodat deze niet teruggaat naar plaatsen waar de agent eerder al is geweest. Zo voorkom je dat `walk` in een lus blijft hangen, maar de agent kan nog steeds ‘gevangen’ raken op een plek waaruit hij niet kan ontsnappen.

## Navigatie

Een beter navigatiebeleid zou het beleid zijn dat we tijdens de training hebben gebruikt en dat exploitatie en exploratie combineert. Volgens dit beleid selecteren we elke actie met een bepaalde waarschijnlijkheid, evenredig aan de waarden in de Q-Table. Deze strategie kan er nog steeds toe leiden dat de agent terugkeert naar een positie die hij al heeft verkend, maar zoals je in de onderstaande code kunt zien, resulteert dit in een zeer kort gemiddeld pad naar de gewenste locatie (bedenk dat `print_statistics` de simulatie 100 keer uitvoert): (codeblok 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Na het uitvoeren van deze code zou de gemiddelde padlengte veel kleiner moeten zijn dan hiervoor, ergens tussen 3 en 6.

## Het leerproces onderzoeken

Zoals we hebben vermeld, is het leerproces een evenwicht tussen het verkennen en het benutten van verworven kennis over de structuur van de probleemruimte. We hebben gezien dat de resultaten van het leren (het vermogen om een agent te helpen een kort pad naar het doel te vinden) zijn verbeterd, maar het is ook interessant om te zien hoe de gemiddelde padlengte zich tijdens het leerproces ontwikkelt:

<img src="../../../../translated_images/nl/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

De leerresultaten kunnen als volgt worden samengevat:

- **De gemiddelde padlengte neemt toe**. Wat we hier zien, is dat de gemiddelde padlengte aanvankelijk toeneemt. Dit komt waarschijnlijk doordat we, wanneer we niets over de omgeving weten, gemakkelijk in ongunstige toestanden terechtkomen, zoals water of een wolf. Naarmate we meer leren en die kennis gaan gebruiken, kunnen we de omgeving langer verkennen, maar we weten nog steeds niet goed waar de appels zich bevinden.

- **De padlengte neemt af naarmate we meer leren**. Zodra we genoeg hebben geleerd, kan de agent het doel gemakkelijker bereiken en begint de padlengte af te nemen. We blijven echter verkennen, waardoor we vaak van het beste pad afwijken en nieuwe mogelijkheden onderzoeken. Daardoor wordt het pad langer dan optimaal.

- **De lengte neemt plotseling toe**. Wat we ook in deze grafiek zien, is dat de lengte op een bepaald moment plotseling toenam. Dit wijst op het stochastische karakter van het proces en laat zien dat we de Q-Table-coëfficiënten op een bepaald moment kunnen ‘bederven’ door ze met nieuwe waarden te overschrijven. Idealiter beperken we dit door de leersnelheid te verlagen (bijvoorbeeld door tegen het einde van de training de waarden in de Q-Table slechts met een kleine hoeveelheid aan te passen).

Over het algemeen is het belangrijk om te onthouden dat het succes en de kwaliteit van het leerproces sterk afhangen van parameters zoals de leersnelheid, het verval van de leersnelheid en de kortingsfactor. Deze worden vaak **hyperparameters**, genoemd om ze te onderscheiden van **parameters**, die we tijdens de training optimaliseren (bijvoorbeeld Q-Table-coëfficiënten). Het proces waarbij de beste waarden voor hyperparameters worden gevonden, heet **hyperparameteroptimalisatie**, en verdient een afzonderlijk onderwerp.

## [Quiz na de les](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Opdracht 
[Een realistischere wereld](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dit document is vertaald met behulp van de AI vertaaldienst [Co-op Translator](https://github.com/Azure/co-op-translator). Hoewel we streven naar nauwkeurigheid, dient u er rekening mee te houden dat geautomatiseerde vertalingen fouten of onnauwkeurigheden kunnen bevatten. Het originele document in de oorspronkelijke taal moet worden beschouwd als de gezaghebbende bron. Voor kritieke informatie wordt professionele menselijke vertaling aanbevolen. Wij zijn niet aansprakelijk voor eventuele misverstanden of verkeerde interpretaties die voortvloeien uit het gebruik van deze vertaling.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->