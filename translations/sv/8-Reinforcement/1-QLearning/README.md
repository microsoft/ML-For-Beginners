# Introduktion till förstärkningsinlärning och Q-inlärning

![Sammanfattning av förstärkningsinlärning inom maskininlärning i en sketchnote](../../../../translated_images/sv/ml-reinforcement.94024374d63348db.webp)
> Sketchnote av [Tomomi Imura](https://www.twitter.com/girlie_mac)

Förstärkningsinlärning omfattar tre viktiga begrepp: agenten, olika tillstånd och en uppsättning handlingar för varje tillstånd. När agenten utför en handling i ett visst tillstånd får den en belöning. Föreställ dig återigen datorspelet Super Mario. Du är Mario i en spelvärld, och står bredvid kanten av ett stup. Ovanför dig finns ett mynt. Att du är Mario på en spelbana, på en viss position ... det är ditt tillstånd. Att ta ett steg åt höger (en handling) tar dig över kanten, vilket skulle ge dig ett lågt numeriskt poängtal. Men om du trycker på hoppknappen får du en poäng och överlever. Det är ett positivt resultat och bör ge dig ett positivt numeriskt poängtal.

Genom att använda förstärkningsinlärning och en simulator (spelet), kan du lära dig hur du spelar spelet för att maximera belöningen, det vill säga överleva och få så många poäng som möjligt.

[![Introduktion till förstärkningsinlärning](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klicka på bilden ovan för att höra Dmitry prata om förstärkningsinlärning

## [Förberedande quiz](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Förkunskaper och installation

I den här lektionen ska vi experimentera med Python-kod. Du bör kunna köra Jupyter Notebook-koden från lektionen, antingen på din dator eller någonstans i molnet.

Du kan öppna [lektionens notebook](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) och följa lektionen medan du bygger.

> **Obs:** Om du öppnar den här koden från molnet måste du också hämta [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) filen, som används i notebook-koden. Lägg den i samma katalog som notebook-filen. Se till att `numpy`, `matplotlib`och `opencv-python` är installerade (`pip install numpy matplotlib opencv-python`), eftersom `rlboard.py` använder OpenCV (`cv2`) för att återge spelplanen.

## Introduktion

I den här lektionen utforskar vi världen i **[Peter och vargen](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, som bygger på en musikalisk saga av den ryske kompositören [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vi använder **förstärkningsinlärning** för att låta Peter utforska sin omgivning, samla goda äpplen och undvika att möta vargen.

**Förstärkningsinlärning** (FI) är en inlärningsteknik som låter oss lära oss ett optimalt beteende hos en **agent** i en viss **omgivning** genom att utföra många experiment. En agent i den här omgivningen bör ha ett **mål**, som definieras av en **belöningsfunktion**.

## Omgivningen

För enkelhetens skull kan vi betrakta Peters värld som en kvadratisk spelplan med storleken `width` x `height`, så här:

![Peters omgivning](../../../../translated_images/sv/environment.40ba3cb66256c93f.webp)

Varje ruta på spelplanen kan innehålla något av följande:

* **mark**, där Peter och andra varelser kan gå.
* **vatten**, där man naturligtvis inte kan gå.
* ett **träd** eller **gräs**, en plats där man kan vila.
* ett **äpple**, som föreställer något Peter gärna hittar för att få mat.
* en **varg**, som är farlig och bör undvikas.

Det finns en separat Python-modul [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), som innehåller koden för att arbeta med den här omgivningen. Eftersom koden inte är viktig för att förstå våra begrepp importerar vi modulen och använder den för att skapa exempelspelplanen (kodblock 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Den här koden bör skriva ut en bild av omgivningen som liknar den ovan.

## Handlingar och policy

I vårt exempel är Peters mål att hitta ett äpple och samtidigt undvika vargen och andra hinder. För att göra det kan han helt enkelt gå omkring tills han hittar ett äpple.

Därför kan han på varje position välja mellan följande handlingar: upp, ned, vänster och höger.

Vi definierar dessa handlingar som en ordlista och kopplar dem till par av motsvarande koordinatförändringar. Att till exempel gå åt höger (`R`) motsvarar ett par `(1,0)`. (kodblock 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Sammanfattningsvis ser strategin och målet för det här scenariot ut så här:

- **Strategin**, för vår agent (Peter) definieras av en så kallad **policy**. En policy är en funktion som returnerar handlingen för ett givet tillstånd. I vårt fall representeras problemets tillstånd av spelplanen, inklusive spelarens aktuella position.

- **Målet**, med förstärkningsinlärning är att så småningom lära sig en bra policy som gör att vi kan lösa problemet effektivt. Som utgångspunkt ska vi dock betrakta den enklaste policyn, som kallas **slumpmässig förflyttning**.

## Slumpmässig förflyttning

Låt oss först lösa problemet genom att implementera en strategi med slumpmässig förflyttning. Då väljer vi slumpmässigt nästa handling bland de tillåtna handlingarna tills vi når äpplet (kodblock 3).

1. Implementera slumpmässig förflyttning med koden nedan:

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

    Anropet till `walk` bör returnera längden på den aktuella vägen, som kan variera från en körning till en annan. 

1. Kör förflyttningsexperimentet flera gånger (till exempel 100), och skriv ut den resulterande statistiken (kodblock 4):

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

    Observera att en vägs genomsnittliga längd är omkring 30–40 steg, vilket är ganska mycket med tanke på att det genomsnittliga avståndet till närmaste äpple är omkring 5–6 steg.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Belöningsfunktion

För att göra vår policy mer intelligent behöver vi förstå vilka förflyttningar som är ”bättre” än andra. För att göra det måste vi definiera vårt mål.

Målet kan definieras med hjälp av en **belöningsfunktion**, som returnerar ett poängvärde för varje tillstånd. Ju högre tal, desto bättre är belöningsfunktionen. (kodblock 5)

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

En intressant sak med belöningsfunktioner är att vi i de flesta fall *bara får en betydande belöning i slutet av spelet*. Det innebär att vår algoritm på något sätt bör komma ihåg ”bra” steg som leder till en positiv belöning i slutet och öka deras betydelse. På samma sätt bör alla förflyttningar som leder till dåliga resultat motverkas.

## Q-inlärning

En algoritm som vi ska gå igenom här kallas **Q-inlärning**. I den här algoritmen definieras policyn av en funktion (eller en datastruktur) som kallas en **Q-tabell**. Den registrerar hur ”bra” varje handling är i ett givet tillstånd.

Den kallas en Q-tabell eftersom det ofta är praktiskt att representera den som en tabell eller flerdimensionell array. Eftersom vår spelplan har dimensionerna `width` x `height`, kan vi representera Q-tabellen med en numpy-array med formen `width` x `height` x `len(actions)`: (kodblock 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Lägg märke till att vi initierar alla värden i Q-tabellen med samma värde, i vårt fall 0,25. Det motsvarar policyn med ”slumpmässig förflyttning”, eftersom alla förflyttningar i varje tillstånd är lika bra. Vi kan skicka Q-tabellen till `plot` funktionen för att visualisera tabellen på spelplanen: `m.plot(Q)`.

![Peters omgivning](../../../../translated_images/sv/env_init.04e8f26d2d60089e.webp)

I mitten av varje ruta finns en ”pil” som anger den föredragna rörelseriktningen. Eftersom alla riktningar är likvärdiga visas en punkt.

Nu behöver vi köra simuleringen, utforska omgivningen och lära oss en bättre fördelning av Q-tabellens värden. Då kan vi hitta vägen till äpplet mycket snabbare.

## Kärnan i Q-inlärning: Bellmanekvationen

När vi börjar röra oss får varje handling en motsvarande belöning. I teorin kan vi alltså välja nästa handling utifrån den högsta omedelbara belöningen. I de flesta tillstånd leder förflyttningen dock inte till målet att nå äpplet, och därför kan vi inte direkt avgöra vilken riktning som är bättre.

> Kom ihåg att det inte är det omedelbara resultatet som spelar roll, utan slutresultatet som vi får i slutet av simuleringen.

För att ta hänsyn till den fördröjda belöningen behöver vi använda principerna för **[dynamisk programmering](https://en.wikipedia.org/wiki/Dynamic_programming)**, som låter oss tänka rekursivt kring problemet.

Anta att vi nu befinner oss i tillståndet *s*, och vill gå till nästa tillstånd *s'*. Genom att göra det får vi den omedelbara belöningen *r(s,a)*, som definieras av belöningsfunktionen, samt en framtida belöning. Om vi antar att vår Q-tabell korrekt återspeglar hur ”attraktiv” varje handling är, väljer vi i tillståndet *s'* en handling *a* som motsvarar det högsta värdet på *Q(s',a')*. Den bästa möjliga framtida belöningen vi kan få i tillståndet *s* definieras då som `max`<sub>a'</sub>*Q(s',a')* (maximum beräknas här över alla möjliga handlingar *a'* i tillståndet *s'*).

Detta ger **Bellmanformeln** för att beräkna värdet i Q-tabellen för tillståndet *s*, givet handlingen *a*:

<img src="../../../../translated_images/sv/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Här är γ den så kallade **diskonteringsfaktorn** som avgör i vilken grad du bör föredra den aktuella belöningen framför den framtida belöningen, och tvärtom.

## Inlärningsalgoritm

Med ekvationen ovan kan vi nu skriva pseudokod för vår inlärningsalgoritm:

* Initiera Q-tabellen Q med samma tal för alla tillstånd och handlingar
* Sätt inlärningshastigheten α ← 1
* Upprepa simuleringen många gånger
   1. Börja på en slumpmässig position
   1. Upprepa
        1. Välj en handling *a* i tillståndet *s*
        2. Utför handlingen genom att gå till ett nytt tillstånd *s'*
        3. Om vi når ett spelslutsvillkor eller den totala belöningen är för liten avslutar vi simuleringen  
        4. Beräkna belöningen *r* i det nya tillståndet
        5. Uppdatera Q-funktionen enligt Bellmanekvationen: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Uppdatera den totala belöningen och minska α.

## Utnyttja eller utforska

I algoritmen ovan angav vi inte exakt hur vi ska välja en handling i steg 2.1. Om vi väljer handlingen slumpmässigt kommer vi att utforska **omgivningen** slumpmässigt, och det är också ganska troligt att vi ofta dör och utforskar områden som vi normalt inte skulle gå till. Ett alternativ är att **utnyttja** de Q-tabellsvärden vi redan känner till och därmed välja den bästa handlingen (med ett högre Q-tabellvärde) i tillståndet *s*. Detta hindrar oss dock från att utforska andra tillstånd, och det är troligt att vi då inte hittar den optimala lösningen.

Det bästa är alltså att hitta en balans mellan utforskning och utnyttjande. Det kan vi göra genom att välja handling i tillståndet *s* med sannolikheter som står i proportion till värdena i Q-tabellen. I början, när alla värden i Q-tabellen är likadana, motsvarar det ett slumpmässigt val. Men när vi lär oss mer om omgivningen blir det mer sannolikt att vi följer den optimala vägen, samtidigt som agenten då och då får välja en outforskad väg.

## Python-implementering

Nu är vi redo att implementera inlärningsalgoritmen. Innan vi gör det behöver vi också en funktion som omvandlar godtyckliga tal i Q-tabellen till en sannolikhetsvektor för motsvarande handlingar.

1. Skapa en funktion `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Vi lägger till några `eps` i den ursprungliga vektorn för att undvika division med 0 i det inledande fallet, när alla vektorns komponenter är identiska.

Kör inlärningsalgoritmen genom 5000 experiment, som också kallas **epoker**: (kodblock 8)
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

När algoritmen har körts bör Q-tabellen ha uppdaterats med värden som anger hur attraktiva olika handlingar är i varje steg. Vi kan försöka visualisera Q-tabellen genom att rita en vektor i varje ruta som pekar i den önskade rörelseriktningen. För enkelhetens skull ritar vi en liten cirkel i stället för en pilspets.

<img src="../../../../translated_images/sv/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kontrollera policyn

Eftersom Q-Table listar hur ”attraktiva” de olika handlingarna är i varje tillstånd är det ganska enkelt att använda den för att definiera en effektiv navigering i vår värld. I det enklaste fallet kan vi välja den handling som motsvarar det högsta värdet i Q-Table: (kodblock 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Om du kör koden ovan flera gånger kanske du märker att den ibland ”hänger sig”, och att du måste trycka på STOP-knappen i anteckningsboken för att avbryta den. Det beror på att det kan uppstå situationer där två tillstånd ”pekar” på varandra vad gäller optimalt Q-värde. Då fortsätter agenten att röra sig mellan dessa tillstånd i all oändlighet.

## 🚀Utmaning

> **Uppgift 1:** Ändra `walk` funktionen så att den begränsar den maximala banlängden till ett visst antal steg (säg 100), och se hur koden ovan ibland returnerar det här värdet.

> **Uppgift 2:** Ändra `walk` funktionen så att den inte går tillbaka till platser den redan har besökt. Det här hindrar `walk` från att hamna i en loop, men agenten kan fortfarande bli ”fast” på en plats som den inte kan ta sig bort från.

## Navigering

En bättre navigeringspolicy vore den vi använde under träningen, som kombinerar exploatering och utforskning. Med den här policyn väljer vi varje handling med en viss sannolikhet, proportionell mot värdena i Q-Table. Den här strategin kan fortfarande göra att agenten återvänder till en plats den redan har utforskat, men som du kan se av koden nedan ger den en mycket kort genomsnittlig väg till den önskade platsen (kom ihåg att `print_statistics` kör simuleringen 100 gånger): (kodblock 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

När du har kört den här koden bör du få en mycket kortare genomsnittlig banlängd än tidigare, i intervallet 3–6.

## Undersöka inlärningsprocessen

Som vi har nämnt är inlärningsprocessen en balans mellan utforskning och utnyttjande av den kunskap man har fått om problemområdets struktur. Vi har sett att resultaten av inlärningen (förmågan att hjälpa en agent att hitta en kort väg till målet) har förbättrats, men det är också intressant att se hur den genomsnittliga banlängden förändras under inlärningsprocessen:

<img src="../../../../translated_images/sv/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Inlärningen kan sammanfattas så här:

- **Den genomsnittliga banlängden ökar**. Här ser vi att den genomsnittliga banlängden först ökar. Det beror troligen på att vi, när vi inte vet något om miljön, lätt hamnar i dåliga tillstånd, som vatten eller varg. När vi lär oss mer och börjar använda den kunskapen kan vi utforska miljön längre, men vi vet fortfarande inte särskilt väl var äpplena finns.

- **Banlängden minskar i takt med att vi lär oss mer**. När vi har lärt oss tillräckligt blir det lättare för agenten att nå målet, och banlängden börjar minska. Vi fortsätter dock att utforska, så vi avviker ofta från den bästa vägen och undersöker nya alternativ, vilket gör banan längre än den optimala.

- **Banlängden ökar plötsligt**. Vi ser också i diagrammet att banlängden vid ett tillfälle ökade plötsligt. Det visar att processen är stokastisk och att vi ibland kan ”förstöra” Q-Table-koefficienterna genom att skriva över dem med nya värden. Detta bör helst minimeras genom att sänka inlärningstakten (till exempel genom att bara justera Q-Table-värdena lite i slutet av träningen).

Sammantaget är det viktigt att komma ihåg att inlärningsprocessens framgång och kvalitet i hög grad beror på parametrar som inlärningstakt, avtagande inlärningstakt och diskonteringsfaktor. Dessa kallas ofta **hyperparametrar**, för att skilja dem från **parametrar**, som vi optimerar under träningen (till exempel Q-Table-koefficienter). Processen att hitta de bästa värdena för hyperparametrarna kallas **hyperparameteroptimering**, och förtjänar ett eget avsnitt.

## [Quiz efter föreläsningen](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Uppgift 
[En mer realistisk värld](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Ansvarsfriskrivning**:
Detta dokument har översatts med hjälp av AI-översättningstjänsten [Co-op Translator](https://github.com/Azure/co-op-translator). Även om vi strävar efter noggrannhet, var vänlig notera att automatiska översättningar kan innehålla fel eller brister. Det ursprungliga dokumentet på dess modersmål bör betraktas som den auktoritativa källan. För kritisk information rekommenderas professionell mänsklig översättning. Vi ansvarar inte för några missförstånd eller feltolkningar som uppstår till följd av användningen av denna översättning.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->