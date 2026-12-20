# Úvod do posilňovaného učenia a Q-Learningu

![Prehľad posilňovaného učenia v strojovom učení vo forme sketchnotu](../../../../translated_images/sk/ml-reinforcement.94024374d63348db.webp)
> Sketchnot vytvorila [Tomomi Imura](https://www.twitter.com/girlie_mac)

Posilňované učenie zahŕňa tri dôležité pojmy: agenta, určitý počet stavov a množinu akcií pre každý stav. Keď agent vykoná akciu v určenom stave, získa odmenu. Predstavte si znova počítačovú hru Super Mario. Vy ste Mario, ste v úrovni hry a stojíte vedľa okraja útesu. Nad vami je minca. To, že ste Mario, nachádzate sa v úrovni hry a ste na konkrétnej pozícii... to je váš stav. Posun o jeden krok doprava ((akcia)) vás dostane za okraj, čo by vám prinieslo nízke číselné skóre. Stlačením tlačidla skoku by ste však získali bod a zostali nažive. To je pozitívny výsledok, za ktorý by ste mali dostať kladné číselné skóre.

Pomocou posilňovaného učenia a simulátora (hry)sa môžete naučiť hrať tak, aby ste maximalizovali odmenu — zostali nažive a získali čo najviac bodov.

[![Úvod do posilňovaného učenia](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknutím na obrázok vyššie si vypočujete Dmitryho rozprávať o posilňovanom učení

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Predpoklady a nastavenie

V tejto lekcii budeme experimentovať s kódom v Pythone. Kód Jupyter Notebooku z tejto lekcie by ste mali vedieť spustiť na svojom počítači alebo v cloude.

Môžete otvoriť [notebook lekcie](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) a postupovať podľa lekcie.

> **Poznámka:** Ak tento kód otvárate z cloudu, musíte tiež stiahnuť súbor [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) používaný v kóde notebooku. Uložte ho do rovnakého priečinka ako notebook. Uistite sa, že sú nainštalované `numpy`, `matplotlib`, ako aj `opencv-python` sú nainštalované (`pip install numpy matplotlib opencv-python`), keďže `rlboard.py` používa OpenCV (`cv2`) na vykreslenie hracej plochy.

## Úvod

V tejto lekcii preskúmame svet **[Petra a vlka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inšpirovaný hudobnou rozprávkou ruského skladateľa, [Sergeja Prokofieva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Použijeme **posilňované učenie** na to, aby Peter preskúmal svoje prostredie, zbieral chutné jablká a vyhol sa stretnutiu s vlkom.

**Posilňované učenie** (PU) je technika učenia, ktorá nám umožňuje naučiť sa optimálne správanie **agenta** v určitom **prostredí** prostredníctvom mnohých experimentov. Agent v tomto prostredí by mal mať nejaký **cieľ**, určený **funkciou odmeny**.

## Prostredie

Pre zjednodušenie predpokladajme, že Petrov svet je štvorcová hracia plocha s rozmermi `width` x `height`, ako je táto:

![Petrovo prostredie](../../../../translated_images/sk/environment.40ba3cb66256c93f.webp)

Každé políčko na tejto hracej ploche môže byť:

* **zem**, po ktorej môžu Peter a ostatné tvory chodiť.
* **voda**, po ktorej, ako iste viete, chodiť nemôžete.
* strom **strom** alebo **tráva**, miesto, kde si môžete oddýchnuť.
* jablko **jablko**, ktoré predstavuje niečo, čo by Peter rád našiel, aby sa mohol najesť.
* vlk **vlk**, ktorému sa treba vyhnúť, pretože je nebezpečný.

Existuje samostatný modul Pythonu [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), ktorý obsahuje kód na prácu s týmto prostredím. Keďže tento kód nie je dôležitý na pochopenie našich konceptov, importujeme modul a použijeme ho na vytvorenie ukážkovej hracej plochy (blok kódu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Tento kód by mal vypísať obrázok prostredia podobný tomu vyššie.

## Akcie a politika

V našom príklade je Petrovým cieľom nájsť jablko a zároveň sa vyhnúť vlkovi a ostatným prekážkam. Na to môže jednoducho chodiť, kým jablko nenájde.

Na každej pozícii si teda môže vybrať jednu z nasledujúcich akcií: hore, dole, doľava a doprava.

Tieto akcie definujeme ako slovník a priradíme im dvojice zodpovedajúcich zmien súradníc. Napríklad posun doprava (`R`) by zodpovedal dvojici `(1,0)`. (blok kódu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Stručne povedané, stratégia a cieľ tohto scenára sú takéto:

- **Stratégia**, nášho agenta (Petra) je definovaná takzvanou **politikou**. Politika je funkcia, ktorá pre daný stav vracia akciu. V našom prípade je stav problému reprezentovaný hracou plochou vrátane aktuálnej pozície hráča.

- **Cieľom**, posilňovaného učenia je napokon naučiť sa dobrú politiku, ktorá nám umožní problém efektívne vyriešiť. Ako východiskový bod však zvážme najjednoduchšiu politiku nazývanú **náhodná prechádzka**.

## Náhodná prechádzka

Najprv vyriešme náš problém implementáciou stratégie náhodnej prechádzky. Pri náhodnej prechádzke náhodne vyberáme ďalšiu akciu z povolených akcií, kým nedosiahneme jablko (blok kódu 3).

1. Implementujte náhodnú prechádzku pomocou nasledujúceho kódu:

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

    Volanie funkcie `walk` by malo vrátiť dĺžku príslušnej trasy, ktorá sa môže pri každom spustení líšiť. 

1. Spustite experiment s prechádzkou viackrát (napríklad 100-krát)a vypíšte výsledné štatistiky (blok kódu 4):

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

    Všimnite si, že priemerná dĺžka trasy je približne 30 až 40 krokov, čo je pomerne veľa, keďže priemerná vzdialenosť k najbližšiemu jablku je približne 5 až 6 krokov.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcia odmeny

Aby bola naša politika inteligentnejšia, musíme pochopiť, ktoré ťahy sú „lepšie“ než ostatné. Na to musíme definovať náš cieľ.

Cieľ možno definovať pomocou **funkcie odmeny**, ktorá vráti číselnú hodnotu skóre pre každý stav. Čím vyššie číslo, tým lepšia je hodnota odmeny. (blok kódu 5)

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

Zaujímavé na funkciách odmeny je, že vo väčšine prípadov *dostaneme významnú odmenu až na konci hry*. To znamená, že náš algoritmus by si mal nejako zapamätať „dobré“ kroky vedúce ku kladnej odmene na konci a zvýšiť ich dôležitosť. Podobne by sme mali odrádzať od všetkých ťahov, ktoré vedú k zlým výsledkom.

## Q-Learning

Algoritmus, o ktorom tu budeme hovoriť, sa nazýva **Q-Learning**. V tomto algoritme je politika definovaná funkciou (alebo dátovou štruktúrou) nazývanou **Q-tabuľka**. Zaznamenáva „vhodnosť“ každej akcie v danom stave.

Nazýva sa Q-tabuľka, pretože ju často najpohodlnejšie reprezentuje tabuľka alebo viacrozmerné pole. Keďže naša hracia plocha má rozmery `width` x `height`, môžeme Q-tabuľku reprezentovať pomocou poľa numpy s tvarom `width` x `height` x `len(actions)`: (blok kódu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Všimnite si, že všetky hodnoty Q-tabuľky inicializujeme na rovnakú hodnotu, v našom prípade na 0,25. To zodpovedá politike „náhodnej prechádzky“, pretože všetky ťahy v každom stave sú rovnako dobré. Q-tabuľku môžeme odovzdať funkcii `plot` na vizualizáciu tabuľky na hracej ploche: `m.plot(Q)`.

![Petrovo prostredie](../../../../translated_images/sk/env_init.04e8f26d2d60089e.webp)

V strede každého políčka je „šípka“, ktorá označuje preferovaný smer pohybu. Keďže všetky smery sú rovnocenné, zobrazí sa bodka.

Teraz musíme spustiť simuláciu, preskúmať naše prostredie a naučiť sa lepšie rozloženie hodnôt Q-tabuľky, vďaka ktorému nájdeme cestu k jablku oveľa rýchlejšie.

## Podstata Q-Learningu: Bellmanova rovnica

Keď sa začneme pohybovať, každá akcia bude mať priradenú odmenu, t. j. teoreticky môžeme vybrať ďalšiu akciu podľa najvyššej okamžitej odmeny. Vo väčšine stavov nás však ťah nepriblíži k cieľu, ktorým je dosiahnuť jablko, a preto nemôžeme hneď rozhodnúť, ktorý smer je lepší.

> Pamätajte, že nezáleží na okamžitom výsledku, ale na konečnom výsledku, ktorý získame na konci simulácie.

Aby sme zohľadnili toto oneskorené odmeňovanie, musíme použiť princípy **[dynamického programovania](https://en.wikipedia.org/wiki/Dynamic_programming)**, ktoré nám umožňujú uvažovať o našom probléme rekurzívne.

Predpokladajme, že sa teraz nachádzame v stave *s*, a chceme prejsť do nasledujúceho stavu *s'*. Tým získame okamžitú odmenu *r(s,a)*, určenú funkciou odmeny, a tiež určitú budúcu odmenu. Ak predpokladáme, že naša Q-tabuľka správne vyjadruje „atraktívnosť“ každej akcie, potom v stave *s'* vyberieme akciu *a* zodpovedajúcu maximálnej hodnote *Q(s',a')*. Najlepšia možná budúca odmena, ktorú môžeme získať v stave *s* bude teda určená ako `max`<sub>a'</sub>*Q(s',a')* (maximum sa tu počíta cez všetky možné akcie *a'* v stave *s'*).

Tým získame **Bellmanov vzorec** na výpočet hodnoty Q-tabuľky v stave *s*, pre akciu *a*:

<img src="../../../../translated_images/sk/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Tu γ označuje takzvaný **diskontný faktor** ktorý určuje, do akej miery máme uprednostňovať aktuálnu odmenu pred budúcou odmenou a naopak.

## Učiaci sa algoritmus

Na základe vyššie uvedenej rovnice teraz môžeme zapísať pseudokód nášho učiaceho sa algoritmu:

* Inicializujte Q-tabuľku Q rovnakými číslami pre všetky stavy a akcie
* Nastavte rýchlosť učenia α ← 1
* Mnohokrát zopakujte simuláciu
   1. Začnite na náhodnej pozícii
   1. Opakujte
        1. Vyberte akciu *a* v stave *s*
        2. Vykonajte akciu presunom do nového stavu *s'*
        3. Ak nastane podmienka konca hry alebo je celková odmena príliš nízka, ukončite simuláciu  
        4. Vypočítajte odmenu *r* v novom stave
        5. Aktualizujte funkciu Q podľa Bellmanovej rovnice: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aktualizujte celkovú odmenu a znížte α.

## Využívanie verzus skúmanie

V uvedenom algoritme sme neurčili, ako presne máme vybrať akciu v kroku 2.1. Ak akciu vyberáme náhodne, budeme náhodne **skúmať** prostredie a je dosť pravdepodobné, že budeme často umierať a skúmať oblasti, do ktorých by sme sa za normálnych okolností nevydali. Alternatívnym prístupom by bolo **využívať** hodnoty Q-tabuľky, ktoré už poznáme, a vybrať tak najlepšiu akciu (s vyššou hodnotou v Q-tabuľke) v stave *s*. To nám však zabráni skúmať iné stavy a je pravdepodobné, že nenájdeme optimálne riešenie.

Najlepším prístupom je teda nájsť rovnováhu medzi skúmaním a využívaním. Dosiahnuť to možno výberom akcie v stave *s* s pravdepodobnosťami úmernými hodnotám v Q-tabuľke. Na začiatku, keď sú všetky hodnoty Q-tabuľky rovnaké, to zodpovedá náhodnému výberu. Keď sa však o prostredí dozvieme viac, budeme častejšie nasledovať optimálnu trasu a zároveň občas umožníme agentovi vybrať si nepreskúmanú cestu.

## Implementácia v Pythone

Teraz sme pripravení implementovať učiaci sa algoritmus. Ešte predtým potrebujeme funkciu, ktorá prevedie ľubovoľné čísla v Q-tabuľke na vektor pravdepodobností pre zodpovedajúce akcie.

1. Vytvorte funkciu `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Do pôvodného vektora pridáme niekoľko `eps` aby sme sa v počiatočnom prípade, keď sú všetky zložky vektora rovnaké, vyhli deleniu nulou.

Spustite učiaci sa algoritmus v 5000 experimentoch, ktoré sa tiež nazývajú **epochy**: (blok kódu 8)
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

Po spustení tohto algoritmu by sa Q-tabuľka mala aktualizovať hodnotami, ktoré vyjadrujú atraktívnosť rôznych akcií v každom kroku. Q-tabuľku môžeme vizualizovať tak, že v každom políčku vykreslíme vektor smerujúci požadovaným smerom pohybu. Pre zjednodušenie namiesto hrotu šípky nakreslíme malý kruh.

<img src="../../../../translated_images/sk/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kontrola politiky

Keďže Q-Table uvádza „atraktívnosť“ každej akcie v každom stave, môžeme ju jednoducho použiť na určenie efektívnej navigácie v našom svete. V najjednoduchšom prípade môžeme vybrať akciu zodpovedajúcu najvyššej hodnote v Q-Table: (blok kódu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ak vyššie uvedený kód vyskúšate niekoľkokrát, môžete si všimnúť, že sa niekedy „zasekne“ a na jeho prerušenie musíte v notebooku stlačiť tlačidlo STOP. Stáva sa to preto, že môžu nastať situácie, keď dva stavy na základe optimálnej hodnoty Q „ukazujú“ jeden na druhý. Agent sa potom medzi týmito stavmi pohybuje donekonečna.

## 🚀Výzva

> **Úloha 1:** Upravte `walk` funkciu tak, aby obmedzovala maximálnu dĺžku cesty na určitý počet krokov (napríklad 100), a sledujte, ako vyššie uvedený kód občas vráti túto hodnotu.

> **Úloha 2:** Upravte `walk` funkciu tak, aby sa nevracala na miesta, na ktorých už predtým bola. Tým sa zabráni `walk` uviaznuť v cykle, agent však stále môže skončiť „uväznený“ na mieste, z ktorého nedokáže uniknúť.

## Navigácia

Lepšia navigačná stratégia by bola tá, ktorú sme použili počas trénovania a ktorá kombinuje využívanie naučených poznatkov s prieskumom. V rámci tejto stratégie budeme vyberať každú akciu s určitou pravdepodobnosťou, úmernou hodnotám v Q-Table. Výsledkom tejto stratégie môže byť, že sa agent vráti na pozíciu, ktorú už preskúmal, ale ako vidíte z nižšie uvedeného kódu, priemerná cesta k požadovanému cieľu je veľmi krátka (pamätajte, že `print_statistics` spustí simuláciu 100-krát): (blok kódu 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Po spustení tohto kódu by ste mali dosiahnuť oveľa kratšiu priemernú dĺžku cesty než predtým, približne 3 až 6.

## Skúmanie procesu učenia

Ako sme už spomenuli, proces učenia predstavuje rovnováhu medzi prieskumom a využívaním získaných poznatkov o štruktúre problémového priestoru. Videli sme, že výsledky učenia sa (schopnosť pomôcť agentovi nájsť krátku cestu k cieľu) sa zlepšili, no zaujímavé je aj sledovať, ako sa počas učenia mení priemerná dĺžka cesty:

<img src="../../../../translated_images/sk/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Zistenia z učenia možno zhrnúť takto:

- **Priemerná dĺžka cesty sa predlžuje**. Vidíme, že priemerná dĺžka cesty sa najprv predlžuje. Pravdepodobne je to spôsobené tým, že keď o prostredí nič nevieme, ľahko uviazneme v nevýhodných stavoch, napríklad vo vode alebo pri vlkovi. Keď sa dozvedáme viac a začíname tieto poznatky využívať, dokážeme prostredie skúmať dlhšie, stále však ešte dobre nevieme, kde sa nachádzajú jablká.

- **Keď sa učíme viac, dĺžka cesty sa skracuje**. Keď sa naučíme dosť, agent ľahšie dosiahne cieľ a dĺžka cesty sa začne skracovať. Stále však ponechávame priestor na prieskum, takže často odbočíme od najlepšej cesty a skúmame nové možnosti, čím sa cesta predĺži oproti optimálnej dĺžke.

- **Dĺžka sa náhle predĺži**. Na tomto grafe vidíme aj to, že sa v istom okamihu dĺžka náhle predĺžila. Poukazuje to na stochastickú povahu procesu a na to, že v určitom okamihu môžeme „pokaziť“ koeficienty Q-Table tým, že ich prepíšeme novými hodnotami. V ideálnom prípade by sme to mali obmedziť znížením miery učenia (napríklad ku koncu trénovania upravujeme hodnoty Q-Table len o malú hodnotu).

Celkovo je dôležité pamätať na to, že úspech a kvalita procesu učenia výrazne závisia od parametrov, ako sú miera učenia, jej postupné znižovanie a diskontný faktor. Tieto parametre sa často nazývajú **hyperparametre**, aby sme ich odlíšili od **parametrov**, ktoré optimalizujeme počas trénovania (napríklad koeficientov Q-Table). Proces hľadania najlepších hodnôt hyperparametrov sa nazýva **optimalizácia hyperparametrov**, a zaslúži si samostatnú tému.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadanie 
[Realistickejší svet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->