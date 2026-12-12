# Úvod do posilňovacieho učenia a učenia Q-learning

![Zhrnutie posilňovacieho učenia v strojovom učení vo forme sketchnote](../../../../translated_images/sk/ml-reinforcement.94024374d63348db.webp)
> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

Posilňovacie učenie zahŕňa tri dôležité koncepty: agenta, určité stavy a množinu akcií pre každý stav. Vykonaním akcie v určenom stave dostane agent odmenu. Predstavte si opäť počítačovú hru Super Mario. Ste Mario, nachádzate sa v úrovni hry a stojíte vedľa okraja útesu. Nad vami je minca. To, že ste Mario, nachádzate sa v úrovni hry a ste na konkrétnej pozícii... to je váš stav. Posun o jeden krok doprava (akcia) vás prenesie cez okraj, čo by vám prinieslo nízke číselné skóre. Stlačením tlačidla skoku by ste však získali bod a zostali nažive. To je pozitívny výsledok, za ktorý by ste mali dostať kladné číselné skóre.

Pomocou posilňovacieho učenia a simulátora (hry)sa môžete naučiť hrať hru tak, aby ste maximalizovali odmenu, teda zostali nažive a získali čo najviac bodov.

[![Úvod do posilňovacieho učenia](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknutím na obrázok vyššie si vypočujete Dmitrija rozprávať o posilňovacom učení

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Predpoklady a nastavenie

V tejto lekcii budeme experimentovať s kódom v jazyku Python. Mali by ste vedieť spúšťať kód Jupyter Notebooku z tejto lekcie, buď vo svojom počítači, alebo niekde v cloude.

Môžete otvoriť [notebook lekcie](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) a prejsť si túto lekciu a vytvoriť si ho.

> **Poznámka:** Ak tento kód otvárate z cloudu, musíte si tiež stiahnuť [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) súbor, ktorý sa používa v kóde notebooku. Uložte ho do rovnakého priečinka ako notebook.

## Úvod

V tejto lekcii preskúmame svet **[Petra a vlka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inšpirovaný hudobnou rozprávkou ruského skladateľa [Sergeja Prokofieva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Použijeme **posilňovacie učenie** aby Peter mohol preskúmať svoje prostredie, zbierať chutné jablká a vyhnúť sa stretnutiu s vlkom.

**Posilňovacie učenie** (PU) je učebná technika, ktorá nám umožňuje naučiť sa optimálne správanie **agenta** v určitom **prostredí** prostredníctvom mnohých experimentov. Agent v tomto prostredí by mal mať nejaký **cieľ**, určený **funkciou odmeny**.

## Prostredie

Pre zjednodušenie si predstavme, že Peterov svet tvorí štvorcová doska s rozmermi `width` x `height`, ako je znázornené tu:

![Peterovo prostredie](../../../../translated_images/sk/environment.40ba3cb66256c93f.webp)

Každé políčko na tejto doske môže byť:

* **zem**, po ktorej môžu chodiť Peter a ostatné tvory.
* **voda**, po ktorej, samozrejme, chodiť nemožno.
* strom **strom** alebo **tráva**, miesto, kde si môžete oddýchnuť.
* jablko **jablko**, ktoré predstavuje niečo, čo by Peter rád našiel, aby sa nakŕmil.
* vlk **vlk**, ktorý je nebezpečný a ktorému by ste sa mali vyhnúť.

Existuje samostatný modul Pythonu, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), ktorý obsahuje kód na prácu s týmto prostredím. Keďže tento kód nie je dôležitý na pochopenie našich konceptov, naimportujeme modul a použijeme ho na vytvorenie ukážkovej dosky (blok kódu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Tento kód by mal zobraziť obrázok prostredia podobný tomu vyššie.

## Akcie a politika

V našom príklade by bolo Peterovým cieľom nájsť jablko a pritom sa vyhnúť vlkovi a ostatným prekážkam. Na to môže jednoducho chodiť sem a tam, kým nenájde jablko.

Preto si môže na každej pozícii vybrať jednu z nasledujúcich akcií: hore, dole, doľava a doprava.

Tieto akcie definujeme ako slovník a priradíme im dvojice zodpovedajúcich zmien súradníc. Napríklad pohyb doprava (`R`) by zodpovedal dvojici `(1,0)`. (blok kódu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Stratégia a cieľ tohto scenára sú teda takéto:

- **Stratégia**, nášho agenta (Petra) je určená takzvanou **politikou**. Politika je funkcia, ktorá vracia akciu pre ľubovoľný daný stav. V našom prípade je stav problému reprezentovaný doskou vrátane aktuálnej pozície hráča.

- **Cieľom**, posilňovacieho učenia je napokon naučiť sa dobrú politiku, ktorá nám umožní efektívne vyriešiť problém. Ako východiskový prípad si však predstavme najjednoduchšiu politiku s názvom **náhodná prechádzka**.

## Náhodná prechádzka

Najprv vyriešme náš problém implementáciou stratégie náhodnej prechádzky. Pri náhodnej prechádzke budeme náhodne vyberať ďalšiu akciu z povolených akcií, kým nedosiahneme jablko (blok kódu 3).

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

    Volanie `walk` by malo vrátiť dĺžku príslušnej cesty, ktorá sa môže pri každom spustení líšiť. 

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

    Všimnite si, že priemerná dĺžka cesty je približne 30 až 40 krokov, čo je pomerne veľa, keď vezmeme do úvahy, že priemerná vzdialenosť k najbližšiemu jablku je približne 5 až 6 krokov.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcia odmeny

Aby bola naša politika inteligentnejšia, musíme pochopiť, ktoré pohyby sú „lepšie“ než ostatné. Na to musíme definovať náš cieľ.

Cieľ možno definovať pomocou **funkcie odmeny**, ktorá vráti číselné skóre pre každý stav. Čím vyššie číslo, tým lepšia odmena. (blok kódu 5)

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

Zaujímavé na funkciách odmeny je, že vo väčšine prípadov *dostaneme podstatnú odmenu až na konci hry*. To znamená, že náš algoritmus by si mal nejako zapamätať „dobré“ kroky, ktoré na konci vedú k pozitívnej odmene, a zvýšiť ich dôležitosť. Podobne by sa mali penalizovať všetky pohyby vedúce k zlým výsledkom.

## Q-learning

Algoritmus, o ktorom budeme hovoriť, sa nazýva **Q-learning**. V tomto algoritme je politika definovaná funkciou (alebo dátovou štruktúrou) s názvom **Q-tabuľka**. Zaznamenáva „dobrosť“ každej akcie v danom stave.

Nazýva sa Q-tabuľka, pretože je často praktické reprezentovať ju ako tabuľku alebo viacrozmerné pole. Keďže naša doska má rozmery `width` x `height`, môžeme reprezentovať Q-tabuľku pomocou poľa numpy s tvarom `width` x `height` x `len(actions)`: (blok kódu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Všimnite si, že všetky hodnoty v Q-tabuľke inicializujeme rovnakou hodnotou, v našom prípade 0,25. To zodpovedá politike „náhodnej prechádzky“, pretože všetky pohyby v každom stave sú rovnako dobré. Q-tabuľku môžeme odovzdať funkcii `plot` na vizualizáciu tabuľky na doske: `m.plot(Q)`.

![Peterovo prostredie](../../../../translated_images/sk/env_init.04e8f26d2d60089e.webp)

V strede každého políčka je „šípka“, ktorá označuje preferovaný smer pohybu. Keďže všetky smery sú rovnocenné, zobrazí sa bodka.

Teraz musíme spustiť simuláciu, preskúmať naše prostredie a naučiť sa lepšie rozloženie hodnôt Q-tabuľky, ktoré nám umožní nájsť cestu k jablku oveľa rýchlejšie.

## Podstata Q-learningu: Bellmanova rovnica

Keď sa začneme pohybovať, každá akcia bude mať zodpovedajúcu odmenu, t. j. teoreticky môžeme vybrať nasledujúcu akciu na základe najvyššej okamžitej odmeny. Vo väčšine stavov nás však pohyb nepriblíži k cieľu, ktorým je dosiahnuť jablko, a preto nemôžeme hneď rozhodnúť, ktorý smer je lepší.

> Pamätajte, že dôležitý nie je okamžitý výsledok, ale konečný výsledok, ktorý získame na konci simulácie.

Aby sme zohľadnili toto oneskorené odmeňovanie, musíme použiť princípy **[dynamického programovania](https://en.wikipedia.org/wiki/Dynamic_programming)**, ktoré nám umožňujú uvažovať o našom probléme rekurzívne.

Predpokladajme, že sa teraz nachádzame v stave *s*, a chceme prejsť do nasledujúceho stavu *s'*. Tým získame okamžitú odmenu *r(s,a)*, určenú funkciou odmeny, a k nej sa pripočíta budúca odmena. Ak predpokladáme, že naša Q-tabuľka správne odráža „príťažlivosť“ každej akcie, potom v stave *s'* si vyberieme akciu *a* zodpovedajúcu maximálnej hodnote *Q(s',a')*. Najlepšia možná budúca odmena, ktorú môžeme získať v stave *s* bude teda určená ako `max`<sub>a'</sub>*Q(s',a')* (maximum sa tu počíta zo všetkých možných akcií *a'* v stave *s'*).

Tým získame **Bellmanov vzorec** na výpočet hodnoty Q-tabuľky v stave *s*, pri akcii *a*:

<img src="../../../../translated_images/sk/bellman-equation.7c0c4c722e5a6b7c.webp"/>

Tu γ predstavuje takzvaný **diskontný faktor** ktorý určuje, do akej miery uprednostniť aktuálnu odmenu pred budúcou a naopak.

## Algoritmus učenia

Na základe uvedenej rovnice teraz môžeme zapísať pseudokód nášho algoritmu učenia:

* Inicializujte Q-tabuľku Q rovnakými číslami pre všetky stavy a akcie
* Nastavte rýchlosť učenia α ← 1
* Mnohokrát zopakujte simuláciu
   1. Začnite na náhodnej pozícii
   1. Opakujte
        1. Vyberte akciu *a* v stave *s*
        2. Vykonajte akciu presunom do nového stavu *s'*
        3. Ak narazíme na podmienku konca hry alebo je celková odmena príliš nízka, ukončite simuláciu  
        4. Vypočítajte odmenu *r* v novom stave
        5. Aktualizujte funkciu Q podľa Bellmanovej rovnice: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aktualizujte celkovú odmenu a znížte α.

## Využívanie a skúmanie

V uvedenom algoritme sme neurčili, ako presne máme vybrať akciu v kroku 2.1. Ak vyberáme akciu náhodne, budeme náhodne **skúmať** prostredie a je dosť pravdepodobné, že budeme často umierať a skúmať aj oblasti, do ktorých by sme sa bežne nevydali. Alternatívnym prístupom by bolo **využívať** hodnoty Q-tabuľky, ktoré už poznáme, a vybrať tak najlepšiu akciu (s vyššou hodnotou v Q-tabuľke) v stave *s*. To nám však zabráni skúmať iné stavy a je pravdepodobné, že nenájdeme optimálne riešenie.

Najlepším prístupom je teda nájsť rovnováhu medzi skúmaním a využívaním. Dosiahnuť to môžeme výberom akcie v stave *s* s pravdepodobnosťami úmernými hodnotám v Q-tabuľke. Na začiatku, keď sú všetky hodnoty v Q-tabuľke rovnaké, to zodpovedá náhodnému výberu. Keď sa však o prostredí dozvieme viac, budeme s väčšou pravdepodobnosťou sledovať optimálnu trasu a zároveň občas umožníme agentovi vybrať si nepreskúmanú cestu.

## Implementácia v Pythone

Teraz sme pripravení implementovať algoritmus učenia. Ešte predtým potrebujeme funkciu, ktorá ľubovoľné čísla v Q-tabuľke prevedie na vektor pravdepodobností pre zodpovedajúce akcie.

1. Vytvorte funkciu `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Pridáme niekoľko `eps` k pôvodnému vektoru, aby sme sa vyhli deleniu nulou v počiatočnom prípade, keď sú všetky zložky vektora rovnaké.

Spustite algoritmus učenia v 5000 experimentoch, ktoré sa nazývajú **epochy**: (blok kódu 8)
```python
    for epoch in range(5000):
    
        # Pick initial point
        m.random_start()
        
        # Start travelling
        n=0
        cum_reward = 0
        while True:
            x,y = m.human
            v = probs(Q[x,y])
            a = random.choices(list(actions),weights=v)[0]
            dpos = actions[a]
            m.move(dpos,check_correctness=False) # we allow player to move outside the board, which terminates episode
            r = reward(m)
            cum_reward += r
            if r==end_reward or cum_reward < -1000:
                lpath.append(n)
                break
            alpha = np.exp(-n / 10e5)
            gamma = 0.5
            ai = action_idx[a]
            Q[x,y,ai] = (1 - alpha) * Q[x,y,ai] + alpha * (r + gamma * Q[x+dpos[0], y+dpos[1]].max())
            n+=1
```

Po spustení tohto algoritmu by sa Q-tabuľka mala aktualizovať hodnotami, ktoré určujú príťažlivosť rôznych akcií v každom kroku. Môžeme skúsiť vizualizovať Q-tabuľku tak, že v každom políčku vykreslíme vektor ukazujúci požadovaný smer pohybu. Pre zjednodušenie namiesto hrotu šípky nakreslíme malý kruh.

<img src="../../../../translated_images/sk/learned.ed28bcd8484b5287.webp"/>

## Kontrola politiky

Keďže Q-tabuľka uvádza „príťažlivosť“ každej akcie v každom stave, môžeme ju jednoducho použiť na určenie efektívnej navigácie v našom svete. V najjednoduchšom prípade môžeme vybrať akciu zodpovedajúcu najvyššej hodnote Q-tabuľky: (blok kódu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ak vyššie uvedený kód vyskúšate niekoľkokrát, možno si všimnete, že sa niekedy „zasekne“ a budete ho musieť prerušiť stlačením tlačidla STOP v notebooku. Stáva sa to preto, že môže nastať situácia, keď dva stavy na seba navzájom „ukazujú“ z hľadiska optimálnej hodnoty Q. Agent sa potom medzi týmito stavmi pohybuje donekonečna.

## 🚀Výzva

> **Úloha 1:** Upravte `walk` funkciu tak, aby obmedzovala maximálnu dĺžku cesty na určitý počet krokov (napríklad 100), a sledujte, ako kód vyššie z času na čas vráti túto hodnotu.

> **Úloha 2:** Upravte `walk` funkciu tak, aby sa nevracala na miesta, na ktorých už predtým bola. Tým zabránite tomu, aby `walk` sa dostával do nekonečnej slučky, agent však stále môže skončiť „uväznený“ na mieste, z ktorého sa nedokáže dostať.

## Navigácia

Lepšou navigačnou stratégiou by bola tá, ktorú sme použili počas tréningu a ktorá kombinuje využívanie naučených poznatkov s prieskumom. Pri tejto stratégii vyberieme každú akciu s určitou pravdepodobnosťou, úmernou hodnotám v tabuľke Q. Táto stratégia môže stále viesť k tomu, že sa agent vráti na pozíciu, ktorú už preskúmal, no ako môžete vidieť v kóde nižšie, výsledkom je veľmi krátka priemerná cesta k požadovanému miestu (nezabudnite, že `print_statistics` spustí simuláciu 100-krát): (blok kódu 10)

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

Ako sme už spomenuli, proces učenia predstavuje rovnováhu medzi prieskumom a využívaním získaných poznatkov o štruktúre problémového priestoru. Videli sme, že výsledky učenia (schopnosť pomôcť agentovi nájsť krátku cestu k cieľu) sa zlepšili, no zaujímavé je tiež sledovať, ako sa priemerná dĺžka cesty mení počas procesu učenia:

<img src="../../../../translated_images/sk/lpathlen1.0534784add58d4eb.webp"/>

Zistenia z učenia možno zhrnúť takto:

- **Priemerná dĺžka cesty sa zväčšuje**. Vidíme, že priemerná dĺžka cesty sa najprv zväčšuje. Pravdepodobne je to preto, že keď o prostredí nič nevieme, ľahko sa dostaneme do nevýhodných stavov, napríklad do vody alebo k vlkovi. Keď sa dozvedáme viac a začneme tieto poznatky využívať, môžeme prostredie skúmať dlhšie, stále však ešte dobre nevieme, kde sa nachádzajú jablká.

- **Keď sa učíme viac, dĺžka cesty sa skracuje**. Keď sa agent naučí dosť, dosiahnutie cieľa je preňho jednoduchšie a dĺžka cesty sa začne skracovať. Stále však skúmame nové možnosti, takže často odbočíme od najlepšej cesty a preskúmame ďalšie možnosti, čím sa cesta predĺži oproti optimálnej.

- **Dĺžka sa náhle zväčší**. V tomto grafe tiež pozorujeme, že v istom okamihu sa dĺžka náhle zväčšila. To poukazuje na stochastickú povahu procesu a na to, že niekedy môžeme „pokaziť“ koeficienty tabuľky Q tým, že ich prepíšeme novými hodnotami. V ideálnom prípade by sa tomu malo predísť znížením miery učenia (napríklad tak, že ku koncu tréningu upravujeme hodnoty tabuľky Q len o malú hodnotu).

Celkovo je dôležité pamätať na to, že úspech a kvalita procesu učenia výrazne závisia od parametrov, ako sú miera učenia, jej pokles a diskontný faktor. Tieto parametre sa často nazývajú **hyperparametre**, na rozdiel od **parametrov**, ktoré optimalizujeme počas tréningu (napríklad koeficientov tabuľky Q). Proces hľadania najlepších hodnôt hyperparametrov sa nazýva **optimalizácia hyperparametrov**, a zaslúži si samostatnú tému.

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadanie 
[Realistickejší svet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->