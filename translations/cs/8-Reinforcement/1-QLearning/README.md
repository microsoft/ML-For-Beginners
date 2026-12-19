# Úvod do posilovaného učení a Q-Learningu

![Shrnutí posilovaného učení ve strojovém učení v podobě sketchnote](../../../../translated_images/cs/ml-reinforcement.94024374d63348db.webp)
> Sketchnote od [Tomomi Imura](https://www.twitter.com/girlie_mac)

Posilované učení zahrnuje tři důležité pojmy: agenta, nějaké stavy a sadu akcí pro každý stav. Provedením akce v určeném stavu získá agent odměnu. Představte si znovu počítačovou hru Super Mario. Jste Mario, nacházíte se v úrovni hry a stojíte u okraje útesu. Nad vámi je mince. To, že jste Mario, jste v úrovni hry a nacházíte se na určitém místě… to je váš stav. Posun o jeden krok doprava (akce) vás přenese přes okraj a získáte za to nízké číselné skóre. Stisknutím tlačítka pro skok byste však získali bod a zůstali naživu. To je pozitivní výsledek, za který byste měli dostat kladné číselné skóre.

Pomocí posilovaného učení a simulátoru (hry)se můžete naučit, jak ji hrát tak, abyste maximalizovali odměnu, tedy zůstali naživu a získali co nejvíce bodů.

[![Úvod do posilovaného učení](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknutím na obrázek výše si poslechněte Dmitrije, jak mluví o posilovaném učení

## [Kvíz před přednáškou](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Předpoklady a nastavení

V této lekci si vyzkoušíme kód v Pythonu. Měli byste být schopni spustit kód Jupyter Notebooku z této lekce, ať už na svém počítači, nebo někde v cloudu.

Můžete otevřít [sešit s lekcí](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) a postupovat podle něj při práci na této lekci.

> **Poznámka:** Pokud tento kód otevíráte z cloudu, musíte také získat [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) soubor, který se používá v kódu sešitu. Přidejte jej do stejného adresáře jako sešit. Ujistěte se, že `numpy`, `matplotlib`a `opencv-python` jsou nainstalovány (`pip install numpy matplotlib opencv-python`)protože `rlboard.py` používá OpenCV (`cv2`) k vykreslení desky.

## Úvod

V této lekci prozkoumáme svět **[Petra a vlka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspirovaný hudební pohádkou ruského skladatele [Sergeje Prokofjeva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Použijeme **posilované učení** abychom nechali Petra prozkoumávat prostředí, sbírat chutná jablka a vyhýbat se setkání s vlkem.

**Posilované učení** (PU) je technika učení, která nám umožňuje naučit se optimální chování **agenta** v určitém **prostředí** pomocí mnoha experimentů. Agent v tomto prostředí by měl mít nějaký **cíl**, definovaný **funkcí odměny**.

## Prostředí

Pro zjednodušení si představme, že Petrovým světem je čtvercová deska o velikosti `width` × `height`, jako je tato:

![Petrovo prostředí](../../../../translated_images/cs/environment.40ba3cb66256c93f.webp)

Každé políčko na této desce může být:

* **zem**, po které mohou chodit Petr i ostatní tvorové.
* **voda**, po které samozřejmě chodit nemůžete.
* strom **strom** nebo **tráva**, místo, kde si můžete odpočinout.
* jablko **jablko**, které představuje něco, co by Petr rád našel, aby se najedl.
* vlk **vlk**, který je nebezpečný a je třeba se mu vyhnout.

Existuje samostatný modul Pythonu [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), který obsahuje kód pro práci s tímto prostředím. Protože tento kód není důležitý pro pochopení našich konceptů, modul naimportujeme a použijeme ho k vytvoření ukázkové desky (blok kódu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Tento kód by měl vypsat obrázek prostředí podobný tomu výše.

## Akce a politika

V našem příkladu by Petr chtěl najít jablko a přitom se vyhnout vlkovi a dalším překážkám. Aby toho dosáhl, může jednoduše chodit kolem, dokud jablko nenajde.

V každé pozici si tedy může vybrat jednu z následujících akcí: nahoru, dolů, doleva a doprava.

Tyto akce definujeme jako slovník a přiřadíme jim dvojice odpovídajících změn souřadnic. Například pohyb doprava (`R`) by odpovídal dvojici `(1,0)`. (blok kódu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Shrneme-li to, strategie a cíl tohoto scénáře jsou následující:

- **Strategii**, našeho agenta (Petra) definuje takzvaná **politika**. Politika je funkce, která vrací akci pro libovolný zadaný stav. V našem případě je stav problému reprezentován deskou včetně aktuální pozice hráče.

- **Cílem**, posilovaného učení je nakonec naučit se dobrou politiku, která nám umožní problém efektivně vyřešit. Jako výchozí bod však uvažujme nejjednodušší politiku nazývanou **náhodná procházka**.

## Náhodná procházka

Nejprve vyřešme náš problém implementací strategie náhodné procházky. Při náhodné procházce budeme náhodně vybírat další akci z povolených akcí, dokud nedojdeme k jablku (blok kódu 3).

1. Implementujte náhodnou procházku pomocí následujícího kódu:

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

    Volání funkce `walk` by mělo vrátit délku příslušné cesty, která se může při každém spuštění lišit. 

1. Spusťte experiment s procházkou několikrát (například 100krát)a vypište výsledné statistiky (blok kódu 4):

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

    Všimněte si, že průměrná délka cesty je přibližně 30–40 kroků, což je poměrně hodně, vezmeme-li v úvahu, že průměrná vzdálenost k nejbližšímu jablku je přibližně 5–6 kroků.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkce odměny

Abychom naši politiku učinili inteligentnější, musíme pochopit, které tahy jsou „lepší“ než jiné. K tomu musíme definovat náš cíl.

Cíl lze definovat pomocí **funkce odměny**, která každému stavu přiřadí určitou bodovou hodnotu. Čím vyšší číslo, tím lepší je hodnota odměny. (blok kódu 5)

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

Zajímavé na funkcích odměny je, že ve většině případů *dostaneme významnou odměnu až na konci hry*. To znamená, že náš algoritmus by si měl nějak zapamatovat „dobré“ kroky, které vedou ke kladné odměně na konci, a zvýšit jejich důležitost. Podobně by se mělo předcházet všem tahům, které vedou ke špatným výsledkům.

## Q-Learning

Algoritmus, o kterém zde budeme mluvit, se nazývá **Q-Learning**. V tomto algoritmu je politika definována funkcí (nebo datovou strukturou) nazývanou **Q-tabulka**. Zaznamenává „výhodnost“ jednotlivých akcí v daném stavu.

Nazývá se Q-tabulka, protože je často vhodné reprezentovat ji jako tabulku nebo vícerozměrné pole. Protože naše deska má rozměry `width` × `height`, můžeme Q-tabulku reprezentovat jako pole numpy s tvarem `width` × `height` × `len(actions)`: (blok kódu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Všimněte si, že všechny hodnoty Q-tabulky inicializujeme na stejnou hodnotu, v našem případě 0,25. To odpovídá politice „náhodné procházky“, protože všechny tahy jsou v každém stavu stejně dobré. Q-tabulku můžeme předat funkci `plot` a vizualizovat tak tabulku na desce: `m.plot(Q)`.

![Petrovo prostředí](../../../../translated_images/cs/env_init.04e8f26d2d60089e.webp)

Uprostřed každého políčka je „šipka“, která označuje preferovaný směr pohybu. Protože jsou všechny směry rovnocenné, zobrazuje se tečka.

Nyní musíme spustit simulaci, prozkoumat prostředí a naučit se lepší rozložení hodnot Q-tabulky, které nám umožní najít cestu k jablku mnohem rychleji.

## Podstata Q-Learningu: Bellmanova rovnice

Jakmile se začneme pohybovat, každá akce bude mít odpovídající odměnu, tedy teoreticky můžeme vybrat další akci na základě nejvyšší okamžité odměny. Ve většině stavů nás však tah nedovede k cíli, kterým je získat jablko, takže nemůžeme hned rozhodnout, který směr je lepší.

> Pamatujte, že nezáleží na okamžitém výsledku, ale na konečném výsledku, kterého dosáhneme na konci simulace.

Abychom zohlednili toto opožděné odměňování, musíme použít principy **[dynamického programování](https://en.wikipedia.org/wiki/Dynamic_programming)**, které nám umožňují uvažovat o našem problému rekurzivně.

Předpokládejme, že se nyní nacházíme ve stavu *s*, a chceme přejít do dalšího stavu *s'*. Tím získáme okamžitou odměnu *r(s,a)*, definovanou funkcí odměny, a také nějakou budoucí odměnu. Pokud předpokládáme, že naše Q-tabulka správně vyjadřuje „atraktivitu“ každé akce, pak ve stavu *s'* zvolíme akci *a* odpovídající maximální hodnotě *Q(s',a')*. Nejlepší možná budoucí odměna, kterou můžeme získat ve stavu *s* bude tedy definována jako `max`<sub>a'</sub>*Q(s',a')* (maximum se zde počítá přes všechny možné akce *a'* ve stavu *s'*).

Z toho plyne **Bellmanův vzorec** pro výpočet hodnoty Q-tabulky ve stavu *s*, pro akci *a*:

<img src="../../../../translated_images/cs/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Zde γ představuje takzvaný **diskontní faktor** který určuje, do jaké míry máme dávat přednost současné odměně před budoucí odměnou a naopak.

## Učicí algoritmus

Na základě výše uvedené rovnice nyní můžeme napsat pseudokód našeho učicího algoritmu:

* Inicializujte Q-tabulku Q stejnými čísly pro všechny stavy a akce
* Nastavte rychlost učení α ← 1
* Mnohokrát opakujte simulaci
   1. Začněte na náhodné pozici
   1. Opakujte
        1. Vyberte akci *a* ve stavu *s*
        2. Proveďte akci přechodem do nového stavu *s'*
        3. Pokud narazíme na konec hry nebo je celková odměna příliš nízká, simulaci ukončíme  
        4. Vypočítejte odměnu *r* v novém stavu
        5. Aktualizujte funkci Q podle Bellmanovy rovnice: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aktualizujte celkovou odměnu a snižte α.

## Využívat, nebo prozkoumávat

Ve výše uvedeném algoritmu jsme neuvedli, jak přesně máme vybrat akci v kroku 2.1. Pokud akci vybíráme náhodně, budeme prostředí náhodně **prozkoumávat** a je docela pravděpodobné, že budeme často umírat a také prozkoumávat oblasti, kam bychom se obvykle nevydali. Alternativním přístupem by bylo **využívat** hodnoty Q-tabulky, které již známe, a vybírat tak nejlepší akci (s vyšší hodnotou v Q-tabulce) ve stavu *s*. Tím bychom si však zabránili v prozkoumávání dalších stavů a je pravděpodobné, že bychom nenašli optimální řešení.

Nejlepším přístupem je tedy najít rovnováhu mezi prozkoumáváním a využíváním. Toho lze dosáhnout výběrem akce ve stavu *s* s pravděpodobnostmi úměrnými hodnotám v Q-tabulce. Na začátku, kdy jsou hodnoty v Q-tabulce stejné, by výběr odpovídal náhodnému výběru. Jakmile se ale o prostředí dozvíme více, bude pravděpodobnější, že zvolíme optimální trasu, a zároveň občas dovolíme agentovi vydat se neprozkoumanou cestou.

## Implementace v Pythonu

Nyní jsme připraveni implementovat učicí algoritmus. Ještě předtím potřebujeme funkci, která převede libovolná čísla v Q-tabulce na vektor pravděpodobností odpovídajících akcí.

1. Vytvořte funkci `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    K původnímu vektoru přidáme několik `eps` abychom se v počátečním případě, kdy jsou všechny složky vektoru stejné, vyhnuli dělení nulou.

Spusťte učicí algoritmus v 5000 experimentech, kterým se také říká **epochy**: (blok kódu 8)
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

Po spuštění tohoto algoritmu by se Q-tabulka měla aktualizovat hodnotami, které určují výhodnost různých akcí v každém kroku. Můžeme zkusit Q-tabulku vizualizovat tak, že v každém políčku vykreslíme vektor ukazující požadovaný směr pohybu. Pro zjednodušení místo hrotu šipky nakreslíme malý kruh.

<img src="../../../../translated_images/cs/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kontrola politiky

Protože Q-Table uvádí „atraktivitu“ každé akce v každém stavu, lze ji snadno použít k určení efektivní navigace v našem světě. V nejjednodušším případě můžeme zvolit akci odpovídající nejvyšší hodnotě v Q-Table: (blok kódu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Pokud výše uvedený kód spustíte několikrát, možná si všimnete, že se někdy „zasekne“ a je nutné ho přerušit stisknutím tlačítka STOP v notebooku. K tomu dochází proto, že mohou nastat situace, kdy dva stavy na sebe z hlediska optimální hodnoty Q „ukazují“. Agent pak mezi těmito stavy přechází donekonečna.

## 🚀Výzva

> **Úkol 1:** Upravte `walk` funkci tak, aby omezila maximální délku cesty na určitý počet kroků (například 100), a sledujte, jak výše uvedený kód čas od času vrátí tuto hodnotu.

> **Úkol 2:** Upravte `walk` funkci tak, aby se nevracela na místa, která už dříve navštívila. Tím zabráníte `walk` cyklení, agent však může stále skončit „uvězněný“ na místě, odkud se nedokáže dostat.

## Navigace

Lepší navigační strategií by byla ta, kterou jsme použili při trénování a která kombinuje využívání znalostí a průzkum. V rámci této strategie zvolíme každou akci s určitou pravděpodobností úměrnou hodnotám v Q-Table. Agent se tak může stále vracet na pozici, kterou už prozkoumal, ale jak můžete vidět v níže uvedeném kódu, průměrná cesta do požadovaného cíle je velmi krátká (nezapomeňte, že `print_statistics` spustí simulaci 100krát): (blok kódu 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Po spuštění tohoto kódu byste měli získat mnohem kratší průměrnou délku cesty než předtím, v rozmezí 3–6.

## Zkoumání procesu učení

Jak jsme již uvedli, proces učení představuje rovnováhu mezi průzkumem a využíváním získaných znalostí o struktuře problémového prostoru. Viděli jsme, že výsledky učení (schopnost pomoci agentovi najít krátkou cestu k cíli) se zlepšily, ale zajímavé je také sledovat, jak se během procesu učení mění průměrná délka cesty:

<img src="../../../../translated_images/cs/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Výsledky učení lze shrnout takto:

- **Průměrná délka cesty se prodlužuje**. Vidíme, že se průměrná délka cesty zpočátku prodlužuje. Je to pravděpodobně způsobeno tím, že když o prostředí nic nevíme, snadno uvízneme ve špatných stavech, jako je voda nebo vlk. Jak se dozvídáme více a začínáme tyto znalosti využívat, můžeme prostředí prozkoumávat déle, stále však příliš dobře nevíme, kde se nacházejí jablka.

- **Délka cesty se s přibývajícími znalostmi zkracuje**. Jakmile se toho naučíme dost, agent snáze dosáhne cíle a délka cesty se začne zkracovat. Stále však zůstáváme otevření průzkumu, takže často odbočíme od nejlepší cesty a zkoumáme nové možnosti, čímž se cesta prodlužuje oproti optimu.

- **Délka se náhle prodlouží**. Na grafu také vidíme, že se v určitém okamžiku délka náhle prodloužila. To ukazuje na stochastickou povahu procesu a na to, že někdy můžeme „pokazit“ koeficienty v Q-Table tím, že je přepíšeme novými hodnotami. V ideálním případě bychom to měli omezit snížením rychlosti učení (například ke konci trénování upravujeme hodnoty v Q-Table jen o malou hodnotu).

Celkově je důležité pamatovat na to, že úspěch a kvalita procesu učení výrazně závisí na parametrech, jako jsou rychlost učení, její útlum a diskontní faktor. Tyto parametry se často označují jako **hyperparametry**, abychom je odlišili od **parametrů**, které optimalizujeme během trénování (například koeficientů v Q-Table). Proces hledání nejlepších hodnot hyperparametrů se nazývá **optimalizace hyperparametrů**, a zaslouží si samostatné téma.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadání 
[Realističtější svět](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->