# Úvod do posilovaného učení a Q-učení

![Shrnutí posilovaného učení ve strojovém učení ve formě sketchnotu](../../../../translated_images/cs/ml-reinforcement.94024374d63348db.webp)
> Sketchnot vytvořil [Tomomi Imura](https://www.twitter.com/girlie_mac)

Posilované učení zahrnuje tři důležité pojmy: agenta, určité stavy a sadu akcí pro každý stav. Provedením akce v určeném stavu získá agent odměnu. Představte si znovu počítačovou hru Super Mario. Jste Mario, jste v herní úrovni a stojíte vedle okraje útesu. Nad vámi je mince. To, že jste Mario, jste v herní úrovni a nacházíte se na určitém místě... to je váš stav. Když se posunete o jeden krok doprava ((akce)) spadnete z okraje a získáte nízké číselné skóre. Stisknutím tlačítka pro skok byste však získali bod a zůstali naživu. To je pozitivní výsledek, za který byste měli dostat kladné číselné skóre.

Pomocí posilovaného učení a simulátoru (hry)se můžete naučit, jak hru hrát tak, abyste maximalizovali odměnu, tedy zůstali naživu a získali co nejvíce bodů.

[![Úvod do posilovaného učení](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknutím na obrázek výše si poslechnete Dmitrije, jak hovoří o posilovaném učení

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Předpoklady a nastavení

V této lekci si vyzkoušíme práci s kódem v Pythonu. Měli byste být schopni spustit kód Jupyter Notebooku z této lekce, ať už na svém počítači, nebo někde v cloudu.

Můžete otevřít [notebook lekce](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) a projít si tuto lekci při jeho sestavování.

> **Poznámka:** Pokud tento kód otevíráte z cloudu, musíte také získat [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) soubor, který se používá v kódu notebooku. Přidejte ho do stejného adresáře jako notebook.

## Úvod

V této lekci prozkoumáme svět **[Petra a vlka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspirovaný hudební pohádkou ruského skladatele [Sergeje Prokofjeva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Použijeme **posilované učení** abychom nechali Petra prozkoumat jeho prostředí, sbírat chutná jablka a vyhnout se setkání s vlkem.

**Posilované učení** (PU) je technika učení, která nám umožňuje naučit se optimální chování **agenta** v určitém **prostředí** prováděním mnoha pokusů. Agent v tomto prostředí by měl mít nějaký **cíl**, určený **funkcí odměny**.

## Prostředí

Pro jednoduchost předpokládejme, že Petrovým světem je čtvercová deska o velikosti `width` krát `height`, jako je tato:

![Petrovo prostředí](../../../../translated_images/cs/environment.40ba3cb66256c93f.webp)

Každé políčko na této desce může být:

* **zem**, po které mohou chodit Petr a další tvorové.
* **voda**, po které samozřejmě chodit nemůžete.
* strom **strom** nebo **tráva**, místo, kde si můžete odpočinout.
* jablko **jablko**, které představuje něco, co by Petr rád našel, aby se mohl najíst.
* vlk **vlk**, kterému je třeba se vyhnout, protože je nebezpečný.

Existuje samostatný modul Pythonu [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), který obsahuje kód pro práci s tímto prostředím. Protože tento kód není pro pochopení našich konceptů důležitý, naimportujeme modul a použijeme ho k vytvoření ukázkové desky (blok kódu 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Tento kód by měl vypsat obrázek prostředí podobný tomu výše.

## Akce a strategie

V našem příkladu by Petrovým cílem bylo najít jablko a přitom se vyhnout vlkovi a dalším překážkám. Může se tedy v podstatě procházet, dokud jablko nenajde.

Na každé pozici si proto může vybrat jednu z následujících akcí: nahoru, dolů, doleva a doprava.

Tyto akce definujeme jako slovník a namapujeme je na dvojice odpovídajících změn souřadnic. Například pohyb doprava (`R`) by odpovídal dvojici `(1,0)`. (blok kódu 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Shrneme-li to, strategie a cíl tohoto scénáře jsou následující:

- **Strategie**, našeho agenta (Petra) je definována takzvanou **strategií**. Strategie je funkce, která vrací akci pro libovolný zadaný stav. V našem případě je stav problému reprezentován deskou, včetně aktuální pozice hráče.

- **Cílem**, posilovaného učení je nakonec naučit se dobrou strategii, která nám umožní problém efektivně vyřešit. Jako výchozí variantu ale uvažujme nejjednodušší strategii nazývanou **náhodná procházka**.

## Náhodná procházka

Nejprve zkusme náš problém vyřešit implementací strategie náhodné procházky. Při náhodné procházce budeme náhodně vybírat další akci z povolených akcí, dokud nedojdeme k jablku (blok kódu 3).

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

    Volání funkce `walk` by mělo vrátit délku odpovídající cesty, která se může při každém spuštění lišit. 

1. Proveďte experiment s procházkou několikrát (například 100krát)a vypište výsledné statistiky (blok kódu 4):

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

Abychom svou strategii učinili inteligentnější, musíme zjistit, které tahy jsou „lepší“ než jiné. K tomu musíme definovat svůj cíl.

Cíl lze definovat pomocí **funkce odměny**, která vrátí číselné skóre pro každý stav. Čím vyšší číslo, tím lepší je odměna. (blok kódu 5)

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

Zajímavé na funkcích odměny je, že ve většině případů *dostaneme významnou odměnu až na konci hry*. To znamená, že náš algoritmus by si měl nějak zapamatovat „dobré“ kroky, které vedou ke kladné odměně na konci, a zvýšit jejich důležitost. Stejně tak by měl potlačovat všechny tahy, které vedou ke špatným výsledkům.

## Q-učení

Algoritmus, kterému se zde budeme věnovat, se nazývá **Q-učení**. V tomto algoritmu je strategie definována funkcí (nebo datovou strukturou) nazývanou **Q-tabulka**. Zaznamenává „kvalitu“ každé akce v daném stavu.

Nazývá se Q-tabulka, protože je často vhodné reprezentovat ji jako tabulku neboli vícerozměrné pole. Protože má naše deska rozměry `width` krát `height`, můžeme Q-tabulku reprezentovat pomocí pole numpy s tvarem `width` krát `height` krát `len(actions)`: (blok kódu 6)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Všimněte si, že všechny hodnoty Q-tabulky inicializujeme na stejnou hodnotu, v našem případě na 0,25. To odpovídá strategii „náhodné procházky“, protože všechny tahy jsou v každém stavu stejně dobré. Q-tabulku můžeme předat `plot` funkci a vizualizovat tabulku na desce: `m.plot(Q)`.

![Petrovo prostředí](../../../../translated_images/cs/env_init.04e8f26d2d60089e.webp)

Uprostřed každého políčka je „šipka“, která ukazuje preferovaný směr pohybu. Protože jsou všechny směry stejně dobré, zobrazuje se tečka.

Nyní musíme spustit simulaci, prozkoumat prostředí a naučit se lepší rozložení hodnot v Q-tabulce, které nám umožní najít cestu k jablku mnohem rychleji.

## Podstata Q-učení: Bellmanova rovnice

Jakmile se začneme pohybovat, bude každá akce mít odpovídající odměnu, tj. teoreticky můžeme vybrat další akci na základě nejvyšší okamžité odměny. Ve většině stavů nás však tah nepřiblíží k cíli, jímž je dosažení jablka, a nemůžeme tedy hned rozhodnout, který směr je lepší.

> Nezapomeňte, že nezáleží na okamžitém výsledku, ale na výsledku konečném, kterého dosáhneme na konci simulace.

Abychom zohlednili toto zpoždění odměny, musíme použít principy **[dynamického programování](https://en.wikipedia.org/wiki/Dynamic_programming)**, které nám umožňují uvažovat o problému rekurzivně.

Předpokládejme, že se nyní nacházíme ve stavu *s*, a chceme přejít do dalšího stavu *s'*. Tím získáme okamžitou odměnu *r(s,a)*, definovanou funkcí odměny, a také nějakou budoucí odměnu. Předpokládejme, že naše Q-tabulka správně vyjadřuje „atraktivitu“ každé akce. Ve stavu *s'* pak zvolíme akci *a* odpovídající maximální hodnotě *Q(s',a')*. Nejlepší možná budoucí odměna, kterou bychom mohli získat ve stavu *s* bude tedy definována jako `max`<sub>a'</sub>*Q(s',a')* (maximum se zde počítá přes všechny možné akce *a'* ve stavu *s'*).

Dostáváme tak **Bellmanův vzorec** pro výpočet hodnoty Q-tabulky ve stavu *s*, při akci *a*:

<img src="../../../../translated_images/cs/bellman-equation.7c0c4c722e5a6b7c.webp"/>

Zde γ označuje takzvaný **diskontní faktor** který určuje, do jaké míry byste měli upřednostňovat aktuální odměnu před budoucí odměnou a naopak.

## Učicí algoritmus

Na základě výše uvedené rovnice nyní můžeme napsat pseudokód našeho učicího algoritmu:

* Inicializujte Q-tabulku Q stejnými čísly pro všechny stavy a akce
* Nastavte rychlost učení α ← 1
* Mnohokrát opakujte simulaci
   1. Začněte na náhodné pozici
   1. Opakujte
        1. Vyberte akci *a* ve stavu *s*
        2. Proveďte akci přechodem do nového stavu *s'*
        3. Pokud nastane podmínka konce hry nebo je celková odměna příliš nízká, ukončete simulaci  
        4. Vypočítejte odměnu *r* v novém stavu
        5. Aktualizujte Q-funkci podle Bellmanovy rovnice: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Aktualizujte celkovou odměnu a snižte α.

## Využívání vs. prozkoumávání

Ve výše uvedeném algoritmu jsme neurčili, jak přesně máme zvolit akci v kroku 2.1. Pokud akci vybereme náhodně, budeme náhodně **prozkoumávat** prostředí a je dost pravděpodobné, že často zemřeme a budeme prozkoumávat oblasti, do kterých bychom se běžně nevydali. Jiným přístupem by bylo **využívat** hodnoty Q-tabulky, které již známe, a vybírat tak nejlepší akci (s vyšší hodnotou v Q-tabulce) ve stavu *s*. To nám však zabrání prozkoumávat jiné stavy a pravděpodobně nenajdeme optimální řešení.

Nejlepší přístup tedy spočívá ve vyvážení prozkoumávání a využívání. Toho lze dosáhnout výběrem akce ve stavu *s* s pravděpodobnostmi úměrnými hodnotám v Q-tabulce. Na začátku, kdy jsou všechny hodnoty Q-tabulky stejné, to odpovídá náhodnému výběru. Jakmile se ale o prostředí dozvíme více, budeme spíše následovat optimální trasu a zároveň občas agentovi umožníme zvolit dosud neprozkoumanou cestu.

## Implementace v Pythonu

Nyní jsme připraveni implementovat učicí algoritmus. Než to uděláme, potřebujeme ještě funkci, která převede libovolná čísla v Q-tabulce na vektor pravděpodobností odpovídajících akcí.

1. Vytvořte funkci `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Přidáme několik `eps` k původnímu vektoru, abychom se vyhnuli dělení nulou v počátečním případě, kdy jsou všechny složky vektoru stejné.

Spusťte učicí algoritmus v 5000 experimentech, kterým se také říká **epochy**: (blok kódu 8)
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

Po spuštění tohoto algoritmu by se měla Q-tabulka aktualizovat hodnotami, které určují atraktivitu různých akcí v každém kroku. Q-tabulku můžeme vizualizovat tak, že v každém políčku vykreslíme vektor ukazující požadovaný směr pohybu. Pro jednoduchost místo hrotu šipky nakreslíme malý kruh.

<img src="../../../../translated_images/cs/learned.ed28bcd8484b5287.webp"/>

## Ověření strategie

Protože Q-tabulka uvádí „atraktivitu“ každé akce v každém stavu, lze ji snadno použít k určení efektivního pohybu v našem světě. V nejjednodušším případě můžeme vybrat akci odpovídající nejvyšší hodnotě v Q-tabulce: (blok kódu 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Pokud výše uvedený kód vyzkoušíte několikrát, můžete si všimnout, že se někdy „zasekne“ a musíte ho přerušit stisknutím tlačítka STOP v notebooku. Stává se to proto, že může dojít k situacím, kdy dva stavy podle optimální hodnoty Q „ukazují“ jeden na druhý; agent se pak mezi těmito stavy pohybuje donekonečna.

## 🚀 Výzva

> **Úloha 1:** Upravte `walk` funkci tak, aby omezovala maximální délku cesty na určitý počet kroků (řekněme 100), a sledujte, jak výše uvedený kód čas od času vrací tuto hodnotu.

> **Úloha 2:** Upravte `walk` funkci tak, aby se nevracela na místa, kde už dříve byla. Tím zabráníte tomu, aby `walk` se zacyklil, agent však stále může skončit „uvězněný“ na místě, ze kterého se nedokáže dostat.

## Navigace

Lepší navigační strategií by byla ta, kterou jsme použili během trénování a která kombinuje využívání získaných znalostí s prozkoumáváním. Podle této strategie vybereme každou akci s určitou pravděpodobností úměrnou hodnotám v Q-tabulce. Tato strategie může stále vést k tomu, že se agent vrátí na pozici, kterou už prozkoumal, ale jak můžete vidět v níže uvedeném kódu, výsledkem je velmi krátká průměrná cesta k požadovanému cíli (nezapomeňte, že `print_statistics` spustí simulaci 100krát): (blok kódu 10)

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

Jak jsme zmínili, proces učení představuje rovnováhu mezi prozkoumáváním a využíváním získaných znalostí o struktuře prostoru problému. Viděli jsme, že výsledky učení (schopnost pomoci agentovi najít krátkou cestu k cíli) se zlepšily, ale zajímavé je také sledovat, jak se průměrná délka cesty mění během procesu učení:

<img src="../../../../translated_images/cs/lpathlen1.0534784add58d4eb.webp"/>

Poznatky z učení lze shrnout takto:

- **Průměrná délka cesty se zvětšuje**. Vidíme, že se průměrná délka cesty nejprve zvětšuje. Je to pravděpodobně proto, že když o prostředí nic nevíme, snadno uvízneme ve špatných stavech, jako je voda nebo vlk. Jak se učíme více a začínáme tyto znalosti využívat, můžeme prostředí prozkoumávat déle, ale stále ještě nemáme dostatečné znalosti o tom, kde se nacházejí jablka.

- **S tím, jak se učíme, se délka cesty zkracuje**. Jakmile se naučíme dost, agent snáze dosáhne cíle a délka cesty se začne zkracovat. Stále však zůstáváme otevření prozkoumávání, takže často odbočíme od nejlepší cesty a zkoumáme nové možnosti, čímž se cesta prodlužuje nad optimální délku.

- **Délka se náhle zvětší**. Na tomto grafu také pozorujeme, že se v určitém okamžiku délka náhle zvětšila. To ukazuje na stochastickou povahu procesu a na to, že někdy můžeme „pokazit“ koeficienty Q-tabulky tím, že je přepíšeme novými hodnotami. V ideálním případě by se tomu mělo předcházet snížením rychlosti učení (například ke konci trénování upravujeme hodnoty Q-tabulky pouze o malou hodnotu).

Celkově je důležité pamatovat na to, že úspěch a kvalita procesu učení významně závisí na parametrech, jako jsou rychlost učení, její pokles a diskontní faktor. Tyto parametry se často označují jako **hyperparametry**, abychom je odlišili od **parametrů**, které optimalizujeme během trénování (například koeficientů Q-tabulky). Proces hledání nejlepších hodnot hyperparametrů se nazývá **optimalizace hyperparametrů**, a zaslouží si samostatné téma.

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadání 
[Realističtější svět](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->