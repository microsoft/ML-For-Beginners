# Uvod v učenje z okrepitvijo in Q-učenje

![Povzetek učenja z okrepitvijo v strojnem učenju v obliki sketchnota](../../../../translated_images/sl/ml-reinforcement.94024374d63348db.webp)
> Sketchnote je ustvaril [Tomomi Imura](https://www.twitter.com/girlie_mac)

Učenje z okrepitvijo vključuje tri pomembne pojme: agenta, določena stanja in nabor dejanj za vsako stanje. Ko agent izvede dejanje v določenem stanju, prejme nagrado. Spet si predstavljajmo računalniško igro Super Mario. Ti si Mario, v igralni stopnji stojiš ob robu prepada. Nad tabo je kovanec. Ti kot Mario, v igralni stopnji, na določenem položaju ... to je tvoje stanje. Če se premakneš za en korak v desno (dejanje) te bo poneslo čez rob, kar bi ti prineslo nizko številčno oceno. Če pa pritisneš gumb za skok, boš osvojil točko in ostal živ. To je pozitiven izid, ki bi ti moral prinesti pozitivno številčno oceno.

Z uporabo učenja z okrepitvijo in simulatorja (igre)se lahko naučiš igrati tako, da povečaš nagrado, ki jo predstavljata preživetje in osvojitev čim večjega števila točk.

[![Uvod v učenje z okrepitvijo](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknite zgornjo sliko in prisluhnite Dmitryju, ki govori o učenju z okrepitvijo

## [Kviz pred predavanjem](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Predpogoji in nastavitev

V tej lekciji bomo preizkušali nekaj kode v Pythonu. Kodo zvezka Jupyter iz te lekcije bi morali znati zagnati na svojem računalniku ali v oblaku.

Odprete lahko [zvezek z lekcijo](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) in sledite navodilom v lekciji, da ga sestavite.

> **Opomba:** Če to kodo odpirate v oblaku, morate pridobiti tudi [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) datoteko, ki jo uporablja koda v zvezku. Dodajte jo v isto mapo kot zvezek. Prepričajte se, da sta nameščena `numpy`, `matplotlib`in `opencv-python` nameščena (`pip install numpy matplotlib opencv-python`)saj `rlboard.py` uporablja OpenCV (`cv2`) za izris plošče.

## Uvod

V tej lekciji bomo raziskali svet **[Petra in volka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, po navdihu glasbene pravljice ruskega skladatelja [Sergeja Prokofjeva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Uporabili bomo **učenje z okrepitvijo** da bi Petru omogočili raziskovanje okolja, nabiranje okusnih jabolk in izogibanje srečanju z volkom.

**Učenje z okrepitvijo** (Učenje z okrepitvijo) je tehnika učenja, ki nam omogoča, da se naučimo optimalnega vedenja **agenta** v določenem **okolju** z izvajanjem številnih poskusov. Agent v tem okolju bi moral imeti **cilj**, ki ga določa **funkcija nagrajevanja**.

## Okolje

Za poenostavitev predpostavimo, da je Petrov svet kvadratna plošča velikosti `width` x `height`, takole:

![Petrovo okolje](../../../../translated_images/sl/environment.40ba3cb66256c93f.webp)

Vsaka celica na tej plošči je lahko:

* **tla**, po katerih lahko hodijo Peter in druga bitja.
* **voda**, po kateri očitno ne moreš hoditi.
* drevo **drevo** ali **trava**, kraj, kjer si lahko odpočiješ.
* jabolko **jabolko**, ki predstavlja nekaj, kar bi Peter z veseljem našel, da bi se nahranil.
* volk **volk**, ki je nevaren in se mu je treba izogniti.

Obstaja ločen modul Python [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), ki vsebuje kodo za delo s tem okoljem. Ker ta koda ni pomembna za razumevanje naših konceptov, bomo uvozili modul in ga uporabili za izdelavo vzorčne plošče (kodni blok 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ta koda bi morala izpisati sliko okolja, podobno zgornji.

## Dejanja in strategija

V našem primeru bi bil Petrov cilj najti jabolko, pri tem pa se izogibati volku in drugim oviram. To lahko stori tako, da se sprehaja naokrog, dokler ne najde jabolka.

Zato lahko na vsakem položaju izbira med naslednjimi dejanji: gor, dol, levo in desno.

Ta dejanja bomo določili s slovarjem in jih preslikali v pare ustreznih sprememb koordinat. Premik v desno bi na primer (`R`) ustrezal paru `(1,0)`. (kodni blok 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Če povzamemo, sta strategija in cilj tega scenarija naslednja:

- **Strategija**, našega agenta (Petra) je določena s tako imenovano **politiko**. Politika je funkcija, ki vrne dejanje za katero koli dano stanje. V našem primeru stanje problema predstavlja plošča, vključno s trenutnim položajem igralca.

- **Cilj**, učenja z okrepitvijo je sčasoma naučiti se dobre politike, ki nam bo omogočila učinkovito reševanje problema. Za izhodišče pa si oglejmo najpreprostejšo politiko, imenovano **naključni sprehod**.

## Naključni sprehod

Najprej poskusimo rešiti problem z implementacijo strategije naključnega sprehoda. Pri naključnem sprehodu naključno izberemo naslednje dejanje med dovoljenimi dejanji, dokler ne dosežemo jabolka (kodni blok 3).

1. Naključni sprehod implementirajte s spodnjo kodo:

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

    Klic funkcije `walk` bi moral vrniti dolžino ustrezne poti, ki se lahko med posameznimi zagoni razlikuje. 

1. Poskus sprehoda izvedite večkrat (recimo 100-krat), nato izpišite dobljeno statistiko (kodni blok 4):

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

    Upoštevajte, da je povprečna dolžina poti približno 30–40 korakov, kar je precej veliko, če upoštevamo, da je povprečna razdalja do najbližjega jabolka približno 5–6 korakov.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcija nagrajevanja

Da bi bila naša politika pametnejša, moramo razumeti, katere poteze so »boljše« od drugih. Zato moramo določiti svoj cilj.

Cilj lahko določimo s pomočjo **funkcije nagrajevanja**, ki bo za vsako stanje vrnila določeno vrednost ocene. Višja kot je številka, boljša je funkcija nagrajevanja. (kodni blok 5)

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

Zanimivo pri funkcijah nagrajevanja je, da v večini primerov *prejmemo znatno nagrado šele ob koncu igre*. To pomeni, da bi si moral naš algoritem nekako zapomniti »dobre« korake, ki vodijo do pozitivne nagrade ob koncu, in povečati njihovo pomembnost. Podobno bi bilo treba odsvetovati vse poteze, ki vodijo do slabih izidov.

## Q-učenje

Algoritem, ki ga bomo obravnavali tukaj, se imenuje **Q-učenje**. Pri tem algoritmu je politika določena s funkcijo (ali podatkovno strukturo) z imenom **tabela Q**. Zapisuje »dobrost« vsakega dejanja v danem stanju.

Imenuje se tabela Q, ker jo je pogosto priročno predstaviti kot tabelo ali večdimenzionalno polje. Ker ima naša plošča dimenzije `width` x `height`, lahko tabelo Q predstavimo s poljem numpy oblike `width` x `height` x `len(actions)`: (kodni blok 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Opazite, da vse vrednosti tabele Q inicializiramo z enako vrednostjo, v našem primeru z -0,25. To ustreza politiki »naključnega sprehoda«, saj so vse poteze v posameznem stanju enako dobre. Tabelo Q lahko posredujemo funkciji `plot` za vizualizacijo tabele na plošči: `m.plot(Q)`.

![Petrovo okolje](../../../../translated_images/sl/env_init.04e8f26d2d60089e.webp)

Na sredini vsake celice je »puščica«, ki označuje prednostno smer gibanja. Ker so vse smeri enakovredne, je prikazana pika.

Zdaj moramo zagnati simulacijo, raziskati okolje in se naučiti boljše porazdelitve vrednosti tabele Q, kar nam bo omogočilo, da pot do jabolka najdemo veliko hitreje.

## Bistvo Q-učenja: Bellmanova enačba

Ko se začnemo premikati, ima vsako dejanje ustrezno nagrado, tj. naslednje dejanje bi lahko teoretično izbrali na podlagi najvišje takojšnje nagrade. Vendar pa v večini stanj poteza ne bo dosegla našega cilja, da bi prišli do jabolka, zato ne moremo takoj presoditi, katera smer je boljša.

> Zapomnite si, da ni pomemben takojšnji izid, temveč končni izid, ki ga bomo dobili ob koncu simulacije.

Da bi upoštevali to zakasnjeno nagrado, moramo uporabiti načela **[dinamičnega programiranja](https://en.wikipedia.org/wiki/Dynamic_programming)**, ki nam omogočajo rekurzivno razmišljanje o našem problemu.

Predpostavimo, da smo zdaj v stanju *s*, in se želimo premakniti v naslednje stanje *s'*. S tem bomo prejeli takojšnjo nagrado *r(s,a)*, ki jo določa funkcija nagrajevanja, in še neko prihodnjo nagrado. Če predpostavimo, da tabela Q pravilno odraža »privlačnost« vsakega dejanja, bomo v stanju *s'* izbrali dejanje *a* ki ustreza največji vrednosti *Q(s',a')*. Torej bo najboljša mogoča prihodnja nagrada, ki jo lahko dobimo v stanju *s* določena kot `max`<sub>a'</sub>*Q(s',a')* (maksimum se tu izračuna za vsa mogoča dejanja *a'* v stanju *s'*).

Tako dobimo **Bellmanovo formulo** za izračun vrednosti tabele Q v stanju *s*, pri dejanju *a*:

<img src="../../../../translated_images/sl/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Tu je γ tako imenovani **diskontni faktor** ki določa, v kolikšni meri naj damo prednost trenutni nagradi pred prihodnjo in obratno.

## Učni algoritem

Na podlagi zgornje enačbe lahko zdaj zapišemo psevdokodo za naš učni algoritem:

* Tabelo Q inicializiraj z enakimi števili za vsa stanja in dejanja
* Učni koeficient nastavi na α ← 1
* Simulacijo večkrat ponovi
   1. Začni na naključnem položaju
   1. Ponavljaj
        1. Izberi dejanje *a* v stanju *s*
        2. Izvedi dejanje tako, da se premakneš v novo stanje *s'*
        3. Če naletimo na pogoj za konec igre ali je skupna nagrada premajhna, končaj simulacijo  
        4. Izračunaj nagrado *r* v novem stanju
        5. Posodobi funkcijo Q v skladu z Bellmanovo enačbo: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Posodobi skupno nagrado in zmanjšaj α.

## Izkoriščanje ali raziskovanje

V zgornjem algoritmu nismo določili, kako natančno naj izberemo dejanje v koraku 2.1. Če dejanje izberemo naključno, bomo okolje naključno **raziskovali** in verjetno bomo pogosto umrli ter raziskovali območja, kamor običajno ne bi šli. Druga možnost je, da **izkoriščamo** vrednosti tabele Q, ki jih že poznamo, in zato izberemo najboljše dejanje (z višjo vrednostjo v tabeli Q) v stanju *s*. Vendar bi nam to preprečilo raziskovanje drugih stanj, zato verjetno ne bi našli optimalne rešitve.

Najbolje je torej najti ravnovesje med raziskovanjem in izkoriščanjem. To lahko dosežemo tako, da dejanje v stanju *s* izberemo z verjetnostmi, sorazmernimi z vrednostmi v tabeli Q. Na začetku, ko so vse vrednosti tabele Q enake, to ustreza naključnemu izboru. Ko pa se naučimo več o okolju, bomo verjetneje sledili optimalni poti, hkrati pa agentu občasno omogočili izbiro še neraziskane poti.

## Implementacija v Pythonu

Zdaj smo pripravljeni implementirati učni algoritem. Pred tem potrebujemo še funkcijo, ki bo poljubna števila v tabeli Q pretvorila v vektor verjetnosti za ustrezna dejanja.

1. Ustvari funkcijo `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Izvirnemu vektorju prištejemo nekaj `eps` da se v začetnem primeru, ko so vse komponente vektorja enake, izognemo deljenju z 0.

Učni algoritem zaženimo skozi 5000 poskusov, imenovanih tudi **epohe**: (kodni blok 8)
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

Po izvedbi tega algoritma bi se morala tabela Q posodobiti z vrednostmi, ki določajo privlačnost različnih dejanj v posameznem koraku. Tabelo Q lahko poskusimo prikazati tako, da v vsaki celici izrišemo vektor, usmerjen v želeno smer gibanja. Zaradi preprostosti namesto konice puščice narišemo majhen krog.

<img src="../../../../translated_images/sl/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Preverjanje politike

Ker so v tabeli Q-Table navedene »privlačnosti« posameznih dejanj v posameznih stanjih, jo lahko preprosto uporabimo za določitev učinkovitega premikanja po našem svetu. V najpreprostejšem primeru izberemo dejanje, ki ustreza najvišji vrednosti v tabeli Q-Table: (kodni blok 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Če zgornjo kodo preizkusite večkrat, boste morda opazili, da se včasih »zatakne« in jo morate prekiniti s klikom na gumb STOP v zvezku. To se zgodi, ker lahko pride do situacij, ko dve stanji v smislu optimalne vrednosti Q »kažeta« drugo na drugo; v tem primeru se agent neskončno premika med tema stanjema.

## 🚀Izziv

> **Naloga 1:** Spremenite `walk` funkcijo tako, da omejite največjo dolžino poti na določeno število korakov (recimo 100), in opazujte, kako zgornja koda občasno vrne to vrednost.

> **Naloga 2:** Spremenite `walk` funkcijo tako, da se ne vrne na mesta, kjer je že bil. Tako boste preprečili `walk` neskončno ponavljanje, vendar se lahko agent še vedno »ujame« na mestu, s katerega ne more pobegniti.

## Navigacija

Boljša navigacijska strategija bi bila tista, ki smo jo uporabljali med učenjem in združuje izkoriščanje naučenega ter raziskovanje. Pri tej strategiji bomo vsako dejanje izbrali z določeno verjetnostjo, sorazmerno vrednostim v tabeli Q-Table. Zaradi te strategije se lahko agent še vedno vrne na položaj, ki ga je že raziskal, vendar, kot lahko vidite v spodnji kodi, je povprečna pot do želene lokacije zelo kratka (ne pozabite, da `print_statistics` simulacijo izvede 100-krat): (kodni blok 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Po zagonu te kode bi morala biti povprečna dolžina poti precej krajša kot prej, in sicer med 3 in 6.

## Raziskovanje učnega procesa

Kot smo omenili, je učni proces ravnovesje med raziskovanjem in izkoriščanjem pridobljenega znanja o strukturi problemskega prostora. Videli smo, da so se rezultati učenja (zmožnost pomagati agentu najti kratko pot do cilja) izboljšali, zanimivo pa je tudi opazovati, kako se povprečna dolžina poti spreminja med učenjem:

<img src="../../../../translated_images/sl/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Ugotovitve lahko povzamemo takole:

- **Povprečna dolžina poti se poveča**. Tukaj vidimo, da se povprečna dolžina poti sprva poveča. To je verjetno zato, ker se ob nepoznavanju okolja pogosto znajdemo v neugodnih stanjih, na primer v vodi ali ob volku. Ko se naučimo več in začnemo to znanje uporabljati, lahko okolje raziskujemo dlje, vendar še vedno ne vemo dobro, kje so jabolka.

- **Dolžina poti se z učenjem zmanjšuje**. Ko se naučimo dovolj, agent lažje doseže cilj in dolžina poti se začne zmanjševati. Vendar smo še vedno odprti za raziskovanje, zato pogosto zaidemo z najboljše poti in raziskujemo nove možnosti, zaradi česar je pot daljša od optimalne.

- **Dolžina se nenadoma poveča**. Na tem grafu opazimo tudi, da se dolžina na neki točki nenadoma poveča. To kaže na stohastično naravo procesa in na to, da lahko včasih »pokvarimo« koeficiente tabele Q-Table tako, da jih prepišemo z novimi vrednostmi. To bi bilo idealno čim bolj omejiti z zmanjšanjem stopnje učenja (na primer tako, da proti koncu učenja vrednosti v tabeli Q-Table spreminjamo le za majhno vrednost).

Na splošno si je pomembno zapomniti, da sta uspešnost in kakovost učnega procesa v veliki meri odvisni od parametrov, kot so stopnja učenja, upadanje stopnje učenja in faktor diskontiranja. Te pogosto imenujemo **hiperparametri**, da jih razlikujemo od **parametrov**, ki jih optimiziramo med učenjem (na primer koeficientov tabele Q-Table). Postopek iskanja najboljših vrednosti hiperparametrov se imenuje **optimizacija hiperparametrov**, in si zasluži posebno poglavje.

## [Preverjanje znanja po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Naloga 
[Bolj realistično okolje](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->