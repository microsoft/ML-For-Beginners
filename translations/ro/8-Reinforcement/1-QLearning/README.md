# Introducere în învățarea prin întărire și Q-Learning

![Rezumat ilustrat al învățării prin întărire în învățarea automată](../../../../translated_images/ro/ml-reinforcement.94024374d63348db.webp)
> Schiță realizată de [Tomomi Imura](https://www.twitter.com/girlie_mac)

Învățarea prin întărire implică trei concepte importante: agentul, anumite stări și un set de acțiuni pentru fiecare stare. Prin executarea unei acțiuni într-o stare specificată, agentul primește o recompensă. Gândiți-vă din nou la jocul pe calculator Super Mario. Sunteți Mario, vă aflați într-un nivel al jocului, stând lângă marginea unei prăpastii. Deasupra dumneavoastră se află o monedă. Faptul că sunteți Mario, într-un nivel al jocului, într-o anumită poziție... aceasta este starea dumneavoastră. Deplasarea cu un pas spre dreapta (o acțiune) vă va face să cădeți în prăpastie, ceea ce v-ar aduce un scor numeric mic. Totuși, dacă apăsați butonul de salt, veți obține un punct și veți rămâne în viață. Acesta este un rezultat pozitiv și ar trebui să vă aducă un scor numeric pozitiv.

Folosind învățarea prin întărire și un simulator (jocul), puteți învăța cum să jucați pentru a maximiza recompensa, adică să rămâneți în viață și să obțineți cât mai multe puncte posibil.

[![Introducere în învățarea prin întărire](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Faceți clic pe imaginea de mai sus pentru a-l asculta pe Dmitry vorbind despre învățarea prin întărire

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Cerințe preliminare și configurare

În această lecție, vom experimenta cu puțin cod Python. Ar trebui să puteți rula codul Jupyter Notebook din această lecție fie pe computerul dumneavoastră, fie undeva în cloud.

Puteți deschide [notebookul lecției](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) și parcurge lecția pentru a construi.

> **Notă:** Dacă deschideți acest cod din cloud, trebuie să descărcați și [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) fișierul, care este folosit în codul notebookului. Adăugați-l în același director cu notebookul. Asigurați-vă că `numpy`, `matplotlib`și `opencv-python` sunt instalate (`pip install numpy matplotlib opencv-python`)deoarece `rlboard.py` folosește OpenCV (`cv2`) pentru a reda tabla.

## Introducere

În această lecție, vom explora lumea lui **[Petru și lupul](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, inspirată de un basm muzical al compozitorului rus [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vom folosi **învățarea prin întărire** pentru a-l lăsa pe Petru să-și exploreze mediul, să adune mere gustoase și să evite întâlnirea cu lupul.

**Învățarea prin întărire** (ÎP) este o tehnică de învățare care ne permite să învățăm comportamentul optim al unui **agent** într-un anumit **mediu** prin efectuarea multor experimente. Un agent din acest mediu ar trebui să aibă un anumit **scop**, definit de o **funcție de recompensă**.

## Mediul

Pentru simplitate, să considerăm că lumea lui Petru este o tablă pătrată cu dimensiunea `width` x `height`, ca aceasta:

![Mediul lui Petru](../../../../translated_images/ro/environment.40ba3cb66256c93f.webp)

Fiecare celulă de pe această tablă poate fi:

* **teren**, pe care Petru și alte creaturi se pot deplasa.
* **apă**, pe care, evident, nu te poți deplasa.
* un **copac** sau **iarbă**, un loc unde te poți odihni.
* un **măr**, care reprezintă ceva ce Petru s-ar bucura să găsească pentru a se hrăni.
* un **lup**, care este periculos și trebuie evitat.

Există un modul Python separat, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), care conține codul pentru lucrul cu acest mediu. Deoarece acest cod nu este important pentru înțelegerea conceptelor noastre, vom importa modulul și îl vom folosi pentru a crea tabla demonstrativă (blocul de cod 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Acest cod ar trebui să afișeze o imagine a mediului, asemănătoare celei de mai sus.

## Acțiuni și politică

În exemplul nostru, scopul lui Petru ar fi să găsească un măr, evitând în același timp lupul și alte obstacole. Pentru aceasta, el poate pur și simplu să se deplaseze până găsește un măr.

Prin urmare, din orice poziție, poate alege una dintre următoarele acțiuni: sus, jos, stânga și dreapta.

Vom defini acele acțiuni sub forma unui dicționar și le vom asocia unor perechi de modificări corespunzătoare ale coordonatelor. De exemplu, deplasarea spre dreapta (`R`) ar corespunde unei perechi `(1,0)`. (blocul de cod 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

În concluzie, strategia și scopul acestui scenariu sunt următoarele:

- **Strategia**, agentului nostru (Petru) este definită de o așa-numită **politică**. O politică este o funcție care returnează acțiunea pentru orice stare dată. În cazul nostru, starea problemei este reprezentată de tablă, inclusiv poziția curentă a jucătorului.

- **Scopul**, învățării prin întărire este de a învăța, în cele din urmă, o politică bună, care să ne permită să rezolvăm problema eficient. Totuși, ca punct de referință, să luăm în considerare cea mai simplă politică, numită **mers aleatoriu**.

## Mers aleatoriu

Să rezolvăm mai întâi problema implementând o strategie de mers aleatoriu. Cu mersul aleatoriu, vom alege aleatoriu următoarea acțiune dintre acțiunile permise, până ajungem la măr (blocul de cod 3).

1. Implementați mersul aleatoriu cu ajutorul codului de mai jos:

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

    Apelul la `walk` ar trebui să returneze lungimea traseului corespunzător, care poate varia de la o rulare la alta. 

1. Rulați experimentul de mers de mai multe ori (să zicem, de 100 de ori)și afișați statisticile rezultate (blocul de cod 4):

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

    Rețineți că lungimea medie a unui traseu este de aproximativ 30–40 de pași, ceea ce este destul de mult, având în vedere că distanța medie până la cel mai apropiat măr este de aproximativ 5–6 pași.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funcția de recompensă

Pentru a ne face politica mai inteligentă, trebuie să înțelegem care mișcări sunt „mai bune” decât altele. Pentru aceasta, trebuie să ne definim scopul.

Scopul poate fi definit printr-o **funcție de recompensă**, care va returna o valoare de scor pentru fiecare stare. Cu cât numărul este mai mare, cu atât recompensa este mai bună. (blocul de cod 5)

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

Un aspect interesant al funcțiilor de recompensă este că, în majoritatea cazurilor, *primim o recompensă semnificativă doar la finalul jocului*. Asta înseamnă că algoritmul nostru ar trebui să-și amintească într-un fel pașii „buni” care duc la o recompensă pozitivă la final și să le sporească importanța. În mod similar, toate mișcările care duc la rezultate nefavorabile ar trebui descurajate.

## Q-Learning

Un algoritm pe care îl vom discuta aici se numește **Q-Learning**. În acest algoritm, politica este definită de o funcție (sau de o structură de date) numită **tabel Q**. Aceasta înregistrează cât de „bune” sunt fiecare dintre acțiuni într-o anumită stare.

Se numește tabel Q deoarece este adesea convenabil să-l reprezentăm sub forma unui tabel sau a unui tablou multidimensional. Deoarece tabla noastră are dimensiunile `width` x `height`, putem reprezenta tabelul Q folosind un tablou numpy cu forma `width` x `height` x `len(actions)`: (blocul de cod 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Observați că inițializăm toate valorile tabelului Q cu aceeași valoare, în cazul nostru - 0.25. Aceasta corespunde politicii de „mers aleatoriu”, deoarece toate mișcările din fiecare stare sunt la fel de bune. Putem transmite tabelul Q funcției `plot` pentru a vizualiza tabelul pe tablă: `m.plot(Q)`.

![Mediul lui Petru](../../../../translated_images/ro/env_init.04e8f26d2d60089e.webp)

În centrul fiecărei celule se află o „săgeată” care indică direcția de deplasare preferată. Deoarece toate direcțiile sunt egale, este afișat un punct.

Acum trebuie să rulăm simularea, să explorăm mediul și să învățăm o distribuție mai bună a valorilor tabelului Q, care ne va permite să găsim mult mai repede drumul către măr.

## Esența Q-Learning: ecuația Bellman

Odată ce începem să ne deplasăm, fiecare acțiune va avea o recompensă corespunzătoare; teoretic, putem selecta următoarea acțiune în funcție de cea mai mare recompensă imediată. Totuși, în majoritatea stărilor, mișcarea nu ne va duce la scopul de a ajunge la măr și, prin urmare, nu putem decide imediat care direcție este mai bună.

> Amintiți-vă că nu rezultatul imediat contează, ci rezultatul final, pe care îl vom obține la sfârșitul simulării.

Pentru a ține cont de această recompensă întârziată, trebuie să folosim principiile **[programării dinamice](https://en.wikipedia.org/wiki/Dynamic_programming)**, care ne permit să privim problema noastră recursiv.

Să presupunem că ne aflăm acum în starea *s*, și dorim să trecem la următoarea stare *s'*. Procedând astfel, vom primi recompensa imediată *r(s,a)*, definită de funcția de recompensă, plus o recompensă viitoare. Dacă presupunem că tabelul nostru Q reflectă corect „atractivitatea” fiecărei acțiuni, atunci, în starea *s'* vom alege o acțiune *a* care corespunde valorii maxime a lui *Q(s',a')*. Astfel, cea mai mare recompensă viitoare posibilă pe care am putea-o obține în starea *s* va fi definită ca `max`<sub>a'</sub>*Q(s',a')* (maximul se calculează aici pentru toate acțiunile posibile *a'* din starea *s'*).

Aceasta ne oferă **formula Bellman** pentru calcularea valorii tabelului Q în starea *s*, pentru acțiunea dată *a*:

<img src="../../../../translated_images/ro/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Aici, γ este așa-numitul **factor de actualizare** care determină în ce măsură ar trebui să preferați recompensa actuală în locul celei viitoare și invers.

## Algoritmul de învățare

Având în vedere ecuația de mai sus, putem scrie acum pseudocodul algoritmului nostru de învățare:

* Inițializați tabelul Q cu valori egale pentru toate stările și acțiunile
* Setați rata de învățare α ← 1
* Repetați simularea de mai multe ori
   1. Începeți dintr-o poziție aleatorie
   1. Repetați
        1. Selectați o acțiune *a* în starea *s*
        2. Executați acțiunea deplasându-vă într-o stare nouă *s'*
        3. Dacă întâlnim condiția de sfârșit al jocului sau recompensa totală este prea mică, încheiați simularea  
        4. Calculați recompensa *r* în noua stare
        5. Actualizați funcția Q conform ecuației Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Actualizați recompensa totală și micșorați α.

## Exploatare versus explorare

În algoritmul de mai sus, nu am specificat exact cum ar trebui să alegem o acțiune la pasul 2.1. Dacă alegem acțiunea aleatoriu, vom **explora** mediul la întâmplare și este foarte probabil să murim adesea, precum și să explorăm zone în care nu am ajunge în mod normal. O abordare alternativă ar fi să **exploatăm** valorile tabelului Q pe care le cunoaștem deja și, astfel, să alegem cea mai bună acțiune (cu o valoare mai mare în tabelul Q) în starea *s*. Totuși, acest lucru ne va împiedica să explorăm alte stări și este posibil să nu găsim soluția optimă.

Prin urmare, cea mai bună abordare este să găsim un echilibru între explorare și exploatare. Putem face acest lucru alegând acțiunea în starea *s* cu probabilități proporționale cu valorile din tabelul Q. La început, când valorile din tabelul Q sunt toate egale, alegerea va fi aleatorie; însă, pe măsură ce aflăm mai multe despre mediu, vom urma mai probabil traseul optim, permițând totodată agentului să aleagă din când în când o cale neexplorată.

## Implementare în Python

Acum suntem gata să implementăm algoritmul de învățare. Înainte de aceasta, avem nevoie și de o funcție care să transforme numere arbitrare din tabelul Q într-un vector de probabilități pentru acțiunile corespunzătoare.

1. Creați o funcție `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Adăugăm câteva `eps` la vectorul inițial pentru a evita împărțirea la 0 în cazul inițial, când toate componentele vectorului sunt identice.

Rulați algoritmul de învățare în 5000 de experimente, numite și **epoci**: (blocul de cod 8)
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

După executarea acestui algoritm, tabelul Q ar trebui să fie actualizat cu valori care definesc atractivitatea diferitelor acțiuni la fiecare pas. Putem încerca să vizualizăm tabelul Q desenând în fiecare celulă un vector care indică direcția de deplasare dorită. Pentru simplitate, desenăm un cerculeț în locul vârfului unei săgeți.

<img src="../../../../translated_images/ro/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Verificarea politicii

Deoarece Q-Table enumeră „atractivitatea” fiecărei acțiuni în fiecare stare, o putem folosi cu ușurință pentru a defini navigarea eficientă în lumea noastră. În cel mai simplu caz, putem selecta acțiunea corespunzătoare celei mai mari valori din Q-Table: (blocul de cod 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Dacă încercați codul de mai sus de mai multe ori, este posibil să observați că uneori „se blochează” și trebuie să apăsați butonul STOP din notebook pentru a-l întrerupe. Acest lucru se întâmplă deoarece pot exista situații în care două stări „indică” una spre cealaltă în ceea ce privește valoarea Q optimă, caz în care agentul ajunge să se deplaseze la nesfârșit între acele stări.

## 🚀Provocare

> **Sarcina 1:** Modificați `walk` funcția pentru a limita lungimea maximă a traseului la un anumit număr de pași (de exemplu, 100), și urmăriți cum codul de mai sus returnează din când în când această valoare.

> **Sarcina 2:** Modificați `walk` funcția astfel încât agentul să nu se mai întoarcă în locurile în care a fost deja. Astfel, `walk` nu va mai intra în buclă, însă agentul poate ajunge în continuare „prins” într-un loc din care nu poate scăpa.

## Navigare

O politică de navigare mai bună ar fi cea pe care am folosit-o în timpul antrenării, care combină exploatarea și explorarea. Conform acestei politici, vom selecta fiecare acțiune cu o anumită probabilitate, proporțională cu valorile din Q-Table. Această strategie poate face în continuare ca agentul să se întoarcă într-o poziție pe care a explorat-o deja, dar, după cum puteți vedea din codul de mai jos, rezultă într-un traseu mediu foarte scurt până la locul dorit (amintiți-vă că `print_statistics` rulează simularea de 100 de ori): (blocul de cod 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

După rularea acestui cod, ar trebui să obțineți o lungime medie a traseului mult mai mică decât înainte, în intervalul 3–6.

## Analizarea procesului de învățare

Așa cum am menționat, procesul de învățare presupune un echilibru între explorare și exploatarea cunoștințelor dobândite despre structura spațiului problemei. Am văzut că rezultatele învățării (capacitatea de a ajuta un agent să găsească un traseu scurt către obiectiv) s-au îmbunătățit, dar este interesant și să observăm cum evoluează lungimea medie a traseului în timpul procesului de învățare:

<img src="../../../../translated_images/ro/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Concluziile pot fi rezumate astfel:

- **Lungimea medie a traseului crește**. Vedem aici că, la început, lungimea medie a traseului crește. Probabil că acest lucru se datorează faptului că, atunci când nu știm nimic despre mediu, este posibil să rămânem blocați în stări nefavorabile, cu apă sau cu lupi. Pe măsură ce învățăm mai mult și începem să folosim aceste cunoștințe, putem explora mediul mai mult timp, dar încă nu știm prea bine unde se află merele.

- **Lungimea traseului scade pe măsură ce învățăm mai mult**. După ce învățăm suficient, agentului îi este mai ușor să atingă obiectivul, iar lungimea traseului începe să scadă. Totuși, continuăm să explorăm, așa că ne abatem adesea de la cel mai bun traseu și explorăm opțiuni noi, ceea ce face traseul mai lung decât cel optim.

- **Lungimea crește brusc**. Observăm și în acest grafic că, la un moment dat, lungimea a crescut brusc. Acest lucru indică natura stocastică a procesului și faptul că, la un moment dat, putem „strica” coeficienții din Q-Table suprascriindu-i cu valori noi. În mod ideal, acest efect ar trebui redus prin scăderea ratei de învățare (de exemplu, spre sfârșitul antrenării, ajustăm valorile din Q-Table doar cu o valoare mică).

În general, este important să reținem că succesul și calitatea procesului de învățare depind în mare măsură de parametri precum rata de învățare, reducerea ratei de învățare și factorul de discount. Aceștia sunt adesea numiți **hiperparametri**, pentru a-i deosebi de **parametri**, pe care îi optimizăm în timpul antrenării (de exemplu, coeficienții din Q-Table). Procesul de găsire a celor mai bune valori pentru hiperparametri se numește **optimizarea hiperparametrilor**, și merită un subiect separat.

## [Test după curs](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Temă 
[O lume mai realistă](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->