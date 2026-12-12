# Patinajul CartPole

Problema pe care am rezolvat-o în lecția anterioară poate părea o problemă-jucărie, fără prea multe aplicații în situații reale. Nu este cazul, deoarece multe probleme din lumea reală au și ele acest scenariu — inclusiv jocul de șah sau Go. Sunt similare, pentru că avem și noi o tablă cu reguli date și o **stare discretă**.

## [Chestionar înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introducere

În această lecție vom aplica aceleași principii de Q-Learning unei probleme cu **stare continuă**, adică o stare definită de unul sau mai multe numere reale. Vom aborda următoarea problemă:

> **Problemă**: Dacă Peter vrea să scape de lup, trebuie să se poată mișca mai repede. Vom vedea cum poate Peter să învețe să patineze și, mai precis, să-și mențină echilibrul folosind Q-Learning.

![Marea evadare!](../../../../translated_images/ro/escape.18862db9930337e3.webp)

> Peter și prietenii lui găsesc o soluție ingenioasă ca să scape de lup! Imagine de [Jen Looper](https://twitter.com/jenlooper)

Vom folosi o versiune simplificată a menținerii echilibrului, cunoscută drept problema **CartPole** . În lumea cartpole, avem un cărucior orizontal care se poate deplasa la stânga sau la dreapta, iar obiectivul este să menținem în echilibru un stâlp vertical deasupra căruciorului.

<img alt="a cartpole" src="../../../../translated_images/ro/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Cerințe preliminare

În această lecție vom folosi o bibliotecă numită **OpenAI Gym** pentru a simula diferite **medii**. Puteți rula local codul acestei lecții (de exemplu, din Visual Studio Code), caz în care simularea se va deschide într-o fereastră nouă. Dacă rulați codul online, poate fi nevoie să faceți câteva modificări, descrise [aici](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

În lecția anterioară, regulile jocului și starea erau definite de `Board` pe care l-am definit noi. Aici vom folosi o **mediu de simulare special**, care va simula fizica din spatele stâlpului aflat în echilibru. Unul dintre cele mai populare medii de simulare pentru antrenarea algoritmilor de învățare prin întărire se numește [Gym](https://gym.openai.com/), care este întreținut de [OpenAI](https://openai.com/). Folosind acest gym, putem crea diferite **medii** de la o simulare cartpole până la jocuri Atari.

> **Notă**: Puteți vedea alte medii disponibile în OpenAI Gym [aici](https://gym.openai.com/envs/#classic_control). 

Mai întâi, să instalăm gym și să importăm bibliotecile necesare (bloc de cod 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Exercițiu — inițializarea unui mediu cartpole

Pentru a lucra la problema menținerii în echilibru a unui cartpole, trebuie să inițializăm mediul corespunzător. Fiecare mediu are un:

- **Spațiu de observații** care definește structura informațiilor pe care le primim din mediu. În problema cartpole, primim poziția stâlpului, viteza și alte valori.

- **Spațiu de acțiuni** care definește acțiunile posibile. În cazul nostru, spațiul de acțiuni este discret și constă din două acțiuni — **stânga** și **dreapta**. (bloc de cod 2)

1. Pentru inițializare, introduceți următorul cod:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Ca să vedem cum funcționează mediul, să rulăm o simulare scurtă de 100 de pași. La fiecare pas, indicăm una dintre acțiunile care trebuie efectuate — în această simulare, alegem aleatoriu o acțiune din `action_space`. 

1. Rulați codul de mai jos și vedeți ce rezultat obțineți.

    ✅ Rețineți că este de preferat să rulați acest cod într-o instalare locală de Python! (bloc de cod 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Ar trebui să vedeți ceva asemănător cu imaginea aceasta:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. În timpul simulării, trebuie să obținem observații pentru a decide ce să facem. De fapt, funcția step returnează observațiile curente, o valoare de recompensă și indicatorul done, care arată dacă are sau nu sens să continuăm simularea: (bloc de cod 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    În rezultatul afișat în notebook ar trebui să vedeți ceva de genul acesta:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    Vectorul de observații returnat la fiecare pas al simulării conține următoarele valori:
    - Poziția căruciorului
    - Viteza căruciorului
    - Unghiul stâlpului
    - Viteza de rotație a stâlpului

1. Obțineți valorile minime și maxime ale acestor numere: (bloc de cod 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    De asemenea, puteți observa că valoarea recompensei este întotdeauna 1 la fiecare pas al simulării. Asta deoarece obiectivul nostru este să supraviețuim cât mai mult timp, adică să menținem stâlpul într-o poziție suficient de verticală pentru cât mai mult timp.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Discretizarea stării

În Q-Learning, trebuie să construim un Q-Table care definește ce trebuie făcut în fiecare stare. Pentru a putea face acest lucru, starea trebuie să fie **discretă**, mai exact, trebuie să conțină un număr finit de valori discrete. Prin urmare, trebuie să **discretizăm** observațiile, mapându-le la un set finit de stări.

Există câteva moduri de a face acest lucru:

- **Împărțirea în intervale**. Dacă știm intervalul unei anumite valori, îl putem împărți într-un număr de **intervale**, și apoi înlocui valoarea cu numărul intervalului căruia îi aparține. Acest lucru se poate face folosind metoda din numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . În acest caz, vom cunoaște cu precizie dimensiunea stării, deoarece aceasta va depinde de numărul de intervale pe care îl alegem pentru discretizare.
  
✅ Putem folosi interpolarea liniară pentru a aduce valorile într-un interval finit (să zicem, de la -20 la 20), apoi să convertim numerele în numere întregi prin rotunjire. Astfel avem ceva mai puțin control asupra dimensiunii stării, mai ales dacă nu cunoaștem intervalele exacte ale valorilor de intrare. De exemplu, în cazul nostru, 2 din cele 4 valori nu au limite superioare sau/inferioare pentru valorile lor, ceea ce poate duce la un număr infinit de stări.

În exemplul nostru, vom folosi a doua abordare. După cum veți observa mai târziu, în ciuda limitelor superioare sau/inferioare nedefinite, aceste valori rareori ies din anumite intervale finite, astfel că stările cu valori extreme vor fi foarte rare.

1. Iată funcția care va prelua observația din modelul nostru și va produce un tuplu cu 4 valori întregi: (bloc de cod 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Să analizăm și o altă metodă de discretizare, folosind intervale: (bloc de cod 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Să rulăm acum o simulare scurtă și să observăm valorile discrete ale mediului. Nu ezitați să încercați atât `discretize` cât și `discretize_bins` și să vedeți dacă există vreo diferență.

    ✅ discretize_bins returnează numărul intervalului, care începe de la 0. Prin urmare, pentru valorile variabilei de intrare din jurul lui 0, returnează numărul din mijlocul intervalului (10). În discretize, nu ne-a interesat intervalul valorilor de ieșire, permițându-le să fie negative; așadar, valorile stării nu sunt deplasate, iar 0 corespunde lui 0. (bloc de cod 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Eliminați comentariul de pe linia care începe cu env.render dacă doriți să vedeți cum se execută mediul. Altfel, îl puteți executa în fundal, ceea ce este mai rapid. Vom folosi această execuție „invizibilă” în timpul procesului nostru de Q-Learning.

## Structura Q-Table

În lecția anterioară, starea era o pereche simplă de numere între 0 și 8, așa că era convenabil să reprezentăm Q-Table printr-un tensor numpy cu forma 8x8x2. Dacă folosim discretizarea în intervale, dimensiunea vectorului stării este, de asemenea, cunoscută, așa că putem folosi aceeași abordare și putem reprezenta starea printr-un tablou cu forma 20x20x10x10x2 (unde 2 este dimensiunea spațiului de acțiuni, iar primele dimensiuni corespund numărului de intervale pe care am ales să le folosim pentru fiecare parametru din spațiul de observații).

Totuși, uneori dimensiunile exacte ale spațiului de observații nu sunt cunoscute. În cazul funcției `discretize` , este posibil să nu știm niciodată sigur că starea noastră rămâne în anumite limite, deoarece unele dintre valorile inițiale nu sunt limitate. Prin urmare, vom folosi o abordare ușor diferită și vom reprezenta Q-Table printr-un dicționar. 

1. Folosiți perechea *(stare, acțiune)* drept cheie a dicționarului, iar valoarea va corespunde valorii unei intrări din Q-Table. (bloc de cod 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Aici definim și o funcție `qvalues()`, care returnează o listă de valori din Q-Table pentru o anumită stare, corespunzătoare tuturor acțiunilor posibile. Dacă intrarea nu există în Q-Table, vom returna 0 ca valoare implicită.

## Să începem Q-Learning

Acum suntem gata să-l învățăm pe Peter să-și mențină echilibrul!

1. Mai întâi, să stabilim câțiva hiperparametri: (bloc de cod 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aici, `alpha` este **rata de învățare** care definește în ce măsură trebuie să ajustăm valorile curente din Q-Table la fiecare pas. În lecția anterioară am început cu 1, apoi am redus-o `alpha` la valori mai mici pe parcursul antrenării. În acest exemplu o vom menține constantă, doar pentru simplitate; puteți experimenta ulterior cu ajustarea valorilor `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Îmbunătățirea algoritmului

Putem aduce două îmbunătățiri algoritmului din lecția anterioară:

- **Calcularea recompensei cumulative medii**, pe parcursul mai multor simulări. Vom afișa progresul la fiecare 5000 de iterații și vom calcula media recompensei cumulative pentru perioada respectivă. Asta înseamnă că, dacă obținem peste 195 de puncte, putem considera problema rezolvată, depășind chiar nivelul de calitate necesar.
  
- **Calcularea celui mai bun rezultat cumulativ mediu**, `Qmax`, iar Q-Table corespunzător acelui rezultat va fi salvat. Când rulați antrenarea, veți observa că uneori rezultatul cumulativ mediu începe să scadă; vrem să păstrăm valorile din Q-Table corespunzătoare celui mai bun model observat în timpul antrenării.

1. Colectați toate recompensele cumulative pentru fiecare simulare în vectorul `rewards` pentru a le putea reprezenta grafic ulterior. (bloc de cod 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Iată ce puteți observa în rezultate:

- **Aproape de obiectivul nostru**. Suntem foarte aproape de obiectivul de a obține 195 de recompense cumulative în peste 100 de rulări consecutive ale simulării sau poate chiar l-am atins deja! Chiar dacă obținem valori mai mici, tot nu putem ști sigur, deoarece calculăm media pentru 5000 de rulări, iar criteriile oficiale cer doar 100 de rulări.
  
- **Recompensa începe să scadă**. Uneori recompensa începe să scadă, ceea ce înseamnă că putem „distruge” valorile deja învățate din Q-Table, înlocuindu-le cu valori care înrăutățesc situația.

Această observație devine mai evidentă dacă reprezentăm grafic progresul antrenării.

## Reprezentarea grafică a progresului antrenării

În timpul antrenării, am colectat valoarea recompensei cumulative la fiecare iterație în vectorul `rewards` . Iată cum arată atunci când o reprezentăm în funcție de numărul iterației:

```python
plt.plot(rewards)
```

![progresul brut](../../../../translated_images/ro/train_progress_raw.2adfdf2daea09c59.webp)

Din acest grafic nu se poate deduce nimic, deoarece, din cauza naturii stocastice a procesului de antrenare, durata sesiunilor de antrenare variază foarte mult. Pentru ca graficul să fie mai ușor de interpretat, putem calcula **media mobilă** pe parcursul unei serii de experimente, să zicem 100. Acest lucru se poate face cu ușurință folosind `np.convolve`: (bloc de cod 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![progresul antrenării](../../../../translated_images/ro/train_progress_runav.c71694a8fa9ab359.webp)

## Variația hiperparametrilor

Pentru a face învățarea mai stabilă, este bine să ajustăm unii dintre hiperparametri în timpul antrenării. Mai exact:

- **Pentru rata de învățare**, `alpha`, putem începe cu valori apropiate de 1, apoi să reducem treptat parametrul. În timp, vom obține valori bune ale probabilităților în Q-Table și, prin urmare, ar trebui să le ajustăm ușor, nu să le înlocuim complet cu valori noi.

- **Mărirea lui epsilon**. Am putea dori să mărim `epsilon` treptat, pentru a explora mai puțin și a exploata mai mult. Probabil are sens să începem cu o valoare mai mică a `epsilon`și să o creștem până aproape de 1.

> **Sarcina 1**: Experimentați cu valorile hiperparametrilor și vedeți dacă puteți obține o recompensă cumulativă mai mare. Reușiți să depășiți 195?

> **Sarcina 2**: Pentru a rezolva oficial problema, trebuie să obții o recompensă medie de 195 în 100 de rulări consecutive. Măsoară acest lucru în timpul antrenării și asigură-te că ai rezolvat oficial problema!

## Vizualizarea rezultatului în acțiune

Ar fi interesant să vedem cum se comportă efectiv modelul antrenat. Să rulăm simularea și să urmăm aceeași strategie de selectare a acțiunilor ca în timpul antrenării, eșantionând conform distribuției de probabilitate din Q-Table: (bloc de cod 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Ar trebui să vezi ceva de genul acesta:

![un pendul inversat pe cărucior, în echilibru](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Provocare

> **Sarcina 3**: Aici am folosit copia finală a Q-Table, care s-ar putea să nu fie cea mai bună. Amintește-ți că am salvat Q-Table cu cele mai bune performanțe în `Qbest` variabilă! Încearcă același exemplu cu Q-Table cu cele mai bune performanțe, copiind `Qbest` în `Q` și vezi dacă observi diferența.

> **Sarcina 4**: Aici nu am selectat cea mai bună acțiune la fiecare pas, ci am eșantionat conform distribuției de probabilitate corespunzătoare. Ar avea mai mult sens să selectăm întotdeauna cea mai bună acțiune, cu cea mai mare valoare din Q-Table? Acest lucru se poate face folosind `np.argmax` funcția pentru a afla numărul acțiunii corespunzătoare celei mai mari valori din Q-Table. Implementează această strategie și vezi dacă îmbunătățește echilibrarea.

## [Chestionar de după curs](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Temă
[Antrenează un Mountain Car](assignment.md)

## Concluzie

Am învățat cum să antrenăm agenți pentru a obține rezultate bune doar oferindu-le o funcție de recompensă care definește starea dorită a jocului și dându-le posibilitatea de a explora inteligent spațiul de căutare. Am aplicat cu succes algoritmul Q-Learning în medii discrete și continue, dar cu acțiuni discrete.

Este important să studiem și situațiile în care starea acțiunii este, de asemenea, continuă, iar spațiul de observație este mult mai complex, cum ar fi imaginea de pe ecranul unui joc Atari. În astfel de probleme, de multe ori trebuie să folosim tehnici de învățare automată mai puternice, precum rețelele neuronale, pentru a obține rezultate bune. Aceste subiecte mai avansate vor fi abordate în viitorul nostru curs avansat de inteligență artificială.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->