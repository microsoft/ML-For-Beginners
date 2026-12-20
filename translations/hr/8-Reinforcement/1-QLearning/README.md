# Uvod u učenje potkrepljivanjem i Q-učenje

![Sažetak učenja potkrepljivanjem u strojnom učenju prikazan u obliku sketchnotea](../../../../translated_images/hr/ml-reinforcement.94024374d63348db.webp)
> Sketchnote autora [Tomomi Imura](https://www.twitter.com/girlie_mac)

Učenje potkrepljivanjem obuhvaća tri važna pojma: agenta, neka stanja i skup radnji za svako stanje. Izvršavanjem radnje u zadanom stanju agent dobiva nagradu. Zamislite ponovno računalnu igru Super Mario. Vi ste Mario, nalazite se u razini igre, pokraj ruba litice. Iznad vas je novčić. To što ste Mario, u razini igre, na određenom položaju... to je vaše stanje. Pomak za jedno mjesto udesno (radnja) odvest će vas preko ruba, a za to biste dobili nizak brojčani rezultat. Međutim, pritiskom na tipku za skok osvojili biste bod i ostali živi. To je pozitivan ishod i za njega biste trebali dobiti pozitivan brojčani rezultat.

Upotrebom učenja potkrepljivanjem i simulatora (igre), možete naučiti igrati igru tako da maksimalno povećate nagradu, odnosno da ostanete živi i osvojite što više bodova.

[![Uvod u učenje potkrepljivanjem](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Kliknite gornju sliku da biste poslušali Dmitrija kako govori o učenju potkrepljivanjem

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Preduvjeti i postavljanje okruženja

U ovoj ćemo lekciji eksperimentirati s kodom u Pythonu. Trebali biste moći pokrenuti kod iz Jupyterove bilježnice za ovu lekciju, bilo na svom računalu ili u oblaku.

Možete otvoriti [bilježnicu s lekcijom](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) i pratiti lekciju dok izrađujete projekt.

> **Napomena:** Ako ovaj kod otvarate iz oblaka, morate dohvatiti i [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) datoteku koja se koristi u kodu bilježnice. Dodajte je u isti direktorij kao i bilježnicu. Provjerite jesu li `numpy`, `matplotlib`i `opencv-python` instalirani (`pip install numpy matplotlib opencv-python`), jer `rlboard.py` koristi OpenCV (`cv2`) za prikaz ploče.

## Uvod

U ovoj ćemo lekciji istražiti svijet **[Petra i vuka](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, nadahnut glazbenom bajkom ruskog skladatelja [Sergeja Prokofjeva](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Upotrijebit ćemo **učenje potkrepljivanjem** kako bi Peter istražio svoje okruženje, skupljao ukusne jabuke i izbjegavao susret s vukom.

**Učenje potkrepljivanjem** (UP) je tehnika učenja koja nam omogućuje da naučimo optimalno ponašanje **agenta** u nekom **okruženju** izvođenjem brojnih eksperimenata. Agent u tom okruženju trebao bi imati neki **cilj**, definiran **funkcijom nagrade**.

## Okruženje

Radi jednostavnosti, zamislimo da je Peterov svijet kvadratna ploča veličine `width` x `height`, poput ove:

![Peterovo okruženje](../../../../translated_images/hr/environment.40ba3cb66256c93f.webp)

Svaka ćelija na ovoj ploči može biti:

* **tlo**, po kojem Peter i druga bića mogu hodati.
* **voda**, po kojoj očito ne možete hodati.
* stablo **stablo** ili **trava**, mjesto na kojem se možete odmoriti.
* jabuka **jabuka**, koja predstavlja nešto što bi Peter rado pronašao kako bi se prehranio.
* vuk **vuk**, koji je opasan i kojeg treba izbjegavati.

Postoji zaseban Pythonov modul, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), koji sadrži kod za rad s ovim okruženjem. Budući da taj kod nije važan za razumijevanje naših pojmova, uvest ćemo modul i upotrijebiti ga za izradu ogledne ploče (blok koda 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Ovaj bi kod trebao ispisati sliku okruženja sličnu gornjoj.

## Radnje i politika

U našem bi primjeru Peterov cilj bio pronaći jabuku i pritom izbjegavati vuka i druge prepreke. Da bi to postigao, može jednostavno hodati uokolo dok ne pronađe jabuku.

Stoga na svakom položaju može birati između sljedećih radnji: gore, dolje, lijevo i desno.

Te ćemo radnje definirati kao rječnik i povezati ih s parovima odgovarajućih promjena koordinata. Primjerice, pomak udesno (`R`) odgovarao bi paru `(1,0)`. (blok koda 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Ukratko, strategija i cilj ovog scenarija su sljedeći:

- **Strategija**, našeg agenta (Petra) definirana je takozvanom **politikom**. Politika je funkcija koja vraća radnju za bilo koje zadano stanje. U našem je slučaju stanje problema prikazano pločom, uključujući trenutačni položaj igrača.

- **Cilj**, učenja potkrepljivanjem naposljetku je naučiti dobru politiku koja će nam omogućiti učinkovito rješavanje problema. Za početak, razmotrimo najjednostavniju politiku koja se naziva **slučajna šetnja**.

## Slučajna šetnja

Najprije pokušajmo riješiti problem implementacijom strategije slučajne šetnje. U slučajnoj šetnji nasumično biramo sljedeću radnju među dopuštenim radnjama sve dok ne stignemo do jabuke (blok koda 3).

1. Implementirajte slučajnu šetnju pomoću koda u nastavku:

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

    Poziv funkcije `walk` trebao bi vratiti duljinu odgovarajuće putanje, koja se može razlikovati od jednog pokretanja do drugog. 

1. Pokrenite eksperiment šetnje nekoliko puta (recimo 100 puta), pa ispišite dobivenu statistiku (blok koda 4):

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

    Imajte na umu da je prosječna duljina putanje oko 30 – 40 koraka, što je prilično mnogo s obzirom na to da je prosječna udaljenost do najbliže jabuke oko 5 – 6 koraka.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Funkcija nagrade

Da bismo svoju politiku učinili inteligentnijom, moramo razumjeti koji su potezi „bolji” od drugih. Da bismo to postigli, moramo definirati svoj cilj.

Cilj se može definirati pomoću **funkcije nagrade**, koja će za svako stanje vratiti određenu vrijednost rezultata. Što je broj veći, to je nagrada bolja. (blok koda 5)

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

Zanimljivo je da nam se u većini slučajeva za funkcije nagrade *značajna nagrada dodjeljuje tek na kraju igre*. To znači da bi naš algoritam nekako trebao zapamtiti „dobre” korake koji na kraju vode do pozitivne nagrade i povećati njihovu važnost. Slično tome, trebalo bi obeshrabriti sve poteze koji vode do loših ishoda.

## Q-učenje

Algoritam o kojem ćemo ovdje govoriti zove se **Q-učenje**. U tom je algoritmu politika definirana funkcijom (ili strukturom podataka) koja se naziva **Q-tablica**. Ona bilježi „dobrotu” svake radnje u zadanom stanju.

Naziva se Q-tablicom jer ju je često praktično prikazati kao tablicu ili višedimenzionalno polje. Budući da naša ploča ima dimenzije `width` x `height`, Q-tablicu možemo prikazati pomoću numpy polja oblika `width` x `height` x `len(actions)`: (blok koda 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Primijetite da sve vrijednosti Q-tablice inicijaliziramo jednakom vrijednošću, u našem slučaju s 0,25. To odgovara politici „slučajne šetnje” jer su svi potezi u svakom stanju jednako dobri. Q-tablicu možemo proslijediti funkciji `plot` kako bismo prikazali tablicu na ploči: `m.plot(Q)`.

![Peterovo okruženje](../../../../translated_images/hr/env_init.04e8f26d2d60089e.webp)

U sredini svake ćelije nalazi se „strelica” koja pokazuje željeni smjer kretanja. Budući da su svi smjerovi jednako dobri, prikazuje se točka.

Sada trebamo pokrenuti simulaciju, istražiti okruženje i naučiti bolju raspodjelu vrijednosti Q-tablice, što će nam omogućiti da mnogo brže pronađemo put do jabuke.

## Suština Q-učenja: Bellmanova jednadžba

Kad se počnemo kretati, svaka će radnja imati odgovarajuću nagradu, odnosno teoretski možemo odabrati sljedeću radnju na temelju najveće neposredne nagrade. Međutim, u većini stanja potez neće ostvariti naš cilj, a to je stići do jabuke, pa ne možemo odmah odlučiti koji je smjer bolji.

> Imajte na umu da nije važan neposredni ishod, već konačni ishod koji ćemo dobiti na kraju simulacije.

Kako bismo uzeli u obzir tu odgođenu nagradu, moramo se poslužiti načelima **[dinamičkog programiranja](https://en.wikipedia.org/wiki/Dynamic_programming)**, koja nam omogućuju da o našem problemu razmišljamo rekurzivno.

Pretpostavimo da se sada nalazimo u stanju *s*, i želimo prijeći u sljedeće stanje *s'*. Time ćemo dobiti neposrednu nagradu *r(s,a)*, koju određuje funkcija nagrade, te neku buduću nagradu. Pretpostavimo li da naša Q-tablica ispravno prikazuje „privlačnost” svake radnje, tada ćemo u stanju *s'* odabrati radnju *a* koja odgovara najvećoj vrijednosti *Q(s',a')*. Stoga će najbolja moguća buduća nagrada koju bismo mogli dobiti u stanju *s* biti definirana kao `max`<sub>a'</sub>*Q(s',a')* (ovdje se maksimum računa za sve moguće radnje *a'* u stanju *s'*).

Tako dobivamo **Bellmanovu formulu** za izračun vrijednosti Q-tablice u stanju *s*, za zadanu radnju *a*:

<img src="../../../../translated_images/hr/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Ovdje je γ takozvani **faktor diskontiranja** koji određuje u kojoj mjeri trebate dati prednost trenutačnoj nagradi u odnosu na buduću nagradu i obrnuto.

## Algoritam učenja

Na temelju gornje jednadžbe sada možemo napisati pseudokod za naš algoritam učenja:

* Inicijalizirajte Q-tablicu Q jednakim brojevima za sva stanja i radnje
* Postavite stopu učenja α ← 1
* Ponovite simulaciju mnogo puta
   1. Započnite na nasumičnom položaju
   1. Ponavljajte
        1. Odaberite radnju *a* u stanju *s*
        2. Izvršite radnju prelaskom u novo stanje *s'*
        3. Ako naiđemo na uvjet za završetak igre ili je ukupna nagrada premala, prekinite simulaciju  
        4. Izračunajte nagradu *r* u novom stanju
        5. Ažurirajte Q-funkciju prema Bellmanovoj jednadžbi: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Ažurirajte ukupnu nagradu i smanjite α.

## Iskorištavanje nasuprot istraživanju

U gornjem algoritmu nismo naveli kako točno trebamo odabrati radnju u koraku 2.1. Ako radnju odaberemo nasumično, nasumično ćemo **istraživati** okruženje te ćemo vjerojatno često poginuti i istraživati područja u koja inače ne bismo išli. Drugi bi pristup bio **iskorištavati** vrijednosti Q-tablice koje već poznajemo i tako odabrati najbolju radnju (s većom vrijednošću u Q-tablici) u stanju *s*. Međutim, to bi nas spriječilo da istražujemo druga stanja i vjerojatno ne bismo pronašli optimalno rješenje.

Stoga je najbolje uravnotežiti istraživanje i iskorištavanje. To možemo učiniti tako da radnju u stanju *s* odabiremo s vjerojatnostima razmjernima vrijednostima u Q-tablici. Na početku, kad su sve vrijednosti u Q-tablici jednake, to bi odgovaralo nasumičnom odabiru. No kako učimo više o svom okruženju, vjerojatnije je da ćemo slijediti optimalnu rutu, a agentu ćemo povremeno omogućiti da odabere još neistraženi put.

## Implementacija u Pythonu

Sada smo spremni implementirati algoritam učenja. Prije toga potrebna nam je i funkcija koja će proizvoljne brojeve u Q-tablici pretvoriti u vektor vjerojatnosti za odgovarajuće radnje.

1. Stvorite funkciju `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Dodajemo nekoliko `eps` izvorom vektoru kako bismo izbjegli dijeljenje s nulom u početnom slučaju, kad su sve komponente vektora jednake.

Pokrenimo algoritam učenja kroz 5000 eksperimenata, koji se nazivaju i **epohama**: (blok koda 8)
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

Nakon izvršavanja ovog algoritma, Q-tablica trebala bi se ažurirati vrijednostima koje određuju privlačnost različitih radnji u svakom koraku. Možemo pokušati vizualizirati Q-tablicu tako da u svakoj ćeliji iscrtamo vektor usmjeren u željenom smjeru kretanja. Radi jednostavnosti crtamo mali krug umjesto vrha strelice.

<img src="../../../../translated_images/hr/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Provjera politike

Budući da Q-tablica navodi „privlačnost” svake radnje u svakom stanju, vrlo ju je jednostavno upotrijebiti za definiranje učinkovitog kretanja kroz naš svijet. U najjednostavnijem slučaju možemo odabrati radnju koja odgovara najvećoj vrijednosti u Q-tablici: (blok koda 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ako nekoliko puta isprobate gornji kôd, možda ćete primijetiti da se ponekad „zaglaví” pa morate pritisnuti gumb STOP u bilježnici kako biste prekinuli izvođenje. To se događa zato što se može dogoditi da dva stanja „upućuju” jedno na drugo u smislu optimalne Q-vrijednosti, pa se agent na kraju beskonačno kreće između tih stanja.

## 🚀Izazov

> **Zadatak 1:** Izmijenite funkciju `walk` kako biste ograničili maksimalnu duljinu puta na određeni broj koraka (recimo, 100), i promatrajte kako gornji kôd povremeno vraća tu vrijednost.

> **Zadatak 2:** Izmijenite funkciju `walk` tako da se ne vraća na mjesta na kojima je već bio. Time ćete spriječiti `walk` beskonačno ponavljanje, no agent se i dalje može naći „zarobljen” na mjestu s kojeg ne može pobjeći.

## Navigacija

Bolja strategija navigacije bila bi ona koju smo koristili tijekom treniranja, a koja kombinira iskorištavanje naučenog i istraživanje. Prema toj strategiji odabrat ćemo svaku radnju s određenom vjerojatnošću, razmjernom vrijednostima u Q-tablici. Takva strategija i dalje može dovesti do toga da se agent vrati na položaj koji je već istražio, no, kao što možete vidjeti iz kôda u nastavku, prosječna duljina puta do željenog odredišta vrlo je kratka (imajte na umu da `print_statistics` pokreće simulaciju 100 puta): (blok koda 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Nakon pokretanja ovog kôda trebali biste dobiti znatno kraću prosječnu duljinu puta nego prije, u rasponu od 3 do 6.

## Istraživanje procesa učenja

Kao što smo spomenuli, proces učenja predstavlja ravnotežu između istraživanja i iskorištavanja stečenog znanja o strukturi problemskog prostora. Vidjeli smo da su se rezultati učenja (sposobnost pomaganja agentu da pronađe kratak put do cilja) poboljšali, no zanimljivo je i promatrati kako se prosječna duljina puta mijenja tijekom procesa učenja:

<img src="../../../../translated_images/hr/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Učenje se može sažeti ovako:

- **Prosječna duljina puta raste**. Ovdje vidimo da prosječna duljina puta u početku raste. Vjerojatno je to zato što se, kad ne znamo ništa o okruženju, često nađemo u lošim stanjima, poput vode ili vuka, i ondje zapnemo. Kako učimo više i počinjemo primjenjivati to znanje, možemo dulje istraživati okruženje, ali još uvijek ne znamo dobro gdje se nalaze jabuke.

- **Duljina puta smanjuje se kako učimo više**. Kad naučimo dovoljno, agentu postaje lakše postići cilj i duljina puta počinje se smanjivati. Međutim, i dalje smo otvoreni za istraživanje, pa često skrećemo s najboljeg puta i istražujemo nove mogućnosti, zbog čega je put dulji od optimalnog.

- **Duljina naglo raste**. Na ovom grafu uočavamo i da se u jednom trenutku duljina naglo povećala. To upućuje na stohastičku prirodu procesa i na to da u nekom trenutku možemo „pokvariti” koeficijente Q-tablice tako što ćemo ih prepisati novim vrijednostima. To bi u idealnom slučaju trebalo svesti na minimum smanjivanjem stope učenja (primjerice, pred kraj treniranja vrijednosti Q-tablice prilagođavamo samo za malu vrijednost).

Općenito, važno je imati na umu da uspjeh i kvaliteta procesa učenja uvelike ovise o parametrima kao što su stopa učenja, smanjenje stope učenja i faktor diskontiranja. Ti se parametri često nazivaju **hiperparametrima**, kako bi se razlikovali od **parametara**, koje optimiziramo tijekom treniranja (primjerice, koeficijenata Q-tablice). Postupak pronalaženja najboljih vrijednosti hiperparametara naziva se **optimizacija hiperparametara**, i zaslužuje zasebnu temu.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Zadatak 
[Realističniji svijet](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->