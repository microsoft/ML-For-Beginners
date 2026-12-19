# Sissejuhatus tugevdusõppesse ja Q-õppesse

![Kokkuvõte masinõppe tugevdusõppest visuaalses konspektis](../../../../translated_images/et/ml-reinforcement.94024374d63348db.webp)
> Visuaalse konspekti autor [Tomomi Imura](https://www.twitter.com/girlie_mac)

Tugevdusõppes on kolm olulist mõistet: agent, mõned olekud ja igas olekus saadaolevate tegevuste hulk. Määratud olekus tegevuse sooritamisel saab agent tasu. Kujuta taas ette arvutimängu Super Mario. Sina oled Mario, mängutasemel kaljuserva kõrval. Sinu kohal on münt. Sina kui Mario mängutasemel kindlas asukohas ... see on sinu olek. Liikumine ühe sammu võrra paremale (on tegevus) viib sind üle serva ja selle eest saad väikese arvulise skoori. Kui aga vajutad hüppenuppu, saad punkti ja jääd ellu. See on positiivne tulemus ja selle eest peaks saama positiivse arvulise skoori.

Tugevdusõppe ja simulaatori abil (mängu)saad õppida mängu mängima nii, et maksimeerida tasu, milleks on ellujäämine ja võimalikult suure hulga punktide kogumine.

[![Tugevdusõppe tutvustus](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Klõpsa ülaloleval pildil, et kuulata Dmitry arutelu tugevdusõppe teemal

## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Eeldused ja seadistamine

Selles tunnis katsetame Pythonis kirjutatud koodiga. Sul peaks olema võimalik käivitada selle tunni Jupyter Notebooki koodi kas oma arvutis või pilves.

Saad avada [tunni märkmiku](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) ja läbida tunni, et seda koostada.

> **Märkus:** Kui avad selle koodi pilvest, pead hankima ka faili [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) ; seda kasutatakse märkmiku koodis. Lisa see märkmikuga samasse kataloogi. Veendu, et `numpy`, `matplotlib`ja `opencv-python` on installitud (`pip install numpy matplotlib opencv-python`), kuna `rlboard.py` kasutab OpenCV-d (`cv2`) mängulaua kuvamiseks.

## Sissejuhatus

Selles tunnis uurime maailma, kus tegutsevad **[Peeter ja hunt](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, mis on inspireeritud vene helilooja muusikalisest muinasjutust, [Sergei Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Kasutame **tugevdusõpet** selleks, et Peeter saaks oma keskkonda uurida, maitsvaid õunu koguda ja hundiga kohtumist vältida.

**Tugevdusõpe** (RL) on õppemeetod, mis võimaldab meil õppida agendi optimaalset käitumist **agendi** mõnes **keskkonnas** paljude katsete abil. Selles keskkonnas peaks agendil olema mingi **eesmärk**, mille määrab **tasufunktsioon**.

## Keskkond

Lihtsuse huvides kujutame ette, et Peetri maailm on ruudukujuline mängulaud mõõtmetega `width` x `height`, nagu siin:

![Peetri keskkond](../../../../translated_images/et/environment.40ba3cb66256c93f.webp)

Selle mängulaua iga ruut võib olla üks järgmistest:

* **maa**, millel Peeter ja teised olendid saavad kõndida.
* **vesi**, millel ilmselgelt kõndida ei saa.
* üks **puu** või **rohi**, koht, kus saab puhata.
* üks **õun**, mis tähistab midagi, mida Peetril oleks hea leida, et end toita.
* üks **hunt**, mis on ohtlik ja mida tuleks vältida.

Eraldi Pythoni moodul [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py)sisaldab selle keskkonnaga töötamiseks vajalikku koodi. Kuna see kood pole meie mõistete mõistmiseks oluline, impordime mooduli ja kasutame seda näidislaua loomiseks (koodiplokk 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

See kood peaks väljastama keskkonnast pildi, mis sarnaneb ülalolevaga.

## Tegevused ja poliitika

Meie näites on Peetri eesmärk leida õun, vältides samal ajal hunti ja muid takistusi. Selleks võib ta lihtsalt ringi kõndida, kuni leiab õuna.

Seega saab ta igas asukohas valida järgmiste tegevuste seast: üles, alla, vasakule ja paremale.

Määratleme need tegevused sõnastikuna ning seome need vastavate koordinaadimuutuste paaridega. Näiteks paremale liikumine (`R`) vastaks paarile `(1,0)`. (koodiplokk 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Kokkuvõttes on selle olukorra strateegia ja eesmärk järgmised:

- **Meie agendi**, strateegia (Peetri) määrab nn **poliitika**. Poliitika on funktsioon, mis tagastab mis tahes antud olekus tegevuse. Meie puhul tähistab probleemi olekut mängulaud, sealhulgas mängija praegune asukoht.

- **Tugevdusõppe**, eesmärk on lõpuks õppida hea poliitika, mis võimaldab meil probleemi tõhusalt lahendada. Alustuseks vaatleme aga kõige lihtsamat poliitikat, mida nimetatakse **juhuslikuks kõnniks**.

## Juhuslik kõnd

Kõigepealt lahendame probleemi juhusliku kõnni strateegia abil. Juhusliku kõnni korral valime lubatud tegevuste seast järgmise tegevuse juhuslikult, kuni jõuame õunani (koodiplokk 3).

1. Rakenda juhuslikku kõndi alloleva koodiga:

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

    Väljakutse `walk` peaks tagastama vastava teekonna pikkuse, mis võib eri käivitustel erineda. 

1. Käivita kõnnieksperimenti mitu korda (näiteks 100 korda)ja väljasta saadud statistika (koodiplokk 4):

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

    Pane tähele, et teekonna keskmine pikkus on umbes 30–40 sammu, mida on üsna palju, arvestades, et lähima õunani on keskmiselt umbes 5–6 sammu.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Tasufunktsioon

Et muuta meie poliitika arukamaks, peame mõistma, millised käigud on teistest „paremad“. Selleks peame määratlema oma eesmärgi.

Eesmärgi saab määratleda **tasufunktsiooni**, abil, mis tagastab iga oleku kohta skooriväärtuse. Mida suurem arv, seda parem on tasufunktsiooni hinnang. (koodiplokk 5)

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

Tasufunktsioonide puhul on huvitav see, et enamasti *saame märkimisväärse tasu alles mängu lõpus*. See tähendab, et meie algoritm peaks kuidagi meeles pidama „häid“ samme, mis viivad mängu lõpus positiivse tasuni, ja suurendama nende tähtsust. Samuti tuleks vältida kõiki käike, mis viivad halbade tulemusteni.

## Q-õpe

Siin käsitleme algoritmi, mida nimetatakse **Q-õppeks**. Selles algoritmis määrab poliitika funktsioon (või andmestruktuur) nimega **Q-tabel**. See salvestab kõigi antud olekus võimalike tegevuste „headuse“.

Seda nimetatakse Q-tabeliks, sest sageli on mugav esitada seda tabeli või mitmemõõtmelise massiivina. Kuna meie mängulaua mõõtmed on `width` x `height`, saame esitada Q-tabeli numpy-massiivina kujuga `width` x `height` x `len(actions)`: (koodiplokk 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Pane tähele, et lähtestame Q-tabeli kõik väärtused sama arvuga, meie näites on selleks 0,25. See vastab „juhusliku kõnni“ poliitikale, sest kõik käigud on igas olekus sama head. Saame anda Q-tabeli edasi `plot` funktsioonile, et tabel mängulaual visualiseerida: `m.plot(Q)`.

![Peetri keskkond](../../../../translated_images/et/env_init.04e8f26d2d60089e.webp)

Iga ruudu keskel on „nool“, mis näitab eelistatud liikumissuunda. Kuna kõik suunad on võrdsed, kuvatakse punkt.

Nüüd peame käivitama simulatsiooni, uurima keskkonda ja õppima Q-tabeli väärtuste parema jaotuse, mis aitab meil leida tee õunani palju kiiremini.

## Q-õppe olemus: Bellmani võrrand

Kui hakkame liikuma, vastab igale tegevusele mingi tasu, st teoreetiliselt saame valida järgmise tegevuse suurima vahetu tasu põhjal. Enamikus olekutes ei vii käik aga õunani jõudmise eesmärgini, mistõttu ei saa me kohe otsustada, milline suund on parem.

> Pea meeles, et oluline pole vahetu tulemus, vaid lõpptulemus, mille saavutame simulatsiooni lõpus.

Selle viivitusega tasu arvestamiseks peame kasutama **[dünaamilise programmeerimise](https://en.wikipedia.org/wiki/Dynamic_programming)**, põhimõtteid, mis võimaldavad meil probleemile rekursiivselt läheneda.

Oletame, et oleme praegu olekus *s*, ja soovime liikuda järgmisse olekusse *s'*. Seda tehes saame vahetu tasu *r(s,a)*, mille määrab tasufunktsioon, ning lisaks tulevikus saadava tasu. Oletame, et meie Q-tabel kajastab õigesti iga tegevuse „atraktiivsust“. Siis valime olekus *s'* tegevuse *a* mis vastab väärtuse *Q(s',a')*. maksimumile. Seega määrab parima võimaliku tulevikus saadava tasu, mille saame olekus *s* väärtus `max`<sub>a'</sub>*Q(s',a')* (siin arvutatakse maksimum kõigi võimalike tegevuste seast *a'* olekus *s'*).

See annab **Bellmani valemi** Q-tabeli väärtuse arvutamiseks olekus *s*, tegevuse *a*:

<img src="../../../../translated_images/et/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Siin on γ nn **diskontotegur** mis määrab, mil määral tuleks eelistada praegust tasu tulevasele ja vastupidi.

## Õppimisalgoritm

Ülaltoodud võrrandi põhjal saame nüüd kirjutada õppimisalgoritmi pseudokoodi:

* Lähtesta Q-tabel Q, kasutades kõigi olekute ja tegevuste jaoks võrdseid arve
* Määra õppimiskiiruseks α ← 1
* Korda simulatsiooni mitu korda
   1. Alusta juhuslikust asukohast
   1. Korda
        1. Vali tegevus *a* olekus *s*
        2. Soorita tegevus, liikudes uude olekusse *s'*
        3. Kui mäng lõpeb või kogutud tasu on liiga väike, lõpeta simulatsioon  
        4. Arvuta tasu *r* uues olekus
        5. Uuenda Q-funktsiooni Bellmani võrrandi järgi: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Uuenda kogutud tasu ja vähenda α väärtust.

## Ära kasuta või uuri

Ülaltoodud algoritmis ei täpsustanud me, kuidas täpselt valida 2.1. sammus tegevus. Kui valime tegevuse juhuslikult, siis uurime keskkonda juhuslikult ning tõenäoliselt sureme sageli ja uurime ka piirkondi, kuhu me muidu ei läheks. Alternatiivne lähenemisviis oleks **uurida** keskkonda ning **kasutada ära** juba teadaolevaid Q-tabeli väärtusi ja valida seega parim tegevus (suurema Q-tabeli väärtusega) olekus *s*. See aga takistab meil teisi olekuid uurimast ja tõenäoliselt ei leia me optimaalset lahendust.

Seega on parim lähenemisviis leida tasakaal uurimise ja ärakasutamise vahel. Selleks saab olekus *s* tegevuse valida Q-tabeli väärtustega proportsionaalsete tõenäosuste alusel. Alguses, kui kõik Q-tabeli väärtused on võrdsed, vastab see juhuslikule valikule. Keskkonna kohta rohkem õppides valime aga tõenäolisemalt optimaalse marsruudi, lubades samal ajal agendil aeg-ajalt valida ka uurimata tee.

## Pythoni teostus

Nüüd oleme valmis õppimisalgoritmi teostama. Enne seda vajame ka funktsiooni, mis teisendab Q-tabeli suvalised arvud vastavate tegevuste tõenäosusvektoriks.

1. Loo funktsioon `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Lisame mõned `eps` algsele vektorile, et vältida jagamist nulliga algjuhul, kui kõik vektori komponendid on identsed.

Käivita õppimisalgoritm 5000 eksperimendiga ehk **epohhiga**: (koodiplokk 8)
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

Pärast selle algoritmi käivitamist peaks Q-tabel uuenema väärtustega, mis määravad eri tegevuste atraktiivsuse igal sammul. Saame proovida Q-tabelit visualiseerida, joonistades igas ruudus vektori, mis osutab soovitud liikumissuunas. Lihtsuse huvides joonistame nooleotsa asemel väikese ringi.

<img src="../../../../translated_images/et/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Poliitika kontrollimine

Kuna Q-tabel loetleb iga oleku iga tegevuse „atraktiivsuse“, on selle abil üsna lihtne määratleda meie maailmas tõhusat navigeerimist. Kõige lihtsamal juhul saame valida tegevuse, millele vastab Q-tabeli suurim väärtus: (koodiplokk 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Kui käivitate ülaltoodud koodi mitu korda, võite märgata, et mõnikord see „jääb kinni“ ning peate selle katkestamiseks märkmikus vajutama nuppu STOP. See juhtub, sest võib ette tulla olukordi, kus kaks olekut „viitavad“ optimaalse Q-väärtuse mõttes teineteisele; sel juhul jääb agent nende olekute vahel lõputult liikuma.

## 🚀Väljakutse

> **Ülesanne 1:** Muuda `walk` funktsiooni, et piirata teekonna maksimaalset pikkust kindla arvu sammudega (näiteks 100), ning jälgi, kuidas ülalolev kood aeg-ajalt selle väärtuse tagastab.

> **Ülesanne 2:** Muuda `walk` funktsiooni nii, et see ei läheks tagasi kohtadesse, kus see on juba varem käinud. See takistab `walk` lõputult tsüklisse jäämast, kuid agent võib siiski sattuda kohta, kust tal pole võimalik põgeneda.

## Navigeerimine

Parem navigeerimisstrateegia oleks see, mida kasutasime treeningu ajal ning mis ühendab ekspluateerimise ja uurimise. Selle strateegia puhul valime iga tegevuse kindla tõenäosusega, mis on võrdeline Q-tabeli väärtustega. Selle tulemusel võib agent endiselt naasta varem uuritud asukohta, kuid nagu allolevast koodist näha, on keskmine teekond soovitud sihtkohani väga lühike (pea meeles, et `print_statistics` käivitab simulatsiooni 100 korda): (koodiplokk 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Pärast selle koodi käivitamist peaks keskmine teekonna pikkus olema varasemast palju väiksem, vahemikus 3–6.

## Õppimisprotsessi uurimine

Nagu mainisime, on õppimisprotsess tasakaalu leidmine uurimise ja probleemiruumi struktuuri kohta omandatud teadmiste rakendamise vahel. Oleme näinud, et õppimise tulemusena on paranenud (agendi võime leida eesmärgini lühike tee) , kuid huvitav on jälgida ka seda, kuidas keskmine teekonna pikkus õppimise käigus muutub:

<img src="../../../../translated_images/et/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Õppimise võib kokku võtta nii:

- **Keskmine teekonna pikkus suureneb**. Siin näeme, et alguses keskmine teekonna pikkus suureneb. Tõenäoliselt on põhjuseks see, et kui me keskkonnast veel midagi ei tea, satume tõenäoliselt halbadesse olekutesse, näiteks vette või hundi juurde. Mida rohkem õpime ja neid teadmisi kasutama hakkame, seda kauem saame keskkonda uurida, kuid me ei tea ikka veel kuigi hästi, kust õunu leida.

- **Teekonna pikkus väheneb, kui õpime rohkem**. Kui oleme piisavalt õppinud, suudab agent eesmärgini jõuda hõlpsamini ja teekond hakkab lühenema. Oleme aga endiselt valmis uurima, mistõttu kaldume sageli parimast teekonnast kõrvale ja katsetame uusi võimalusi, nii et teekond kujuneb optimaalsest pikemaks.

- **Pikkus suureneb järsult**. Sellel graafikul näeme ka, et ühel hetkel suurenes teekonna pikkus järsult. See näitab protsessi stohhastilist olemust ning seda, et võime mingil hetkel Q-tabeli koefitsiente „ära rikkuda“, kirjutades need uute väärtustega üle. Ideaaljuhul tuleks seda minimeerida, vähendades õppimiskiirust (näiteks treeningu lõpu poole muudame Q-tabeli väärtusi vaid vähesel määral).

Üldiselt on oluline meeles pidada, et õppimisprotsessi edukus ja kvaliteet sõltuvad märkimisväärselt sellistest parameetritest nagu õppimiskiirus, õppimiskiiruse vähenemine ja diskontotegur. Neid nimetatakse sageli **hüperparameetriteks**, et eristada neid **parameetritest**, mida optimeerime treeningu käigus (näiteks Q-tabeli koefitsiente). Parimate hüperparameetrite väärtuste leidmise protsessi nimetatakse **hüperparameetrite optimeerimiseks**, ning see väärib eraldi käsitlemist.

## [Loengu lõpu viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Ülesanne 
[Realistlikum maailm](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->