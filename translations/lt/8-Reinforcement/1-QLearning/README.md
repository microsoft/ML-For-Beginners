# Įvadas į pastiprinamąjį mokymąsi ir Q mokymąsi

![Pastiprinamojo mokymosi mašininiame mokyme santrauka užrašų forma](../../../../translated_images/lt/ml-reinforcement.94024374d63348db.webp)
> Užrašus sukūrė [Tomomi Imura](https://www.twitter.com/girlie_mac)

Pastiprinamasis mokymasis apima tris svarbias sąvokas: agentą, tam tikras būsenas ir kiekvienai būsenai galimų veiksmų rinkinį. Atlikęs veiksmą nurodytoje būsenoje, agentas gauna atlygį. Vėl įsivaizduokime kompiuterinį žaidimą „Super Mario“. Tu esi Mario, žaidimo lygyje stovi šalia uolos krašto. Virš tavęs yra moneta. Tai, kad esi Mario, žaidimo lygyje, konkrečioje vietoje... yra tavo būsena. Žengus vieną žingsnį į dešinę (veiksmas) nustumtų tave nuo krašto, todėl gautum mažą skaitinį įvertį. Tačiau paspaudęs šuolio mygtuką pelnytum tašką ir liktum gyvas. Tai teigiamas rezultatas, už kurį turėtum gauti teigiamą skaitinį įvertį.

Naudodamasis pastiprinamuoju mokymusi ir simuliatoriumi (žaidimo), gali išmokti žaisti taip, kad atlygis būtų kuo didesnis, t. y. išlikti gyvas ir surinkti kuo daugiau taškų.

[![Įvadas į pastiprinamąjį mokymąsi](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Spustelėkite aukščiau esantį paveikslėlį, kad išgirstumėte Dmitrijų pasakojant apie pastiprinamąjį mokymąsi

## [Pasirengimo pamokai testas](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Būtinosios žinios ir sąranka

Šioje pamokoje išbandysime šiek tiek Python kodo. Turėtumėte galėti paleisti šios pamokos Jupyter Notebook kodą savo kompiuteryje arba debesijoje.

Galite atsidaryti [pamokos užrašinę](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) ir atlikti pamokos veiksmus, kad viską sukurtumėte.

> **Pastaba:** Jei šį kodą atidarote debesijoje, taip pat turite atsisiųsti [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) failą, kuris naudojamas užrašinės kode. Įdėkite jį į tą patį aplanką kaip ir užrašinę. Įsitikinkite, kad `numpy`, `matplotlib`, o taip pat `opencv-python` yra įdiegti (`pip install numpy matplotlib opencv-python`), nes `rlboard.py` naudoja OpenCV (`cv2`) žaidimo lentai atvaizduoti.

## Įvadas

Šioje pamokoje tyrinėsime pasaulį, kuriame gyvena **[Petras ir vilkas](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, sukurtą pagal rusų kompozitoriaus muzikinę pasaką, [Sergejaus Prokofjevo](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Naudosime **pastiprinamąjį mokymąsi** kad Petras galėtų tyrinėti aplinką, rinkti skanius obuolius ir išvengti susitikimo su vilku.

**Pastiprinamasis mokymasis** (PM) yra mokymosi metodas, leidžiantis išmokti optimalios **agento** tam tikroje **aplinkoje** elgsenos, atliekant daugybę bandymų. Šioje aplinkoje agentas turėtų turėti tam tikrą **tikslą**, apibrėžiamą **atlygio funkcija**.

## Aplinka

Paprastumo dėlei tarkime, kad Petro pasaulis yra kvadratinė lenta, kurios dydis `width` × `height`, kaip parodyta čia:

![Petro aplinka](../../../../translated_images/lt/environment.40ba3cb66256c93f.webp)

Kiekvienas šios lentos langelis gali būti:

* **žemė**, kuria gali vaikščioti Petras ir kiti veikėjai.
* **vanduo**, kuriuo, savaime suprantama, vaikščioti negalima.
* medis **medis** arba **žolė**, vieta, kurioje galima pailsėti.
* obuolys **obuolys**, žymintis tai, ką Petras mielai rastų, kad galėtų pasimaitinti.
* vilkas **vilkas**, kuris pavojingas, todėl jo reikėtų vengti.

Yra atskiras Python modulis [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), kuriame pateiktas kodas darbui su šia aplinka. Kadangi šis kodas nėra svarbus mūsų sąvokoms suprasti, importuosime modulį ir naudosime jį pavyzdinei lentai sukurti (1 kodo blokas):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Šis kodas turėtų pateikti aplinkos paveikslėlį, panašų į aukščiau parodytą.

## Veiksmai ir politika

Mūsų pavyzdyje Petro tikslas būtų rasti obuolį ir išvengti vilko bei kitų kliūčių. Tam jis gali tiesiog vaikščioti, kol ras obuolį.

Taigi kiekvienoje pozicijoje jis gali pasirinkti vieną iš šių veiksmų: aukštyn, žemyn, kairėn arba dešinėn.

Apibrėšime šiuos veiksmus kaip žodyną ir susiesime juos su atitinkamų koordinačių pokyčių poromis. Pavyzdžiui, judėjimas dešinėn (`R`) atitiktų porą `(1,0)`. (2 kodo blokas):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Apibendrinant, šio scenarijaus strategija ir tikslas yra tokie:

- **Strategija**, mūsų agento (Petro) apibrėžiama vadinamąja **politika**. Politika yra funkcija, kuri grąžina veiksmą bet kuriai duotai būsenai. Mūsų atveju problemos būseną nusako lenta, įskaitant dabartinę žaidėjo poziciją.

- **Tikslas**, pastiprinamojo mokymosi yra galiausiai išmokti gerą politiką, kuri padėtų veiksmingai išspręsti problemą. Tačiau pradžiai panagrinėkime paprasčiausią politiką, vadinamą **atsitiktiniu ėjimu**.

## Atsitiktinis ėjimas

Pirmiausia išspręskime problemą įgyvendindami atsitiktinio ėjimo strategiją. Taikydami atsitiktinį ėjimą, atsitiktinai pasirinksime kitą veiksmą iš leidžiamų veiksmų, kol pasieksime obuolį (3 kodo blokas).

1. Įgyvendinkite atsitiktinį ėjimą naudodami toliau pateiktą kodą:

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

    Iškvietus `walk` turėtų būti grąžintas atitinkamo kelio ilgis, kuris kiekvieną kartą gali skirtis. 

1. Atlikite ėjimo eksperimentą kelis kartus (pavyzdžiui, 100)ir pateikite gautą statistiką (4 kodo blokas):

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

    Atkreipkite dėmesį, kad vidutinis kelio ilgis yra maždaug 30–40 žingsnių. Tai gana daug, turint omenyje, kad vidutinis atstumas iki artimiausio obuolio yra maždaug 5–6 žingsniai.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Atlygio funkcija

Kad mūsų politika būtų išmanesnė, turime suprasti, kurie ėjimai yra „geresni“ už kitus. Tam reikia apibrėžti tikslą.

Tikslą galima apibrėžti naudojant **atlygio funkciją**, kuri kiekvienai būsenai grąžins tam tikrą įvertį. Kuo didesnis skaičius, tuo geresnis atlygis. (5 kodo blokas)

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

Įdomu tai, kad daugeliu atvejų atlygio funkcijos *didelį atlygį skiria tik žaidimo pabaigoje*. Tai reiškia, kad mūsų algoritmas turėtų kažkaip įsiminti „gerus“ žingsnius, kurie žaidimo pabaigoje atneša teigiamą atlygį, ir padidinti jų svarbą. Taip pat reikėtų vengti visų ėjimų, kurie lemia blogus rezultatus.

## Q mokymasis

Čia aptariamas algoritmas vadinamas **Q-Learning**. Šiame algoritme politika apibrėžiama funkcija (arba duomenų struktūra) vadinama **Q lentele**. Ji užrašo kiekvieno veiksmo konkrečioje būsenoje „gerumą“.

Ji vadinama Q lentele, nes ją dažnai patogu pateikti kaip lentelę arba daugiamačius masyvą. Kadangi mūsų lentos matmenys yra `width` × `height`, Q lentelę galime pateikti kaip numpy masyvą, kurio forma yra `width` × `height` × `len(actions)`: (6 kodo blokas)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Atkreipkite dėmesį, kad visas Q lentelės reikšmes inicializuojame ta pačia verte – šiuo atveju 0,25. Tai atitinka „atsitiktinio ėjimo“ politiką, nes visi ėjimai kiekvienoje būsenoje yra vienodai geri. Q lentelę galime perduoti funkcijai `plot` kad vizualizuotume lentelę lentoje: `m.plot(Q)`.

![Petro aplinka](../../../../translated_images/lt/env_init.04e8f26d2d60089e.webp)

Kiekvieno langelio centre yra „rodyklė“, rodanti pageidaujamą judėjimo kryptį. Kadangi visos kryptys vienodai geros, rodomas taškas.

Dabar turime paleisti simuliaciją, tyrinėti aplinką ir išmokti geresnį Q lentelės reikšmių pasiskirstymą, kuris leis daug greičiau rasti kelią iki obuolio.

## Q mokymosi esmė: Bellmano lygtis

Pradėjus judėti, kiekvienas veiksmas turės atitinkamą atlygį, t. y. teoriškai kitą veiksmą galėtume pasirinkti pagal didžiausią tiesioginį atlygį. Tačiau daugumoje būsenų ėjimu nepasieksime tikslo – obuolio, todėl negalime iš karto nuspręsti, kuri kryptis geresnė.

> Atminkite, kad svarbus ne tiesioginis rezultatas, o galutinis rezultatas, kurį gausime simuliacijos pabaigoje.

Kad atsižvelgtume į uždelstą atlygį, turime taikyti **[dinaminio programavimo](https://en.wikipedia.org/wiki/Dynamic_programming)**, principus, leidžiančius problemą nagrinėti rekursyviai.

Tarkime, kad dabar esame būsenoje *s*, ir norime pereiti į kitą būseną *s'*. Taip elgdamiesi gausime tiesioginį atlygį *r(s,a)*, apibrėžtą atlygio funkcija, ir tam tikrą būsimą atlygį. Tarkime, kad mūsų Q lentelė teisingai atspindi kiekvieno veiksmo „patrauklumą“. Tuomet būsenoje *s'* pasirinksime veiksmą *a* kuris atitinka didžiausią reikšmę *Q(s',a')*. Taigi geriausias galimas būsimas atlygis, kurį galėtume gauti būsenoje *s* bus apibrėžtas kaip `max`<sub>a'</sub>*Q(s',a')* (čia maksimumas apskaičiuojamas pagal visus galimus veiksmus *a'* būsenoje *s'*).

Taip gauname **Bellmano formulę** Q lentelės reikšmei būsenoje apskaičiuoti *s*, esant veiksmui *a*:

<img src="../../../../translated_images/lt/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Čia γ yra vadinamasis **diskonto koeficientas** kuris nurodo, kiek reikėtų teikti pirmenybę dabartiniam atlygiui, o ne būsimam, ir atvirkščiai.

## Mokymosi algoritmas

Remdamiesi aukščiau pateikta lygtimi, dabar galime užrašyti mokymosi algoritmo pseudokodą:

* Inicializuokite Q lentelę Q vienodais skaičiais visoms būsenoms ir veiksmams
* Nustatykite mokymosi greitį α ← 1
* Daug kartų pakartokite simuliaciją
   1. Pradėkite atsitiktinėje pozicijoje
   1. Kartokite
        1. Pasirinkite veiksmą *a* būsenoje *s*
        2. Atlikite veiksmą pereidami į naują būseną *s'*
        3. Jei pasiekiama žaidimo pabaigos sąlyga arba bendras atlygis per mažas, nutraukite simuliaciją  
        4. Apskaičiuokite atlygį *r* naujoje būsenoje
        5. Atnaujinkite Q funkciją pagal Bellmano lygtį: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Atnaujinkite bendrą atlygį ir sumažinkite α.

## Išnaudojimas ir tyrinėjimas

Aukščiau pateiktame algoritme nenurodėme, kaip tiksliai pasirinkti veiksmą 2.1 žingsnyje. Jei veiksmą pasirinksime atsitiktinai, atsitiktinai **tyrinėsime** aplinką ir tikriausiai dažnai žūsime, taip pat tyrinėsime vietas, į kurias įprastai neitume. Kitas būdas būtų **išnaudoti** jau žinomas Q lentelės reikšmes ir todėl pasirinkti geriausią veiksmą (kurio Q lentelės reikšmė didesnė) būsenoje *s*. Tačiau taip negalėtume tyrinėti kitų būsenų ir tikriausiai nerastume optimalaus sprendimo.

Todėl geriausia būtų rasti pusiausvyrą tarp tyrinėjimo ir išnaudojimo. Tai galima padaryti pasirenkant veiksmą būsenoje *s* tikimybėmis, proporcingomis Q lentelės reikšmėms. Pradžioje, kai visos Q lentelės reikšmės vienodos, veiksmas būtų pasirenkamas atsitiktinai. Tačiau kuo daugiau sužinome apie aplinką, tuo dažniau pasirinktume optimalų kelią, kartu kartais leisdami agentui rinktis dar neišbandytą kelią.

## Įgyvendinimas naudojant Python

Dabar jau galime įgyvendinti mokymosi algoritmą. Prieš tai turime sukurti funkciją, kuri savavališkus Q lentelės skaičius pavers atitinkamų veiksmų tikimybių vektoriumi.

1. Sukurkite funkciją `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Pridedame kelias `eps` prie pradinio vektoriaus, kad išvengtume dalybos iš nulio pradiniu atveju, kai visi vektoriaus komponentai vienodi.

Paleiskite mokymosi algoritmą per 5000 eksperimentų, dar vadinamų **epochomis**: (8 kodo blokas)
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

Paleidus šį algoritmą, Q lentelė turėtų būti atnaujinta reikšmėmis, nusakančiomis skirtingų veiksmų patrauklumą kiekviename žingsnyje. Galime pabandyti vizualizuoti Q lentelę, kiekviename langelyje nubraižydami vektorių, rodantį pageidaujamą judėjimo kryptį. Paprastumo dėlei vietoj rodyklės smaigalio piešiame mažą apskritimą.

<img src="../../../../translated_images/lt/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Politikos tikrinimas

Kadangi Q-Table lentelėje pateikiamas kiekvieno veiksmo „patrauklumas“ kiekvienoje būsenoje, ją galima gana lengvai panaudoti efektyviai navigacijai mūsų pasaulyje apibrėžti. Paprasčiausiu atveju galime pasirinkti veiksmą, atitinkantį didžiausią Q-Table reikšmę: (9 kodų blokas)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Jei kelis kartus išbandysite pirmiau pateiktą kodą, galite pastebėti, kad kartais jis „pakimba“ ir norint jį nutraukti reikia bloknote paspausti mygtuką STOP. Taip nutinka todėl, kad gali susidaryti situacijų, kai dvi būsenos pagal optimalią Q-Value viena į kitą „nurodo“, todėl agentas neribotą laiką juda tarp tų būsenų.

## 🚀Iššūkis

> **1 užduotis:** Pakeiskite `walk` funkciją, kad ji apribotų maksimalų kelio ilgį iki tam tikro žingsnių skaičiaus (tarkime, 100)ir stebėkite, kaip pirmiau pateiktas kodas kartais grąžina šią reikšmę.

> **2 užduotis:** Pakeiskite `walk` funkciją taip, kad ji negrįžtų į vietas, kuriose jau buvo. Taip neleisite `walk` įstrigti cikle, tačiau agentas vis tiek gali atsidurti vietoje, iš kurios negali ištrūkti.

## Navigacija

Geresnė navigavimo strategija būtų ta, kurią naudojome mokymo metu ir kuri derina išnaudojimą su tyrinėjimu. Taikydami šią strategiją, kiekvieną veiksmą pasirinksime su tam tikra tikimybe, proporcinga Q-Table reikšmėms. Dėl šios strategijos agentas vis dar gali grįžti į jau aplankytą vietą, tačiau, kaip matyti iš toliau pateikto kodo, vidutinis kelias iki norimos vietos būna labai trumpas (atsiminkite, kad `print_statistics` modeliavimą paleidžia 100 kartų): (10 kodų blokas)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Paleidę šį kodą turėtumėte gauti gerokai mažesnį vidutinį kelio ilgį nei anksčiau – nuo 3 iki 6.

## Mokymosi proceso nagrinėjimas

Kaip jau minėjome, mokymosi procese svarbu išlaikyti pusiausvyrą tarp tyrinėjimo ir įgytų žinių apie problemos erdvės struktūrą panaudojimo. Matėme, kad mokymosi rezultatai (gebėjimas padėti agentui rasti trumpą kelią iki tikslo) pagerėjo, tačiau taip pat įdomu stebėti, kaip mokymosi metu kinta vidutinis kelio ilgis:

<img src="../../../../translated_images/lt/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Mokymosi rezultatus galima apibendrinti taip:

- **Vidutinis kelio ilgis didėja**. Matome, kad iš pradžių vidutinis kelio ilgis didėja. Tikriausiai taip yra todėl, kad nieko nežinodami apie aplinką galime įstrigti nepalankiose būsenose – vandenyje arba prie vilko. Sužinoję daugiau ir pradėję naudotis šiomis žiniomis, galime ilgiau tyrinėti aplinką, tačiau vis dar nelabai žinome, kur yra obuoliai.

- **Mokantis kelio ilgis mažėja**. Kai išmokstame pakankamai, agentui tampa lengviau pasiekti tikslą, todėl kelio ilgis ima mažėti. Tačiau mes vis dar esame atviri tyrinėjimui, tad dažnai nukrypstame nuo geriausio kelio ir išbandome naujas galimybes, todėl kelias būna ilgesnis už optimalų.

- **Ilgis staiga padidėja**. Šioje diagramoje taip pat matome, kad tam tikru momentu ilgis staiga padidėjo. Tai rodo stochastinį proceso pobūdį ir tai, kad tam tikru metu galime „sugadinti“ Q-Table koeficientus, perrašydami juos naujomis reikšmėmis. Idealiu atveju to reikėtų išvengti mažinant mokymosi greitį (pavyzdžiui, mokymo pabaigoje Q-Table reikšmes keičiame tik nedidele reikšme).

Apskritai svarbu atsiminti, kad mokymosi proceso sėkmė ir kokybė labai priklauso nuo tokių parametrų kaip mokymosi greitis, mokymosi greičio mažėjimas ir diskonto koeficientas. Jie dažnai vadinami **hiperparametrais**, siekiant atskirti juos nuo **parametrų**, kuriuos optimizuojame mokymo metu (pavyzdžiui, Q-Table koeficientų). Geriausių hiperparametrų reikšmių paieškos procesas vadinamas **hiperparametrų optimizavimu**, ir yra atskira tema.

## [Paskaitos testas](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Užduotis 
[Realistiškesnis pasaulis](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->