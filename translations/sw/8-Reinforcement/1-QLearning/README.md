# Utangulizi wa Ujifunzaji kwa Uimarishaji na Q-Learning

![Muhtasari wa uimarishaji katika ujifunzaji wa mashine kwenye mchoro wa maandishi](../../../../translated_images/sw/ml-reinforcement.94024374d63348db.webp)
> Mchoro wa maandishi umechorwa na [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ujifunzaji kwa uimarishaji unahusisha dhana tatu muhimu: wakala, hali fulani na seti ya vitendo kwa kila hali. Kwa kutekeleza kitendo katika hali maalum, wakala hupewa tuzo. Hebu fikiria tena mchezo wa kompyuta wa Super Mario. Wewe ni Mario, uko kwenye ngazi ya mchezo, umesimama karibu na ukingo wa jabali. Juu yako kuna sarafu. Wewe kuwa Mario, katika ngazi ya mchezo, kwenye nafasi maalum ... hiyo ndiyo hali yako. Kusonga hatua moja kwenda kulia (ni kitendo) kitakachokupeleka ukingoni, na hilo litakupa alama ndogo ya nambari. Hata hivyo, kubonyeza kitufe cha kuruka kutakuwezesha kupata pointi na kubaki hai. Huo ni matokeo chanya na unapaswa kupata alama chanya ya nambari.

Kwa kutumia ujifunzaji kwa uimarishaji na kiigaji (mchezo), unaweza kujifunza jinsi ya kucheza mchezo ili kuongeza tuzo, yaani kubaki hai na kupata pointi nyingi iwezekanavyo.

[![Utangulizi wa Ujifunzaji kwa Uimarishaji](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Bofya picha iliyo juu ili kumsikiliza Dmitry akijadili Ujifunzaji kwa Uimarishaji

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Mahitaji ya Awali na Usanidi

Katika somo hili, tutajaribu kutumia msimbo fulani wa Python. Unapaswa kuweza kuendesha msimbo wa Jupyter Notebook kutoka kwenye somo hili, kwenye kompyuta yako au mahali fulani kwenye wingu.

Unaweza kufungua [notibuku ya somo](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) na kufuata hatua za somo hili ili kujenga.

> **Kumbuka:** Ikiwa unafungua msimbo huu kutoka kwenye wingu, unahitaji pia kupata [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) faili, inayotumiwa kwenye msimbo wa notibuku. Iongeze kwenye saraka sawa na notibuku. Hakikisha kwamba `numpy`, `matplotlib`, na `opencv-python` vimesakinishwa (`pip install numpy matplotlib opencv-python`), kwani `rlboard.py` hutumia OpenCV (`cv2`) kuonyesha ubao.

## Utangulizi

Katika somo hili, tutachunguza ulimwengu wa **[Peter na Mbwa Mwitu](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, uliochochewa na hadithi ya muziki ya watoto ya mtunzi wa Kirusi, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Tutatumia **Ujifunzaji kwa Uimarishaji** kumruhusu Peter kuchunguza mazingira yake, kukusanya tufaha tamu na kuepuka kukutana na mbwa mwitu.

**Ujifunzaji kwa Uimarishaji** (UJ) ni mbinu ya ujifunzaji inayotuwezesha kujifunza tabia bora zaidi ya **wakala** katika **mazingira** fulani kwa kufanya majaribio mengi. Wakala katika mazingira haya anapaswa kuwa na **lengo**, linalofafanuliwa na **kazi ya tuzo**.

## Mazingira

Kwa urahisi, tuchukulie ulimwengu wa Peter kuwa ubao wa mraba wenye ukubwa wa `width` kwa `height`, kama huu:

![Mazingira ya Peter](../../../../translated_images/sw/environment.40ba3cb66256c93f.webp)

Kila kisanduku kwenye ubao huu kinaweza kuwa:

* **ardhi**, ambayo Peter na viumbe wengine wanaweza kutembea juu yake.
* **maji**, ambayo bila shaka huwezi kutembea juu yake.
* mti **mti** au **nyasi**, mahali ambapo unaweza kupumzika.
* tufaha **tufaha**, ambalo linawakilisha kitu ambacho Peter angefurahi kukipata ili kujilisha.
* mbwa **mwitu**, ambaye ni hatari na anapaswa kuepukwa.

Kuna moduli tofauti ya Python, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), iliyo na msimbo wa kufanya kazi na mazingira haya. Kwa kuwa msimbo huu si muhimu kwa kuelewa dhana zetu, tutaiingiza moduli hiyo na kuitumia kuunda ubao wa mfano (kipande cha msimbo 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Msimbo huu unapaswa kuchapisha picha ya mazingira inayofanana na iliyo hapo juu.

## Vitendo na mkakati

Katika mfano wetu, lengo la Peter litakuwa kupata tufaha huku akiepuka mbwa mwitu na vizuizi vingine. Ili kufanya hivyo, anaweza kutembea huku na huku hadi apate tufaha.

Kwa hiyo, katika kila nafasi, anaweza kuchagua mojawapo ya vitendo vifuatavyo: juu, chini, kushoto na kulia.

Tutafafanua vitendo hivyo kama kamusi, na kuvihusisha na jozi za mabadiliko yanayolingana ya kuratibu. Kwa mfano, kusogea kulia (`R`) kutalingana na jozi `(1,0)`. (kipande cha msimbo 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Kwa muhtasari, mkakati na lengo la hali hii ni kama ifuatavyo:

- **Mkakati**, wa wakala wetu (Peter) unafafanuliwa na kile kinachoitwa **sera**. Sera ni chaguo za kukokotoa linalorejesha kitendo katika hali yoyote ile. Katika mfano wetu, hali ya tatizo inawakilishwa na ubao, ukiwemo nafasi ya sasa ya mchezaji.

- **Lengo**, la ujifunzaji kwa uimarishaji ni hatimaye kujifunza sera nzuri itakayotuwezesha kutatua tatizo kwa ufanisi. Hata hivyo, kama msingi wa kulinganisha, tuchunguze sera rahisi zaidi inayoitwa **mwendo wa nasibu**.

## Mwendo wa nasibu

Kwanza tutatue tatizo letu kwa kutekeleza mkakati wa mwendo wa nasibu. Kwa mwendo wa nasibu, tutachagua kitendo kinachofuata bila mpangilio kutoka kwenye vitendo vinavyoruhusiwa hadi tufike kwenye tufaha (kipande cha msimbo 3).

1. Tekeleza mwendo wa nasibu kwa kutumia msimbo ulio hapa chini:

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

    Wito wa `walk` unapaswa kurejesha urefu wa njia inayolingana, ambao unaweza kutofautiana kutoka jaribio moja hadi jingine. 

1. Endesha jaribio la matembezi mara kadhaa (kwa mfano, mara 100), na uchapishe takwimu zilizopatikana (kipande cha msimbo 4):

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

    Kumbuka kwamba urefu wa wastani wa njia ni takriban hatua 30–40, ambao ni mwingi kiasi, ikizingatiwa kuwa umbali wa wastani hadi tufaha lililo karibu zaidi ni takriban hatua 5–6.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Kazi ya tuzo

Ili kufanya sera yetu iwe na akili zaidi, tunahitaji kuelewa ni hatua zipi zilizo "bora" kuliko nyingine. Ili kufanya hivyo, tunahitaji kufafanua lengo letu.

Lengo linaweza kufafanuliwa kwa kutumia **kazi ya tuzo**, itakayorejesha thamani fulani ya alama kwa kila hali. Kadiri nambari inavyokuwa kubwa, ndivyo kazi ya tuzo inavyokuwa bora zaidi. (kipande cha msimbo 5)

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

Jambo la kuvutia kuhusu kazi za tuzo ni kwamba katika hali nyingi, *tunapewa tuzo kubwa mwishoni mwa mchezo*. Hii inamaanisha kwamba algoriti yetu inapaswa kwa namna fulani kukumbuka hatua "nzuri" zinazoongoza kwenye tuzo chanya mwishoni, na kuongeza umuhimu wake. Vivyo hivyo, hatua zote zinazoongoza kwenye matokeo mabaya zinapaswa kukatishwa tamaa.

## Q-Learning

Algoriti tutakayojadili hapa inaitwa **Q-Learning**. Katika algoriti hii, sera hufafanuliwa na chaguo za kukokotoa (au muundo wa data) unaoitwa **Q-Table**. Hurekodi "ubora" wa kila kitendo katika hali fulani.

Inaitwa Q-Table kwa sababu mara nyingi ni rahisi kuiwakilisha kama jedwali au safu ya vipimo vingi. Kwa kuwa ubao wetu una vipimo vya `width` kwa `height`, tunaweza kuwakilisha Q-Table kwa kutumia safu ya numpy yenye umbo `width` kwa `height` kwa `len(actions)`: (kipande cha msimbo 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Ona kwamba tunaanzisha thamani zote za Q-Table kwa thamani sawa, ambayo katika mfano wetu ni 0.25. Hii inalingana na sera ya "mwendo wa nasibu", kwa sababu hatua zote katika kila hali zina ubora sawa. Tunaweza kupitisha Q-Table kwenye `plot` chaguo za kukokotoa ili kuibua jedwali kwenye ubao: `m.plot(Q)`.

![Mazingira ya Peter](../../../../translated_images/sw/env_init.04e8f26d2d60089e.webp)

Katikati ya kila kisanduku kuna "mshale" unaoonyesha mwelekeo unaopendelewa wa kusogea. Kwa kuwa mielekeo yote ina thamani sawa, nukta huonyeshwa.

Sasa tunahitaji kuendesha uigaji, kuchunguza mazingira yetu na kujifunza usambazaji bora zaidi wa thamani za Q-Table, ambao utatuwezesha kupata njia ya kufika kwenye tufaha kwa haraka zaidi.

## Kiini cha Q-Learning: Mlinganyo wa Bellman

Tunapoanza kusogea, kila kitendo kitakuwa na tuzo inayolingana, yaani kinadharia tunaweza kuchagua kitendo kinachofuata kulingana na tuzo ya papo hapo iliyo kubwa zaidi. Hata hivyo, katika hali nyingi, hatua haitafikia lengo letu la kupata tufaha, kwa hiyo hatuwezi kuamua mara moja ni mwelekeo upi ulio bora zaidi.

> Kumbuka kwamba si matokeo ya papo hapo yaliyo muhimu, bali matokeo ya mwisho tutakayopata mwishoni mwa uigaji.

Ili kuzingatia tuzo hii inayochelewa, tunahitaji kutumia kanuni za **[programu inayobadilika](https://en.wikipedia.org/wiki/Dynamic_programming)**, zinazotuwezesha kufikiri kuhusu tatizo letu kwa njia ya kujirudia.

Tuseme sasa tuko katika hali *s*, na tunataka kusogea hadi hali inayofuata *s'*. Kwa kufanya hivyo, tutapokea tuzo ya papo hapo *r(s,a)*, inayofafanuliwa na kazi ya tuzo, pamoja na tuzo fulani ya baadaye. Tukidhani kwamba Q-Table yetu inaonyesha kwa usahihi "mvuto" wa kila kitendo, basi katika hali *s'* tutachagua kitendo *a* kinacholingana na thamani ya juu zaidi ya *Q(s',a')*. Kwa hiyo, tuzo bora zaidi ya baadaye tunayoweza kupata katika hali *s* itafafanuliwa kama `max`<sub>a'</sub>*Q(s',a')* (thamani ya juu zaidi hapa huhesabiwa kwa vitendo vyote vinavyowezekana *a'* katika hali *s'*).

Hii inatoa **fomula ya Bellman** ya kukokotoa thamani ya Q-Table katika hali *s*, kwa kitendo kilichotolewa *a*:

<img src="../../../../translated_images/sw/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Hapa γ ni kile kinachoitwa **kipengele cha punguzo** kinachoamua ni kwa kiwango gani unapaswa kupendelea tuzo ya sasa kuliko tuzo ya baadaye na kinyume chake.

## Algoriti ya Ujifunzaji

Kwa kuzingatia mlinganyo ulio hapo juu, sasa tunaweza kuandika msimbo bandia wa algoriti yetu ya ujifunzaji:

* Anzisha Q-Table Q kwa nambari zinazofanana kwa hali na vitendo vyote
* Weka kiwango cha ujifunzaji α ← 1
* Rudia uigaji mara nyingi
   1. Anza katika nafasi ya nasibu
   1. Rudia
        1. Chagua kitendo *a* katika hali *s*
        2. Tekeleza kitendo kwa kusogea hadi hali mpya *s'*
        3. Tukikumbana na hali ya mwisho wa mchezo, au tuzo ya jumla ikiwa ndogo mno, toka kwenye uigaji  
        4. Kokotoa tuzo *r* katika hali mpya
        5. Sasisha Q-Function kulingana na mlinganyo wa Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Sasisha tuzo ya jumla na upunguze α.

## Tumia kilichojulikana au chunguza

Katika algoriti iliyo hapo juu, hatukubainisha hasa jinsi tunavyopaswa kuchagua kitendo katika hatua ya 2.1. Tukichagua kitendo bila mpangilio, tutakuwa tunachunguza **mazingira** kwa nasibu, na kuna uwezekano mkubwa pia wa kufa mara nyingi na kuchunguza maeneo ambayo kwa kawaida tusingeenda. Njia mbadala ni **kutumia** thamani za Q-Table tunazozijua tayari, na hivyo kuchagua kitendo bora zaidi (chenye thamani ya juu zaidi katika Q-Table) katika hali *s*. Hata hivyo, hili litatuzuia kuchunguza hali nyingine, na kuna uwezekano tusipate suluhisho bora zaidi.

Kwa hiyo, njia bora zaidi ni kuweka uwiano kati ya kuchunguza na kutumia yale tuliyojifunza. Hili linaweza kufanywa kwa kuchagua kitendo katika hali *s* kwa uwezekano unaolingana na thamani zilizo kwenye Q-Table. Mwanzoni, thamani zote za Q-Table zikiwa sawa, chaguo litakuwa la nasibu; lakini tunapojifunza zaidi kuhusu mazingira yetu, tutakuwa na uwezekano mkubwa zaidi wa kufuata njia bora huku tukimruhusu wakala kuchagua njia ambayo haijachunguzwa mara kwa mara.

## Utekelezaji wa Python

Sasa tuko tayari kutekeleza algoriti ya ujifunzaji. Kabla ya kufanya hivyo, tunahitaji pia chaguo fulani la kukokotoa litakalobadilisha nambari za kiholela katika Q-Table kuwa vekta ya uwezekano wa vitendo vinavyolingana.

1. Unda chaguo la kukokotoa `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Tunaongeza thamani chache za `eps` kwenye vekta asilia ili kuepuka kugawanya kwa 0 katika hali ya mwanzo, wakati vijenzi vyote vya vekta vinafanana.

Endesha algoriti ya ujifunzaji kupitia majaribio 5000, yanayoitwa pia **epochs**: (kipande cha msimbo 8)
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

Baada ya kutekeleza algoriti hii, Q-Table inapaswa kusasishwa kwa thamani zinazoonyesha mvuto wa vitendo tofauti katika kila hatua. Tunaweza kujaribu kuibua Q-Table kwa kuchora vekta katika kila kisanduku inayoelekeza upande unaotakiwa wa kusogea. Kwa urahisi, tunachora duara dogo badala ya ncha ya mshale.

<img src="../../../../translated_images/sw/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Kukagua sera

Kwa kuwa Q-Table huorodhesha “mvuto” wa kila kitendo katika kila hali, ni rahisi sana kuitumia kufafanua urambazaji bora katika ulimwengu wetu. Katika hali rahisi zaidi, tunaweza kuchagua kitendo kinacholingana na thamani ya juu zaidi ya Q-Table: (kizuizi cha msimbo 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ukijaribu msimbo ulio juu mara kadhaa, unaweza kugundua kwamba wakati mwingine “hukwama”, na unahitaji kubonyeza kitufe cha STOP kwenye daftari ili kuukomesha. Hili hutokea kwa sababu kunaweza kuwa na hali mbili ambazo “zinaelekeza” moja kwa nyingine kulingana na thamani bora ya Q, ambapo mawakala huishia kusogea kati ya hali hizo bila kikomo.

## 🚀Changamoto

> **Jukumu la 1:** Rekebisha `walk` kazi ili kupunguza urefu wa juu zaidi wa njia hadi idadi fulani ya hatua (tuseme, 100), kisha uangalie msimbo ulio juu ukirudisha thamani hii mara kwa mara.

> **Jukumu la 2:** Rekebisha `walk` kazi ili isirudi kwenye maeneo ambayo tayari imewahi kuyatembelea. Hili litazuia `walk` isijirudie kwa mizunguko, hata hivyo, wakala bado anaweza kuishia “kunaswa” mahali ambapo hawezi kutoroka.

## Urambazaji

Sera bora zaidi ya urambazaji ingekuwa ile tuliyotumia wakati wa mafunzo, inayochanganya unyonyaji na uchunguzi. Katika sera hii, tutachagua kila kitendo kwa uwezekano fulani, unaolingana na thamani katika Q-Table. Mkakati huu bado unaweza kumfanya wakala arudi kwenye nafasi ambayo tayari ameichunguza, lakini, kama unavyoona kwenye msimbo ulio hapa chini, husababisha njia ya wastani iliyo fupi sana hadi eneo tunalolenga (kumbuka kwamba `print_statistics` huendesha uigaji mara 100): (kizuizi cha msimbo 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Baada ya kuendesha msimbo huu, unapaswa kupata urefu wa wastani wa njia ulio mfupi zaidi kuliko awali, kati ya 3 na 6.

## Kuchunguza mchakato wa ujifunzaji

Kama tulivyotaja, mchakato wa ujifunzaji ni uwiano kati ya uchunguzi na matumizi ya maarifa yaliyopatikana kuhusu muundo wa eneo la tatizo. Tumeona kwamba matokeo ya ujifunzaji (yaani, uwezo wa kumsaidia wakala kupata njia fupi hadi lengo) umeimarika, lakini pia inafurahisha kuchunguza jinsi urefu wa wastani wa njia unavyobadilika wakati wa mchakato wa ujifunzaji:

<img src="../../../../translated_images/sw/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Mambo tuliyojifunza yanaweza kufupishwa hivi:

- **Urefu wa wastani wa njia huongezeka**. Tunachoona hapa ni kwamba mwanzoni, urefu wa wastani wa njia huongezeka. Huenda hii inatokana na kwamba tusipojua chochote kuhusu mazingira, kuna uwezekano wa kunaswa katika hali mbaya, kama vile maji au mbwa mwitu. Tunapojifunza zaidi na kuanza kutumia maarifa hayo, tunaweza kuchunguza mazingira kwa muda mrefu zaidi, lakini bado hatujui vizuri mahali zilipo tufaha.

- **Urefu wa njia hupungua tunapojifunza zaidi**. Baada ya kujifunza vya kutosha, inakuwa rahisi zaidi kwa wakala kufikia lengo, na urefu wa njia huanza kupungua. Hata hivyo, bado tunafanya uchunguzi, kwa hiyo mara nyingi tunaiacha njia bora na kuchunguza chaguo mpya, jambo linalofanya njia iwe ndefu kuliko inavyohitajika.

- **Urefu huongezeka ghafla**. Jambo jingine tunaloona kwenye grafu hii ni kwamba wakati fulani, urefu uliongezeka ghafla. Hili linaonyesha hali ya kubahatisha ya mchakato huu, na kwamba wakati fulani tunaweza “kuharibu” vigawo vya Q-Table kwa kuvibadilisha na thamani mpya. Kwa kweli, hili linapaswa kupunguzwa kwa kupunguza kiwango cha ujifunzaji (kwa mfano, kuelekea mwisho wa mafunzo, tunarekebisha thamani za Q-Table kwa kiasi kidogo tu).

Kwa ujumla, ni muhimu kukumbuka kwamba mafanikio na ubora wa mchakato wa ujifunzaji hutegemea kwa kiasi kikubwa vigezo kama vile kiwango cha ujifunzaji, upunguzaji wa kiwango cha ujifunzaji na kipengele cha punguzo. Hivi mara nyingi huitwa **hiperparameta**, ili kuvitofautisha na **parameta**, tunazoboresha wakati wa mafunzo (kwa mfano, vigawo vya Q-Table). Mchakato wa kutafuta thamani bora zaidi za hiperparameta huitwa **ub优化aji wa hiperparameta**, na unastahili mada tofauti.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Kazi ya kufanya 
[Ulimwengu Halisi Zaidi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->