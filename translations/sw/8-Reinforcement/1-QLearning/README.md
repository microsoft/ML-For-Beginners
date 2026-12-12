# Utangulizi wa Ujifunzaji wa Kuimarisha na Q-Learning

![Muhtasari wa ujifunzaji wa kuimarisha katika ujifunzaji wa mashine kwenye sketchnote](../../../../translated_images/sw/ml-reinforcement.94024374d63348db.webp)
> Sketchnote imechorwa na [Tomomi Imura](https://www.twitter.com/girlie_mac)

Ujifunzaji wa kuimarisha unahusisha dhana tatu muhimu: wakala, hali fulani na seti ya vitendo kwa kila hali. Kwa kutekeleza kitendo katika hali maalumu, wakala hupokea zawadi. Fikiria tena mchezo wa kompyuta wa Super Mario. Wewe ni Mario, uko katika ngazi ya mchezo, umesimama karibu na ukingo wa jabali. Juu yako kuna sarafu. Wewe ukiwa Mario, katika ngazi ya mchezo, mahali maalumu ... hiyo ndiyo hali yako. Kusonga hatua moja kwenda kulia (kitendo) kutakupeleka ukingoni, na hilo litakupa alama ya chini ya nambari. Hata hivyo, ukibonyeza kitufe cha kuruka utaweza kupata pointi na kubaki hai. Huo ni matokeo chanya na unapaswa kupata alama chanya ya nambari.

Kwa kutumia ujifunzaji wa kuimarisha na kiigaji (mchezo), unaweza kujifunza jinsi ya kucheza mchezo ili kuongeza zawadi, yaani kubaki hai na kupata pointi nyingi iwezekanavyo.

[![Utangulizi wa Ujifunzaji wa Kuimarisha](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 Bofya picha iliyo juu ili kumsikiliza Dmitry akizungumzia Ujifunzaji wa Kuimarisha

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Mahitaji ya Awali na Usanidi

Katika somo hili, tutajaribu kutumia msimbo fulani katika Python. Unapaswa kuweza kuendesha msimbo wa Jupyter Notebook wa somo hili, kwenye kompyuta yako au kwenye huduma ya wingu.

Unaweza kufungua [daftari la somo](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) na kufuata hatua za somo hili ili kujenga.

> **Dokezo:** Ikiwa unafungua msimbo huu kutoka kwenye huduma ya wingu, unahitaji pia kupata [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) faili, inayotumiwa katika msimbo wa daftari. Iongeze kwenye saraka ileile iliyo na daftari.

## Utangulizi

Katika somo hili, tutachunguza ulimwengu wa **[Peter na Mbwa Mwitu](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, uliochochewa na hadithi ya muziki ya mtunzi wa Kirusi, [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Tutatumia **Ujifunzaji wa Kuimarisha** kumwezesha Peter kuchunguza mazingira yake, kukusanya matufaha matamu na kuepuka kukutana na mbwa mwitu.

**Ujifunzaji wa Kuimarisha** (UK) ni mbinu ya ujifunzaji inayotuwezesha kujifunza tabia bora kabisa ya **wakala** katika **mazingira** kwa kufanya majaribio mengi. Wakala katika mazingira haya anapaswa kuwa na **lengo**, linalofafanuliwa na **kitendaji cha zawadi**.

## Mazingira

Kwa urahisi, tuchukulie ulimwengu wa Peter kuwa ubao wa mraba wenye ukubwa wa `width` x `height`, kama huu:

![Mazingira ya Peter](../../../../translated_images/sw/environment.40ba3cb66256c93f.webp)

Kila kisanduku kwenye ubao huu kinaweza kuwa:

* **ardhi**, ambayo Peter na viumbe wengine wanaweza kutembea juu yake.
* **maji**, ambayo ni wazi huwezi kutembea juu yake.
* mti **mti** au **nyasi**, mahali ambapo unaweza kupumzika.
* tufaha **tufaha**, ambalo linawakilisha kitu ambacho Peter angefurahi kukipata ili kujilisha.
* mbwa mwitu **mbwa mwitu**, ambaye ni hatari na anapaswa kuepukwa.

Kuna moduli tofauti ya Python, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), iliyo na msimbo wa kufanya kazi na mazingira haya. Kwa kuwa msimbo huu si muhimu kwa kuelewa dhana zetu, tutaiingiza moduli hiyo na kuitumia kuunda ubao wa mfano (kizuizi cha msimbo 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Msimbo huu unapaswa kuchapisha picha ya mazingira inayofanana na ile iliyo hapo juu.

## Vitendo na sera

Katika mfano wetu, lengo la Peter ni kupata tufaha huku akimkwepa mbwa mwitu na vizuizi vingine. Ili kufanya hivyo, anaweza kutembea huku na huku hadi apate tufaha.

Kwa hiyo, katika kila nafasi anaweza kuchagua mojawapo ya vitendo hivi: juu, chini, kushoto na kulia.

Tutafafanua vitendo hivyo kama kamusi, na kuvihusisha na jozi za mabadiliko ya kuratibu zinazolingana. Kwa mfano, kusonga kulia (`R`) kungelingana na jozi `(1,0)`. (kizuizi cha msimbo 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Kwa muhtasari, mkakati na lengo la hali hii ni kama ifuatavyo:

- **Mkakati**, wa wakala wetu (Peter) unafafanuliwa na kile kinachoitwa **sera**. Sera ni kitendaji kinachorejesha kitendo katika hali yoyote ile. Kwa upande wetu, hali ya tatizo inawakilishwa na ubao, pamoja na nafasi ya sasa ya mchezaji.

- **Lengo**, la ujifunzaji wa kuimarisha ni hatimaye kujifunza sera nzuri itakayotuwezesha kutatua tatizo kwa ufanisi. Hata hivyo, kama msingi wa kulinganisha, tuchunguze sera rahisi zaidi inayoitwa **kutembea bila mpangilio**.

## Kutembea bila mpangilio

Kwanza tutatue tatizo letu kwa kutekeleza mkakati wa kutembea bila mpangilio. Kwa kutumia mkakati huu, tutachagua kitendo kinachofuata kwa nasibu kutoka kwenye vitendo vinavyoruhusiwa, hadi tufikie tufaha (kizuizi cha msimbo 3).

1. Tekeleza kutembea bila mpangilio kwa kutumia msimbo ufuatao:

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

1. Endesha jaribio la kutembea mara kadhaa (kwa mfano, mara 100), kisha uchapishe takwimu zilizopatikana (kizuizi cha msimbo 4):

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

    Kumbuka kuwa wastani wa urefu wa njia ni takriban hatua 30–40, ambao ni mwingi kabisa, ikizingatiwa kuwa wastani wa umbali hadi tufaha lililo karibu zaidi ni takriban hatua 5–6.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Kitendaji cha zawadi

Ili kufanya sera yetu iwe na akili zaidi, tunahitaji kuelewa ni hatua zipi zilizo “bora” kuliko nyingine. Ili kufanya hivyo, tunahitaji kufafanua lengo letu.

Lengo linaweza kufafanuliwa kwa kutumia **kitendaji cha zawadi**, kitakachorejesha thamani fulani ya alama kwa kila hali. Kadiri nambari inavyokuwa kubwa, ndivyo zawadi inavyokuwa bora. (kizuizi cha msimbo 5)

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

Jambo la kuvutia kuhusu vitendaji vya zawadi ni kwamba mara nyingi, *tunapata zawadi kubwa tu mwishoni mwa mchezo*. Hii inamaanisha kwamba algoriti yetu inapaswa kwa namna fulani kukumbuka hatua “nzuri” zinazopelekea zawadi chanya mwishoni, na kuongeza umuhimu wake. Vivyo hivyo, hatua zote zinazopelekea matokeo mabaya zinapaswa kuzuiwa.

## Q-Learning

Algoriti tutakayojadili hapa inaitwa **Q-Learning**. Katika algoriti hii, sera inafafanuliwa na kitendaji (au muundo wa data) unaoitwa **Jedwali la Q**. Hurekodi “ubora” wa kila kitendo katika hali fulani.

Linaitwa Jedwali la Q kwa sababu mara nyingi ni rahisi kuliwakilisha kama jedwali au safu ya vipimo vingi. Kwa kuwa ubao wetu una vipimo vya `width` x `height`, tunaweza kuwakilisha Jedwali la Q kwa kutumia safu ya numpy yenye umbo la `width` x `height` x `len(actions)`: (kizuizi cha msimbo 6)

```python
Q = np.ones((width,height,len(actions)),dtype=np.float)*1.0/len(actions)
```

Ona kwamba tunaanzisha thamani zote za Jedwali la Q zikiwa sawa, katika mfano wetu - 0.25. Hii inalingana na sera ya “kutembea bila mpangilio”, kwa sababu hatua zote katika kila hali zina ubora sawa. Tunaweza kupitisha Jedwali la Q kwenye `plot` kitendaji ili kuona jedwali kwenye ubao: `m.plot(Q)`.

![Mazingira ya Peter](../../../../translated_images/sw/env_init.04e8f26d2d60089e.webp)

Katikati ya kila kisanduku kuna “mshale” unaoonyesha mwelekeo unaopendelewa wa kusogea. Kwa kuwa mielekeo yote ni sawa, nukta huonyeshwa.

Sasa tunahitaji kuendesha uigaji, kuchunguza mazingira yetu na kujifunza mgawanyo bora zaidi wa thamani za Jedwali la Q, utakaotuwezesha kupata njia ya kwenda kwenye tufaha kwa haraka zaidi.

## Kiini cha Q-Learning: Mlinganyo wa Bellman

Tunapoanza kusonga, kila kitendo kitakuwa na zawadi inayolingana; yaani, kinadharia tunaweza kuchagua kitendo kinachofuata kulingana na zawadi ya papo hapo iliyo kubwa zaidi. Hata hivyo, katika hali nyingi, hatua haitatimiza lengo letu la kufikia tufaha, kwa hiyo hatuwezi kuamua mara moja ni mwelekeo upi ulio bora.

> Kumbuka kwamba si matokeo ya papo hapo yaliyo muhimu, bali matokeo ya mwisho tutakayopata mwishoni mwa uigaji.

Ili kuzingatia zawadi hiyo inayochelewa, tunahitaji kutumia kanuni za **[upangaji programu wa nguvu](https://en.wikipedia.org/wiki/Dynamic_programming)**, zinazotuwezesha kufikiria kuhusu tatizo letu kwa njia ya kujirudia.

Tuseme sasa tuko katika hali *s*, na tunataka kuhamia hali inayofuata *s'*. Kwa kufanya hivyo, tutapokea zawadi ya papo hapo *r(s,a)*, inayofafanuliwa na kitendaji cha zawadi, pamoja na zawadi fulani ya baadaye. Tukidhani kwamba Jedwali letu la Q linaonyesha kwa usahihi “mvuto” wa kila kitendo, basi katika hali *s'* tutachagua kitendo *a* kinacholingana na thamani ya juu zaidi ya *Q(s',a')*. Kwa hiyo, zawadi bora zaidi ya baadaye tunayoweza kupata katika hali *s* itafafanuliwa kama `max`<sub>a'</sub>*Q(s',a')* (hapa thamani ya juu zaidi hukokotolewa kwa vitendo vyote vinavyowezekana *a'* katika hali *s'*).

Hii inatoa **fomula ya Bellman** ya kukokotoa thamani ya Jedwali la Q katika hali *s*, kwa kitendo *a*:

<img src="../../../../translated_images/sw/bellman-equation.7c0c4c722e5a6b7c.webp"/>

Hapa γ ni kile kinachoitwa **kipengele cha punguzo** kinachoamua ni kwa kiwango gani unapaswa kupendelea zawadi ya sasa dhidi ya zawadi ya baadaye, na kinyume chake.

## Algoriti ya Ujifunzaji

Kwa kutumia mlinganyo ulio hapo juu, sasa tunaweza kuandika msimbo-bandia wa algoriti yetu ya ujifunzaji:

* Anzisha Jedwali la Q, Q, kwa nambari sawa kwa hali na vitendo vyote
* Weka kiwango cha ujifunzaji α ← 1
* Rudia uigaji mara nyingi
   1. Anza katika nafasi ya nasibu
   1. Rudia
        1. Chagua kitendo *a* katika hali *s*
        2. Tekeleza kitendo kwa kuhamia hali mpya *s'*
        3. Tukifikia hali ya mwisho wa mchezo, au jumla ya zawadi ikiwa ndogo mno, simamisha uigaji  
        4. Kokotoa zawadi *r* katika hali mpya
        5. Sasisha Kitendaji cha Q kulingana na mlinganyo wa Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. Sasisha jumla ya zawadi na punguza α.

## Kutumia dhidi ya kuchunguza

Katika algoriti iliyo hapo juu, hatukubainisha jinsi hasa tunavyopaswa kuchagua kitendo katika hatua ya 2.1. Tukichagua kitendo kwa nasibu, tutachunguza mazingira kwa nasibu, na kuna uwezekano mkubwa pia wa kufa mara nyingi na kuchunguza maeneo ambayo kwa kawaida tusingeenda. Mbinu mbadala ni **kuchunguza** mazingira, na kuna uwezekano mkubwa wa kufa mara nyingi na pia kuchunguza maeneo ambayo kwa kawaida tusingeenda. Mbinu mbadala ni **kunufaika na** thamani za Jedwali la Q tunazozijua tayari, na hivyo kuchagua kitendo bora zaidi (chenye thamani kubwa zaidi katika Jedwali la Q) katika hali *s*. Hata hivyo, jambo hili litatuzuia kuchunguza hali nyingine, na huenda tusipate suluhisho bora kabisa.

Kwa hiyo, mbinu bora ni kuweka uwiano kati ya kuchunguza na kunufaika. Hili linaweza kufanywa kwa kuchagua kitendo katika hali *s* kwa kutumia uwezekano unaolingana na thamani za Jedwali la Q. Mwanzoni, thamani zote za Jedwali la Q zinapokuwa sawa, uchaguzi huo utakuwa wa nasibu; lakini tunapojifunza zaidi kuhusu mazingira yetu, kuna uwezekano mkubwa zaidi wa kufuata njia bora huku tukiruhusu wakala kuchagua njia ambayo haijachunguzwa mara moja moja.

## Utekelezaji wa Python

Sasa tuko tayari kutekeleza algoriti ya ujifunzaji. Kabla ya kufanya hivyo, tunahitaji pia kitendaji kitakachogeuza nambari zozote katika Jedwali la Q kuwa vekta ya uwezekano kwa vitendo vinavyolingana.

1. Unda kitendaji `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Tunaongeza thamani chache `eps` kwenye vekta ya awali ili kuepuka kugawanya kwa 0 katika hali ya mwanzo, wakati vipengele vyote vya vekta vinafanana.

Endesha algoriti yetu ya ujifunzaji katika majaribio 5000, yanayoitwa pia **vipindi vya mafunzo**: (kizuizi cha msimbo 8)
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

Baada ya kutekeleza algoriti hii, Jedwali la Q linapaswa kusasishwa kwa thamani zinazoonyesha mvuto wa vitendo tofauti katika kila hatua. Tunaweza kujaribu kuonyesha Jedwali la Q kwa kuchora vekta katika kila kisanduku, itakayoelekeza upande unaotakiwa wa kusogea. Kwa urahisi, tunachora duara dogo badala ya ncha ya mshale.

<img src="../../../../translated_images/sw/learned.ed28bcd8484b5287.webp"/>

## Kukagua sera

Kwa kuwa Jedwali la Q linaorodhesha “mvuto” wa kila kitendo katika kila hali, ni rahisi kulitumia kufafanua urambazaji bora katika ulimwengu wetu. Katika hali rahisi zaidi, tunaweza kuchagua kitendo kinacholingana na thamani ya juu zaidi katika Jedwali la Q: (kizuizi cha msimbo 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Ukijaribu msimbo ulio hapo juu mara kadhaa, unaweza kugundua kuwa wakati mwingine “unakwamia”, na unahitaji kubonyeza kitufe cha STOP kwenye daftari ili kuukatiza. Hili hutokea kwa sababu kunaweza kuwa na hali ambapo hali mbili “zinaelekeza” moja kwa nyingine kulingana na Thamani bora ya Q, na hivyo wakala huishia kusogea kati ya hali hizo bila kikomo.

## 🚀Changamoto

> **Kazi ya 1:** Rekebisha `walk` kazi ili kuweka kikomo cha urefu wa juu wa njia hadi idadi fulani ya hatua (tuseme, 100)na uangalie msimbo ulio hapo juu ukirudisha thamani hii mara kwa mara.

> **Kazi ya 2:** Rekebisha `walk` kazi hiyo isirudi katika maeneo ambayo tayari ilishawahi kuyatembelea. Hii itazuia `walk` kuzunguka bila kikomo; hata hivyo, wakala bado anaweza kuishia "amenaswa" katika eneo ambalo hawezi kutoroka.

## Urambazaji

Sera bora zaidi ya urambazaji ingekuwa ile tuliyotumia wakati wa mafunzo, inayochanganya unyonyaji na uchunguzi. Katika sera hii, tutachagua kila kitendo kwa uwezekano fulani, unaolingana na thamani zilizo kwenye Q-Table. Mkakati huu bado unaweza kusababisha wakala kurudi kwenye nafasi ambayo tayari ameichunguza, lakini, kama unavyoona kwenye msimbo ulio hapa chini, husababisha wastani wa njia fupi sana kuelekea eneo lengwa (kumbuka kwamba `print_statistics` huendesha uigaji mara 100): (kizuizi cha msimbo 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Baada ya kuendesha msimbo huu, unapaswa kupata wastani wa urefu wa njia ulio mfupi zaidi kuliko hapo awali, kati ya 3 na 6.

## Kuchunguza mchakato wa kujifunza

Kama tulivyotaja, mchakato wa kujifunza ni uwiano kati ya uchunguzi na matumizi ya maarifa yaliyopatikana kuhusu muundo wa eneo la tatizo. Tumeona kwamba matokeo ya kujifunza (uwezo wa kumsaidia wakala kupata njia fupi ya kufikia lengo) yameimarika, lakini pia inafurahisha kuona jinsi wastani wa urefu wa njia unavyobadilika wakati wa mchakato wa kujifunza:

<img src="../../../../translated_images/sw/lpathlen1.0534784add58d4eb.webp"/>

Mambo tuliyojifunza yanaweza kufupishwa kama ifuatavyo:

- **Wastani wa urefu wa njia huongezeka**. Tunachoona hapa ni kwamba mwanzoni, wastani wa urefu wa njia huongezeka. Huenda hii inatokana na kwamba tusipojua chochote kuhusu mazingira, kuna uwezekano wa kunaswa katika hali zisizofaa, kama vile maji au mbwa mwitu. Tunapojifunza zaidi na kuanza kutumia maarifa hayo, tunaweza kuchunguza mazingira kwa muda mrefu zaidi, lakini bado hatujui vizuri mahali vilipo tufaha.

- **Urefu wa njia hupungua tunapojifunza zaidi**. Tunapojifunza vya kutosha, inakuwa rahisi zaidi kwa wakala kufikia lengo, na urefu wa njia huanza kupungua. Hata hivyo, bado tunaendelea kuchunguza, kwa hiyo mara nyingi tunaiacha njia bora zaidi na kuchunguza chaguo mpya, jambo linalofanya njia iwe ndefu kuliko ilivyo bora.

- **Urefu huongezeka ghafla**. Tunachoona pia kwenye grafu hii ni kwamba wakati fulani, urefu uliongezeka ghafla. Hii inaonyesha hali ya kubahatisha ya mchakato huu, na kwamba wakati fulani tunaweza "kuharibu" vigawo vya Q-Table kwa kuvibadilisha na thamani mpya. Kwa hakika, hali hii inapaswa kupunguzwa kwa kupunguza kiwango cha ujifunzaji (kwa mfano, kuelekea mwisho wa mafunzo, tunarekebisha tu thamani za Q-Table kwa kiasi kidogo).

Kwa ujumla, ni muhimu kukumbuka kuwa mafanikio na ubora wa mchakato wa kujifunza hutegemea kwa kiasi kikubwa vigezo kama vile kiwango cha ujifunzaji, kupungua kwa kiwango cha ujifunzaji, na kipengele cha punguzo. Hivi mara nyingi huitwa **hipervigezo**, ili kuvitofautisha na **vigezo**, tunavyoboresha wakati wa mafunzo (kwa mfano, vigawo vya Q-Table). Mchakato wa kutafuta thamani bora za hipervigezo huitwa **ub optimishaji wa hipervigezo**, na unastahili mada yake tofauti.

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Kazi ya nyumbani 
[Ulimwengu Halisi Zaidi](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->