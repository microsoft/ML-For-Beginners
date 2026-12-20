# Panimula sa Reinforcement Learning at Q-Learning

![Buod ng reinforcement sa machine learning sa isang sketchnote](../../../../translated_images/tl/ml-reinforcement.94024374d63348db.webp)
> Sketchnote ni [Tomomi Imura](https://www.twitter.com/girlie_mac)

May tatlong mahahalagang konsepto sa reinforcement learning: ang agent, ilang state, at isang hanay ng mga aksyon sa bawat state. Kapag nagsagawa ng aksyon sa isang tinukoy na state, makakatanggap ng reward ang agent. Isipin muli ang larong Super Mario sa computer. Ikaw si Mario, nasa isang level ng laro, at nakatayo sa tabi ng bangin. May barya sa itaas mo. Ikaw si Mario, nasa isang level ng laro at nasa isang partikular na posisyon ... iyon ang state mo. Ang pag-usog nang isang hakbang pakanan (isang aksyon) ay magtutulak sa iyo palabas ng bangin, at magbibigay iyon sa iyo ng mababang numerong puntos. Gayunman, kapag pinindot mo ang buton ng pagtalon, makakakuha ka ng isang puntos at mananatili kang buhay. Positibo ang kinalabasang iyon, kaya dapat itong bigyan ng positibong numerong puntos.

Sa paggamit ng reinforcement learning at isang simulator (ang laro), matututuhan mong laruin ang laro upang mapalaki ang reward—ang manatiling buhay at makakuha ng pinakamaraming puntos hangga't maaari.

[![Panimula sa Reinforcement Learning](https://img.youtube.com/vi/lDq_en8RNOo/0.jpg)](https://www.youtube.com/watch?v=lDq_en8RNOo)

> 🎥 I-click ang larawan sa itaas upang mapakinggan si Dmitry na talakayin ang Reinforcement Learning

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/45)

## Mga Paunang Kailangan at Pag-setup

Sa araling ito, susubukan natin ang ilang code sa Python. Dapat ay kaya mong patakbuhin ang Jupyter Notebook code mula sa araling ito, sa sarili mong computer man o sa cloud.

Maaari mong buksan ang [notebook ng aralin](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/notebook.ipynb) at sundan ang mga hakbang sa araling ito upang buuin ito.

> **Tandaan:** Kung bubuksan mo ang code na ito mula sa cloud, kailangan mo ring kunin ang [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py) file, na ginagamit sa code ng notebook. Idagdag ito sa parehong direktoryo ng notebook. Tiyaking naka-install ang `numpy`, `matplotlib`, at ang `opencv-python` ay naka-install (`pip install numpy matplotlib opencv-python`), dahil `rlboard.py` ay gumagamit ng OpenCV (`cv2`) upang iguhit ang board.

## Panimula

Sa araling ito, susuriin natin ang mundo nina **[Peter and the Wolf](https://en.wikipedia.org/wiki/Peter_and_the_Wolf)**, na hango sa musikal na kuwentong-pambata ng kompositor na Ruso na si [Sergei Prokofiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Gagamit tayo ng **Reinforcement Learning** upang hayaang tuklasin ni Peter ang kanyang kapaligiran, mangolekta ng masasarap na mansanas at umiwas na makasalubong ang lobo.

**Reinforcement Learning** (RL) ay isang paraan ng pagkatuto na nagbibigay-daan sa atin upang matutuhan ang pinakamainam na gawi ng isang **agent** sa isang **kapaligiran** sa pamamagitan ng pagsasagawa ng maraming eksperimento. Dapat may **layunin**, ang agent sa kapaligirang ito, na itinatakda ng isang **reward function**.

## Ang kapaligiran

Para pasimplehin ito, ipagpalagay nating parisukat na board na may sukat na `width` x `height`ang mundo ni Peter, gaya nito:

![Kapaligiran ni Peter](../../../../translated_images/tl/environment.40ba3cb66256c93f.webp)

Ang bawat cell sa board na ito ay maaaring isa sa mga sumusunod:

* **lupa**, na maaaring lakaran ni Peter at ng iba pang nilalang.
* **tubig**, na malinaw na hindi maaaring lakaran.
* isang **puno** o **damo**, isang lugar na maaari mong pahingahan.
* isang **mansanas**, na kumakatawan sa isang bagay na ikatutuwa ni Peter na mahanap upang mapakain niya ang sarili niya.
* isang **lobo**, na mapanganib at dapat iwasan.

May hiwalay na Python module, [`rlboard.py`](https://github.com/microsoft/ML-For-Beginners/blob/main/8-Reinforcement/1-QLearning/rlboard.py), na naglalaman ng code para magamit ang kapaligirang ito. Dahil hindi mahalaga ang code na ito upang maunawaan ang mga konsepto natin, ii-import natin ang module at gagamitin ito upang gumawa ng halimbawang board (code block 1):

```python
from rlboard import *

width, height = 8,8
m = Board(width,height)
m.randomize(seed=13)
m.plot()
```

Dapat mag-print ang code na ito ng larawan ng kapaligiran na kahawig ng nasa itaas.

## Mga aksyon at polisiya

Sa halimbawa natin, layunin ni Peter na makahanap ng mansanas habang umiiwas sa lobo at iba pang sagabal. Para magawa ito, maaari siyang magpalakad-lakad hanggang makahanap siya ng mansanas.

Samakatuwid, sa anumang posisyon, maaari siyang pumili ng isa sa mga sumusunod na aksyon: pataas, pababa, pakaliwa at pakanan.

Itatakda natin ang mga aksyong ito bilang isang diksyunaryo, at itutugma ang mga ito sa mga pares ng katumbas na pagbabago sa koordinato. Halimbawa, ang pag-usog pakanan (`R`) ay katumbas ng isang pares `(1,0)`. (code block 2):

```python
actions = { "U" : (0,-1), "D" : (0,1), "L" : (-1,0), "R" : (1,0) }
action_idx = { a : i for i,a in enumerate(actions.keys()) }
```

Bilang buod, ganito ang estratehiya at layunin ng sitwasyong ito:

- **Ang estratehiya**, ng ating agent (si Peter) ay itinatakda ng tinatawag na **polisiya**. Ang polisiya ay isang function na nagbabalik ng aksyon para sa anumang ibinigay na state. Sa sitwasyon natin, kinakatawan ng board ang state ng problema, kasama ang kasalukuyang posisyon ng manlalaro.

- **Ang layunin**, ng reinforcement learning ay matutuhan kalaunan ang isang mahusay na polisiya na magbibigay-daan sa atin upang malutas nang episyente ang problema. Gayunman, bilang panimulang batayan, isaalang-alang natin ang pinakasimpleng polisiya na tinatawag na **random walk**.

## Random walk

Lutasin muna natin ang problema sa pamamagitan ng pagpapatupad ng estratehiyang random walk. Sa random walk, pipili tayo nang sapalaran ng susunod na aksyon mula sa mga pinapayagang aksyon, hanggang makarating tayo sa mansanas (code block 3).

1. Ipatupad ang random walk gamit ang code sa ibaba:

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

    Ang pagtawag sa `walk` ay dapat magbalik ng haba ng katumbas na landas, na maaaring mag-iba sa bawat pagtakbo. 

1. Patakbuhin nang ilang ulit ang eksperimento ng paglalakad (halimbawa, 100 ulit), at i-print ang mga resultang estadistika (code block 4):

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

    Tandaan na nasa 30–40 hakbang ang karaniwang haba ng isang landas, na medyo marami kung isasaalang-alang na mga 5–6 na hakbang lamang ang karaniwang layo sa pinakamalapit na mansanas.

    You can also see what Peter's movement looks like during the random walk:

    ![Peter's Random Walk](../../../../8-Reinforcement/1-QLearning/images/random_walk.gif)

## Reward function

Upang gawing mas matalino ang ating polisiya, kailangan nating maunawaan kung aling mga galaw ang “mas mahusay” kaysa sa iba. Para magawa ito, kailangan nating tukuyin ang layunin natin.

Maaaring tukuyin ang layunin sa pamamagitan ng isang **reward function**, na magbabalik ng halaga ng puntos para sa bawat state. Kung mas mataas ang numero, mas mahusay ang reward function. (code block 5)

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

Ang kawili-wiling katangian ng mga reward function ay sa karamihan ng pagkakataon, *malaking reward lang ang ibinibigay sa atin sa dulo ng laro*. Nangangahulugan ito na dapat kahit paano ay matandaan ng algorithm natin ang mga “mahusay” na hakbang na humahantong sa positibong reward sa dulo, at pataasin ang kahalagahan ng mga ito. Gayundin, dapat pigilan ang lahat ng galaw na humahantong sa masasamang resulta.

## Q-Learning

Ang algorithm na tatalakayin natin dito ay tinatawag na **Q-Learning**. Sa algorithm na ito, itinatakda ang polisiya ng isang function (o istruktura ng datos) na tinatawag na **Q-Table**. Itinatala nito kung gaano “kahusay” ang bawat aksyon sa isang partikular na state.

Tinatawag itong Q-Table dahil madalas ay maginhawang katawanin ito bilang isang talahanayan o multidimensiyonal na array. Dahil may mga dimensiyong `width` x `height`ang board natin, maaari nating katawanin ang Q-Table gamit ang numpy array na may hugis na `width` x `height` x `len(actions)`: (code block 6)

```python
Q = np.ones((width,height,len(actions)),dtype=float)*1.0/len(actions)
```

Pansinin na sinisimulan natin ang lahat ng value sa Q-Table sa iisang halaga, na sa sitwasyon natin ay 0.25. Katumbas ito ng polisiya ng “random walk,” dahil magkakapantay ang husay ng lahat ng galaw sa bawat state. Maaari nating ipasa ang Q-Table sa `plot` function upang mailarawan ang talahanayan sa board: `m.plot(Q)`.

![Kapaligiran ni Peter](../../../../translated_images/tl/env_init.04e8f26d2d60089e.webp)

May “palaso” sa gitna ng bawat cell na nagpapakita ng gustong direksiyon ng paggalaw. Dahil magkakapantay ang lahat ng direksiyon, tuldok ang ipinapakita.

Ngayon, kailangan nating patakbuhin ang simulation, tuklasin ang kapaligiran natin at matutuhan ang mas mahusay na distribusyon ng mga value sa Q-Table, na magbibigay-daan sa atin upang mas mabilis na mahanap ang daan patungo sa mansanas.

## Diwa ng Q-Learning: Bellman Equation

Kapag nagsimula na tayong gumalaw, magkakaroon ng katumbas na reward ang bawat aksyon; sa teorya, maaari nating piliin ang susunod na aksyon batay sa pinakamataas na agarang reward. Gayunman, sa karamihan ng mga state, hindi tayo mailalapit ng galaw sa layuning makarating sa mansanas, kaya hindi natin agad matutukoy kung aling direksiyon ang mas mahusay.

> Tandaan na hindi ang agarang resulta ang mahalaga, kundi ang panghuling resulta na makukuha natin sa dulo ng simulation.

Upang maisaalang-alang ang naantalang reward na ito, kailangan nating gamitin ang mga prinsipyo ng **[dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming)**, na nagbibigay-daan sa atin upang pag-isipan nang rekursibo ang problema natin.

Ipagpalagay na nasa state tayo ngayon na *s*, at gusto nating lumipat sa susunod na state na *s'*. Sa paggawa nito, matatanggap natin ang agarang reward na *r(s,a)*, na itinatakda ng reward function, dagdag pa ang ilang reward sa hinaharap. Kung ipagpapalagay nating wastong ipinapakita ng Q-Table natin ang “pagiging kaakit-akit” ng bawat aksyon, sa state na *s'* pipili tayo ng aksyon *a* na tumutugma sa pinakamataas na halaga ng *Q(s',a')*. Kaya, itatakda ang pinakamainam na reward sa hinaharap na maaari nating makuha sa state na *s* bilang `max`<sub>a'</sub>*Q(s',a')* (kinukuwenta rito ang pinakamataas na halaga sa lahat ng posibleng aksyon *a'* sa state na *s'*).

Ibinibigay nito ang **pormula ni Bellman** para kalkulahin ang halaga ng Q-Table sa state na *s*, para sa ibinigay na aksyon na *a*:

<img src="../../../../translated_images/tl/bellman-equation.7c0c4c722e5a6b7c.webp" alt="Bellman equation showing a Q-value as the immediate reward plus the discounted best future Q-value."/>

Dito, ang γ ay tinatawag na **discount factor** na nagtatakda kung hanggang saan dapat mong piliin ang kasalukuyang reward kaysa sa reward sa hinaharap, at gayundin ang kabaligtaran.

## Algorithm sa Pagkatuto

Batay sa equation sa itaas, maisusulat na natin ang pseudocode para sa algorithm natin sa pagkatuto:

* Simulan ang Q-Table Q gamit ang magkakapantay na numero para sa lahat ng state at aksyon
* Itakda ang learning rate α ← 1
* Ulitin ang simulation nang maraming beses
   1. Magsimula sa isang sapalarang posisyon
   1. Ulitin
        1. Pumili ng aksyon *a* sa state na *s*
        2. Isagawa ang aksyon sa pamamagitan ng paglipat sa bagong state na *s'*
        3. Kung makatagpo tayo ng kundisyong nagtatapos sa laro, o masyadong mababa ang kabuuang reward, tapusin ang simulation  
        4. Kalkulahin ang reward *r* sa bagong state
        5. I-update ang Q-Function ayon sa equation ni Bellman: *Q(s,a)* ← *(1-α)Q(s,a)+α(r+γ max<sub>a'</sub>Q(s',a'))*
        6. *s* ← *s'*
        7. I-update ang kabuuang reward at bawasan ang α.

## Pagsasamantala o paggalugad

Sa algorithm sa itaas, hindi natin tinukoy kung paano eksaktong pipili ng aksyon sa hakbang 2.1. Kung sapalaran tayong pipili ng aksyon, sapalaran nating **gagalugarin** ang kapaligiran, at malamang na madalas din tayong mamatay habang ginagalugad ang mga lugar na karaniwan ay hindi natin pupuntahan. Ang isang alternatibong paraan ay **samantalahin** ang mga value sa Q-Table na alam na natin, at sa gayon ay piliin ang pinakamainam na aksyon (na may mas mataas na halaga sa Q-Table) sa state na *s*. Gayunman, pipigilan tayo nito sa paggalugad ng iba pang state, at malamang na hindi natin mahanap ang pinakamainam na solusyon.

Samakatuwid, ang pinakamahusay na paraan ay balansehin ang paggalugad at pagsasamantala. Magagawa ito sa pamamagitan ng pagpili ng aksyon sa state na *s* na may mga probabilidad na proporsiyonal sa mga value sa Q-Table. Sa simula, magkakapantay ang lahat ng value sa Q-Table kaya para itong sapalarang pagpili, ngunit habang mas marami tayong natututuhan tungkol sa kapaligiran natin, mas malamang na susundan natin ang pinakamainam na ruta habang hinahayaan pa rin ang agent na pumili paminsan-minsan ng landas na hindi pa nagagalugad.

## Pagpapatupad sa Python

Handa na tayong ipatupad ang algorithm sa pagkatuto. Bago natin ito gawin, kailangan din natin ng function na magko-convert ng mga arbitraryong numero sa Q-Table tungo sa vector ng mga probabilidad para sa katumbas na mga aksyon.

1. Gumawa ng function `probs()`:

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    ```

    Nagdaragdag tayo ng ilang `eps` sa orihinal na vector upang maiwasan ang paghahati sa 0 sa paunang sitwasyon, kapag magkakapareho ang lahat ng bahagi ng vector.

Patakbuhin ang algorithm sa pagkatuto sa loob ng 5000 eksperimento, na tinatawag ding **mga epoch**: (code block 8)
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

Pagkatapos patakbuhin ang algorithm na ito, dapat ma-update ang Q-Table ng mga value na nagtatakda sa pagiging kaakit-akit ng iba't ibang aksyon sa bawat hakbang. Maaari nating subukang ilarawan ang Q-Table sa pamamagitan ng pag-plot ng vector sa bawat cell na nakaturo sa ninanais na direksiyon ng paggalaw. Para pasimplehin ito, maliit na bilog ang iginuguhit natin sa halip na ulo ng palaso.

<img src="../../../../translated_images/tl/learned.ed28bcd8484b5287.webp" alt="Grid of states with a marker in each cell showing the learned action for that state."/>

## Pagsusuri sa polisiya

Dahil inililista ng Q-Table ang “kaakit-akit” na katangian ng bawat aksyon sa bawat estado, madaling gamitin ito upang tukuyin ang mahusay na paggalaw sa ating mundo. Sa pinakasimpleng kaso, maaari nating piliin ang aksyong tumutugma sa pinakamataas na halaga sa Q-Table: (code block 9)

```python
def qpolicy_strict(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = list(actions)[np.argmax(v)]
        return a

walk(m,qpolicy_strict)
```

> Kung susubukan mo nang ilang beses ang code sa itaas, maaari mong mapansing minsan ay “natitigil” ito, at kailangan mong pindutin ang button na STOP sa notebook upang ihinto ito. Nangyayari ito dahil maaaring may mga sitwasyong “nagtuturo” ang dalawang estado sa isa’t isa pagdating sa pinakamainam na Q-Value; sa ganitong kaso, walang katapusang palipat-lipat ang ahente sa pagitan ng mga estadong iyon.

## 🚀Hamon

> **Gawain 1:** Baguhin ang `walk` function upang limitahan sa tiyak na bilang ng hakbang ang maximum na haba ng landas (halimbawa, 100), at panoorin kung paano ibinabalik ng code sa itaas ang halagang ito paminsan-minsan.

> **Gawain 2:** Baguhin ang `walk` function upang hindi ito bumalik sa mga lugar na napuntahan na nito. Pipigilan nito ang `walk` na paulit-ulit na umikot, ngunit maaari pa ring “maipit” ang ahente sa isang lugar na hindi niya matakasan.

## Paggalaw

Mas mahusay ang patakaran sa paggalaw na ginamit natin habang nagsasanay, na pinagsasama ang pagsasamantala sa natutuhan at ang paggalugad. Sa patakarang ito, pipiliin natin ang bawat aksyon nang may tiyak na posibilidad, na proporsyonal sa mga halaga sa Q-Table. Maaari pa ring magresulta ang estratehiyang ito sa pagbabalik ng ahente sa isang posisyong naeksplora na nito, ngunit gaya ng makikita mo sa code sa ibaba, nagreresulta ito sa napakaikling karaniwang landas patungo sa ninanais na lokasyon (tandaan na `print_statistics` pinapatakbo ang simulation nang 100 beses): (code block 10)

```python
def qpolicy(m):
        x,y = m.human
        v = probs(Q[x,y])
        a = random.choices(list(actions),weights=v)[0]
        return a

print_statistics(qpolicy)
```

Pagkatapos patakbuhin ang code na ito, dapat ay makakuha ka ng mas maikling karaniwang haba ng landas kaysa dati, nasa pagitan ng 3–6.

## Pagsusuri sa proseso ng pagkatuto

Gaya ng nabanggit natin, ang proseso ng pagkatuto ay pagbabalanse sa pagitan ng paggalugad at paggamit sa nakuhang kaalaman tungkol sa estruktura ng espasyo ng problema. Nakita natin na bumuti ang mga resulta ng pagkatuto (ang kakayahang tulungan ang ahente na makahanap ng maikling landas patungo sa layunin) ngunit kawili-wili ring obserbahan kung paano nagbabago ang karaniwang haba ng landas habang nagaganap ang proseso ng pagkatuto:

<img src="../../../../translated_images/tl/lpathlen1.0534784add58d4eb.webp" alt="Line chart showing average path length changing as the agent learns."/>

Maibubuod ang mga natutuhan bilang:

- **Humahaba ang karaniwang landas**. Makikita natin dito na sa simula, humahaba ang karaniwang landas. Malamang na dahil ito sa katotohanang kapag wala pa tayong alam tungkol sa kapaligiran, malamang na maipit tayo sa mga hindi kanais-nais na estado, gaya ng tubig o lobo. Habang mas marami tayong natututuhan at nagsisimulang gamitin ang kaalamang ito, mas matagal nating nagagalugad ang kapaligiran, ngunit hindi pa rin natin alam kung saan matatagpuan ang mga mansanas.

- **Umiikli ang haba ng landas habang mas marami tayong natututuhan**. Kapag sapat na ang natutuhan natin, mas nagiging madali para sa ahente na makamit ang layunin, at nagsisimulang umikli ang haba ng landas. Gayunman, bukas pa rin tayo sa paggalugad, kaya madalas tayong lumihis mula sa pinakamainam na landas at sumubok ng mga bagong opsyon, dahilan upang humaba ang landas nang higit sa pinakamainam na haba.

- **Biglang humahaba ang landas**. Mapapansin din natin sa grap na ito na sa isang punto ay biglang humaba ang landas. Ipinakikita nito ang likas na pagiging stokastiko ng proseso, at na maaari nating “masira” minsan ang mga coefficient ng Q-Table sa pamamagitan ng pagpapalit sa mga ito ng mga bagong halaga. Dapat itong mabawasan hangga’t maaari sa pamamagitan ng pagpapababa ng learning rate (halimbawa, sa bandang dulo ng pagsasanay, kaunting halaga lamang ang ipinang-aayos natin sa mga halaga ng Q-Table).

Sa pangkalahatan, mahalagang tandaan na malaki ang pagdepende ng tagumpay at kalidad ng proseso ng pagkatuto sa mga parameter gaya ng learning rate, pagbaba ng learning rate, at discount factor. Madalas tawagin ang mga ito na **mga hyperparameter**, upang maibukod ang mga ito sa **mga parameter**, na ino-optimize natin habang nagsasanay (halimbawa, mga coefficient ng Q-Table). Ang proseso ng paghahanap ng pinakamahuhusay na halaga ng hyperparameter ay tinatawag na **pag-optimize ng hyperparameter**, at nararapat itong talakayin nang hiwalay.

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/46)

## Takdang-aralin 
[Isang Mas Makatotohanang Mundo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->