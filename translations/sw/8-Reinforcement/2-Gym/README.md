# Kuteleza kwa CartPole

Tatizo ambalo tumekuwa tukishughulikia katika somo lililopita huenda likaonekana kama tatizo la kuchezea tu, lisilofaa sana kwa hali halisi za maisha. Sivyo ilivyo, kwa sababu matatizo mengi ya ulimwengu halisi pia yana hali hii—ikiwemo kucheza Chess au Go. Yanafanana kwa sababu pia tuna ubao wenye sheria zilizowekwa na **hali bainifu**.

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Utangulizi

Katika somo hili tutatumia kanuni zilezile za Q-Learning kwa tatizo lenye **hali endelevu**, yaani hali inayowakilishwa na nambari halisi moja au zaidi. Tutashughulikia tatizo lifuatalo:

> **Tatizo**: Ikiwa Peter anataka kumkimbia mbwa mwitu, anahitaji kuweza kusonga kwa kasi zaidi. Tutaona jinsi Peter anavyoweza kujifunza kuteleza, hasa kudumisha usawa, kwa kutumia Q-Learning.

![Kutoroka kwa kishindo!](../../../../translated_images/sw/escape.18862db9930337e3.webp)

> Peter na marafiki zake wabuni njia ya ubunifu ya kumkimbia mbwa mwitu! Picha na [Jen Looper](https://twitter.com/jenlooper)

Tutatumia toleo lililorahisishwa la kudumisha usawa linalojulikana kama **CartPole** tatizo. Katika ulimwengu wa CartPole, tuna kitelezeshi cha mlalo kinachoweza kusogea kushoto au kulia, na lengo ni kusawazisha nguzo wima juu ya kitelezeshi hicho.

<img alt="a cartpole" src="../../../../translated_images/sw/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Masharti ya awali

Katika somo hili, tutatumia maktaba inayoitwa **OpenAI Gym** kuiga **mazingira mbalimbali**. Unaweza kuendesha msimbo wa somo hili kwenye kompyuta yako (kwa mfano, kutoka Visual Studio Code), ambapo uigaji utafunguka katika dirisha jipya. Unapoendesha msimbo mtandaoni, huenda ukahitaji kufanya marekebisho kadhaa kwenye msimbo, kama ilivyoelezwa [hapa](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

Katika somo lililopita, sheria za mchezo na hali vilifafanuliwa na `Board` darasa tulilojifafanulia wenyewe. Hapa tutatumia **mazingira ya uigaji**, maalumu yatakayoiga fizikia ya kusawazisha nguzo. Mojawapo ya mazingira maarufu zaidi ya uigaji kwa ajili ya kufundishia algoriti za ujifunzaji wa uimarishaji huitwa [Gym](https://gym.openai.com/), ambayo inadumishwa na [OpenAI](https://openai.com/). Kwa kutumia Gym hii tunaweza kuunda **mazingira mbalimbali** kuanzia uigaji wa CartPole hadi michezo ya Atari.

> **Kumbuka**: Unaweza kuona mazingira mengine yanayopatikana katika OpenAI Gym [hapa](https://gym.openai.com/envs/#classic_control). 

Kwanza, tusakinishe Gym na tuingize maktaba zinazohitajika (kizuizi cha msimbo cha 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Zoezi — anzisha mazingira ya CartPole

Ili kushughulikia tatizo la kusawazisha CartPole, tunahitaji kuanzisha mazingira yanayolingana. Kila mazingira yanahusishwa na:

- **Nafasi ya uchunguzi** inayofafanua muundo wa taarifa tunazopokea kutoka kwenye mazingira. Kwa tatizo la CartPole, tunapokea nafasi ya nguzo, kasi na thamani nyingine.

- **Nafasi ya vitendo** inayofafanua vitendo vinavyowezekana. Kwa upande wetu, nafasi ya vitendo ni bainifu na ina vitendo viwili— **kushoto** na **kulia**. (kizuizi cha msimbo cha 2)

1. Ili kuanzisha, andika msimbo ufuatao:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Ili kuona jinsi mazingira yanavyofanya kazi, tuendeshe uigaji mfupi wa hatua 100. Katika kila hatua, tunatoa mojawapo ya vitendo vinavyopaswa kufanywa—katika uigaji huu tunachagua tu kitendo bila mpangilio kutoka kwenye `action_space`. 

1. Endesha msimbo ulio hapa chini uone matokeo yake.

    ✅ Kumbuka kwamba ni vyema kuendesha msimbo huu kwenye usakinishaji wa Python wa ndani! (kizuizi cha msimbo cha 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Unapaswa kuona kitu kinachofanana na picha hii:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Wakati wa uigaji, tunahitaji kupata uchunguzi ili kuamua jinsi ya kutenda. Kwa hakika, kitendakazi cha step hurejesha uchunguzi wa sasa, kitendakazi cha zawadi, na alama ya done inayoonyesha kama kuna maana ya kuendelea na uigaji au la: (kizuizi cha msimbo cha 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    Utaishia kuona kitu kama hiki kwenye matokeo ya daftari:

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

    Vekta ya uchunguzi inayorejeshwa katika kila hatua ya uigaji huwa na thamani zifuatazo:
    - Nafasi ya toroli
    - Kasi ya toroli
    - Pembe ya nguzo
    - Kasi ya mzunguko wa nguzo

1. Pata thamani ya chini na ya juu ya nambari hizo: (kizuizi cha msimbo cha 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    Unaweza pia kugundua kwamba thamani ya zawadi katika kila hatua ya uigaji huwa 1. Hii ni kwa sababu lengo letu ni kuendelea kuishi kwa muda mrefu iwezekanavyo, yaani kudumisha nguzo katika mkao ulio wima kwa kiasi kinachofaa kwa muda mrefu zaidi.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Kudiskretisha hali

Katika Q-Learning, tunahitaji kuunda Q-Table inayofafanua cha kufanya katika kila hali. Ili kufanya hivyo, tunahitaji hali iwe **bainifu**, kwa usahihi zaidi, iwe na idadi finiti ya thamani bainifu. Kwa hiyo, tunahitaji kwa namna fulani **kudiskretisha** uchunguzi wetu, na kuuweka kwenye seti finiti ya hali.

Kuna njia kadhaa za kufanya hivi:

- **Gawa katika vikundi**. Ikiwa tunajua masafa ya thamani fulani, tunaweza kugawa masafa hayo katika idadi fulani ya **vikundi**, kisha kubadilisha thamani hiyo na nambari ya kikundi inachokuwamo. Hili linaweza kufanywa kwa kutumia mbinu ya numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . Katika hali hii, tutajua kwa usahihi ukubwa wa hali, kwa sababu utategemea idadi ya vikundi tutakavyochagua kwa ajili ya kudiskretisha.
  
✅ Tunaweza kutumia uingiliaji kati wa mstari kuleta thamani katika masafa fulani finiti (kwa mfano, kutoka -20 hadi 20), kisha kubadilisha nambari hizo kuwa nambari kamili kwa kuzikaribisha. Hii hutupatia udhibiti mdogo zaidi wa ukubwa wa hali, hasa ikiwa hatujui masafa halisi ya thamani za ingizo. Kwa mfano, katika hali yetu, thamani 2 kati ya 4 hazina mipaka ya juu au/ya chini, jambo linaloweza kusababisha idadi isiyo na kikomo ya hali.

Katika mfano wetu, tutatumia mbinu ya pili. Kama utakavyoona baadaye, licha ya kutokuwa na mipaka ya juu au/ya chini iliyobainishwa, thamani hizo mara chache huwa nje ya masafa finiti fulani; kwa hiyo hali zenye thamani kali sana zitakuwa nadra sana.

1. Hiki hapa kitendakazi kitakachochukua uchunguzi kutoka kwenye modeli yetu na kutoa tuple ya thamani 4 za nambari kamili: (kizuizi cha msimbo cha 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Tuchunguze pia mbinu nyingine ya kudiskretisha kwa kutumia vikundi: (kizuizi cha msimbo cha 7)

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

1. Sasa tuendeshe uigaji mfupi na kuchunguza thamani bainifu za mazingira. Jisikie huru kujaribu zote mbili, `discretize` na `discretize_bins` uone kama kuna tofauti.

    ✅ discretize_bins hurejesha nambari ya kikundi, ambayo huhesabiwa kuanzia 0. Kwa hiyo, kwa thamani za kigezo cha ingizo zilizo karibu na 0, hurejesha nambari kutoka katikati ya masafa (10). Katika discretize, hatukujali masafa ya thamani za matokeo, na kuziruhusu kuwa hasi; kwa hiyo thamani za hali hazihamishwi, na 0 hulingana na 0. (kizuizi cha msimbo cha 8)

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

    ✅ Ondoa alama ya maoni kwenye mstari unaoanza na env.render ikiwa unataka kuona jinsi mazingira yanavyotekelezwa. Vinginevyo unaweza kuyaendesha chinichini, jambo ambalo ni la haraka zaidi. Tutatumia utekelezaji huu “usioonekana” wakati wa mchakato wetu wa Q-Learning.

## Muundo wa Q-Table

Katika somo letu lililopita, hali ilikuwa jozi rahisi ya nambari kutoka 0 hadi 8, kwa hiyo ilikuwa rahisi kuwakilisha Q-Table kwa tenzori ya numpy yenye umbo la 8x8x2. Tukitumia udiskretishaji wa vikundi, ukubwa wa vekta yetu ya hali pia unajulikana, hivyo tunaweza kutumia mbinu ileile na kuwakilisha hali kwa safu yenye umbo la 20x20x10x10x2 (hapa 2 ni ukubwa wa nafasi ya vitendo, na vipimo vya kwanza vinalingana na idadi ya vikundi tulivyochagua kutumia kwa kila kigezo katika nafasi ya uchunguzi).

Hata hivyo, wakati mwingine vipimo sahihi vya nafasi ya uchunguzi havijulikani. Katika hali ya `discretize` kitendakazi, huenda tusijue kamwe kama hali yetu inabaki ndani ya mipaka fulani, kwa sababu baadhi ya thamani za awali hazina mipaka. Kwa hiyo, tutatumia mbinu tofauti kidogo na kuwakilisha Q-Table kwa kamusi. 

1. Tumia jozi *(state,action)* kama ufunguo wa kamusi, na thamani yake italingana na thamani ya ingizo la Q-Table. (kizuizi cha msimbo cha 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Hapa pia tunafafanua kitendakazi `qvalues()`, ambacho hurejesha orodha ya thamani za Q-Table kwa hali fulani, zikilingana na vitendo vyote vinavyowezekana. Ikiwa ingizo halipo kwenye Q-Table, tutarejesha 0 kama thamani chaguomsingi.

## Tuanze Q-Learning

Sasa tuko tayari kumfundisha Peter kusawazisha!

1. Kwanza, tuweke baadhi ya vigezo vya hyperparameter: (kizuizi cha msimbo cha 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Hapa, `alpha` ndiyo **kiwango cha ujifunzaji** kinachofafanua kiwango ambacho tunapaswa kurekebisha thamani za sasa za Q-Table katika kila hatua. Katika somo lililopita tulianza na 1, kisha tukapunguza `alpha` hadi thamani ndogo zaidi wakati wa mafunzo. Katika mfano huu tutakiweka kisibadilike kwa ajili ya kurahisisha, na unaweza kujaribu kurekebisha thamani za `alpha` baadaye.

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Kuboresha algoriti

Pia tunaweza kufanya maboresho mawili kwenye algoriti yetu kutoka somo lililopita:

- **Kokotoa wastani wa jumla ya zawadi**, katika idadi fulani ya uigaji. Tutachapisha maendeleo kila marudio 5000, na kukokotoa wastani wa jumla ya zawadi katika kipindi hicho. Hii ina maana kwamba tukipata zaidi ya pointi 195, tunaweza kuichukulia tatizo kuwa limetatuliwa, kwa ubora wa juu zaidi ya unaohitajika.
  
- **Kokotoa matokeo ya juu zaidi ya wastani wa jumla ya zawadi**, `Qmax`, na tutahifadhi Q-Table inayolingana na matokeo hayo. Unapoendesha mafunzo utaona kwamba wakati mwingine matokeo ya wastani wa jumla huanza kushuka, nasi tunataka kuhifadhi thamani za Q-Table zinazolingana na modeli bora zaidi iliyopatikana wakati wa mafunzo.

1. Kusanya jumla ya zawadi zote katika kila uigaji kwenye `rewards` vekta kwa ajili ya kuchora grafu baadaye. (kizuizi cha msimbo cha 11)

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

Unachoweza kugundua kutokana na matokeo hayo:

- **Karibu na lengo letu**. Tuko karibu sana kufikia lengo la kupata jumla ya zawadi 195 katika mizunguko 100 au zaidi mfululizo ya uigaji, au huenda tayari tumelifikia! Hata tukipata nambari ndogo zaidi, bado hatujui, kwa sababu tunakokotoa wastani kwa kutumia mizunguko 5000, ilhali kigezo rasmi kinahitaji mizunguko 100 tu.
  
- **Zawadi inaanza kupungua**. Wakati mwingine zawadi huanza kupungua, jambo linalomaanisha kwamba tunaweza “kuharibu” thamani ambazo tayari zimejifunzwa kwenye Q-Table kwa kuzibadilisha na thamani zinazofanya hali kuwa mbaya zaidi.

Jambo hili huonekana wazi zaidi tukichora grafu ya maendeleo ya mafunzo.

## Kuchora Grafu ya Maendeleo ya Mafunzo

Wakati wa mafunzo, tumekusanya thamani ya jumla ya zawadi katika kila marudio kwenye `rewards` vekta. Hivi ndivyo inavyoonekana tunapoichora dhidi ya nambari ya marudio:

```python
plt.plot(rewards)
```

![maendeleo ghafi](../../../../translated_images/sw/train_progress_raw.2adfdf2daea09c59.webp)

Kutokana na grafu hii, haiwezekani kubaini chochote, kwa sababu kutokana na hali ya mchakato wa mafunzo wa kistokastiki, urefu wa vipindi vya mafunzo hutofautiana sana. Ili grafu hii iwe na maana zaidi, tunaweza kukokotoa **wastani unaoendelea** katika mfululizo wa majaribio, tuseme 100. Hili linaweza kufanywa kwa urahisi kwa kutumia `np.convolve`: (kizuizi cha msimbo cha 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![maendeleo ya mafunzo](../../../../translated_images/sw/train_progress_runav.c71694a8fa9ab359.webp)

## Kubadilisha hyperparameter

Ili kufanya ujifunzaji uwe thabiti zaidi, ni vyema kurekebisha baadhi ya hyperparameter zetu wakati wa mafunzo. Hasa:

- **Kwa kiwango cha ujifunzaji**, `alpha`, tunaweza kuanza na thamani zilizo karibu na 1, kisha kuendelea kupunguza kigezo hicho. Baada ya muda, tutapata thamani nzuri za uwezekano kwenye Q-Table, kwa hiyo tunapaswa kuzirekebisha kidogo badala ya kuzifuta kabisa na kuweka thamani mpya.

- **Ongeza epsilon**. Huenda tukataka kuongeza `epsilon` polepole, ili kuchunguza kidogo na kutumia zaidi maarifa tuliyopata. Pengine ni vyema kuanza na thamani ndogo ya `epsilon`, kisha kuipandisha hadi karibu na 1.

> **Kazi ya 1**: Jaribu thamani mbalimbali za hyperparameter uone kama unaweza kupata jumla ya zawadi kubwa zaidi. Je, unapata zaidi ya 195?

> **Kazi ya 2**: Ili kutatua tatizo rasmi, unahitaji kupata wastani wa zawadi 195 katika majaribio 100 mfululizo. Pima hilo wakati wa mafunzo na uhakikishe kuwa umetatua tatizo rasmi!

## Kuona matokeo yakifanya kazi

Itapendeza kuona jinsi modeli iliyofunzwa inavyotenda. Tuendeshe uigaji na tufuate mkakati uleule wa kuchagua vitendo kama wakati wa mafunzo, tukichagua kulingana na usambazaji wa uwezekano katika Q-Table: (kizuizi cha msimbo 13)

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

Unapaswa kuona kitu kama hiki:

![gari la CartPole linalosawazika](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Changamoto

> **Kazi ya 3**: Hapa, tulikuwa tukitumia nakala ya mwisho ya Q-Table, ambayo huenda isiwe bora zaidi. Kumbuka kwamba tumehifadhi Q-Table iliyofanya vizuri zaidi kwenye `Qbest` kigezo! Jaribu mfano uleule ukitumia Q-Table iliyofanya vizuri zaidi kwa kunakili `Qbest` hadi `Q` na uone kama unatambua tofauti.

> **Kazi ya 4**: Hapa hatukuchagua kitendo bora zaidi katika kila hatua, bali tulichagua kulingana na usambazaji wa uwezekano unaolingana. Je, ingekuwa na maana zaidi kuchagua kila mara kitendo bora zaidi, chenye thamani ya juu zaidi katika Q-Table? Hili linaweza kufanywa kwa kutumia `np.argmax` chaguo la kukokotoa ili kupata nambari ya kitendo inayolingana na thamani ya juu zaidi katika Q-Table. Tekeleza mkakati huu na uone kama unaboresha usawazishaji.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Kazi ya kufanya
[Funza gari la mlimani](assignment.md)

## Hitimisho

Sasa tumejifunza jinsi ya kuwafunza mawakala ili wapate matokeo mazuri kwa kuwapa tu chaguo za zawadi zinazofafanua hali inayotakiwa ya mchezo, na kwa kuwapa fursa ya kuchunguza kwa akili nafasi ya utafutaji. Tumetumia kwa mafanikio algoriti ya Q-Learning katika mazingira ya hali bainifu na endelevu, lakini yenye vitendo bainifu.

Ni muhimu pia kuchunguza hali ambapo nafasi ya vitendo pia ni endelevu, na nafasi ya uchunguzi ni changamano zaidi, kama vile picha kutoka kwenye skrini ya mchezo wa Atari. Katika matatizo hayo mara nyingi tunahitaji kutumia mbinu zenye nguvu zaidi za ujifunzaji wa mashine, kama vile mitandao ya neva, ili kupata matokeo mazuri. Mada hizo za hali ya juu zaidi zitajadiliwa katika kozi yetu ijayo ya hali ya juu zaidi ya AI.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->