# Jenga modeli ya urejeshi kwa kutumia Scikit-learn: njia nne za urejeshi

## Dokezo kwa Wanaoanza

Urejeshi wa mstari hutumiwa tunapotaka kutabiri **thamani ya nambari** (kwa mfano, bei ya nyumba, halijoto, au mauzo).
Hufanya kazi kwa kutafuta mstari ulionyooka unaowakilisha vyema uhusiano kati ya vipengele vya ingizo na matokeo.

Katika somo hili, tunalenga kuelewa dhana kabla ya kuchunguza mbinu za hali ya juu zaidi za urejeshi.
![Infografia ya urejeshi wa mstari dhidi ya urejeshi wa polinomia](../../../../translated_images/sw/linear-polynomial.5523c7cb6576ccab.webp)
> Infografia imetengenezwa na [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Utangulizi 

Kufikia sasa umechunguza maana ya urejeshi kwa kutumia data ya sampuli iliyokusanywa kutoka kwenye seti ya data ya bei za maboga tutakayotumia katika somo hili lote. Pia umeitazama kwa kutumia Matplotlib.

Sasa uko tayari kuchunguza kwa kina zaidi urejeshi katika ML. Ingawa uonyeshaji wa data hukuwezesha kuielewa, nguvu halisi ya Kujifunza kwa Mashine hutokana na _kufunza modeli_. Modeli hufunzwa kwa kutumia data ya kihistoria ili kunasa kiotomatiki utegemeano wa data, na hukuwezesha kutabiri matokeo ya data mpya ambayo modeli haijawahi kuiona.

Katika somo hili, utajifunza zaidi kuhusu aina mbili za urejeshi: _urejeshi wa msingi wa mstari_ na _urejeshi wa polinomia_, pamoja na baadhi ya hisabati iliyo msingi wa mbinu hizi. Modeli hizo zitatuwezesha kutabiri bei za maboga kulingana na data tofauti za ingizo. 

[![ML kwa wanaoanza - Kuelewa Urejeshi wa Mstari](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu urejeshi wa mstari.

> Katika mtaala huu wote, tunadhania kuwa una maarifa machache ya hisabati, na tunalenga kuufanya upatikane kwa wanafunzi wanaotoka katika nyanja nyingine, kwa hiyo angalia madokezo, sehemu za 🧮, michoro na zana nyingine za kujifunzia zitakazokusaidia kuelewa.

### Sharti la awali

Kufikia sasa unapaswa kuwa unaifahamu muundo wa data ya maboga tunayoichunguza. Unaweza kuipata ikiwa tayari imepakiwa na kusafishwa mapema katika faili ya somo hili ya _notebook.ipynb_ . Katika faili hilo, bei ya maboga imeonyeshwa kwa kila busheli katika fremu mpya ya data. Hakikisha unaweza kuendesha daftari hizi katika kernels ndani ya Visual Studio Code.

### Maandalizi

Kama ukumbusho, unapakia data hii ili kuiuliza maswali. 

- Ni wakati gani unaofaa zaidi kununua maboga? 
- Ninaweza kutarajia kulipa bei gani kwa kifurushi cha maboga madogo?
- Je, niy anunue katika vikapu vya nusu busheli au kwenye sanduku la busheli 1 1/9?
Tuendelee kuchunguza data hii.

Katika somo lililotangulia, uliunda fremu ya data ya Pandas na kuijaza kwa sehemu ya seti asilia ya data, huku ukisanifisha bei kwa kila busheli. Hata hivyo, kwa kufanya hivyo uliweza kukusanya takribani pointi 400 pekee, na za miezi ya vuli pekee. 

Tazama data tuliyopakia mapema katika daftari linaloambatana na somo hili. Data imepakiwa mapema na mchoro wa awali wa nukta umetengenezwa kuonyesha data ya mwezi. Huenda tunaweza kupata maelezo zaidi kuhusu asili ya data kwa kuisafisha zaidi.

## Mstari wa urejeshi wa mstari

Kama ulivyojifunza katika Somo la 1, lengo la zoezi la urejeshi wa mstari ni kuweza kuchora mstari ili:

- **Kuonyesha uhusiano wa vigeu**. Kuonyesha uhusiano kati ya vigeu
- **Kufanya utabiri**. Kutabiri kwa usahihi mahali ambapo nukta mpya ya data ingeangukia kulingana na mstari huo. 
 
Ni kawaida kwa **Urejeshi wa Mraba Ndogo Zaidi** kuchora aina hii ya mstari. Neno "Mraba Ndogo Zaidi" linarejelea mchakato wa kupunguza jumla ya hitilafu katika modeli yetu. Kwa kila nukta ya data, tunapima umbali wa wima (unaoitwa salio) kati ya nukta halisi na mstari wetu wa urejeshi.  

Tunazidisha umbali huu kwa mraba kwa sababu kuu mbili:  

1. **Ukubwa badala ya Mwelekeo:** Tunataka kuchukulia hitilafu ya -5 sawa na hitilafu ya +5. Kuweka thamani kwenye mraba huzifanya zote kuwa chanya.  

2. **Kuadhibu Thamani Zilizopitiliza:** Kuweka thamani kwenye mraba huipa hitilafu kubwa uzito zaidi, na kulazimisha mstari kukaa karibu zaidi na nukta zilizo mbali.  

Kisha tunajumlisha thamani hizi zote zilizowekwa kwenye mraba. Lengo letu ni kutafuta mstari mahususi ambao jumla hii ya mwisho ni ndogo kabisa (thamani ndogo zaidi inayowezekana)—ndiyo maana ya jina "Mraba Ndogo Zaidi".  

> **🧮 Nionyeshe hisabati** 
> 
> Mstari huu, unaoitwa _mstari unaolingana vyema zaidi_ unaweza kuonyeshwa kwa [mlinganyo](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` ni 'kigeu elezi'. `Y` ni 'kigeu tegemezi'. Mteremko wa mstari ni `b` na `a` ni sehemu ya kukatiza mhimili y, inayorejelea thamani ya `Y` wakati `X = 0`. 
>
>![hesabu mteremko](../../../../translated_images/sw/slope.f3c9d5910ddbfcf9.webp)
>
> Kwanza, hesabu mteremko `b`. Infografia imetengenezwa na [Jen Looper](https://twitter.com/jenlooper)
>
> Kwa maneno mengine, tukirejelea swali la awali kuhusu data yetu ya maboga: "tabiri bei ya boga kwa kila busheli kulingana na mwezi", `X` ingerejelea bei na `Y` ingerejelea mwezi wa mauzo. 
>
>![kamilisha mlinganyo](../../../../translated_images/sw/calculation.a209813050a1ddb1.webp)
>
> Hesabu thamani ya Y. Ikiwa unalipa takribani $4, basi lazima iwe Aprili! Infografia imetengenezwa na [Jen Looper](https://twitter.com/jenlooper)
>
> Hisabati inayohesabu mstari lazima ionyeshe mteremko wa mstari, ambao pia hutegemea sehemu ya kukatiza, au mahali ambapo `Y` ipo wakati `X = 0`.
>
> Unaweza kuona mbinu ya kukokotoa thamani hizi kwenye tovuti ya [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Pia tembelea [kikokotoo hiki cha Mraba Ndogo Zaidi](https://www.mathsisfun.com/data/least-squares-calculator.html) ili kuona jinsi thamani za nambari zinavyoathiri mstari.

## Uhusiano

Neno jingine la kuelewa ni **Kigawo cha Uhusiano** kati ya vigeu X na Y vilivyotolewa. Kwa kutumia mchoro wa nukta, unaweza kuonyesha kigawo hiki kwa haraka. Mchoro wenye nukta za data zilizotawanyika katika mstari nadhifu una uhusiano mkubwa, lakini mchoro wenye nukta zilizotawanyika kila mahali kati ya X na Y una uhusiano mdogo.

Modeli nzuri ya urejeshi wa mstari itakuwa na (karibu zaidi na 1 kuliko 0) Kigawo cha Uhusiano kwa kutumia mbinu ya Urejeshi wa Mraba Ndogo Zaidi yenye mstari wa urejeshi.

✅ Endesha daftari linaloambatana na somo hili na uangalie mchoro wa nukta wa Mwezi dhidi ya Bei. Kwa mtazamo wako wa mchoro huo, je, data inayohusisha Mwezi na Bei kwa mauzo ya maboga inaonekana kuwa na uhusiano mkubwa au mdogo? Je, hilo hubadilika ukitumia kipimo cha kina zaidi badala ya `Month`, kwa mfano *siku ya mwaka* (yaani idadi ya siku tangu mwanzo wa mwaka)?

Katika msimbo ulio hapa chini, tutadhania kuwa tumesafisha data na kupata fremu ya data inayoitwa `new_pumpkins`, inayofanana na ifuatayo:

Kitambulisho | Mwezi | SikuYaMwaka | Aina | Jiji | Kifurushi | Bei ya Chini | Bei ya Juu | Bei
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | AINA YA PIE | BALTIMORE | 1 1/katoni za busheli 9 | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | AINA YA PIE | BALTIMORE | 1 1/katoni za busheli 9 | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | AINA YA PIE | BALTIMORE | 1 1/katoni za busheli 9 | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | AINA YA PIE | BALTIMORE | 1 1/katoni za busheli 9 | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | AINA YA PIE | BALTIMORE | 1 1/katoni za busheli 9 | 15.0 | 15.0 | 13.636364

> Msimbo wa kusafisha data unapatikana katika [`notebook.ipynb`](notebook.ipynb). Tumefanya hatua zilezile za usafishaji kama katika somo lililotangulia, na tumekokotoa `DayOfYear` safu kwa kutumia usemi ufuatao: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Sasa kwa kuwa umeelewa hisabati iliyo msingi wa urejeshi wa mstari, hebu tuunde modeli ya Urejeshi ili kuona kama tunaweza kutabiri ni kifurushi gani cha maboga kitakachokuwa na bei nzuri zaidi. Mtu anayenunua maboga kwa ajili ya shamba la maboga la sikukuu anaweza kutaka taarifa hii ili aweze kupanga vyema ununuzi wa vifurushi vya maboga kwa ajili ya shamba hilo.

## Kutafuta Uhusiano

[![ML kwa wanaoanza - Kutafuta Uhusiano: Ufunguo wa Urejeshi wa Mstari](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu uhusiano.

Huenda umeona katika somo lililotangulia kuwa bei ya wastani kwa miezi tofauti inaonekana hivi:

<img alt="Average price by month" src="../../../../translated_images/sw/barchart.a833ea9194346d76.webp" width="50%"/>

Hili linadokeza kwamba kunaweza kuwa na uhusiano fulani, na tunaweza kujaribu kufunza modeli ya urejeshi wa mstari ili kutabiri uhusiano kati ya `Month` na `Price`, au kati ya `DayOfYear` na `Price`. Huu hapa mchoro wa nukta unaoonyesha uhusiano wa pili:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sw/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Hebu tuone kama kuna uhusiano kwa kutumia `corr` kazi:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Inaonekana uhusiano ni mdogo sana, -0.15 kwa kutumia `Month` na -0.17 kwa kutumia `DayOfYear`, lakini huenda kuna uhusiano mwingine muhimu. Inaonekana kuna makundi tofauti ya bei yanayolingana na aina tofauti za maboga. Ili kuthibitisha dhana hii, hebu tuchore kila kategoria ya boga kwa kutumia rangi tofauti. Kwa kupitisha kigezo cha `ax` kwenye `scatter` kazi ya kuchora, tunaweza kuchora nukta zote kwenye grafu moja:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sw/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Uchunguzi wetu unaonyesha kuwa aina ina athari kubwa zaidi kwa bei ya jumla kuliko tarehe halisi ya mauzo. Tunaweza kuona hili kwa kutumia grafu ya pau:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/sw/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Kwa sasa tuzingatie aina moja tu ya boga, 'aina ya pie', na tuone athari ya tarehe kwa bei:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sw/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Tukikokotoa sasa uhusiano kati ya `Price` na `DayOfYear` kwa kutumia kazi ya `corr` , tutapata kitu kama `-0.27` —ambayo ina maana kuwa kufunza modeli ya utabiri kuna mantiki.

> Kabla ya kufunza modeli ya urejeshi wa mstari, ni muhimu kuhakikisha kuwa data yetu ni safi. Urejeshi wa mstari haufanyi kazi vizuri kukiwa na thamani zinazokosekana, kwa hiyo ni busara kuondoa visanduku vyote tupu:

```python
pie_pumpkins.dropna(inplace=True)
pie_pumpkins.info()
```

Mbinu nyingine ni kujaza thamani hizo tupu kwa kutumia thamani za wastani kutoka kwenye safu husika.

## Urejeshi Rahisi wa Mstari

[![ML kwa wanaoanza - Urejeshi wa Mstari na wa Polinomia kwa kutumia Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu urejeshi wa mstari na wa polinomia.

Ili kufunza modeli yetu ya Urejeshi wa Mstari, tutatumia maktaba ya **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Tunaanza kwa kutenganisha thamani za ingizo (vipengele) na matokeo yanayotarajiwa (lebo) katika safu tofauti za numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Kumbuka kwamba ilitubidi kutekeleza `reshape` kwenye data ya ingizo ili kifurushi cha Urejeshi wa Mstari kiielewe ipasavyo. Urejeshi wa Mstari hutegemea safu ya 2D kama ingizo, ambapo kila mstari wa safu hiyo unalingana na vekta ya vipengele vya ingizo. Kwa kuwa katika hali yetu tuna ingizo moja tu, tunahitaji safu yenye umbo la N&times;1, ambapo N ni ukubwa wa seti ya data.

Kisha tunahitaji kugawa data katika seti za mafunzo na majaribio, ili tuweze kuthibitisha modeli yetu baada ya kuifunza:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Hatimaye, kufunza modeli halisi ya Urejeshi wa Mstari kunahitaji mistari miwili tu ya msimbo. Tunafafanua kitu cha `LinearRegression` , kisha tunakitosheleza kwa data yetu kwa kutumia mbinu ya `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Kipengee `LinearRegression` baada ya `fit`-ting kina vigawo vyote vya urejeshi, ambavyo vinaweza kufikiwa kwa kutumia `.coef_` sifa. Kwa upande wetu, kuna kigawo kimoja tu, ambacho kinapaswa kuwa karibu na `-0.017`. Hii inamaanisha kuwa bei zinaonekana kushuka kidogo kadiri muda unavyopita, lakini si sana—takriban senti 2 kwa siku. Tunaweza pia kufikia sehemu ya makutano ya urejeshi na mhimili wa Y kwa kutumia `lin_reg.intercept_` - itakuwa karibu na `21` kwa upande wetu, ikionyesha bei mwanzoni mwa mwaka.

Ili kuona jinsi modeli yetu ilivyo sahihi, tunaweza kutabiri bei katika mkusanyiko wa data ya majaribio, kisha kupima jinsi utabiri wetu ulivyo karibu na thamani zilizotarajiwa. Hili linaweza kufanywa kwa kutumia kosa la wastani wa mizizi ya mraba (RMSE) vipimo, ambacho ni mzizi wa wastani wa tofauti zote zilizowekwa mraba kati ya thamani zilizotarajiwa na zilizotabiriwa.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Kosa letu linaonekana kuwa takriban pointi 2, ambayo ni ~17%. Si nzuri sana. Kiashiria kingine cha ubora wa modeli ni **mgawo wa uamuzi**, ambao unaweza kupatikana hivi:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Thamani ikiwa 0, inamaanisha kuwa modeli haizingatii data ya ingizo, na hufanya kazi kama *kitabiri cha mstari kilicho kibaya zaidi*, ambacho ni wastani tu wa matokeo. Thamani ya 1 inamaanisha kuwa tunaweza kutabiri kikamilifu matokeo yote yaliyotarajiwa. Kwa upande wetu, mgawo ni takriban 0.06, ambao ni wa chini kabisa.

Tunaweza pia kuchora data ya majaribio pamoja na mstari wa urejeshi ili kuona vizuri zaidi jinsi urejeshi unavyofanya kazi katika hali yetu:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sw/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Urejeshi wa Polinomia

Aina nyingine ya Urejeshi wa Mstari ni Urejeshi wa Polinomia. Ingawa wakati mwingine kuna uhusiano wa mstari kati ya vigeu—kadiri boga linavyokuwa kubwa kwa ujazo, ndivyo bei inavyokuwa juu—wakati mwingine mahusiano haya hayawezi kuwakilishwa kwa kutumia bapa au mstari ulionyooka. 

✅ Hapa kuna [mifano mingine](https://online.stat.psu.edu/stat501/lesson/9/9.8) ya data ambayo inaweza kufaa kwa Urejeshi wa Polinomia

Tazama tena uhusiano kati ya Tarehe na Bei. Je, mchoro huu wa mtawanyiko unaonekana kana kwamba lazima uchanganuliwe kwa kutumia mstari ulionyooka? Je, bei haziwezi kubadilika-badilika? Katika hali hii, unaweza kujaribu urejeshi wa polinomia.

✅ Polinomia ni misemo ya kihisabati inayoweza kuwa na kigeu kimoja au zaidi pamoja na vigawo

Urejeshi wa polinomia huchora mstari uliopinda ili kuendana vyema na data isiyo ya mstari. Kwa upande wetu, tukijumuisha kigeu cha mraba `DayOfYear` kwenye data ya ingizo, tunapaswa kuweza kuendana na data yetu kwa kutumia mkunjo wa parabola, ambao utakuwa na thamani ya chini kabisa katika sehemu fulani ya mwaka.

Scikit-learn ina [API ya pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) inayofaa kwa kuunganisha hatua mbalimbali za uchakataji wa data. A **pipeline** ni mfuatano wa **wakadiriaji**. Kwa upande wetu, tutaunda pipeline ambayo kwanza huongeza vipengele vya polinomia kwenye modeli yetu, kisha hufunza urejeshi:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Kutumia `PolynomialFeatures(2)` kunamaanisha kuwa tutajumuisha polinomia zote za daraja la pili kutoka kwenye data ya ingizo. Kwa upande wetu, hii itamaanisha tu `DayOfYear`<sup>2</sup>, lakini tukipewa vigeu viwili vya ingizo X na Y, hii itaongeza X<sup>2</sup>, XY na Y<sup>2</sup>. Tunaweza pia kutumia polinomia za daraja la juu zaidi tukitaka.

Pipelines zinaweza kutumiwa kwa namna ileile kama kitu asilia cha `LinearRegression` , yaani, tunaweza `fit` pipeline, kisha kutumia `predict` kupata matokeo ya utabiri:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Ili kuchora mkunjo laini wa makadirio, tunatumia `np.linspace` kuunda masafa sawia ya thamani za ingizo, badala ya kuchora moja kwa moja kwa kutumia data ya majaribio isiyopangwa (ambayo ingetoa mstari wa zigizaga):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Huu hapa mchoro unaoonyesha data ya majaribio na mkunjo wa makadirio:

<img alt="Polynomial regression" src="../../../../translated_images/sw/poly-results.ee587348f0f1f60b.webp" width="50%" />

Kwa kutumia Urejeshi wa Polinomia, tunaweza kupata RMSE iliyo chini kidogo na mgawo wa uamuzi ulio juu zaidi, lakini tofauti si kubwa. Tunahitaji kuzingatia vipengele vingine!

> Unaweza kuona kuwa bei za chini kabisa za maboga huzingatiwa mahali fulani karibu na Halloween. Unaweza kueleza hili vipi? 

🎃 Hongera, umetengeneza modeli inayoweza kusaidia kutabiri bei ya maboga ya kutengeneza pai. Huenda unaweza kurudia utaratibu uleule kwa aina zote za maboga, lakini hilo litachukua muda mwingi. Sasa tujifunze jinsi ya kuzingatia aina ya boga katika modeli yetu!

## Vipengele vya Kategoria

Katika ulimwengu bora, tunataka kuweza kutabiri bei za aina mbalimbali za maboga kwa kutumia modeli ileile. Hata hivyo, safu ya `Variety` ni tofauti kwa kiasi fulani na safu kama `Month`, kwa sababu ina thamani zisizo za nambari. Safu za aina hii huitwa **za kategoria**.

[![ML kwa wanaoanza - Utabiri wa Vipengele vya Kategoria kwa kutumia Urejeshi wa Mstari](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu kutumia vipengele vya kategoria.

Hapa unaweza kuona jinsi bei ya wastani inavyotegemea aina:

<img alt="Average price by variety" src="../../../../translated_images/sw/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Ili kuzingatia aina, kwanza tunahitaji kuibadilisha kuwa umbo la nambari, au **kuisimba** . Kuna njia kadhaa tunazoweza kutumia kufanya hivyo:

* Rahisi **usimbaji wa nambari** utaunda jedwali la aina mbalimbali, kisha kubadilisha jina la aina kuwa faharasa katika jedwali hilo. Hili si wazo bora kwa urejeshi wa mstari, kwa sababu urejeshi wa mstari hutumia thamani halisi ya nambari ya faharasa na kuiongeza kwenye matokeo baada ya kuizidisha kwa kigawo fulani. Kwa upande wetu, uhusiano kati ya nambari ya faharasa na bei si wa mstari kabisa, hata tukihakikisha kuwa faharasa zimepangwa kwa namna fulani.
* **Usimbaji wa one-hot** utabadilisha safu ya `Variety` kuwa safu 4 tofauti, moja kwa kila aina. Kila safu itakuwa na `1` ikiwa safu husika ni ya aina fulani, na `0` vinginevyo. Hii inamaanisha kuwa kutakuwa na vigawo vinne katika urejeshi wa mstari, kimoja kwa kila aina ya boga, vinavyowakilisha “bei ya kuanzia” (au tuseme “bei ya ziada”) kwa aina hiyo mahususi.

Msimbo ulio hapa chini unaonyesha jinsi tunavyoweza kutumia usimbaji wa one-hot kwa aina:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 KITAMBULISHI | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Ili kufunza urejeshi wa mstari kwa kutumia aina iliyosimbwa kwa one-hot kama ingizo, tunahitaji tu kuanzisha `X` na `y` data kwa usahihi:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Sehemu iliyobaki ya msimbo ni ileile tuliyotumia hapo juu kufunza Urejeshi wa Mstari. Ukiijaribu, utaona kuwa kosa la wastani wa mraba ni takriban lilelile, lakini tunapata mgawo wa uamuzi ulio juu zaidi (~77%). Ili kupata utabiri sahihi zaidi, tunaweza kuzingatia vipengele zaidi vya kategoria pamoja na vipengele vya nambari, kama vile `Month` au `DayOfYear`. Ili kupata safu moja kubwa ya vipengele, tunaweza kutumia `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Hapa pia tunazingatia `City` na `Package` aina, na kupata RMSE ya 2.84 (10.5%), na mgawo wa uamuzi wa 0.94!

## Kuyakusanya yote pamoja

Ili kutengeneza modeli bora zaidi, tunaweza kutumia data iliyounganishwa ya (kategoria iliyosimbwa kwa one-hot + nambari) kutoka kwenye mfano ulio hapo juu pamoja na Urejeshi wa Polinomia. Huu hapa msimbo kamili kwa urahisi wako:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Hii inapaswa kutupatia mgawo bora zaidi wa uamuzi wa karibu 97%, na RMSE=2.23 (~kosa la utabiri la 8%).

| Modeli | RMSE | Mgawo wa uamuzi |
|-------|-----|---------------|
| `DayOfYear` Mstari | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomia | 2.73 (17.0%) | 0.08 |
| `Variety` Mstari | 5.24 (19.7%) | 0.77 |
| Vipengele vyote - Mstari | 2.84 (10.5%) | 0.94 |
| Vipengele vyote - Polinomia | 2.23 (8.25%) | 0.97 |

🏆 Hongera! Umetengeneza modeli nne za Urejeshi katika somo moja, na kuboresha ubora wa modeli hadi 97%. Katika sehemu ya mwisho kuhusu Urejeshi, utajifunza kuhusu Urejeshi wa Logistiki ili kubaini kategoria. 

---
## 🚀Changamoto

Jaribu vigeu kadhaa tofauti kwenye daftari hili ili kuona jinsi uhusiano unavyolingana na usahihi wa modeli.

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Mapitio na Kujisomea

Katika somo hili tulijifunza kuhusu Urejeshi wa Mstari. Kuna aina nyingine muhimu za Urejeshi. Soma kuhusu mbinu za Stepwise, Ridge, Lasso na Elasticnet. Kozi nzuri ya kujifunza zaidi ni [Kozi ya Stanford ya Kujifunza Takwimu](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Kazi ya kufanya 

[Tengeneza Modeli](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->