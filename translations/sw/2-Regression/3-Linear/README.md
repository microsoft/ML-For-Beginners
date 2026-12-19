# Jenga modeli ya urejeshi kwa kutumia Scikit-learn: urejeshi kwa njia nne

## Dokezo kwa wanaoanza

Urejeshi wa mstari hutumika tunapotaka kutabiri **thamani ya nambari** (kwa mfano, bei ya nyumba, halijoto au mauzo).
Hufanya kazi kwa kutafuta mstari ulionyooka unaowakilisha vizuri zaidi uhusiano kati ya vipengele vya ingizo na matokeo.

Katika somo hili, tutazingatia kuelewa dhana kabla ya kuchunguza mbinu za urejeshi zilizo za kina zaidi.
![Infografiki ya urejeshi wa mstari dhidi ya urejeshi wa polinomia](../../../../translated_images/sw/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiki na [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Utangulizi 

Kufikia sasa umechunguza urejeshi ni nini kwa kutumia sampuli ya data iliyokusanywa kutoka kwenye mkusanyiko wa data wa bei za maboga ambao tutatumia katika somo hili lote. Pia umeuonyesha kwa taswira ukitumia Matplotlib.

Sasa uko tayari kuchunguza kwa kina zaidi urejeshi katika ML. Ingawa uwasilishaji wa data kwa taswira hukuwezesha kuelewa data, nguvu halisi ya Machine Learning hutokana na _kufunza modeli_. Modeli hufunzwa kwa kutumia data ya kihistoria ili kunasa kiotomatiki utegemeano wa data, na hukuwezesha kutabiri matokeo ya data mpya ambayo modeli haijawahi kuona hapo awali.

Katika somo hili, utajifunza zaidi kuhusu aina mbili za urejeshi: _urejeshi msingi wa mstari_ na _urejeshi wa polinomia_, pamoja na baadhi ya hesabu zinazoeleza mbinu hizi. Modeli hizo zitatuwezesha kutabiri bei za maboga kulingana na data tofauti za ingizo. 

[![ML kwa wanaoanza - Kuelewa Urejeshi wa Mstari](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu urejeshi wa mstari.

> Katika mtaala huu wote, tunadhania kuwa una ujuzi mdogo wa hisabati, na tunajitahidi kuufanya ufikike kwa wanafunzi kutoka fani nyingine. Kwa hiyo, angalia madokezo, sehemu za 🧮, michoro na zana nyingine za kujifunzia zitakazosaidia kuelewa.

### Sharti la awali

Kufikia sasa unapaswa kuwa unaifahamu muundo wa data ya maboga tunayochunguza. Unaweza kuipata ikiwa tayari imepakiwa na kusafishwa mapema katika faili ya somo hili _notebook.ipynb_ . Katika faili hilo, bei ya boga inaonyeshwa kwa kila busheli katika fremu mpya ya data. Hakikisha unaweza kuendesha madaftari haya katika kernel za Visual Studio Code.

### Maandalizi

Kama ukumbusho, unapakia data hii ili kuiuliza maswali. 

- Ni wakati gani mzuri zaidi wa kununua maboga? 
- Ninaweza kutarajia kulipa bei gani kwa sanduku la maboga madogo?
- Je, ninunue kwenye vikapu vya nusu busheli au kwenye masanduku ya busheli 1 1/9?
Tuendelee kuchunguza data hii.

Katika somo lililotangulia, uliunda fremu ya data ya Pandas na kuijaza kwa sehemu ya mkusanyiko asilia wa data, huku ukisanifisha bei kwa kila busheli. Hata hivyo, kwa kufanya hivyo uliweza kukusanya takribani pointi 400 pekee, na za miezi ya vuli tu. 

Angalia data tuliyopakia mapema katika daftari linaloandamana na somo hili. Data imepakiwa mapema na mchoro wa awali wa mtawanyiko umechorwa ili kuonyesha data ya mwezi. Labda tunaweza kupata maelezo zaidi kuhusu asili ya data kwa kuisafisha zaidi.

## Mstari wa urejeshi wa mstari

Kama ulivyojifunza katika Somo la 1, lengo la zoezi la urejeshi wa mstari ni kuweza kuchora mstari ili:

- **Kuonyesha uhusiano kati ya vigeu**. Kuonyesha uhusiano kati ya vigeu
- **Kutabiri**. Kutabiri kwa usahihi mahali ambapo nukta mpya ya data ingeangukia kuhusiana na mstari huo. 
 
Ni kawaida kwa **Urejeshi wa Mraba Mdogo Zaidi** kuchora aina hii ya mstari. Neno "Mraba Mdogo Zaidi" linarejelea mchakato wa kupunguza jumla ya hitilafu katika modeli yetu. Kwa kila nukta ya data, tunapima umbali wa wima (unaoitwa salio) kati ya nukta halisi na mstari wetu wa urejeshi.  

Tunapandisha umbali huu kwenye mraba kwa sababu kuu mbili:  

1. **Ukubwa badala ya Mwelekeo:** Tunataka kuchukulia hitilafu ya -5 sawa na hitilafu ya +5. Kupandisha kwenye mraba hufanya thamani zote ziwe chanya.  

2. **Kuadhibu Thamani Zilizotoka Sana:** Kupandisha kwenye mraba huipa hitilafu kubwa uzito zaidi, na hivyo kuulazimisha mstari kukaa karibu zaidi na nukta zilizo mbali.  

Kisha tunajumlisha thamani hizi zote zilizopandishwa kwenye mraba. Lengo letu ni kupata mstari mahususi ambao jumla hii ya mwisho ni ndogo zaidi (thamani ndogo zaidi inayowezekana)—ndiyo maana ya jina "Mraba Mdogo Zaidi".  

> **🧮 Nionyeshe hesabu** 
> 
> Mstari huu, unaoitwa _mstari unaolingana vizuri zaidi_ unaweza kuwakilishwa kwa kutumia [milinganyo:](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` ni 'kigeu elezi'. `Y` ni 'kigeu tegemezi'. Mwinamo wa mstari ni `b` na `a` ni sehemu ya kukatiza mhimili y, inayorejelea thamani ya `Y` wakati `X = 0`. 
>
>![kokotoa mwinamo](../../../../translated_images/sw/slope.f3c9d5910ddbfcf9.webp)
>
> Kwanza, kokotoa mwinamo `b`. Infografiki na [Jen Looper](https://twitter.com/jenlooper)
>
> Kwa maneno mengine, tukirejelea swali la awali kuhusu data yetu ya maboga: "kutabiri bei ya boga kwa kila busheli kulingana na mwezi", `X` ingerejelea bei na `Y` ingerejelea mwezi wa mauzo. 
>
>![kamilisha mlinganyo](../../../../translated_images/sw/calculation.a209813050a1ddb1.webp)
>
> Kokotoa thamani ya Y. Ikiwa unalipa takribani $4, basi lazima uwe Aprili! Infografiki na [Jen Looper](https://twitter.com/jenlooper)
>
> Hesabu inayokokotoa mstari lazima ionyeshe mwinamo wa mstari, ambao pia hutegemea sehemu ya kukatiza, au mahali ambapo `Y` ipo wakati `X = 0`.
>
> Unaweza kuona mbinu ya kukokotoa thamani hizi kwenye tovuti ya [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Pia tembelea [kikokotoo hiki cha Mraba Mdogo Zaidi](https://www.mathsisfun.com/data/least-squares-calculator.html) ili kuona jinsi thamani za nambari zinavyoathiri mstari.

## Uhusiano

Neno jingine la kuelewa ni **Kigawo cha Uhusiano** kati ya vigeu X na Y vilivyotolewa. Kwa kutumia mchoro wa mtawanyiko, unaweza kuona kigawo hiki kwa haraka. Mchoro wenye nukta za data zilizotawanyika katika mstari nadhifu una uhusiano mkubwa, lakini mchoro wenye nukta za data zilizotawanyika kila mahali kati ya X na Y una uhusiano mdogo.

Modeli nzuri ya urejeshi wa mstari itakuwa na (karibu zaidi na 1 kuliko 0) Kigawo cha Uhusiano kwa kutumia mbinu ya Urejeshi wa Mraba Mdogo Zaidi pamoja na mstari wa urejeshi.

✅ Endesha daftari linaloandamana na somo hili na uangalie mchoro wa mtawanyiko wa Mwezi dhidi ya Bei. Kwa tafsiri yako ya mchoro wa mtawanyiko, je, data inayohusisha Mwezi na Bei kwa mauzo ya maboga inaonekana kuwa na uhusiano mkubwa au mdogo? Je, hilo hubadilika ukitumia kipimo chenye undani zaidi badala ya `Month`, kwa mfano, *siku ya mwaka* (yaani idadi ya siku tangu mwanzo wa mwaka)?

Katika msimbo ulio hapa chini, tutadhania kuwa tumesafisha data na kupata fremu ya data inayoitwa `new_pumpkins`, inayofanana na ifuatayo:

Kitambulisho | Mwezi | SikuYaMwaka | Aina | Jiji | Kifurushi | Bei ya Chini | Bei ya Juu | Bei
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Msimbo wa kusafisha data unapatikana katika [`notebook.ipynb`](notebook.ipynb). Tumetekeleza hatua zilezile za usafishaji kama katika somo lililotangulia, na tumekokotoa `DayOfYear` safu kwa kutumia usemi ufuatao: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Sasa kwa kuwa unaelewa hesabu zilizo nyuma ya urejeshi wa mstari, tuunde modeli ya Urejeshi ili kuona kama tunaweza kutabiri ni kifurushi gani cha maboga kitakachokuwa na bei bora zaidi. Mtu anayenunua maboga kwa ajili ya shamba la maboga la sikukuu anaweza kutaka maelezo haya ili aweze kuboresha ununuzi wa vifurushi vya maboga kwa ajili ya shamba hilo.

## Kutafuta Uhusiano

[![ML kwa wanaoanza - Kutafuta Uhusiano: Ufunguo wa Urejeshi wa Mstari](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu uhusiano.

Huenda umeona katika somo lililotangulia kuwa bei ya wastani ya miezi tofauti inaonekana hivi:

<img alt="Average price by month" src="../../../../translated_images/sw/barchart.a833ea9194346d76.webp" width="50%"/>

Hili linadokeza kuwa kunaweza kuwa na uhusiano fulani, na tunaweza kujaribu kufunza modeli ya urejeshi wa mstari ili kutabiri uhusiano kati ya `Month` na `Price`, au kati ya `DayOfYear` na `Price`. Huu hapa mchoro wa mtawanyiko unaoonyesha uhusiano wa pili:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sw/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Tuone kama kuna uhusiano kwa kutumia chaguo la kukokotoa la `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Inaonekana uhusiano ni mdogo kabisa, -0.15 kwa kutumia `Month` na -0.17 kwa kutumia `DayOfYear`, lakini kunaweza kuwa na uhusiano mwingine muhimu. Inaonekana kuna makundi tofauti ya bei yanayolingana na aina tofauti za maboga. Ili kuthibitisha dhana hii, tuchore kila aina ya boga kwa kutumia rangi tofauti. Kwa kupitisha kigezo cha `ax` kwenye `scatter` chaguo la kukokotoa la kuchora, tunaweza kuchora nukta zote kwenye grafu moja:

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

Kwa sasa, tuzingatie aina moja tu ya boga, 'aina ya pai', na tuone athari ya tarehe kwenye bei:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/sw/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Tukikokotoa sasa uhusiano kati ya `Price` na `DayOfYear` kwa kutumia chaguo la kukokotoa la `corr` , tutapata kitu kama `-0.27` —hii inamaanisha kuwa inafaa kufunza modeli ya utabiri.

> Kabla ya kufunza modeli ya urejeshi wa mstari, ni muhimu kuhakikisha kuwa data yetu ni safi. Urejeshi wa mstari haufanyi kazi vizuri kukiwa na thamani zinazokosekana, kwa hiyo ni jambo la busara kuondoa visanduku vyote tupu:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Njia nyingine ni kujaza thamani hizo tupu kwa kutumia thamani za wastani kutoka kwenye safu husika.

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

> Kumbuka kwamba tulilazimika kutekeleza `reshape` kwenye data ya ingizo ili kifurushi cha Urejeshi wa Mstari kiielewe kwa usahihi. Urejeshi wa Mstari unatarajia safu ya 2D kama ingizo, ambapo kila safu mlalo ya safu inalingana na vekta ya vipengele vya ingizo. Kwa kuwa katika hali yetu tuna ingizo moja tu, tunahitaji safu yenye umbo la N&times;1, ambapo N ni ukubwa wa mkusanyiko wa data.

Kisha, tunahitaji kugawanya data katika seti za mafunzo na majaribio, ili tuweze kuthibitisha modeli yetu baada ya kuifunza:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Hatimaye, kufunza modeli halisi ya Urejeshi wa Mstari kunahitaji mistari miwili tu ya msimbo. Tunafafanua kitu cha `LinearRegression` , na kukilinganisha na data yetu kwa kutumia mbinu ya `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Kitu `LinearRegression` baada ya `fit`kina migawo yote ya urejeshaji, ambayo inaweza kufikiwa kwa kutumia `.coef_` kipengele. Katika hali yetu, kuna mgawo mmoja tu, ambao unapaswa kuwa karibu na `-0.017`. Hii inamaanisha kuwa bei zinaonekana kushuka kidogo kadiri muda unavyopita, lakini si sana—takriban senti 2 kwa siku. Tunaweza pia kufikia sehemu ya makutano ya mstari wa urejeshaji na mhimili wa Y kwa kutumia `lin_reg.intercept_` —itakuwa karibu na `21` katika hali yetu, ikionyesha bei mwanzoni mwa mwaka.

Ili kuona usahihi wa modeli yetu, tunaweza kutabiri bei katika seti ya data ya majaribio, kisha kupima jinsi makadirio yetu yalivyo karibu na thamani zinazotarajiwa. Hili linaweza kufanywa kwa kutumia kosa la wastani wa mzizi wa mraba (RMSE) kipimo, ambacho ni mzizi wa wastani wa tofauti zote zilizopandishwa mraba kati ya thamani inayotarajiwa na iliyotabiriwa.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Kosa letu linaonekana kuwa takriban pointi 2, ambazo ni ~17%. Si zuri sana. Kiashirio kingine cha ubora wa modeli ni **mgawo wa uamuzi**, ambao unaweza kupatikana hivi:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Thamani ikiwa 0, inamaanisha kuwa modeli haizingatii data ya ingizo, na hufanya kazi kama *kitabiri bora zaidi cha mstari*, ambacho ni wastani tu wa matokeo. Thamani ya 1 inamaanisha kuwa tunaweza kutabiri matokeo yote yanayotarajiwa kikamilifu. Katika hali yetu, mgawo ni takriban 0.06, ambao ni mdogo sana.

Tunaweza pia kuchora data ya majaribio pamoja na mstari wa urejeshaji ili kuona vizuri zaidi jinsi urejeshaji unavyofanya kazi katika hali yetu:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/sw/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Urejeshaji wa Polinomia

Aina nyingine ya Urejeshaji wa Mstari ni Urejeshaji wa Polinomia. Ingawa wakati mwingine kuna uhusiano wa mstari kati ya vigezo—kadiri boga linavyokuwa kubwa kwa ujazo, ndivyo bei inavyokuwa juu—wakati mwingine mahusiano haya hayawezi kuwakilishwa kwa bapa au mstari ulionyooka. 

✅ Hapa kuna [mifano mingine](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) ya data inayoweza kuchanganuliwa kwa kutumia Urejeshaji wa Polinomia

Angalia tena uhusiano kati ya Tarehe na Bei. Je, grafu hii ya mtawanyiko inaonekana kana kwamba lazima ichanganuliwe kwa kutumia mstari ulionyooka? Je, bei haziwezi kupanda na kushuka? Katika hali hii, unaweza kujaribu urejeshaji wa polinomia.

✅ Polinomia ni misemo ya kihisabati inayoweza kuwa na kigezo kimoja au zaidi pamoja na migawo

Urejeshaji wa polinomia huunda mstari uliopinda ili kuendana vyema na data isiyo ya mstari. Katika hali yetu, tukijumuisha kigezo cha mraba `DayOfYear` kwenye data ya ingizo, tunapaswa kuweza kuendana na data yetu kwa kutumia mkunjo wa parabola, ambao utakuwa na kiwango cha chini katika sehemu fulani ndani ya mwaka.

Scikit-learn inajumuisha [API ya mchakato](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) ya kuunganisha hatua tofauti za uchakataji wa data. Mchakato **ni mfuatano wa** wakadiriaji **wa vigezo**. Katika hali yetu, tutaunda mchakato ambao kwanza huongeza vipengele vya polinomia kwenye modeli yetu, kisha hufunza urejeshaji:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Kutumia `PolynomialFeatures(2)` kunamaanisha kuwa tutajumuisha polinomia zote za daraja la pili kutoka kwenye data ya ingizo. Katika hali yetu, hii itamaanisha tu `DayOfYear`<sup>2</sup>, lakini tukipewa vigezo viwili vya ingizo X na Y, hii itaongeza X<sup>2</sup>, XY na Y<sup>2</sup>. Tunaweza pia kutumia polinomia za daraja la juu zaidi tukitaka.

Michakato inaweza kutumiwa kwa namna ileile na kitu asilia cha `LinearRegression` , yaani tunaweza `fit` mchakato huo, kisha kutumia `predict` kupata matokeo ya utabiri:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Ili kuchora mkunjo laini wa makadirio, tunatumia `np.linspace` kuunda anuwai sawia ya thamani za ingizo, badala ya kuchora moja kwa moja thamani za majaribio zisizopangwa (ambazo zingesababisha mstari wa zigizaga):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Hapa kuna grafu inayoonyesha data ya majaribio na mkunjo wa makadirio:

<img alt="Polynomial regression" src="../../../../translated_images/sw/poly-results.ee587348f0f1f60b.webp" width="50%" />

Kwa kutumia Urejeshaji wa Polinomia, tunaweza kupata RMSE iliyo chini kidogo na mgawo wa uamuzi ulio juu zaidi, lakini si kwa kiwango kikubwa. Tunahitaji kuzingatia vipengele vingine!

> Unaweza kuona kuwa bei za chini zaidi za maboga zinaonekana wakati fulani karibu na Halloween. Unawezaje kueleza hili? 

🎃 Hongera, umetengeneza modeli inayoweza kusaidia kutabiri bei ya maboga ya pai. Pengine unaweza kurudia utaratibu huohuo kwa aina zote za maboga, lakini hilo lingechukua muda mwingi. Sasa tujifunze jinsi ya kuzingatia aina ya boga katika modeli yetu!

## Vipengele vya Kategoria

Katika ulimwengu bora, tungependa kuweza kutabiri bei za aina tofauti za maboga kwa kutumia modeli ileile. Hata hivyo, safu ya `Variety` ni tofauti kwa kiasi fulani na safu kama `Month`, kwa sababu ina thamani zisizo za nambari. Safu za aina hii huitwa **za kategoria**.

[![ML kwa wanaoanza - Utabiri wa Vipengele vya Kategoria kwa kutumia Urejeshaji wa Mstari](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Bofya picha iliyo hapo juu ili kutazama muhtasari mfupi wa video kuhusu kutumia vipengele vya kategoria.

Hapa unaweza kuona jinsi bei ya wastani inavyotegemea aina:

<img alt="Average price by variety" src="../../../../translated_images/sw/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Ili kuzingatia aina, kwanza tunahitaji kuibadilisha kuwa umbo la nambari, au **kuisimba** . Kuna njia kadhaa za kufanya hivyo:

* Usimbaji **rahisi wa nambari** utaunda jedwali la aina tofauti, kisha utabadilisha jina la aina kuwa faharasa katika jedwali hilo. Hili si wazo zuri zaidi kwa urejeshaji wa mstari, kwa sababu urejeshaji wa mstari huchukua thamani halisi ya nambari ya faharasa na kuiongeza kwenye matokeo baada ya kuizidisha kwa mgawo fulani. Katika hali yetu, uhusiano kati ya nambari ya faharasa na bei si wa mstari kabisa, hata tukihakikisha kuwa faharasa zimepangwa kwa namna fulani.
* **Usimbaji wa One-hot** utabadilisha safu ya `Variety` kuwa safu 4 tofauti, moja kwa kila aina. Kila safu itakuwa na `1` ikiwa mstari husika ni wa aina fulani, na `0` vinginevyo. Hii inamaanisha kuwa kutakuwa na migawo minne katika urejeshaji wa mstari, mmoja kwa kila aina ya boga, inayowakilisha “bei ya kuanzia” (au kwa usahihi zaidi “bei ya ziada”) ya aina hiyo mahususi.

Msimbo ulio hapa chini unaonyesha jinsi tunavyoweza kusimba aina kwa One-hot:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 KITAMBULISHO | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Ili kufunza urejeshaji wa mstari kwa kutumia aina iliyosimbwa kwa One-hot kama ingizo, tunahitaji tu kuanzisha `X` na `y` data ipasavyo:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Sehemu iliyobaki ya msimbo ni sawa na ile tuliyotumia hapo juu kufunza Urejeshaji wa Mstari. Ukiujaribu, utaona kuwa kosa la wastani wa mraba linakaribia kuwa lilelile, lakini tunapata mgawo wa uamuzi ulio juu zaidi (~77%). Ili kupata utabiri sahihi zaidi, tunaweza kuzingatia vipengele zaidi vya kategoria pamoja na vipengele vya nambari, kama vile `Month` au `DayOfYear`. Ili kupata safu moja kubwa ya vipengele, tunaweza kutumia `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Hapa pia tunazingatia `City` na `Package` aina, ambayo inatupa RMSE ya 2.84 (10.5%), na mgawo wa uamuzi wa 0.94!

## Kuyakusanya yote pamoja

Ili kutengeneza modeli bora zaidi, tunaweza kutumia data iliyounganishwa ya (vipengele vya kategoria vilivyosimbwa kwa One-hot pamoja na vya nambari) kutoka kwenye mfano ulio hapo juu pamoja na Urejeshaji wa Polinomia. Huu hapa msimbo kamili kwa urahisi wako:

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

Hii inapaswa kutupa mgawo bora zaidi wa uamuzi wa karibu 97%, na RMSE=2.23 (~kosa la utabiri la 8%).

| Modeli | RMSE | Mgawo wa uamuzi |
|-------|-----|---------------|
| `DayOfYear` Mstari | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomia | 2.73 (17.0%) | 0.08 |
| `Variety` Mstari | 5.24 (19.7%) | 0.77 |
| Vipengele vyote: Mstari | 2.84 (10.5%) | 0.94 |
| Vipengele vyote: Polinomia | 2.23 (8.25%) | 0.97 |

🏆 Hongera! Umetengeneza modeli nne za Urejeshaji katika somo moja, na kuboresha ubora wa modeli hadi 97%. Katika sehemu ya mwisho kuhusu Urejeshaji, utajifunza kuhusu Urejeshaji wa Logistiki ili kubainisha kategoria. 

---
## 🚀Changamoto

Jaribu vigezo kadhaa tofauti katika daftari hili ili kuona jinsi uhusiano unavyohusiana na usahihi wa modeli.

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Marudio na Kujisomea

Katika somo hili tulijifunza kuhusu Urejeshaji wa Mstari. Kuna aina nyingine muhimu za Urejeshaji. Soma kuhusu mbinu za Stepwise, Ridge, Lasso na Elasticnet. Kozi nzuri ya kujifunza zaidi ni [Kozi ya Stanford ya Kujifunza kwa Takwimu](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zoezi 

[Jenga Modeli](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->