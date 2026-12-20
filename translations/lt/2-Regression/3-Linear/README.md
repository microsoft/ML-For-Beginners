# Regresijos modelio kūrimas naudojant Scikit-learn: keturi regresijos būdai

## Pastaba pradedantiesiems

Tiesinė regresija naudojama, kai norime prognozuoti **skaitinę reikšmę** (pavyzdžiui, būsto kainą, temperatūrą ar pardavimus).
Ji veikia nustatydama tiesę, kuri geriausiai atspindi ryšį tarp įvesties požymių ir išvesties.

Šioje pamokoje daugiausia dėmesio skiriame sąvokos supratimui, o pažangesnius regresijos metodus nagrinėsime vėliau.
![Tiesinės ir polinominės regresijos infografika](../../../../translated_images/lt/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiką sukūrė [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Viktorina prieš pamoką](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ši pamoka pateikiama R kalba!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Įvadas 

Iki šiol sužinojote, kas yra regresija, naudodami pavyzdinius duomenis, surinktus iš moliūgų kainų duomenų rinkinio, kurį naudosime visoje šioje pamokoje. Taip pat juos vaizdavote naudodami Matplotlib.

Dabar esate pasirengę nuodugniau panagrinėti regresiją mašininiame mokymesi. Vizualizavimas leidžia suprasti duomenis, o tikroji mašininio mokymosi galia atsiskleidžia _mokant modelius_. Modeliai mokomi naudojant istorinius duomenis, kad automatiškai užfiksuotų duomenų sąryšius. Jie leidžia prognozuoti rezultatus pagal naujus duomenis, kurių modelis anksčiau nematė.

Šioje pamokoje daugiau sužinosite apie du regresijos tipus: _pagrindinę tiesinę regresiją_ ir _polinominę regresiją_, bei šių metodų matematinį pagrindą. Šie modeliai leis prognozuoti moliūgų kainas pagal skirtingus įvesties duomenis. 

[![Mašininis mokymasis pradedantiesiems – tiesinės regresijos supratimas](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Spustelėkite viršuje esantį vaizdą ir peržiūrėkite trumpą tiesinės regresijos apžvalgą.

> Visoje šioje mokymo programoje darome prielaidą, kad matematikos žinių turite nedaug, ir stengiamės pateikti medžiagą taip, kad ji būtų prieinama ir kitų sričių studentams. Todėl atkreipkite dėmesį į pastabas, 🧮 paaiškinimus, diagramas ir kitas mokymosi priemones, padėsiančias suprasti medžiagą.

### Būtinos žinios

Jau turėtumėte būti susipažinę su nagrinėjamo moliūgų duomenų rinkinio struktūra. Šios pamokos _notebook.ipynb_ faile jis iš anksto įkeltas ir išvalytas. Faile moliūgų kaina pateikiama už bušelį naujame duomenų rėmelyje. Įsitikinkite, kad šiuos bloknotus galite paleisti Visual Studio Code branduoliuose.

### Pasiruošimas

Primename, kad šiuos duomenis įkeliate tam, kad galėtumėte užduoti apie juos klausimų. 

- Kada geriausia pirkti moliūgus? 
- Kokios kainos galiu tikėtis už dėžę miniatiūrinių moliūgų?
- Ar geriau juos pirkti pusės bušelio krepšeliuose, ar 1 1/9 bušelių dėžėje?
Toliau gilinkimės į šiuos duomenis.

Ankstesnėje pamokoje sukūrėte Pandas duomenų rėmelį ir užpildėte jį dalimi pradinio duomenų rinkinio, kainas perskaičiavę pagal bušelį. Tačiau tokiu būdu galėjote surinkti tik apie 400 duomenų taškų ir tik už rudens mėnesius. 

Peržiūrėkite duomenis, iš anksto įkeltus šios pamokos bloknote. Duomenys jau įkelti, o mėnesių duomenims pavaizduoti nubraižyta pradinė sklaidos diagrama. Galbūt išvalę duomenis galėsime geriau suprasti jų pobūdį.

## Tiesinės regresijos tiesė

Kaip sužinojote 1-oje pamokoje, tiesinės regresijos užduoties tikslas – nubraižyti tiesę, kuri padėtų:

- **parodyti kintamųjų sąryšius**. Parodyti ryšį tarp kintamųjų
- **Atlikti prognozes**. Tiksliai prognozuoti, kur tiesės atžvilgiu būtų naujas duomenų taškas. 
 
Taikant **mažiausiųjų kvadratų regresiją** braižoma tokio tipo tiesė. Sąvoka „mažiausiųjų kvadratų“ reiškia procesą, kurio metu sumažinama bendra modelio paklaida. Kiekvienam duomenų taškui išmatuojame vertikalų atstumą (vadinamą liekana) tarp tikrojo taško ir regresijos tiesės.  

Šiuos atstumus keliame kvadratu dėl dviejų pagrindinių priežasčių:  

1. **Paklaidos dydis, o ne kryptis:** Norime, kad -5 paklaida būtų vertinama taip pat kaip +5 paklaida. Pakėlus kvadratu, visos reikšmės tampa teigiamos.  

2. **Išskirčių baudimas:** Pakėlus kvadratu, didesnės paklaidos turi didesnį svorį, todėl tiesė lieka arčiau toli esančių taškų.  

Tuomet sudedame visas šias pakeltas kvadratu reikšmes. Mūsų tikslas – rasti konkrečią tiesę, kuriai ši galutinė suma yra mažiausia (mažiausia įmanoma reikšmė)– todėl ji vadinama „mažiausiųjų kvadratų“ regresija.  

> **🧮 Parodykite man matematiką** 
> 
> Ši tiesė, vadinama _geriausiai tinkančia tiesė_ gali būti išreikšta [lygtimi](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` yra „aiškinamasis kintamasis“. `Y` yra „priklausomasis kintamasis“. Tiesės nuolydis yra `b` ir `a` yra sankirta su y ašimi, kuri nurodo reikšmę `Y` kai `X = 0`. 
>
>![apskaičiuoti nuolydį](../../../../translated_images/lt/slope.f3c9d5910ddbfcf9.webp)
>
> Pirmiausia apskaičiuokite nuolydį `b`. Infografiką sukūrė [Jen Looper](https://twitter.com/jenlooper)
>
> Kitaip tariant, grįžtant prie pradinio klausimo apie mūsų moliūgų duomenis: „prognozuoti moliūgo kainą už bušelį pagal mėnesį“, `X` reikštų kainą, o `Y` reikštų pardavimo mėnesį. 
>
>![užrašyti visą lygtį](../../../../translated_images/lt/calculation.a209813050a1ddb1.webp)
>
> Apskaičiuokite Y reikšmę. Jei mokate apie $4, vadinasi, dabar balandis! Infografiką sukūrė [Jen Looper](https://twitter.com/jenlooper)
>
> Matematinė lygtis, pagal kurią apskaičiuojama tiesė, turi atspindėti jos nuolydį, kuris taip pat priklauso nuo sankirtos su y ašimi, arba nuo to, kur `Y` yra, kai `X = 0`.
>
> Šių reikšmių skaičiavimo metodą galite pamatyti svetainėje [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) svetainėje. Taip pat apsilankykite [šiame mažiausiųjų kvadratų skaičiuotuve](https://www.mathsisfun.com/data/least-squares-calculator.html) ir pamatysite, kaip skaičių reikšmės veikia tiesę.

## Koreliacija

Dar viena sąvoka, kurią reikia suprasti, yra **koreliacijos koeficientas** tarp pateiktų X ir Y kintamųjų. Naudodami sklaidos diagramą, šį koeficientą galite greitai pamatyti. Diagrama, kurioje duomenų taškai išsidėstę tvarkinga linija, rodo stiprią koreliaciją, o kai taškai išsibarstę visur tarp X ir Y, koreliacija silpna.

Geras tiesinės regresijos modelis pasižymės dideliu (artimesniu 1 nei 0) koreliacijos koeficientu, apskaičiuotu mažiausiųjų kvadratų regresijos metodu, naudojant regresijos tiesę.

✅ Paleiskite šią pamoką lydintį bloknotą ir peržiūrėkite mėnesio ir kainos sklaidos diagramą. Ar, jūsų nuomone, moliūgų pardavimo mėnesio ir kainos duomenys, remiantis diagrama, rodo stiprią ar silpną koreliaciją? Ar tai pasikeičia, jei vietoj `Month`, pavyzdžiui, naudojate tikslesnį matą – *metų dieną* (t. y. dienų skaičių nuo metų pradžios)?

Toliau pateiktame kode laikysime, kad duomenis išvalėme ir gavome duomenų rėmelį, pavadintą `new_pumpkins`, panašų į šį:

ID | Mėnuo | Metų diena | Veislė | Miestas | Pakuotė | Mažiausia kaina | Didžiausia kaina | Kaina
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PYRAGŲ RŪŠIS | BALTIMORĖ | 1 1/9 bušelių kartoninės dėžės | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PYRAGŲ RŪŠIS | BALTIMORĖ | 1 1/9 bušelių kartoninės dėžės | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PYRAGŲ RŪŠIS | BALTIMORĖ | 1 1/9 bušelių kartoninės dėžės | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PYRAGŲ RŪŠIS | BALTIMORĖ | 1 1/9 bušelių kartoninės dėžės | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PYRAGŲ RŪŠIS | BALTIMORĖ | 1 1/9 bušelių kartoninės dėžės | 15.0 | 15.0 | 13.636364

> Duomenų valymo kodą rasite faile [`notebook.ipynb`](notebook.ipynb). Atlikome tuos pačius valymo veiksmus kaip ir ankstesnėje pamokoje ir apskaičiavome `DayOfYear` stulpelį naudodami šią išraišką: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Dabar, kai suprantate tiesinės regresijos matematinį pagrindą, sukurkime regresijos modelį ir pažiūrėkime, ar galime nuspėti, kurioje moliūgų pakuotėje kaina bus geriausia. Kas nors, perkantis moliūgus šventiniam moliūgų laukui, galėtų pasinaudoti šia informacija ir optimaliai įsigyti moliūgų pakuočių savo laukui.

## Koreliacijos paieška

[![Mašininis mokymasis pradedantiesiems – koreliacijos paieška: tiesinės regresijos pagrindas](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Spustelėkite viršuje esantį vaizdą ir peržiūrėkite trumpą koreliacijos apžvalgą.

Iš ankstesnės pamokos tikriausiai matėte, kad vidutinė skirtingų mėnesių kaina atrodo taip:

<img alt="Average price by month" src="../../../../translated_images/lt/barchart.a833ea9194346d76.webp" width="50%"/>

Tai leidžia manyti, kad gali būti tam tikra koreliacija, todėl galime pabandyti išmokyti tiesinės regresijos modelį prognozuoti ryšį tarp `Month` ir `Price`, arba tarp `DayOfYear` ir `Price`. Štai sklaidos diagrama, rodanti pastarąjį ryšį:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/lt/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Pažiūrėkime, ar yra koreliacija, naudodami `corr` funkciją:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Atrodo, kad koreliacija gana silpna: pagal `Month` ir pagal `DayOfYear`, tačiau gali būti dar vienas svarbus ryšys. Panašu, kad skirtingas moliūgų veisles atitinka skirtingos kainų grupės. Šiai hipotezei patikrinti nubraižykime kiekvieną moliūgų kategoriją kita spalva. Perduodami `ax` parametrą `scatter` braižymo funkcijai, galime atvaizduoti visus taškus tame pačiame grafike:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/lt/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Mūsų tyrimas rodo, kad veislė bendrai kainai turi didesnę įtaką nei pardavimo data. Tai matyti stulpelinėje diagramoje:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/lt/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Kol kas panagrinėkime tik vieną moliūgų veislę – „pyragų rūšies“ – ir pažiūrėkime, kokią įtaką kainai turi data:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/lt/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Jei dabar apskaičiuosime koreliaciją tarp `Price` ir `DayOfYear` naudodami `corr` funkciją, gausime maždaug `-0.27` – tai reiškia, kad prasminga mokyti prognozavimo modelį.

> Prieš mokant tiesinės regresijos modelį svarbu įsitikinti, kad duomenys yra švarūs. Tiesinė regresija prastai veikia, kai trūksta reikšmių, todėl verta pašalinti visus tuščius langelius:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Kitas būdas – tuščias reikšmes pakeisti atitinkamo stulpelio vidurkiu.

## Paprastoji tiesinė regresija

[![Mašininis mokymasis pradedantiesiems – tiesinė ir polinominė regresija naudojant Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Spustelėkite viršuje esantį vaizdą ir peržiūrėkite trumpą tiesinės ir polinominės regresijos apžvalgą.

Tiesinės regresijos modeliui mokyti naudosime **Scikit-learn** biblioteką.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Pradedame atskirdami įvesties reikšmes (požymius) ir laukiamą išvestį (žymą) į atskirus numpy masyvus:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Atkreipkite dėmesį, kad turėjome atlikti `reshape` su įvesties duomenimis, kad tiesinės regresijos paketas juos teisingai suprastų. Tiesinė regresija kaip įvesties tikisi 2D masyvo, kuriame kiekviena eilutė atitinka įvesties požymių vektorių. Mūsų atveju, kadangi turime tik vieną įvestį, reikia N formos masyvo&times;1, kur N – duomenų rinkinio dydis.

Tuomet duomenis reikia padalyti į mokymo ir testavimo rinkinius, kad galėtume patikrinti modelį jį išmokę:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Galiausiai pačiam tiesinės regresijos modeliui išmokyti pakanka dviejų kodo eilučių. Apibrėžiame `LinearRegression` objektą ir pritaikome jį duomenims naudodami `fit` metodą:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objektas `LinearRegression` po `fit`funkcijos iškvietimo turi visus regresijos koeficientus, kuriuos galima pasiekti naudojant `.coef_` savybę. Mūsų atveju yra tik vienas koeficientas, kuris turėtų būti maždaug `-0.017`. Tai reiškia, kad laikui bėgant kainos, regis, šiek tiek mažėja, bet ne per daug – maždaug 2 centais per dieną. Taip pat galime pasiekti regresijos tiesės susikirtimo su Y ašimi tašką naudodami `lin_reg.intercept_` – jis mūsų atveju bus maždaug `21` , o tai rodo kainą metų pradžioje.

Norėdami sužinoti, koks tikslus mūsų modelis, galime prognozuoti kainas su testavimo duomenų rinkiniu ir tada įvertinti, kiek mūsų prognozės skiriasi nuo tikėtinų reikšmių. Tam galima naudoti šakninės vidutinės kvadratinės paklaidos (RMSE) metriką – tai tikėtinų ir prognozuotų reikšmių skirtumų kvadratų vidurkio šaknis.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Panašu, kad mūsų paklaida yra apie 2 punktus, tai yra ~17 %. Nelabai gerai. Kitas modelio kokybės rodiklis yra **determinacijos koeficientas**, , kurį galima apskaičiuoti taip:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Jei reikšmė yra 0, tai reiškia, kad modelis neatsižvelgia į įvesties duomenis ir veikia kaip *prasčiausias tiesinis prognozuotojas*, , kuris tiesiog pateikia rezultato vidurkį. Reikšmė 1 reiškia, kad galime tiksliai numatyti visas tikėtinas išvesties reikšmes. Mūsų atveju koeficientas yra maždaug 0,06, o tai gana mažai.

Taip pat galime nubraižyti testavimo duomenis kartu su regresijos tiese ir geriau pamatyti, kaip regresija veikia mūsų atveju:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/lt/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinominė regresija

Kitas tiesinės regresijos tipas yra polinominė regresija. Kartais tarp kintamųjų yra tiesinis ryšys – kuo didesnis moliūgas, tuo didesnė jo kaina, tačiau kartais šių ryšių neįmanoma pavaizduoti plokštuma ar tiesia linija. 

✅ Štai [dar keli pavyzdžiai](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) duomenų, kuriems galima taikyti polinominę regresiją

Dar kartą pažvelkite į datos ir kainos ryšį. Ar tikrai šią sklaidos diagramą reikėtų analizuoti tiesia linija? Juk kainos gali svyruoti. Tokiu atveju galite išbandyti polinominę regresiją.

✅ Polinomai yra matematinės išraiškos, kurias gali sudaryti vienas ar keli kintamieji ir koeficientai

Polinominė regresija sukuria kreivę, kuri geriau atitinka netiesinius duomenis. Mūsų atveju, jei į įvesties duomenis įtrauksime kvadratu pakeltą `DayOfYear` kintamąjį, turėtume galėti duomenis pritaikyti parabolės kreivei, kurios minimumas bus tam tikrame metų taške.

Scikit-learn turi patogią [konvejerio API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) skirtingiems duomenų apdorojimo veiksmams sujungti. **Konvejeris** yra **vertintojų**. grandinė. Mūsų atveju sukursime konvejerį, kuris pirmiausia prie modelio pridės polinominius požymius, o tada apmokys regresijos modelį:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Naudojant `PolynomialFeatures(2)` įtrauksime visus antrojo laipsnio polinomus, sudarytus iš įvesties duomenų. Mūsų atveju tai reikš tik `DayOfYear`<sup>2</sup>, tačiau turint du įvesties kintamuosius X ir Y, bus pridėti X<sup>2</sup>, XY ir Y<sup>2</sup>. Jei norėsime, galėsime naudoti ir aukštesnio laipsnio polinomus.

Konvejerius galima naudoti taip pat kaip pradinį `LinearRegression` objektą, t. y. galime `fit` konvejerį ir tada naudoti `predict` prognozių rezultatams gauti:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Norėdami nubraižyti glotnią aproksimavimo kreivę, naudojame `np.linspace` vienodam įvesties reikšmių intervalui sudaryti, o ne braižome tiesiogiai pagal nesurūšiuotus testavimo duomenis (– taip gautume zigzaginę liniją):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Štai grafikas, kuriame pavaizduoti testavimo duomenys ir aproksimavimo kreivė:

<img alt="Polynomial regression" src="../../../../translated_images/lt/poly-results.ee587348f0f1f60b.webp" width="50%" />

Naudodami polinominę regresiją galime gauti šiek tiek mažesnę RMSE ir didesnį determinacijos koeficientą, tačiau skirtumas nėra didelis. Turime atsižvelgti ir į kitus požymius!

> Matote, kad mažiausios moliūgų kainos būna maždaug per Heloviną. Kaip tai paaiškintumėte? 

🎃 Sveikiname – ką tik sukūrėte modelį, kuris gali padėti prognozuoti pyragams skirtų moliūgų kainą. Tikriausiai tą pačią procedūrą galėtumėte pakartoti su visų rūšių moliūgais, tačiau tai būtų nuobodu. Dabar sužinokime, kaip modelyje atsižvelgti į moliūgų veislę!

## Kategoriniai požymiai

Idealiu atveju norėtume tuo pačiu modeliu prognozuoti skirtingų moliūgų veislių kainas. Tačiau `Variety` stulpelis šiek tiek skiriasi nuo tokių stulpelių kaip `Month`, nes jame yra ne skaitinės reikšmės. Tokie stulpeliai vadinami **kategoriniais**.

[![Mašininio mokymosi pradmenys – kategorinių požymių prognozavimas taikant tiesinę regresiją](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Spustelėkite aukščiau esantį vaizdą ir peržiūrėkite trumpą vaizdo įrašą apie kategorinių požymių naudojimą.

Čia matote, kaip vidutinė kaina priklauso nuo veislės:

<img alt="Average price by variety" src="../../../../translated_images/lt/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Norėdami atsižvelgti į veislę, pirmiausia turime ją paversti skaitine forma, t. y. **užkoduoti** . Tai galima padaryti keliais būdais:

* Paprastas **skaitinis kodavimas** sudarys skirtingų veislių lentelę ir pakeis veislės pavadinimą tos lentelės indeksu. Tiesinei regresijai tai nėra geriausias būdas, nes tiesinė regresija naudoja tikrąją skaitinę indekso reikšmę ir, padauginusi ją iš koeficiento, prideda prie rezultato. Mūsų atveju ryšys tarp indekso numerio ir kainos yra aiškiai netiesinis, net jei pasirūpiname, kad indeksai būtų surikiuoti tam tikra tvarka.
* **Vieno aktyvaus požymio kodavimas** pakeis `Variety` stulpelį 4 skirtingais stulpeliais – po vieną kiekvienai veislei. Kiekviename stulpelyje bus `1` , jei atitinkamos eilutės moliūgas yra tos veislės, ir `0` kitais atvejais. Tai reiškia, kad tiesinėje regresijoje bus keturi koeficientai – po vieną kiekvienai moliūgų veislei, nusakantys „pradinę kainą“ (arba, tiksliau, „papildomą kainą“) tai konkrečiai veislei.

Toliau pateiktame kode parodyta, kaip veislę galima užkoduoti vieno aktyvaus požymio principu:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | PASAKINĖ | MINIATIŪRINĖ | ĮVAIRIOS SENOVINĖS VEISLĖS | PYRAGAMS SKIRTA
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Norėdami apmokyti tiesinės regresijos modelį, kurio įvestis yra vieno aktyvaus požymio principu užkoduota veislė, tereikia tinkamai inicializuoti `X` ir `y` duomenis:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Likusi kodo dalis tokia pati kaip anksčiau naudota tiesinei regresijai apmokyti. Jei išbandysite, pamatysite, kad vidutinė kvadratinė paklaida yra maždaug tokia pati, tačiau determinacijos koeficientas gerokai didesnis (~77%). Kad prognozės būtų dar tikslesnės, galime atsižvelgti į daugiau kategorinių ir skaitinių požymių, pavyzdžiui, `Month` arba `DayOfYear`. Norėdami sudaryti vieną didelį požymių masyvą, galime naudoti `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Čia taip pat atsižvelgiame į `City` ir `Package` tipą; gauname RMSE 2,84 (10.5%)ir determinacijos koeficientą 0,94!

## Viską sujunkime

Norėdami sukurti geriausią modelį, galime naudoti kartu sujungtus (vieno aktyvaus požymio principu užkoduotus kategorinius ir skaitinius) duomenis iš ankstesnio pavyzdžio ir polinominę regresiją. Patogumo dėlei pateikiame visą kodą:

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

Taip turėtume gauti geriausią modelį: determinacijos koeficientas sieks beveik 97 %, o RMSE bus 2,23 (~8 % prognozavimo paklaida).

| Modelis | RMSE | Determinacijos koeficientas |
|-------|-----|---------------|
| `DayOfYear` Tiesinė | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinominė | 2.73 (17.0%) | 0.08 |
| `Variety` Tiesinė | 5.24 (19.7%) | 0.77 |
| Tiesinė su visais požymiais | 2.84 (10.5%) | 0.94 |
| Polinominė su visais požymiais | 2.23 (8.25%) | 0.97 |

🏆 Puikiai padirbėta! Per vieną pamoką sukūrėte keturis regresijos modelius ir pagerinote modelio kokybę iki 97 %. Paskutinėje regresijos dalyje sužinosite apie logistinę regresiją, kuri naudojama kategorijoms nustatyti. 

---
## 🚀 Iššūkis

Šioje užrašinėje išbandykite kelis skirtingus kintamuosius ir patikrinkite, kaip koreliacija susijusi su modelio tikslumu.

## [Testas po paskaitos](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Apžvalga ir savarankiškas mokymasis

Šioje pamokoje susipažinome su tiesine regresija. Yra ir kitų svarbių regresijos tipų. Paskaitykite apie laipsniškosios regresijos, Ridge, Lasso ir Elasticnet metodus. Daugiau sužinoti padės šis geras kursas: [Stanfordo statistinio mokymosi kursas](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Užduotis 

[Sukurkite modelį](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->