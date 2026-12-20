# Construiți un model de regresie folosind Scikit-learn: regresie în patru moduri

## Notă pentru începători

Regresia liniară este folosită atunci când vrem să prezicem o **valoare numerică** (de exemplu, prețul unei case, temperatura sau vânzările).
Funcționează prin găsirea unei linii drepte care reprezintă cel mai bine relația dintre caracteristicile de intrare și rezultat.

În această lecție, ne concentrăm pe înțelegerea conceptului înainte de a explora tehnici de regresie mai avansate.
![Infografic despre regresia liniară și polinomială](../../../../translated_images/ro/linear-polynomial.5523c7cb6576ccab.webp)
> Infografic realizat de [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Test înainte de lecție](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Această lecție este disponibilă în R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introducere 

Până acum, ai explorat ce este regresia folosind date eșantion colectate din setul de date privind prețurile dovlecilor, pe care îl vom folosi pe parcursul acestei lecții. De asemenea, l-ai vizualizat folosind Matplotlib.

Acum ești gata să aprofundezi regresia pentru învățarea automată. Deși vizualizarea îți permite să înțelegi datele, adevărata putere a învățării automate provine din _antrenarea modelelor_. Modelele sunt antrenate pe date istorice pentru a surprinde automat dependențele dintre date și îți permit să prezici rezultate pentru date noi, pe care modelul nu le-a mai văzut.

În această lecție, vei afla mai multe despre două tipuri de regresie: _regresia liniară de bază_ și _regresia polinomială_, precum și despre unele dintre conceptele matematice care stau la baza acestor tehnici. Aceste modele ne vor permite să prezicem prețurile dovlecilor în funcție de diferite date de intrare. 

[![Învățare automată pentru începători - Înțelegerea regresiei liniare](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video a regresiei liniare.

> Pe parcursul acestui program, presupunem cunoștințe minime de matematică și încercăm să-l facem accesibil studenților din alte domenii, așa că urmărește notele, casetele informative 🧮, diagramele și alte instrumente de învățare care te ajută să înțelegi.

### Cerințe preliminare

Până acum ar trebui să fii familiarizat cu structura datelor despre dovleci pe care le examinăm. Le găsești preîncărcate și curățate în _notebook.ipynb_ din această lecție. În fișier, prețul dovlecilor este afișat per bushel într-un nou cadru de date. Asigură-te că poți rula aceste notebook-uri în kerneluri din Visual Studio Code.

### Pregătire

Ca să-ți reamintim, încarci aceste date pentru a le putea adresa întrebări. 

- Care este cel mai bun moment pentru a cumpăra dovleci? 
- La ce preț mă pot aștepta pentru o ladă de dovleci miniaturali?
- Ar trebui să-i cumpăr în coșuri de jumătate de bushel sau în cutii de 1 1/9 busheli?
Să continuăm să analizăm aceste date.

În lecția anterioară, ai creat un cadru de date Pandas și l-ai populat cu o parte din setul de date original, standardizând prețurile per bushel. Totuși, astfel ai putut aduna doar aproximativ 400 de puncte de date și numai pentru lunile de toamnă. 

Aruncă o privire asupra datelor preîncărcate în notebook-ul care însoțește această lecție. Datele sunt preîncărcate, iar un grafic de dispersie inițial este reprezentat pentru a afișa datele lunare. Poate că putem afla mai multe despre natura datelor dacă le curățăm mai bine.

## O dreaptă de regresie liniară

Așa cum ai învățat în Lecția 1, scopul unui exercițiu de regresie liniară este să poți reprezenta o dreaptă pentru a:

- **Afișa relațiile dintre variabile**. Afișa relația dintre variabile
- **Face predicții**. Face predicții precise despre poziția unui nou punct de date în raport cu acea dreaptă. 
 
Este obișnuit ca **regresia celor mai mici pătrate** să traseze acest tip de dreaptă. Termenul „celor mai mici pătrate” se referă la procesul de minimizare a erorii totale din modelul nostru. Pentru fiecare punct de date, măsurăm distanța verticală (numită reziduu) dintre punctul real și dreapta noastră de regresie.  

Ridicăm aceste distanțe la pătrat din două motive principale:  

1. **Mărimea, nu direcția:** Vrem să tratăm o eroare de -5 la fel ca o eroare de +5. Ridicarea la pătrat transformă toate valorile în numere pozitive.  

2. **Penalizarea valorilor aberante:** Ridicarea la pătrat acordă o pondere mai mare erorilor mai mari, forțând dreapta să rămână mai aproape de punctele îndepărtate.  

Apoi adunăm toate aceste valori ridicate la pătrat. Scopul nostru este să găsim dreapta specifică pentru care suma finală este minimă (cea mai mică valoare posibilă)—de aici și denumirea de „celor mai mici pătrate”.  

> **🧮 Arată-mi matematica** 
> 
> Această dreaptă, numită _dreapta de ajustare optimă_ poate fi exprimată prin [o ecuație](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` este „variabila explicativă”. `Y` este „variabila dependentă”. Panta dreptei este `b` iar `a` este ordonata la origine, adică valoarea lui `Y` când `X = 0`. 
>
>![calculează panta](../../../../translated_images/ro/slope.f3c9d5910ddbfcf9.webp)
>
> Mai întâi, calculează panta `b`. Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)
>
> Cu alte cuvinte, raportându-ne la întrebarea inițială despre datele noastre privind dovlecii: „prezice prețul unui dovleac per bushel în funcție de lună”, `X` s-ar referi la preț, iar `Y` s-ar referi la luna vânzării. 
>
>![completează ecuația](../../../../translated_images/ro/calculation.a209813050a1ddb1.webp)
>
> Calculează valoarea lui Y. Dacă plătești în jur de $4, trebuie să fie aprilie! Infografic realizat de [Jen Looper](https://twitter.com/jenlooper)
>
> Calculul dreptei trebuie să demonstreze panta acesteia, care depinde și de interceptare, adică de locul în care `Y` se află atunci când `X = 0`.
>
> Poți observa metoda de calcul pentru aceste valori pe [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) site-ul. Vizitează și [acest calculator pentru metoda celor mai mici pătrate](https://www.mathsisfun.com/data/least-squares-calculator.html) pentru a vedea cum influențează valorile numerice dreapta.

## Corelație

Un alt termen pe care trebuie să-l înțelegi este **coeficientul de corelație** dintre variabilele X și Y date. Folosind un grafic de dispersie, poți vizualiza rapid acest coeficient. Un grafic cu punctele de date dispersate de-a lungul unei linii ordonate indică o corelație puternică, dar unul cu punctele de date împrăștiate peste tot între X și Y indică o corelație slabă.

Un model bun de regresie liniară va avea un (mai aproape de 1 decât de 0) Coeficient de corelație folosind metoda regresiei celor mai mici pătrate cu o dreaptă de regresie.

✅ Rulează notebook-ul care însoțește această lecție și uită-te la graficul de dispersie Lună-Preț. Conform interpretării tale vizuale a graficului, datele care asociază luna și prețul pentru vânzările de dovleci par să aibă o corelație puternică sau slabă? Se schimbă acest lucru dacă folosești o măsură mai detaliată în loc de `Month`, de exemplu *ziua anului* (adică numărul de zile de la începutul anului)?

În codul de mai jos, vom presupune că am curățat datele și am obținut un cadru de date numit `new_pumpkins`, similar cu următorul:

ID | Luna | Ziua anului | Soi | Oraș | Ambalaj | Preț minim | Preț maxim | Preț
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | TIP PENTRU PLĂCINTĂ | BALTIMORE | 1 1/cutii de 9 busheli | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | TIP PENTRU PLĂCINTĂ | BALTIMORE | 1 1/cutii de 9 busheli | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | TIP PENTRU PLĂCINTĂ | BALTIMORE | 1 1/cutii de 9 busheli | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | TIP PENTRU PLĂCINTĂ | BALTIMORE | 1 1/cutii de 9 busheli | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | TIP PENTRU PLĂCINTĂ | BALTIMORE | 1 1/cutii de 9 busheli | 15.0 | 15.0 | 13.636364

> Codul pentru curățarea datelor este disponibil în [`notebook.ipynb`](notebook.ipynb). Am efectuat aceiași pași de curățare ca în lecția anterioară și am calculat `DayOfYear` coloana folosind următoarea expresie: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Acum că înțelegi matematica din spatele regresiei liniare, să creăm un model de regresie pentru a vedea dacă putem prezice ce ambalaj de dovleci va avea cele mai bune prețuri. Cineva care cumpără dovleci pentru un teren de dovleci amenajat de sărbători ar putea avea nevoie de aceste informații pentru a-și optimiza achizițiile de ambalaje cu dovleci pentru teren.

## Căutarea corelației

[![Învățare automată pentru începători - Căutarea corelației: cheia regresiei liniare](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video a corelației.

Din lecția anterioară probabil ai văzut că prețul mediu pentru diferite luni arată astfel:

<img alt="Average price by month" src="../../../../translated_images/ro/barchart.a833ea9194346d76.webp" width="50%"/>

Acest lucru sugerează că ar trebui să existe o anumită corelație și putem încerca să antrenăm un model de regresie liniară pentru a prezice relația dintre `Month` și `Price`, sau dintre `DayOfYear` și `Price`. Iată graficul de dispersie care arată a doua relație:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ro/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Să vedem dacă există o corelație folosind funcția `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Se pare că valoarea corelației este destul de mică, -0,15 pentru `Month` și -0,17 pentru `DayOfYear`, dar ar putea exista o altă relație importantă. Se pare că există grupuri distincte de prețuri corespunzătoare diferitelor soiuri de dovleci. Pentru a confirma această ipoteză, să reprezentăm fiecare categorie de dovleci cu o culoare diferită. Transmițând un parametru `ax` funcției `scatter` de reprezentare grafică, putem reprezenta toate punctele pe același grafic:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ro/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Analiza noastră sugerează că soiul influențează prețul general mai mult decât data efectivă a vânzării. Putem observa acest lucru într-un grafic cu bare:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/ro/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Deocamdată să ne concentrăm doar asupra unui singur soi de dovleac, cel de tip plăcintă, și să vedem ce efect are data asupra prețului:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/ro/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Dacă acum calculăm corelația dintre `Price` și `DayOfYear` folosind funcția `corr` , vom obține o valoare de aproximativ `-0.27` — ceea ce înseamnă că are sens să antrenăm un model predictiv.

> Înainte de a antrena un model de regresie liniară, este important să ne asigurăm că datele sunt curate. Regresia liniară nu funcționează bine cu valori lipsă, așa că are sens să eliminăm toate celulele goale:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

O altă abordare ar fi completarea acelor valori lipsă cu valorile medii din coloana corespunzătoare.

## Regresie liniară simplă

[![Învățare automată pentru începători - Regresie liniară și polinomială folosind Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Dă clic pe imaginea de mai sus pentru o scurtă prezentare video a regresiei liniare și polinomiale.

Pentru a ne antrena modelul de regresie liniară, vom folosi biblioteca **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Începem prin a separa valorile de intrare (caracteristicile) și rezultatul așteptat (eticheta) în tablouri numpy separate:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Reține că a trebuit să aplicăm `reshape` datelor de intrare, pentru ca pachetul de regresie liniară să le interpreteze corect. Regresia liniară așteaptă ca intrarea să fie un tablou 2D, în care fiecare rând al tabloului corespunde unui vector de caracteristici de intrare. În cazul nostru, deoarece avem o singură valoare de intrare, avem nevoie de un tablou cu forma N&times;1, unde N este dimensiunea setului de date.

Apoi, trebuie să împărțim datele în seturi de antrenare și testare, astfel încât să ne putem valida modelul după antrenare:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

În cele din urmă, antrenarea propriu-zisă a modelului de regresie liniară necesită doar două linii de cod. Definim obiectul `LinearRegression` și îl ajustăm la datele noastre folosind metoda `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Obiectul `LinearRegression` obiect după `fit`conține toți coeficienții regresiei, care pot fi accesați folosind `.coef_` proprietatea. În cazul nostru, există un singur coeficient, care ar trebui să fie în jur de `-0.017`. Asta înseamnă că prețurile par să scadă puțin în timp, dar nu foarte mult, aproximativ 2 cenți pe zi. De asemenea, putem accesa punctul de intersecție al regresiei cu axa Y folosind `lin_reg.intercept_` — va fi în jur de `21` în cazul nostru, indicând prețul de la începutul anului.

Pentru a vedea cât de precis este modelul nostru, putem prezice prețurile pe un set de date de test, apoi putem măsura cât de apropiate sunt predicțiile noastre de valorile așteptate. Putem face acest lucru folosind eroarea pătratică medie a rădăcinii (RMSE) , o metrică ce reprezintă rădăcina mediei diferențelor pătratice dintre valorile așteptate și cele prezise.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Eroarea noastră pare să fie de aproximativ 2 puncte, adică ~17%. Nu este prea bine. Un alt indicator al calității modelului este **coeficientul de determinare**, , care poate fi obținut astfel:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Dacă valoarea este 0, înseamnă că modelul nu ține cont de datele de intrare și acționează ca cel mai *slab predictor liniar*, , care este pur și simplu valoarea medie a rezultatului. Valoarea 1 înseamnă că putem prezice perfect toate rezultatele așteptate. În cazul nostru, coeficientul este de aproximativ 0,06, ceea ce este destul de mic.

De asemenea, putem reprezenta grafic datele de test împreună cu dreapta de regresie, pentru a vedea mai bine cum funcționează regresia în cazul nostru:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/ro/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Regresie polinomială

Un alt tip de regresie liniară este regresia polinomială. Uneori există o relație liniară între variabile — cu cât dovleacul are un volum mai mare, cu atât prețul este mai mare —, însă uneori aceste relații nu pot fi reprezentate printr-un plan sau o dreaptă. 

✅ Iată [mai multe exemple](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) de date pentru care s-ar putea folosi regresia polinomială

Priviți din nou relația dintre dată și preț. Vi se pare că această diagramă de dispersie ar trebui neapărat analizată folosind o dreaptă? Prețurile nu pot fluctua? În acest caz, puteți încerca regresia polinomială.

✅ Polinoamele sunt expresii matematice care pot conține una sau mai multe variabile și coeficienți

Regresia polinomială creează o curbă pentru a se potrivi mai bine datelor neliniare. În cazul nostru, dacă includem o variabilă la pătrat `DayOfYear` în datele de intrare, ar trebui să putem aproxima datele cu o curbă parabolică, ce va avea un minim într-un anumit punct al anului.

Scikit-learn include o [API pentru pipeline-uri](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) utilă pentru a combina diferiți pași de procesare a datelor. Un **pipeline** este un lanț de **estimatori**. În cazul nostru, vom crea un pipeline care adaugă mai întâi caracteristici polinomiale modelului, apoi antrenează regresia:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Folosirea `PolynomialFeatures(2)` înseamnă că vom include toate polinoamele de gradul al doilea din datele de intrare. În cazul nostru, asta va însemna doar `DayOfYear`<sup>2</sup>, dar, pentru două variabile de intrare X și Y, se vor adăuga X<sup>2</sup>, XY și Y<sup>2</sup>. Dacă dorim, putem folosi și polinoame de grad superior.

Pipeline-urile pot fi folosite în același mod ca obiectul original `LinearRegression` , adică putem `fit` pipeline-ul, apoi putem folosi `predict` pentru a obține rezultatele predicțiilor:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Pentru a reprezenta grafic curba de aproximare netedă, folosim `np.linspace` pentru a crea un interval uniform de valori de intrare, în loc să reprezentăm direct datele de test neordonate (ceea ce ar produce o linie în zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Iată graficul cu datele de test și curba de aproximare:

<img alt="Polynomial regression" src="../../../../translated_images/ro/poly-results.ee587348f0f1f60b.webp" width="50%" />

Folosind regresia polinomială, putem obține o valoare RMSE puțin mai mică și un coeficient de determinare mai mare, dar diferența nu este semnificativă. Trebuie să ținem cont de alte caracteristici!

> Puteți vedea că prețurile minime ale dovlecilor se înregistrează undeva în jurul Halloweenului. Cum explicați acest lucru? 

🎃 Felicitări, tocmai ați creat un model care poate ajuta la prezicerea prețului dovlecilor pentru plăcintă. Probabil ați putea repeta aceeași procedură pentru toate soiurile de dovleac, dar ar fi obositor. Să învățăm acum cum să ținem cont de soiul dovleacului în modelul nostru!

## Caracteristici categoriale

Într-o lume ideală, am dori să putem prezice prețurile pentru diferite soiuri de dovleac folosind același model. Totuși, coloana `Variety` este puțin diferită de coloane precum `Month`, deoarece conține valori nenumerice. Astfel de coloane se numesc **categoriale**.

[![ML pentru începători - Predicții cu caracteristici categoriale folosind regresia liniară](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Dați clic pe imaginea de mai sus pentru o scurtă prezentare video despre utilizarea caracteristicilor categoriale.

Aici puteți vedea cum depinde prețul mediu de soi:

<img alt="Average price by variety" src="../../../../translated_images/ro/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Pentru a ține cont de soi, trebuie mai întâi să îl convertim într-o formă numerică, adică să îl **codificăm** . Există mai multe moduri de a face acest lucru:

* Codificarea **numerică simplă** va crea un tabel cu diferitele soiuri, apoi va înlocui numele soiului cu un index din acel tabel. Aceasta nu este cea mai bună idee pentru regresia liniară, deoarece regresia liniară folosește valoarea numerică efectivă a indexului și o adaugă la rezultat, înmulțind-o cu un coeficient. În cazul nostru, relația dintre numărul indexului și preț este clar neliniară, chiar dacă ne asigurăm că indicii sunt ordonați într-un anumit mod.
* **Codificarea one-hot** va înlocui coloana `Variety` cu 4 coloane diferite, câte una pentru fiecare soi. Fiecare coloană va conține `1` dacă rândul corespunzător aparține unui anumit soi și `0` în caz contrar. Asta înseamnă că regresia liniară va avea patru coeficienți, câte unul pentru fiecare soi de dovleac, care va reprezenta „prețul de pornire” (sau, mai degrabă, „prețul suplimentar”) pentru soiul respectiv.

Codul de mai jos arată cum putem codifica one-hot un soi:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | DE POVESTE | MINIATURĂ | SOIURI DE MOȘTENIRE MIXTE | PENTRU PLĂCINTĂ
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Pentru a antrena regresia liniară folosind ca intrare soiul codificat one-hot, trebuie doar să inițializăm `X` și `y` corect datele:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Restul codului este identic cu cel folosit mai sus pentru a antrena regresia liniară. Dacă îl încercați, veți vedea că eroarea pătratică medie este aproximativ aceeași, dar coeficientul de determinare este mult mai mare (~77%). Pentru a obține predicții și mai precise, putem ține cont de mai multe caracteristici categoriale, precum și de caracteristici numerice, cum ar fi `Month` sau `DayOfYear`. Pentru a obține un singur tablou mare de caracteristici, putem folosi `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Aici ținem cont și de `City` și de `Package` tip, ceea ce ne oferă o valoare RMSE de 2,84 (10.5%)și un coeficient de determinare de 0,94!

## Punând totul cap la cap

Pentru a crea cel mai bun model, putem folosi împreună datele (categoriale codificate one-hot și numerice) din exemplul de mai sus și regresia polinomială. Iată codul complet, pentru comoditate:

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

Astfel, ar trebui să obținem cel mai bun coeficient de determinare, de aproape 97%, și RMSE=2,23 (~eroare de predicție de 8%).

| Model | RMSE | Coeficient de determinare |
|-------|-----|---------------|
| `DayOfYear` Liniar | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomial | 2.73 (17.0%) | 0.08 |
| `Variety` Liniar | 5.24 (19.7%) | 0.77 |
| Liniar cu toate caracteristicile | 2.84 (10.5%) | 0.94 |
| Polinomial cu toate caracteristicile | 2.23 (8.25%) | 0.97 |

🏆 Bravo! Ați creat patru modele de regresie într-o singură lecție și ați îmbunătățit calitatea modelului până la 97%. În ultima secțiune despre regresie, veți învăța despre regresia logistică, folosită pentru a determina categoriile. 

---
## 🚀 Provocare

Testați mai multe variabile diferite în acest notebook pentru a vedea cum se corelează corelația cu precizia modelului.

## [Test după lecție](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Recapitulare și studiu individual

În această lecție am învățat despre regresia liniară. Există și alte tipuri importante de regresie. Citiți despre tehnicile Stepwise, Ridge, Lasso și Elasticnet. Un curs bun pentru a afla mai multe este [cursul Stanford de învățare statistică](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Temă 

[Construiți un model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->