# Izradite regresijski model pomoću Scikit-learna: četiri pristupa regresiji

## Napomena za početnike

Linearna regresija upotrebljava se kada želimo predvidjeti **brojčanu vrijednost** (primjerice cijenu kuće, temperaturu ili prodaju).
Funkcionira tako da pronalazi pravac koji najbolje prikazuje odnos između ulaznih značajki i izlaza.

U ovoj ćemo se lekciji usredotočiti na razumijevanje koncepta prije nego što istražimo naprednije tehnike regresije.
![Infografika o linearnoj i polinomnoj regresiji](../../../../translated_images/hr/linear-polynomial.5523c7cb6576ccab.webp)
> Infografiku izradila [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Ova je lekcija dostupna u jeziku R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Uvod 

Dosad ste na primjeru podataka iz skupa podataka o cijenama bundeva, koji ćemo upotrebljavati tijekom cijele lekcije, istražili što je regresija. Također ste ih vizualizirali pomoću biblioteke Matplotlib.

Sada ste spremni pobliže istražiti regresiju u strojnom učenju. Vizualizacija vam omogućuje da shvatite podatke, ali prava snaga strojnog učenja proizlazi iz _uvježbavanja modela_. Modeli se uvježbavaju na povijesnim podacima kako bi automatski prepoznali ovisnosti u podacima te vam omogućili predviđanje ishoda za nove podatke koje model još nije vidio.

U ovoj ćete lekciji saznati više o dvjema vrstama regresije: _osnovnoj linearnoj regresiji_ i _polinomnoj regresiji_, te matematici na kojoj se te tehnike temelje. Ti će nam modeli omogućiti predviđanje cijena bundeva na temelju različitih ulaznih podataka. 

[![Strojno učenje za početnike – razumijevanje linearne regresije](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Kliknite sliku iznad za kratak videozapis s pregledom linearne regresije.

> U ovom kurikulumu pretpostavljamo minimalno matematičko predznanje i nastojimo sadržaj učiniti pristupačnim polaznicima iz drugih područja. Zato obratite pozornost na napomene, 🧮 matematička pojašnjenja, dijagrame i druge alate za učenje koji će vam pomoći u razumijevanju.

### Preduvjet

Dosad biste se već trebali upoznati sa strukturom podataka o bundevama koje proučavamo. Unaprijed su učitani i očišćeni u priloženoj datoteci ove lekcije _notebook.ipynb_ . U toj se datoteci cijena bundeva prikazuje po bušelu u novom podatkovnom okviru. Provjerite možete li pokrenuti te bilježnice u jezgrama u Visual Studio Codeu.

### Priprema

Podsjetimo, učitavate ove podatke kako biste im mogli postavljati pitanja. 

- Kada je najbolje vrijeme za kupnju bundeva? 
- Koju cijenu mogu očekivati za sanduk minijaturnih bundeva?
- Trebam li ih kupiti u košarama od pola bušela ili u kutiji od/9 bušela?
Nastavimo istraživati ove podatke.

U prethodnoj ste lekciji izradili podatkovni okvir Pandas i ispunili ga dijelom izvornog skupa podataka, standardizirajući cijene po bušelu. Međutim, na taj ste način prikupili samo oko 400 podatkovnih točaka i to samo za jesenske mjesece. 

Pogledajte podatke koje smo unaprijed učitali u priloženu bilježnicu ove lekcije. Podaci su unaprijed učitani, a početni dijagram raspršenja prikazuje podatke o mjesecima. Možda ćemo čišćenjem podataka dobiti nešto detaljniji uvid u njihovu prirodu.

## Pravac linearne regresije

Kao što ste naučili u 1. lekciji, cilj linearne regresije jest ucrtati pravac kako bismo:

- **prikazali odnose među varijablama**. prikazali odnos među varijablama
- **izradili predviđanja**. precizno predvidjeli gdje bi se nova podatkovna točka nalazila u odnosu na taj pravac. 
 
Uobičajeno je da se za **regresiju najmanjih kvadrata** ucrtava takav pravac. Izraz „najmanjih kvadrata” odnosi se na postupak minimiziranja ukupne pogreške u našem modelu. Za svaku podatkovnu točku mjerimo okomitu udaljenost (koja se naziva rezidualom) između stvarne točke i našeg regresijskog pravca.  

Te udaljenosti kvadriramo iz dvaju glavnih razloga:  

1. **Veličina, a ne smjer:** Želimo da pogrešku od -5 tretiramo jednako kao pogrešku od +5. Kvadriranjem sve vrijednosti postaju pozitivne.  

2. **Kažnjavanje odstupajućih vrijednosti:** Kvadriranjem se većim pogreškama pridaje veća težina, pa se pravac približava točkama koje su daleko.  

Zatim zbrojimo sve te kvadrirane vrijednosti. Cilj nam je pronaći određeni pravac za koji je konačni zbroj najmanji (najmanja moguća vrijednost)— otuda naziv „najmanjih kvadrata”.  

> **🧮 Pokažite mi matematiku** 
> 
> Taj se pravac, koji se naziva _pravac najbolje prilagodbe_ može prikazati pomoću [jednadžbe](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` predstavlja „objašnjavajuću varijablu”. `Y` predstavlja „zavisnu varijablu”. Nagib pravca je `b` a `a` je odsječak na osi y, odnosno vrijednost od `Y` kada `X = 0`. 
>
>![izračunati nagib](../../../../translated_images/hr/slope.f3c9d5910ddbfcf9.webp)
>
> Najprije izračunajte nagib `b`. Infografiku izradila [Jen Looper](https://twitter.com/jenlooper)
>
> Drugim riječima, u kontekstu izvornog pitanja o našim podacima o bundevama: „predvidjeti cijenu bundeve po bušelu prema mjesecu”, `X` odnosilo bi se na cijenu, a `Y` odnosilo bi se na mjesec prodaje. 
>
>![dovršiti jednadžbu](../../../../translated_images/hr/calculation.a209813050a1ddb1.webp)
>
> Izračunajte vrijednost Y. Ako plaćate oko $4, mora biti travanj! Infografiku izradila [Jen Looper](https://twitter.com/jenlooper)
>
> Matematika kojom se izračunava pravac mora uzeti u obzir njegov nagib, koji ovisi i o odsječku, odnosno mjestu na kojem se `Y` nalazi kada je `X = 0`.
>
> Postupak izračunavanja tih vrijednosti možete pogledati na web-mjestu [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Posjetite i [ovaj kalkulator najmanjih kvadrata](https://www.mathsisfun.com/data/least-squares-calculator.html) kako biste vidjeli kako vrijednosti brojeva utječu na pravac.

## Korelacija

Još jedan pojam koji trebate razumjeti jest **koeficijent korelacije** između zadanih varijabli X i Y. Taj koeficijent možete brzo vizualizirati pomoću dijagrama raspršenja. Dijagram s podatkovnim točkama raspoređenima duž urednog pravca ima visoku korelaciju, dok dijagram s točkama razasutima posvuda između X i Y ima nisku korelaciju.

Dobar model linearne regresije imat će visok (bliži 1 nego 0) koeficijent korelacije dobiven metodom regresije najmanjih kvadrata s regresijskim pravcem.

✅ Pokrenite bilježnicu priloženu ovoj lekciji i pogledajte dijagram raspršenja mjeseca i cijene. Čini li vam se, na temelju vizualne procjene dijagrama, da postoji visoka ili niska korelacija između mjeseca i cijene bundeva? Mijenja li se to ako upotrijebite precizniju mjeru umjesto `Month`, primjerice *dana u godini* (odnosno broja dana od početka godine)?

U kodu u nastavku pretpostavit ćemo da smo očistili podatke i dobili podatkovni okvir naziva `new_pumpkins`, sličan sljedećem:

ID | Mjesec | DanUGodini | Sorta | Grad | Pakiranje | Najniža cijena | Najviša cijena | Cijena
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Kod za čišćenje podataka dostupan je u datoteci [`notebook.ipynb`](notebook.ipynb). Proveli smo iste korake čišćenja kao u prethodnoj lekciji i izračunali stupac `DayOfYear` pomoću sljedećeg izraza: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Sada kada razumijete matematiku na kojoj se temelji linearna regresija, izradimo regresijski model da bismo provjerili možemo li predvidjeti koje će pakiranje bundeva imati najpovoljniju cijenu. Nekome tko kupuje bundeve za blagdanski nasad bundeva ta bi informacija mogla pomoći da odabere najpovoljnija pakiranja za svoj nasad.

## Traženje korelacije

[![Strojno učenje za početnike – traženje korelacije: ključ linearne regresije](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Kliknite sliku iznad za kratak videozapis s pregledom korelacije.

Iz prethodne ste lekcije vjerojatno vidjeli da prosječna cijena za različite mjesece izgleda ovako:

<img alt="Average price by month" src="../../../../translated_images/hr/barchart.a833ea9194346d76.webp" width="50%"/>

To upućuje na postojanje korelacije, pa možemo pokušati uvježbati model linearne regresije kako bismo predvidjeli odnos između `Month` i `Price`, odnosno između `DayOfYear` i `Price`. Evo dijagrama raspršenja koji prikazuje potonji odnos:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hr/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Provjerimo postoji li korelacija pomoću funkcije `corr` :

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Čini se da je korelacija prilično slaba, -0.15 prema `Month` i -0.17 prema `DayOfYear`, no možda postoji još jedan važan odnos. Čini se da postoje različite skupine cijena koje odgovaraju različitim sortama bundeva. Da bismo provjerili tu pretpostavku, iscrtajmo svaku kategoriju bundeva drugom bojom. Dodavanjem parametra `ax` funkciji `scatter` možemo iscratati sve točke na istom grafikonu:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hr/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Naše istraživanje pokazuje da sorta više utječe na ukupnu cijenu nego sam datum prodaje. To možemo vidjeti na stupčastom grafikonu:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/hr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Zasad se usredotočimo samo na jednu sortu bundeva, „pie type”, i pogledajmo kako datum utječe na cijenu:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/hr/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Ako sada izračunamo korelaciju između `Price` i `DayOfYear` pomoću funkcije `corr` , dobit ćemo otprilike `-0.27` — što znači da ima smisla uvježbati model za predviđanje.

> Prije uvježbavanja modela linearne regresije važno je provjeriti jesu li naši podaci čisti. Linearna regresija ne funkcionira dobro s nedostajućim vrijednostima, pa ima smisla ukloniti sve prazne ćelije:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Drugi je pristup zamijeniti te prazne vrijednosti srednjim vrijednostima iz odgovarajućeg stupca.

## Jednostavna linearna regresija

[![Strojno učenje za početnike – linearna i polinomna regresija pomoću Scikit-learna](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Kliknite sliku iznad za kratak videozapis s pregledom linearne i polinomne regresije.

Za uvježbavanje modela linearne regresije upotrijebit ćemo biblioteku **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Najprije razdvajamo ulazne vrijednosti (značajke) i očekivani izlaz (oznaku) u zasebne polja numpy:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Imajte na umu da smo morali izvršiti `reshape` nad ulaznim podacima kako bi ih paket za linearnu regresiju ispravno razumio. Linearna regresija očekuje dvodimenzionalno polje kao ulaz, pri čemu svaki redak polja odgovara vektoru ulaznih značajki. Budući da imamo samo jedan ulaz, potrebno nam je polje oblika N&times;× 1, gdje je N veličina skupa podataka.

Zatim trebamo podijeliti podatke na skupove za treniranje i testiranje kako bismo nakon treniranja mogli provjeriti valjanost modela:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Konačno, za treniranje samog modela linearne regresije potrebna su samo dva retka koda. Definiramo objekt `LinearRegression` i prilagođavamo ga podacima pomoću metode `fit` :

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` nakon `fit`iranja sadrži sve koeficijente regresije, kojima možemo pristupiti pomoću `.coef_` svojstva. U našem slučaju postoji samo jedan koeficijent, koji bi trebao biti oko `-0.017`. To znači da se čini da cijene s vremenom malo padaju, ali ne previše — oko 2 centa dnevno. Također možemo pristupiti odsječku regresijskog pravca na osi Y pomoću `lin_reg.intercept_` — iznosit će oko `21` u našem slučaju, što označava cijenu na početku godine.

Da bismo vidjeli koliko je naš model točan, možemo predvidjeti cijene na testnom skupu podataka, a zatim izmjeriti koliko su naša predviđanja blizu očekivanih vrijednosti. To možemo učiniti pomoću korijena srednje kvadratne pogreške (RMSE) , metrike koja predstavlja korijen srednje vrijednosti svih kvadriranih razlika između očekivanih i predviđenih vrijednosti.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Čini se da je naša pogreška oko 2 boda, odnosno ~17 %. Nije baš dobro. Drugi pokazatelj kvalitete modela je **koeficijent determinacije**, , koji se može dobiti ovako:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Ako je vrijednost 0, to znači da model ne uzima u obzir ulazne podatke i ponaša se kao *najgori linearni prediktor*, , koji je jednostavno srednja vrijednost rezultata. Vrijednost 1 znači da možemo savršeno predvidjeti sve očekivane izlaze. U našem slučaju koeficijent je oko 0,06, što je prilično nisko.

Također možemo prikazati testne podatke zajedno s regresijskim pravcem kako bismo bolje vidjeli kako regresija funkcionira u našem slučaju:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/hr/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polinomna regresija

Druga vrsta linearne regresije je polinomna regresija. Iako ponekad postoji linearna veza između varijabli — što je bundeva veća po volumenu, to joj je cijena viša — ponekad se te veze ne mogu prikazati ravninom ili pravcem. 

✅ Evo [još nekoliko primjera](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) podataka za koje bi se mogla upotrijebiti polinomna regresija

Ponovno pogledajte odnos između datuma i cijene. Čini li se da ovaj dijagram raspršenja nužno treba analizirati pravcem? Zar cijene ne mogu oscilirati? U ovom slučaju možete isprobati polinomnu regresiju.

✅ Polinomi su matematički izrazi koji se mogu sastojati od jedne ili više varijabli i koeficijenata

Polinomna regresija stvara zakrivljeni pravac kako bi bolje pristajao nelinearnim podacima. U našem slučaju, ako u ulazne podatke uključimo kvadriranu `DayOfYear` varijablu, trebali bismo moći prilagoditi podatke paraboličnoj krivulji koja će imati minimum u nekoj točki tijekom godine.

Scikit-learn sadrži koristan [API za cjevovode](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) za povezivanje različitih koraka obrade podataka. Cjevovod **je niz** procjenitelja **među kojima**. U našem slučaju izradit ćemo cjevovod koji najprije dodaje polinomske značajke u naš model, a zatim trenira regresiju:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Upotreba `PolynomialFeatures(2)` znači da ćemo uključiti sve polinome drugog stupnja iz ulaznih podataka. U našem slučaju to će značiti samo `DayOfYear`<sup>2</sup>, no uz dvije ulazne varijable X i Y dodale bi se varijable X<sup>2</sup>, XY i Y<sup>2</sup>. Ako želimo, možemo upotrijebiti i polinome višeg stupnja.

Cjevovodi se mogu upotrebljavati na isti način kao izvorni `LinearRegression` objekt, tj. možemo `fit` cjevovod, a zatim upotrijebiti `predict` za dobivanje rezultata predviđanja:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Za prikaz glatke aproksimacijske krivulje upotrebljavamo `np.linspace` kako bismo stvorili ravnomjeran raspon ulaznih vrijednosti, umjesto da izravno prikazujemo neuređene testne podatke (koji bi stvorili cik-cak liniju):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Evo grafikona s testnim podacima i aproksimacijskom krivuljom:

<img alt="Polynomial regression" src="../../../../translated_images/hr/poly-results.ee587348f0f1f60b.webp" width="50%" />

Polinomnom regresijom možemo postići nešto niži RMSE i viši koeficijent determinacije, no ne znatno. Moramo uzeti u obzir i druge značajke!

> Kao što vidite, najniže cijene bundeva zabilježene su otprilike oko Noći vještica. Kako to možete objasniti? 

🎃 Čestitamo, upravo ste izradili model koji može pomoći u predviđanju cijene bundeva za pitu. Vjerojatno biste mogli ponoviti isti postupak za sve vrste bundeva, no to bi bilo zamorno. Sada ćemo naučiti kako u model uzeti u obzir i sortu bundeve!

## Kategoričke značajke

U idealnom slučaju želimo moći predviđati cijene različitih sorti bundeva pomoću istog modela. Međutim, stupac `Variety` donekle se razlikuje od stupaca poput `Month`, jer sadrži nenumeričke vrijednosti. Takvi se stupci nazivaju **kategoričkima**.

[![Strojno učenje za početnike – predviđanja s kategoričkim značajkama pomoću linearne regresije](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Kliknite gornju sliku za kratak pregled upotrebe kategoričkih značajki.

Ovdje možete vidjeti kako prosječna cijena ovisi o sorti:

<img alt="Average price by variety" src="../../../../translated_images/hr/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Kako bismo uzeli u obzir sortu, najprije je moramo pretvoriti u numerički oblik ili je **kodirati** . To možemo učiniti na nekoliko načina:

* Jednostavno **numeričko kodiranje** izradit će tablicu različitih sorti, a zatim naziv sorte zamijeniti indeksom u toj tablici. To nije najbolja ideja za linearnu regresiju jer linearna regresija uzima stvarnu numeričku vrijednost indeksa i pribraja je rezultatu pomnoženu nekim koeficijentom. U našem slučaju odnos između broja indeksa i cijene očito nije linearan, čak i ako osiguramo da su indeksi poredani na neki određeni način.
* **Jedno-vruće kodiranje** zamijenit će stupac `Variety` s 4 različita stupca, po jednim za svaku sortu. Svaki stupac sadržavat će `1` ako je odgovarajući redak određene sorte, a `0` u suprotnom. To znači da će u linearnoj regresiji postojati četiri koeficijenta, po jedan za svaku sortu bundeve, koji određuju „početnu cijenu“ (odnosno „dodatnu cijenu“) za tu određenu sortu.

Kod u nastavku pokazuje kako možemo jedno-vruće kodirati sortu:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Da bismo trenirali linearnu regresiju koristeći jedno-vruće kodiranu sortu kao ulaz, samo trebamo inicijalizirati `X` i `y` ispravno pripremiti podatke:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Ostatak koda jednak je onome što smo upotrijebili iznad za treniranje linearne regresije. Ako ga isprobate, vidjet ćete da je srednja kvadratna pogreška približno jednaka, ali dobivamo mnogo veći koeficijent determinacije (~77%). Za još točnija predviđanja možemo uzeti u obzir više kategoričkih značajki, kao i numeričke značajke, primjerice `Month` ili `DayOfYear`. Za dobivanje jednog velikog niza značajki možemo upotrijebiti `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Ovdje uzimamo u obzir i `City` i `Package` vrstu, što nam daje RMSE 2,84 (10.5%)(10,5 %) i koeficijent determinacije 0,94!

## Objedinimo sve

Kako bismo izradili najbolji model, možemo upotrijebiti kombinirane (kategoričke značajke kodirane jedno-vrućim kodiranjem + numeričke značajke) podatke iz gornjeg primjera zajedno s polinomnom regresijom. Radi lakšeg snalaženja, evo cijelog koda:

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

Trebali bismo dobiti najbolji koeficijent determinacije, gotovo 97 %, i RMSE = 2,23 (~8 % pogreške predviđanja).

| Model | RMSE | Koeficijent determinacije |
|-------|-----|---------------|
| `DayOfYear` Linearna | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polinomna | 2.73 (17.0%) | 0.08 |
| `Variety` Linearna | 5.24 (19.7%) | 0.77 |
| Linearna, sve značajke | 2.84 (10.5%) | 0.94 |
| Polinomna, sve značajke | 2.23 (8.25%) | 0.97 |

🏆 Bravo! U jednoj ste lekciji izradili četiri regresijska modela i poboljšali kvalitetu modela na 97 %. U završnom odjeljku o regresiji naučit ćete o logističkoj regresiji za određivanje kategorija. 

---
## 🚀 Izazov

Isprobajte nekoliko različitih varijabli u ovoj bilježnici kako biste vidjeli kako korelacija odgovara točnosti modela.

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Ponavljanje i samostalno učenje

U ovoj smo lekciji naučili o linearnoj regresiji. Postoje i druge važne vrste regresije. Pročitajte o tehnikama Stepwise, Ridge, Lasso i Elasticnet. Dobar tečaj za daljnje učenje je [tečaj statističkog učenja sa Stanforda](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Zadatak 

[Izradite model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->