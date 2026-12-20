# Regressioonimudeli loomine Scikit-learniga: regressioon neljal viisil

## Märkus algajale

Lineaarset regressiooni kasutatakse siis, kui soovime ennustada **arvväärtust** (näiteks maja hinda, temperatuuri või müüki).
See leiab sirge, mis kujutab kõige paremini sisendtunnuste ja väljundi vahelist seost.

Selles õppetunnis keskendume mõiste mõistmisele enne edasijõudnumate regressioonitehnikate uurimist.
![Lineaarse ja polünoomse regressiooni infograafik](../../../../translated_images/et/linear-polynomial.5523c7cb6576ccab.webp)
> Infograafiku autor [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Loengueelne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [See õppetund on saadaval R-is!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Sissejuhatus 

Seni oled uurinud regressiooni mõistet, kasutades kõrvitsate hinnastamise andmestikust kogutud näidisandmeid, mida kasutame kogu selle õppetunni vältel. Samuti oled neid andmeid Matplotlibi abil visualiseerinud.

Nüüd oled valmis masinõppes regressiooniga põhjalikumalt tutvuma. Visualiseerimine aitab andmetest aru saada, kuid masinõppe tegelik jõud peitub _mudelite treenimises_. Mudeleid treenitakse ajalooliste andmete põhjal, et jäädvustada automaatselt andmete sõltuvused. Need võimaldavad ennustada tulemusi uute andmete põhjal, mida mudel pole varem näinud.

Selles õppetunnis saad rohkem teada kahest regressioonitüübist: _lihtsast lineaarsest regressioonist_ ja _polünoomsest regressioonist_, ning nende meetodite aluseks olevast matemaatikast. Nende mudelite abil saame eri sisendandmete põhjal kõrvitsate hindu ennustada. 

[![Masinõpe algajatele – lineaarse regressiooni mõistmine](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest ülevaatevideot lineaarsest regressioonist.

> Kogu õppekava puhul eeldame, et matemaatikateadmised on minimaalsed, ning püüame teha materjali kättesaadavaks ka teiste valdkondade õppuritele. Seepärast jälgi mõistmist toetavaid märkusi, 🧮 selgitusi, diagramme ja muid õppevahendeid.

### Eelteadmised

Nüüdseks peaksid tundma uuritavate kõrvitsaandmete struktuuri. Need on selle õppetunni _notebook.ipynb_ failis juba laaditud ja puhastatud. Failis kuvatakse kõrvitsa hind uues andmeraamis buššeli kohta. Veendu, et saad neid märkmikke käitada Visual Studio Code'i kernelites.

### Ettevalmistus

Tuletame meelde, et laadid need andmed selleks, et esitada nende kohta küsimusi. 

- Millal on parim aeg kõrvitsaid osta? 
- Millist hinda võib oodata karbitäie minikõrvitsate eest?
- Kas peaksin ostma need poole buššeli korvides või 1 1/9-buššeli kastis?
Uurime neid andmeid edasi.

Eelmises õppetunnis lõid Pandase andmeraami ja täitsid selle osaga algsest andmestikust, standardides hinnad buššeli kohta. Nii toimides said aga koguda umbes 400 andmepunkti ja ainult sügiskuude kohta. 

Vaata selle õppetunniga kaasnevas märkmikus eellaaditud andmeid. Andmed on juba laaditud ja algne hajuvusdiagramm näitab kuude andmeid. Võib-olla saame andmete olemusest veidi täpsema ülevaate, kui neid põhjalikumalt puhastame.

## Lineaarse regressiooni sirge

Nagu õppisid 1. õppetunnis, on lineaarse regressiooni eesmärk joonistada sirge, mis aitab:

- **näidata muutujatevahelisi seoseid**. näidata muutujatevahelist seost
- **teha ennustusi**. ennustada täpselt, kuhu uus andmepunkt selle sirge suhtes jääks. 
 
Tavaliselt kasutatakse sellise sirge joonistamiseks **vähimruutude regressiooni** . Mõiste „vähimruudud“ viitab protsessile, millega minimeeritakse meie mudeli koguviga. Iga andmepunkti korral mõõdame vertikaalset kaugust (mida nimetatakse jäägiks) tegeliku punkti ja regressioonisirge vahel.  

Ruutu tõstame need kaugused kahel peamisel põhjusel:  

1. **Suurus, mitte suund:** Soovime käsitleda viga -5 samamoodi nagu viga +5. Ruutu tõstmine muudab kõik väärtused positiivseks.  

2. **Äärmuslike väärtuste suurem karistamine:** Ruutu tõstmine annab suurematele vigadele suurema kaalu ja sunnib sirget jääma kaugel asuvatele punktidele lähemale.  

Seejärel liidame kõik need ruudus väärtused kokku. Meie eesmärk on leida konkreetne sirge, mille korral see summa on võimalikult väike (väikseim võimalik väärtus)– sellest ka nimi „vähimruudud“.  

> **🧮 Näita mulle matemaatikat** 
> 
> Seda sirget, mida nimetatakse _parima sobivusega sirgeks_ saab väljendada [võrrandiga](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` on „selgitav muutuja“. `Y` on „sõltuv muutuja“. Sirge tõus on `b` ja `a` on y-telje lõikepunkt, mis tähistab väärtust `Y` kui `X = 0`. 
>
>![arvuta tõus](../../../../translated_images/et/slope.f3c9d5910ddbfcf9.webp)
>
> Kõigepealt arvuta tõus `b`. Infograafiku autor [Jen Looper](https://twitter.com/jenlooper)
>
> Teisisõnu, kui lähtuda meie kõrvitsaandmete algsest küsimusest „ennusta kõrvitsa buššeli hinda kuu järgi“, `X` tähistaks hinda ja `Y` tähistaks müügikuud. 
>
>![koosta võrrand](../../../../translated_images/et/calculation.a209813050a1ddb1.webp)
>
> Arvuta Y väärtus. Kui maksad umbes $4, peab tegu olema aprilliga! Infograafiku autor [Jen Looper](https://twitter.com/jenlooper)
>
> Sirge arvutamise matemaatika peab näitama sirge tõusu, mis sõltub ka vabaliikmest ehk sellest, kus `Y` asub, kui `X = 0`.
>
> Nende väärtuste arvutamise meetodit saad vaadata veebisaidil [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) . Külasta ka [seda vähimruutude kalkulaatorit](https://www.mathsisfun.com/data/least-squares-calculator.html) ja vaata, kuidas arvväärtused sirget mõjutavad.

## Korrelatsioon

Veel üks mõiste, mida tuleb mõista, on **korrelatsioonikordaja** antud X- ja Y-muutuja vahel. Hajuvusdiagrammi abil saad seda kordajat kiiresti visualiseerida. Kui andmepunktid paiknevad korrapärase joonena, on korrelatsioon tugev; kui need paiknevad X- ja Y-telje vahel hajusalt, on korrelatsioon nõrk.

Hea lineaarse regressiooni mudeli korrelatsioonikordaja on (pigem 1-le kui 0-le lähemal) vähimruutude regressioonimeetodiga arvutatud regressioonisirge korrelatsioonikordaja.

✅ Käivita selle õppetunniga kaasnev märkmik ja vaata kuu ja hinna hajuvusdiagrammi. Kas kõrvitsate müügi kuu ja hinna vaheline seos näib hajuvusdiagrammi visuaalse tõlgenduse põhjal tugeva või nõrga korrelatsioonina? Kas see muutub, kui kasutad täpsemat mõõdikut, mitte `Month`, näiteks *aastapäeva* (ehk päevade arvu alates aasta algusest)?

Allolevas koodis eeldame, et andmed on puhastatud ja meil on andmeraam nimega `new_pumpkins`, näiteks järgmine:

ID | Kuu | Aastapäev | Sort | Linn | Pakend | Madalaim hind | Kõrgeim hind | Hind
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> Andmete puhastamise kood on saadaval failis [`notebook.ipynb`](notebook.ipynb). Tegime samad puhastustoimingud nagu eelmises õppetunnis ja arvutasime `DayOfYear` veeru järgmise avaldise abil: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Nüüd, kui mõistad lineaarse regressiooni matemaatilist tausta, loome regressioonimudeli ja vaatame, kas suudame ennustada, millise kõrvitsapakendi hind on kõige soodsam. Pühade ajal kõrvitsapeenra jaoks kõrvitsaid ostval inimesel võib seda teavet vaja minna, et kõrvitsapakendite ostmist optimeerida.

## Korrelatsiooni otsimine

[![Masinõpe algajatele – korrelatsiooni otsimine: lineaarse regressiooni võti](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest ülevaatevideot korrelatsioonist.

Eelmisest õppetunnist oled ilmselt näinud, et eri kuude keskmine hind näeb välja järgmine:

<img alt="Average price by month" src="../../../../translated_images/et/barchart.a833ea9194346d76.webp" width="50%"/>

See viitab võimalikule korrelatsioonile ning võime proovida treenida lineaarse regressiooni mudelit, et ennustada seost muutujate `Month` ja `Price`vahel või muutujate `DayOfYear` ja `Price`vahel. Siin on hajuvusdiagramm, mis näitab viimast seost:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/et/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Vaatame, kas korrelatsioon on olemas, kasutades `corr` funktsiooni:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Näib, et korrelatsioon on üsna väike: meetodi `Month` järgi -0.15 ja meetodi `DayOfYear`järgi -0.17, kuid võib leiduda veel üks oluline seos. Näib, et eri kõrvitsasortidele vastavad erinevad hinnaklastrid. Selle oletuse kinnitamiseks joonistame iga kõrvitsakategooria eri värviga. Edastades `ax` parameetri `scatter` joonistamisfunktsioonile, saame kuvada kõik punktid samal graafikul:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/et/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Uurimine viitab sellele, et sort mõjutab koguhinda rohkem kui tegelik müügikuupäev. Seda näeme tulpdiagrammil:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/et/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Keskendume praegu vaid ühele kõrvitsasordile, „pirukatüüpi“ kõrvitsale, ja vaatame, kuidas kuupäev hinda mõjutab:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/et/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Kui arvutame nüüd korrelatsiooni muutujate `Price` ja `DayOfYear` vahel, kasutades `corr` funktsiooni, saame ligikaudu `-0.27` — see tähendab, et ennustusmudeli treenimine on mõistlik.

> Enne lineaarse regressiooni mudeli treenimist on oluline veenduda, et meie andmed on puhtad. Lineaarne regressioon ei toimi hästi puuduvate väärtustega, seega tasub kõik tühjad lahtrid eemaldada:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Teine võimalus oleks asendada need puuduvad väärtused vastava veeru keskmiste väärtustega.

## Lihtne lineaarne regressioon

[![Masinõpe algajatele – lineaarne ja polünoomne regressioon Scikit-learniga](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Klõpsa ülaloleval pildil, et vaadata lühikest ülevaatevideot lineaarsest ja polünoomsest regressioonist.

Lineaarse regressiooni mudeli treenimiseks kasutame teeki **Scikit-learn** .

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Alustame sisendväärtuste ehk (tunnuste) ja eeldatava väljundi ehk (sildi) eraldamisega eri numpy-massiividesse:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Pane tähele, et pidime sisendandmetega tegema teisenduse `reshape` , et lineaarse regressiooni pakett neid õigesti mõistaks. Lineaarne regressioon ootab sisendina kahemõõtmelist massiivi, kus iga rida vastab sisendtunnuste vektorile. Kuna meil on ainult üks sisend, vajame massiivi kujuga N&times;1, kus N on andmestiku suurus.

Seejärel peame jagama andmed treening- ja testandmestikuks, et saaksime pärast treenimist mudelit valideerida:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Lõpuks kulub lineaarse regressiooni mudeli treenimiseks vaid kaks koodirida. Määratleme objekti `LinearRegression` ja sobitame selle oma andmetega, kasutades `fit` meetodit:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Objekt `LinearRegression` pärast `fit`imist sisaldab kõiki regressiooni kordajaid, millele pääseb ligi, kasutades `.coef_` atribuuti. Meie puhul on ainult üks kordaja, mis peaks olema umbes `-0.017`. See tähendab, et hinnad näivad aja jooksul veidi langevat, kuid mitte kuigi palju – umbes 2 senti päevas. Samuti pääseme regressioonisirge ja Y-telje lõikepunktile ligi, kasutades `lin_reg.intercept_` — meie puhul on see umbes `21` , mis näitab aasta alguse hinda.

Et näha, kui täpne meie mudel on, saame ennustada testandmestiku hindu ja seejärel mõõta, kui lähedal on ennustused oodatud väärtustele. Selleks saab kasutada ruutkeskmise vea ruutjuurt (RMSE) mõõdikuna, mis on oodatud ja ennustatud väärtuste ruutvahede keskmise ruutjuur.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Meie viga näib olevat umbes 2 punkti ehk ~17%. Mitte eriti hea. Mudeli kvaliteedi teine näitaja on **determinatsioonikordaja**, mille saab leida nii:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Kui väärtus on 0, tähendab see, et mudel ei arvesta sisendandmetega ning toimib kui *halvim lineaarne ennustaja*, mis on lihtsalt tulemuse keskmine väärtus. Väärtus 1 tähendab, et saame kõiki oodatud väljundeid täiuslikult ennustada. Meie puhul on kordaja umbes 0,06, mis on üsna väike.

Samuti saame joonistada testandmed koos regressioonisirgega, et näha paremini, kuidas regressioon meie puhul toimib:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/et/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polünoomne regressioon

Teine lineaarse regressiooni tüüp on polünoomne regressioon. Mõnikord on muutujate vahel lineaarne seos – mida suurem on kõrvitsa ruumala, seda kõrgem on hind –, kuid mõnikord ei saa neid seoseid kujutada tasandi või sirgjoonena. 

✅ Siin on [veel mõned näited](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) andmetest, mille puhul võiks kasutada polünoomset regressiooni

Vaadake uuesti kuupäeva ja hinna vahelist seost. Kas see hajuvusdiagramm näib tingimata sirgjoone abil analüüsitav? Kas hinnad ei või kõikuda? Sel juhul võite proovida polünoomset regressiooni.

✅ Polünoomid on matemaatilised avaldised, mis võivad koosneda ühest või mitmest muutujast ja kordajast

Polünoomne regressioon loob kõverjoone, mis sobitub mittelineaarsete andmetega paremini. Meie puhul, kui lisame sisendandmetesse ruuduga astendatud `DayOfYear` muutuja, peaksime saama sobitada andmed parabooliga, millel on aasta jooksul mingis punktis miinimum.

Scikit-learn sisaldab kasulikku [torujuhtme API-t](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) andmetöötluse eri etappide ühendamiseks. A **torujuhe** on **hindajate**. ahel. Meie puhul loome torujuhtme, mis lisab esmalt mudelile polünoomilised tunnused ja seejärel treenib regressiooni:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Kasutades `PolynomialFeatures(2)` lisame sisendandmetest kõik teise astme polünoomid. Meie puhul tähendab see lihtsalt `DayOfYear`<sup>2</sup>, kuid kahe sisendmuutuja X ja Y korral lisab see X<sup>2</sup>, XY ja Y<sup>2</sup>. Soovi korral võime kasutada ka kõrgema astme polünoome.

Torujuhtmeid saab kasutada samamoodi nagu algset `LinearRegression` objekti; näiteks saame `fit` torujuhtme ja seejärel kasutada `predict` ennustustulemuste saamiseks:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Sujuva lähenduskõvera joonistamiseks kasutame `np.linspace` ühtlase sisendväärtuste vahemiku loomiseks, selle asemel et joonistada otse järjestamata testandmete põhjal (mis tekitaks sakilise joone):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Siin on testandmeid ja lähenduskõverat kujutav graafik:

<img alt="Polynomial regression" src="../../../../translated_images/et/poly-results.ee587348f0f1f60b.webp" width="50%" />

Polünoomse regressiooni abil saame RMSE-d veidi vähendada ja determinatsioonikordajat suurendada, kuid mitte märkimisväärselt. Peame arvesse võtma ka muid tunnuseid!

> Näete, et kõrvitsate madalaimad hinnad on kusagil halloweeni paiku. Kuidas seda selgitada? 

🎃 Palju õnne! Lõite just mudeli, mis aitab ennustada pirukakõrvitsate hinda. Tõenäoliselt saate sama protseduuri korrata kõigi kõrvitsasortide puhul, kuid see oleks tüütu. Järgmisena õpime, kuidas võtta mudelis arvesse ka kõrvitsasorti!

## Kategooriatunnused

Ideaalses maailmas tahame sama mudeli abil ennustada eri kõrvitsasortide hindu. Kuid `Variety` veerg erineb mõnevõrra sellistest veergudest nagu `Month`, sest see sisaldab mittenumbrilisi väärtusi. Selliseid veerge nimetatakse **kategoorilisteks**.

[![Masinõpe algajatele – kategooriatunnuste põhjal ennustamine lineaarse regressiooniga](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Lühikese ülevaate saamiseks kategooriatunnuste kasutamisest klõpsake ülaloleval pildil.

Siin näete, kuidas keskmine hind sõltub sordist:

<img alt="Average price by variety" src="../../../../translated_images/et/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Sordi arvessevõtmiseks peame selle esmalt teisendama arvuliseks kujuks ehk **kodeerima** selle. Selleks on mitu võimalust:

* Lihtne **arvuline kodeering** koostab eri sortidest tabeli ja asendab seejärel sordi nime tabelis oleva indeksiga. Lineaarse regressiooni puhul pole see parim mõte, sest lineaarne regressioon kasutab indeksi tegelikku arvväärtust ja liidab selle tulemusele, korrutades mingi kordajaga. Meie puhul on indeksinumbri ja hinna vaheline seos selgelt mittelineaarne, isegi kui tagame, et indeksid on kindlas järjekorras.
* **Ühekuumkodeering** asendab `Variety` veeru nelja eri veeruga, ühe iga sordi kohta. Iga veeru väärtus on `1` kui vastav rida kuulub kindlasse sorti, ja `0` muul juhul. See tähendab, et lineaarses regressioonis on neli kordajat, üks iga kõrvitsasordi kohta; need määravad selle sordi „alghinna“ (või õigemini „lisahinna“) selle konkreetse sordi jaoks.

Allolev kood näitab, kuidas saame sordi ühekuumkodeerida:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | MUINASJUTT | MINIATUUR | SEGATUD PÄRANDSORTIDE SEGU | PIRUKAKÕRVITS
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

Et treenida lineaarset regressiooni, kasutades sisendina ühekuumkodeeritud sorti, peame lihtsalt lähtestama `X` ja `y` andmed õigesti:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Ülejäänud kood on sama, mida kasutasime eespool lineaarse regressiooni treenimiseks. Kui proovite seda, näete, et ruutkeskmine viga on umbes sama, kuid determinatsioonikordaja on palju suurem (~77%). Veelgi täpsemate ennustuste saamiseks saame arvesse võtta rohkem kategooriatunnuseid ja ka arvulisi tunnuseid, näiteks `Month` või `DayOfYear`. Kõigi tunnuste koondamiseks ühte suurde massiivi saame kasutada `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Siin võtame arvesse ka `City` ja `Package` tüüpi, mis annab RMSE väärtuseks 2,84 (10.5%)ja determinatsioonikordajaks 0,94!

## Paneme kõik kokku

Parima mudeli loomiseks saame ühendada (ühekuumkodeeritud kategoorilised ja arvulised) andmed ülaltoodud näitest polünoomse regressiooniga. Mugavuse huvides on siin kogu kood:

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

See peaks andma parima determinatsioonikordaja, peaaegu 97%, ja RMSE=2,23 (~8% ennustusviga).

| Mudel | RMSE | Determinatsioonikordaja |
|-------|-----|---------------|
| `DayOfYear` Lineaarne | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polünoomne | 2.73 (17.0%) | 0.08 |
| `Variety` Lineaarne | 5.24 (19.7%) | 0.77 |
| Kõik tunnused, lineaarne | 2.84 (10.5%) | 0.94 |
| Kõik tunnused, polünoomne | 2.23 (8.25%) | 0.97 |

🏆 Tubli töö! Lõite ühe õppetunni jooksul neli regressioonimudelit ja parandasite mudeli kvaliteedi 97%-ni. Regressiooni viimases osas õpite logistilise regressiooni abil kategooriaid määrama. 

---
## 🚀Väljakutse

Katsetage selles märkmikus mitme eri muutujaga, et näha, kuidas korrelatsioon on seotud mudeli täpsusega.

## [Loengujärgne viktoriin](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Kordamine ja iseseisev õppimine

Selles õppetunnis õppisime lineaarset regressiooni. On ka teisi olulisi regressioonitüüpe. Lugege astmelise regressiooni ning Ridge’i, Lasso ja Elasticneti meetodite kohta. Hea kursus, mis aitab rohkem õppida, on [Stanfordi statistilise õppimise kursus](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Ülesanne 

[Koostage mudel](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Lahtiütlus**:
See dokument on tõlgitud kasutades AI tõlketeenust [Co-op Translator](https://github.com/Azure/co-op-translator). Kuigi me püüdleme täpsuse poole, palun pange tähele, et automatiseeritud tõlgetes võib esineda vigu või ebatäpsusi. Originaaldokument selle emakeeles tuleks pidada autoriteetseks allikaks. Olulise teabe puhul soovitatakse kasutada professionaalset inimtõlget. Me ei vastuta selle tõlkega seotud eksimustest või valesti mõistmistest.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->