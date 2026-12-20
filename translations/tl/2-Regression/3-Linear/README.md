# Bumuo ng regression model gamit ang Scikit-learn: apat na paraan ng regression

## Paalala para sa mga nagsisimula

Ginagamit ang linear regression kapag nais nating hulaan ang isang **halagang numerikal** (halimbawa, presyo ng bahay, temperatura, o benta).
Gumagana ito sa pamamagitan ng paghahanap ng tuwid na linyang pinakamahusay na kumakatawan sa ugnayan ng mga input feature at output.

Sa araling ito, pagtutuunan natin ang pag-unawa sa konsepto bago talakayin ang mas masulong na mga teknik ng regression.
![Infographic na naghahambing ng linear at polynomial regression](../../../../translated_images/tl/linear-polynomial.5523c7cb6576ccab.webp)
> Infographic ni [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Available ang araling ito sa R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Panimula 

Sa ngayon, napag-aralan mo na kung ano ang regression gamit ang halimbawang datos mula sa dataset ng presyo ng kalabasa na gagamitin natin sa buong araling ito. Nailarawan mo rin ito gamit ang Matplotlib.

Handa ka na ngayong magsiyasat nang mas malalim sa regression para sa ML. Nakakatulong ang visualization para maunawaan ang datos, ngunit nagmumula ang tunay na kapangyarihan ng Machine Learning sa _pagsasanay ng mga modelo_. Sinasanay ang mga modelo gamit ang makasaysayang datos upang awtomatikong matukoy ang mga ugnayan sa datos. Nagbibigay-daan din ang mga ito na hulaan ang mga resulta para sa bagong datos na hindi pa nakita ng modelo.

Sa araling ito, mas matututuhan mo ang tungkol sa dalawang uri ng regression: _pangunahing linear regression_ at _polynomial regression_, kasama ang ilang matematikang pinagbabatayan ng mga teknik na ito. Gamit ang mga modelong ito, mahuhulaan natin ang mga presyo ng kalabasa batay sa iba’t ibang input na datos. 

[![ML para sa mga nagsisimula - Pag-unawa sa Linear Regression](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 I-click ang larawan sa itaas para sa maikling pagpapakilala sa linear regression sa pamamagitan ng video.

> Sa buong kurikulum na ito, ipinapalagay naming kaunti lamang ang alam mo sa matematika. Layunin naming gawing madaling maunawaan ito para sa mga mag-aaral mula sa ibang larangan, kaya abangan ang mga tala, paalalang 🧮, diagram, at iba pang pantulong sa pagkatuto.

### Kinakailangan

Dapat ay pamilyar ka na sa estruktura ng datos ng kalabasa na sinusuri natin. Naka-preload at nalinis na ito sa _notebook.ipynb_ na file para sa araling ito. Sa file, ipinapakita ang presyo ng kalabasa kada bushel sa isang bagong data frame. Tiyaking mapapatakbo mo ang mga notebook na ito sa mga kernel sa Visual Studio Code.

### Paghahanda

Bilang paalala, nilo-load mo ang datos na ito upang makapagtanong tungkol dito. 

- Kailan ang pinakamainam na panahon para bumili ng kalabasa? 
- Anong presyo ang maaari kong asahan para sa isang kahon ng maliliit na kalabasa?
- Dapat ko ba silang bilhin sa mga basket na kalahating bushel o sa kahong may 1 1/9 bushel?
Patuloy nating siyasatin ang datos na ito.

Sa nakaraang aralin, gumawa ka ng Pandas data frame at pinunan ito ng bahagi ng orihinal na dataset, at itinakda ang presyo kada bushel. Gayunman, dahil dito, nakakuha ka lamang ng humigit-kumulang 400 punto ng datos at para lamang sa mga buwan ng taglagas. 

Tingnan ang datos na na-preload namin sa kasamang notebook para sa araling ito. Naka-preload na ang datos at gumawa na ng paunang scatterplot na nagpapakita ng datos kada buwan. Baka mas maunawaan natin ang katangian ng datos kung lilinisin pa natin ito.

## Isang linear regression line

Gaya ng natutuhan mo sa Aralin 1, layunin ng isang pagsasanay sa linear regression na makapag-plot ng linya upang:

- **Ipakita ang mga ugnayan ng mga variable**. Ipakita ang ugnayan ng mga variable
- **Gumawa ng mga hula**. Makagawa ng tumpak na mga hula kung saan mahuhulog ang bagong punto ng datos kaugnay ng linyang iyon. 
 
Karaniwang ginagamit ang **Least-Squares Regression** upang gumuhit ng ganitong uri ng linya. Tumutukoy ang terminong "Least-Squares" sa prosesong nagpapaliit sa kabuuang error sa ating modelo. Para sa bawat punto ng datos, sinusukat natin ang patayong distansya (na tinatawag na residual) sa pagitan ng aktuwal na punto at ng ating regression line.  

Kinukuwadrado natin ang mga distansyang ito sa dalawang pangunahing dahilan:  

1. **Laki, hindi direksiyon:** Nais nating ituring na magkapareho ang error na -5 at ang error na +5. Ginagawang positibo ng pagkuwadrado ang lahat ng halaga.  

2. **Pagbibigay ng mas malaking parusa sa mga outlier:** Mas binibigyang-bigat ng pagkuwadrado ang mas malalaking error, kaya napapanatili ang linya na mas malapit sa mga puntong malayo sa iba.  

Pagkatapos, pinagsasama-sama natin ang lahat ng kinuwadradong halaga. Layunin nating mahanap ang partikular na linyang may pinakamaliit na kabuuan (ang pinakamaliit na halagang posible)—kaya tinawag itong "Least-Squares".  

> **🧮 Ipakita sa akin ang matematika** 
> 
> Maipapahayag ang linyang ito, na tinatawag na _pinakamahusay na linyang bumabagay sa datos_ sa pamamagitan ng [isang equation](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` ang 'paliwanag na variable'. `Y` ang 'nakadependeng variable'. Ang slope ng linya ay `b` at `a` ang y-intercept, na tumutukoy sa halaga ng `Y` kapag `X = 0`. 
>
>![kalkulahin ang slope](../../../../translated_images/tl/slope.f3c9d5910ddbfcf9.webp)
>
> Una, kalkulahin ang slope `b`. Infographic ni [Jen Looper](https://twitter.com/jenlooper)
>
> Sa madaling salita, kung iuugnay ito sa orihinal nating tanong tungkol sa datos ng kalabasa: "hulaan ang presyo ng kalabasa kada bushel batay sa buwan", `X` ang presyo ang tinutukoy ng `Y` at ang buwan ng pagbebenta ang tinutukoy ng. 
>
>![kumpletuhin ang equation](../../../../translated_images/tl/calculation.a209813050a1ddb1.webp)
>
> Kalkulahin ang halaga ng Y. Kung nasa bandang $4 ang binabayaran mo, Abril iyon! Infographic ni [Jen Looper](https://twitter.com/jenlooper)
>
> Dapat ipakita sa matematika para makalkula ang linya ang slope nito, na nakadepende rin sa intercept, o kung saan nakapuwesto ang `Y` kapag ang `X = 0`.
>
> Makikita mo ang paraan ng pagkalkula sa mga halagang ito sa [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) na website. Bisitahin din ang [calculator na ito para sa Least-Squares](https://www.mathsisfun.com/data/least-squares-calculator.html) upang makita kung paano naaapektuhan ng mga halaga ng mga numero ang linya.

## Korelasyon

Ang isa pang terminong dapat maunawaan ay ang **Correlation Coefficient** sa pagitan ng ibinigay na mga variable na X at Y. Gamit ang scatterplot, mabilis mong mailalarawan ang coefficient na ito. Mataas ang korelasyon sa plot na maayos na nakahanay ang mga punto ng datos, samantalang mababa ito kapag nakakalat ang mga punto kung saan-saan sa pagitan ng X at Y.

Ang mahusay na linear regression model ay yaong may mataas na (mas malapit sa 1 kaysa sa 0) Correlation Coefficient gamit ang paraang Least-Squares Regression na may regression line.

✅ Patakbuhin ang notebook na kasama sa araling ito at tingnan ang scatterplot ng Buwan at Presyo. Batay sa biswal mong interpretasyon sa scatterplot, mukhang mataas ba o mababa ang korelasyon ng Buwan at Presyo sa mga benta ng kalabasa? Nagbabago ba ito kung gagamit ka ng mas eksaktong sukat sa halip na `Month`, halimbawa, *araw ng taon* (ibig sabihin, bilang ng mga araw mula sa simula ng taon)?

Sa code sa ibaba, ipagpapalagay nating nalinis na natin ang datos at nakakuha tayo ng data frame na tinatawag na `new_pumpkins`, na katulad ng sumusunod:

ID | Buwan | ArawNgTaon | Uri | Lungsod | Pakete | Mababang Presyo | Mataas na Presyo | Presyo
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/mga karton na 9 bushel | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/mga karton na 9 bushel | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/mga karton na 9 bushel | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/mga karton na 9 bushel | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/mga karton na 9 bushel | 15.0 | 15.0 | 13.636364

> Makikita ang code para linisin ang datos sa [`notebook.ipynb`](notebook.ipynb). Isinagawa namin ang parehong mga hakbang sa paglilinis tulad ng sa nakaraang aralin, at kinalkula ang `DayOfYear` column gamit ang sumusunod na expression: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Ngayong nauunawaan mo na ang matematikang nasa likod ng linear regression, gumawa tayo ng Regression model upang malaman kung mahuhulaan natin kung aling pakete ng kalabasa ang may pinakamagandang presyo. Maaaring gustuhin ng bibili ng kalabasa para sa isang taniman ng kalabasa tuwing pista opisyal na malaman ito upang mapahusay ang pagbili niya ng mga pakete ng kalabasa para sa taniman.

## Paghahanap ng Korelasyon

[![ML para sa mga nagsisimula - Paghahanap ng Korelasyon: Ang Susi sa Linear Regression](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 I-click ang larawan sa itaas para sa maikling pagpapakilala sa korelasyon sa pamamagitan ng video.

Malamang na nakita mo sa nakaraang aralin na ganito ang hitsura ng karaniwang presyo sa iba’t ibang buwan:

<img alt="Average price by month" src="../../../../translated_images/tl/barchart.a833ea9194346d76.webp" width="50%"/>

Ipinahihiwatig nito na maaaring may ugnayan, at maaari nating subukang sanayin ang linear regression model upang hulaan ang ugnayan sa pagitan ng `Month` at `Price`, o sa pagitan ng `DayOfYear` at `Price`. Narito ang scatterplot na nagpapakita ng huling ugnayan:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tl/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Tingnan natin kung may korelasyon gamit ang `corr` function:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

Mukhang napakaliit ng korelasyon, -0.15 ayon sa `Month` at -0.17 ayon sa `DayOfYear`, ngunit maaaring may isa pang mahalagang ugnayan. Mukhang may magkakaibang kumpol ng mga presyo na tumutugma sa iba’t ibang uri ng kalabasa. Para kumpirmahin ang palagay na ito, i-plot natin ang bawat kategorya ng kalabasa gamit ang ibang kulay. Sa pamamagitan ng pagpasa ng parameter na `ax` sa `scatter` function sa pag-plot, maaari nating i-plot ang lahat ng punto sa iisang graph:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tl/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Ipinahihiwatig ng pagsusuri natin na mas malaki ang epekto ng uri sa kabuuang presyo kaysa sa aktuwal na petsa ng pagbebenta. Makikita natin ito sa isang bar graph:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/tl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

Sa ngayon, ituon muna natin ang pansin sa iisang uri ng kalabasa lamang, ang 'pie type', at tingnan kung paano naaapektuhan ng petsa ang presyo:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/tl/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

Kung kakalkulahin natin ngayon ang korelasyon sa pagitan ng `Price` at `DayOfYear` gamit ang `corr` function, makakakuha tayo ng halagang gaya ng `-0.27` —na nangangahulugang makatuwirang magsanay ng predictive model.

> Bago magsanay ng linear regression model, mahalagang tiyaking malinis ang ating datos. Hindi gumagana nang maayos ang linear regression kapag may nawawalang halaga, kaya makabubuting alisin ang lahat ng walang lamang cell:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Ang isa pang paraan ay punan ang mga walang lamang halagang iyon ng mga mean value mula sa katumbas na column.

## Payak na Linear Regression

[![ML para sa mga nagsisimula - Linear at Polynomial Regression gamit ang Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 I-click ang larawan sa itaas para sa maikling pagpapakilala sa linear at polynomial regression sa pamamagitan ng video.

Para sanayin ang ating Linear Regression model, gagamitin natin ang **Scikit-learn** library.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

Magsisimula tayo sa paghihiwalay ng mga input value (mga feature) at ng inaasahang output (label) sa magkakahiwalay na numpy array:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Tandaan na kinailangan nating isagawa ang `reshape` sa input data upang maunawaan ito nang tama ng Linear Regression package. Inaasahan ng Linear Regression ang 2D-array bilang input, kung saan tumutugma ang bawat row ng array sa isang vector ng mga input feature. Sa ating kaso, iisa lamang ang input natin—kaya kailangan natin ng array na may hugis na N&times;1, kung saan ang N ay ang laki ng dataset.

Pagkatapos, kailangan nating hatiin ang datos sa mga training at test dataset upang mapatunayan ang ating modelo pagkatapos itong sanayin:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Panghuli, dalawang linya lamang ng code ang kailangan para sanayin ang mismong Linear Regression model. Itatakda natin ang `LinearRegression` object, at iaakma ito sa ating datos gamit ang `fit` method:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Ang `LinearRegression` object pagkatapos ng `fit`ay naglalaman ng lahat ng coefficient ng regression, na maa-access gamit ang `.coef_` property. Sa kaso natin, iisa lang ang coefficient, na dapat ay nasa humigit-kumulang `-0.017`. Ibig sabihin, tila bahagyang bumababa ang mga presyo habang lumilipas ang panahon, pero hindi gaanong malaki ang pagbaba—mga 2 sentimo bawat araw. Maa-access din natin ang punto kung saan tumatawid sa Y-axis ang regression gamit ang `lin_reg.intercept_` —na magiging mga `21` sa kaso natin, na nagpapahiwatig ng presyo sa simula ng taon.

Para makita kung gaano katumpak ang ating modelo, maaari nating hulaan ang mga presyo sa isang test dataset, at pagkatapos ay sukatin kung gaano kalapit ang mga hula natin sa mga inaasahang value. Magagawa ito gamit ang root mean square error (RMSE) metrics, na siyang square root ng mean ng lahat ng squared difference sa pagitan ng inaasahang value at hinulaang value.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Tila nasa 2 puntos ang error natin, o ~17%. Hindi ito gaanong maganda. Isa pang panukat sa kalidad ng modelo ang **coefficient of determination**, na maaaring makuha sa ganitong paraan:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
Kung 0 ang value, nangangahulugan itong hindi isinasaalang-alang ng modelo ang input data at kumikilos ito bilang *pinakamasamang linear predictor*, na simpleng mean value lang ng resulta. Nangangahulugan naman ang value na 1 na perpektong mahuhulaan natin ang lahat ng inaasahang output. Sa kaso natin, nasa 0.06 ang coefficient, na medyo mababa.

Maaari rin nating i-plot ang test data kasama ng regression line para mas makita kung paano gumagana ang regression sa kaso natin:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/tl/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomial Regression

Isa pang uri ng Linear Regression ang Polynomial Regression. Bagama't minsan ay may linear na ugnayan ang mga variable—habang lumalaki ang volume ng kalabasa, tumataas ang presyo nito—may mga ugnayang hindi mailalarawan bilang isang plane o tuwid na linya. 

✅ Narito ang [ilan pang halimbawa](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) ng data na maaaring gamitan ng Polynomial Regression

Balikan ang ugnayan ng Petsa at Presyo. Sa palagay mo ba, dapat itong suriin gamit ang tuwid na linya? Hindi ba maaaring magbago-bago ang mga presyo? Sa ganitong sitwasyon, maaari mong subukan ang polynomial regression.

✅ Mga ekspresyong matematika ang polynomial na maaaring binubuo ng isa o higit pang variable at coefficient

Gumagawa ang Polynomial regression ng kurbadong linya para mas maitugma ang nonlinear na data. Sa kaso natin, kung magsasama tayo ng squared na `DayOfYear` variable sa input data, maitutugma natin ang data sa isang parabolic curve na magkakaroon ng minimum sa isang partikular na punto sa loob ng taon.

May kapaki-pakinabang na [pipeline API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) ang Scikit-learn para pagsamahin ang magkakaibang hakbang sa pagproseso ng data. Ang isang **pipeline** ay magkakasunod na hanay ng **estimator**. Sa kaso natin, gagawa tayo ng pipeline na unang magdaragdag ng polynomial features sa modelo natin, at pagkatapos ay sasanayin ang regression:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

Ang paggamit ng `PolynomialFeatures(2)` ay nangangahulugang isasama natin ang lahat ng second-degree polynomial mula sa input data. Sa kaso natin, ang ibig lang sabihin nito ay `DayOfYear`<sup>2</sup>, pero kung may dalawang input variable na X at Y, idaragdag nito ang X<sup>2</sup>, XY at Y<sup>2</sup>. Maaari rin tayong gumamit ng mas matataas na degree na polynomial kung gusto natin.

Magagamit ang pipeline sa kaparehong paraan ng orihinal na `LinearRegression` object; ibig sabihin, maaari nating `fit` ang pipeline, at pagkatapos ay gamitin ang `predict` para makuha ang mga resulta ng prediksyon:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Para i-plot ang makinis na approximation curve, ginagamit natin ang `np.linspace` para gumawa ng magkakapantay ang pagitan na hanay ng mga input value, sa halip na direktang mag-plot gamit ang test data na hindi nakaayos (na magreresulta sa zigzag na linya):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Narito ang graph na nagpapakita ng test data at ng approximation curve:

<img alt="Polynomial regression" src="../../../../translated_images/tl/poly-results.ee587348f0f1f60b.webp" width="50%" />

Sa paggamit ng Polynomial Regression, makakakuha tayo ng bahagyang mas mababang RMSE at mas mataas na coefficient of determination, pero hindi gaanong kalaki ang pagbabago. Kailangan nating isaalang-alang ang iba pang feature!

> Makikita mong pinakamababa ang presyo ng kalabasa sa panahong malapit sa Halloween. Paano mo ito maipaliliwanag? 

🎃 Binabati kita, nakagawa ka na ng modelong makatutulong sa paghula ng presyo ng mga kalabasang pang-pie. Malamang na mauulit mo rin ang parehong proseso para sa lahat ng uri ng kalabasa, pero nakakapagod iyon. Alamin naman natin kung paano isasaalang-alang sa modelo natin ang variety ng kalabasa!

## Mga Kategoryang Feature

Sa isang perpektong sitwasyon, gusto nating makahula ng mga presyo para sa iba’t ibang variety ng kalabasa gamit ang iisang modelo. Gayunpaman, medyo naiiba ang column na `Variety` kumpara sa mga column tulad ng `Month`, dahil naglalaman ito ng mga hindi numerong value. Tinatawag na **categorical**.

[![ML para sa mga nagsisimula - Mga Prediksyon ng Categorical Feature gamit ang Linear Regression](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 I-click ang larawan sa itaas para sa maikling pangkalahatang-ideya ng paggamit ng mga categorical feature.

Makikita rito kung paano nakadepende sa variety ang average na presyo:

<img alt="Average price by variety" src="../../../../translated_images/tl/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

Para maisaalang-alang ang variety, kailangan muna natin itong gawing numerong anyo, o **i-encode** ito. May ilang paraan para magawa natin ito:

* Ang simpleng **numeric encoding** ay gagawa ng talaan ng iba’t ibang variety, at papalitan ang pangalan ng variety ng index nito sa talaang iyon. Hindi ito pinakamainam na ideya para sa linear regression, dahil ginagamit ng linear regression ang aktuwal na numerong value ng index at idinaragdag ito sa resulta matapos imultiply sa isang coefficient. Sa kaso natin, malinaw na nonlinear ang ugnayan ng numero ng index at presyo, kahit tiyakin nating nakaayos ang mga index sa isang partikular na paraan.
* **Papalitan naman ng one-hot encoding** ang column na `Variety` ng 4 na magkakaibang column, tig-isa para sa bawat variety. Maglalaman ang bawat column ng `1` kung ang katumbas na row ay para sa isang partikular na variety, at ng `0` kung hindi. Ibig sabihin, magkakaroon ng apat na coefficient ang linear regression—tig-isa para sa bawat variety ng kalabasa—na tumutukoy sa “panimulang presyo” (o mas eksakto, “karagdagang presyo”) para sa partikular na variety na iyon.

Ipinapakita ng code sa ibaba kung paano natin magagamit ang one-hot encoding sa variety:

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

Para sanayin ang linear regression gamit ang one-hot-encoded na variety bilang input, kailangan lang nating i-initialize ang `X` at `y` data nang tama:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Kapareho ng ginamit natin sa itaas para sanayin ang Linear Regression ang natitirang code. Kung susubukan mo ito, makikita mong halos pareho ang mean squared error, pero mas mataas ang coefficient of determination (~77%). Para makakuha ng mas tumpak pang mga prediksyon, maaari nating isaalang-alang ang mas maraming categorical feature, pati na rin ang mga numeric feature gaya ng `Month` o `DayOfYear`. Para makabuo ng iisang malaking feature array, maaari nating gamitin ang `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Dito, isinasaalang-alang din natin ang `City` at `Package` type, na nagbibigay sa atin ng RMSE na 2.84 (10.5%), at coefficient of determination na 0.94!

## Pagsasama-sama ng lahat

Para makabuo ng pinakamainam na modelo, maaari nating pagsamahin ang (one-hot-encoded na categorical data at numeric data) mula sa halimbawa sa itaas at ang Polynomial Regression. Narito ang kumpletong code para sa iyong kaginhawahan:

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

Dapat nitong ibigay sa atin ang pinakamataas na coefficient of determination na halos 97%, at RMSE=2.23 (~8% na error sa prediksyon).

| Modelo | RMSE | Coefficient of determination |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| Linear na may lahat ng feature | 2.84 (10.5%) | 0.94 |
| Polynomial na may lahat ng feature | 2.23 (8.25%) | 0.97 |

🏆 Mahusay! Nakagawa ka ng apat na Regression model sa iisang aralin, at napahusay mo ang kalidad ng modelo hanggang 97%. Sa huling seksiyon tungkol sa Regression, matututuhan mo ang Logistic Regression para matukoy ang mga kategorya. 

---
## 🚀 Hamon

Subukan ang ilang magkakaibang variable sa notebook na ito para makita kung paano nauugnay ang correlation sa katumpakan ng modelo.

## [Pagsusulit pagkatapos ng aralin](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Pagbabalik-aral at Sariling Pag-aaral

Sa araling ito, natutuhan natin ang Linear Regression. May iba pang mahahalagang uri ng Regression. Magbasa tungkol sa mga teknik na Stepwise, Ridge, Lasso at Elasticnet. Magandang kurso para mas matuto pa ang [Kurso sa Statistical Learning ng Stanford](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Takdang-aralin 

[Bumuo ng Modelo](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->