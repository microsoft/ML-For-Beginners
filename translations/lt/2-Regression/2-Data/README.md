# Regresijos modelio kūrimas naudojant Scikit-learn: duomenų paruošimas ir vizualizavimas

![Duomenų vizualizavimo infografika](../../../../translated_images/lt/data-visualization.54e56dded7c1a804.webp)

Infografiką sukūrė [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Pasiruošimo pamokai testas](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ši pamoka pasiekiama naudojant R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Įvadas

Dabar, kai turite visas priemones, kurių reikia norint pradėti kurti mašininio mokymosi modelius naudojant Scikit-learn, galite pradėti kelti klausimus apie savo duomenis. Dirbant su duomenimis ir taikant ML sprendimus labai svarbu suprasti, kaip užduoti tinkamą klausimą, kad galėtumėte tinkamai atskleisti savo duomenų rinkinio galimybes.

Šioje pamokoje sužinosite:

- Kaip paruošti duomenis modeliams kurti.
- Kaip naudoti Matplotlib duomenims vizualizuoti.
- Kaip naudoti Seaborn išraiškingesniam duomenų vizualizavimui.

## Tinkamų klausimų apie duomenis uždavimas

Atsakymas į jūsų klausimą lems, kokio tipo ML algoritmus taikysite. O atsakymo, kurį gausite, kokybė labai priklausys nuo jūsų duomenų pobūdžio.

Peržiūrėkite [duomenis](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) pateiktus šiai pamokai. Šį .csv failą galite atidaryti programoje VS Code. Greitai peržvelgus iškart matyti, kad duomenyse yra tuščių laukų ir įvairių eilučių bei skaitinių duomenų. Taip pat yra keistas stulpelis „Package“, kuriame pateikiamos tokios reikšmės kaip „sacks“, „bins“ ir kitos. Tiesą sakant, duomenys yra šiek tiek netvarkingi.

[![ML pradedantiesiems – kaip analizuoti ir valyti duomenų rinkinį](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite trumpą vaizdo įrašą apie šios pamokos duomenų paruošimą.

Tiesą sakant, retai gaunamas visiškai paruoštas naudoti duomenų rinkinys, kurį galima iškart panaudoti ML modeliui kurti. Šioje pamokoje išmoksite paruošti neapdorotą duomenų rinkinį naudojant standartines Python bibliotekas. Taip pat išmoksite įvairių duomenų vizualizavimo būdų.

## Atvejo analizė: „moliūgų rinka“

Šiame aplanke šaknyje rasite .csv failą, `data` pavadintą [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) kuriame yra 1757 eilutės duomenų apie moliūgų rinką, suskirstytų pagal miestus. Tai neapdoroti duomenys, gauti iš [Specialty Crops Terminal Markets Standard Reports](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) ataskaitų, kurias skelbia Jungtinių Valstijų Žemės ūkio departamentas.

### Duomenų paruošimas

Šie duomenys yra viešojo naudojimo. Juos galima atsisiųsti iš USDA svetainės daugybe atskirų failų, po vieną kiekvienam miestui. Kad nereikėtų daugybės atskirų failų, visų miestų duomenis sujungėme į vieną skaičiuoklę, taigi jau šiek tiek _paruošėme_ duomenis. Dabar pažvelkime į juos atidžiau.

### Moliūgų duomenys – pirminės išvados

Ką pastebite šiuose duomenyse? Jau matėte, kad juose yra eilučių, skaičių, tuščių laukų ir keistų reikšmių, kurias reikia suprasti.

Kokį klausimą apie šiuos duomenis galite užduoti taikydami regresijos metodą? Pavyzdžiui: „Numatyti parduodamo moliūgo kainą tam tikrą mėnesį.“ Dar kartą peržiūrėjus duomenis matyti, kad reikia atlikti tam tikrus pakeitimus, kad būtų sukurta užduočiai reikalinga duomenų struktūra.
## Praktinė užduotis – analizuokite moliūgų duomenis

Naudokime [Pandas](https://pandas.pydata.org/), (šis pavadinimas reiškia `Python Data Analysis`) labai naudingą įrankį duomenims pertvarkyti, analizuoti ir šiems moliūgų duomenims paruošti.

### Pirmiausia patikrinkite, ar netrūksta datų

Pirmiausia reikės atlikti kelis veiksmus ir patikrinti, ar netrūksta datų:

1. Konvertuokite datas į mėnesio formatą (tai JAV datos, todėl jų formatas yra `MM/DD/YYYY`).
2. Ištraukite mėnesį į naują stulpelį.

Atidarykite _notebook.ipynb_ failą programoje Visual Studio Code ir importuokite skaičiuoklę į naują Pandas duomenų rėmelį.

1. Naudokite `head()` funkciją, kad peržiūrėtumėte pirmąsias penkias eilutes.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Kokią funkciją naudotumėte norėdami peržiūrėti paskutines penkias eilutes?

1. Patikrinkite, ar dabartiniame duomenų rėmelyje netrūksta duomenų:

    ```python
    pumpkins.isnull().sum()
    ```

    Kai kurių duomenų trūksta, bet galbūt tai neturės įtakos šiai užduočiai.

1. Kad su duomenų rėmeliu būtų lengviau dirbti, pasirinkite tik jums reikalingus stulpelius, naudodami `loc` funkciją, kuri iš pradinio duomenų rėmelio atrenka eilučių grupę, (perduodamą kaip pirmąjį parametrą,) ir stulpelius, (perduodamus kaip antrąjį parametrą). Toliau pateiktame pavyzdyje išraiška `:` reiškia „visos eilutės“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Antra, nustatykite vidutinę moliūgų kainą

Pagalvokite, kaip nustatyti vidutinę moliūgo kainą tam tikrą mėnesį. Kuriuos stulpelius pasirinktumėte šiai užduočiai? Užuomina: reikės 3 stulpelių.

Sprendimas: apskaičiuokite stulpelių `Low Price` ir `High Price` vidurkį, kad užpildytumėte naują stulpelį Price, o stulpelį Date konvertuokite taip, kad jame būtų rodomas tik mėnuo. Laimei, kaip parodė anksčiau atlikta patikra, datų ir kainų duomenų netrūksta.

1. Norėdami apskaičiuoti vidurkį, pridėkite šį kodą:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Jei norite, naudodami `print(month)`.

2. nukopijuokite konvertuotus duomenis į naują Pandas duomenų rėmelį:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Išvedę duomenų rėmelį pamatysite švarų ir tvarkingą duomenų rinkinį, kuriuo galėsite remtis kurdami naują regresijos modelį.

### Bet palaukite! Čia kažkas ne taip

Jei pažvelgsite į `Package` stulpelį, moliūgai parduodami įvairiais pavidalais. Kai kurie parduodami po „1 1/9 bušelio“ matą, kiti – po „1/2 bušelio“ matą, kai kurie – vienetais, kai kurie – svarais, o kai kurie – didelėse, įvairaus pločio dėžėse.

> Atrodo, kad moliūgus labai sunku nuosekliai pasverti

Peržiūrėjus pradinius duomenis įdomu pastebėti, kad visų įrašų, kurių `Unit of Sale` reikšmė yra „EACH“ arba „PER BIN“, tipas taip pat nurodytas kaip colis, dėžė arba „each“. Moliūgus, regis, labai sunku nuosekliai pasverti, todėl atrinkime juos palikdami tik tuos, kurių `Package` stulpelyje yra eilutė „bushel“. `Package` stulpelyje.

1. Pridėkite filtrą failo pradžioje, po pradinio .csv importavimo:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Jei dabar išvesite duomenis, pamatysite, kad liko tik maždaug 415 eilučių, kuriose moliūgų kiekis nurodytas bušeliais.

### Bet palaukite! Liko dar vienas dalykas

Ar pastebėjote, kad bušelio kiekis skirtingose eilutėse skiriasi? Reikia normalizuoti kainas ir pateikti kainą už bušelį, todėl atlikite skaičiavimus, kad jas suvienodintumėte.

1. Pridėkite šias eilutes po bloko, kuriame sukuriamas new_pumpkins duomenų rėmelis:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Pasak [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), bušelio svoris priklauso nuo produkcijos rūšies, nes tai yra tūrio matavimo vienetas. „Pavyzdžiui, bušelis pomidorų turėtų sverti 56 svarus... Lapai ir žalumynai užima daugiau vietos ir sveria mažiau, todėl bušelis špinatų sveria tik 20 svarų.“ Viskas gana sudėtinga! Nesivarginkime konvertuoti bušelių į svarus, o kainą skaičiuokime už bušelį. Tačiau visas šis moliūgų bušelių nagrinėjimas parodo, kaip svarbu suprasti savo duomenų pobūdį!

Dabar galite analizuoti vieneto kainas pagal bušelio matą. Dar kartą išvedę duomenis pamatysite, kaip jie suvienodinti.

✅ Ar pastebėjote, kad pusė bušelio moliūgų parduodama labai brangiai? Ar galite suprasti kodėl? Užuomina: maži moliūgai tikriausiai kainuoja gerokai daugiau nei dideli, nes viename bušelyje jų telpa daug daugiau, atsižvelgiant į didelio, tuščiavidurio pyragui skirto moliūgo užimamą tuščią erdvę.

## Vizualizavimo strategijos

Viena iš duomenų mokslininko užduočių – parodyti dirbamų duomenų kokybę ir pobūdį. Tam dažnai kuriamos įdomios vizualizacijos: diagramos, grafikai ir lentelės, parodančios įvairius duomenų aspektus. Taip vizualiai galima atskleisti sąryšius ir spragas, kurias kitaip būtų sunku pastebėti.

[![ML pradedantiesiems – kaip vizualizuoti duomenis naudojant Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Spustelėkite aukščiau esantį paveikslėlį ir peržiūrėkite trumpą vaizdo įrašą apie šios pamokos duomenų vizualizavimą.

Vizualizacijos taip pat gali padėti nustatyti, kuri mašininio mokymosi technika tinkamiausia duomenims. Pavyzdžiui, jei taškinė diagrama atrodo panaši į tiesę, tai rodo, kad duomenys tinka tiesinės regresijos užduočiai.

Viena iš duomenų vizualizavimo bibliotekų, puikiai veikiančių Jupyter bloknotuose, yra [Matplotlib](https://matplotlib.org/) (kurią taip pat matėte ankstesnėje pamokoje).

> Daugiau apie duomenų vizualizavimą sužinosite [šiose pamokose](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Praktinė užduotis – išbandykite Matplotlib

Pabandykite sukurti keletą paprastų grafikų ką tik sukurtam duomenų rėmeliui atvaizduoti. Ką parodytų paprastas linijinis grafikas?

1. Importuokite Matplotlib failo pradžioje, po Pandas importavimo:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Paleiskite visą bloknotą iš naujo, kad duomenys būtų atnaujinti.
1. Bloknoto apačioje pridėkite langelį, kuriame duomenys būtų pavaizduoti dėžutės diagrama:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Taškinė diagrama, rodanti kainos ir mėnesio sąryšį](../../../../translated_images/lt/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Padarykite jį naudingą

Kad diagramose būtų pateikiami naudingi duomenys, paprastai reikia juos kaip nors sugrupuoti. Pabandykime sukurti grafiką, kurio y ašyje būtų rodomi mėnesiai, o duomenys atspindėtų duomenų pasiskirstymą.

1. Pridėkite langelį sugrupuotai stulpelinei diagramai sukurti:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Stulpelinė diagrama, rodanti kainos ir mėnesio sąryšį](../../../../translated_images/lt/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Praktinė užduotis – išbandykite Seaborn

Matplotlib yra galinga biblioteka, tačiau norint sukurti išbaigtą diagramą gali prireikti daug kodo. [Seaborn](https://seaborn.pydata.org/) yra biblioteka, sukurta _ant_ Matplotlib pagrindo ir skirta statistiniams duomenims vizualizuoti. Ji veikia tiesiogiai su Pandas duomenų rėmeliais, taiko patrauklius numatytuosius stilius ir leidžia kurti informatyvias diagramas naudojant gerokai mažiau kodo. Kadangi Seaborn grąžina Matplotlib objektus, galite ir toliau naudoti viską, ką jau žinote apie Matplotlib, kad patikslintumėte rezultatą.

> Jei dar nesate įdiegę Seaborn, įdiekite ją naudodami `pip install seaborn`.

1. Importuokite Seaborn bloknoto pradžioje, po kitų importavimo komandų. Įprasta ją importuoti kaip `sns`:

    ```python
    import seaborn as sns
    ```

### Taškinės diagramos sąryšiams parodyti

Didelė duomenų tyrinėjimo prieš kuriant modelį dalis – ieškoti _sąryšių_ tarp kintamųjų. Viena iš [taškinė diagrama](https://en.wikipedia.org/wiki/Scatter_plot) yra vienas geriausių įrankių šiam tikslui: jei taškai atrodo išsidėstę tiesės forma, šie du kintamieji gali būti susiję, o tai geras ženklas, kad galėtų tikti tiesinės regresijos modelis.

1. Atkurkite ankstesnę kainos ir mėnesio taškinę diagramą, šįkart naudodami Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (sąryšių diagramą), kuri tiesiogiai veikia su jūsų duomenų rėmelio stulpeliais:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn taškinė diagrama, rodanti kainos ir mėnesio sąryšį](../../../../translated_images/lt/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Linijinę diagramą galite pasirinkti perduodami `kind="line"`. Seaborn netgi nubraižo šešėliuotą juostą, rodančią linijos pasikliautinąjį intervalą:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn linijinė diagrama, rodanti kainos ir mėnesio sąryšį](../../../../translated_images/lt/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stulpelinės diagramos pasiskirstymams parodyti

Anksčiau duomenis grupavote rankiniu būdu, kad sukurtumėte stulpelinę diagramą naudodami Matplotlib. Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorijų diagrama) gali grupuoti ir agreguoti duomenis už jus. Pagal numatytuosius nustatymus `kind="bar"` rodomas kiekvienos kategorijos vidurkis ir juoda linija, žyminti pasikliautinąjį intervalą.

1. Sukurkite vidutinės mėnesio kainos stulpelinę diagramą:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Seaborn stulpelinė diagrama, rodanti kainų pasiskirstymą pagal mėnesį](../../../../translated_images/lt/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Šilumos žemėlapiai koreliacijoms parodyti

Sklaidos diagramos palygina du kintamuosius vienu metu. Kai turite kelis skaitinius stulpelius, [šilumos žemėlapis](https://en.wikipedia.org/wiki/Heat_map) leidžia peržiūrėti ryšio stiprumą tarp _kiekvienos_ stulpelių poros vienu metu. Tai įprastas būdas nustatyti, kurios charakteristikos yra labiausiai koreliuojančios, prieš pasirenkant, ką pateikti modeliui (; tokio paties tipo diagrama vėliau naudojama klasifikavimo painiavos matricoms atvaizduoti).

1. Sukurkite koreliacijų matricą naudodami Pandas, o tada nubraižykite ją su Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Parinktis `annot=True` kiekviename langelyje pateikia koreliacijos reikšmes:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Seaborn šilumos žemėlapis, rodantis skaitinių stulpelių koreliacijas](../../../../translated_images/lt/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ar Seaborn?

Verta išmanyti abi bibliotekas:

- **Matplotlib** suteikia galimybę tiksliai valdyti kiekvieną diagramos elementą ir yra pagrindas, kuriuo remiasi beveik visos kitos Python braižymo bibliotekos.
- **Seaborn** siūlo aukštesnio lygio funkcijas ir patrauklius statistinių diagramų numatytuosius nustatymus, veikia tiesiogiai su duomenų rėmeliais ir dažnai leidžia greičiau atlikti tiriamąją duomenų analizę.

Įprasta darbo eiga – greitai išnagrinėti duomenis naudojant Seaborn, o kai reikia pritaikyti detales, pereiti prie Matplotlib.

---

## 🚀Iššūkis

Išnagrinėkite įvairius Matplotlib ir Seaborn siūlomus vizualizavimo būdus. Kurie iš jų tinkamiausi regresijos uždaviniams?

## [Paskaitos testas](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Apžvalga ir savarankiškas mokymasis

Peržvelkite daugybę duomenų vizualizavimo būdų. Sudarykite įvairių prieinamų bibliotekų sąrašą ir pasižymėkite, kurios geriausiai tinka konkrečioms užduotims, pavyzdžiui, 2D ar 3D vizualizacijoms. Ką pastebite?

## Užduotis

[Vizualizavimo tyrinėjimas](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Atsakomybės apribojimas**:
Šis dokumentas buvo išverstas naudojant dirbtinio intelekto vertimo paslaugą [Co-op Translator](https://github.com/Azure/co-op-translator). Nors siekiame tikslumo, prašome atkreipti dėmesį, kad automatiniai vertimai gali turėti klaidų ar netikslumų. Originalus dokumentas jo gimtąja kalba laikomas autoritetingu šaltiniu. Svarbiai informacijai rekomenduojama naudoti profesionalų žmogiškąjį vertimą. Mes neatsakome už jokius nesusipratimus ar neteisingą interpretaciją, kilusią naudojantis šiuo vertimu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->