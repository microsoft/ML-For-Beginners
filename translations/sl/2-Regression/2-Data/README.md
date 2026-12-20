# Zgradite regresijski model s Scikit-learn: pripravite in vizualizirajte podatke

![Infografika o vizualizaciji podatkov](../../../../translated_images/sl/data-visualization.54e56dded7c1a804.webp)

Infografiko je pripravila oseba [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kviz pred lekcijo](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ta lekcija je na voljo v jeziku R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Uvod

Zdaj, ko imate na voljo orodja, ki jih potrebujete za začetek gradnje modelov strojnega učenja s Scikit-learn, lahko začnete postavljati vprašanja o svojih podatkih. Ko delate s podatki in uporabljate rešitve strojnega učenja, je zelo pomembno, da veste, kako zastaviti pravo vprašanje, da boste lahko v celoti izkoristili potencial svojega nabora podatkov.

V tej lekciji se boste naučili:

- Kako pripraviti podatke za gradnjo modela.
- Kako uporabljati Matplotlib za vizualizacijo podatkov.
- Kako uporabljati Seaborn za izrazitejšo vizualizacijo podatkov.

## Zastavljanje pravih vprašanj o podatkih

Od vprašanja, na katerega potrebujete odgovor, je odvisno, katere algoritme strojnega učenja boste uporabili. Kakovost dobljenega odgovora pa bo v veliki meri odvisna od narave vaših podatkov.

Oglejte si [podatke](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) za to lekcijo. To datoteko .csv lahko odprete v VS Code. Že hiter pregled pokaže, da so v njej prazne vrednosti ter mešanica besedilnih in številskih podatkov. Na voljo je tudi nenavaden stolpec z imenom »Package«, v katerem so pomešane vrednosti »sacks«, »bins« in druge. Podatki so pravzaprav precej neurejeni.

[![Strojno učenje za začetnike – kako analizirati in očistiti nabor podatkov](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek o pripravi podatkov za to lekcijo.

Pravzaprav ni prav pogosto, da bi dobili nabor podatkov, ki je popolnoma pripravljen za takojšnjo uporabo pri izdelavi modela strojnega učenja. V tej lekciji se boste naučili pripraviti surov nabor podatkov s standardnimi knjižnicami Pythona. Naučili se boste tudi različnih tehnik za vizualizacijo podatkov.

## Študija primera: »trg buč«

V tej mapi boste v korenski mapi našli datoteko .csv `data` z imenom [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ki vsebuje 1757 vrstic podatkov o trgu buč, razvrščenih v skupine po mestih. To so surovi podatki, pridobljeni iz poročil [o standardnih poročilih terminalskih tržnic za posebne poljščine](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) ki jih objavlja Ministrstvo za kmetijstvo Združenih držav Amerike.

### Priprava podatkov

Ti podatki so v javni domeni. S spletnega mesta USDA jih je mogoče prenesti v več ločenih datotekah, po eno za vsako mesto. Da bi se izognili prevelikemu številu ločenih datotek, smo podatke za vsa mesta združili v eno preglednico, zato smo jih že nekoliko _pripravili_ . Zdaj si jih oglejmo podrobneje.

### Podatki o bučah – začetni sklepi

Kaj opazite pri teh podatkih? Že videli ste, da vsebujejo mešanico besedilnih vrednosti, števil, praznih vrednosti in nenavadnih vrednosti, ki jih morate osmisliti.

Katero vprašanje lahko zastavite na podlagi teh podatkov z uporabo regresijske metode? Kaj pravite na »Napovej ceno buče, ki se prodaja v določenem mesecu«? Ob ponovnem pregledu podatkov opazimo, da moramo nekaj stvari spremeniti, da ustvarimo podatkovno strukturo, potrebno za to nalogo.
## Vaja – analiza podatkov o bučah

Uporabimo [Pandas](https://pandas.pydata.org/), (ime pomeni `Python Data Analysis`) orodje, ki je zelo uporabno za preoblikovanje podatkov ter analizo in pripravo teh podatkov o bučah.

### Najprej preverite, ali manjkajo datumi

Najprej morate preveriti, ali kateri datumi manjkajo:

1. Pretvorite datume v obliko meseca (to so datumi v ameriški obliki, zato je oblika `MM/DD/YYYY`).
2. Izluščite mesec v nov stolpec.

Odprite datoteko _notebook.ipynb_ v Visual Studio Code in uvozite preglednico v nov podatkovni okvir Pandas.

1. Uporabite funkcijo `head()` za prikaz prvih petih vrstic.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Katero funkcijo bi uporabili za prikaz zadnjih petih vrstic?

1. Preverite, ali v trenutnem podatkovnem okviru manjkajo podatki:

    ```python
    pumpkins.isnull().sum()
    ```

    Nekateri podatki manjkajo, vendar to morda ne bo vplivalo na trenutno nalogo.

1. Da bi lažje delali s podatkovnim okvirom, izberite samo stolpce, ki jih potrebujete, in uporabite funkcijo `loc` ki iz izvirnega podatkovnega okvira izbere skupino vrstic, (podanih kot prvi parameter,) in stolpcev, (podanih kot drugi parameter). Izraz `:` v spodnjem primeru pomeni »vse vrstice«.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Drugič, določite povprečno ceno buče

Razmislite, kako bi določili povprečno ceno buče v določenem mesecu. Katere stolpce bi izbrali za to nalogo? Namig: potrebovali boste 3 stolpce.

Rešitev: izračunajte povprečje stolpcev `Low Price` in `High Price` ter z njima zapolnite nov stolpec Price, stolpec Date pa pretvorite tako, da prikazuje samo mesec. Na srečo glede na zgornje preverjanje ni manjkajočih podatkov o datumih ali cenah.

1. Za izračun povprečja dodajte naslednjo kodo:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Za preverjanje lahko izpišete poljubne podatke z uporabo `print(month)`.

2. Zdaj pretvorjene podatke kopirajte v nov podatkovni okvir Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Če izpišete podatkovni okvir, boste videli čist in urejen nabor podatkov, na podlagi katerega lahko zgradite nov regresijski model.

### Toda počakajte! Nekaj je nenavadno

Če pogledate stolpec `Package` opazite, da se buče prodajajo v številnih različnih oblikah. Nekatere se prodajajo v enotah »1 1/9 bušlov«, druge v enotah »1/2 bušla«, nekatere po kosu, nekatere po funtu, nekatere pa v velikih zabojih različnih širin.

> Buče je očitno zelo težko dosledno tehtati

Ob pregledu izvirnih podatkov je zanimivo, da imajo vrednosti, pri katerih je `Unit of Sale` enak »EACH« ali »PER BIN«, tudi vrsto »per inch«, »per bin« ali »each«. Buče je očitno zelo težko dosledno tehtati, zato jih filtrirajmo tako, da izberemo samo tiste, pri katerih je v stolpcu `Package` vrsta na palec, na zaboj ali »vsak«. Buče je očitno zelo težko dosledno tehtati, zato jih filtrirajmo tako, da izberemo samo tiste z nizom »bushel« v njihovem `Package` stolpcu.

1. Na vrh datoteke, pod začetni uvoz datoteke .csv, dodajte filter:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Če zdaj izpišete podatke, boste videli, da je ostalo le približno 415 vrstic s podatki o bučah, ki se prodajajo na bušel.

### Toda počakajte! Opraviti moramo še eno stvar

Ste opazili, da se količina v bušlu razlikuje med vrsticami? Cene morate normalizirati tako, da bodo izražene na bušel, zato jih matematično poenotite.

1. Te vrstice dodajte za blokom, ki ustvari podatkovni okvir new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Kot piše na spletnem mestu [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), je teža bušla odvisna od vrste pridelka, saj gre za prostorninsko mero. »Bušel paradižnika naj bi na primer tehtal 56 funtov ... Listi in zelenjava zavzamejo več prostora in imajo manjšo težo, zato bušel špinače tehta le 20 funtov.« Vse skupaj je precej zapleteno! Pretvorbe bušlov v funte raje ne izvajajmo, temveč ceno izrazimo na bušel. Vse to preučevanje bušlov buč pa kaže, kako zelo pomembno je razumeti naravo svojih podatkov!

Zdaj lahko analizirate ceno na enoto glede na meritev v bušlu. Če podatke še enkrat izpišete, boste videli, da so poenoteni.

✅ Ste opazili, da so buče, ki se prodajajo v polovičnih bušlskih enotah, zelo drage? Ali lahko ugotovite, zakaj? Namig: majhne buče so veliko dražje od velikih, verjetno zato, ker jih je v enem bušlu toliko več, saj velika, votla buča za pito v njem zavzame veliko neizkoriščenega prostora.

## Strategije vizualizacije

Del naloge podatkovnega znanstvenika je predstaviti kakovost in naravo podatkov, s katerimi dela. Zato pogosto ustvarja zanimive vizualizacije oziroma grafe in diagrame, ki prikazujejo različne vidike podatkov. Tako lahko vizualno prikaže odnose in vrzeli, ki jih je sicer težko odkriti.

[![Strojno učenje za začetnike – kako vizualizirati podatke z Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknite zgornjo sliko za kratek videoposnetek o vizualizaciji podatkov za to lekcijo.

Vizualizacije lahko pomagajo tudi pri izbiri tehnike strojnega učenja, ki je najprimernejša za podatke. Raztreseni diagram, ki se zdi, da sledi premici, na primer nakazuje, da so podatki primerni za linearno regresijo.

Ena od knjižnic za vizualizacijo podatkov, ki dobro deluje v beležnicah Jupyter, je [Matplotlib](https://matplotlib.org/) (ki ste jo spoznali tudi v prejšnji lekciji).

> Več izkušenj z vizualizacijo podatkov pridobite v [teh vadnicah](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Vaja – preizkušanje Matplotlib

Poskusite ustvariti nekaj osnovnih grafov za prikaz pravkar ustvarjenega novega podatkovnega okvira. Kaj bi prikazal osnovni črtni graf?

1. Na vrh datoteke, pod uvoz Pandas, uvozite Matplotlib:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Znova zaženite celotno beležnico, da osvežite podatke.
1. Na dno beležnice dodajte celico za prikaz podatkov v obliki škatlastega diagrama:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Raztreseni diagram, ki prikazuje povezavo med ceno in mesecem](../../../../translated_images/sl/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Naj bo uporaben

Da bi grafi prikazovali uporabne podatke, jih je običajno treba na neki način združiti. Poskusimo ustvariti graf, na katerem os y prikazuje mesece, podatki pa prikazujejo njihovo porazdelitev.

1. Dodajte celico za ustvarjanje skupinskega stolpčnega grafikona:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Stolpčni grafikon, ki prikazuje povezavo med ceno in mesecem](../../../../translated_images/sl/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Vaja – preizkušanje Seaborn

Matplotlib je zmogljiv, vendar lahko izdelava dovršenega grafikona zahteva veliko kode. [Seaborn](https://seaborn.pydata.org/) je knjižnica, zgrajena _na vrhu knjižnice_ Matplotlib, namenjena vizualizaciji statističnih podatkov. Deluje neposredno s podatkovnimi okviri Pandas, uporablja privzete sloge, ki so prijetni na pogled, in omogoča ustvarjanje informativnih grafov z veliko manj kode. Ker Seaborn vrača objekte Matplotlib, lahko za prilagajanje rezultata še vedno uporabite vse, kar že veste o Matplotlib.

> Če Seaborn še ni nameščen, ga namestite z ukazom `pip install seaborn`.

1. Uvozite Seaborn na vrhu beležnice, pod drugimi uvozi. Po ustaljenem dogovoru ga uvozimo kot `sns`:

    ```python
    import seaborn as sns
    ```

### Raztreseni diagrami za prikaz odnosov

Pomemben del raziskovanja podatkov pred gradnjo modela je iskanje _odnosov_ med spremenljivkami. Eden najboljših pripomočkov za to je [raztreseni diagram](https://en.wikipedia.org/wiki/Scatter_plot) : če se zdi, da točke sledijo premici, sta spremenljivki morda korelirani, kar je dober znak, da bi lahko deloval model linearne regresije.

1. Ponovno ustvarite prej prikazani raztreseni diagram cene glede na mesec, tokrat z uporabo Seabornovega [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relacijskega grafa), ki neposredno uporablja stolpce vašega podatkovnega okvira:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Raztreseni diagram v Seaborn, ki prikazuje povezavo med ceno in mesecem](../../../../translated_images/sl/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Črtni graf lahko ustvarite tako, da podate `kind="line"`. Seaborn nariše tudi osenčen pas, ki prikazuje interval zaupanja okoli črte:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Črtni graf v Seaborn, ki prikazuje povezavo med ceno in mesecem](../../../../translated_images/sl/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stolpčni grafi za prikaz porazdelitev

Podatke ste prej ročno združili in z Matplotlib ustvarili stolpčni graf. Seabornov [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorični graf) lahko združi in agregira podatke namesto vas. Privzeto `kind="bar"` prikaže povprečje posamezne kategorije skupaj s črno črto, ki označuje interval zaupanja.

1. Ustvarite stolpčni graf povprečne cene po mesecih:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Stolpčni graf v Seabornu, ki prikazuje porazdelitev cen po mesecih](../../../../translated_images/sl/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Toplotni zemljevidi za prikaz korelacij

Razsevni diagrami primerjajo dve spremenljivki hkrati. Če imate več številskih stolpcev, vam [toplotni zemljevid](https://en.wikipedia.org/wiki/Heat_map) omogoča pregled moči povezave med _vsakim_ parom stolpcev hkrati. To je pogost način za prepoznavanje najbolj koreliranih značilk, preden se odločite, katere boste uporabili kot vhod v model (in enaka vrsta grafa se pozneje uporablja za prikaz matrik zmede pri klasifikaciji).

1. S Pandas ustvarite korelacijsko matriko, nato pa jo prikažite s Seabornovim [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Možnost `annot=True` izpiše korelacijske vrednosti v posameznih celicah:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Toplotni zemljevid v Seabornu, ki prikazuje korelacije med številskimi stolpci](../../../../translated_images/sl/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ali Seaborn?

Vredno je poznati obe knjižnici:

- **Matplotlib** omogoča natančen nadzor nad vsakim elementom grafa in je temelj, na katerem gradijo skoraj vse druge knjižnice za risanje grafov v Pythonu.
- **Seaborn** ponuja funkcije višje ravni in privzete nastavitve za privlačne statistične grafe, deluje neposredno s podatkovnimi okviri in je pogosto hitrejši za raziskovalno analizo podatkov.

Pogost potek dela je, da za hitro raziskovanje podatkov uporabite Seaborn, nato pa preidete na Matplotlib, ko želite prilagoditi podrobnosti.

---

## 🚀Izziv

Raziščite različne vrste vizualizacij, ki jih ponujata Matplotlib in Seaborn. Katere vrste so najprimernejše za regresijske probleme?

## [Kvizi po predavanju](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ponovitev in samostojno učenje

Oglejte si številne načine za vizualizacijo podatkov. Sestavite seznam različnih knjižnic, ki so na voljo, in zabeležite, katere so najprimernejše za posamezne vrste nalog, na primer za 2D- ali 3D-vizualizacije. Kaj odkrijete?

## Naloga

[Raziskovanje vizualizacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Omejitev odgovornosti**:
Ta dokument je bil preveden z uporabo AI prevajalske storitve [Co-op Translator](https://github.com/Azure/co-op-translator). Čeprav si prizadevamo za natančnost, vas prosimo, da upoštevate, da avtomatizirani prevodi lahko vsebujejo napake ali netočnosti. Izvirni dokument v njegovem izvirnem jeziku je treba obravnavati kot avtoritativni vir. Za kritične informacije je priporočljiv strokovni človeški prevod. Ne odgovarjamo za morebitna nesporazume ali napačne interpretacije, ki izhajajo iz uporabe tega prevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->