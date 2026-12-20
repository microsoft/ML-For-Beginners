# Izradite regresijski model pomoću Scikit-learna: pripremite i vizualizirajte podatke

![Infografika o vizualizaciji podataka](../../../../translated_images/hr/data-visualization.54e56dded7c1a804.webp)

Infografiku izradio/la [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kviz prije predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ova je lekcija dostupna u jeziku R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Uvod

Sada kada ste pripremili alate koji su vam potrebni za izradu modela strojnog učenja pomoću Scikit-learna, spremni ste početi postavljati pitanja o svojim podacima. Dok radite s podacima i primjenjujete rješenja strojnog učenja, vrlo je važno razumjeti kako postaviti pravo pitanje da biste u potpunosti iskoristili potencijal svojeg skupa podataka.

U ovoj ćete lekciji naučiti:

- Kako pripremiti podatke za izradu modela.
- Kako upotrijebiti Matplotlib za vizualizaciju podataka.
- Kako upotrijebiti Seaborn za izražajniju vizualizaciju podataka.

## Postavljanje pravog pitanja o podacima

Pitanje na koje trebate dobiti odgovor odredit će koju ćete vrstu algoritama strojnog učenja upotrijebiti. Kvaliteta odgovora koji dobijete uvelike će ovisiti o prirodi vaših podataka.

Pogledajte [podatke](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) priložene ovoj lekciji. Ovu datoteku .csv možete otvoriti u programu VS Code. Već i kratak pregled pokazuje da postoje prazna polja te mješavina tekstualnih i numeričkih podataka. Tu je i neobičan stupac naziva „Package”, u kojem se miješaju vrijednosti „sacks”, „bins” i druge. Podaci su, zapravo, pomalo neuredni.

[![Strojno učenje za početnike – kako analizirati i očistiti skup podataka](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknite gornju sliku da biste pogledali kratki video o pripremi podataka za ovu lekciju.

Zapravo, nije baš uobičajeno dobiti skup podataka koji je potpuno spreman za izradu modela strojnog učenja. U ovoj ćete lekciji naučiti kako pripremiti sirovi skup podataka pomoću standardnih Pythonovih biblioteka. Naučit ćete i razne tehnike vizualizacije podataka.

## Studija slučaja: „tržište bundeva”

U ovoj ćete mapi pronaći datoteku .csv u korijenskoj `data` mapi pod nazivom [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) koja sadrži 1757 redaka podataka o tržištu bundeva, grupiranih prema gradovima. Riječ je o sirovim podacima preuzetima iz [standardnih izvješća o terminalnim tržištima specijalnih usjeva](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) koja objavljuje Ministarstvo poljoprivrede Sjedinjenih Američkih Država.

### Priprema podataka

Ovi su podaci javno dostupni. Mogu se preuzeti s web-mjesta USDA-a u više zasebnih datoteka, po jednu za svaki grad. Kako bismo izbjegli prevelik broj zasebnih datoteka, spojili smo podatke za sve gradove u jednu proračunsku tablicu, pa smo ih već donekle _pripremili_ . Sada pobliže pogledajmo podatke.

### Podaci o bundevama – početni zaključci

Što primjećujete u ovim podacima? Već ste vidjeli da se u njima miješaju tekst, brojevi, prazna polja i neobične vrijednosti koje treba protumačiti.

Koje pitanje možete postaviti o ovim podacima primjenom regresijske tehnike? Što kažete na pitanje: „Predvidjeti cijenu bundeve koja se prodaje u određenom mjesecu.” Ponovno pogledajte podatke: potrebno je napraviti neke izmjene kako biste stvorili strukturu podataka potrebnu za taj zadatak.
## Vježba – analizirajte podatke o bundevama

Upotrijebimo [Pandas](https://pandas.pydata.org/), (što je skraćenica od `Python Data Analysis`) alata vrlo korisnog za oblikovanje podataka, kako bismo analizirali i pripremili ove podatke o bundevama.

### Najprije provjerite nedostaju li datumi

Najprije ćete morati poduzeti korake kako biste provjerili nedostaju li datumi:

1. Pretvorite datume u oblik mjeseca (riječ je o američkim datumima, pa je oblik `MM/DD/YYYY`).
2. Izdvojite mjesec u novi stupac.

Otvorite datoteku _notebook.ipynb_ u programu Visual Studio Code i uvezite proračunsku tablicu u novi Pandasov podatkovni okvir.

1. Upotrijebite funkciju `head()` da biste prikazali prvih pet redaka.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Kojom biste funkcijom prikazali posljednjih pet redaka?

1. Provjerite nedostaju li podaci u trenutačnom podatkovnom okviru:

    ```python
    pumpkins.isnull().sum()
    ```

    Podaci nedostaju, no možda to neće utjecati na zadatak koji trebamo obaviti.

1. Kako biste lakše radili s podatkovnim okvirom, odaberite samo stupce koji su vam potrebni pomoću funkcije `loc` koja iz izvornog podatkovnog okvira izdvaja skup redaka (navedenih kao prvi parametar) i stupaca (navedenih kao drugi parametar). Izraz `:` u primjeru u nastavku znači „svi redci”.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Drugo, odredite prosječnu cijenu bundeve

Razmislite kako odrediti prosječnu cijenu bundeve u određenom mjesecu. Koje biste stupce odabrali za taj zadatak? Savjet: trebat će vam 3 stupca.

Rješenje: izračunajte prosjek stupaca `Low Price` i `High Price` kako biste popunili novi stupac Price te pretvorite stupac Date tako da prikazuje samo mjesec. Srećom, prema prethodnoj provjeri, nema podataka koji nedostaju u datumima ni cijenama.

1. Da biste izračunali prosjek, dodajte sljedeći kod:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Slobodno ispišite podatke koje želite provjeriti pomoću `print(month)`.

2. Sada kopirajte pretvorene podatke u novi Pandasov podatkovni okvir:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Ispis podatkovnog okvira prikazat će čiste i uredno organizirane podatke na temelju kojih možete izraditi novi regresijski model.

### Ali pričekajte! Ovdje nešto nije u redu

Ako pogledate `Package` stupac, bundeve se prodaju u mnogo različitih oblika. Neke se prodaju u mjerama od „1 1/9 bušela”, a neke u mjerama od „1/2 bušela”, neke po komadu, neke po funti, a neke u velikim kutijama različitih širina.

> Čini se da je bundeve vrlo teško dosljedno vagati

Zanimljivo je da se, nakon što pobliže proučite izvorne podatke, sve vrijednosti s `Unit of Sale` jednakim „EACH” ili „PER BIN” također navode s jedinicom `Package` per inch, per bin ili „each”. Čini se da je bundeve vrlo teško dosljedno vagati, pa ih filtrirajmo i odaberimo samo one čiji stupac `Package` sadrži tekst „bushel”.

1. Dodajte filtar na početak datoteke, ispod početnog uvoza datoteke .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ako sada ispišete podatke, vidjet ćete da dobivate samo oko 415 redaka podataka o bundevama koje se prodaju na bušel.

### Ali pričekajte! Treba učiniti još jednu stvar

Jeste li primijetili da se količina u bušelu razlikuje od retka do retka? Trebate normalizirati cijene tako da prikazuju cijenu po bušelu; napravite nekoliko matematičkih izračuna kako biste ih standardizirali.

1. Dodajte ove retke nakon bloka koji stvara podatkovni okvir new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Prema informacijama na web-mjestu [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), težina bušela ovisi o vrsti proizvoda jer je riječ o mjeri volumena. „Bušel rajčica, na primjer, trebao bi težiti 56 funti... Lišće i zelje zauzimaju više prostora, a manje su težine, pa bušel špinata teži samo 20 funti.” Sve je to prilično složeno! Nemojmo se zamarati pretvaranjem bušela u funte, nego odredimo cijenu po bušelu. Sva ova analiza bušela bundeva ipak pokazuje koliko je važno razumjeti prirodu svojih podataka!

Sada možete analizirati cijenu po jedinici na temelju mjere u bušelima. Ako još jednom ispišete podatke, vidjet ćete da su standardizirani.

✅ Jeste li primijetili da su bundeve koje se prodaju na pola bušela vrlo skupe? Možete li zaključiti zašto? Savjet: male su bundeve mnogo skuplje od velikih, vjerojatno zato što ih u jedan bušel stane mnogo više, s obzirom na neiskorišten prostor koji zauzima jedna velika, šuplja bundeva za pitu.

## Strategije vizualizacije

Jedna od zadaća podatkovnog znanstvenika jest prikazati kvalitetu i prirodu podataka s kojima radi. U tu svrhu često izrađuje zanimljive vizualizacije, dijagrame, grafove i grafikone koji prikazuju različite aspekte podataka. Tako može vizualno prikazati odnose i praznine koje bi inače bilo teško otkriti.

[![Strojno učenje za početnike – kako vizualizirati podatke pomoću Matplotliba](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknite gornju sliku da biste pogledali kratki video o vizualizaciji podataka za ovu lekciju.

Vizualizacije mogu pomoći i pri određivanju tehnike strojnog učenja koja najviše odgovara podacima. Raspršeni dijagram koji prati ravnu liniju, na primjer, upućuje na to da su podaci prikladni za linearnu regresiju.

Jedna od biblioteka za vizualizaciju podataka koja dobro funkcionira u Jupyterovim bilježnicama jest [Matplotlib](https://matplotlib.org/) (koju ste vidjeli i u prethodnoj lekciji).

> Steknite više iskustva s vizualizacijom podataka u [ovim vodičima](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Vježba – eksperimentirajte s Matplotlibom

Pokušajte izraditi nekoliko osnovnih grafikona za prikaz novog podatkovnog okvira koji ste upravo stvorili. Što bi prikazao osnovni linijski grafikon?

1. Uvezite Matplotlib pri vrhu datoteke, ispod uvoza Pandasa:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Ponovno pokrenite cijelu bilježnicu kako biste osvježili podatke.
1. Pri dnu bilježnice dodajte ćeliju za prikaz podataka u obliku okvirnog dijagrama:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Raspršeni dijagram koji prikazuje odnos cijene i mjeseca](../../../../translated_images/hr/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Učinite ga korisnim

Da bi grafikoni prikazivali korisne podatke, obično ih je potrebno na neki način grupirati. Pokušajmo izraditi grafikon na kojem os y prikazuje mjesece, a podaci pokazuju raspodjelu vrijednosti.

1. Dodajte ćeliju za izradu grupiranog stupčastog grafikona:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Stupčasti grafikon koji prikazuje odnos cijene i mjeseca](../../../../translated_images/hr/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Vježba – eksperimentirajte sa Seabornom

Matplotlib je moćan alat, no za izradu dotjeranog grafikona može biti potrebno mnogo koda. [Seaborn](https://seaborn.pydata.org/) je biblioteka izgrađena _na vrhu biblioteke_ Matplotlib, namijenjena statističkoj vizualizaciji podataka. Radi izravno s Pandasovim podatkovnim okvirima, primjenjuje privlačne zadane stilove i omogućuje izradu informativnih grafikona uz mnogo manje koda. Budući da Seaborn vraća objekte Matplotliba, i dalje možete upotrijebiti sve što već znate o Matplotlibu da biste dodatno prilagodili rezultat.

> Ako još niste instalirali Seaborn, instalirajte ga pomoću `pip install seaborn`.

1. Uvezite Seaborn pri vrhu bilježnice, ispod ostalih uvoza. Uobičajeno se uvozi kao `sns`:

    ```python
    import seaborn as sns
    ```

### Raspršeni dijagrami za prikaz odnosa

Važan dio istraživanja podataka prije izrade modela jest traženje _odnosa_ među varijablama. Jedan od najboljih alata za to jest [raspršeni dijagram](https://en.wikipedia.org/wiki/Scatter_plot) : ako se čini da točke prate liniju, te dvije varijable možda su korelirane, što je dobar pokazatelj da bi linearni regresijski model mogao funkcionirati.

1. Ponovno izradite raspršeni dijagram odnosa cijene i mjeseca iz prethodnog primjera, ovaj put pomoću Seabornove funkcije [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relacijski grafikon), koja izravno radi sa stupcima vašeg podatkovnog okvira:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seabornov raspršeni dijagram koji prikazuje odnos cijene i mjeseca](../../../../translated_images/hr/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Možete prijeći na linijski grafikon tako da navedete `kind="line"`. Seaborn čak iscrtava osjenčani pojas koji prikazuje interval pouzdanosti oko linije:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seabornov linijski grafikon koji prikazuje odnos cijene i mjeseca](../../../../translated_images/hr/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stupčasti grafikoni za prikaz raspodjela

Ranije ste ručno grupirali podatke kako biste pomoću Matplotliba izradili stupčasti grafikon. Seabornov [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorijski grafikon) može za vas obaviti grupiranje i agregiranje. Prema zadanim postavkama `kind="bar"` prikazuje srednju vrijednost svake kategorije zajedno s crnom crtom koja označava interval pouzdanosti.

1. Izradite stupčasti grafikon prosječne cijene po mjesecima:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Stupčasti grafikon u Seabornu koji prikazuje raspodjelu cijena po mjesecima](../../../../translated_images/hr/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Toplinske karte za prikaz korelacija

Dijagrami raspršenja uspoređuju dvije varijable odjednom. Kada imate nekoliko numeričkih stupaca, [toplinska karta](https://en.wikipedia.org/wiki/Heat_map) omogućuje vam da vidite jačinu odnosa između _svakog_ para stupaca odjednom. To je uobičajen način za uočavanje značajki koje su najviše korelirane prije nego što odlučite koje ćete proslijediti modelu (a ista se vrsta grafikona kasnije koristi za prikaz matrica zabune u klasifikaciji).

1. Izradite matricu korelacije pomoću Pandasa, a zatim je prikažite pomoću Seabornove funkcije [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Mogućnost `annot=True` ispisuje vrijednosti korelacije u svakoj ćeliji:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Toplinska karta u Seabornu koja prikazuje korelacije između numeričkih stupaca](../../../../translated_images/hr/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ili Seaborn?

Vrijedi poznavati obje biblioteke:

- **Matplotlib** omogućuje preciznu kontrolu nad svakim elementom grafikona i osnova je na kojoj se temelji gotovo svaka druga biblioteka za crtanje grafikona u Pythonu.
- **Seaborn** nudi funkcije više razine i privlačne zadane postavke za statističke grafikone, izravno radi s podatkovnim okvirima i često je brži za eksplorativnu analizu podataka.

Uobičajen je pristup najprije upotrijebiti Seaborn za brzo istraživanje podataka, a zatim prijeći na Matplotlib kada trebate prilagoditi pojedinosti.

---

## 🚀Izazov

Istražite različite vrste vizualizacija koje nude Matplotlib i Seaborn. Koje su vrste najprikladnije za regresijske probleme?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ponavljanje i samostalno učenje

Pogledajte mnoge načine vizualizacije podataka. Sastavite popis različitih dostupnih biblioteka i zabilježite koje su najbolje za pojedine vrste zadataka, primjerice za 2D ili 3D vizualizacije. Što ste otkrili?

## Zadatak

[Istraživanje vizualizacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Napomena**:
Ovaj dokument je preveden korištenjem AI prevoditeljskog servisa [Co-op Translator](https://github.com/Azure/co-op-translator). Iako težimo točnosti, imajte na umu da automatski prijevodi mogu sadržavati greške ili netočnosti. Izvorni dokument na izvornom jeziku treba smatrati autoritativnim izvorom. Za važne informacije preporuča se profesionalni ljudski prijevod. Nismo odgovorni za bilo kakva nesporazumevanja ili pogrešne interpretacije koje proizlaze iz korištenja ovog prijevoda.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->