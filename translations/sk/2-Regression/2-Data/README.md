# Vytvorte regresný model pomocou Scikit-learn: príprava a vizualizácia údajov

![Infografika o vizualizácii údajov](../../../../translated_images/sk/data-visualization.54e56dded7c1a804.webp)

Infografika od [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Táto lekcia je dostupná v jazyku R!!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Úvod

Teraz, keď máte pripravené nástroje potrebné na to, aby ste sa pustili do vytvárania modelov strojového učenia pomocou Scikit-learn, môžete začať klásť otázky o svojich údajoch. Pri práci s údajmi a používaní riešení strojového učenia je veľmi dôležité vedieť klásť správne otázky, aby ste naplno využili potenciál svojho súboru údajov.

V tejto lekcii sa naučíte:

- Ako pripraviť údaje na vytvorenie modelu.
- Ako používať Matplotlib na vizualizáciu údajov.
- Ako používať Seaborn na výraznejšiu vizualizáciu údajov.

## Kladenie správnych otázok o údajoch

Otázka, na ktorú potrebujete odpoveď, určuje, aké algoritmy strojového učenia použijete. Kvalita získanej odpovede bude do veľkej miery závisieť od povahy vašich údajov.

Pozrite sa na [údaje](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) poskytnuté pre túto lekciu. Tento súbor .csv môžete otvoriť vo Visual Studio Code. Pri rýchlom prehliadnutí si hneď všimnete prázdne polia a kombináciu textových a číselných údajov. Nachádza sa tu aj zvláštny stĺpec s názvom „Package“, v ktorom sa miešajú hodnoty ako „sacks“, „bins“ a ďalšie. Údaje sú v skutočnosti trochu neusporiadané.

[![Strojové učenie pre začiatočníkov – analýza a čistenie súboru údajov](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video s postupom prípravy údajov pre túto lekciu.

V skutočnosti nie je veľmi bežné dostať súbor údajov, ktorý je úplne pripravený na okamžité použitie pri vytváraní modelu strojového učenia. V tejto lekcii sa naučíte pripravovať nespracované údaje pomocou štandardných knižníc jazyka Python. Naučíte sa aj rôzne techniky vizualizácie údajov.

## Prípadová štúdia: „trh s tekvicami“

V tomto priečinku nájdete v koreňovom `data` priečinku súbor .csv s názvom [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ktorý obsahuje 1757 riadkov údajov o trhu s tekvicami, rozdelených podľa miest. Ide o nespracované údaje prevzaté z [Štandardných správ o terminálových trhoch so špeciálnymi plodinami](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) vydávaných Ministerstvom poľnohospodárstva Spojených štátov.

### Príprava údajov

Tieto údaje sú vo verejnej doméne. Z webovej stránky USDA si ich môžete stiahnuť v mnohých samostatných súboroch, osobitne pre každé mesto. Aby sme sa vyhli príliš veľkému počtu samostatných súborov, spojili sme údaje zo všetkých miest do jednej tabuľky, takže sme ich už _pripravili_ do istej miery. Teraz sa na údaje pozrime bližšie.

### Údaje o tekviciach – prvé závery

Čo si na týchto údajoch všímate? Už ste videli, že sa v nich miešajú textové a číselné hodnoty, prázdne polia aj zvláštne hodnoty, ktorým musíte porozumieť.

Akú otázku môžete týmto údajom položiť pomocou regresnej techniky? Čo tak „Predpovedať cenu tekvice predávanej v konkrétnom mesiaci“? Pri opätovnom pohľade na údaje si všimnete, že je potrebné vykonať niekoľko zmien, aby vznikla dátová štruktúra potrebná na túto úlohu.
## Cvičenie – analýza údajov o tekviciach

Použime [Pandas](https://pandas.pydata.org/), (tento názov znamená `Python Data Analysis`) veľmi užitočný nástroj na úpravu údajov, s ktorým môžeme tieto údaje o tekviciach analyzovať a pripraviť.

### Najprv skontrolujte chýbajúce dátumy

Najprv budete musieť skontrolovať, či nechýbajú nejaké dátumy:

1. Preveďte dátumy na formát mesiaca (ide o dátumy v americkom formáte, takže formát je `MM/DD/YYYY`).
2. Vyberte mesiac do nového stĺpca.

Otvorte súbor _notebook.ipynb_ vo Visual Studio Code a naimportujte tabuľku do nového dátového rámca Pandas.

1. Použite funkciu `head()` na zobrazenie prvých piatich riadkov.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Ktorú funkciu by ste použili na zobrazenie posledných piatich riadkov?

1. Skontrolujte, či v aktuálnom dátovom rámci nechýbajú údaje:

    ```python
    pumpkins.isnull().sum()
    ```

    Niektoré údaje chýbajú, ale možno to pri tejto úlohe nebude prekážať.

1. Aby sa vám s dátovým rámcom pracovalo jednoduchšie, vyberte iba potrebné stĺpce pomocou funkcie `loc` ktorá z pôvodného dátového rámca vyberie skupinu riadkov (zadanú ako prvý parameter) a stĺpcov (zadaných ako druhý parameter). Výraz `:` v nasledujúcom príklade znamená „všetky riadky“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Po druhé, určte priemernú cenu tekvice

Zamyslite sa, ako určiť priemernú cenu tekvice v konkrétnom mesiaci. Ktoré stĺpce by ste na túto úlohu vybrali? Pomôcka: budete potrebovať 3 stĺpce.

Riešenie: vypočítajte priemer hodnôt v stĺpcoch `Low Price` a `High Price` a výsledkami vyplňte nový stĺpec Price; stĺpec Date zároveň upravte tak, aby zobrazoval iba mesiac. Našťastie podľa vyššie uvedenej kontroly nechýbajú žiadne dátumy ani ceny.

1. Na výpočet priemeru pridajte nasledujúci kód:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Ak chcete niečo skontrolovať, pokojne si vytlačte ľubovoľné údaje pomocou `print(month)`.

2. Teraz skopírujte prevedené údaje do nového dátového rámca Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Po vypísaní dátového rámca uvidíte čistý a prehľadný súbor údajov, na ktorom môžete vytvoriť nový regresný model.

### Ale počkajte! Niečo tu nesedí

Ak sa pozriete na `Package` stĺpec, tekvice sa predávajú v mnohých rôznych baleniach. Niektoré sa predávajú v mierkach „1 1/9 bushel“ a niektoré v mierkach „1/2 bushel“, niektoré po kusoch, niektoré na libry a niektoré vo veľkých debnách s rôznou šírkou.

> Zdá sa, že tekvice sa veľmi ťažko vážia jednotným spôsobom

Pri podrobnejšom skúmaní pôvodných údajov si všimnete, že všetky hodnoty, pri ktorých sa `Unit of Sale` rovná „EACH“ alebo „PER BIN“, majú zároveň typ `Package` „per inch“, „per bin“ alebo „each“. Zdá sa, že tekvice sa veľmi ťažko vážia jednotným spôsobom, preto ich odfiltrujme a vyberme iba tie, ktorých stĺpec `Package` obsahuje reťazec „bushel“.

1. Na začiatok súboru, pod počiatočný import .csv, pridajte filter:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ak teraz vypíšete údaje, uvidíte, že zostalo iba približne 415 riadkov s tekvicami predávanými v bušloch.

### Ale počkajte! Ešte je potrebné urobiť jednu vec

Všimli ste si, že množstvo zodpovedajúce bušlu sa v jednotlivých riadkoch líši? Ceny treba normalizovať tak, aby sa uvádzali za jeden bušel, preto ich matematicky upravte na jednotný základ.

1. Za blok, v ktorom vytvárate dátový rámec new_pumpkins pridajte tieto riadky:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Podľa stránky [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), hmotnosť bušlu závisí od druhu plodiny, pretože ide o objemovú mieru. „Bušel paradajok by mal napríklad vážiť 56 libier... Listy a zelenina zaberajú viac miesta a majú menšiu hmotnosť, takže bušel špenátu váži iba 20 libier.“ Je to celé dosť komplikované! Netrápme sa prevodom bušlov na libry a namiesto toho stanovme cenu za bušel. Celé toto skúmanie bušlov tekvíc však ukazuje, aké dôležité je porozumieť povahe svojich údajov!

Teraz môžete analyzovať cenu za jednotku podľa merania v bušloch. Ak údaje ešte raz vypíšete, uvidíte, že sú zjednotené.

✅ Všimli ste si, že tekvice predávané po polovici bušlu sú veľmi drahé? Viete zistiť prečo? Pomôcka: malé tekvice sú oveľa drahšie než veľké, pravdepodobne preto, že ich je v jednom bušli oveľa viac, keďže jedna veľká dutá tekvica na koláč zaberá veľa miesta.

## Stratégie vizualizácie

Súčasťou práce dátového vedca je ukazovať kvalitu a povahu údajov, s ktorými pracuje. Často preto vytvára zaujímavé vizualizácie, grafy a diagramy, ktoré znázorňujú rôzne aspekty údajov. Vďaka nim môže vizuálne odhaliť vzťahy a medzery, ktoré by sa inak hľadali len ťažko.

[![Strojové učenie pre začiatočníkov – vizualizácia údajov pomocou Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video o vizualizácii údajov pre túto lekciu.

Vizualizácie môžu pomôcť určiť aj to, ktorá technika strojového učenia je pre údaje najvhodnejšia. Napríklad bodový graf, ktorého body sa približne rozkladajú pozdĺž priamky, naznačuje, že údaje sú vhodným kandidátom na lineárnu regresiu.

Jednou z knižníc na vizualizáciu údajov, ktorá dobre funguje v poznámkových blokoch Jupyter, je [Matplotlib](https://matplotlib.org/) (ktorú ste videli aj v predchádzajúcej lekcii).

> Ďalšie skúsenosti s vizualizáciou údajov získate v [týchto návodoch](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Cvičenie – experimentovanie s Matplotlib

Skúste vytvoriť niekoľko základných grafov na zobrazenie práve vytvoreného dátového rámca. Čo by zobrazil jednoduchý čiarový graf?

1. Na začiatok súboru pod import Pandas naimportujte Matplotlib:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Znova spustite celý poznámkový blok, aby sa aktualizoval.
1. Na konci poznámkového bloku pridajte bunku, ktorá zobrazí údaje ako krabicový graf:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Bodový graf zobrazujúci vzťah medzi cenou a mesiacom](../../../../translated_images/sk/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Urobte ho užitočným

Aby grafy zobrazovali užitočné údaje, zvyčajne ich treba nejako zoskupiť. Skúsme vytvoriť graf, v ktorom os y zobrazuje mesiace a údaje znázorňujú ich rozdelenie.

1. Pridajte bunku na vytvorenie zoskupeného stĺpcového grafu:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Stĺpcový graf zobrazujúci vzťah medzi cenou a mesiacom](../../../../translated_images/sk/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Cvičenie – experimentovanie so Seaborn

Matplotlib je výkonný nástroj, ale na vytvorenie vyladeného grafu môže byť potrebné napísať veľa kódu. [Seaborn](https://seaborn.pydata.org/) je knižnica vytvorená _nadstavbou nad_ Matplotlib a určená na štatistickú vizualizáciu údajov. Funguje priamo s dátovými rámcami Pandas, používa atraktívne predvolené štýly a umožňuje vytvárať informatívne grafy s oveľa menším množstvom kódu. Keďže Seaborn vracia objekty Matplotlib, stále môžete pri dolaďovaní výsledku používať všetko, čo už o Matplotlib viete.

> Ak ešte nemáte nainštalovaný Seaborn, nainštalujte ho pomocou `pip install seaborn`.

1. Na začiatok poznámkového bloku, pod ostatné importy, naimportujte Seaborn. Podľa zaužívanej konvencie sa importuje ako `sns`:

    ```python
    import seaborn as sns
    ```

### Bodové grafy na znázornenie vzťahov

Dôležitou súčasťou skúmania údajov pred vytvorením modelu je hľadanie _vzťahov_ medzi premennými. Jedným z najlepších nástrojov na to je [bodový graf](https://en.wikipedia.org/wiki/Scatter_plot) : ak body približne vytvárajú priamku, medzi týmito dvoma premennými môže byť korelácia, čo naznačuje, že lineárny regresný model by mohol fungovať.

1. Znova vytvorte predchádzajúci bodový graf závislosti ceny od mesiaca, tentoraz pomocou funkcie Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relačný graf), ktorá priamo pracuje so stĺpcami vášho dátového rámca:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Bodový graf v Seaborn zobrazujúci vzťah medzi cenou a mesiacom](../../../../translated_images/sk/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Čiarový graf vytvoríte zadaním `kind="line"`. Seaborn dokonca vykreslí zatienený pás označujúci interval spoľahlivosti okolo čiary:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Čiarový graf v Seaborn zobrazujúci vzťah medzi cenou a mesiacom](../../../../translated_images/sk/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stĺpcové grafy na zobrazenie rozdelenia

Predtým ste údaje zoskupili ručne a vytvorili stĺpcový graf pomocou Matplotlib. Funkcia Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorický graf) dokáže zoskupiť a agregovať údaje za vás. Predvolene `kind="bar"` zobrazuje priemer každej kategórie spolu s čiernou čiarou označujúcou interval spoľahlivosti.

1. Vytvorte stĺpcový graf priemernej ceny za jednotlivé mesiace:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Stĺpcový graf Seaborn zobrazujúci rozdelenie cien podľa mesiacov](../../../../translated_images/sk/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Tepelné mapy na zobrazenie korelácií

Bodové grafy porovnávajú vždy dve premenné. Ak máte niekoľko číselných stĺpcov, [tepelná mapa](https://en.wikipedia.org/wiki/Heat_map) vám umožňuje zobraziť silu vzťahu medzi _každou_ dvojicou stĺpcov naraz. Je to bežný spôsob, ako zistiť, ktoré príznaky spolu najviac korelujú, skôr než sa rozhodnete, ktoré z nich použijete ako vstup do modelu (a rovnaký typ grafu sa neskôr používa na zobrazenie matíc zámen v klasifikácii).

1. Vytvorte korelačnú maticu pomocou Pandas a potom ju vykreslite funkciou Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Možnosť `annot=True` vypíše korelačné hodnoty do každej bunky:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Tepelná mapa Seaborn zobrazujúca korelácie medzi číselnými stĺpcami](../../../../translated_images/sk/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib alebo Seaborn?

Obe knižnice sa oplatí poznať:

- **Matplotlib** poskytuje podrobnú kontrolu nad každým prvkom grafu a tvorí základ, na ktorom stavia takmer každá ďalšia knižnica Pythonu na tvorbu grafov.
- **Seaborn** ponúka funkcie vyššej úrovne a atraktívne predvolené nastavenia pre štatistické grafy, pracuje priamo s dátovými rámcami a pri prieskumnej analýze údajov je často rýchlejšia.

Bežný pracovný postup je použiť Seaborn na rýchle preskúmanie údajov a potom prejsť na Matplotlib, keď potrebujete upraviť podrobnosti.

---

## 🚀Výzva

Preskúmajte rôzne typy vizualizácií, ktoré ponúkajú Matplotlib a Seaborn. Ktoré typy sú najvhodnejšie pre regresné úlohy?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Opakovanie a samostatné štúdium

Pozrite sa na množstvo spôsobov vizualizácie údajov. Zostavte zoznam dostupných knižníc a poznačte si, ktoré sa najlepšie hodia na jednotlivé typy úloh, napríklad na 2D alebo 3D vizualizácie. Čo ste zistili?

## Zadanie

[Skúmanie vizualizácie](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->