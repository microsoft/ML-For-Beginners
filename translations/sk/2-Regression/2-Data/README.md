# Vytvorenie regresného modelu pomocou Scikit-learn: príprava a vizualizácia údajov

![Infografika o vizualizácii údajov](../../../../translated_images/sk/data-visualization.54e56dded7c1a804.webp)

Infografika od [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Táto lekcia je dostupná v jazyku R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Úvod

Teraz, keď máte k dispozícii nástroje potrebné na vytváranie modelov strojového učenia pomocou Scikit-learn, môžete začať klásť otázky svojim údajom. Pri práci s údajmi a používaní riešení strojového učenia je veľmi dôležité vedieť klásť správne otázky, aby ste naplno využili možnosti svojho súboru údajov.

V tejto lekcii sa naučíte:

- Ako pripraviť údaje na vytvorenie modelu.
- Ako používať Matplotlib na vizualizáciu údajov.
- Ako používať Seaborn na výraznejšiu vizualizáciu údajov.

## Kladenie správnych otázok o vašich údajoch

Od otázky, na ktorú potrebujete odpoveď, závisí typ algoritmov strojového učenia, ktoré použijete. A kvalita získanej odpovede bude vo veľkej miere závisieť od povahy vašich údajov.

Pozrite sa na [údaje](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) poskytnuté pre túto lekciu. Tento súbor .csv môžete otvoriť vo VS Code. Už pri rýchlom prezretí si všimnete prázdne hodnoty a zmes textových a číselných údajov. Nachádza sa tu aj zvláštny stĺpec s názvom „Package“, v ktorom sú hodnoty ako „sacks“, „bins“ a ďalšie. Údaje sú v skutočnosti trochu neusporiadané.

[![Strojové učenie pre začiatočníkov – analýza a čistenie súboru údajov](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknutím na obrázok vyššie si pozrite krátke video o príprave údajov pre túto lekciu.

V skutočnosti sa len zriedka dostanete k súboru údajov, ktorý je úplne pripravený na okamžité použitie pri vytváraní modelu strojového učenia. V tejto lekcii sa naučíte pripravovať nespracované údaje pomocou štandardných knižníc Pythonu. Naučíte sa tiež rôzne techniky vizualizácie údajov.

## Prípadová štúdia: „trh s tekvicami“

V tomto priečinku nájdete v koreňovom priečinku súbor .csv `data` s názvom [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) s 1 757 riadkami údajov o trhu s tekvicami rozdelenými do skupín podľa miest. Ide o nespracované údaje získané zo správ [Štandardné správy o terminálových trhoch so špeciálnymi plodinami](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) vydávaných Ministerstvom poľnohospodárstva Spojených štátov.

### Príprava údajov

Tieto údaje sú vo verejnej doméne. Z webovej stránky USDA si ich môžete stiahnuť v mnohých samostatných súboroch, po jednom pre každé mesto. Aby sme sa vyhli množstvu samostatných súborov, spojili sme údaje zo všetkých miest do jednej tabuľky, takže sme ich už _pripravili_ trochu. Teraz sa na údaje pozrime bližšie.

### Údaje o tekviciach – prvé závery

Čo si na týchto údajoch všímate? Už ste videli, že obsahujú zmes textových a číselných hodnôt, prázdne hodnoty aj zvláštne údaje, ktorým treba porozumieť.

Akú otázku môžete položiť týmto údajom pomocou regresnej techniky? Čo tak „Predpovedať cenu tekvice predávanej v konkrétnom mesiaci“? Pri ďalšom pohľade na údaje uvidíte, že pred vytvorením dátovej štruktúry potrebnej na túto úlohu musíte urobiť niekoľko úprav.
## Cvičenie – analýza údajov o tekviciach

Použime [Pandas](https://pandas.pydata.org/), (čo je skratka názvu `Python Data Analysis`) nástroja, ktorý je veľmi užitočný na úpravu údajov, ich analýzu a prípravu údajov o tekviciach.

### Najprv skontrolujte chýbajúce dátumy

Najprv budete musieť skontrolovať, či nechýbajú nejaké dátumy:

1. Preveďte dátumy na formát mesiaca (ide o dátumy v americkom formáte, takže formát je `MM/DD/YYYY`).
2. Extrahujte mesiac do nového stĺpca.

Otvorte súbor _notebook.ipynb_ vo Visual Studio Code a importujte tabuľku do nového dátového rámca Pandas.

1. Použite `head()` funkciu na zobrazenie prvých piatich riadkov.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Akú funkciu by ste použili na zobrazenie posledných piatich riadkov?

1. Skontrolujte, či v aktuálnom dátovom rámci chýbajú údaje:

    ```python
    pumpkins.isnull().sum()
    ```

    Niektoré údaje chýbajú, ale pri tejto úlohe to možno nebude prekážať.

1. Ak chcete s dátovým rámcom pracovať jednoduchšie, vyberte iba potrebné stĺpce pomocou `loc` funkcie, ktorá z pôvodného dátového rámca vyberie skupinu riadkov (zadaných ako prvý parameter) a stĺpcov (zadaných ako druhý parameter). Výraz `:` v nasledujúcom príklade znamená „všetky riadky“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Po druhé, určte priemernú cenu tekvice

Zamyslite sa nad tým, ako určiť priemernú cenu tekvice v konkrétnom mesiaci. Ktoré stĺpce by ste na túto úlohu vybrali? Pomôcka: budete potrebovať 3 stĺpce.

Riešenie: vypočítajte priemer stĺpcov `Low Price` a `High Price` a vyplňte nimi nový stĺpec Price. Stĺpec Date zároveň upravte tak, aby zobrazoval iba mesiac. Našťastie podľa predchádzajúcej kontroly nechýbajú žiadne dátumy ani ceny.

1. Na výpočet priemeru pridajte nasledujúci kód:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Na kontrolu môžete vypísať ľubovoľné údaje pomocou `print(month)`.

2. Teraz skopírujte prevedené údaje do nového dátového rámca Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Po vypísaní dátového rámca uvidíte čistý a prehľadný súbor údajov, na ktorom môžete vytvoriť nový regresný model.

### Ale počkajte! Niečo tu nesedí

Ak sa pozriete na stĺpec `Package` tekvice sa predávajú v mnohých rôznych baleniach. Niektoré sa predávajú v mierach „1 1/9 bušlov“ a niektoré v mierach „1/2 bušlov“, niektoré po kusoch, niektoré na váhu a niektoré vo veľkých debnách s rôznou šírkou.

> Zdá sa, že tekvice sa vážia veľmi nejednotne

Pri skúmaní pôvodných údajov je zaujímavé, že všetko, čo má `Unit of Sale` hodnotu „EACH“ alebo „PER BIN“, má zároveň typ jednotky na palec, na debnu alebo „kus“. Zdá sa, že tekvice sa vážia veľmi nejednotne, preto ich vyfiltrujme a vyberme iba tie, ktorých hodnota obsahuje reťazec „bushel“ v stĺpci `Package` stĺpec. `Package` Pridajte filter na začiatok súboru pod úvodný import súboru .csv:

1. Ak teraz údaje vypíšete, uvidíte, že zostalo iba približne 415 riadkov s tekvicami predávanými na bušle.

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ale počkajte

### Ešte treba urobiť jednu vec! Všimli ste si, že počet bušlov sa v jednotlivých riadkoch líši? Ceny musíte normalizovať tak, aby vyjadrovali cenu za bušel. Upravte ich teda matematicky, aby ste ich zjednotili.

Pridajte tieto riadky za blok, ktorý vytvára dátový rámec

1. : new_pumpkins ✅ Podľa zdroja

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

The Spruce Eats [, hmotnosť bušľa závisí od druhu plodiny, pretože ide o mieru objemu. „Bušel paradajok by mal napríklad vážiť 56 libier... Listová zelenina zaberá viac miesta a váži menej, takže bušel špenátu váži iba 20 libier.“ Je to celé dosť komplikované](https://www.thespruceeats.com/how-much-is-a-bushel-1389308)Nebudeme sa zaoberať prepočtom bušlov na libry a namiesto toho budeme určovať cenu za bušel. Celé toto skúmanie bušlov s tekvicami však ukazuje, aké dôležité je porozumieť povahe svojich údajov! Teraz môžete analyzovať cenu za jednotku podľa merania v bušloch. Ak údaje ešte raz vypíšete, uvidíte, že sú zjednotené.!

✅ Všimli ste si, že tekvice predávané po polovici bušľa sú veľmi drahé? Viete zistiť prečo? Pomôcka: malé tekvice sú pravdepodobne oveľa drahšie než veľké, pretože sa ich do jedného bušľa zmestí oveľa viac a veľká dutá tekvica na koláč v ňom zaberá nevyužité miesto.

Stratégie vizualizácie

## Súčasťou práce dátového vedca je ukázať kvalitu a povahu údajov, s ktorými pracuje. Na tento účel často vytvára zaujímavé vizualizácie, grafy a diagramy, ktoré zobrazujú rôzne aspekty údajov. Vďaka nim možno vizuálne znázorniť vzťahy a medzery, ktoré by sa inak odhaľovali len ťažko.

Strojové učenie pre začiatočníkov – vizualizácia údajov pomocou Matplotlib

[![🎥 Kliknutím na obrázok vyššie si pozrite krátke video o vizualizácii údajov pre túto lekciu.](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> Vizualizácie môžu pomôcť aj pri výbere najvhodnejšej techniky strojového učenia pre dané údaje. Napríklad bodový graf, ktorého body sa usporadúvajú pozdĺž priamky, naznačuje, že údaje sú vhodné na lineárnu regresiu.

Jednou z knižníc na vizualizáciu údajov, ktorá dobre funguje v zápisníkoch Jupyter, je

Matplotlib [ktorú ste videli aj v predchádzajúcej lekcii](https://matplotlib.org/) (Viac skúseností s vizualizáciou údajov získate v).

> týchto tutoriáloch [Cvičenie – experimentovanie s Matplotlib](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Skúste vytvoriť niekoľko základných grafov na zobrazenie nového dátového rámca, ktorý ste práve vytvorili. Čo by zobrazoval jednoduchý čiarový graf?

Importujte Matplotlib na začiatku súboru pod importom Pandas:

1. Znova spustite celý zápisník, aby sa údaje aktualizovali.

    ```python
    import matplotlib.pyplot as plt
    ```

1. Na koniec zápisníka pridajte bunku, ktorá zobrazí údaje v podobe krabicového grafu:
1. Bodový graf znázorňujúci vzťah medzi cenou a mesiacom

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Urobte ho užitočným](../../../../translated_images/sk/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Aby grafy zobrazovali užitočné údaje, zvyčajne ich treba nejako zoskupiť. Skúsme vytvoriť graf, v ktorom os y zobrazuje mesiace a údaje znázorňujú ich rozdelenie.

Pridajte bunku na vytvorenie zoskupeného stĺpcového grafu:

1. Stĺpcový graf znázorňujúci vzťah medzi cenou a mesiacom

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Cvičenie – experimentovanie so Seaborn](../../../../translated_images/sk/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Matplotlib je výkonný nástroj, ale vytvorenie prepracovaného grafu si môže vyžadovať veľa kódu.

Seaborn [je knižnica vytvorená](https://seaborn.pydata.org/) nad knižnicou _Matplotlib, ktorá je určená na štatistickú vizualizáciu údajov. Pracuje priamo s dátovými rámcami Pandas, používa atraktívne predvolené štýly a umožňuje vytvárať informatívne grafy s oveľa menším množstvom kódu. Keďže Seaborn vracia objekty Matplotlib, stále môžete využiť všetko, čo už o Matplotlib viete, a doladiť tak výsledný graf._ Ak ešte nemáte nainštalovanú knižnicu Seaborn, nainštalujte ju pomocou

> Importujte Seaborn na začiatku zápisníka pod ostatnými importmi. Podľa zaužívanej konvencie sa importuje ako `pip install seaborn`.

1. Bodové grafy na znázornenie vzťahov `sns`:

    ```python
    import seaborn as sns
    ```

### Dôležitou súčasťou skúmania údajov pred vytvorením modelu je hľadanie

vzťahov _medzi premennými. Jedným z najlepších nástrojov na tento účel je_ bodový graf [: ak sa body zdanlivo usporadúvajú pozdĺž priamky, tieto dve premenné môžu korelovať, čo je dobrým znamením, že by mohol fungovať model lineárnej regresie.](https://en.wikipedia.org/wiki/Scatter_plot) Znova vytvorte bodový graf závislosti ceny od mesiaca, tentoraz pomocou funkcie Seaborn

1. relačný graf [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (, ktorá pracuje priamo so stĺpcami dátového rámca:)Bodový graf v Seaborn znázorňujúci vzťah medzi cenou a mesiacom

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Čiarový graf môžete vytvoriť tak, že zadáte](../../../../translated_images/sk/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. . Seaborn dokonca vykreslí tieňovaný pás znázorňujúci interval spoľahlivosti okolo čiary: `kind="line"`Čiarový graf v Seaborn znázorňujúci vzťah medzi cenou a mesiacom

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Čiarový graf v Seaborn znázorňujúci vzťah medzi cenou a mesiacom](../../../../translated_images/sk/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stĺpcové grafy na znázornenie rozdelení

Údaje ste predtým zoskupovali ručne, aby ste pomocou Matplotlib vytvorili stĺpcový graf. Funkcia Seaborn [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorický graf) dokáže zoskupenie a agregáciu vykonať za vás. Predvolene `kind="bar"` zobrazuje priemer každej kategórie spolu s čiernou čiarou označujúcou interval spoľahlivosti.

1. Vytvorte stĺpcový graf priemernej ceny za jednotlivé mesiace:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Stĺpcový graf Seaborn zobrazujúci rozdelenie cien podľa mesiacov](../../../../translated_images/sk/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Tepelné mapy na znázornenie korelácií

Bodové grafy porovnávajú vždy dve premenné. Ak máte viacero číselných stĺpcov, [tepelná mapa](https://en.wikipedia.org/wiki/Heat_map) vám umožní zobraziť silu vzťahu medzi _každou_ dvojicou stĺpcov naraz. Je to bežný spôsob, ako zistiť, ktoré príznaky spolu najviac korelujú, ešte pred výberom tých, ktoré použijete ako vstup do modelu (a rovnaký typ grafu sa neskôr používa na zobrazenie matíc zámen v klasifikácii).

1. Vytvorte korelačnú maticu pomocou Pandas a potom ju vykreslite pomocou Seabornovho [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Možnosť `annot=True` vypíše korelačné hodnoty do každej bunky:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Tepelná mapa Seaborn zobrazujúca korelácie medzi číselnými stĺpcami](../../../../translated_images/sk/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib alebo Seaborn?

Obe knižnice sa oplatí poznať:

- **Matplotlib** vám poskytuje podrobnú kontrolu nad každým prvkom grafu a tvorí základ, na ktorom stavia takmer každá ďalšia knižnica na vykresľovanie grafov v Pythone.
- **Seaborn** ponúka funkcie vyššej úrovne a atraktívne predvolené nastavenia pre štatistické grafy, pracuje priamo s dátovými rámcami a pri prieskumnej analýze údajov je často rýchlejšia.

Bežný postup je použiť Seaborn na rýchle preskúmanie údajov a potom prejsť na Matplotlib, keď potrebujete prispôsobiť podrobnosti.

---

## 🚀Výzva

Preskúmajte rôzne typy vizualizácií, ktoré ponúkajú Matplotlib a Seaborn. Ktoré typy sú najvhodnejšie pre regresné úlohy?

## [Kvíz po prednáške](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Opakovanie a samostatné štúdium

Pozrite sa na množstvo spôsobov vizualizácie údajov. Vytvorte zoznam dostupných knižníc a zaznamenajte, ktoré sú najvhodnejšie pre konkrétne typy úloh, napríklad pre 2D alebo 3D vizualizácie. Čo ste zistili?

## Zadanie

[Skúmanie vizualizácií](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->