# Vytvořte regresní model pomocí Scikit-learn: příprava a vizualizace dat

![Infografika o vizualizaci dat](../../../../translated_images/cs/data-visualization.54e56dded7c1a804.webp)

Infografika od [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Tato lekce je dostupná v R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Úvod

Teď, když máte připravené nástroje, které potřebujete k vytváření modelů strojového učení pomocí Scikit-learn, můžete začít klást svým datům otázky. Při práci s daty a uplatňování řešení strojového učení je velmi důležité vědět, jak položit správnou otázku, abyste naplno využili potenciál svého datasetu.

V této lekci se naučíte:

- Jak připravit data pro tvorbu modelu.
- Jak používat Matplotlib k vizualizaci dat.
- Jak používat Seaborn k výraznější vizualizaci dat.

## Položení správné otázky vašim datům

Otázka, na kterou potřebujete znát odpověď, určí, jaký typ algoritmů strojového učení využijete. Kvalita získané odpovědi bude do značné míry záviset na povaze vašich dat.

Podívejte se na [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) poskytnutá pro tuto lekci. Tento soubor .csv můžete otevřít ve VS Code. Už při rychlém prohlédnutí je vidět, že obsahuje prázdná místa a směs řetězců a číselných údajů. Je tu také zvláštní sloupec s názvem „Package“, v němž se mísí hodnoty jako „sacks“, „bins“ a další. Data jsou ve skutečnosti trochu neuspořádaná.

[![Strojové učení pro začátečníky – Jak analyzovat a vyčistit dataset](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede přípravou dat pro tuto lekci.

Ve skutečnosti není příliš běžné dostat dataset, který je úplně připravený k okamžitému použití při vytváření modelu strojového učení. V této lekci se naučíte připravit surový dataset pomocí standardních knihoven Pythonu. Naučíte se také různé techniky vizualizace dat.

## Případová studie: „trh s dýněmi“

V této složce najdete v kořenové `data` složce soubor .csv s názvem [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) který obsahuje 1757 řádků údajů o trhu s dýněmi, rozdělených do skupin podle měst. Jde o surová data převzatá z publikace [Standardní zprávy o trzích s terminálovými plodinami speciálních plodin](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) vydávané Ministerstvem zemědělství Spojených států.

### Příprava dat

Tato data jsou veřejně dostupná. Lze je stáhnout z webu USDA v mnoha samostatných souborech, po jednom pro každé město. Abychom se vyhnuli příliš velkému počtu samostatných souborů, spojili jsme data ze všech měst do jedné tabulky, takže jsme je už částečně _připravili_ . Teď se na data podívejme blíže.

### Data o dýních – první závěry

Čeho jste si na těchto datech všimli? Už víte, že obsahují směs řetězců, čísel, prázdných míst a podivných hodnot, kterým je třeba porozumět.

Na jakou otázku lze tato data použít regresní technikou? Co třeba „Předpovědět cenu dýně prodávané v určitém měsíci“? Při dalším pohledu na data zjistíte, že je třeba provést určité změny, abyste vytvořili datovou strukturu potřebnou pro tento úkol.
## Cvičení – analýza dat o dýních

Použijme [Pandas](https://pandas.pydata.org/), (tento název znamená `Python Data Analysis`) nástroj, který se velmi hodí k úpravě dat a analýze a přípravě těchto dat o dýních.

### Nejprve zkontrolujte chybějící data

Nejprve budete muset zkontrolovat, zda nechybí žádná data:

1. Převeďte data na formát měsíce (jde o data v americkém formátu, tedy ve formátu `MM/DD/YYYY`).
2. Extrahujte měsíc do nového sloupce.

Otevřete soubor _notebook.ipynb_ ve Visual Studio Code a naimportujte tabulku do nového datového rámce Pandas.

1. Pomocí `head()` funkce zobrazte prvních pět řádků.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Jakou funkci byste použili k zobrazení posledních pěti řádků?

1. Zkontrolujte, zda v aktuálním datovém rámci nechybí nějaká data:

    ```python
    pumpkins.isnull().sum()
    ```

    Některá data chybí, ale pro daný úkol to možná nebude vadit.

1. Aby se vám s datovým rámcem lépe pracovalo, vyberte pouze potřebné sloupce pomocí `loc` funkce, která z původního datového rámce vybere skupinu řádků (předaných jako první parametr) a sloupců (předaných jako druhý parametr). Výraz `:` v níže uvedeném případě znamená „všechny řádky“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Za druhé určete průměrnou cenu dýně

Zamyslete se nad tím, jak určit průměrnou cenu dýně v daném měsíci. Které sloupce byste pro tento úkol vybrali? Nápověda: budete potřebovat 3 sloupce.

Řešení: vypočítejte průměr sloupců `Low Price` a `High Price` a naplňte jimi nový sloupec Price; sloupec Date převeďte tak, aby zobrazoval pouze měsíc. Naštěstí podle předchozí kontroly žádná data ani ceny nechybí.

1. Průměr vypočítáte přidáním následujícího kódu:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ K ověření můžete vypsat libovolná data pomocí `print(month)`.

2. Nyní zkopírujte převedená data do nového datového rámce Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Výpis datového rámce zobrazí čistý a přehledný dataset, na jehož základě můžete vytvořit nový regresní model.

### Ale počkat! Tady je něco zvláštního

Když se podíváte na sloupec `Package` , dýně se prodávají v mnoha různých podobách. Některé se prodávají v mírách „1 1/9 bušlu“ a jiné v mírách „1/2 bušlu“, některé po jednotlivých kusech, některé na libry a některé ve velkých bednách s různou šířkou.

> Zdá se, že dýně se velmi obtížně váží jednotným způsobem

Při procházení původních dat je zajímavé, že všechny položky s `Unit of Sale` rovným „EACH“ nebo „PER BIN“ mají také typ `Package` udávaný v palcích, na bednu nebo jako „kus“. Dýně se zjevně velmi obtížně váží jednotným způsobem, proto je vyfiltrujeme a vybereme pouze ty, jejichž sloupec `Package` obsahuje řetězec „bushel“.

1. Přidejte filtr na začátek souboru, pod úvodní import souboru .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Pokud teď data vypíšete, uvidíte, že zůstalo jen asi 415 řádků s údaji o dýních prodávaných na bušly.

### Ale počkat! Ještě zbývá jedna věc

Všimli jste si, že se množství v bušlech v jednotlivých řádcích liší? Ceny je třeba normalizovat tak, aby byly uváděny za bušl; proveďte tedy výpočty, které je sjednotí.

1. Přidejte tyto řádky za blok, který vytváří datový rámec new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Podle webu [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), hmotnost bušlu závisí na druhu plodiny, protože jde o objemovou míru. „Bušl rajčat má například vážit 56 liber... Listy a nať zabírají více místa a váží méně, takže bušl špenátu váží jen 20 liber.“ Je to celé dost složité! Nebudeme se zabývat převodem bušlů na libry a místo toho budeme uvádět cenu za bušl. Celé toto zkoumání bušlů dýní však ukazuje, jak důležité je porozumět povaze vašich dat!

Teď můžete analyzovat cenu za jednotku podle množství v bušlech. Pokud data vypíšete ještě jednou, uvidíte, že jsou standardizovaná.

✅ Všimli jste si, že dýně prodávané po půl bušlu jsou velmi drahé? Dokážete zjistit proč? Nápověda: malé dýně jsou mnohem dražší než velké, pravděpodobně proto, že se jich do bušlu vejde mnohem víc, protože jedna velká dutá dýně na koláč v něm zabírá nevyužité místo.

## Strategie vizualizace

Součástí práce datového vědce je ukázat kvalitu a povahu dat, se kterými pracuje. Často proto vytváří zajímavé vizualizace, grafy a diagramy znázorňující různé aspekty dat. Díky tomu může názorně předvést vztahy a mezery, které by jinak bylo obtížné odhalit.

[![Strojové učení pro začátečníky – Jak vizualizovat data pomocí Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede vizualizací dat pro tuto lekci.

Vizualizace mohou také pomoci určit techniku strojového učení, která je pro daná data nejvhodnější. Bodový graf, jehož body například přibližně leží na přímce, naznačuje, že se data hodí pro úlohu lineární regrese.

Jednou z knihoven pro vizualizaci dat, která dobře funguje v Jupyter Notebooks, je [Matplotlib](https://matplotlib.org/) (kterou jste viděli také v předchozí lekci).

> Další zkušenosti s vizualizací dat získáte v [těchto výukových materiálech](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Cvičení – experimentování s Matplotlib

Zkuste vytvořit několik základních grafů, které zobrazí nově vytvořený datový rámec. Co by ukázal základní spojnicový graf?

1. Naimportujte Matplotlib na začátku souboru, pod importem Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Znovu spusťte celý notebook, aby se aktualizoval.
1. Na konec notebooku přidejte buňku, která vykreslí data jako krabicový graf:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Bodový graf zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Udělejte ho užitečným

Aby grafy zobrazovaly užitečná data, obvykle je třeba data nějak seskupit. Zkusme vytvořit graf, jehož osa y bude zobrazovat měsíce a v němž data znázorní rozložení hodnot.

1. Přidejte buňku pro vytvoření seskupeného sloupcového grafu:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Sloupcový graf zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Cvičení – experimentování se Seaborn

Matplotlib je výkonná knihovna, ale vytvoření propracovaného grafu může vyžadovat hodně kódu. [Seaborn](https://seaborn.pydata.org/) je knihovna vytvořená _nadstavbou nad_ Matplotlib, která je určena pro statistickou vizualizaci dat. Pracuje přímo s datovými rámci Pandas, používá atraktivní výchozí styly a umožňuje vytvářet informativní grafy s mnohem menším množstvím kódu. Protože Seaborn vrací objekty Matplotlib, můžete k doladění výsledku stále používat vše, co už o Matplotlib víte.

> Pokud ještě nemáte Seaborn nainstalovaný, nainstalujte ho pomocí `pip install seaborn`.

1. Naimportujte Seaborn na začátek notebooku pod ostatní importy. Běžně se importuje jako `sns`:

    ```python
    import seaborn as sns
    ```

### Bodové grafy pro znázornění vztahů

Důležitou součástí průzkumu dat před vytvořením modelu je hledání _vztahů_ mezi proměnnými. Jedním z nejlepších nástrojů je [bodový graf](https://en.wikipedia.org/wiki/Scatter_plot) : pokud se body zdánlivě řadí podél přímky, mohou spolu tyto dvě proměnné korelovat, což je dobré znamení, že by mohl fungovat model lineární regrese.

1. Znovu vytvořte bodový graf vztahu mezi cenou a měsícem, tentokrát pomocí funkce Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relplot), která pracuje přímo se sloupci vašeho datového rámce:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Bodový graf v Seaborn zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Spojnicový graf můžete vytvořit předáním argumentu `kind="line"`. Seaborn dokonce vykreslí stínované pásmo znázorňující interval spolehlivosti kolem čáry:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Spojnicový graf v Seaborn zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Sloupcové grafy pro znázornění rozložení

Dříve jste data ručně seskupili, abyste pomocí Matplotlib vytvořili sloupcový graf. Seabornův [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategoriální graf) může seskupení a agregaci provést za vás. Ve výchozím nastavení `kind="bar"` zobrazuje průměr každé kategorie spolu s černou čarou znázorňující interval spolehlivosti.

1. Vytvořte sloupcový graf průměrné ceny za jednotlivé měsíce:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Sloupcový graf v Seabornu zobrazující rozložení cen v jednotlivých měsících](../../../../translated_images/cs/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Tepelné mapy pro znázornění korelací

Bodové grafy porovnávají vždy dvě proměnné. Pokud máte několik číselných sloupců, [tepelná mapa](https://en.wikipedia.org/wiki/Heat_map) vám umožní zobrazit sílu vztahu mezi _každou_ dvojicí sloupců najednou. Jde o běžný způsob, jak zjistit, které příznaky spolu nejvíce korelují, než se rozhodnete, které použít jako vstup do modelu (a stejný typ grafu se později používá k zobrazení matic záměn při klasifikaci).

1. Sestavte korelační matici pomocí Pandas a poté ji vykreslete pomocí Seabornu [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Volba `annot=True` zobrazí korelační hodnoty v každé buňce:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Tepelná mapa v Seabornu zobrazující korelace mezi číselnými sloupci](../../../../translated_images/cs/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib, nebo Seaborn?

Obě knihovny stojí za to znát:

- **Matplotlib** vám poskytuje podrobnou kontrolu nad každým prvkem grafu a tvoří základ, na kterém staví téměř všechny ostatní knihovny Pythonu pro tvorbu grafů.
- **Seaborn** nabízí funkce vyšší úrovně a atraktivní výchozí nastavení pro statistické grafy, pracuje přímo s datovými rámci a často umožňuje rychlejší průzkumnou analýzu dat.

Běžným postupem je nejprve použít Seaborn k rychlému prozkoumání dat a poté přejít k Matplotlibu, když potřebujete upravit podrobnosti.

---

## 🚀 Výzva

Prozkoumejte různé typy vizualizací, které Matplotlib a Seaborn nabízejí. Které typy se nejlépe hodí pro regresní úlohy?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Opakování a samostudium

Prohlédněte si mnoho různých způsobů vizualizace dat. Sepište dostupné knihovny a poznamenejte si, které se nejlépe hodí pro konkrétní typy úloh, například pro 2D versus 3D vizualizace. Co zjistíte?

## Zadání

[Zkoumání vizualizací](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->