# Vytvořte regresní model pomocí Scikit-learn: příprava a vizualizace dat

![Infografika o vizualizaci dat](../../../../translated_images/cs/data-visualization.54e56dded7c1a804.webp)

Infografika od [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Tato lekce je dostupná v jazyce R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Úvod

Nyní, když máte připravené nástroje potřebné k vytváření modelů strojového učení pomocí Scikit-learn, můžete začít klást svým datům otázky. Při práci s daty a uplatňování řešení strojového učení je velmi důležité vědět, jak položit správnou otázku, abyste plně využili potenciál své datové sady.

V této lekci se naučíte:

- Jak připravit data pro tvorbu modelu.
- Jak používat Matplotlib k vizualizaci dat.
- Jak používat Seaborn k názornější vizualizaci dat.

## Jak klást svým datům správné otázky

Otázka, na kterou potřebujete znát odpověď, určí, jaké algoritmy strojového učení použijete. Kvalita získané odpovědi bude do značné míry záviset na povaze vašich dat.

Podívejte se na [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) poskytnutá pro tuto lekci. Tento soubor .csv můžete otevřít ve VS Code. I při rychlém prohlédnutí je vidět, že obsahuje prázdná místa a směs textových a číselných dat. Je tu také zvláštní sloupec s názvem „Package“, ve kterém se mísí hodnoty „sacks“, „bins“ a další. Data jsou ve skutečnosti trochu neuspořádaná.

[![Strojové učení pro začátečníky – Analýza a čištění datové sady](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede přípravou dat pro tuto lekci.

Ve skutečnosti není příliš běžné dostat datovou sadu, která je hned připravená k použití při vytváření modelu strojového učení. V této lekci se naučíte připravit nezpracovanou datovou sadu pomocí standardních knihoven Pythonu. Naučíte se také různé techniky vizualizace dat.

## Případová studie: „trh s dýněmi“

V této složce najdete v kořenové `data` složce soubor .csv s názvem [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) který obsahuje 1757 řádků dat o trhu s dýněmi, roztříděných podle měst. Jde o nezpracovaná data získaná z [standardních zpráv o terminálových trzích se speciálními plodinami](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) zveřejňovaných Ministerstvem zemědělství Spojených států.

### Příprava dat

Tato data jsou volným dílem. Lze je stáhnout z webu USDA v mnoha samostatných souborech, po jednom pro každé město. Abychom se vyhnuli příliš mnoha samostatným souborům, spojili jsme data ze všech měst do jedné tabulky, takže jsme je už _trochu připravili_ Dále se na data podívejme zblízka.

### Data o dýních – první závěry

Čeho si na těchto datech všímáte? Už jste viděli, že se v nich mísí text, čísla, prázdná místa i podivné hodnoty, kterým je třeba porozumět.

Jakou otázku můžete těmto datům položit pomocí regresní metody? Co třeba: „Předpovězte cenu dýně prodávané v daném měsíci.“ Při dalším pohledu na data zjistíte, že je třeba provést určité úpravy, abyste vytvořili datovou strukturu potřebnou pro tento úkol.
## Cvičení – analýza dat o dýních

Použijme [Pandas](https://pandas.pydata.org/), (název znamená `Python Data Analysis`) nástroj, který je velmi užitečný pro úpravu dat a analýzu a přípravu těchto dat o dýních.

### Nejprve zkontrolujte chybějící data

Nejprve bude třeba zkontrolovat, zda nechybějí data:

1. Převeďte data na formát měsíce (jde o americké datumy, takže formát je `MM/DD/YYYY`).
2. Extrahujte měsíc do nového sloupce.

Otevřete soubor _notebook.ipynb_ ve Visual Studio Code a naimportujte tabulku do nového datového rámce Pandas.

1. Použijte funkci `head()` k zobrazení prvních pěti řádků.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Jakou funkci byste použili k zobrazení posledních pěti řádků?

1. Zkontrolujte, zda v aktuálním datovém rámci nechybějí data:

    ```python
    pumpkins.isnull().sum()
    ```

    Některá data chybějí, ale pro daný úkol to možná nebude vadit.

1. Aby se vám s datovým rámcem lépe pracovalo, vyberte pouze potřebné sloupce pomocí funkce `loc` která z původního datového rámce vybere skupinu řádků (předaných jako první parametr) a sloupců (předaných jako druhý parametr). Výraz `:` v níže uvedeném případě znamená „všechny řádky“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Za druhé určete průměrnou cenu dýně

Zamyslete se, jak určit průměrnou cenu dýně v daném měsíci. Které sloupce byste pro tento úkol vybrali? Nápověda: budete potřebovat 3 sloupce.

Řešení: vypočítejte průměr sloupců `Low Price` a `High Price` a naplňte jimi nový sloupec Price. Sloupec Date převeďte tak, aby zobrazoval pouze měsíc. Naštěstí podle výše uvedené kontroly nechybějí žádná data ani ceny.

1. Pro výpočet průměru přidejte následující kód:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ K ověření můžete vypsat libovolná data pomocí `print(month)`.

2. Nyní zkopírujte převedená data do nového datového rámce Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Po vypsání datového rámce uvidíte čistou a přehlednou datovou sadu, na jejímž základě můžete vytvořit nový regresní model.

### Ale počkat! Je tu něco zvláštního

Když se podíváte na `Package` sloupec, zjistíte, že se dýně prodávají v mnoha různých jednotkách. Některé se prodávají v mírách „1 1/9 bušlů“ a některé v mírách „1/2 bušlů“, některé po kusech, jiné na libry a další ve velkých bednách s různou šířkou.

> Zdá se, že dýně je velmi obtížné vážit jednotným způsobem

Při bližším prozkoumání původních dat je zajímavé, že u všech položek s hodnotou `Unit of Sale` „EACH“ nebo „PER BIN“ je zároveň uveden typ `Package` „per inch“, „per bin“ nebo „each“. Zdá se, že dýně je velmi obtížné vážit jednotným způsobem, takže data vyfiltrujeme a ponecháme jen dýně, u kterých se ve sloupci `Package` nachází řetězec „bushel“.

1. Přidejte filtr na začátek souboru, pod úvodní import souboru .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Pokud nyní data vypíšete, uvidíte, že zůstalo jen asi 415 řádků s údaji o dýních prodávaných na bušly.

### Ale počkat! Ještě zbývá jedna věc

Všimli jste si, že se množství v bušlech v jednotlivých řádcích liší? Ceny je třeba normalizovat tak, aby odpovídaly ceně za bušl. Proveďte tedy výpočet, kterým je sjednotíte.

1. Přidejte tyto řádky za blok, který vytváří datový rámec new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Podle [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), hmotnost bušlu závisí na druhu plodiny, protože jde o objemovou míru. „Bušl rajčat má například vážit 56 liber… Listy a zelenina zabírají více místa a váží méně, takže bušl špenátu váží jen 20 liber.“ Je to docela složité! Převod bušlů na libry raději neřešme a místo toho stanovme cenu za bušl. Celé toto zkoumání bušlů dýní ale ukazuje, jak důležité je rozumět povaze svých dat!

Nyní můžete analyzovat cenu za jednotku na základě míry v bušlech. Pokud data ještě jednou vypíšete, uvidíte, že jsou ceny sjednocené.

✅ Všimli jste si, že dýně prodávané po polovině bušlu jsou velmi drahé? Dokážete přijít na to proč? Nápověda: malé dýně jsou mnohem dražší než velké, pravděpodobně proto, že se jich do bušlu vejde mnohem více a velká dutá dýně na koláč v něm zabírá spoustu nevyužitého místa.

## Strategie vizualizace

Součástí práce datového vědce je ukazovat kvalitu a povahu dat, se kterými pracuje. Často proto vytváří zajímavé vizualizace, grafy a diagramy, které zobrazují různé aspekty dat. Díky tomu lze vizuálně odhalit souvislosti a mezery, které by jinak bylo obtížné objevit.

[![Strojové učení pro začátečníky – Vizualizace dat pomocí Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede vizualizací dat pro tuto lekci.

Vizualizace také mohou pomoci určit, která technika strojového učení je pro daná data nejvhodnější. Bodový graf, který se zdánlivě drží přímky, například naznačuje, že jsou data vhodná pro lineární regresi.

Jednou z knihoven pro vizualizaci dat, která dobře funguje v poznámkových blocích Jupyter, je [Matplotlib](https://matplotlib.org/) (kterou jste viděli už v předchozí lekci).

> Další zkušenosti s vizualizací dat získáte v [těchto návodech](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Cvičení – experimentování s Matplotlib

Zkuste vytvořit několik základních grafů, které zobrazí právě vytvořený datový rámec. Co by ukázal jednoduchý čárový graf?

1. Na začátek souboru, pod import Pandas, naimportujte Matplotlib:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Znovu spusťte celý poznámkový blok, aby se aktualizoval.
1. Na konec poznámkového bloku přidejte buňku, která data zobrazí jako krabicový graf:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Bodový graf zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Ať je užitečný

Aby grafy zobrazovaly užitečné informace, obvykle je třeba data nějak seskupit. Zkusme vytvořit graf, na jehož ose y budou měsíce a který znázorní rozložení dat.

1. Přidejte buňku, která vytvoří seskupený sloupcový graf:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Sloupcový graf zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Cvičení – experimentování se Seaborn

Matplotlib je výkonný nástroj, ale vytvoření propracovaného grafu může vyžadovat hodně kódu. [Seaborn](https://seaborn.pydata.org/) je knihovna postavená _nad_ knihovnou Matplotlib, navržená pro statistickou vizualizaci dat. Pracuje přímo s datovými rámci Pandas, používá atraktivní výchozí styly a umožňuje vytvářet informativní grafy s mnohem menším množstvím kódu. Protože Seaborn vrací objekty Matplotlib, můžete k doladění výsledku stále využívat vše, co už o Matplotlib víte.

> Pokud ještě nemáte Seaborn nainstalovaný, nainstalujte ho pomocí `pip install seaborn`.

1. Naimportujte Seaborn na začátek poznámkového bloku pod ostatní importy. Obvykle se importuje jako `sns`:

    ```python
    import seaborn as sns
    ```

### Bodové grafy znázorňující vztahy

Důležitou součástí zkoumání dat před tvorbou modelu je hledání _vztahů_ mezi proměnnými. Jedním z nejlepších nástrojů k tomu je [bodový graf](https://en.wikipedia.org/wiki/Scatter_plot) : pokud body zdánlivě tvoří přímku, mohou spolu tyto dvě proměnné korelovat, což je dobrým znamením, že by mohl fungovat model lineární regrese.

1. Znovu vytvořte bodový graf závislosti ceny na měsíci z předchozí části, tentokrát pomocí funkce Seaborn [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relační graf), která pracuje přímo se sloupci vašeho datového rámce:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Bodový graf Seaborn zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Na čárový graf můžete přepnout předáním `kind="line"`. Seaborn dokonce vykreslí kolem čáry stínovaný pás znázorňující interval spolehlivosti:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Čárový graf Seaborn zobrazující vztah mezi cenou a měsícem](../../../../translated_images/cs/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Sloupcové grafy pro znázornění rozložení

Dříve jste data seskupili ručně a vytvořili sloupcový graf pomocí Matplotlibu. Funkce [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorický graf) za vás může provést seskupení a agregaci. Ve výchozím nastavení `kind="bar"` zobrazuje průměr každé kategorie spolu s černou čarou označující interval spolehlivosti.

1. Vytvořte sloupcový graf průměrné ceny podle měsíců:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Sloupcový graf Seabornu znázorňující rozložení cen podle měsíců](../../../../translated_images/cs/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Tepelné mapy pro znázornění korelací

Bodové grafy porovnávají vždy dvě proměnné. Pokud máte několik číselných sloupců, [tepelná mapa](https://en.wikipedia.org/wiki/Heat_map) vám umožní zobrazit sílu vztahu mezi _každou_ dvojicí sloupců najednou. Jde o běžný způsob, jak zjistit, které příznaky spolu nejvíce korelují, než vyberete ty, které použijete jako vstup do modelu (a stejný typ grafu se později používá k zobrazení matic záměn při klasifikaci).

1. Vytvořte korelační matici pomocí Pandas a poté ji vykreslete pomocí [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Volba `annot=True` vypíše hodnoty korelace do každé buňky:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Tepelná mapa Seabornu znázorňující korelace mezi číselnými sloupci](../../../../translated_images/cs/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib, nebo Seaborn?

Obě knihovny stojí za to znát:

- **Matplotlib** vám poskytuje podrobnou kontrolu nad každým prvkem grafu a tvoří základ, na kterém staví téměř všechny ostatní knihovny pro tvorbu grafů v Pythonu.
- **Seaborn** nabízí funkce na vyšší úrovni a atraktivní výchozí nastavení pro statistické grafy, pracuje přímo s datovými rámci a často je rychlejší při průzkumné analýze dat.

Běžným postupem je rychle prozkoumat data pomocí Seabornu a poté přejít k Matplotlibu, když potřebujete upravit podrobnosti.

---

## 🚀Výzva

Prozkoumejte různé typy vizualizací, které Matplotlib a Seaborn nabízejí. Které typy se nejlépe hodí pro regresní úlohy?

## [Kvíz po přednášce](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Opakování a samostudium

Podívejte se na různé způsoby vizualizace dat. Sepište dostupné knihovny a poznamenejte si, které se nejlépe hodí pro konkrétní typy úloh, například pro 2D nebo 3D vizualizace. Co zjistíte?

## Zadání

[Zkoumání vizualizace](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->