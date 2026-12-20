# Úvod do prognózování časových řad

![Shrnutí časových řad ve sketchnote](../../../../translated_images/cs/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnote od [Tomomi Imury](https://www.twitter.com/girlie_mac)

V této lekci a v následující se dozvíte něco o prognózování časových řad, zajímavé a užitečné oblasti, která patří do výbavy odborníka na strojové učení, ale není tak známá jako jiná témata. Prognózování časových řad je něco jako „křišťálová koule“: na základě minulého vývoje proměnné, například ceny, můžete předpovědět její potenciální budoucí hodnotu.

[![Úvod do prognózování časových řad](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknutím na obrázek výše spustíte video o prognózování časových řad

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Jde o užitečnou a zajímavou oblast, která má skutečný přínos pro podnikání díky přímému využití při řešení problémů s cenotvorbou, zásobami a dodavatelským řetězcem. Ačkoli se techniky hlubokého učení začaly používat k získávání dalších poznatků a přesnějšímu předpovídání budoucího vývoje, prognózování časových řad stále do značné míry vychází z klasických technik strojového učení.

> Užitečné studijní materiály Penn State o časových řadách najdete [zde](https://online.stat.psu.edu/stat510/Lesson01)

## Úvod

Představte si, že spravujete soustavu chytrých parkovacích automatů, které poskytují údaje o tom, jak často a jak dlouho se používají.

> Co kdybyste na základě minulého vývoje automatu dokázali podle zákonů nabídky a poptávky předpovědět jeho budoucí hodnotu?

Přesně předpovědět, kdy zasáhnout, abyste dosáhli svého cíle, je výzva, kterou lze řešit pomocí prognózování časových řad. Lidé by nebyli nadšení, kdyby museli platit více v době špičky, když hledají parkovací místo, ale byl by to spolehlivý způsob, jak získat prostředky na čištění ulic!

Podívejme se na některé typy algoritmů pro časové řady a začněme pracovat v notebooku, kde data vyčistíme a připravíme. Data, která budete analyzovat, pocházejí ze soutěže GEFCom2014 v oblasti prognózování. Obsahují hodinové hodnoty spotřeby elektřiny a teploty za tři roky, od roku 2012 do roku 2014. Na základě historických vzorců spotřeby elektřiny a teploty můžete předpovídat budoucí hodnoty spotřeby elektřiny.

V této lekci vykreslíte historickou spotřebu, nikoli předpověď. Pro jednoduchou předpověď na jednu hodinu dopředu byste jako předpověď spotřeby v příští hodině mohli použít spotřebu v této hodině. Tím získáte **výchozí hodnotu**: jednoduchou předpověď, se kterou lze model porovnat.

## Některé definice

Při setkání s pojmem „časová řada“ je třeba rozumět jeho použití v několika různých souvislostech.

🎓 **Časová řada**

V matematice je „časová řada posloupnost datových bodů uspořádaných podle času (nebo uvedených či zobrazených v grafu) . Časová řada je nejčastěji posloupnost po sobě jdoucích údajů zaznamenaných v pravidelných časových intervalech.“ Příkladem časové řady je denní závěrečná hodnota indexu [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Grafy časových řad a statistické modelování se často používají při zpracování signálů, předpovědi počasí, předpovídání zemětřesení a v dalších oborech, kde dochází k událostem a datové body lze zaznamenávat v čase.

🎓 **Analýza časových řad**

Analýza časových řad je analýza výše zmíněných dat časových řad. Data časových řad mohou mít různé podoby, například „přerušené časové řady“, které zachycují vývoj vzorců časové řady před přerušující událostí a po ní. Typ analýzy potřebný pro časovou řadu závisí na povaze dat. Samotná data časových řad mohou mít podobu posloupností čísel nebo znaků.

Prováděná analýza využívá různé metody, například metody ve frekvenční a časové oblasti, lineární i nelineární metody a další. [Zjistěte více](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o mnoha způsobech analýzy tohoto typu dat.

🎓 **Prognózování časových řad**

Prognózování časových řad spočívá v použití modelu k předpovídání budoucích hodnot na základě vzorců, které vykazovala data shromážděná v minulosti. K průzkumu dat časových řad lze sice použít regresní modely s časovými indexy jako proměnnými x v grafu, tato data se však nejlépe analyzují pomocí speciálních typů modelů.

Data časových řad tvoří uspořádaný seznam pozorování, na rozdíl od dat, která lze analyzovat lineární regresí. Nejběžnějším modelem je ARIMA, což je zkratka pro „autoregresní integrovaný klouzavý průměr“.

[Modely ARIMA](https://online.stat.psu.edu/stat510/Lesson01) „vyjadřují současnou hodnotu řady pomocí jejích minulých hodnot a minulých chyb předpovědí.“ Nejvhodnější jsou pro analýzu dat v časové oblasti, kde jsou data uspořádána v čase.

> Existuje několik typů modelů ARIMA, o kterých se můžete dozvědět [zde](https://people.duke.edu/~rnau/411arim.htm) a kterým se budete věnovat v příští lekci.

V příští lekci sestavíte model ARIMA pomocí [univariační časové řady](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), která sleduje jednu proměnnou, jejíž hodnota se v čase mění. Příkladem tohoto typu dat je [tato datová sada](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) , která zaznamenává měsíční koncentraci CO₂ na observatoři Mauna Loa:

|  CO₂   | RokMěsíc | Rok  | Měsíc |
| :----: | :-------: | :---: | :---: |
| 330.62 |  1975.04  | 1975  |   1   |
| 331.40 |  1975.13  | 1975  |   2   |
| 331.87 |  1975.21  | 1975  |   3   |
| 333.18 |  1975.29  | 1975  |   4   |
| 333.92 |  1975.38  | 1975  |   5   |
| 333.43 |  1975.46  | 1975  |   6   |
| 331.85 |  1975.54  | 1975  |   7   |
| 330.01 |  1975.63  | 1975  |   8   |
| 328.51 |  1975.71  | 1975  |   9   |
| 328.41 |  1975.79  | 1975  |  10   |
| 329.25 |  1975.88  | 1975  |  11   |
| 330.97 |  1975.96  | 1975  |  12   |

✅ Určete proměnnou, která se v této datové sadě mění v čase

## Vlastnosti časových řad, které je třeba zvážit

Při pohledu na data časových řad si můžete všimnout, že mají [určité vlastnosti](https://online.stat.psu.edu/stat510/Lesson01) které je třeba zohlednit a jejich vliv zmírnit, abyste lépe porozuměli vzorcům v datech. Pokud data časových řad chápete jako potenciální „signál“, který chcete analyzovat, lze tyto vlastnosti považovat za „šum“. Často je třeba tento „šum“ omezit tím, že některé z těchto vlastností vykompenzujete pomocí statistických metod.

Zde jsou některé pojmy, které byste měli znát, abyste mohli pracovat s časovými řadami:

🎓 **Trendy**

Trendy jsou měřitelné změny, tedy nárůsty a poklesy v čase. [Přečtěte si více](https://machinelearningmastery.com/time-series-trends-in-python). V souvislosti s časovými řadami jde o to, jak trendy používat a v případě potřeby je z časové řady odstranit.

🎓 **[Sezónnost](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezónnost jsou pravidelné výkyvy, například zvýšený nákupní ruch o svátcích, který může ovlivnit prodej. [Podívejte se](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) na to, jak různé typy grafů znázorňují sezónnost v datech.

🎓 **Odlehlé hodnoty**

Odlehlé hodnoty se výrazně odchylují od běžného rozptylu dat.

🎓 **Dlouhodobý cyklus**

Nezávisle na sezónnosti mohou data vykazovat dlouhodobý cyklus, například hospodářský pokles trvající déle než rok.

🎓 **Konstantní rozptyl**

Některá data v čase vykazují stálé kolísání, například spotřeba energie ve dne a v noci.

🎓 **Náhlé změny**

V datech se může objevit náhlá změna, která vyžaduje další analýzu. Například náhlé uzavření podniků kvůli covidu způsobilo změny v datech.

✅ Zde je [ukázkový graf časové řady](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) znázorňující denní útratu herní měny v průběhu několika let. Dokážete v těchto datech určit některou z výše uvedených vlastností?

![Útrata herní měny](../../../../translated_images/cs/currency.e7429812bfc8c608.webp)

## Cvičení – začínáme s daty o spotřebě elektřiny

Podívejme se na vzorce v historické spotřebě elektřiny, které by nám mohly pomoci předpovědět budoucí spotřebu.

> Data v tomto příkladu pocházejí ze soutěže GEFCom2014 v oblasti prognózování. Obsahují hodinové hodnoty spotřeby elektřiny a teploty za tři roky, od roku 2012 do roku 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli a Rob J. Hyndman, „Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond“, International Journal of Forecasting, roč. 32, č. 3, s. 896–913, červenec–září 2016.

1. Ve `working` složce této lekce otevřete _notebook.ipynb_ soubor. Začněte přidáním knihoven, které vám pomohou načíst a vizualizovat data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Poznámka: používáte soubory z přiložené `common` složky, které nastaví vaše prostředí a zajistí stažení dat.

2. Dále si prohlédněte data jako dataframe pomocí volání `load_data()` a `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Vidíte, že jsou zde dva sloupce představující datum a spotřebu:

    |                     |  load  |
    | :-----------------: | :----: |
    | 2012-01-01 00:00:00 | 2698.0 |
    | 2012-01-01 01:00:00 | 2558.0 |
    | 2012-01-01 02:00:00 | 2444.0 |
    | 2012-01-01 03:00:00 | 2402.0 |
    | 2012-01-01 04:00:00 | 2403.0 |

3. Nyní data vykreslete voláním `plot()`:

    ```python
    energy.plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![graf spotřeby energie](../../../../translated_images/cs/energy-plot.5fdac3f397a910bc.webp)

4. Nyní vykreslete první týden července 2014 tak, že jej předáte jako vstup do `energy` ve `[from date]: [to date]` vzorci:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![červenec](../../../../translated_images/cs/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

V příští lekci vytvoříte model ARIMA pro tvorbu předpovědí.

---

## 🚀 Výzva

Sepište všechna odvětví a oblasti výzkumu, která vás napadnou a kterým by prognózování časových řad mohlo prospět. Napadá vás využití těchto technik v umění? V ekonometrice? Ekologii? Maloobchodu? Průmyslu? Financích? Kde jinde?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Opakování a samostudium

Ačkoli se jim zde nebudeme věnovat, neuronové sítě se někdy používají ke zdokonalení klasických metod prognózování časových řad. Přečtěte si o nich více [v tomto článku](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadání

[Vizualizujte další časové řady](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->