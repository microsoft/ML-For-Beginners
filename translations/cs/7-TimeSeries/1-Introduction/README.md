# Úvod do prognózování časových řad

![Shrnutí časových řad ve sketchnotu](../../../../translated_images/cs/ml-timeseries.fb98d25f1013fc0c.webp)

> Sketchnot vytvořila [Tomomi Imura](https://www.twitter.com/girlie_mac)

V této lekci a následující lekci se dozvíte něco o prognózování časových řad, zajímavé a užitečné oblasti, která patří do výbavy odborníka na strojové učení, ale není tak známá jako jiná témata. Prognózování časových řad je něco jako „křišťálová koule“: na základě minulého vývoje proměnné, například ceny, můžete předpovídat její budoucí hodnotu.

[![Úvod do prognózování časových řad](https://img.youtube.com/vi/cBojo1hsHiI/0.jpg)](https://youtu.be/cBojo1hsHiI "Introduction to time series forecasting")

> 🎥 Kliknutím na obrázek výše si přehrajete video o prognózování časových řad

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/41)

Jde o užitečný a zajímavý obor se skutečným přínosem pro podnikání, protože se přímo uplatňuje při řešení problémů s cenami, zásobami a dodavatelským řetězcem. Ačkoli se techniky hlubokého učení začaly používat k získávání lepších poznatků a přesnějším předpovědím budoucího vývoje, prognózování časových řad stále z velké části vychází z klasických technik strojového učení.

> Užitečné studijní osnovy Pensylvánské státní univerzity zaměřené na časové řady najdete [zde](https://online.stat.psu.edu/stat510/lesson/1)

## Úvod

Představte si, že spravujete soubor chytrých parkovacích automatů, které poskytují údaje o tom, jak často a jak dlouho se v průběhu času používají.

> Co kdybyste na základě dosavadního fungování automatu mohli podle zákonů nabídky a poptávky předpovědět jeho budoucí hodnotu?

Přesně předpovědět, kdy jednat, abyste dosáhli svého cíle, je výzva, kterou lze řešit prognózováním časových řad. Lidé by nebyli nadšení, kdyby jim v rušných chvílích, kdy hledají parkovací místo, účtovali více, ale byl by to jistý způsob, jak získat prostředky na úklid ulic!

Prozkoumejme některé typy algoritmů pro časové řady a začněme pracovat v poznámkovém bloku, kde vyčistíme a připravíme data. Data, která budete analyzovat, pocházejí ze soutěže v prognózování GEFCom2014. Obsahují hodinové hodnoty spotřeby elektřiny a teploty za tři roky, od roku 2012 do roku 2014. Na základě historických vzorců spotřeby elektřiny a teploty můžete předpovídat budoucí hodnoty spotřeby elektřiny.

V tomto příkladu se naučíte předpovídat hodnotu pro jeden časový krok dopředu pouze na základě historických údajů o zatížení. Než ale začnete, je užitečné pochopit, co se děje na pozadí.

## Několik definic

Když narazíte na pojem „časová řada“, je třeba porozumět jeho použití v několika různých souvislostech.

🎓 **Časová řada**

V matematice je „časová řada posloupnost datových bodů indexovaných ((nebo seřazených či znázorněných graficky)) v časovém pořadí. Časová řada je nejčastěji posloupností zaznamenanou v po sobě následujících, stejně vzdálených časových okamžicích.“ Příkladem časové řady je denní závěrečná hodnota indexu [Dow Jones Industrial Average](https://wikipedia.org/wiki/Time_series). Grafy časových řad a statistické modelování se často používají při zpracování signálů, předpovídání počasí, predikci zemětřesení a v dalších oborech, kde dochází k událostem a lze v průběhu času zaznamenávat datové body.

🎓 **Analýza časových řad**

Analýza časových řad je analýza výše zmíněných dat časových řad. Data časových řad mohou mít různé podoby, například „přerušené časové řady“, které sledují vzorce vývoje časové řady před událostí, jež ji přerušila, i po ní. Typ analýzy potřebný pro danou časovou řadu závisí na povaze dat. Samotná data časových řad mohou mít podobu posloupností čísel nebo znaků.

Analýza může využívat různé metody, včetně metod ve frekvenční i časové oblasti, lineárních i nelineárních a dalších. [Zjistěte více](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) o mnoha způsobech analýzy tohoto typu dat.

🎓 **Prognózování časových řad**

Prognózování časových řad spočívá v použití modelu k předpovídání budoucích hodnot na základě vzorců, které se projevovaly v dříve shromážděných datech. K analýze dat časových řad lze použít regresní modely, v nichž jsou časové indexy proměnnými x v grafu, ale pro analýzu těchto dat se nejlépe hodí speciální typy modelů.

Data časových řad tvoří uspořádaný seznam pozorování, na rozdíl od dat, která lze analyzovat lineární regresí. Nejběžnějším modelem je ARIMA, což je zkratka pro „autoregresní integrovaný klouzavý průměr“.

[Modely ARIMA](https://online.stat.psu.edu/stat510/lesson/1/1.1) „vyjadřují vztah mezi současnou hodnotou řady, jejími minulými hodnotami a minulými chybami předpovědi.“ Nejvhodnější jsou pro analýzu dat v časové oblasti, kde jsou data uspořádána podle času.

> Existuje několik typů modelů ARIMA, o kterých se můžete dozvědět [zde](https://people.duke.edu/~rnau/411arim.htm) a se kterými se seznámíte v následující lekci.

V následující lekci vytvoříte model ARIMA pomocí [jednorozměrné časové řady](https://itl.nist.gov/div898/handbook/pmc/section4/pmc44.htm), která se zaměřuje na jednu proměnnou, jejíž hodnota se v průběhu času mění. Příkladem tohoto typu dat je [tato datová sada](https://itl.nist.gov/div898/handbook/pmc/section4/pmc4411.htm) zaznamenávající měsíční koncentraci CO2 na observatoři Mauna Loa:

|  CO2   | RokMěsíc | Rok  | Měsíc |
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

## Vlastnosti časových řad, které je třeba zohlednit

Při pohledu na data časových řad si můžete všimnout, že mají [určité vlastnosti](https://online.stat.psu.edu/stat510/lesson/1/1.1) které je třeba vzít v úvahu a jejichž vliv je třeba zmírnit, abyste lépe porozuměli vzorcům v datech. Pokud data časové řady chápete jako možný „signál“, který chcete analyzovat, lze tyto vlastnosti považovat za „šum“. Často bude nutné tento „šum“ omezit tím, že některé z těchto vlastností vykompenzujete pomocí statistických technik.

Tady je několik pojmů, které byste měli znát, abyste mohli pracovat s časovými řadami:

🎓 **Trendy**

Trendy jsou definovány jako měřitelné nárůsty a poklesy v průběhu času. [Přečtěte si více](https://machinelearningmastery.com/time-series-trends-in-python). V souvislosti s časovými řadami jde o to, jak trendy využívat a případně z časové řady odstranit.

🎓 **[Sezónnost](https://machinelearningmastery.com/time-series-seasonality-with-python/)**

Sezónnost je definována jako pravidelné kolísání, například nákupní špičky během svátků, které mohou ovlivnit prodej. [Podívejte se](https://itl.nist.gov/div898/handbook/pmc/section4/pmc443.htm) na to, jak různé typy grafů znázorňují sezónnost v datech.

🎓 **Odlehlé hodnoty**

Odlehlé hodnoty se výrazně odchylují od běžného rozptylu dat.

🎓 **Dlouhodobý cyklus**

Nezávisle na sezónnosti mohou data vykazovat dlouhodobý cyklus, například hospodářský pokles trvající déle než rok.

🎓 **Konstantní rozptyl**

Některá data vykazují v průběhu času konstantní kolísání, například spotřeba energie během dne a noci.

🎓 **Náhlé změny**

V datech se mohou objevit náhlé změny, které je třeba dále analyzovat. Například náhlé uzavření podniků v důsledku COVID způsobilo změny v datech.

✅ Tady je [ukázkový graf časové řady](https://www.kaggle.com/kashnitsky/topic-9-part-1-time-series-analysis-in-python) znázorňující denní útratu herní měny za několik let. Dokážete v těchto datech rozpoznat některou z výše uvedených vlastností?

![Útrata herní měny](../../../../translated_images/cs/currency.e7429812bfc8c608.webp)

## Cvičení – začínáme s údaji o spotřebě energie

Začněme vytvářet model časové řady, který na základě minulé spotřeby předpoví budoucí spotřebu energie.

> Data v tomto příkladu pocházejí ze soutěže v prognózování GEFCom2014. Obsahují hodinové hodnoty spotřeby elektřiny a teploty za tři roky, od roku 2012 do roku 2014.
>
> Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli a Rob J. Hyndman, „Probabilistické předpovídání energie: soutěž Global Energy Forecasting Competition 2014 a její budoucnost“, International Journal of Forecasting, roč. 32, č. 3, s. 896–913, červenec–září 2016.

1. Ve `working` složce této lekce otevřete _notebook.ipynb_ . Začněte přidáním knihoven, které vám pomohou načíst a vizualizovat data

    ```python
    import os
    import matplotlib.pyplot as plt
    from common.utils import load_data
    %matplotlib inline
    ```

    Poznámka: používáte soubory z přiložené `common` složky, která nastaví vaše prostředí a zajistí stažení dat.

2. Dále prozkoumejte data jako datový rámec pomocí volání `load_data()` a `head()`:

    ```python
    data_dir = './data'
    energy = load_data(data_dir)[['load']]
    energy.head()
    ```

    Jak vidíte, jsou zde dva sloupce představující datum a zatížení:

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

    ![graf energie](../../../../translated_images/cs/energy-plot.5fdac3f397a910bc.webp)

4. Nyní vykreslete první týden v červenci 2014 tak, že jej předáte jako vstup do `energy` ve `[from date]: [to date]` vzorci:

    ```python
    energy['2014-07-01':'2014-07-07'].plot(y='load', subplots=True, figsize=(15, 8), fontsize=12)
    plt.xlabel('timestamp', fontsize=12)
    plt.ylabel('load', fontsize=12)
    plt.show()
    ```

    ![červenec](../../../../translated_images/cs/july-2014.9e1f7c318ec6d5b3.webp)

    A beautiful plot! Take a look at these plots and see if you can determine any of the characteristics listed above. What can we surmise by visualizing the data?

V následující lekci vytvoříte model ARIMA a pomocí něj sestavíte prognózy.

---

## 🚀 Výzva

Sepište všechna odvětví a oblasti výzkumu, která vás napadnou a která by mohla těžit z prognózování časových řad. Dokážete vymyslet využití těchto technik v umění? V ekonometrice? Ekologii? Maloobchodě? Průmyslu? Financích? Kde jinde?

## [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/42)

## Opakování a samostudium

Ačkoli se jim zde nebudeme věnovat, k vylepšení klasických metod prognózování časových řad se někdy používají neuronové sítě. Přečtěte si o nich více [v tomto článku](https://medium.com/microsoftazure/neural-networks-for-forecasting-financial-and-economic-time-series-6aca370ff412)

## Zadání

[Vizualizujte další časové řady](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->