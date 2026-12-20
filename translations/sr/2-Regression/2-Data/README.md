# Направите регресиони модел користећи Scikit-learn: припремите и визуализујте податке

![Инфографика о визуелизацији података](../../../../translated_images/sr/data-visualization.54e56dded7c1a804.webp)

Инфографику је направио [Дасани Мадипали](https://twitter.com/dasani_decoded)

## [Квиз пре предавања](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Ова лекција је доступна у језику R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Увод

Сада када сте подесили алате који су вам потребни да почнете да правите моделе машинског учења помоћу Scikit-learn-а, спремни сте да постављате питања о својим подацима. Док радите са подацима и примењујете решења машинског учења, веома је важно да разумете како да поставите право питање и на одговарајући начин откријете потенцијал свог скупа података.

У овој лекцији научићете:

- Како да припремите податке за прављење модела.
- Како да користите Matplotlib за визуелизацију података.
- Како да користите Seaborn за изражајнију визуелизацију података.

## Постављање правог питања о подацима

Питање на које желите одговор одредиће које врсте алгоритама машинског учења ћете користити. А квалитет добијеног одговора у великој мери ће зависити од природе ваших података.

Погледајте [податке](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) који су обезбеђени за ову лекцију. Ову .csv датотеку можете да отворите у VS Code-у. Кратак преглед одмах открива празна поља и мешавину текстуалних и нумеричких података. Ту је и необична колона под називом „Package“, у којој се мешају вредности „sacks“, „bins“ и друге. Заправо, подаци су помало неуредни.

[![Машинско учење за почетнике — како анализирати и очистити скуп података](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Кликните на слику изнад да бисте погледали кратак видео о припреми података за ову лекцију.

Заправо, није уобичајено да добијете скуп података који је потпуно спреман за непосредну употребу у прављењу модела машинског учења. У овој лекцији научићете како да припремите сиров скуп података користећи стандардне Python библиотеке. Научићете и разне технике за визуелизацију података.

## Студија случаја: „тржиште бундева“

У овој фасцикли, у основном директоријуму, наћи ћете .csv датотеку `data` под називом [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) која садржи 1757 редова података о тржишту бундева, разврстаних по градовима. Реч је о сировим подацима преузетим из извештаја [о стандардним тржиштима специјалних усева](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) које објављује Министарство пољопривреде Сједињених Држава.

### Припрема података

Ови подаци су у јавном домену. Могу да се преузму са веб-сајта USDA у више засебних датотека, по градовима. Да бисмо избегли превише засебних датотека, објединили смо све градске податке у једну табелу, тако да смо податке већ донекле _припремили_ . Сада погледајмо податке мало пажљивије.

### Подаци о бундевама — почетни закључци

Шта примећујете у овим подацима? Већ сте видели да садрже мешавину текстуалних и нумеричких вредности, празних поља и необичних вредности чије значење треба да утврдите.

Које питање можете да поставите на основу ових података користећи регресиону технику? На пример: „Предвидите цену бундеве која се продаје у датом месецу.“ Ако поново погледате податке, видећете да су потребне неке измене како бисте направили структуру података неопходну за овај задатак.
## Вежба — анализирајте податке о бундевама

Користимо [Pandas](https://pandas.pydata.org/), (назив означава `Python Data Analysis`) веома користан алат за обликовање података, који ће нам помоћи да анализирамо и припремимо ове податке о бундевама.

### Прво проверите да ли недостају датуми

Најпре ћете морати да проверите да ли недостају датуми:

1. Претворите датуме у формат месеца (ово су амерички датуми, па је формат `MM/DD/YYYY`).
2. Издвојте месец у нову колону.

Отворите датотеку _notebook.ipynb_ у програму Visual Studio Code и увезите табелу у нови Pandas оквир података.

1. Употребите функцију `head()` да бисте приказали првих пет редова.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Коју бисте функцију употребили да прикажете последњих пет редова?

1. Проверите да ли у тренутном оквиру података недостају неки подаци:

    ```python
    pumpkins.isnull().sum()
    ```

    Неки подаци недостају, али то можда неће бити важно за задатак који решавамо.

1. Да бисте лакше радили са оквиром података, изаберите само потребне колоне помоћу функције `loc` која из изворног оквира података издваја групу редова (прослеђених као први параметар) и колона (прослеђених као други параметар). Израз `:` у примеру испод означава „све редове“.

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Друго, одредите просечну цену бундеве

Размислите како да одредите просечну цену бундеве у датом месецу. Које колоне бисте изабрали за овај задатак? Напомена: биће вам потребне три колоне.

Решење: израчунајте просек колона `Low Price` и `High Price` да бисте попунили нову колону Price, а колону Date претворите тако да приказује само месец. Срећом, као што је претходна провера показала, не недостају датуми ни цене.

1. Да бисте израчунали просек, додајте следећи код:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Слободно испишите било које податке које желите да проверите помоћу `print(month)`.

2. Сада копирајте претворене податке у нови Pandas оквир података:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Када испишете оквир података, видећете чист и уредан скуп података на основу ког можете да направите нови регресиони модел.

### Али сачекајте! Овде има нечег необичног

Ако погледате колону `Package` колону, видећете да се бундеве продају у различитим мерама. Неке се продају у мерама од „1 1/9 бушела“, неке у мерама од „1/2 бушела“, неке по комаду, неке по фунти, а неке у великим кутијама различитих ширина.

> Изгледа да је веома тешко доследно мерити тежину бундева

Ако пажљивије погледате изворне податке, занимљиво је да сви записи код којих је `Unit of Sale` вредност „EACH“ или „PER BIN“ такође имају тип `Package` по инчу, по сандуку или „по комаду“. Изгледа да је веома тешко доследно мерити тежину бундева, па ћемо филтрирати податке и изабрати само бундеве чија вредност садржи реч „bushel“ у колони `Package` .

1. Додајте филтер на почетак датотеке, испод почетног увоза .csv датотеке:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ако сада испишете податке, видећете да добијате само око 415 редова са подацима о бундевама које се продају на бушел.

### Али сачекајте! Потребно је урадити још једну ствар

Да ли сте приметили да се количина у бушелу разликује од реда до реда? Треба да нормализујете цене тако да приказују цену по бушелу, па примените рачунску операцију да бисте их стандардизовали.

1. Додајте ове редове после блока који креира оквир података new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Према сајту [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), тежина бушела зависи од врсте производа, јер се запремина мери бушелима. „Бушел парадајза, на пример, требало би да тежи 56 фунти... Лиснато поврће заузима више простора, а има мању тежину, па бушел спанаћа тежи само 20 фунти.“ Све је то прилично сложено! Нећемо се бавити претварањем бушела у фунте, већ ћемо цене изражавати по бушелу. Све ово разматрање бушела бундева, међутим, показује колико је важно разумети природу својих података!

Сада можете да анализирате цене по јединици на основу мерења у бушелима. Ако још једном испишете податке, видећете да су стандардизовани.

✅ Да ли сте приметили да су бундеве које се продају на пола бушела веома скупе? Можете ли да схватите зашто? Напомена: мале бундеве су много скупље од великих, вероватно зато што их у бушелу има знатно више, с обзиром на неискоришћени простор који заузима једна велика, шупља бундева за питу.

## Стратегије визуелизације

Део посла научника за податке јесте да прикаже квалитет и природу података са којима ради. У ту сврху често праве занимљиве визуелизације, односно графиконе и дијаграме који приказују различите аспекте података. На тај начин могу визуелно да прикажу везе и празнине које је иначе тешко уочити.

[![Машинско учење за почетнике — како визуелизовати податке помоћу Matplotlib-а](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Кликните на слику изнад да бисте погледали кратак видео о визуелизацији података за ову лекцију.

Визуелизације такође могу да помогну у избору технике машинског учења која највише одговара подацима. На пример, дијаграм расејања чије тачке прате праву линију указује на то да су подаци добар кандидат за линеарну регресију.

Једна библиотека за визуелизацију података која добро функционише у Jupyter бележницама јесте [Matplotlib](https://matplotlib.org/) (коју сте видели и у претходној лекцији).

> Сазнајте више о визуелизацији података кроз [ове туторијале](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Вежба — експериментишите са Matplotlib-ом

Покушајте да направите неколико основних графикона за приказ новог оквира података који сте управо направили. Шта би приказао основни линијски графикон?

1. Увезите Matplotlib на почетак датотеке, испод увоза библиотеке Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Поново покрените целу бележницу да бисте освежили податке.
1. На дну бележнице додајте ћелију за приказ података у облику кутијастог дијаграма:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Дијаграм расејања који приказује однос цене и месеца](../../../../translated_images/sr/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Учините графикон корисним

Да би графикони приказивали корисне податке, обично је потребно да их групишете на неки начин. Покушајмо да направимо графикон на ком оса y приказује месеце, а подаци показују њихову расподелу.

1. Додајте ћелију за прављење груписаног стубичастог дијаграма:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Стубичасти дијаграм који приказује однос цене и месеца](../../../../translated_images/sr/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Вежба — експериментишите са Seaborn-ом

Matplotlib је моћан алат, али за израду углађеног графикона може бити потребно много кода. [Seaborn](https://seaborn.pydata.org/) је библиотека направљена _на основу_ библиотеке Matplotlib, намењена статистичкој визуелизацији података. Ради непосредно са Pandas оквирима података, примењује привлачне подразумеване стилове и омогућава вам да направите информативне графиконе уз много мање кода. Пошто Seaborn враћа Matplotlib објекте, и даље можете да користите све што већ знате о Matplotlib-у да бисте детаљно подесили резултат.

> Ако још нисте инсталирали Seaborn, инсталирајте га помоћу `pip install seaborn`.

1. Увезите Seaborn на почетак бележнице, испод осталих увоза. Уобичајено је да се увози под именом `sns`:

    ```python
    import seaborn as sns
    ```

### Дијаграми расејања за приказ односа

Важан део истраживања података пре прављења модела јесте тражење _односа_ између променљивих. Један од најбољих алата за то је [дијаграм расејања](https://en.wikipedia.org/wiki/Scatter_plot) : ако изгледа да тачке прате праву линију, две променљиве могу бити корелисане, што је добар знак да би линеарни регресиони модел могао да функционише.

1. Поново направите претходни дијаграм односа цене и месеца, овог пута користећи Seaborn-ов [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (дијаграм односа), који непосредно користи колоне вашег оквира података:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn дијаграм расејања који приказује однос цене и месеца](../../../../translated_images/sr/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Можете да пређете на линијски графикон тако што ћете проследити `kind="line"`. Seaborn чак исцртава осенчену траку која приказује интервал поверења око линије:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn линијски графикон који приказује однос цене и месеца](../../../../translated_images/sr/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Stubičasti dijagrami za prikaz raspodela

Ranije ste ručno grupisali podatke da biste napravili stubičasti dijagram pomoću Matplotlib-a. Seaborn-ov [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (kategorijski dijagram) može da obavi grupisanje i agregaciju umesto vas. Podrazumevano `kind="bar"` prikazuje srednju vrednost svake kategorije zajedno sa crnom linijom koja označava interval poverenja.

1. Napravite stubičasti dijagram prosečne cene po mesecima:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Stubičasti dijagram u Seaborn-u koji prikazuje raspodelu cena po mesecima](../../../../translated_images/sr/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Toplotne mape za prikaz korelacija

Dijagrami rasipanja porede dve promenljive odjednom. Kada imate nekoliko numeričkih kolona, [toplotna mapa](https://en.wikipedia.org/wiki/Heat_map) omogućava vam da istovremeno vidite jačinu odnosa između _svakog_ para kolona. Ovo je uobičajen način da uočite koje su karakteristike najviše korelisane pre nego što odlučite koje ćete proslediti modelu (a ista vrsta dijagrama se kasnije koristi za prikaz matrica konfuzije u klasifikaciji).

1. Napravite matricu korelacija pomoću Pandas-a, a zatim je prikažite pomoću Seaborn-ovog [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). `annot=True` opcija ispisuje vrednosti korelacije u svakoj ćeliji:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Toplotna mapa u Seaborn-u koja prikazuje korelacije između numeričkih kolona](../../../../translated_images/sr/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib ili Seaborn?

Vredi poznavati obe biblioteke:

- **Matplotlib** omogućava vam preciznu kontrolu nad svakim elementom dijagrama i predstavlja osnovu na kojoj je izgrađena gotovo svaka druga biblioteka za crtanje grafikona u Python-u.
- **Seaborn** nudi funkcije višeg nivoa i privlačne podrazumevane postavke za statističke grafikone, radi direktno sa okvirima podataka i često ubrzava istraživačku analizu podataka.

Uobičajen postupak je da koristite Seaborn za brzo istraživanje podataka, a zatim pređete na Matplotlib kada želite da prilagodite detalje.

---

## 🚀Izazov

Istražite različite vrste vizualizacija koje nude Matplotlib i Seaborn. Koje vrste su najpogodnije za regresione probleme?

## [Kviz nakon predavanja](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Ponavljanje i samostalno učenje

Pogledajte mnoge načine vizualizacije podataka. Napravite spisak dostupnih biblioteka i zabeležite koje su najbolje za određene vrste zadataka, na primer za 2D naspram 3D vizualizacija. Šta ste otkrili?

## Zadatak

[Istraživanje vizualizacije](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Изјава о одрицању одговорности**:
Овај документ је преведен коришћењем услуге за аутоматски превод [Co-op Translator](https://github.com/Azure/co-op-translator). Иако тежимо тачности, имајте у виду да аутоматски преводи могу садржати грешке или нетачности. Оригинални документ на његовом изворном језику треба сматрати ауторитативним извором. За критичне информације препоручује се професионални људски превод. Нисмо одговорни за било каква неспоразума или погрешна тумачења која произилазе из коришћења овог превода.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->