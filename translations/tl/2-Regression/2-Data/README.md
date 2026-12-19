# Bumuo ng regression model gamit ang Scikit-learn: ihanda at biswalisa ang data

![Infograpiko ng biswalisasyon ng data](../../../../translated_images/tl/data-visualization.54e56dded7c1a804.webp)

Infograpiko ni [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Pagsusulit bago ang aralin](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Available ang araling ito sa R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Panimula

Ngayong handa na ang mga tool na kailangan mo para simulan ang pagbuo ng mga machine learning model gamit ang Scikit-learn, maaari ka nang magsimulang magtanong tungkol sa iyong data. Habang gumagamit ka ng data at naglalapat ng mga solusyon sa ML, napakahalagang malaman kung paano magtanong ng tamang tanong upang lubos na mapakinabangan ang potensyal ng iyong dataset.

Sa araling ito, matututuhan mo ang:

- Paano ihanda ang iyong data para sa pagbuo ng modelo.
- Paano gamitin ang Matplotlib para sa biswalisasyon ng data.
- Paano gamitin ang Seaborn para sa mas makahulugang biswalisasyon ng data.

## Pagtatanong ng tamang tanong tungkol sa iyong data

Ang tanong na kailangan mong masagot ang magtatakda kung anong uri ng mga ML algorithm ang gagamitin mo. At ang kalidad ng sagot na makukuha mo ay lubos na nakadepende sa katangian ng iyong data.

Tingnan ang [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) na ibinigay para sa araling ito. Maaari mong buksan ang .csv file na ito sa VS Code. Makikita agad sa mabilisang pagsilip na may mga blangkong bahagi at halo-halong string at numerong data. Mayroon ding kakaibang column na tinatawag na 'Package' kung saan halo-halo ang data na 'sacks', 'bins' at iba pang value. Sa katunayan, medyo magulo ang data.

[![ML para sa mga nagsisimula - Paano Suriin at Linisin ang Dataset](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 I-click ang larawan sa itaas para sa maikling video na nagpapakita ng paghahanda ng data para sa araling ito.

Sa katunayan, hindi pangkaraniwan na mabigyan ka ng dataset na ganap nang handa para agad gamitin sa pagbuo ng ML model. Sa araling ito, matututuhan mo kung paano maghanda ng raw dataset gamit ang mga karaniwang Python library. Matututuhan mo rin ang iba't ibang pamamaraan sa pagbibiswalisa ng data.

## Pag-aaral ng kaso: 'ang pamilihan ng kalabasa'

Sa folder na ito, makikita mo sa root `data` na folder ang file na [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) na naglalaman ng 1757 linya ng data tungkol sa pamilihan ng kalabasa, na pinangkat ayon sa lungsod. Ito ay raw data na hinango mula sa [Mga Ulat ng Pamantayan sa mga Terminal Market ng Espesyal na Pananim](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) na ipinamahagi ng Kagawaran ng Agrikultura ng Estados Unidos.

### Paghahanda ng data

Nasa pampublikong domain ang data na ito. Maaari itong i-download mula sa website ng USDA sa maraming magkakahiwalay na file ayon sa lungsod. Para maiwasan ang napakaraming magkakahiwalay na file, pinagsama-sama namin ang data mula sa lahat ng lungsod sa iisang spreadsheet, kaya na _naihanda na_ namin nang kaunti ang data. Ngayon, suriin natin ito nang mas mabuti.

### Ang data ng kalabasa - mga paunang konklusyon

Ano ang napapansin mo sa data na ito? Nakita mo na na may halo-halong string, numero, blangkong bahagi at kakaibang value na kailangan mong unawain.

Anong tanong ang maaari mong itanong tungkol sa data na ito gamit ang Regression technique? Paano naman ang "Hulaan ang presyo ng kalabasang ibinebenta sa isang takdang buwan"? Kung titingnan muli ang data, may ilang pagbabagong kailangan mong gawin upang malikha ang istruktura ng data na kailangan para sa gawaing ito.
## Ehersisyo - suriin ang data ng kalabasa

Gamitin natin ang [Pandas](https://pandas.pydata.org/), (na ang pangalan ay nangangahulugang `Python Data Analysis`) isang napakakapaki-pakinabang na tool para hubugin, suriin at ihanda ang data ng kalabasang ito.

### Una, tingnan kung may nawawalang petsa

Kailangan mo munang gumawa ng mga hakbang para tingnan kung may nawawalang petsa:

1. I-convert ang mga petsa sa format ng buwan (Mga petsa ito sa US, kaya ganito ang format `MM/DD/YYYY`).
2. I-extract ang buwan papunta sa bagong column.

Buksan ang file na _notebook.ipynb_ sa Visual Studio Code at i-import ang spreadsheet sa isang bagong Pandas dataframe.

1. Gamitin ang `head()` function para tingnan ang unang limang row.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Anong function ang gagamitin mo para tingnan ang huling limang row?

1. Tingnan kung may nawawalang data sa kasalukuyang dataframe:

    ```python
    pumpkins.isnull().sum()
    ```

    May nawawalang data, pero maaaring hindi ito mahalaga para sa gawaing ito.

1. Para mas madaling gamitin ang iyong dataframe, piliin lang ang mga column na kailangan mo gamit ang `loc` function na kumukuha mula sa orihinal na dataframe ng isang pangkat ng mga row (na ipinasa bilang unang parameter) at mga column (na ipinasa bilang ikalawang parameter). Ang expression na `:` sa halimbawa sa ibaba ay nangangahulugang "lahat ng row".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Ikalawa, tukuyin ang average na presyo ng kalabasa

Pag-isipan kung paano tutukuyin ang average na presyo ng kalabasa sa isang takdang buwan. Aling mga column ang pipiliin mo para sa gawaing ito? Pahiwatig: kakailanganin mo ng 3 column.

Solusyon: kunin ang average ng mga column na `Low Price` at `High Price` para punan ang bagong Price column, at i-convert ang Date column para buwan na lang ang ipakita. Mabuti na lang at ayon sa pagsusuring ginawa sa itaas, walang nawawalang data sa mga petsa o presyo.

1. Para kalkulahin ang average, idagdag ang sumusunod na code:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Malaya kang mag-print ng anumang data na gusto mong suriin gamit ang `print(month)`.

2. Ngayon, kopyahin ang na-convert mong data papunta sa bagong Pandas dataframe:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Kapag na-print mo ang dataframe, makikita mo ang malinis at maayos na dataset na magagamit mo sa pagbuo ng bago mong regression model.

### Sandali! May kakaiba rito

Kung titingnan mo ang `Package` column, mapapansing ibinebenta ang mga kalabasa sa maraming magkakaibang sukat. Ang ilan ay ibinebenta sa sukat na '1 1/9 bushel', ang ilan naman ay '1/2 bushel'; ang ilan ay bawat kalabasa, ang ilan ay bawat libra, at ang ilan ay nasa malalaking kahong iba-iba ang lapad.

> Mukhang napakahirap timbangin nang pare-pareho ang mga kalabasa

Sa masusing pagsusuri sa orihinal na data, kapansin-pansing ang anumang may `Unit of Sale` na katumbas ng 'EACH' o 'PER BIN' ay mayroon ding `Package` uri na per inch, per bin, o 'each'. Mukhang napakahirap timbangin nang pare-pareho ang mga kalabasa, kaya salain natin ang mga ito sa pamamagitan ng pagpili lang sa mga kalabasang may string na 'bushel' sa kanilang `Package` column.

1. Magdagdag ng filter sa itaas ng file, sa ilalim ng paunang .csv import:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Kung ipi-print mo na ngayon ang data, makikita mong humigit-kumulang 415 row na lang ang nakukuha mo, na naglalaman ng mga kalabasang ibinebenta kada bushel.

### Sandali! May isa pang kailangang gawin

Napansin mo ba na nag-iiba ang dami ng bushel sa bawat row? Kailangan mong i-normalize ang pagpepresyo upang maipakita ang presyo kada bushel, kaya gumawa ng ilang kalkulasyon para maging pamantayan ito.

1. Idagdag ang mga linyang ito pagkatapos ng block na lumilikha sa new_pumpkins dataframe:

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Ayon sa [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), nakadepende sa uri ng ani ang bigat ng isang bushel dahil sukat ito ng dami. "Halimbawa, dapat tumimbang ng 56 libra ang isang bushel ng kamatis... Mas maraming espasyo ang kinakain ng mga dahon at gulay na madahon ngunit mas magaan ang mga ito, kaya 20 libra lang ang bigat ng isang bushel ng spinach." Medyo komplikado ang lahat! Huwag na nating gawing libra ang bushel; sa halip, presyuhan natin ito kada bushel. Gayunman, ipinapakita ng lahat ng pag-aaral na ito tungkol sa mga bushel ng kalabasa kung gaano kahalaga ang pag-unawa sa katangian ng iyong data!

Ngayon, maaari mo nang suriin ang presyo kada yunit batay sa sukat nitong bushel. Kung i-print mo ulit ang data, makikita mong na-standardize na ito.

✅ Napansin mo ba na napakamahal ng mga kalabasang ibinebenta kada kalahating bushel? Kaya mo bang alamin kung bakit? Pahiwatig: mas mahal ang maliliit na kalabasa kaysa sa malalaki, marahil dahil mas marami ang maliliit sa bawat bushel, dahil sa espasyong hindi nagagamit kapag may isang malaking hungkag na kalabasang pang-pie.

## Mga Estratehiya sa Biswalisasyon

Bahagi ng tungkulin ng data scientist ang ipakita ang kalidad at katangian ng data na ginagamit nila. Para magawa ito, madalas silang gumagawa ng mga kawili-wiling biswalisasyon, plot, graph at chart na nagpapakita ng iba't ibang aspeto ng data. Sa ganitong paraan, naipapakita nila nang biswal ang mga ugnayan at puwang na mahirap matuklasan sa ibang paraan.

[![ML para sa mga nagsisimula - Paano Ibiswalisa ang Data gamit ang Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 I-click ang larawan sa itaas para sa maikling video na nagpapakita ng pagbibiswalisa ng data para sa araling ito.

Makakatulong din ang mga biswalisasyon sa pagtukoy ng pinakaangkop na machine learning technique para sa data. Halimbawa, ipinahihiwatig ng scatterplot na tila sumusunod sa isang linya na angkop ang data para sa linear regression.

Isang library para sa biswalisasyon ng data na mahusay gamitin sa Jupyter notebook ay ang [Matplotlib](https://matplotlib.org/) (na nakita mo rin sa nakaraang aralin).

> Mas pag-igihin ang iyong karanasan sa pagbibiswalisa ng data gamit ang [mga tutorial na ito](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Ehersisyo - mag-eksperimento sa Matplotlib

Subukang gumawa ng ilang payak na plot para ipakita ang bagong dataframe na ginawa mo. Ano ang ipapakita ng isang payak na line plot?

1. I-import ang Matplotlib sa itaas ng file, sa ilalim ng Pandas import:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Patakbuhin muli ang buong notebook para i-refresh ito.
1. Sa ibaba ng notebook, magdagdag ng cell para i-plot ang data bilang box:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Scatterplot na nagpapakita ng ugnayan ng presyo at buwan](../../../../translated_images/tl/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Gawin itong kapaki-pakinabang

Para makapagpakita ng kapaki-pakinabang na data ang mga chart, karaniwang kailangan mong pangkatin ang data sa kung anong paraan. Subukan nating gumawa ng plot kung saan ipinapakita ng y axis ang mga buwan at ipinapakita ng data ang distribusyon nito.

1. Magdagdag ng cell para gumawa ng grouped bar chart:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Bar chart na nagpapakita ng ugnayan ng presyo at buwan](../../../../translated_images/tl/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Ehersisyo - mag-eksperimento sa Seaborn

Makapangyarihan ang Matplotlib, pero maaaring mangailangan ng maraming code para makagawa ng pulidong chart. [Ang Seaborn](https://seaborn.pydata.org/) ay isang library na binuo _sa ibabaw ng_ Matplotlib para sa biswalisasyon ng estadistikal na data. Direkta itong gumagana sa mga Pandas dataframe, naglalapat ng kaakit-akit na mga default na estilo, at nagbibigay-daan sa iyong gumawa ng mga impormatibong plot gamit ang mas kaunting code. Dahil nagbabalik ang Seaborn ng mga Matplotlib object, maaari mo pa ring gamitin ang lahat ng alam mo na tungkol sa Matplotlib para mas mapahusay ang resulta.

> Kung hindi mo pa nai-install ang Seaborn, i-install ito gamit ang `pip install seaborn`.

1. I-import ang Seaborn sa itaas ng notebook, kasunod ng iba pang import. Karaniwan itong ini-import bilang `sns`:

    ```python
    import seaborn as sns
    ```

### Mga scatter plot para ipakita ang mga ugnayan

Mahalagang bahagi ng paggalugad sa data bago bumuo ng modelo ang paghahanap ng _mga ugnayan_ sa pagitan ng mga variable. Isa sa [scatter plot](https://en.wikipedia.org/wiki/Scatter_plot) ang pinakamahuhusay na tool para rito: kung tila sumusunod sa isang linya ang mga punto, maaaring magkaugnay ang dalawang variable, na magandang palatandaan na maaaring gumana ang isang linear regression model.

1. Gawin muli ang scatter plot ng presyo at buwan mula kanina, sa pagkakataong ito gamit ang [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (relational plot)ng Seaborn, na direktang gumagana sa mga column ng iyong dataframe:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Seaborn scatterplot na nagpapakita ng ugnayan ng presyo at buwan](../../../../translated_images/tl/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Maaari kang lumipat sa line plot sa pamamagitan ng pagpasa ng `kind="line"`. Gumuguhit pa nga ang Seaborn ng may-kulay na banda na nagpapakita ng confidence interval sa paligid ng linya:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Seaborn line plot na nagpapakita ng ugnayan ng presyo at buwan](../../../../translated_images/tl/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Mga bar chart para ipakita ang mga distribusyon

Nauna mong pinangkat nang mano-mano ang data upang gumawa ng bar chart gamit ang Matplotlib. Ang [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (plot na pangkategorya) ay kayang magsagawa ng pagpapangkat at pag-aggregate para sa iyo. Bilang default, `kind="bar"` ipinapakita ang mean ng bawat kategorya kasama ang itim na linyang nagpapakita ng agwat ng kumpiyansa.

1. Gumawa ng bar chart ng average na presyo bawat buwan:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Isang Seaborn bar chart na nagpapakita ng distribusyon ng presyo bawat buwan](../../../../translated_images/tl/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Mga heatmap para ipakita ang mga ugnayan

Inihahambing ng mga scatter plot ang dalawang baryable sa bawat pagkakataon. Kapag marami kang numerikong column, isang [heatmap](https://en.wikipedia.org/wiki/Heat_map) ang nagbibigay-daan sa iyong makita ang lakas ng ugnayan sa pagitan ng _bawat_ pares ng column nang sabay-sabay. Karaniwang paraan ito para matukoy kung aling mga feature ang may pinakamalakas na ugnayan bago pumili kung ano ang ipapasok sa isang modelo (at ginagamit din ang ganitong uri ng chart sa bandang huli upang ipakita ang mga confusion matrix sa classification).

1. Bumuo ng correlation matrix gamit ang Pandas, pagkatapos ay iguhit ito gamit ang Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Ang `annot=True` opsyon ay nagpi-print ng mga halaga ng correlation sa bawat cell:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Isang Seaborn heatmap na nagpapakita ng mga ugnayan sa pagitan ng mga numerikong column](../../../../translated_images/tl/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib o Seaborn?

Mahalagang malaman ang parehong library:

- **Matplotlib** ay nagbibigay sa iyo ng masusing kontrol sa bawat elemento ng chart at siyang pundasyong pinagbabatayan ng halos lahat ng iba pang Python plotting library.
- **Seaborn** ay nagbibigay ng mas mataas na antas na mga function at magagandang default para sa mga estadistikal na chart, direktang gumagana sa mga dataframe, at kadalasang mas mabilis gamitin para sa exploratory data analysis.

Karaniwang daloy ng trabaho ang gamitin muna ang Seaborn upang mabilis na suriin ang iyong data, saka lumipat sa Matplotlib kapag kailangan mong i-customize ang mga detalye.

---

## 🚀 Hamon

Suriin ang iba't ibang uri ng visualization na iniaalok ng Matplotlib at Seaborn. Aling mga uri ang pinakaangkop sa mga problema sa regression?

## [Pagsusulit pagkatapos ng lektura](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Pagbabalik-aral at Sariling Pag-aaral

Suriin ang maraming paraan ng pag-visualize ng data. Gumawa ng listahan ng iba't ibang library na magagamit at itala kung alin ang pinakamainam para sa mga partikular na uri ng gawain, halimbawa, 2D visualization kumpara sa 3D visualization. Ano ang natuklasan mo?

## Takdang-aralin

[Paggalugad sa visualization](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->