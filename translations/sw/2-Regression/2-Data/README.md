# Tengeneza modeli ya urejeleaji kwa kutumia Scikit-learn: andaa na onyesha data kwa taswira

![Infografiki ya uoneshaji wa data](../../../../translated_images/sw/data-visualization.54e56dded7c1a804.webp)

Infografiki imetengenezwa na [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Utangulizi

Sasa kwa kuwa una zana unazohitaji ili kuanza kujenga modeli za ujifunzaji wa mashine kwa kutumia Scikit-learn, uko tayari kuanza kuuliza maswali kuhusu data yako. Unapofanya kazi na data na kutumia suluhisho za ML, ni muhimu sana kujua jinsi ya kuuliza swali sahihi ili kutumia kikamilifu uwezo wa seti yako ya data.

Katika somo hili, utajifunza:

- Jinsi ya kuandaa data yako kwa ajili ya kujenga modeli.
- Jinsi ya kutumia Matplotlib kuonesha data kwa taswira.
- Jinsi ya kutumia Seaborn kwa uoneshaji wa data wenye maelezo zaidi.

## Kuuliza data yako swali sahihi

Swali unalohitaji lijibiwe litaamua aina ya algoriti za ML utakazotumia. Na ubora wa jibu utakalopewa utategemea sana asili ya data yako.

Tazama [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) iliyotolewa kwa ajili ya somo hili. Unaweza kufungua faili hii ya .csv katika VS Code. Ukiichunguza kwa haraka, utaona mara moja kuwa kuna nafasi tupu na mchanganyiko wa data ya maandishi na ya nambari. Pia kuna safu isiyo ya kawaida inayoitwa 'Package', ambamo data imechanganya 'sacks', 'bins' na thamani nyingine. Kwa kweli, data hii ina mambo mengi yasiyo sawa.

[![ML kwa wanaoanza - Jinsi ya Kuchanganua na Kusafisha Seti ya Data](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Bofya picha hapo juu ili kutazama video fupi inayoonesha jinsi ya kuandaa data ya somo hili.

Kwa kweli, si jambo la kawaida kupata seti ya data iliyo tayari kabisa kutumiwa kuunda modeli ya ML. Katika somo hili, utajifunza jinsi ya kuandaa seti ghafi ya data kwa kutumia maktaba za kawaida za Python. Pia utajifunza mbinu mbalimbali za kuonesha data kwa taswira.

## Uchunguzi kifani: 'soko la maboga'

Katika folda hii utapata faili ya .csv kwenye folda kuu `data` inayoitwa [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ambayo ina mistari 1757 ya data kuhusu soko la maboga, iliyopangwa katika makundi kulingana na jiji. Hii ni data ghafi iliyotolewa kutoka kwa [Ripoti za Kawaida za Masoko ya Vituo vya Mazao Maalumu](https://www.ams.usda.gov/market-news/fruit-and-vegetable-terminal-markets-standard-reports) zinazosambazwa na Idara ya Kilimo ya Marekani.

### Kuandaa data

Data hii iko kwenye kikoa cha umma. Inaweza kupakuliwa katika faili nyingi tofauti, moja kwa kila jiji, kutoka kwenye tovuti ya USDA. Ili kuepuka kuwa na faili nyingi tofauti, tumeunganisha data ya majiji yote katika jedwali moja, kwa hiyo tayari tume _iandaa_ data kwa kiasi fulani. Sasa, tuchunguze data kwa karibu zaidi.

### Data ya maboga - hitimisho la awali

Unaona nini katika data hii? Tayari umeona kuwa kuna mchanganyiko wa maandishi, nambari, nafasi tupu na thamani zisizo za kawaida ambazo unahitaji kuelewa.

Unaweza kuuliza swali gani kuhusu data hii kwa kutumia mbinu ya urejeleaji? Vipi kuhusu "Kutabiri bei ya boga linalouzwa katika mwezi fulani"? Ukiangalia data tena, kuna mabadiliko unayohitaji kufanya ili kuunda muundo wa data unaohitajika kwa kazi hii.
## Zoezi - changanua data ya maboga

Tutumie [Pandas](https://pandas.pydata.org/), (jina hili linamaanisha `Python Data Analysis`) zana inayofaa sana kwa kupanga data, ili kuchanganua na kuandaa data hii ya maboga.

### Kwanza, angalia tarehe zinazokosekana

Kwanza utahitaji kuchukua hatua za kuangalia kama kuna tarehe zinazokosekana:

1. Badilisha tarehe ziwe katika muundo wa mwezi (hizi ni tarehe za Marekani, kwa hiyo muundo wake ni `MM/DD/YYYY`).
2. Toa mwezi na uuweke kwenye safu mpya.

Fungua faili ya _notebook.ipynb_ katika Visual Studio Code na uingize jedwali kwenye dataframe mpya ya Pandas.

1. Tumia `head()` kazi ili kuona safu tano za kwanza.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Ungetumia kazi gani kuona safu tano za mwisho?

1. Angalia kama kuna data inayokosekana katika dataframe ya sasa:

    ```python
    pumpkins.isnull().sum()
    ```

    Kuna data inayokosekana, lakini huenda isiathiri kazi inayofanywa.

1. Ili kurahisisha matumizi ya dataframe yako, chagua safu wima unazohitaji tu, ukitumia `loc` kazi inayotoa kutoka kwenye dataframe ya awali kikundi cha safu mlalo (zilizotajwa kama kigezo cha kwanza) na safu wima (zilizotajwa kama kigezo cha pili). Usemi `:` katika mfano ulio hapa chini unamaanisha "safu mlalo zote".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Pili, tambua bei ya wastani ya boga

Fikiria jinsi ya kutambua bei ya wastani ya boga katika mwezi fulani. Ungechagua safu wima zipi kwa kazi hii? Kidokezo: utahitaji safu wima 3.

Suluhisho: chukua wastani wa safu wima za `Low Price` na `High Price` ili kujaza safu wima mpya ya Price, kisha badilisha safu wima ya Date ionyeshe mwezi pekee. Kwa bahati nzuri, kulingana na ukaguzi uliofanya hapo juu, hakuna data inayokosekana katika tarehe au bei.

1. Ili kukokotoa wastani, ongeza msimbo ufuatao:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Jisikie huru kuchapisha data yoyote unayotaka kukagua kwa kutumia `print(month)`.

2. Sasa, nakili data uliyobadilisha kwenye dataframe mpya ya Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Ukichapisha dataframe yako utaona seti safi na nadhifu ya data, ambayo unaweza kutumia kujenga modeli yako mpya ya urejeleaji.

### Lakini subiri! Kuna jambo lisilo la kawaida hapa

Ukiangalia safu wima ya `Package` boga huuzwa kwa vipimo vingi tofauti. Baadhi huuzwa kwa vipimo vya '1 1/9 bushel', na nyingine kwa vipimo vya '1/2 bushel', baadhi kwa kila boga, baadhi kwa kila pauni, na nyingine katika masanduku makubwa yenye upana tofauti.

> Inaonekana ni vigumu sana kupima uzito wa maboga kwa njia inayolingana

Ukichunguza data ya awali, inashangaza kuwa chochote chenye `Unit of Sale` thamani ya 'EACH' au 'PER BIN' pia kina aina ya `Package` per inch, per bin, au 'each'. Inaonekana ni vigumu sana kupima uzito wa maboga kwa njia inayolingana, kwa hiyo tuyachuje kwa kuchagua maboga yaliyo na neno 'bushel' katika safu wima yake ya `Package` .

1. Ongeza kichujio juu ya faili, chini ya uingizaji wa awali wa .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ukichapisha data sasa, utaona kuwa unapata takriban safu mlalo 415 tu za data zenye maboga yanayouzwa kwa bushel.

### Lakini subiri! Kuna jambo moja zaidi la kufanya

Umeona kuwa kiasi cha bushel kinatofautiana katika kila safu mlalo? Unahitaji kurekebisha bei ili ionyeshe bei kwa kila bushel, kwa hiyo fanya hesabu ili kusawazisha kipimo hicho.

1. Ongeza mistari hii baada ya sehemu inayounda dataframe ya new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Kulingana na [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), uzito wa bushel hutegemea aina ya mazao, kwa kuwa kipimo chake ni cha ujazo. "Kwa mfano, bushel moja ya nyanya inapaswa kuwa na uzito wa pauni 56... Majani na mboga za majani huchukua nafasi kubwa huku zikiwa na uzito mdogo, kwa hiyo bushel moja ya spinachi ina uzito wa pauni 20 tu." Mambo haya ni magumu sana! Tusijisumbue kubadilisha kipimo cha bushel kuwa pauni; badala yake, tuweke bei kwa bushel. Hata hivyo, uchunguzi huu wote wa maboga yanayopimwa kwa bushel unaonesha umuhimu mkubwa wa kuelewa asili ya data yako!

Sasa unaweza kuchanganua bei kwa kila kipimo kulingana na kipimo chao cha bushel. Ukichapisha data tena, utaona jinsi ilivyosawazishwa.

✅ Umeona kuwa maboga yanayouzwa kwa nusu bushel ni ghali sana? Unaweza kubaini sababu? Kidokezo: maboga madogo ni ghali zaidi kuliko makubwa, huenda kwa sababu kuna mengi zaidi kwa kila bushel, kutokana na nafasi isiyotumika inayochukuliwa na boga moja kubwa, tupu la kutengenezea pai.

## Mbinu za Uoneshaji wa Data kwa Taswira

Sehemu ya jukumu la mwanasayansi wa data ni kuonesha ubora na asili ya data anayofanyia kazi. Ili kufanya hivyo, mara nyingi huunda taswira za kuvutia, au michoro na chati zinazoonesha vipengele tofauti vya data. Kwa njia hii, wanaweza kuonesha kwa taswira uhusiano na mapengo ambayo vinginevyo ingekuwa vigumu kuyagundua.

[![ML kwa wanaoanza - Jinsi ya Kuonesha Data kwa Taswira kwa kutumia Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Bofya picha hapo juu ili kutazama video fupi inayoonesha jinsi ya kuonesha data ya somo hili kwa taswira.

Taswira pia zinaweza kusaidia kubaini mbinu ya ujifunzaji wa mashine inayofaa zaidi kwa data. Kwa mfano, mchoro wa nukta unaoonekana kufuata mstari unaashiria kuwa data inafaa kufanyiwa zoezi la urejeleaji wa mstari.

Maktaba moja ya uoneshaji wa data inayofanya kazi vizuri katika daftari za Jupyter ni [Matplotlib](https://matplotlib.org/) (ambayo pia uliiona katika somo lililopita).

> Pata uzoefu zaidi wa uoneshaji wa data kwa kutumia [mafunzo haya](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Zoezi - jaribu Matplotlib

Jaribu kuunda michoro rahisi ya kuonesha dataframe mpya uliyotengeneza hivi punde. Mchoro rahisi wa mstari ungeonesha nini?

1. Ingiza Matplotlib juu ya faili, chini ya uingizaji wa Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Endesha daftari lote tena ili kulisasisha.
1. Chini ya daftari, ongeza kisanduku cha msimbo ili kuchora data kama kisanduku:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Mchoro wa nukta unaoonesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Ufanye uwe na manufaa

Ili chati zioneshe data yenye manufaa, kwa kawaida unahitaji kupanga data katika makundi kwa namna fulani. Hebu tujaribu kuunda mchoro ambapo mhimili wa y unaonesha miezi na data inaonesha usambazaji wa data.

1. Ongeza kisanduku cha msimbo ili kuunda chati ya pau zilizopangwa katika makundi:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Chati ya pau inayoonesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Zoezi - jaribu Seaborn

Matplotlib ina uwezo mkubwa, lakini inaweza kuhitaji msimbo mwingi ili kutengeneza chati iliyokamilishwa vizuri. [Seaborn](https://seaborn.pydata.org/) ni maktaba iliyojengwa _juu ya_ Matplotlib, iliyoundwa kwa ajili ya uoneshaji wa data za kitakwimu. Hufanya kazi moja kwa moja na dataframe za Pandas, hutumia mitindo mizuri ya chaguo-msingi, na hukuwezesha kuunda michoro yenye taarifa kwa kutumia msimbo mchache zaidi. Kwa kuwa Seaborn hurejesha vitu vya Matplotlib, bado unaweza kutumia kila kitu unachokijua kuhusu Matplotlib kurekebisha matokeo vizuri zaidi.

> Ikiwa bado hujasakinisha Seaborn, isakinishe kwa kutumia `pip install seaborn`.

1. Ingiza Seaborn juu ya daftari, chini ya maktaba nyingine zilizoingizwa. Kwa kawaida huingizwa kwa jina `sns`:

    ```python
    import seaborn as sns
    ```

### Michoro ya nukta kuonesha uhusiano

Sehemu kubwa ya kuchunguza data kabla ya kujenga modeli ni kutafuta _uhusiano_ kati ya vigeu. A [mchoro wa nukta](https://en.wikipedia.org/wiki/Scatter_plot) ni mojawapo ya zana bora kwa hili: ikiwa nukta zinaonekana kufuata mstari, huenda vigeu hivyo viwili vinahusiana, jambo linaloashiria kuwa modeli ya urejeleaji wa mstari inaweza kufanya kazi.

1. Unda upya mchoro wa nukta wa uhusiano kati ya bei na mwezi kutoka awali, safari hii ukitumia [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (mchoro wa uhusiano)wa Seaborn, unaofanya kazi moja kwa moja na safu wima za dataframe yako:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Mchoro wa nukta wa Seaborn unaoonesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Unaweza kubadilisha kuwa mchoro wa mstari kwa kuweka `kind="line"`. Seaborn hata huchora ukanda wenye kivuli unaoonesha kipimo cha uhakika kuzunguka mstari:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Mchoro wa mstari wa Seaborn unaoonesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Chati za pau za kuonyesha usambazaji

Awali ulipanga data kwa mkono ili kuunda chati ya pau kwa kutumia Matplotlib. Katika Seaborn, chaguo la [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) ((grafu ya kategoria)) hufanya upangaji na ujumlishaji kwa ajili yako. Kwa chaguomsingi, `kind="bar"` huonyesha wastani wa kila kategoria pamoja na mstari mweusi unaoonyesha muda wa kujiamini.

1. Unda chati ya pau ya bei ya wastani kwa kila mwezi:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Chati ya pau ya Seaborn inayoonyesha usambazaji wa bei kwa kila mwezi](../../../../translated_images/sw/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Ramani za joto za kuonyesha uwiano

Viwanja vya mtawanyiko hulinganisha vigeu viwili kwa wakati mmoja. Unapokuwa na safu wima kadhaa za nambari, [ramani ya joto](https://en.wikipedia.org/wiki/Heat_map) hukuwezesha kuona nguvu ya uhusiano kati ya _kila_ jozi ya safu wima kwa wakati mmoja. Hii ni njia ya kawaida ya kubaini vipengele vinavyohusiana zaidi kabla ya kuchagua vitakavyotumika kama ingizo la modeli (na baadaye aina hiyo hiyo ya chati hutumika kuonyesha matriksi za mkanganyiko katika uainishaji).

1. Unda matriksi ya uwiano kwa kutumia Pandas, kisha ichore kwa kutumia Seaborn [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Chaguo la `annot=True` huchapisha thamani za uwiano katika kila kisanduku:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Ramani ya joto ya Seaborn inayoonyesha uwiano kati ya safu wima za nambari](../../../../translated_images/sw/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib au Seaborn?

Ni vyema kuzifahamu maktaba zote mbili:

- **Matplotlib** hukupa udhibiti wa kina juu ya kila kipengele cha chati na ndiyo msingi ambao karibu maktaba nyingine zote za kuchora grafu za Python hujengwa juu yake.
- **Seaborn** hutoa vitendaji vya kiwango cha juu zaidi na mipangilio chaguomsingi inayovutia kwa chati za takwimu, hufanya kazi moja kwa moja na fremu za data, na mara nyingi ni ya haraka zaidi kwa uchanganuzi wa awali wa data.

Mtiririko wa kawaida wa kazi ni kutumia Seaborn kuchunguza data yako kwa haraka, kisha kutumia Matplotlib unapohitaji kubinafsisha maelezo.

---

## 🚀Changamoto

Chunguza aina mbalimbali za taswira zinazotolewa na Matplotlib na Seaborn. Ni aina zipi zinazofaa zaidi kwa matatizo ya urejeshaji?

## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Mapitio na Kujisomea

Tazama njia nyingi za kuibua data. Orodhesha maktaba mbalimbali zinazopatikana na uandike ni zipi zinazofaa zaidi kwa aina husika za kazi, kwa mfano taswira za 2D dhidi ya taswira za 3D. Unagundua nini?

## Zoezi

[Kuchunguza taswira](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->