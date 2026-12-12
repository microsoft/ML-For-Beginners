# Jenga modeli ya urejeshi kwa kutumia Scikit-learn: andaa na uonyeshe data kwa taswira

![Infografiki ya taswira ya data](../../../../translated_images/sw/data-visualization.54e56dded7c1a804.webp)

Infografiki imetengenezwa na [Dasani Madipalli](https://twitter.com/dasani_decoded)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/11)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/2-Data/solution/R/lesson_2.html)

## Utangulizi

Sasa kwa kuwa umeweka tayari zana unazohitaji ili kuanza kujenga modeli za ujifunzaji wa mashine kwa kutumia Scikit-learn, uko tayari kuanza kuuliza maswali kuhusu data yako. Unapofanya kazi na data na kutumia suluhisho za ML, ni muhimu sana kuelewa jinsi ya kuuliza swali sahihi ili kutumia kikamilifu uwezo wa mkusanyiko wako wa data.

Katika somo hili, utajifunza:

- Jinsi ya kuandaa data yako kwa ajili ya kujenga modeli.
- Jinsi ya kutumia Matplotlib kuonyesha data kwa taswira.
- Jinsi ya kutumia Seaborn ili kuonyesha data kwa taswira zenye maelezo zaidi.

## Kuuliza swali sahihi kuhusu data yako

Swali unalohitaji kupata jibu lake litaamua aina ya algoriti za ML utakazotumia. Na ubora wa jibu utakalopata utategemea sana asili ya data yako.

Angalia [data](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) iliyotolewa kwa ajili ya somo hili. Unaweza kufungua faili hii ya .csv katika VS Code. Ukiipitia haraka, utaona mara moja kuwa kuna sehemu tupu na mchanganyiko wa data ya maandishi na ya nambari. Pia kuna safu isiyo ya kawaida inayoitwa 'Package', ambamo data imechanganywa kati ya 'sacks', 'bins' na thamani nyinginezo. Kwa kweli, data hii ina vurugu kidogo.

[![ML kwa wanaoanza - Jinsi ya Kuchanganua na Kusafisha Mkusanyiko wa Data](https://img.youtube.com/vi/5qGjczWTrDQ/0.jpg)](https://youtu.be/5qGjczWTrDQ "ML for beginners - How to Analyze and Clean a Dataset")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha hatua za kuandaa data ya somo hili.

Kwa kweli, si jambo la kawaida kupata mkusanyiko wa data ambao uko tayari kabisa kutumiwa kuunda modeli ya ML bila kuhitaji maandalizi. Katika somo hili, utajifunza jinsi ya kuandaa mkusanyiko ghafi wa data kwa kutumia maktaba za kawaida za Python. Pia utajifunza mbinu mbalimbali za kuonyesha data kwa taswira.

## Uchunguzi kifani: 'soko la maboga'

Katika folda hii utapata faili ya .csv katika folda ya msingi `data` inayoitwa [US-pumpkins.csv](https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/data/US-pumpkins.csv) ambayo ina mistari 1757 ya data kuhusu soko la maboga, iliyopangwa katika makundi kulingana na jiji. Hii ni data ghafi iliyotolewa kutoka kwa [Ripoti za Kawaida za Masoko ya Vituo vya Mazao Maalum](https://www.marketnews.usda.gov/mnp/fv-report-config-step1?type=termPrice) zinazosambazwa na Idara ya Kilimo ya Marekani.

### Kuandaa data

Data hii iko katika miliki ya umma. Inaweza kupakuliwa kutoka tovuti ya USDA katika faili nyingi tofauti, moja kwa kila jiji. Ili kuepuka kuwa na faili nyingi tofauti, tumeunganisha data za miji yote katika lahajedwali moja; kwa hiyo tayari tume _andaa_ data kwa kiasi fulani. Sasa, tuchunguze data kwa karibu zaidi.

### Data ya maboga - hitimisho la awali

Unaona nini katika data hii? Tayari umeona kuwa kuna mchanganyiko wa maandishi, nambari, sehemu tupu na thamani zisizo za kawaida ambazo unahitaji kuzifasiri.

Unaweza kuuliza swali gani kuhusu data hii ukitumia mbinu ya urejeshi? Vipi kuhusu "Kutabiri bei ya boga litakalouzwa katika mwezi fulani"? Ukiangalia data tena, kuna mabadiliko unayohitaji kufanya ili kuunda muundo wa data unaohitajika kwa kazi hii.
## Zoezi - changanua data ya maboga

Tutumie [Pandas](https://pandas.pydata.org/), (jina lake linatokana na `Python Data Analysis`) zana inayofaa sana kwa kupanga data, ili kuchanganua na kuandaa data hii ya maboga.

### Kwanza, kagua tarehe zinazokosekana

Kwanza utahitaji kuchukua hatua za kukagua tarehe zinazokosekana:

1. Badilisha tarehe ziwe katika muundo wa mwezi (hizi ni tarehe za Marekani, kwa hiyo muundo ni `MM/DD/YYYY`).
2. Toa mwezi na uuweke katika safu mpya.

Fungua faili ya _notebook.ipynb_ katika Visual Studio Code na uingize lahajedwali katika dataframe mpya ya Pandas.

1. Tumia `head()` function kuona safu tano za kwanza.

    ```python
    import pandas as pd
    pumpkins = pd.read_csv('../data/US-pumpkins.csv')
    pumpkins.head()
    ```

    ✅ Ungetumia function gani kuona safu tano za mwisho?

1. Kagua kama kuna data inayokosekana katika dataframe ya sasa:

    ```python
    pumpkins.isnull().sum()
    ```

    Kuna data inayokosekana, lakini huenda isiathiri kazi tunayofanya.

1. Ili kurahisisha kufanya kazi na dataframe yako, chagua safu wima unazohitaji pekee kwa kutumia `loc` function inayotoa kutoka kwenye dataframe asili kikundi cha safu (zilizopitishwa kama kigezo cha kwanza) na safu wima (zilizopitishwa kama kigezo cha pili). Usemi `:` katika mfano ulio hapa chini unamaanisha "safu zote".

    ```python
    columns_to_select = ['Package', 'Low Price', 'High Price', 'Date']
    pumpkins = pumpkins.loc[:, columns_to_select]
    ```

### Pili, tambua bei ya wastani ya boga

Fikiria jinsi ya kubaini bei ya wastani ya boga katika mwezi fulani. Ungechagua safu wima zipi kwa kazi hii? Dokezo: utahitaji safu wima 3.

Suluhisho: chukua wastani wa `Low Price` na `High Price` safu wima ili kujaza safu mpya ya Price, kisha badilisha safu ya Date ionyeshe mwezi pekee. Kwa bahati nzuri, kama ukaguzi ulio hapo juu unavyoonyesha, hakuna data ya tarehe au bei inayokosekana.

1. Ili kukokotoa wastani, ongeza msimbo ufuatao:

    ```python
    price = (pumpkins['Low Price'] + pumpkins['High Price']) / 2

    month = pd.DatetimeIndex(pumpkins['Date']).month

    ```

   ✅ Jisikie huru kuchapisha data yoyote unayotaka kukagua kwa kutumia `print(month)`.

2. Sasa, nakili data yako iliyobadilishwa katika dataframe mpya ya Pandas:

    ```python
    new_pumpkins = pd.DataFrame({'Month': month, 'Package': pumpkins['Package'], 'Low Price': pumpkins['Low Price'],'High Price': pumpkins['High Price'], 'Price': price})
    ```

    Ukichapisha dataframe yako, utaona mkusanyiko wa data safi na uliopangwa vizuri ambao unaweza kuutumia kujenga modeli yako mpya ya urejeshi.

### Lakini ngoja! Kuna jambo lisilo la kawaida hapa

Ukiangalia safu ya `Package` , maboga yanauzwa kwa vipimo vingi tofauti. Baadhi yanauzwa kwa kipimo cha '1 1/9 bushel', na mengine kwa kipimo cha '1/2 bushel'; mengine kwa kila boga, mengine kwa kila pauni, na mengine katika masanduku makubwa yenye upana tofauti.

> Inaonekana ni vigumu sana kupima uzito wa maboga kwa njia ileile kila mara

Ukiangalia data asili kwa undani, inashangaza kuwa kila kitu chenye `Unit of Sale` sawa na 'EACH' au 'PER BIN' pia kina aina ya kipimo ya kila inchi, kila pipa, au 'kila moja'. Inaonekana ni vigumu sana kupima uzito wa maboga kwa njia ileile kila mara, kwa hiyo tuchuje kwa kuchagua maboga yaliyo na maandishi 'bushel' katika safu yake ya `Package` aina. `Package` safu.

1. Ongeza kichujio juu ya faili, chini ya uingizaji wa awali wa .csv:

    ```python
    pumpkins = pumpkins[pumpkins['Package'].str.contains('bushel', case=True, regex=True)]
    ```

    Ukichapisha data sasa, utaona kuwa unapata takriban safu 415 tu za data zenye maboga yaliyopimwa kwa bushel.

### Lakini ngoja! Kuna jambo moja zaidi la kufanya

Umeona kuwa kiasi cha bushel kinatofautiana kutoka safu moja hadi nyingine? Unahitaji kurekebisha bei ili ionyeshe bei kwa kila bushel, kwa hiyo fanya hesabu ili kuisanifisha.

1. Ongeza mistari hii baada ya sehemu inayounda dataframe ya new_pumpkins :

    ```python
    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1 1/9'), 'Price'] = price/(1 + 1/9)

    new_pumpkins.loc[new_pumpkins['Package'].str.contains('1/2'), 'Price'] = price/(1/2)
    ```

✅ Kulingana na [The Spruce Eats](https://www.thespruceeats.com/how-much-is-a-bushel-1389308), uzito wa bushel hutegemea aina ya mazao, kwa kuwa ni kipimo cha ujazo. "Kwa mfano, bushel ya nyanya inapaswa kuwa na uzito wa pauni 56... Majani na mboga za majani huchukua nafasi kubwa lakini zina uzito mdogo, kwa hiyo bushel ya spinachi ina uzito wa pauni 20 tu." Mambo haya yana utata mwingi! Tusijisumbue kubadilisha bushel kuwa pauni; badala yake, tuweke bei kwa kila bushel. Hata hivyo, uchunguzi huu wote kuhusu bushel za maboga unaonyesha jinsi ilivyo muhimu kuelewa asili ya data yako!

Sasa unaweza kuchanganua bei kwa kila kipimo kulingana na kipimo cha bushel. Ukichapisha data tena, utaona jinsi ilivyosawazishwa.

✅ Umeona kuwa maboga yanayouzwa kwa nusu bushel ni ghali sana? Unaweza kubaini sababu? Dokezo: maboga madogo ni ghali zaidi kuliko makubwa, huenda kwa sababu kuna mengi zaidi kwa kila bushel, kwa kuzingatia nafasi isiyotumika ndani ya boga moja kubwa, tupu, la kutengeneza pai.

## Mikakati ya Kuonyesha Data kwa Taswira

Jukumu mojawapo la mwanasayansi wa data ni kuonyesha ubora na asili ya data anayofanyia kazi. Ili kufanya hivyo, mara nyingi huunda taswira za kuvutia, au michoro, grafu na chati zinazoonyesha vipengele mbalimbali vya data. Kwa njia hii, wanaweza kuonyesha kwa taswira mahusiano na mapengo ambayo vinginevyo ni vigumu kuyabaini.

[![ML kwa wanaoanza - Jinsi ya Kuonyesha Data kwa Taswira kwa kutumia Matplotlib](https://img.youtube.com/vi/SbUkxH6IJo0/0.jpg)](https://youtu.be/SbUkxH6IJo0 "ML for beginners - How to Visualize Data with Matplotlib")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha jinsi ya kuonyesha data ya somo hili kwa taswira.

Taswira zinaweza pia kusaidia kubaini mbinu ya ujifunzaji wa mashine inayofaa zaidi kwa data. Kwa mfano, mchoro wa vitone unaoonekana kufuata mstari unaonyesha kuwa data inafaa kwa zoezi la urejeshi wa mstari.

Maktaba mojawapo ya kuonyesha data kwa taswira inayofanya kazi vizuri katika daftari za Jupyter ni [Matplotlib](https://matplotlib.org/) (ambayo pia uliiona katika somo lililotangulia).

> Pata uzoefu zaidi wa kuonyesha data kwa taswira kupitia [mafunzo haya](https://docs.microsoft.com/learn/modules/explore-analyze-data-with-python?WT.mc_id=academic-77952-leestott).

## Zoezi - jaribu kutumia Matplotlib

Jaribu kuunda baadhi ya michoro rahisi ya kuonyesha dataframe mpya uliyounda hivi punde. Mchoro rahisi wa mstari ungeonyesha nini?

1. Ingiza Matplotlib juu ya faili, chini ya uingizaji wa Pandas:

    ```python
    import matplotlib.pyplot as plt
    ```

1. Endesha daftari lote tena ili kulisasisha.
1. Chini ya daftari, ongeza kisanduku cha msimbo cha kuchora data kama kisanduku:

    ```python
    price = new_pumpkins.Price
    month = new_pumpkins.Month
    plt.scatter(price, month)
    plt.show()
    ```

    ![Mchoro wa vitone unaoonyesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/scatterplot.b6868f44cbd2051c.webp)

    Is this a useful plot? Does anything about it surprise you?

    It's not particularly useful as all it does is display in your data as a spread of points in a given month.

### Ifanye iwe na manufaa

Ili chati zionyeshe data yenye manufaa, kwa kawaida unahitaji kupanga data katika vikundi kwa namna fulani. Hebu tujaribu kuunda mchoro ambao mhimili wa y unaonyesha miezi na data inaonyesha mgawanyo wake.

1. Ongeza kisanduku cha msimbo ili kuunda chati ya pau zilizowekwa katika vikundi:

    ```python
    new_pumpkins.groupby(['Month'])['Price'].mean().plot(kind='bar')
    plt.ylabel("Pumpkin Price")
    ```

    ![Chati ya pau inayoonyesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/barchart.a833ea9194346d76.webp)

    This is a more useful data visualization! It seems to indicate that the highest price for pumpkins occurs in September and October. Does that meet your expectation? Why or why not?

## Zoezi - jaribu kutumia Seaborn

Matplotlib ina uwezo mkubwa, lakini inaweza kuhitaji msimbo mwingi ili kutoa chati iliyokamilishwa vizuri. [Seaborn](https://seaborn.pydata.org/) ni maktaba iliyojengwa _juu ya_ Matplotlib, iliyoundwa kwa ajili ya kuonyesha data za takwimu kwa taswira. Hufanya kazi moja kwa moja na dataframe za Pandas, hutumia mitindo mizuri ya chaguo-msingi, na hukuwezesha kuunda michoro yenye taarifa nyingi kwa kutumia msimbo mchache zaidi. Kwa kuwa Seaborn hurudisha vitu vya Matplotlib, bado unaweza kutumia kila kitu unachokijua kuhusu Matplotlib kurekebisha matokeo kwa undani.

> Ikiwa bado hujasakinisha Seaborn, isakinishe kwa kutumia `pip install seaborn`.

1. Ingiza Seaborn juu ya daftari, chini ya maktaba nyingine ulizoingiza. Kwa kawaida huingizwa kwa jina `sns`:

    ```python
    import seaborn as sns
    ```

### Michoro ya vitone kuonyesha mahusiano

Sehemu muhimu ya kuchunguza data kabla ya kujenga modeli ni kutafuta _mahusiano_ kati ya vigezo. Mchoro wa [vitone](https://en.wikipedia.org/wiki/Scatter_plot) ni mojawapo ya zana bora zaidi kwa hili: ikiwa vitone vinaonekana kufuata mstari, vigezo hivyo viwili vinaweza kuwa na uhusiano, jambo linaloashiria kuwa modeli ya urejeshi wa mstari inaweza kufanya kazi.

1. Unda tena mchoro wa vitone wa uhusiano wa bei na mwezi kutoka awali, safari hii ukitumia [`relplot()`](https://seaborn.pydata.org/generated/seaborn.relplot.html) (mchoro wa uhusiano)wa Seaborn, unaofanya kazi moja kwa moja na safu wima za dataframe yako:

    ```python
    sns.relplot(x="Price", y="Month", data=new_pumpkins)
    ```

    ![Mchoro wa vitone wa Seaborn unaoonyesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/relplot.a03837d8f0329cec.webp)

    Notice how you pass the _column names_ and the dataframe, and Seaborn takes care of the axis labels for you.

2. Unaweza kubadilisha na kutumia mchoro wa mstari kwa kupitisha `kind="line"`. Seaborn hata huchora ukanda wenye kivuli unaoonyesha muda wa kujiamini kuzunguka mstari:

    ```python
    sns.relplot(x="Price", y="Month", kind="line", data=new_pumpkins)
    ```

    ![Mchoro wa mstari wa Seaborn unaoonyesha uhusiano kati ya bei na mwezi](../../../../translated_images/sw/lineplot.f9034ba47b1e30ee.webp)

    This particular data is quite noisy, so a line plot isn't the clearest choice here — but it shows how easily you can change chart types in Seaborn.

### Chati za pau za kuonyesha usambazaji

Awali ulipanga data mwenyewe ili kuunda chati ya pau kwa kutumia Matplotlib. Kazi ya [`catplot()`](https://seaborn.pydata.org/generated/seaborn.catplot.html) (uchoraji wa kategoria) inaweza kufanya upangaji na ujumlishaji kwa ajili yako. Kwa chaguomsingi, `kind="bar"` huonyesha wastani wa kila kategoria pamoja na mstari mweusi unaoonyesha kipindi cha kujiamini.

1. Unda chati ya pau ya bei ya wastani kwa kila mwezi:

    ```python
    sns.catplot(x="Month", y="Price", data=new_pumpkins, kind="bar")
    ```

    ![Chati ya pau ya Seaborn inayoonyesha usambazaji wa bei kwa kila mwezi](../../../../translated_images/sw/catplot.e73fc35fdf96242b.webp)

    This confirms what you saw with Matplotlib — prices peak around September and October — but Seaborn also visualizes how much the price _varies_ within each month.

### Ramani za joto za kuonyesha uhusiano

Chati za mtawanyiko hulinganisha vigezo viwili kwa wakati mmoja. Unapokuwa na safu wima kadhaa za nambari, [ramani ya joto](https://en.wikipedia.org/wiki/Heat_map) hukuwezesha kuona nguvu ya uhusiano kati ya _kila_ jozi ya safu wima kwa wakati mmoja. Hii ni njia ya kawaida ya kubaini ni vipengele vipi vinavyohusiana zaidi kabla ya kuchagua vya kuingiza kwenye modeli (na aina hiyo hiyo ya chati hutumiwa baadaye kuonyesha matriki za mkanganyiko katika uainishaji).

1. Unda matriki ya uhusiano kwa kutumia Pandas, kisha ichore kwa kutumia [`heatmap()`](https://seaborn.pydata.org/generated/seaborn.heatmap.html). Chaguo la `annot=True` huchapisha thamani za uhusiano katika kila kisanduku:

    ```python
    correlations = new_pumpkins[['Month', 'Low Price', 'High Price', 'Price']].corr()
    sns.heatmap(correlations, annot=True, cmap="coolwarm")
    ```

    ![Ramani ya joto ya Seaborn inayoonyesha uhusiano kati ya safu wima za nambari](../../../../translated_images/sw/heatmap.bd98dce43b404c57.webp)

    Values close to `1` (or `-1`) mean the columns are strongly _linearly_ correlated. Notice how `Low Price` and `High Price` are almost perfectly correlated. `Month`, on the other hand, shows only a weak linear correlation with price — even though the bar chart above revealed a clear seasonal peak in September and October. That's an important lesson: the correlation coefficient only measures _straight-line_ relationships, so it can miss seasonal or otherwise non-linear patterns. ✅ Why is it useful to look at both a heatmap *and* charts like the bar chart before deciding which columns to use?

### Matplotlib au Seaborn?

Ni muhimu kujua maktaba zote mbili:

- **Matplotlib** hukupa udhibiti wa kina juu ya kila kipengele cha chati, na ndiyo msingi ambao karibu kila maktaba nyingine ya kuchora grafu ya Python hujengwa juu yake.
- **Seaborn** hutoa vitendaji vya kiwango cha juu zaidi na mipangilio chaguomsingi ya kuvutia kwa chati za takwimu, hufanya kazi moja kwa moja na fremu za data, na mara nyingi ni ya haraka zaidi kwa uchanganuzi wa data wa kipelelezi.

Mtiririko wa kawaida wa kazi ni kutumia Seaborn kuchunguza data yako haraka, kisha kutumia Matplotlib unapohitaji kubinafsisha maelezo.

---

## 🚀Changamoto

Chunguza aina mbalimbali za taswira zinazotolewa na Matplotlib na Seaborn. Ni aina zipi zinazofaa zaidi kwa matatizo ya urejeshaji?

## [Jaribio baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/12)

## Mapitio na Kujisomea

Angalia njia nyingi za kuibua data. Tengeneza orodha ya maktaba mbalimbali zinazopatikana na uandike ni zipi zinazofaa zaidi kwa aina tofauti za kazi, kwa mfano taswira za 2D dhidi ya taswira za 3D. Unagundua nini?

## Kazi ya nyumbani

[Kuchunguza taswira](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->