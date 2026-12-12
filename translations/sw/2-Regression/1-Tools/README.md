# Anza kutumia Python na Scikit-learn kwa modeli za urejeshaji

![Muhtasari wa urejeshaji katika sketchnote](../../../../translated_images/sw/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote na [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Utangulizi

Katika masomo haya manne, utagundua jinsi ya kuunda modeli za urejeshaji. Hivi karibuni tutajadili zinatumika kwa nini. Lakini kabla hujafanya chochote, hakikisha una zana zinazofaa ili kuanza mchakato!

Katika somo hili, utajifunza jinsi ya:

- Kusanidi kompyuta yako kwa kazi za ujifunzaji wa mashine za ndani.
- Kutumia daftari za Jupyter.
- Kutumia Scikit-learn, pamoja na jinsi ya kuisakinisha.
- Kuchunguza urejeshaji wa mstari kwa kufanya zoezi la vitendo.

## Usakinishaji na usanidi

[![ML kwa wanaoanza - Sanidi zana zako ili uwe tayari kuunda modeli za Ujifunzaji wa Mashine](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha jinsi ya kusanidi kompyuta yako kwa ML.

1. **Sakinisha Python**. Hakikisha kwamba [Python](https://www.python.org/downloads/) imesakinishwa kwenye kompyuta yako. Utatumia Python kwa kazi nyingi za sayansi ya data na ujifunzaji wa mashine. Mifumo mingi ya kompyuta tayari ina usakinishaji wa Python. Pia kuna vifurushi muhimu vya [Python](https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott) vinavyopatikana ili kurahisisha usanidi kwa baadhi ya watumiaji.

   Hata hivyo, baadhi ya matumizi ya Python yanahitaji toleo moja la programu, na mengine yanahitaji toleo tofauti. Kwa sababu hii, ni muhimu kutumia [mazingira pepe](https://docs.python.org/3/library/venv.html).

2. **Sakinisha Visual Studio Code**. Hakikisha Visual Studio Code imesakinishwa kwenye kompyuta yako. Fuata maagizo haya ili [kusakinisha Visual Studio Code](https://code.visualstudio.com/) kwa usakinishaji wa msingi. Katika kozi hii utatumia Python ndani ya Visual Studio Code, kwa hiyo unaweza kutaka kujikumbusha jinsi ya [kusanidi Visual Studio Code](https://docs.microsoft.com/learn/modules/python-install-vscode?WT.mc_id=academic-77952-leestott) kwa ajili ya uendelezaji wa Python.

   > Jizoeshe kutumia Python kwa kufuata mkusanyiko huu wa [moduli za Learn](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Sanidi Python kwa kutumia Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Bofya picha iliyo hapo juu kutazama video: kutumia Python ndani ya VS Code.

3. **Sakinisha Scikit-learn**, kwa kufuata [maagizo haya](https://scikit-learn.org/stable/install.html). Kwa kuwa unahitaji kuhakikisha unatumia Python 3, inapendekezwa utumie mazingira pepe. Kumbuka, ukisakinisha maktaba hii kwenye Mac yenye M1, kuna maagizo maalum kwenye ukurasa uliounganishwa hapo juu.

1. **Sakinisha Jupyter Notebook**. Utahitaji [kusakinisha kifurushi cha Jupyter](https://pypi.org/project/jupyter/).

## Mazingira yako ya kuunda ML

Utatumia **madaftari** kuunda msimbo wako wa Python na modeli za ujifunzaji wa mashine. Aina hii ya faili ni zana ya kawaida kwa wanasayansi wa data, na inaweza kutambuliwa kwa kiambishi tamati au kiendelezi chake `.ipynb`.

Madaftari ni mazingira shirikishi yanayomruhusu msanidi kuandika msimbo, kuongeza madokezo na kuandika nyaraka kuhusu msimbo; jambo hili husaidia sana katika miradi ya majaribio au utafiti.

[![ML kwa wanaoanza - Sanidi daftari za Jupyter ili uanze kuunda modeli za urejeshaji](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha zoezi hili.

### Zoezi - tumia daftari

Katika folda hii, utapata faili _notebook.ipynb_.

1. Fungua _notebook.ipynb_ katika Visual Studio Code.

   Seva ya Jupyter itaanza, ikiwa na Python 3+ ikiwa imeanzishwa. Utapata sehemu za daftari zinazoweza kuwa `run`, vipande vya msimbo. Unaweza kuendesha kizuizi cha msimbo kwa kuchagua ikoni inayofanana na kitufe cha kucheza.

1. Chagua `md` ikoni na uongeze kiasi kidogo cha markdown, kisha maandishi yafuatayo **# Karibu kwenye daftari lako**.

   Kisha, ongeza msimbo fulani wa Python.

1. Andika **print('hello notebook')** kwenye kizuizi cha msimbo.
1. Chagua mshale ili kuendesha msimbo.

   Unapaswa kuona kauli iliyochapishwa:

    ```output
    hello notebook
    ```

![VS Code ikiwa na daftari lililofunguliwa](../../../../translated_images/sw/notebook.4a3ee31f396b8832.webp)

Unaweza kuchanganya msimbo wako na maoni ili kuandika maelezo ya daftari lako mwenyewe.

✅ Tafakari kwa muda jinsi mazingira ya kazi ya msanidi wa wavuti yalivyo tofauti na yale ya mwanasayansi wa data.

## Anza kutumia Scikit-learn

Sasa kwa kuwa Python imesanidiwa katika mazingira yako ya ndani, na umezoea kutumia daftari za Jupyter, hebu tuzoee kutumia Scikit-learn vivyo hivyo (itamke `sci` kama `science`). Scikit-learn hutoa [API pana](https://scikit-learn.org/stable/modules/classes.html#api-ref) ya kukusaidia kutekeleza kazi za ML.

Kulingana na [tovuti yao](https://scikit-learn.org/stable/getting_started.html), “Scikit-learn ni maktaba huria ya ujifunzaji wa mashine inayotumia ujifunzaji unaosimamiwa na usiosimamiwa. Pia hutoa zana mbalimbali za kufitisha modeli, kuchakata data mapema, kuchagua na kutathmini modeli, pamoja na huduma nyingine nyingi.”

Katika kozi hii, utatumia Scikit-learn na zana nyingine kuunda modeli za ujifunzaji wa mashine ili kutekeleza kazi tunazoziita za 'ujifunzaji wa mashine wa jadi'. Tumeepuka kimakusudi mitandao ya neva na ujifunzaji wa kina, kwa kuwa mada hizo zitashughulikiwa vyema zaidi katika mtaala wetu ujao wa 'AI kwa Wanaoanza'.

Scikit-learn hurahisisha kuunda modeli na kuzitathmini ili zitumike. Inalenga hasa kutumia data za nambari na ina seti kadhaa za data zilizo tayari kutumika kama zana za kujifunzia. Pia inajumuisha modeli zilizoundwa mapema ambazo wanafunzi wanaweza kujaribu. Hebu tuchunguze mchakato wa kupakia data zilizofungashwa mapema na kutumia kikadiriaji kilichojengewa ndani ili kuunda modeli yako ya kwanza ya ML kwa Scikit-learn, tukitumia data za msingi.

## Zoezi - daftari lako la kwanza la Scikit-learn

> Mafunzo haya yalitiwa msukumo na [mfano wa urejeshaji wa mstari](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) kwenye tovuti ya Scikit-learn.


[![ML kwa wanaoanza - Mradi wako wa kwanza wa urejeshaji wa mstari katika Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha zoezi hili.

Katika faili ya _notebook.ipynb_ inayohusishwa na somo hili, futa visanduku vyote kwa kubofya ikoni ya 'pipa la taka'.

Katika sehemu hii, utatumia seti ndogo ya data kuhusu kisukari iliyojumuishwa ndani ya Scikit-learn kwa madhumuni ya kujifunzia. Fikiria kwamba unataka kupima tiba kwa wagonjwa wa kisukari. Modeli za Ujifunzaji wa Mashine zinaweza kukusaidia kubaini ni wagonjwa gani ambao wangeitikia tiba vizuri zaidi, kwa kuzingatia mchanganyiko wa vigeu. Hata modeli ya msingi sana ya urejeshaji, ikionyeshwa kwa mchoro, inaweza kufichua taarifa kuhusu vigeu ambazo zingekusaidia kupanga majaribio yako ya kimatibabu ya kinadharia.

✅ Kuna aina nyingi za mbinu za urejeshaji, na utakayochagua inategemea jibu unalotafuta. Ukitaka kutabiri urefu unaowezekana wa mtu wa umri fulani, ungetumia urejeshaji wa mstari, kwa kuwa unatafuta **thamani ya nambari**. Ikiwa ungependa kubaini kama aina fulani ya vyakula inapaswa kuchukuliwa kuwa ya mboga pekee au la, unatafuta **uainishaji wa kategoria** kwa hiyo ungetumia urejeshaji wa lojistiki. Utajifunza zaidi kuhusu urejeshaji wa lojistiki baadaye. Tafakari kidogo kuhusu maswali unayoweza kuuliza kuhusu data, na ni ipi kati ya mbinu hizi ingefaa zaidi.

Hebu tuanze kazi hii.

### Ingiza maktaba

Kwa kazi hii tutaingiza baadhi ya maktaba:

- **matplotlib**. Ni [zana muhimu ya kuchora grafu](https://matplotlib.org/) na tutaitumia kuunda grafu ya mstari.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) ni maktaba muhimu ya kushughulikia data za nambari katika Python.
- **sklearn**. Hii ndiyo [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) maktaba.

Ingiza baadhi ya maktaba zitakazokusaidia katika kazi zako.

1. Ongeza maagizo ya uingizaji kwa kuandika msimbo ufuatao:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Hapo juu unaingiza `matplotlib`, `numpy` na unaingiza `datasets`, `linear_model` na `model_selection` kutoka `sklearn`. `model_selection` hutumika kugawanya data katika seti za mafunzo na majaribio.

### Seti ya data ya kisukari

Seti ya data iliyojengewa ndani ya [kisukari](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ina sampuli 442 za data kuhusu kisukari, zenye vigeu 10 vya sifa, baadhi yake vikiwa ni:

- age: umri kwa miaka
- bmi: fahirisi ya uzito wa mwili
- bp: wastani wa shinikizo la damu
- s1 tc: seli T (aina ya seli nyeupe za damu)

✅ Seti hii ya data inajumuisha dhana ya 'jinsia' kama kigeu cha sifa ambacho ni muhimu katika utafiti wa kisukari. Seti nyingi za data za kimatibabu hujumuisha aina hii ya uainishaji wa jozi. Tafakari kidogo jinsi uainishaji kama huu unavyoweza kuwatenga baadhi ya watu katika jamii na kuwanyima matibabu.

Sasa, pakia data za X na y.

> 🎓 Kumbuka, huu ni ujifunzaji unaosimamiwa, na tunahitaji lengo lililopewa jina la 'y'.

Katika kisanduku kipya cha msimbo, pakia seti ya data ya kisukari kwa kuita `load_diabetes()`. Ingizo la `return_X_y=True` linaashiria kwamba `X` zitakuwa matriksi ya data, na `y` itakuwa lengo la urejeshaji.

1. Ongeza baadhi ya amri za kuchapisha ili kuonyesha umbo la matriksi ya data na kipengele chake cha kwanza:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Unachopata kama jibu ni tuple. Unachofanya ni kuhusisha thamani mbili za kwanza za tuple na `X` na `y` mtawalia. Jifunze zaidi [kuhusu tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Tafakari kidogo kuhusu uhusiano kati ya data na lengo la urejeshaji. Urejeshaji wa mstari hutabiri uhusiano kati ya sifa X na kigeu lengwa y. Je, unaweza kupata [lengo](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) la seti ya data ya kisukari katika nyaraka? Seti hii ya data inaonyesha nini, kutokana na lengo hilo?

2. Kisha, chagua sehemu ya seti hii ya data ya kuchora grafu kwa kuchagua safu wima ya 3 ya seti hiyo. Unaweza kufanya hivi kwa kutumia `:` kiendeshaji kuchagua safu mlalo zote, kisha uchague safu wima ya 3 kwa kutumia faharasa (2). Unaweza pia kubadilisha umbo la data kuwa matriksi ya 2D - kama inavyohitajika kwa kuchora grafu - kwa kutumia `reshape(n_rows, n_columns)`. Ikiwa kigezo kimoja ni -1, ukubwa wa kipimo husika huhesabiwa kiotomatiki.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Wakati wowote, chapisha data ili kukagua umbo lake.

3. Sasa kwa kuwa una data tayari kwa kuchora grafu, unaweza kuona kama mashine inaweza kusaidia kubaini mgawanyo wenye mantiki kati ya nambari katika seti hii ya data. Ili kufanya hivyo, unahitaji kugawanya data zote mbili (X) na lengo (y) katika seti za majaribio na mafunzo. Scikit-learn ina njia rahisi ya kufanya hivi; unaweza kugawanya data yako ya majaribio katika sehemu maalum.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Sasa uko tayari kufundisha modeli yako! Pakia modeli ya urejeshaji wa mstari na uifundishe kwa seti zako za mafunzo za X na y kwa kutumia `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` ni chaguo la kukokotoa utakaloona katika maktaba nyingi za ML kama vile TensorFlow

5. Kisha, tengeneza utabiri kwa kutumia data za majaribio, ukitumia chaguo la kukokotoa `predict()`. Hii itatumika kuchora mstari kati ya makundi ya data

    ```python
    y_pred = model.predict(X_test)
    ```

6. Sasa ni wakati wa kuonyesha data katika grafu. Matplotlib ni zana muhimu sana kwa kazi hii. Unda grafu ya vitone vya data zote za majaribio za X na y, kisha utumie utabiri kuchora mstari mahali panapofaa zaidi, kati ya makundi ya data ya modeli.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![grafu ya vitone inayoonyesha nukta za data kuhusu kisukari](../../../../translated_images/sw/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Tafakari kidogo kuhusu kinachoendelea hapa. Mstari ulionyooka unapita katikati ya vitone vingi vidogo vya data, lakini hasa unafanya nini? Je, unaona jinsi unavyoweza kutumia mstari huu kutabiri mahali ambapo nukta mpya ya data ambayo haijaonekana hapo awali inapaswa kuwekwa kulingana na mhimili wa y wa grafu? Jaribu kueleza kwa maneno matumizi halisi ya modeli hii.

Hongera, umeunda modeli yako ya kwanza ya urejeshaji wa mstari, umetumia modeli hiyo kufanya utabiri, na umeuonyesha kwenye grafu!

---
## 🚀Changamoto

Chora grafu ya kigeu tofauti kutoka kwenye seti hii ya data. Dokezo: hariri mstari huu: `X = X[:,2]`. Kwa kuzingatia lengo la seti hii ya data, unaweza kugundua nini kuhusu maendeleo ya kisukari kama ugonjwa?
## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Kagua na ujifunze mwenyewe

Katika mafunzo haya, ulitumia urejeshaji rahisi wa mstari badala ya urejeshaji wa mstari usiobadilika mmoja au wa vigeu vingi. Soma kidogo kuhusu tofauti kati ya mbinu hizi, au tazama [video hii](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Soma zaidi kuhusu dhana ya uchanganuzi wa regresha na ufikirie ni aina gani za maswali zinazoweza kujibiwa kwa mbinu hii. Fuata [mafunzo](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) haya ili kuimarisha uelewa wako.

## Zoezi

[Seti tofauti ya data](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->