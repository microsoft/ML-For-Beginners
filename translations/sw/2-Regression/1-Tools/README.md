# Anza kutumia Python na Scikit-learn kwa miundo ya urejeshi

![Muhtasari wa urejeshi katika mchoro wa nukuu](../../../../translated_images/sw/ml-regression.4e4f70e3b3ed446e.webp)

> Mchoro wa nukuu umetengenezwa na [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Jaribio la kabla ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Somo hili linapatikana katika R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Utangulizi

Katika masomo haya manne, utajifunza jinsi ya kuunda miundo ya urejeshi. Hivi hutumika kwa nini tutajadili baada ya muda mfupi. Lakini kabla ya kufanya chochote, hakikisha kuwa una zana zinazofaa ili kuanza mchakato!

Katika somo hili, utajifunza jinsi ya:

- Kusanidi kompyuta yako kwa ajili ya kazi za ujifunzaji wa mashine za ndani.
- Kutumia Jupyter Notebooks.
- Kutumia Scikit-learn, ikijumuisha usakinishaji wake.
- Kuchunguza urejeshi wa mstari kwa zoezi la vitendo.

## Usakinishaji na usanidi

[![ML kwa wanaoanza - Sanidi zana zako ili uwe tayari kuunda miundo ya Ujifunzaji wa Mashine](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha jinsi ya kusanidi kompyuta yako kwa ajili ya ML.

1. **Sakinisha Python**. Hakikisha kwamba [Python](https://www.python.org/downloads/) imesakinishwa kwenye kompyuta yako. Utatumia Python kwa kazi nyingi za sayansi ya data na ujifunzaji wa mashine. Mifumo mingi ya kompyuta tayari ina usakinishaji wa Python. Ili kupata mwongozo wa usanidi, fuata [mafunzo ya Python ya Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   Hata hivyo, baadhi ya matumizi ya Python yanahitaji toleo moja la programu, ilhali mengine yanahitaji toleo tofauti. Kwa sababu hii, ni vyema kufanya kazi ndani ya [mazingira pepe](https://docs.python.org/3/library/venv.html).

2. **Sakinisha Visual Studio Code**. Hakikisha kuwa Visual Studio Code imesakinishwa kwenye kompyuta yako. Fuata maagizo haya ili [kusakinisha Visual Studio Code](https://code.visualstudio.com/) kwa usakinishaji wa kawaida. Katika kozi hii utatumia Python ndani ya Visual Studio Code, kwa hivyo huenda ukataka kujifunza jinsi ya [kutumia Python ndani ya Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Jizoeshe kutumia Python kwa kupitia mkusanyiko huu wa [moduli za kujifunza](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Sanidi Python kwa kutumia Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Bofya picha iliyo hapo juu ili kutazama video: kutumia Python ndani ya VS Code.

3. **Sakinisha Scikit-learn**, kwa kufuata [maagizo haya](https://scikit-learn.org/stable/install.html). Kwa kuwa unahitaji kuhakikisha unatumia Python 3, inashauriwa utumie mazingira pepe. Kumbuka, ukisakinisha maktaba hii kwenye Mac ya M1, kuna maagizo maalum kwenye ukurasa uliounganishwa hapo juu.

1. **Sakinisha Jupyter Notebook**. Utahitaji [kusakinisha kifurushi cha Jupyter](https://pypi.org/project/jupyter/).

## Mazingira yako ya uandishi wa ML

Utatumia **notebooks** kuandika msimbo wako wa Python na kuunda miundo ya ujifunzaji wa mashine. Aina hii ya faili ni zana inayotumiwa sana na wanasayansi wa data, na inaweza kutambuliwa kwa kiambishi tamati au kiendelezi chake `.ipynb`.

Notebooks ni mazingira shirikishi yanayomwezesha msanidi programu kuandika msimbo, kuongeza maelezo na kuandika nyaraka kuhusu msimbo. Hili husaidia sana katika miradi ya majaribio au inayolenga utafiti.

[![ML kwa wanaoanza - Sanidi Jupyter Notebooks ili uanze kuunda miundo ya urejeshi](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha zoezi hili.

### Zoezi - fanya kazi na notebook

Katika folda hii, utapata faili _notebook.ipynb_.

1. Fungua _notebook.ipynb_ katika Visual Studio Code.

   Seva ya Jupyter itaanza huku Python 3+ ikiwa imewashwa. Utapata sehemu za notebook ambazo zinaweza kuwa `run`, vipande vya msimbo. Unaweza kutekeleza kizuizi cha msimbo kwa kuchagua ikoni inayofanana na kitufe cha kucheza.

1. Chagua `md` ikoni na uongeze kiasi kidogo cha markdown, kisha maandishi yafuatayo **# Karibu kwenye notebook yako**.

   Kisha, ongeza msimbo wa Python.

1. Andika **print('hello notebook')** kwenye kizuizi cha msimbo.
1. Chagua mshale ili kutekeleza msimbo.

   Unapaswa kuona kauli iliyochapishwa:

    ```output
    hello notebook
    ```

![VS Code ikiwa na notebook iliyofunguliwa](../../../../translated_images/sw/notebook.4a3ee31f396b8832.webp)

Unaweza kuchanganya msimbo wako na maoni ili kuweka kumbukumbu binafsi kwenye notebook.

✅ Tafakari kwa dakika moja kuhusu tofauti kati ya mazingira ya kazi ya msanidi wa wavuti na yale ya mwanasayansi wa data.

## Anza kutumia Scikit-learn

Sasa kwa kuwa Python imesanidiwa katika mazingira yako ya ndani, na umezoea Jupyter Notebooks, hebu tujizoeshe vivyo hivyo kutumia Scikit-learn (itamkayo `sci` kama vile `science`). Scikit-learn hutoa [API pana](https://scikit-learn.org/stable/modules/classes.html#api-ref) ya kukusaidia kutekeleza kazi za ML.

Kulingana na [tovuti yao](https://scikit-learn.org/stable/getting_started.html), "Scikit-learn ni maktaba huria ya ujifunzaji wa mashine inayosaidia ujifunzaji unaosimamiwa na usiosimamiwa. Pia hutoa zana mbalimbali za kufitisha miundo, kuchakata data mapema, kuchagua na kutathmini miundo, pamoja na huduma nyingine nyingi."

Katika kozi hii, utatumia Scikit-learn na zana nyingine kuunda miundo ya ujifunzaji wa mashine kwa ajili ya kutekeleza kazi tunazoziita 'ujifunzaji wa mashine wa jadi'. Tumeamua kwa makusudi kutojumuisha mitandao ya neva na ujifunzaji wa kina, kwani mada hizo zitafundishwa vizuri zaidi katika mtaala wetu ujao wa 'AI kwa Wanaoanza'.

Scikit-learn hurahisisha kuunda miundo na kuitathmini kwa matumizi. Inalenga hasa kutumia data za nambari na ina seti kadhaa za data zilizotayarishwa tayari ambazo zinaweza kutumiwa kama zana za kujifunzia. Pia inajumuisha miundo iliyoundwa tayari ambayo wanafunzi wanaweza kujaribu. Hebu tuchunguze mchakato wa kupakia data iliyofungashwa mapema na kutumia kitathmini kilichojengewa ndani ili kuunda modeli yako ya kwanza ya ML kwa kutumia Scikit-learn na data za msingi.

## Zoezi - notebook yako ya kwanza ya Scikit-learn

> Mafunzo haya yamechochewa na [mfano wa urejeshi wa mstari](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) kwenye tovuti ya Scikit-learn.


[![ML kwa wanaoanza - Mradi wako wa Kwanza wa Urejeshi wa Mstari katika Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Bofya picha iliyo hapo juu ili kutazama video fupi inayoonyesha zoezi hili.

Katika faili ya _notebook.ipynb_ inayohusishwa na somo hili, futa visanduku vyote kwa kubofya ikoni ya 'pipa la taka'.

Katika sehemu hii, utafanya kazi na seti ndogo ya data kuhusu kisukari iliyojumuishwa ndani ya Scikit-learn kwa madhumuni ya kujifunzia. Fikiria kuwa ungependa kupima tiba kwa wagonjwa wenye kisukari. Miundo ya Ujifunzaji wa Mashine inaweza kukusaidia kubaini ni wagonjwa gani ambao huenda wakanufaika zaidi na tiba hiyo, kwa kuzingatia mchanganyiko wa viambajengo. Hata modeli ya msingi sana ya urejeshi, ikionyeshwa kwenye grafu, inaweza kuonyesha taarifa kuhusu viambajengo ambazo zingekusaidia kupanga majaribio yako ya kliniki ya kinadharia.

✅ Kuna aina nyingi za mbinu za urejeshi, na uchaguzi wako unategemea jibu unalotafuta. Ikiwa unataka kutabiri urefu unaowezekana wa mtu wa umri fulani, ungetumia urejeshi wa mstari, kwa kuwa unatafuta **thamani ya nambari**. Ikiwa ungependa kubaini kama aina fulani ya vyakula inapaswa kuhesabiwa kuwa ya walaji mboga pekee au la, unatafuta **uainishaji wa kategoria** kwa hivyo ungetumia urejeshi wa logistiki. Utajifunza zaidi kuhusu urejeshi wa logistiki baadaye. Tafakari kidogo kuhusu maswali unayoweza kuuliza kutokana na data, na ni ipi kati ya mbinu hizi ingefaa zaidi.

Tuanze kazi hii.

### Ingiza maktaba

Kwa kazi hii tutaingiza baadhi ya maktaba:

- **matplotlib**. Ni [zana muhimu ya kuchora grafu](https://matplotlib.org/) na tutaitumia kuunda grafu ya mstari.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) ni maktaba muhimu ya kushughulikia data za nambari katika Python.
- **sklearn**. Hii ni maktaba ya [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) .

Ingiza baadhi ya maktaba zitakazokusaidia kutekeleza kazi zako.

1. Ongeza maagizo ya uingizaji kwa kuandika msimbo ufuatao:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   Hapo juu unaingiza `matplotlib`, `numpy` na unaingiza `datasets`, `linear_model` na `model_selection` kutoka `sklearn`. `model_selection` hutumika kugawanya data katika seti za mafunzo na majaribio.

### Seti ya data ya kisukari

Seti ya data iliyojengewa ndani ya [kisukari](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) ina sampuli 442 za data kuhusu kisukari, zenye vigeu 10 vya sifa, baadhi yazo ni:

- age: umri kwa miaka
- bmi: faharasa ya uzito wa mwili
- bp: wastani wa shinikizo la damu
- s1 tc: seli T (aina ya chembechembe nyeupe za damu)

✅ Seti hii ya data inajumuisha dhana ya 'jinsia' kama kigeu cha sifa ambacho ni muhimu katika utafiti kuhusu kisukari. Seti nyingi za data za kitabibu hujumuisha uainishaji wa aina hii wa makundi mawili. Tafakari kidogo kuhusu jinsi uainishaji kama huu unavyoweza kuwatenga baadhi ya watu katika jamii na kuwanyima matibabu.

Sasa, pakia data za X na y.

> 🎓 Kumbuka, huu ni ujifunzaji unaosimamiwa, na tunahitaji lengwa lililopewa jina la 'y'.

Katika kisanduku kipya cha msimbo, pakia seti ya data ya kisukari kwa kuita `load_diabetes()`. Ingizo `return_X_y=True` huashiria kwamba `X` itakuwa matriki ya data, na `y` itakuwa kigezo lengwa cha urejeshi.

1. Ongeza baadhi ya amri za print ili kuonyesha umbo la matriki ya data na kipengele chake cha kwanza:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Unachopata kama jibu ni tuple. Unachofanya ni kugawa thamani mbili za kwanza za tuple hiyo kwa `X` na `y` mtawalia. Pata maelezo zaidi [kuhusu tuple](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Tafakari kidogo kuhusu uhusiano kati ya data na kigezo lengwa cha urejeshi. Urejeshi wa mstari hutabiri uhusiano kati ya sifa X na kigeu lengwa y. Je, unaweza kupata [lengwa](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) la seti ya data ya kisukari kwenye nyaraka? Seti hii ya data inaonyesha nini, kwa kuzingatia lengwa hilo?

2. Kisha, chagua sehemu ya seti hii ya data ili kuchora grafu kwa kuchagua safu wima ya 3 ya seti hiyo. Unaweza kufanya hivyo kwa kutumia opereta ya `:` kuchagua safu mlalo zote, kisha kuchagua safu wima ya 3 kwa kutumia faharasa (2). Unaweza pia kubadilisha umbo la data kuwa safu ya 2D - kama inavyohitajika kwa kuchora grafu - kwa kutumia `reshape(n_rows, n_columns)`. Ikiwa mojawapo ya vigezo ni -1, kipimo husika huhesabiwa kiotomatiki.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Wakati wowote, chapisha data ili kuangalia umbo lake.

3. Sasa kwa kuwa data iko tayari kuchorwa kwenye grafu, unaweza kuona kama mashine inaweza kusaidia kubaini mgawanyo wenye mantiki kati ya nambari katika seti hii ya data. Ili kufanya hivyo, unahitaji kugawa data (X) na lengwa (y) katika seti za majaribio na mafunzo. Scikit-learn ina njia rahisi ya kufanya hivyo; unaweza kugawa data yako ya majaribio katika sehemu fulani.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Sasa uko tayari kufunza modeli yako! Pakia modeli ya urejeshi wa mstari na uifunze kwa kutumia seti zako za mafunzo za X na y kwa kutumia `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` ni chaguo la kukokotoa utakaloona katika maktaba nyingi za ML kama vile TensorFlow

5. Kisha, unda utabiri kwa kutumia data ya majaribio, kwa kutumia chaguo la kukokotoa `predict()`. Hii itatumika kuchora mstari kati ya makundi ya data

    ```python
    y_pred = model.predict(X_test)
    ```

6. Sasa ni wakati wa kuonyesha data kwenye grafu. Matplotlib ni zana muhimu sana kwa kazi hii. Unda grafu ya mtawanyiko ya data zote za majaribio za X na y, kisha utumie utabiri kuchora mstari mahali panapofaa zaidi, kati ya makundi ya data ya modeli.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![grafu ya mtawanyiko inayoonyesha nukta za data kuhusu kisukari](../../../../translated_images/sw/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Tafakari kidogo kuhusu kinachoendelea hapa. Mstari ulionyooka unapita katikati ya nukta nyingi ndogo za data, lakini hasa unafanya nini? Je, unaona jinsi unavyoweza kutumia mstari huu kutabiri mahali ambapo nukta mpya ya data ambayo haijaonekana inapaswa kuwekwa kuhusiana na mhimili wa y wa grafu? Jaribu kueleza kwa maneno matumizi ya vitendo ya modeli hii.

Hongera, umeunda modeli yako ya kwanza ya urejeshi wa mstari, umetumia kufanya utabiri na kuuonyesha kwenye grafu!

---
## 🚀Changamoto

Chora kigeu tofauti kutoka kwenye seti hii ya data. Dokezo: hariri mstari huu: `X = X[:,2]`. Kwa kuzingatia lengwa la seti hii ya data, unaweza kubaini nini kuhusu jinsi ugonjwa wa kisukari unavyoendelea?
## [Jaribio la baada ya somo](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Marudio na Kujisomea

Katika mafunzo haya, ulifanya kazi na urejeshi rahisi wa mstari, badala ya urejeshi wa mstari wa kigeu kimoja au wa vigeu vingi. Soma kidogo kuhusu tofauti kati ya mbinu hizi, au tazama [video hii](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Soma zaidi kuhusu dhana ya urejeshi na ufikirie ni aina gani za maswali yanayoweza kujibiwa kwa mbinu hii. Pitia [mafunzo haya](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) ili kuimarisha uelewa wako.

## Zoezi

[Seti tofauti ya data](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->