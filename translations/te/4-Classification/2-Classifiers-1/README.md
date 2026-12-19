# వంటకాల వర్గీకరణ 1

ఈ పాఠంలో, వంటకాల గురించి శుభ్రమైన, అసమతుల్య డేటాతో కూడిన గత పాఠంలో మీరు సేవ్ చేసిన డేటాసెట్‌ను ఉపయోగిస్తారు.

ఈ డేటాసెట్‌ను వివిధ వర్గీకరణ అల్గారిథమ్‌లతో ఉపయోగించి _పదార్థాల సమూహం ఆధారంగా ఇచ్చిన జాతీయ వంటకాన్ని అంచనా వేయడం_. అలా చేస్తూ, వర్గీకరణ పనుల కోసం అల్గారిథమ్‌లను ఉపయోగించే కొన్ని మార్గాల గురించి మరింత నేర్చుకుంటారు.

## [ఉపన్యాసానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# సన్నద్ధత

మీరు పూర్తి చేశారని భావిస్తే [పాఠం 1](../1-Introduction/README.md), ఒక _శుభ్రపరిచిన_cuisines.csv_ ఫైల్ రూట్ `/data` ఈ నాలుగు పాఠాల ఫోల్డర్‌లో ఉందని నిర్ధారించుకోండి.

## వ్యాయామం - జాతీయ వంటకాన్ని అంచనా వేయండి

1. ఈ పాఠంలోని _notebook.ipynb_ ఫోల్డర్‌లో పని చేస్తూ, ఆ ఫైల్‌తో పాటు Pandas లైబ్రరీని దిగుమతి చేసుకోండి:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    డేటా ఇలా కనిపిస్తుంది:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ఇప్పుడు, మరికొన్ని లైబ్రరీలను దిగుమతి చేసుకోండి:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. శిక్షణ కోసం X, yలను రెండు డేటాఫ్రేమ్‌లుగా విభజించండి. `cuisine` లేబుళ్ల డేటాఫ్రేమ్‌గా ఉండవచ్చు:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ఇది ఇలా కనిపిస్తుంది:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ఆ `Unnamed: 0` నిలువు వరుసను, అలాగే `cuisine` నిలువు వరుసను తొలగించి, దానికి `drop()`. మిగిలిన డేటాను శిక్షణకు ఉపయోగించగల లక్షణాలుగా సేవ్ చేయండి:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    మీ లక్షణాలు ఇలా కనిపిస్తాయి:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ఇప్పుడు మీ మోడల్‌కు శిక్షణ ఇవ్వడానికి సిద్ధంగా ఉన్నారు!

## మీ వర్గీకరణ అల్గారిథమ్‌ను ఎంచుకోవడం

ఇప్పుడు మీ డేటా శుభ్రంగా, శిక్షణకు సిద్ధంగా ఉంది కాబట్టి, ఈ పనికి ఏ అల్గారిథమ్‌ను ఉపయోగించాలో నిర్ణయించాలి. 

Scikit-learn వర్గీకరణను పర్యవేక్షిత అభ్యాసం కింద వర్గీకరిస్తుంది; ఆ విభాగంలో వర్గీకరించడానికి అనేక మార్గాలు ఉన్నాయి. [వివిధ రకాల ఎంపికలు](https://scikit-learn.org/stable/supervised_learning.html) మొదటి చూపులో చాలా గందరగోళంగా అనిపిస్తాయి. కింది పద్ధతులన్నింటిలో వర్గీకరణ పద్ధతులు ఉన్నాయి:

- రేఖీయ నమూనాలు
- సపోర్ట్ వెక్టర్ మెషీన్లు
- స్టోకాస్టిక్ గ్రేడియంట్ డిసెంట్
- సమీప పొరుగువులు
- గాసియన్ ప్రక్రియలు
- నిర్ణయ వృక్షాలు
- సమిష్టి పద్ధతులు (ఓటింగ్ వర్గీకరణ అల్గారిథమ్)
- బహుళ-తరగతి మరియు బహుళ-అవుట్‌పుట్ అల్గారిథమ్‌లు (బహుళ-తరగతి మరియు బహుళ-లేబుల్ వర్గీకరణ, బహుళ-తరగతి-బహుళ-అవుట్‌పుట్ వర్గీకరణ)

> మీరు [డేటాను వర్గీకరించడానికి న్యూరల్ నెట్‌వర్క్‌లను](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)కూడా ఉపయోగించవచ్చు, కానీ అది ఈ పాఠం పరిధిలోకి రాదు.

### ఏ వర్గీకరణ అల్గారిథమ్‌ను ఎంచుకోవాలి?

అయితే, మీరు ఏ వర్గీకరణ అల్గారిథమ్‌ను ఎంచుకోవాలి? తరచుగా, అనేక అల్గారిథమ్‌లను పరీక్షించి, మంచి ఫలితాన్ని ఇచ్చేదాన్ని గుర్తించడం ఒక మార్గం. Scikit-learn సృష్టించిన డేటాసెట్‌పై [పక్కపక్కన పోలికను](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) అందిస్తుంది. ఇందులో KNeighbors, రెండు విధాలుగా SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB మరియు QuadraticDiscrinationAnalysisలను పోల్చి, ఫలితాలను దృశ్యరూపంలో చూపిస్తుంది: 

![వర్గీకరణ అల్గారిథమ్‌ల పోలిక](../../../../translated_images/te/comparison.edfab56193a85e7f.webp)
> Scikit-learn డాక్యుమెంటేషన్‌లో రూపొందించిన గ్రాఫ్‌లు

> AutoML ఈ పోలికలను క్లౌడ్‌లో అమలు చేసి, మీ డేటాకు ఉత్తమమైన అల్గారిథమ్‌ను ఎంచుకునేలా చేయడం ద్వారా ఈ సమస్యను చక్కగా పరిష్కరిస్తుంది. దీన్ని [ఇక్కడ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### మెరుగైన విధానం

అయితే, అంచనా వేస్తూ ప్రయత్నించడం కంటే, డౌన్‌లోడ్ చేసుకోగల ఈ [ML చీట్ షీట్‌లోని](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ఆలోచనలను అనుసరించడం మెరుగైన మార్గం. ఇక్కడ, మన బహుళ-తరగతి సమస్యకు కొన్ని ఎంపికలు ఉన్నాయని తెలుసుకుంటాం:

![బహుళ-తరగతి సమస్యల కోసం చీట్ షీట్](../../../../translated_images/te/cheatsheet.07a475ea444d2223.webp)
> బహుళ-తరగతి వర్గీకరణ ఎంపికలను వివరించే Microsoft Algorithm Cheat Sheet‌లోని ఒక విభాగం

✅ ఈ చీట్ షీట్‌ను డౌన్‌లోడ్ చేసి, ప్రింట్ తీసి, మీ గోడకు తగిలించండి!

### తర్కబద్ధంగా ఆలోచించడం

మనకున్న పరిమితులను దృష్టిలో ఉంచుకుని, వివిధ విధానాల గురించి తర్కబద్ధంగా ఆలోచించగలమో చూద్దాం:

- **న్యూరల్ నెట్‌వర్క్‌లు చాలా భారమైనవి**. మన దగ్గర శుభ్రమైనదే అయినా పరిమితమైన డేటాసెట్ ఉంది; అంతేకాక నోట్‌బుక్‌ల ద్వారా స్థానికంగా శిక్షణను అమలు చేస్తున్నాం. కాబట్టి ఈ పనికి న్యూరల్ నెట్‌వర్క్‌లు చాలా భారమైనవి.
- **రెండు-తరగతుల వర్గీకరణకు బహుళ-తరగతి వ్యూహం అవసరం**. ప్రతి వంటకాన్ని మిగిలిన అన్నింటితో పోల్చే బైనరీ వర్గీకరణ అల్గారిథమ్‌కు శిక్షణ ఇవ్వడానికి one-vs-rest పద్ధతిని ఉపయోగించవచ్చు.
- **నిర్ణయ వృక్షం లేదా లాజిస్టిక్ రిగ్రెషన్ పనిచేయవచ్చు**. నిర్ణయ వృక్షం పనిచేయవచ్చు; లేదా బహుళ-తరగతి డేటా కోసం లాజిస్టిక్ రిగ్రెషన్‌ను ఉపయోగించవచ్చు. 
- **బహుళ-తరగతి బూస్టెడ్ నిర్ణయ వృక్షాలు వేరే సమస్యను పరిష్కరిస్తాయి**. బహుళ-తరగతి బూస్టెడ్ నిర్ణయ వృక్షం, ర్యాంకింగ్‌లను రూపొందించేలా రూపొందించిన పనులు వంటి నాన్‌పారామెట్రిక్ పనులకు అత్యంత అనుకూలమైనది; కాబట్టి ఇది మనకు ఉపయోగపడదు.

### Scikit-learn ఉపయోగించడం 

మన డేటాను విశ్లేషించడానికి Scikit-learnను ఉపయోగిస్తాం. అయితే, Scikit-learnలో లాజిస్టిక్ రిగ్రెషన్‌ను ఉపయోగించడానికి అనేక మార్గాలు ఉన్నాయి. పంపించాల్సిన [పారామీటర్లను](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

మనం ఎంచుకోవాల్సింది బహుళ-తరగతి వ్యూహం మరియు ఒక `solver` Scikit-learnను లాజిస్టిక్ రిగ్రెషన్ చేయమని అడిగేటప్పుడు. మోడల్‌ను అమర్చడానికి ఏ అల్గారిథమ్‌ను ఉపయోగించాలో solver నిర్ణయిస్తుంది. ఈ `multi_class` పారామీటర్ Scikit-learn 1.5లో నిలిపివేయబడింది, ఆ తర్వాత పూర్తిగా తొలగించబడింది; అందువల్ల మనం `OneVsRestClassifier` one-vs-rest వ్యూహాన్ని స్పష్టంగా ఎంచుకోవడానికి ఉపయోగిస్తాం.

డాక్యుమెంటేషన్ ప్రకారం, బహుళ-తరగతి సందర్భంలో శిక్షణ అల్గారిథమ్:

- **one-vs-rest (OvR) పద్ధతిని ఉపయోగిస్తుంది** ఎప్పుడు `LogisticRegression` దీన్ని చుట్టి ఉపయోగిస్తారో [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). ఇది ప్రతి తరగతికి ఒక బైనరీ వర్గీకరణ అల్గారిథమ్‌కు శిక్షణ ఇస్తుంది; బైనరీ వర్గీకరణకు మాత్రమే మద్దతిచ్చే `liblinear` solverను ఉపయోగించడానికి వీలు కల్పిస్తుంది.
- **బహుళ-నామకరణ క్రాస్-ఎంట్రపీ నష్టాన్ని ఉపయోగిస్తుంది** ఎప్పుడు `LogisticRegression` దీనికి నేరుగా బహుళ-తరగతి వర్గీకరణకు మద్దతిచ్చే solverను ఉపయోగిస్తారో, ఉదాహరణకు `lbfgs`, `sag`, `saga`, లేదా `newton-cg`.

> 🎓 ఇక్కడ 'పద్ధతి' అంటే 'ovr' (one-vs-rest) లేదా 'multinomial' కావచ్చు. లాజిస్టిక్ రిగ్రెషన్ నిజానికి బైనరీ వర్గీకరణకు మద్దతు ఇవ్వడానికి రూపొందించబడింది కాబట్టి, బహుళ-తరగతి వర్గీకరణ పనులను మెరుగ్గా నిర్వహించడానికి ఈ పద్ధతులు సహాయపడతాయి. [మూలం](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver' అంటే "ఆప్టిమైజేషన్ సమస్యలో ఉపయోగించాల్సిన అల్గారిథమ్" అని నిర్వచించబడింది. [మూలం](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

వివిధ రకాల డేటా నిర్మాణాలు ఎదురుచూపే సవాళ్లను solvers ఎలా నిర్వహిస్తాయో వివరించడానికి Scikit-learn ఈ పట్టికను అందిస్తుంది:

![solvers](../../../../translated_images/te/solvers.5fc648618529e627.webp)

## వ్యాయామం - డేటాను విభజించండి

మీరు గత పాఠంలో లాజిస్టిక్ రిగ్రెషన్ గురించి ఇటీవలే నేర్చుకున్నందున, మొదటి శిక్షణ ప్రయత్నానికి దానిపై దృష్టి పెట్టవచ్చు.
మీ డేటాను శిక్షణ మరియు పరీక్ష సమూహాలుగా విభజించడానికి ఈ ఫంక్షన్‌ను కాల్ చేయండి `train_test_split()`, తరగతుల నిష్పత్తులను అలాగే ఉంచుతూ `stratify`. ఆపై SMOTEను శిక్షణ డేటాకు మాత్రమే వర్తింపజేయండి:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

పరీక్ష సమూహాన్ని ఎప్పుడూ మళ్లీ నమూనా చేయవద్దు: అందులో సహజమైన తరగతి పంపిణీతో కూడిన అసలు వంటకాలు మాత్రమే ఉండాలి. విభజించడానికి ముందు SMOTEను వర్తింపజేస్తే, శిక్షణ మరియు పరీక్ష సమూహాల మధ్య సమాచారం లీక్ అవుతుంది; దీంతో మూల్యాంకన స్కోర్లు కృత్రిమంగా పెరగవచ్చు.

## వ్యాయామం - లాజిస్టిక్ రిగ్రెషన్‌ను వర్తింపజేయండి

మీరు బహుళ-తరగతి సందర్భాన్ని ఉపయోగిస్తున్నందున, ఏ _పద్ధతిని_ ఉపయోగించాలో, ఏ _solverను_ సెట్ చేయాలో ఎంచుకోవాలి. LogisticRegressionను OneVsRestClassifierలో చుట్టి, శిక్షణ కోసం **liblinear** solverను ఉపయోగించండి.

1. solverను దీనికి సెట్ చేసి, one-vs-rest లాజిస్టిక్ రిగ్రెషన్‌ను సృష్టించండి `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ఇలాంటి మరో solverను ప్రయత్నించండి `lbfgs`, ఇది తరచుగా డిఫాల్ట్‌గా సెట్ చేయబడి ఉంటుంది

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. డేటాలోని ఒక వరుసను పరీక్షించి ఈ మోడల్ ఎలా పనిచేస్తుందో చూడవచ్చు (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ఫలితం ఇలా ముద్రించబడుతుంది:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ వేరే వరుస సంఖ్యను ప్రయత్నించి ఫలితాలను చూడండి

1. మరింత లోతుగా పరిశీలించడానికి, ఈ అంచనా ఎంత ఖచ్చితమైనదో తనిఖీ చేయవచ్చు:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ఫలితం ఇలా ముద్రించబడుతుంది — కొరియన్ వంటకమే దీనికి అత్యుత్తమ అంచనా, అలాగే మంచి సంభావ్యతతో:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. రిగ్రెషన్ పాఠాల్లో చేసినట్లుగా, వర్గీకరణ నివేదికను ముద్రించి మరిన్ని వివరాలు పొందండి:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ప్రెసిషన్ | రీకాల్ | F1-స్కోర్ | నమూనాల సంఖ్య |
    | ------------ | --------- | ------ | -------- | ------- |
    | చైనీస్      | 0.72      | 0.71   | 0.72     | 133     |
    | భారతీయ       | 0.92      | 0.95   | 0.94     | 179     |
    | జపనీస్     | 0.62      | 0.68   | 0.65     | 96      |
    | కొరియన్       | 0.85      | 0.77   | 0.81     | 240     |
    | థాయ్         | 0.70      | 0.77   | 0.73     | 87      |
    | ఖచ్చితత్వం     |           |        | 0.79     | 735     |
    | మాక్రో సగటు    | 0.76      | 0.78   | 0.77     | 735     |
    | వెయిటెడ్ సగటు | 0.80      | 0.79   | 0.79     | 735     |

## 🚀సవాలు

ఈ పాఠంలో, పదార్థాల వరుస ఆధారంగా ఒక దేశపు వంటకాన్ని అంచనా వేయగల మెషిన్ లెర్నింగ్ మోడల్‌ను రూపొందించడానికి మీ శుభ్రపరిచిన డేటాను ఉపయోగించారు. డేటాను వర్గీకరించడానికి Scikit-learn అందించే అనేక ఎంపికలను చదవడానికి కొంత సమయం కేటాయించండి. తెర వెనుక ఏమి జరుగుతుందో అర్థం చేసుకోవడానికి ‘solver’ అనే భావనను మరింత లోతుగా పరిశీలించండి.

## [పాఠం తర్వాతి క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## పునఃసమీక్ష మరియు స్వయంఅధ్యయనం

లాజిస్టిక్ రిగ్రెషన్ వెనుక ఉన్న గణితాన్ని మరింతగా తెలుసుకోండి [ఈ పాఠంలో](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## అసైన్‌మెంట్ 

[solvers గురించి అధ్యయనం చేయండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->