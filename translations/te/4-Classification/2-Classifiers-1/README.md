# వంటకాల వర్గీకరణ నమూనాలు 1

ఈ పాఠంలో, వంటకాల గురించి సమతుల్యమైన, శుభ్రమైన డేటాతో నిండిన గత పాఠంలో మీరు సేవ్ చేసిన డేటాసెట్‌ను ఉపయోగిస్తారు.

ఈ డేటాసెట్‌ను వివిధ వర్గీకరణ నమూనాలతో ఉపయోగించి _పదార్థాల సమూహం ఆధారంగా ఇచ్చిన జాతీయ వంటకాన్ని అంచనా వేస్తారు_. ఇలా చేస్తూ, వర్గీకరణ పనుల కోసం అల్గారిథమ్‌లను ఉపయోగించగల కొన్ని మార్గాల గురించి మరింత తెలుసుకుంటారు.

## [పాఠానికి ముందు క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# సన్నాహం

మీరు పూర్తి చేశారని భావిస్తే [పాఠం 1](../1-Introduction/README.md), తప్పకుండా _cleaned_cuisines.csv_ ఫైల్ ఈ నాలుగు పాఠాల మూల `/data` ఫోల్డర్‌లో ఉందని నిర్ధారించుకోండి.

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
  

1. ఇప్పుడు మరికొన్ని లైబ్రరీలను దిగుమతి చేసుకోండి:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. శిక్షణ కోసం X మరియు y కోఆర్డినేట్‌లను రెండు డేటాఫ్రేమ్‌లుగా విభజించండి. `cuisine` లేబుళ్ల డేటాఫ్రేమ్‌గా ఉండవచ్చు:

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

1. ఆ `Unnamed: 0` కాలమ్‌ను, అలాగే `cuisine` కాలమ్‌ను తొలగించి, దానికి `drop()`అని పేరు పెట్టండి. మిగిలిన డేటాను శిక్షణకు ఉపయోగించగల ఫీచర్‌లుగా సేవ్ చేయండి:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    మీ ఫీచర్‌లు ఇలా కనిపిస్తాయి:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ఇప్పుడు మీ నమూనాకు శిక్షణ ఇవ్వడానికి మీరు సిద్ధంగా ఉన్నారు!

## మీ వర్గీకరణ నమూనాను ఎంచుకోవడం

ఇప్పుడు మీ డేటా శుభ్రంగా, శిక్షణకు సిద్ధంగా ఉంది కాబట్టి, ఈ పని కోసం ఏ అల్గారిథమ్‌ను ఉపయోగించాలో నిర్ణయించాలి. 

Scikit-learn వర్గీకరణను పర్యవేక్షిత అభ్యాసం కింద వర్గీకరిస్తుంది. ఆ విభాగంలో, వర్గీకరించడానికి అనేక మార్గాలు కనిపిస్తాయి. [వైవిధ్యం](https://scikit-learn.org/stable/supervised_learning.html) మొదటి చూపులో చాలా గందరగోళంగా అనిపించవచ్చు. కింది పద్ధతులన్నింటిలోనూ వర్గీకరణ సాంకేతికతలు ఉన్నాయి:

- సరళ నమూనాలు
- సపోర్ట్ వెక్టర్ మెషీన్‌లు
- స్టోకాస్టిక్ గ్రేడియెంట్ డిసెంట్
- సమీప పొరుగువారు
- గౌసియన్ ప్రక్రియలు
- నిర్ణయ వృక్షాలు
- సమిష్టి పద్ధతులు (ఓటింగ్ క్లాసిఫైయర్)
- బహుళ-తరగతి మరియు బహుళ-అవుట్‌పుట్ అల్గారిథమ్‌లు (బహుళ-తరగతి మరియు బహుళ-లేబుల్ వర్గీకరణ, బహుళ-తరగతి-బహుళ-అవుట్‌పుట్ వర్గీకరణ)

> మీరు [డేటాను వర్గీకరించడానికి న్యూరల్ నెట్‌వర్క్‌లను కూడా ఉపయోగించవచ్చు](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), అయితే అది ఈ పాఠం పరిధికి వెలుపల ఉంటుంది.

### ఏ వర్గీకరణ నమూనాను ఎంచుకోవాలి?

అయితే, మీరు ఏ వర్గీకరణ నమూనాను ఎంచుకోవాలి? తరచుగా, కొన్ని నమూనాలను ప్రయత్నించి, మంచి ఫలితాన్ని ఇచ్చేదాన్ని ఎంచుకోవడం ఒక పరీక్షా మార్గం. Scikit-learn, రూపొందించిన డేటాసెట్‌పై [పక్కపక్కన పోలికను](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) అందిస్తుంది. ఇందులో KNeighbors, రెండు విధాల SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB మరియు QuadraticDiscrinationAnalysisలను పోల్చి, ఫలితాలను దృశ్యరూపంలో చూపిస్తుంది: 

![వర్గీకరణ నమూనాల పోలిక](../../../../translated_images/te/comparison.edfab56193a85e7f.webp)
> Scikit-learn డాక్యుమెంటేషన్‌లో రూపొందించిన ప్లాట్‌లు

> AutoML ఈ పోలికలను క్లౌడ్‌లో నిర్వహించడం ద్వారా సమస్యను చక్కగా పరిష్కరిస్తుంది; మీ డేటాకు ఉత్తమమైన అల్గారిథమ్‌ను ఎంచుకోవడానికి ఇది వీలు కల్పిస్తుంది. దీన్ని ప్రయత్నించండి [ఇక్కడ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### మరింత మెరుగైన విధానం

అయితే, యాదృచ్ఛికంగా అంచనా వేయడం కంటే, డౌన్‌లోడ్ చేసుకోగల ఈ [ML చీట్ షీట్](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)లోని ఆలోచనలను అనుసరించడం మంచి మార్గం. ఇక్కడ, మన బహుళ-తరగతి సమస్యకు కొన్ని ఎంపికలు ఉన్నాయని తెలుసుకుంటాం:

![బహుళ-తరగతి సమస్యల కోసం చీట్‌షీట్](../../../../translated_images/te/cheatsheet.07a475ea444d2223.webp)
> బహుళ-తరగతి వర్గీకరణ ఎంపికలను వివరించే Microsoft యొక్క Algorithm Cheat Sheet లోని ఒక భాగం

✅ ఈ చీట్‌షీట్‌ను డౌన్‌లోడ్ చేసి, ప్రింట్ తీసి, మీ గోడకు తగిలించండి!

### విశ్లేషణ

మనకున్న పరిమితులను దృష్టిలో ఉంచుకుని, వేర్వేరు విధానాల గురించి తర్కించి చూడగలమో చూద్దాం:

- **న్యూరల్ నెట్‌వర్క్‌లు చాలా భారమైనవి**. మన దగ్గర శుభ్రమైనదైనా పరిమితమైన డేటాసెట్ ఉంది; అంతేకాకుండా, నోట్‌బుక్‌ల ద్వారా శిక్షణను స్థానికంగా నిర్వహిస్తున్నాం. కాబట్టి, ఈ పనికి న్యూరల్ నెట్‌వర్క్‌లు చాలా భారమైనవి.
- **రెండు-తరగతుల వర్గీకరణ నమూనా వద్దు**. మనం రెండు-తరగతుల వర్గీకరణ నమూనాను ఉపయోగించడం లేదు కాబట్టి, one-vs-all ఎంపికను పక్కన పెడతాం. 
- **నిర్ణయ వృక్షం లేదా లాజిస్టిక్ రిగ్రెషన్ పనిచేయవచ్చు**. నిర్ణయ వృక్షం పనిచేయవచ్చు; లేదా బహుళ-తరగతి డేటా కోసం లాజిస్టిక్ రిగ్రెషన్‌ను ఉపయోగించవచ్చు. 
- **బహుళ-తరగతి బూస్టెడ్ నిర్ణయ వృక్షాలు వేరే సమస్యను పరిష్కరిస్తాయి**. బహుళ-తరగతి బూస్టెడ్ నిర్ణయ వృక్షం, ర్యాంకింగ్‌లను రూపొందించేందుకు ఉద్దేశించిన పనుల వంటి నాన్‌పారామెట్రిక్ పనులకు అత్యంత అనుకూలం. అందువల్ల, అది మనకు ఉపయోగపడదు.

### Scikit-learn ఉపయోగించడం 

మన డేటాను విశ్లేషించడానికి Scikit-learnను ఉపయోగిస్తాం. అయితే, Scikit-learnలో లాజిస్టిక్ రిగ్రెషన్‌ను ఉపయోగించడానికి అనేక మార్గాలున్నాయి. పంపించాల్సిన [పారామీటర్‌లను](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

ప్రాథమికంగా, మనం పేర్కొనాల్సిన రెండు ముఖ్యమైన పారామీటర్‌లు ఉన్నాయి - `multi_class` మరియు `solver` - Scikit-learnను లాజిస్టిక్ రిగ్రెషన్ నిర్వహించమని అడిగేటప్పుడు. ఆ `multi_class` విలువ నిర్దిష్ట ప్రవర్తనను వర్తింపజేస్తుంది. ఏ అల్గారిథమ్‌ను ఉపయోగించాలో solver విలువ నిర్ణయిస్తుంది. అన్ని solversనూ అన్ని `multi_class` విలువలతో జత చేయలేం.

డాక్యుమెంటేషన్ ప్రకారం, బహుళ-తరగతి సందర్భంలో, శిక్షణ అల్గారిథమ్:

- **one-vs-rest (OvR) పద్ధతిని ఉపయోగిస్తుంది**, ఒకవేళ `multi_class` ఎంపికను ఈ విధంగా సెట్ చేస్తే `ovr`
- **క్రాస్-ఎంట్రపీ నష్టాన్ని ఉపయోగిస్తుంది**, ఒకవేళ `multi_class` ఎంపికను ఈ విధంగా సెట్ చేస్తే `multinomial`. (ప్రస్తుతం, `multinomial` ఎంపికకు ‘lbfgs’, ‘sag’, ‘saga’ మరియు ‘newton-cg’ solvers మాత్రమే మద్దతు ఇస్తాయి.)"

> 🎓 ఇక్కడి 'scheme' 'ovr' (one-vs-rest) 'multinomial'లో ఏదో ఒకటి కావచ్చు. లాజిస్టిక్ రిగ్రెషన్ నిజానికి బైనరీ వర్గీకరణకు మద్దతు ఇచ్చేలా రూపొందించబడినందున, ఈ పద్ధతులు బహుళ-తరగతి వర్గీకరణ పనులను మరింత మెరుగ్గా నిర్వహించడానికి వీలు కల్పిస్తాయి. [మూలం](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver'ను "ఆప్టిమైజేషన్ సమస్యలో ఉపయోగించాల్సిన అల్గారిథమ్"గా నిర్వచించారు. [మూలం](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

వేర్వేరు రకాల డేటా నిర్మాణాల వల్ల ఎదురయ్యే విభిన్న సవాళ్లను solvers ఎలా నిర్వహిస్తాయో వివరించడానికి Scikit-learn ఈ పట్టికను అందిస్తుంది:

![solvers](../../../../translated_images/te/solvers.5fc648618529e627.webp)

## వ్యాయామం - డేటాను విభజించండి

మునుపటి పాఠంలో లాజిస్టిక్ రిగ్రెషన్ గురించి ఇటీవల నేర్చుకున్నందున, మన మొదటి శిక్షణా ప్రయత్నం కోసం దానిపై దృష్టి పెట్టవచ్చు.
దీనిని పిలవడం ద్వారా మీ డేటాను శిక్షణ మరియు పరీక్షా సమూహాలుగా విభజించండి `train_test_split()`:

```python
X_train, X_test, y_train, y_test = train_test_split(cuisines_feature_df, cuisines_label_df, test_size=0.3)
```

## వ్యాయామం - లాజిస్టిక్ రిగ్రెషన్‌ను వర్తింపజేయండి

మీరు బహుళ-తరగతి సందర్భాన్ని ఉపయోగిస్తున్నందున, ఏ _పద్ధతిని_ ఉపయోగించాలో, ఏ _solverను_ సెట్ చేయాలో ఎంచుకోవాలి. బహుళ-తరగతి సెట్టింగ్‌తో LogisticRegressionను, అలాగే **liblinear** solverను ఉపయోగించి శిక్షణ ఇవ్వండి.

1. దీనితో లాజిస్టిక్ రిగ్రెషన్‌ను రూపొందించండి multi_class దీనికి సెట్ చేయండి `ovr` మరియు solverను దీనికి సెట్ చేయండి `liblinear`:

    ```python
    lr = LogisticRegression(multi_class='ovr',solver='liblinear')
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    దీని వంటి వేరే solverను ప్రయత్నించండి `lbfgs`, ఇది తరచుగా డిఫాల్ట్‌గా సెట్ చేయబడుతుంది

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The accuracy is good at over **80%**!

1. ఒక డేటా వరుసను పరీక్షించడం ద్వారా ఈ మోడల్ ఎలా పనిచేస్తుందో చూడవచ్చు (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ఫలితం ఇలా ప్రదర్శించబడుతుంది:

   ```output
   ingredients: Index(['cilantro', 'onion', 'pea', 'potato', 'tomato', 'vegetable_oil'], dtype='object')
   cuisine: indian
   ```

   ✅ వేరే వరుస సంఖ్యను ప్రయత్నించి, ఫలితాలను తనిఖీ చేయండి

1. మరింత లోతుగా పరిశీలించడానికి, ఈ అంచనా ఎంత ఖచ్చితమైనదో తనిఖీ చేయవచ్చు:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ఫలితం ఇలా ప్రదర్శించబడుతుంది — మంచి సంభావ్యతతో భారతీయ వంటకాలే దీని ఉత్తమ అంచనా:

    |          |        0 |
    | -------: | -------: |
    |   indian | 0.715851 |
    |  chinese | 0.229475 |
    | japanese | 0.029763 |
    |   korean | 0.017277 |
    |     thai | 0.007634 |

    ✅ Can you explain why the model is pretty sure this is an Indian cuisine?

1. రిగ్రెషన్ పాఠాల్లో చేసినట్లుగా, వర్గీకరణ నివేదికను ప్రదర్శించి మరింత వివరాలు పొందండి:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ఖచ్చితత్వం | రీకాల్ | F1 స్కోరు | నమూనాల సంఖ్య |
    | ------------ | --------- | ------ | -------- | ------- |
    | చైనీస్      | 0.73      | 0.71   | 0.72     | 229     |
    | భారతీయ       | 0.91      | 0.93   | 0.92     | 254     |
    | జపనీస్     | 0.70      | 0.75   | 0.72     | 220     |
    | కొరియన్       | 0.86      | 0.76   | 0.81     | 242     |
    | థాయ్         | 0.79      | 0.85   | 0.82     | 254     |
    | ఖచ్చితత్వం     |           |        | 0.80     | 1199    |
    | మాక్రో సగటు    | 0.80      | 0.80   | 0.80     | 1199    |
    | వెయిటెడ్ సగటు | 0.80      | 0.80   | 0.80     | 1199    |

## 🚀 సవాలు

ఈ పాఠంలో, పదార్థాల శ్రేణి ఆధారంగా జాతీయ వంటకాలను అంచనా వేయగల మెషీన్ లెర్నింగ్ మోడల్‌ను రూపొందించడానికి మీరు శుద్ధి చేసిన డేటాను ఉపయోగించారు. డేటాను వర్గీకరించడానికి Scikit-learn అందించే అనేక ఎంపికలను చదవడానికి కొంత సమయం కేటాయించండి. తెర వెనుక ఏమి జరుగుతుందో అర్థం చేసుకోవడానికి 'solver' అనే భావనను మరింత లోతుగా పరిశీలించండి.

## [పాఠం అనంతర క్విజ్](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## పునర్విమర్శ & స్వయంఅధ్యయనం

లాజిస్టిక్ రిగ్రెషన్ వెనుక ఉన్న గణితాన్ని గురించి మరింతగా తెలుసుకోండి [ఈ పాఠంలో](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## అసైన్‌మెంట్ 

[సాల్వర్‌లను అధ్యయనం చేయండి](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->