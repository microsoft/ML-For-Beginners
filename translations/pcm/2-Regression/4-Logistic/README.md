# Logistic regression fọ́rẹcast category

![Infographic wey show difference between logistic regression and linear regression](../../../../translated_images/pcm/linear-vs-logistic.ba180bf95e7ee667.webp)

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/15)

> ### [Dis lesson dey available for R!](../../../../2-Regression/4-Logistic/solution/R/lesson_4.html)

## Introduction

For dis final lesson about Regression, one of di basic _classic_ ML techniques, we go look Logistic Regression. You fit use dis technique find patterns wey go help predict binary categories. Dis candy na chocolate or e no be? Dis sickness dey spread or e no dey spread? Dis customer go choose dis product or e no go choose am? 

For dis lesson, you go learn:

- New library for data visualization
- Techniques for logistic regression

✅ Make your understanding of how to work with dis kind regression deep inside dis [Learn module](https://docs.microsoft.com/learn/modules/train-evaluate-classification-models?WT.mc_id=academic-77952-leestott)

## Wetin you need sabi before you start

Since we don work with pumpkin data, we don sabi am well reach to notice say one binary category dey wey we fit work with: `Color`.

Make we build logistic regression model to predict am, based on some variables, _wetin color one pumpkin fit be_ (orange 🎃 or white 👻).

> Why we dey talk about binary classification for lesson group about regression? Na only because of how we dey use language, as logistic regression [na really classification method](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), even though e dey based on linear method. Learn about other ways to classify data for di next lesson group.

## Define di question

For wetin we wan do, we go describe am as binary: 'White' or 'Not White'. Our dataset get 'striped' category too, but e no show many times, so we no go use am. Anyway, e go disappear once we remove null values from di dataset.

> 🎃 Small interesting fact: sometimes we dey call white pumpkins 'ghost' pumpkins. E no too easy to carve, so dem no popular like di orange ones, but dem fine well! So we fit also ask di question like dis: 'Ghost' or 'Not Ghost'. 👻

## About logistic regression

Logistic regression get some important differences from linear regression, wey you don learn about before.

[![ML for beginners - Understand Logistic Regression for Machine Learning Classification](https://img.youtube.com/vi/KpeCT6nEpBY/0.jpg)](https://youtu.be/KpeCT6nEpBY "ML for beginners - Understanding Logistic Regression for Machine Learning Classification")

> 🎥 Click di image above to watch short video wey give overview of logistic regression.

### Binary classification

Logistic regression no get di same features as linear regression. Di first one dey predict one binary category ("white or not white") but di second one fit predict values wey dey continue, for example, if we know where pumpkin come from and when dem harvest am, _how much e go increase for price_.

![Pumpkin classification model](../../../../translated_images/pcm/pumpkin-classifier.562771f104ad5436.webp)
> Infographic na by [Dasani Madipalli](https://twitter.com/dasani_decoded)

### Other classification types

Other types of logistic regression dey, including multinomial and ordinal:

- **Multinomial**, wey get more than one category - "Orange, White, and Striped".
- **Ordinal**, wey get categories wey dey in order; e useful if we wan arrange our results logically, like our pumpkins wey dey arranged by fixed sizes (mini,sm,med,lg,xl,xxl).

![Multinomial and ordinal regression](../../../../translated_images/pcm/multinomial-vs-ordinal.36701b4850e37d86.webp)

### Variables NO NEED make dem correlate

You remember how linear regression dey work better when variables correlate more? Logistic regression na di opposite - di variables no need align. Dis one fit work with dis data, wey get correlations wey no too strong.

### You need plenty clean data

Logistic regression go give more accurate results if you use more data; our small dataset no too good for dis work, so remember am.

[![ML for beginners - Data Analysis and Preparation for Logistic Regression](https://img.youtube.com/vi/B2X4H9vcXTs/0.jpg)](https://youtu.be/B2X4H9vcXTs "ML for beginners - Data Analysis and Preparation for Logistic Regression")

> 🎥 Click di image above to watch short video wey give overview of how to prepare data for linear regression

✅ Think about di kinds of data wey fit work well with logistic regression

## Exercise - arrange di data neatly

First, clean di data small: remove null values and choose only some columns:

1. Add dis code:

    ```python
  
    columns_to_select = ['City Name','Package','Variety', 'Origin','Item Size', 'Color']
    pumpkins = full_pumpkins.loc[:, columns_to_select]

    pumpkins = pumpkins.dropna()
    ```

    You fit always take quick look at your new dataframe:

    ```python
    pumpkins.info
    ```

### Visualization - categorical plot

By now, you don load di [starter notebook](./notebook.ipynb) with pumpkin data again and clean am so e go keep dataset wey get a few variables, including `Color`. Make we visualize di dataframe for di notebook with another library: [Seaborn](https://seaborn.pydata.org/index.html), wey dey built on Matplotlib, di one we use before. 

Seaborn get some fine ways to visualize your data. For example, you fit compare how di data dey spread for each `Variety` and `Color` inside categorical plot.

1. Make dis kind plot with di `catplot` function, using our pumpkin data `pumpkins`, and set color mapping for each pumpkin category (orange or white):

    ```python
    import seaborn as sns
    
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }

    sns.catplot(
    data=pumpkins, y="Variety", hue="Color", kind="count",
    palette=palette, 
    )
    ```

    ![Grid of visualized data](../../../../translated_images/pcm/pumpkins_catplot_1.c55c409b71fea2ec.webp)

    By observing the data, you can see how the Color data relates to Variety.

    ✅ Given this categorical plot, what are some interesting explorations you can envision?

### Data pre-processing: feature and label encoding
All di columns for our pumpkins dataset get string values. People fit understand categorical data easily, but machines no fit. Machine learning algorithms dey work well with numbers. Na why encoding dey very important for di data pre-processing stage, because e allow us turn categorical data into numerical data without losing any information. Good encoding dey help build good model.

For feature encoding, two main kinds of encoders dey:

1. Ordinal encoder: e dey good for ordinal variables, wey be categorical variables where di data get logical order, like di `Item Size` column for our dataset. E dey create mapping wey represent each category with number, based on di category order for di column.

    ```python
    from sklearn.preprocessing import OrdinalEncoder

    item_size_categories = [['sml', 'med', 'med-lge', 'lge', 'xlge', 'jbo', 'exjbo']]
    ordinal_features = ['Item Size']
    ordinal_encoder = OrdinalEncoder(categories=item_size_categories)
    ```

2. Categorical encoder: e dey good for nominal variables, wey be categorical variables where di data no get logical order, like all di features wey different from `Item Size` for our dataset. Na one-hot encoding, wey mean say each category get one binary column: di encoded variable go equal 1 if di pumpkin belong to dat Variety, and 0 if e no belong.

    ```python
    from sklearn.preprocessing import OneHotEncoder

    categorical_features = ['City Name', 'Package', 'Variety', 'Origin']
    categorical_encoder = OneHotEncoder(sparse_output=False)
    ```
After dat, `ColumnTransformer` dey join many encoders into one step and apply dem to di correct columns.

```python
    from sklearn.compose import ColumnTransformer
    
    ct = ColumnTransformer(transformers=[
        ('ord', ordinal_encoder, ordinal_features),
        ('cat', categorical_encoder, categorical_features)
        ])
    
    ct.set_output(transform='pandas')
    encoded_features = ct.fit_transform(pumpkins)
```
But to encode di label, we dey use scikit-learn `LabelEncoder` class, wey be utility class wey dey help make labels get only values between 0 and n_classes-1 (for dis case, 0 and 1).

```python
    from sklearn.preprocessing import LabelEncoder

    label_encoder = LabelEncoder()
    encoded_label = label_encoder.fit_transform(pumpkins['Color'])
```
Once we don encode di features and label, we fit join dem into new dataframe `encoded_pumpkins`.

```python
    encoded_pumpkins = encoded_features.assign(Color=encoded_label)
```
✅ Wetin be di advantages of using ordinal encoder for di `Item Size` column?

### Analyze how variables relate to each other

Now wey we don pre-process our data, we fit analyze how di features relate to di label, to get idea of how well di model fit predict di label from di features.
Di best way to do dis kind analysis na to plot di data. Again, we go use Seaborn `catplot` function to visualize how `Item Size`,  `Variety` and `Color` relate inside categorical plot. To plot di data better, we go use di encoded `Item Size` column and di one wey no encode `Variety` column.

```python
    palette = {
    'ORANGE': 'orange',
    'WHITE': 'wheat',
    }
    pumpkins['Item Size'] = encoded_pumpkins['ord__Item Size']

    g = sns.catplot(
        data=pumpkins,
        x="Item Size", y="Color", row='Variety',
        kind="box", orient="h",
        sharex=False, margin_titles=True,
        height=1.8, aspect=4, palette=palette,
    )
    g.set(xlabel="Item Size", ylabel="").set(xlim=(0,6))
    g.set_titles(row_template="{row_name}")
```
![Catplot of visualized data](../../../../translated_images/pcm/pumpkins_catplot_2.87a354447880b388.webp)

### Use swarm plot

Since Color na binary category (White or Not), e need one [special way](https://seaborn.pydata.org/tutorial/categorical.html?highlight=bar) to visualize am'. Other ways dey to show how dis category relate to other variables. 

You fit show variables side by side with Seaborn plots.

1. Try 'swarm' plot to show how di values dey spread:

    ```python
    palette = {
    0: 'orange',
    1: 'wheat'
    }
    sns.swarmplot(x="Color", y="ord__Item Size", data=encoded_pumpkins, palette=palette)
    ```

    ![Swarm of visualized data](../../../../translated_images/pcm/swarm_2.efeacfca536c2b57.webp)

**Watch Out**: di code above fit show warning, because seaborn no fit show dis many data points for swarm plot. One possible solution na to make di marker smaller by using di 'size' parameter. But remember say dis one dey affect how easy e be to read di plot.


> **🧮 Show Me The Math**
>
> Logistic regression dey use di idea of 'maximum likelihood' with [sigmoid functions](https://wikipedia.org/wiki/Sigmoid_function). 'Sigmoid Function' dey look like letter 'S' for plot. E dey take one value and change am to value between 0 and 1. Dem dey also call di curve 'logistic curve'. Na so di formula be:
>
> ![logistic function](../../../../translated_images/pcm/sigmoid.8b7ba9d095c789cf.webp)
>
> di midpoint of sigmoid dey for x value 0, L na di highest value of di curve, and k na how steep di curve be. If di result of di function pass 0.5, di label go get class '1' for di binary choice. If e no pass, dem go classify am as '0'.

## Build your model

E surprisingly easy to build model to find these binary classifications with Scikit-learn.

[![ML for beginners - Logistic Regression for data classification](https://img.youtube.com/vi/MmZS2otPrQ8/0.jpg)](https://youtu.be/MmZS2otPrQ8 "ML for beginners - Logistic Regression for classification of data")

> 🎥 Click di image above to watch short video wey give overview of how to build linear regression model

1. Choose di variables wey you wan use for your classification model, then split training and test sets by calling `train_test_split()`:

    ```python
    from sklearn.model_selection import train_test_split
    
    X = encoded_pumpkins[encoded_pumpkins.columns.difference(['Color'])]
    y = encoded_pumpkins['Color']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    
    ```

2. Now you fit train your model by calling `fit()` with your training data, and print di result:

    ```python
    from sklearn.metrics import f1_score, classification_report 
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('F1-score: ', f1_score(y_test, predictions))
    ```

    Check di scoreboard for your model. E no bad, considering say you get only about 1000 rows of data:

    ```output
                       precision    recall  f1-score   support
    
                    0       0.94      0.98      0.96       166
                    1       0.85      0.67      0.75        33
    
        accuracy                                0.92       199
        macro avg           0.89      0.82      0.85       199
        weighted avg        0.92      0.92      0.92       199
    
        Predicted labels:  [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0
        0 0 0 0 0 1 0 1 0 0 1 0 0 0 0 0 1 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0
        1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0 1 0
        0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 1 1 0
        0 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
        0 0 0 1 0 0 0 0 0 0 0 0 1 1]
        F1-score:  0.7457627118644068
    ```

## Understand better with confusion matrix

Even though you fit get scoreboard report [terms](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html?highlight=classification_report#sklearn.metrics.classification_report) by printing di items above, you fit understand your model easier if you use [confusion matrix](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix) to help us understand how di model dey perform.

> 🎓 One '[confusion matrix](https://wikipedia.org/wiki/Confusion_matrix)' (or 'error matrix') na table wey show di true and false positives and negatives for your model, so you fit measure how accurate di predictions be.

1. To use confusion metrics, call `confusion_matrix()`:

    ```python
    from sklearn.metrics import confusion_matrix
    confusion_matrix(y_test, predictions)
    ```

    Check di confusion matrix for your model:

    ```output
    array([[162,   4],
           [ 11,  22]])
    ```

For Scikit-learn confusion matrix, di rows (axis 0) na actual labels, and di columns (axis 1) na predicted labels.

|       |   0   |   1   |
| :---: | :---: | :---: |
|   0   |  TN   |  FP   |
|   1   |  FN   |  TP   |

Wetin dey happen here? Make we say our model get request to classify pumpkins into two binary categories: 'white' and 'not-white'.

- If your model predict say one pumpkin no be white, and e really dey inside 'not-white' category, we dey call am true negative; di number for top left show am.
- If your model predict say one pumpkin na white, but e really dey inside 'not-white' category, we dey call am false negative; di number for bottom left show am. 
- If your model predict say one pumpkin no be white, but e really dey inside 'white' category, we dey call am false positive; di number for top right show am. 
- If your model predict say one pumpkin na white, and e really dey inside 'white' category, we dey call am true positive; di number for bottom right show am.

As you fit don guess, e better make true positives and true negatives plenty, and false positives and false negatives few. Dis one mean say di model dey perform better.

How confusion matrix relate to precision and recall? Remember say di classification report we print above show precision (0.85) and recall (0.67).

Precision = tp / (tp + fp) = 22 / (22 + 4) = 0.8461538461538461

Recall = tp / (tp + fn) = 22 / (22 + 11) = 0.6666666666666666

✅ Q: According to the confusion matrix, how the model perform? A: E no bad; plenty true negatives dey, but some false negatives dey too. 

Make we look again the terms we see before, with the confusion matrix mapping of TP/TN and FP/FN:

🎓 Precision: TP/(TP + FP) Na the fraction of relevant instances among the instances we retrieve (for example, which labels we label well)

🎓 Recall: TP/(TP + FN) Na the fraction of relevant instances we retrieve, whether we label dem well or not

🎓 f1-score: (2 * precision * recall)/(precision + recall) Na weighted average of precision and recall; the best na 1 and the worst na 0

🎓 Support: How many times each label we retrieve show up

🎓 Accuracy: (TP + TN)/(TP + TN + FP + FN) Na the percentage of labels we predict correctly for one sample.

🎓 Macro Avg: Na the calculation of the unweighted mean metrics for each label, without considering label imbalance.

🎓 Weighted Avg: Na the calculation of the mean metrics for each label, considering label imbalance by weighting dem according to their support (the number of true instances for each label).

✅ You fit think of which metric you suppose to watch if you want your model to reduce the number of false negatives?

## Show the ROC curve for this model

[![ML for beginners - Analyzing Logistic Regression Performance with ROC Curves](https://img.youtube.com/vi/GApO575jTA0/0.jpg)](https://youtu.be/GApO575jTA0 "ML for beginners - Analyzing Logistic Regression Performance with ROC Curves")

> 🎥 Click the image above to watch short video wey give overview of ROC curves

Make we do one more visualization to see the so-called 'ROC' curve:

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
%matplotlib inline

y_scores = model.predict_proba(X_test)
fpr, tpr, thresholds = roc_curve(y_test, y_scores[:,1])

fig = plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--')
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()
```

Use Matplotlib plot the model's [Receiving Operating Characteristic](https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html?highlight=roc) or ROC. Dem often dey use ROC curves to get view of classifier output, in terms of true vs. false positives. "ROC curves usually get true positive rate for the Y axis, and false positive rate for the X axis." So, the steepness of the curve and the space between the midpoint line and the curve matter: you want a curve wey quickly go up and pass the line. For our case, false positives dey at the beginning, then the line go up and pass well:

![ROC](../../../../translated_images/pcm/ROC_2.777f20cdfc4988ca.webp)

At last, use Scikit-learn's [`roc_auc_score` API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html?highlight=roc_auc#sklearn.metrics.roc_auc_score) to calculate the actual 'Area Under the Curve' (AUC):

```python
auc = roc_auc_score(y_test,y_scores[:,1])
print(auc)
```
The result na `0.9749908725812341`. Since AUC dey range from 0 to 1, you want a high score, because model wey dey predict correct 100% of the time go get AUC of 1; for this case, the model dey _do pretty well_. 

For future lessons about classifications, you go learn how to keep making changes to improve your model's scores. But for now, congratulations! You don finish these regression lessons!

---
## 🚀Challenge

Plenty more dey to learn about logistic regression! But the best way to learn na to experiment. Find dataset wey fit this kind analysis and build model with am. Wetin you learn? tip: try [Kaggle](https://www.kaggle.com/search?q=logistic+regression+datasets) to find interesting datasets.

## [Quiz after the lesson](https://ff-quizzes.netlify.app/en/ml/quiz/16)

## Review & Self Study

Read the first few pages of [this paper from Stanford](https://web.stanford.edu/~jurafsky/slp3/5.pdf) about some practical ways to use logistic regression. Think about tasks wey one kind of regression we study so far fit pass the other one. Which one go work best?

## Assignment 

[Try this regression again](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->