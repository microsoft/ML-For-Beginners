# Cuisine classifiers 1

For dis lesson, you go use di dataset wey you save from di last lesson, wey full of clean, unbalanced data about cuisines.

You go use dis dataset wit different classifiers to _predict di cuisine of one country based on one group of ingredients_. As you dey do am, you go learn more about some ways wey algorithms fit help wit classification tasks.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# Preparation

If you don complete [Lesson 1](../1-Introduction/README.md), make sure say one _wey don clean_cuisines.csv_ file dey inside di main `/data` folder for dese four lessons.

## Exercise - predict di cuisine of one country

1. As you dey work inside dis lesson _notebook.ipynb_ folder, import dat file along wit di Pandas library:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    Di data look like dis:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. Now, import some more libraries:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. Divide di X and y coordinates into two dataframes for training. `cuisine` fit be di labels dataframe:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    E go look like dis:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. Comot dat `Unnamed: 0` column and di `cuisine` column, call am `drop()`. Save di rest of di data as features wey you fit use for training:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    Your features go look like dis:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

Now you don ready to train your model!

## Choose your classifier

Now wey your data don clean and ready for training, you need decide which algorithm to use for di work. 

Scikit-learn put classification under Supervised Learning, and for dat category you go find plenty ways to classify. [Di variety](https://scikit-learn.org/stable/supervised_learning.html) fit confuse person well-well at first. All dese methods include classification techniques:

- Linear Models
- Support Vector Machines
- Stochastic Gradient Descent
- Nearest Neighbors
- Gaussian Processes
- Decision Trees
- Ensemble methods (voting Classifier)
- Multiclass and multioutput algorithms (multiclass and multilabel classification, multiclass-multioutput classification)

> You fit also use [neural networks to classify data](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), but dis one no dey inside wetin dis lesson cover.

### Which classifier you go choose?

So, which classifier you suppose choose? Plenty times, you fit test by trying several ones and checking which one give good result. Scikit-learn get one [comparison side by side](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) for dataset wey dem create, wey compare KNeighbors, SVC for two ways, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB and QuadraticDiscrinationAnalysis, and show di results as picture: 

![comparison of classifiers](../../../../translated_images/pcm/comparison.edfab56193a85e7f.webp)
> Plots wey dem generate for Scikit-learn documentation

> AutoML solve dis problem well by running dese comparisons for cloud, so you fit choose di best algorithm for your data. Try am [here](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### One better approach

But instead of just guessing anyhow, better make you follow di ideas for dis downloadable [ML Cheat sheet](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott). For here, we see say for our multiclass problem, we get some options:

![cheatsheet for multiclass problems](../../../../translated_images/pcm/cheatsheet.07a475ea444d2223.webp)
> One section of Microsoft's Algorithm Cheat Sheet, wey explain options for multiclass classification

✅ Download dis cheat sheet, print am, and hang am for your wall!

### Reasoning

Make we see whether we fit reason our way through different approaches based on di limits we get:

- **Neural networks too heavy**. Because our dataset clean but small, and we dey run training locally through notebooks, neural networks too heavy for dis task.
- **Classifier wey get two classes need multiclass strategy**. We fit use one-vs-rest to train one binary classifier for each cuisine against all di others.
- **Decision tree or logistic regression fit work**. Decision tree fit work, or logistic regression for multiclass data. 
- **Multiclass Boosted Decision Trees dey solve different problem**. Multiclass boosted decision tree dey work best for nonparametric tasks, for example tasks wey dem design to build rankings, so e no useful for us.

### Use Scikit-learn 

We go use Scikit-learn to analyze our data. But Scikit-learn get plenty ways to use logistic regression. Check di [parameters wey you go pass](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

We need choose multiclass strategy and one `solver` when we ask Scikit-learn to run logistic regression. Di solver decide which algorithm dem go use to fit di model. Di `multi_class` parameter dem stop using for Scikit-learn 1.5 and dem don remove am since then, so we use `OneVsRestClassifier` to choose di one-vs-rest strategy directly.

According to di docs, for multiclass case, di training algorithm:

- **Use di one-vs-rest (OvR) scheme** when `LogisticRegression` dem wrap am inside [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). Dis train one binary classifier for each class and allow us to use di `liblinear` solver, wey only support binary classification.
- **Use multinomial cross-entropy loss** when `LogisticRegression` dem use am directly wit solver wey support multiclass classification, like `lbfgs`, `sag`, `saga`, or `newton-cg`.

> 🎓 Di 'scheme' here fit be either 'ovr' (one-vs-rest) or 'multinomial'. Since logistic regression na really for binary classification, dese schemes help am handle multiclass classification tasks better. [source](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 Dem define 'solver' as "di algorithm wey dem go use for di optimization problem". [source](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn get dis table to explain how solvers handle different challenges wey different kinds of data structures bring:

![solvers](../../../../translated_images/pcm/solvers.5fc648618529e627.webp)

## Exercise - split di data

We fit focus on logistic regression for our first training trial, since you recently learn about am for one earlier lesson.
Split your data into training and testing groups by calling `train_test_split()`, while you keep di class proportions wit `stratify`. Then apply SMOTE to di training data only:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

No resample di test set: e suppose contain only original recipes wit their natural class distribution. If you apply SMOTE before splitting, e go leak information between di training and test sets and fit make evaluation scores look higher than dem suppose be.

## Exercise - apply logistic regression

Since you dey use multiclass case, you need choose which _scheme_ to use and which _solver_ to set. Wrap LogisticRegression inside OneVsRestClassifier and use di **liblinear** solver to train.

1. Create one-vs-rest logistic regression and set di solver to `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ Try another solver like `lbfgs`, wey dem often set as default

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. You fit see how dis model dey work by testing one row of data (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    Dem print di result:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ Try another row number and check di results

1. To check am well-well, you fit see how accurate dis prediction be:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    Dem print di result - Korean cuisine na wetin e guess pass, and e get good probability:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. To get more details, print classification report, just as you do for di regression lessons:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | precision | recall | f1-score | support |
    | ------------ | --------- | ------ | -------- | ------- |
    | chinese      | 0.72      | 0.71   | 0.72     | 133     |
    | indian       | 0.92      | 0.95   | 0.94     | 179     |
    | japanese     | 0.62      | 0.68   | 0.65     | 96      |
    | korean       | 0.85      | 0.77   | 0.81     | 240     |
    | thai         | 0.70      | 0.77   | 0.73     | 87      |
    | accuracy     |           |        | 0.79     | 735     |
    | macro avg    | 0.76      | 0.78   | 0.77     | 735     |
    | weighted avg | 0.80      | 0.79   | 0.79     | 735     |

## 🚀Challenge

For dis lesson, you use your cleaned data build machine learning model wey fit predict national cuisine based on different ingredients. Take some time read through di plenty options wey Scikit-learn provide to classify data. Learn more about di idea of 'solver' to understand wetin dey happen behind di scenes.

## [Quiz after di lecture](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## Review & Self Study

Learn small more about di maths wey dey behind logistic regression for [dis lesson](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## Assignment 

[Study di solvers](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->