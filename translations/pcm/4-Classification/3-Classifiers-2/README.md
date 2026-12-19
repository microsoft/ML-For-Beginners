# Cuisine classifiers 2

For dis second classification lesson, you go explore more ways to classify numeric data. You go also learn wetin fit happen when you choose one classifier instead of another.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/23)

### Wetin you need sabi before

We dey assume say you don finish the lessons before dis one and get cleaned dataset for your `data` folder wey dem call _cleaned_cuisines.csv_ for root of dis folder wey get 4 lessons.

### Preparation

We don load your _notebook.ipynb_ file with the cleaned dataset, and divide am into X and y dataframes, ready for the model-building process.

## Map for classification

Before dis, you learn about the different options wey you get when you dey classify data, using Microsoft's cheat sheet. Scikit-learn get similar cheat sheet, but e get more detail and fit help narrow down your estimators (another name for classifiers):

![ML Map from Scikit-learn](../../../../translated_images/pcm/map.e963a6a51349425a.webp)
> Tip: [check dis map online](https://scikit-learn.org/stable/tutorial/machine_learning_map/) and click along the path to read the documentation.

### The plan

Dis map dey very helpful once you understand your data well, because you fit 'follow' the paths reach one decision:

- We get >50 samples
- We wan predict one category
- We get labeled data
- We get fewer than 100K samples
- ✨ We fit choose Linear SVC
- If dat no work, since our data na numeric
    - We fit try ✨ KNeighbors Classifier 
      - If dat no work, try ✨ SVC and ✨ Ensemble Classifiers

Dis na very helpful path to follow.

## Exercise - split the data

As we dey follow dis path, we suppose start by importing some libraries to use.

1. Import the libraries wey you need:

    ```python
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    import numpy as np
    ```

1. Split your training and test data:

    ```python
    from imblearn.over_sampling import SMOTE

    X_train, X_test, y_train, y_test = train_test_split(
        cuisines_features_df, cuisines_label_df, test_size=0.3,
        stratify=cuisines_label_df, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    ```

Make the test set remain unsampled, so e go contain only original recipes with their natural class distribution. SMOTE suppose run after the split, only on training data, to avoid leaking information enter evaluation. The results below na examples; scores fit change depending on library versions and classifier randomness.

## Linear SVC classifier

Support-Vector clustering (SVC) na part of the Support-Vector machines family of ML techniques (learn more about these below). For dis method, you fit choose one 'kernel' to decide how to cluster the labels. The 'C' parameter mean 'regularization', wey dey control how much influence parameters get. The kernel fit be one of [several](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html#sklearn.svm.SVC); here we set am to 'linear' to make sure say we dey use linear SVC. Probability dey set to 'false' by default; here we set am to 'true' to collect probability estimates. We set the random state to '0' to shuffle the data and get probabilities.

### Exercise - use linear SVC

Start by creating one array of classifiers. As we dey test, you go add more classifiers to dis array. 

1. Start with Linear SVC:

    ```python
    C = 10
    # Create different classifiers.
    classifiers = {
        'Linear SVC': SVC(kernel='linear', C=C, probability=True,random_state=0)
    }
    ```

2. Train your model with Linear SVC and print one report:

    ```python
    n_classifiers = len(classifiers)
    
    for index, (name, classifier) in enumerate(classifiers.items()):
        classifier.fit(X_train, np.ravel(y_train))
    
        y_pred = classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print("Accuracy (test) for %s: %0.1f%% " % (name, accuracy * 100))
        print(classification_report(y_test,y_pred))
    ```

    The result dey pretty good:

    ```output
    Accuracy (test) for Linear SVC: 74.0%
                  precision    recall  f1-score   support
    
         chinese       0.61      0.66      0.64       133
          indian       0.92      0.92      0.92       179
        japanese       0.55      0.61      0.58        96
          korean       0.81      0.72      0.76       240
            thai       0.65      0.68      0.66        87
    
        accuracy                           0.74       735
       macro avg       0.71      0.72      0.71       735
    weighted avg       0.75      0.74      0.74       735
    ```

## K-Neighbors classifier

K-Neighbors dey part of the "neighbors" family of ML methods, wey you fit use for supervised and unsupervised learning. For dis method, e dey create one set number of points and gather data around dem, so e fit predict general labels for the data.

### Exercise - use the K-Neighbors classifier

The classifier before dis one good and work well with the data, but maybe we fit get better accuracy. Try K-Neighbors classifier.

1. Add one line to your classifier array (add comma after the Linear SVC item):

    ```python
    'KNN classifier': KNeighborsClassifier(C),
    ```

    The result no too good like before:

    ```output
    Accuracy (test) for KNN classifier: 66.0%
                  precision    recall  f1-score   support
    
         chinese       0.57      0.69      0.63       133
          indian       0.86      0.82      0.84       179
        japanese       0.41      0.73      0.53        96
          korean       0.86      0.53      0.66       240
            thai       0.56      0.56      0.56        87
    
        accuracy                           0.66       735
       macro avg       0.65      0.67      0.64       735
    weighted avg       0.72      0.66      0.67       735
    ```

    ✅ Learn about [K-Neighbors](https://scikit-learn.org/stable/modules/neighbors.html#neighbors)

## Support Vector Classifier

Support-Vector classifiers dey part of the [Support-Vector Machine](https://wikipedia.org/wiki/Support-vector_machine) family of ML methods wey dem dey use for classification and regression tasks. SVMs "map training examples to points in space" to make the distance between two categories as big as possible. Dem dey map later data into dis space so dem fit predict the category.

### Exercise - use Support Vector Classifier

Make we try get small better accuracy with Support Vector Classifier.

1. Add comma after the K-Neighbors item, then add dis line:

    ```python
    'SVC': SVC(),
    ```

    The result dey quite good!

    ```output
    Accuracy (test) for SVC: 77.4%
                  precision    recall  f1-score   support
    
         chinese       0.68      0.71      0.69       133
          indian       0.91      0.93      0.92       179
        japanese       0.61      0.70      0.65        96
          korean       0.85      0.75      0.80       240
            thai       0.67      0.69      0.68        87
    
        accuracy                           0.77       735
       macro avg       0.74      0.76      0.75       735
    weighted avg       0.78      0.77      0.78       735
    ```

    ✅ Learn about [Support-Vectors](https://scikit-learn.org/stable/modules/svm.html#svm)

## Ensemble Classifiers

Make we follow the path reach the end, even though the last test dey quite good. Make we try some 'Ensemble Classifiers, especially Random Forest and AdaBoost:

```python
  'RFST': RandomForestClassifier(n_estimators=100),
  'ADA': AdaBoostClassifier(n_estimators=100)
```

The results allow us compare Random Forest and AdaBoost on the same original test recipes:

```output
Accuracy (test) for RFST: 77.3%
              precision    recall  f1-score   support

     chinese       0.69      0.65      0.67       133
      indian       0.91      0.93      0.92       179
    japanese       0.61      0.68      0.64        96
      korean       0.81      0.79      0.80       240
        thai       0.70      0.70      0.70        87

    accuracy                           0.77       735
   macro avg       0.74      0.75      0.75       735
weighted avg       0.77      0.77      0.77       735

Accuracy (test) for ADA: 70.7%
              precision    recall  f1-score   support

     chinese       0.61      0.42      0.50       133
      indian       0.92      0.88      0.90       179
    japanese       0.52      0.60      0.56        96
      korean       0.73      0.79      0.76       240
        thai       0.59      0.68      0.63        87

    accuracy                           0.71       735
   macro avg       0.67      0.67      0.67       735
weighted avg       0.71      0.71      0.70       735
```

✅ Learn about [Ensemble Classifiers](https://scikit-learn.org/stable/modules/ensemble.html)

Dis Machine Learning method "combine the predictions of several base estimators" to improve the model quality. For our example, we use Random Trees and AdaBoost. 

- [Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest), one averaging method, dey build one 'forest' of 'decision trees' with randomness inside, to avoid overfitting. The n_estimators parameter dey set how many trees go dey.

- [AdaBoost](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) dey fit one classifier to a dataset, then fit copies of dat classifier to the same dataset. E dey focus on the weights of items wey e classify wrongly and adjust the fit for the next classifier to correct dem.

---

## 🚀Challenge

Each of these techniques get plenty parameters wey you fit adjust. Research the default parameters for each one, and think wetin adjusting these parameters go mean for the model quality.

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/24)

## Review & Self Study

Plenty jargon dey inside these lessons, so take small time review [dis list](https://docs.microsoft.com/dotnet/machine-learning/resources/glossary?WT.mc_id=academic-77952-leestott) of useful terms!

## Assignment 

[Play with parameters](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->