# ਪਕਵਾਨ ਵਰਗੀਕਰਤਾ 1

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠ ਤੋਂ ਸੰਭਾਲੇ ਗਏ ਡੇਟਾਸੈੱਟ ਦੀ ਵਰਤੋਂ ਕਰੋਗੇ, ਜਿਸ ਵਿੱਚ ਪਕਵਾਨਾਂ ਬਾਰੇ ਸਾਫ਼-ਸੁਥਰਾ, ਅਸੰਤੁਲਿਤ ਡੇਟਾ ਹੈ।

ਤੁਸੀਂ ਇਸ ਡੇਟਾਸੈੱਟ ਨੂੰ ਵੱਖ-ਵੱਖ ਵਰਗੀਕਰਤਾਵਾਂ ਨਾਲ _ਸਮੱਗਰੀਆਂ ਦੇ ਇੱਕ ਸਮੂਹ ਦੇ ਆਧਾਰ ’ਤੇ ਕਿਸੇ ਦਿੱਤੇ ਹੋਏ ਰਾਸ਼ਟਰੀ ਪਕਵਾਨ ਦੀ ਪਛਾਣ ਕਰਨ_. ਲਈ ਵਰਤੋਗੇ। ਅਜਿਹਾ ਕਰਦਿਆਂ, ਤੁਸੀਂ ਵਰਗੀਕਰਨ ਕਾਰਜਾਂ ਲਈ ਐਲਗੋਰਿਦਮ ਵਰਤਣ ਦੇ ਕੁਝ ਤਰੀਕਿਆਂ ਬਾਰੇ ਹੋਰ ਸਿੱਖੋਗੇ।

## [ਪਾਠ-ਪੂਰਵ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# ਤਿਆਰੀ

ਇਹ ਮੰਨਦਿਆਂ ਕਿ ਤੁਸੀਂ ਪੂਰਾ ਕਰ ਲਿਆ ਹੈ [ਪਾਠ 1](../1-Introduction/README.md), ਯਕੀਨੀ ਬਣਾਓ ਕਿ ਇੱਕ _ਸਾਫ਼ ਕੀਤੀ ਹੋਈ_cuisines.csv_ ਫਾਈਲ ਮੂਲ `/data` ਫੋਲਡਰ ਵਿੱਚ ਮੌਜੂਦ ਹੈ, ਜਿੱਥੇ ਇਹ ਚਾਰੇ ਪਾਠ ਹਨ।

## ਅਭਿਆਸ - ਰਾਸ਼ਟਰੀ ਪਕਵਾਨ ਦੀ ਪਛਾਣ ਕਰੋ

1. ਇਸ ਪਾਠ ਦੇ _notebook.ipynb_ ਫੋਲਡਰ ਵਿੱਚ ਕੰਮ ਕਰਦਿਆਂ, Pandas ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਨਾਲ ਉਹ ਫਾਈਲ ਇੰਪੋਰਟ ਕਰੋ:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ਡੇਟਾ ਇਸ ਤਰ੍ਹਾਂ ਦਿਸਦਾ ਹੈ:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ਹੁਣ, ਕੁਝ ਹੋਰ ਲਾਇਬ੍ਰੇਰੀਆਂ ਇੰਪੋਰਟ ਕਰੋ:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. ਸਿਖਲਾਈ ਲਈ X ਅਤੇ y ਕੋਆਰਡੀਨੇਟਾਂ ਨੂੰ ਦੋ ਡੇਟਾਫ੍ਰੇਮਾਂ ਵਿੱਚ ਵੰਡੋ। `cuisine` ਲੇਬਲਾਂ ਵਾਲਾ ਡੇਟਾਫ੍ਰੇਮ ਹੋ ਸਕਦਾ ਹੈ:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ਇਹ ਇਸ ਤਰ੍ਹਾਂ ਦਿਸੇਗਾ:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ਉਸ `Unnamed: 0` ਕਾਲਮ ਅਤੇ `cuisine` ਕਾਲਮ ਨੂੰ ਹਟਾਓ, ਅਤੇ ਇਸਨੂੰ `drop()`ਨਾਮ ਦਿਓ। ਬਾਕੀ ਡੇਟਾ ਨੂੰ ਸਿਖਲਾਈਯੋਗ ਵਿਸ਼ੇਸ਼ਤਾਵਾਂ ਵਜੋਂ ਸੰਭਾਲੋ:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    ਤੁਹਾਡੀਆਂ ਵਿਸ਼ੇਸ਼ਤਾਵਾਂ ਇਸ ਤਰ੍ਹਾਂ ਦਿਸਦੀਆਂ ਹਨ:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ਹੁਣ ਤੁਸੀਂ ਆਪਣੇ ਮਾਡਲ ਨੂੰ ਸਿਖਲਾਈ ਦੇਣ ਲਈ ਤਿਆਰ ਹੋ!

## ਆਪਣਾ ਵਰਗੀਕਰਤਾ ਚੁਣਨਾ

ਹੁਣ ਜਦੋਂ ਤੁਹਾਡਾ ਡੇਟਾ ਸਾਫ਼ ਹੈ ਅਤੇ ਸਿਖਲਾਈ ਲਈ ਤਿਆਰ ਹੈ, ਤਾਂ ਤੁਹਾਨੂੰ ਇਸ ਕੰਮ ਲਈ ਐਲਗੋਰਿਦਮ ਚੁਣਨਾ ਪਵੇਗਾ। 

Scikit-learn ਵਿੱਚ ਵਰਗੀਕਰਨ ਨੂੰ ਨਿਗਰਾਨੀ ਹੇਠ ਸਿੱਖਣ (Supervised Learning) ਦੇ ਅਧੀਨ ਰੱਖਿਆ ਗਿਆ ਹੈ, ਅਤੇ ਇਸ ਸ਼੍ਰੇਣੀ ਵਿੱਚ ਤੁਹਾਨੂੰ ਵਰਗੀਕਰਨ ਕਰਨ ਦੇ ਕਈ ਤਰੀਕੇ ਮਿਲਣਗੇ। [ਵਿਭਿੰਨਤਾ](https://scikit-learn.org/stable/supervised_learning.html) ਪਹਿਲੀ ਨਜ਼ਰ ਵਿੱਚ ਕਾਫ਼ੀ ਉਲਝਾਉਣ ਵਾਲੀ ਲੱਗਦੀ ਹੈ। ਹੇਠਾਂ ਦਿੱਤੇ ਸਾਰੇ ਤਰੀਕਿਆਂ ਵਿੱਚ ਵਰਗੀਕਰਨ ਦੀਆਂ ਤਕਨੀਕਾਂ ਸ਼ਾਮਲ ਹਨ:

- ਰੇਖੀ ਮਾਡਲ
- ਸਪੋਰਟ ਵੈਕਟਰ ਮਸ਼ੀਨਾਂ
- ਸਟੋਕੈਸਟਿਕ ਗਰੇਡੀਐਂਟ ਡੀਸੈਂਟ
- ਨਜ਼ਦੀਕੀ ਗੁਆਂਢੀ
- ਗੌਸੀਅਨ ਪ੍ਰਕਿਰਿਆਵਾਂ
- ਫੈਸਲਾ ਰੁੱਖ
- ਐਨਸੈਂਬਲ ਤਰੀਕੇ (ਵੋਟਿੰਗ ਵਰਗੀਕਰਤਾ)
- ਬਹੁ-ਸ਼੍ਰੇਣੀ ਅਤੇ ਬਹੁ-ਆਉਟਪੁੱਟ ਐਲਗੋਰਿਦਮ (ਬਹੁ-ਸ਼੍ਰੇਣੀ ਅਤੇ ਬਹੁ-ਲੇਬਲ ਵਰਗੀਕਰਨ, ਬਹੁ-ਸ਼੍ਰੇਣੀ-ਬਹੁ-ਆਉਟਪੁੱਟ ਵਰਗੀਕਰਨ)

> ਤੁਸੀਂ [ਡੇਟਾ ਦੇ ਵਰਗੀਕਰਨ ਲਈ ਨਿਊਰਲ ਨੈੱਟਵਰਕ ਵੀ ਵਰਤ ਸਕਦੇ ਹੋ](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification), ਪਰ ਇਹ ਇਸ ਪਾਠ ਦੇ ਦਾਇਰੇ ਤੋਂ ਬਾਹਰ ਹੈ।

### ਕਿਹੜਾ ਵਰਗੀਕਰਤਾ ਚੁਣੀਏ?

ਤਾਂ, ਤੁਹਾਨੂੰ ਕਿਹੜਾ ਵਰਗੀਕਰਤਾ ਚੁਣਨਾ ਚਾਹੀਦਾ ਹੈ? ਅਕਸਰ, ਕਈ ਵਰਗੀਕਰਤਾਵਾਂ ਨੂੰ ਅਜ਼ਮਾ ਕੇ ਅਤੇ ਚੰਗਾ ਨਤੀਜਾ ਲੱਭ ਕੇ ਜਾਂਚ ਕਰਨਾ ਇੱਕ ਤਰੀਕਾ ਹੁੰਦਾ ਹੈ। Scikit-learn ਇੱਕ [ਨਾਲ-ਨਾਲ ਤੁਲਨਾ](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) ਪੇਸ਼ ਕਰਦਾ ਹੈ, ਜੋ ਬਣਾਏ ਗਏ ਡੇਟਾਸੈੱਟ ’ਤੇ KNeighbors, ਦੋ ਤਰੀਕਿਆਂ ਨਾਲ SVC, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB ਅਤੇ QuadraticDiscrinationAnalysis ਦੀ ਤੁਲਨਾ ਕਰਦੀ ਹੈ ਅਤੇ ਨਤੀਜਿਆਂ ਨੂੰ ਦ੍ਰਿਸ਼ਟੀਗਤ ਰੂਪ ਵਿੱਚ ਦਿਖਾਉਂਦੀ ਹੈ: 

![ਵਰਗੀਕਰਤਾਵਾਂ ਦੀ ਤੁਲਨਾ](../../../../translated_images/pa/comparison.edfab56193a85e7f.webp)
> Scikit-learn ਦੇ ਦਸਤਾਵੇਜ਼ਾਂ ਤੋਂ ਬਣਾਏ ਗਏ ਪਲਾਟ

> AutoML ਕਲਾਉਡ ਵਿੱਚ ਇਹ ਤੁਲਨਾਵਾਂ ਚਲਾ ਕੇ ਇਸ ਸਮੱਸਿਆ ਨੂੰ ਸੁਚੱਜੇ ਢੰਗ ਨਾਲ ਹੱਲ ਕਰਦਾ ਹੈ, ਜਿਸ ਨਾਲ ਤੁਸੀਂ ਆਪਣੇ ਡੇਟਾ ਲਈ ਸਭ ਤੋਂ ਵਧੀਆ ਐਲਗੋਰਿਦਮ ਚੁਣ ਸਕਦੇ ਹੋ। ਇਸਨੂੰ ਅਜ਼ਮਾਓ [ਇੱਥੇ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### ਇੱਕ ਬਿਹਤਰ ਤਰੀਕਾ

ਹਾਲਾਂਕਿ, ਅੰਨ੍ਹੇਵਾਹ ਅੰਦਾਜ਼ੇ ਲਗਾਉਣ ਨਾਲੋਂ ਬਿਹਤਰ ਤਰੀਕਾ ਇਹ ਹੈ ਕਿ ਡਾਊਨਲੋਡ ਕਰਨ ਯੋਗ ਇਸ [ML ਚੀਟ ਸ਼ੀਟ](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ਵਿੱਚ ਦਿੱਤੇ ਵਿਚਾਰਾਂ ਦੀ ਪਾਲਣਾ ਕਰੋ। ਇੱਥੇ ਸਾਨੂੰ ਪਤਾ ਲੱਗਦਾ ਹੈ ਕਿ ਸਾਡੀ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਸਮੱਸਿਆ ਲਈ ਸਾਡੇ ਕੋਲ ਕੁਝ ਚੋਣਾਂ ਹਨ:

![ਬਹੁ-ਸ਼੍ਰੇਣੀ ਸਮੱਸਿਆਵਾਂ ਲਈ ਚੀਟਸ਼ੀਟ](../../../../translated_images/pa/cheatsheet.07a475ea444d2223.webp)
> Microsoft ਦੀ ਐਲਗੋਰਿਦਮ ਚੀਟ ਸ਼ੀਟ ਦਾ ਇੱਕ ਹਿੱਸਾ, ਜਿਸ ਵਿੱਚ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਵਰਗੀਕਰਨ ਦੇ ਵਿਕਲਪਾਂ ਦਾ ਵੇਰਵਾ ਹੈ

✅ ਇਹ ਚੀਟ ਸ਼ੀਟ ਡਾਊਨਲੋਡ ਕਰੋ, ਇਸਨੂੰ ਛਾਪੋ ਅਤੇ ਆਪਣੀ ਕੰਧ ’ਤੇ ਟੰਗੋ!

### ਤਰਕਸੰਗਤ ਵਿਚਾਰ

ਆਓ, ਆਪਣੀਆਂ ਪਾਬੰਦੀਆਂ ਨੂੰ ਧਿਆਨ ਵਿੱਚ ਰੱਖਦਿਆਂ ਵੱਖ-ਵੱਖ ਤਰੀਕਿਆਂ ਬਾਰੇ ਤਰਕ ਨਾਲ ਸੋਚਣ ਦੀ ਕੋਸ਼ਿਸ਼ ਕਰੀਏ:

- **ਨਿਊਰਲ ਨੈੱਟਵਰਕ ਬਹੁਤ ਭਾਰੀ ਹਨ**. ਸਾਡੇ ਡੇਟਾਸੈੱਟ ਦੇ ਸਾਫ਼ ਪਰ ਛੋਟੇ ਹੋਣ ਅਤੇ ਨੋਟਬੁੱਕਾਂ ਰਾਹੀਂ ਸਥਾਨਕ ਤੌਰ ’ਤੇ ਸਿਖਲਾਈ ਚਲਾਉਣ ਦੇ ਤੱਥ ਨੂੰ ਦੇਖਦਿਆਂ, ਇਸ ਕੰਮ ਲਈ ਨਿਊਰਲ ਨੈੱਟਵਰਕ ਬਹੁਤ ਭਾਰੀ ਹਨ।
- **ਦੋ-ਸ਼੍ਰੇਣੀ ਵਰਗੀਕਰਤਾ ਲਈ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਰਣਨੀਤੀ ਦੀ ਲੋੜ ਹੈ**. ਅਸੀਂ ਹਰ ਪਕਵਾਨ ਲਈ ਬਾਕੀ ਸਾਰਿਆਂ ਦੇ ਮੁਕਾਬਲੇ one-vs-rest ਵਰਤ ਕੇ ਇੱਕ ਬਾਈਨਰੀ ਵਰਗੀਕਰਤਾ ਨੂੰ ਸਿਖਲਾਈ ਦੇ ਸਕਦੇ ਹਾਂ।
- **ਫੈਸਲਾ ਰੁੱਖ ਜਾਂ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਕੰਮ ਕਰ ਸਕਦੇ ਹਨ**. ਬਹੁ-ਸ਼੍ਰੇਣੀ ਡੇਟਾ ਲਈ ਫੈਸਲਾ ਰੁੱਖ ਜਾਂ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਕੰਮ ਕਰ ਸਕਦੇ ਹਨ। 
- **ਬਹੁ-ਸ਼੍ਰੇਣੀ ਬੂਸਟਡ ਫੈਸਲਾ ਰੁੱਖ ਇੱਕ ਵੱਖਰੀ ਸਮੱਸਿਆ ਹੱਲ ਕਰਦੇ ਹਨ**. ਬਹੁ-ਸ਼੍ਰੇਣੀ ਬੂਸਟਡ ਫੈਸਲਾ ਰੁੱਖ ਗੈਰ-ਪੈਰਾਮੈਟ੍ਰਿਕ ਕੰਮਾਂ ਲਈ ਸਭ ਤੋਂ ਢੁੱਕਵਾਂ ਹੈ; ਮਿਸਾਲ ਵਜੋਂ, ਰੈਂਕਿੰਗ ਬਣਾਉਣ ਲਈ ਤਿਆਰ ਕੀਤੇ ਕੰਮਾਂ ਲਈ। ਇਸ ਲਈ ਇਹ ਸਾਡੇ ਲਈ ਲਾਭਦਾਇਕ ਨਹੀਂ ਹੈ।

### Scikit-learn ਦੀ ਵਰਤੋਂ 

ਅਸੀਂ ਆਪਣੇ ਡੇਟਾ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕਰਨ ਲਈ Scikit-learn ਦੀ ਵਰਤੋਂ ਕਰਾਂਗੇ। ਹਾਲਾਂਕਿ, Scikit-learn ਵਿੱਚ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਵਰਤਣ ਦੇ ਕਈ ਤਰੀਕੇ ਹਨ। ਵੇਖੋ ਕਿ ਕਿਹੜੇ [ਪੈਰਾਮੀਟਰ ਦੇਣੇ ਹਨ](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

ਸਾਨੂੰ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਰਣਨੀਤੀ ਅਤੇ ਇੱਕ `solver` ਚੁਣਨ ਦੀ ਲੋੜ ਹੈ, ਜਦੋਂ ਅਸੀਂ Scikit-learn ਨੂੰ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਕਰਨ ਲਈ ਕਹਿੰਦੇ ਹਾਂ। ਸੋਲਵਰ ਇਹ ਨਿਰਧਾਰਤ ਕਰਦਾ ਹੈ ਕਿ ਮਾਡਲ ਨੂੰ ਫਿੱਟ ਕਰਨ ਲਈ ਕਿਹੜਾ ਐਲਗੋਰਿਦਮ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ। `multi_class` ਪੈਰਾਮੀਟਰ ਨੂੰ Scikit-learn 1.5 ਵਿੱਚ ਹਟਾਉਣ ਲਈ ਪੁਰਾਣਾ ਘੋਸ਼ਿਤ ਕੀਤਾ ਗਿਆ ਸੀ ਅਤੇ ਬਾਅਦ ਵਿੱਚ ਹਟਾ ਦਿੱਤਾ ਗਿਆ, ਇਸ ਲਈ ਅਸੀਂ `OneVsRestClassifier` one-vs-rest ਰਣਨੀਤੀ ਨੂੰ ਸਪਸ਼ਟ ਤੌਰ ’ਤੇ ਚੁਣਨ ਲਈ ਵਰਤਦੇ ਹਾਂ।

ਦਸਤਾਵੇਜ਼ਾਂ ਅਨੁਸਾਰ, ਬਹੁ-ਸ਼੍ਰੇਣੀ ਮਾਮਲੇ ਵਿੱਚ ਸਿਖਲਾਈ ਐਲਗੋਰਿਦਮ:

- **one-vs-rest (OvR) ਯੋਜਨਾ ਵਰਤਦਾ ਹੈ** ਜਦੋਂ `LogisticRegression` ਨੂੰ ਇਸ ਵਿੱਚ ਲਪੇਟਿਆ ਜਾਂਦਾ ਹੈ [`OneVsRestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html). ਇਹ ਹਰ ਸ਼੍ਰੇਣੀ ਲਈ ਇੱਕ ਬਾਈਨਰੀ ਵਰਗੀਕਰਤਾ ਨੂੰ ਸਿਖਲਾਈ ਦਿੰਦਾ ਹੈ ਅਤੇ ਸਾਨੂੰ ਉਹ `liblinear` ਸੋਲਵਰ ਵਰਤਣ ਦਿੰਦਾ ਹੈ, ਜੋ ਸਿਰਫ਼ ਬਾਈਨਰੀ ਵਰਗੀਕਰਨ ਦਾ ਸਮਰਥਨ ਕਰਦਾ ਹੈ।
- **ਮਲਟੀਨੋਮਿਅਲ ਕਰਾਸ-ਐਂਟਰੋਪੀ ਨੁਕਸਾਨ ਵਰਤਦਾ ਹੈ** ਜਦੋਂ `LogisticRegression` ਨੂੰ ਸਿੱਧੇ ਤੌਰ ’ਤੇ ਅਜਿਹੇ ਸੋਲਵਰ ਨਾਲ ਵਰਤਿਆ ਜਾਂਦਾ ਹੈ ਜੋ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਵਰਗੀਕਰਨ ਦਾ ਸਮਰਥਨ ਕਰਦਾ ਹੈ, ਜਿਵੇਂ ਕਿ `lbfgs`, `sag`, `saga`, ਜਾਂ `newton-cg`.

> 🎓 ਇੱਥੇ ‘ਯੋਜਨਾ’ ਜਾਂ ਤਾਂ ‘ovr’ ਹੋ ਸਕਦੀ ਹੈ (one-vs-rest) ਜਾਂ ‘multinomial’। ਕਿਉਂਕਿ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਅਸਲ ਵਿੱਚ ਬਾਈਨਰੀ ਵਰਗੀਕਰਨ ਦੇ ਸਮਰਥਨ ਲਈ ਬਣਾਇਆ ਗਿਆ ਹੈ, ਇਹ ਯੋਜਨਾਵਾਂ ਇਸਨੂੰ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਵਰਗੀਕਰਨ ਦੇ ਕੰਮ ਬਿਹਤਰ ਢੰਗ ਨਾਲ ਸੰਭਾਲਣ ਵਿੱਚ ਮਦਦ ਕਰਦੀਆਂ ਹਨ। [ਸਰੋਤ](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 ‘ਸੋਲਵਰ’ ਦੀ ਪਰਿਭਾਸ਼ਾ “ਅਨੁਕੂਲਨ ਸਮੱਸਿਆ ਵਿੱਚ ਵਰਤਣ ਵਾਲਾ ਐਲਗੋਰਿਦਮ” ਵਜੋਂ ਦਿੱਤੀ ਜਾਂਦੀ ਹੈ। [ਸਰੋਤ](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

Scikit-learn ਇਹ ਸਾਰਣੀ ਦਿੰਦਾ ਹੈ, ਜੋ ਸਮਝਾਉਂਦੀ ਹੈ ਕਿ ਵੱਖ-ਵੱਖ ਕਿਸਮਾਂ ਦੇ ਡੇਟਾ ਢਾਂਚਿਆਂ ਨਾਲ ਜੁੜੀਆਂ ਵੱਖ-ਵੱਖ ਚੁਣੌਤੀਆਂ ਨੂੰ ਸੋਲਵਰ ਕਿਵੇਂ ਸੰਭਾਲਦੇ ਹਨ:

![ਸੋਲਵਰ](../../../../translated_images/pa/solvers.5fc648618529e627.webp)

## ਅਭਿਆਸ - ਡੇਟਾ ਨੂੰ ਵੰਡੋ

ਆਪਣੇ ਪਹਿਲੇ ਸਿਖਲਾਈ ਪ੍ਰਯੋਗ ਲਈ ਅਸੀਂ ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ’ਤੇ ਧਿਆਨ ਦੇ ਸਕਦੇ ਹਾਂ, ਕਿਉਂਕਿ ਤੁਸੀਂ ਪਿਛਲੇ ਪਾਠ ਵਿੱਚ ਇਸ ਬਾਰੇ ਸਿੱਖਿਆ ਸੀ।
ਕਾਲ ਕਰਕੇ ਆਪਣੇ ਡੇਟਾ ਨੂੰ ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਸਮੂਹਾਂ ਵਿੱਚ ਵੰਡੋ `train_test_split()`, ਅਤੇ ਸ਼੍ਰੇਣੀਆਂ ਦੇ ਅਨੁਪਾਤ ਨੂੰ ਬਰਕਰਾਰ ਰੱਖੋ `stratify`. ਫਿਰ SMOTE ਸਿਰਫ਼ ਸਿਖਲਾਈ ਡੇਟਾ ’ਤੇ ਲਾਗੂ ਕਰੋ:

```python
from imblearn.over_sampling import SMOTE

X_train, X_test, y_train, y_test = train_test_split(
    cuisines_feature_df, cuisines_label_df, test_size=0.3,
    stratify=cuisines_label_df, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

ਜਾਂਚ ਸੈੱਟ ਨੂੰ ਕਦੇ ਵੀ ਮੁੜ-ਨਮੂਨਾਕ੍ਰਿਤ ਨਾ ਕਰੋ: ਇਸ ਵਿੱਚ ਸਿਰਫ਼ ਕੁਦਰਤੀ ਸ਼੍ਰੇਣੀ-ਵੰਡ ਵਾਲੀਆਂ ਮੂਲ ਰੈਸਿਪੀਆਂ ਹੀ ਹੋਣੀਆਂ ਚਾਹੀਦੀਆਂ ਹਨ। ਵੰਡਣ ਤੋਂ ਪਹਿਲਾਂ SMOTE ਲਾਗੂ ਕਰਨ ਨਾਲ ਸਿਖਲਾਈ ਅਤੇ ਜਾਂਚ ਸੈੱਟਾਂ ਵਿਚਕਾਰ ਜਾਣਕਾਰੀ ਲੀਕ ਹੁੰਦੀ ਹੈ ਅਤੇ ਮੁਲਾਂਕਣ ਦੇ ਅੰਕ ਵਧੇ ਹੋਏ ਦਿਸ ਸਕਦੇ ਹਨ।

## ਅਭਿਆਸ - ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਲਾਗੂ ਕਰੋ

ਕਿਉਂਕਿ ਤੁਸੀਂ ਬਹੁ-ਸ਼੍ਰੇਣੀ ਮਾਮਲੇ ਦੀ ਵਰਤੋਂ ਕਰ ਰਹੇ ਹੋ, ਤੁਹਾਨੂੰ ਚੁਣਨਾ ਪਵੇਗਾ ਕਿ ਕਿਹੜੀ _ਯੋਜਨਾ_ ਵਰਤਣੀ ਹੈ ਅਤੇ ਕਿਹੜਾ _ਸੋਲਵਰ_ ਸੈੱਟ ਕਰਨਾ ਹੈ। LogisticRegression ਨੂੰ OneVsRestClassifier ਵਿੱਚ ਲਪੇਟੋ ਅਤੇ **liblinear** ਸੋਲਵਰ ਨਾਲ ਸਿਖਲਾਈ ਦਿਓ।

1. ਸੋਲਵਰ ਨੂੰ ਇਸ ’ਤੇ ਸੈੱਟ ਕਰਕੇ one-vs-rest ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਬਣਾਓ `liblinear`:

    ```python
    lr = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ਕੋਈ ਹੋਰ ਸੋਲਵਰ ਅਜ਼ਮਾਓ, ਜਿਵੇਂ `lbfgs`, ਜੋ ਅਕਸਰ ਡਿਫਾਲਟ ਵਜੋਂ ਸੈੱਟ ਹੁੰਦਾ ਹੈ

    > Note, use NumPy's [`ravel`](https://numpy.org/doc/stable/reference/generated/numpy.ravel.html) function to flatten your data when needed.

    The test accuracy is about **79%**. Results can vary with library versions.

1. ਡਾਟਾ ਦੀ ਇੱਕ ਕਤਾਰ ਦੀ ਜਾਂਚ ਕਰਕੇ ਤੁਸੀਂ ਇਸ ਮਾਡਲ ਨੂੰ ਕੰਮ ਕਰਦੇ ਹੋਏ ਦੇਖ ਸਕਦੇ ਹੋ (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ਨਤੀਜਾ ਪ੍ਰਿੰਟ ਕੀਤਾ ਜਾਂਦਾ ਹੈ:

   ```output
   ingredients: Index(['beef', 'beef_broth', 'cayenne', 'chinese_cabbage', 'egg', 'fish',
          'onion', 'roasted_sesame_seed', 'scallion', 'seaweed', 'shrimp',
          'soy_sauce', 'vegetable'],
         dtype='object')
   cuisine: korean
   ```

   ✅ ਕੋਈ ਹੋਰ ਕਤਾਰ ਨੰਬਰ ਅਜ਼ਮਾਓ ਅਤੇ ਨਤੀਜੇ ਜਾਂਚੋ

1. ਹੋਰ ਡੂੰਘਾਈ ਨਾਲ ਵੇਖਣ ਲਈ, ਤੁਸੀਂ ਇਸ ਭਵਿੱਖਬਾਣੀ ਦੀ ਸ਼ੁੱਧਤਾ ਜਾਂਚ ਸਕਦੇ ਹੋ:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ਨਤੀਜਾ ਪ੍ਰਿੰਟ ਕੀਤਾ ਜਾਂਦਾ ਹੈ — ਕੋਰੀਆਈ ਪਕਵਾਨ ਇਸਦਾ ਸਭ ਤੋਂ ਵਧੀਆ ਅਨੁਮਾਨ ਹੈ, ਅਤੇ ਇਸਦੀ ਸੰਭਾਵਨਾ ਵੀ ਕਾਫ਼ੀ ਚੰਗੀ ਹੈ:

    |          |        0 |
    | -------: | -------: |
    |   korean | 0.978346 |
    | japanese | 0.021337 |
    |  chinese | 0.000217 |
    |     thai | 0.000071 |
    |   indian | 0.000029 |

    ✅ Can you explain why the model is pretty sure this is a Korean cuisine?

1. ਜਿਵੇਂ ਤੁਸੀਂ ਰਿਗ੍ਰੈਸ਼ਨ ਵਾਲੇ ਪਾਠਾਂ ਵਿੱਚ ਕੀਤਾ ਸੀ, ਵਰਗੀਕਰਨ ਰਿਪੋਰਟ ਪ੍ਰਿੰਟ ਕਰਕੇ ਹੋਰ ਵੇਰਵੇ ਪ੍ਰਾਪਤ ਕਰੋ:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ਸਟੀਕਤਾ | ਰੀਕਾਲ | F1-ਸਕੋਰ | ਸਮਰਥਨ |
    | ------------ | --------- | ------ | -------- | ------- |
    | ਚੀਨੀ      | 0.72      | 0.71   | 0.72     | 133     |
    | ਭਾਰਤੀ       | 0.92      | 0.95   | 0.94     | 179     |
    | ਜਾਪਾਨੀ     | 0.62      | 0.68   | 0.65     | 96      |
    | ਕੋਰੀਆਈ       | 0.85      | 0.77   | 0.81     | 240     |
    | ਥਾਈ         | 0.70      | 0.77   | 0.73     | 87      |
    | ਸਟੀਕਤਾ     |           |        | 0.79     | 735     |
    | ਮੈਕਰੋ ਔਸਤ    | 0.76      | 0.78   | 0.77     | 735     |
    | ਭਾਰਿਤ ਔਸਤ | 0.80      | 0.79   | 0.79     | 735     |

## 🚀ਚੁਣੌਤੀ

ਇਸ ਪਾਠ ਵਿੱਚ, ਤੁਸੀਂ ਆਪਣੇ ਸਾਫ਼ ਕੀਤੇ ਡਾਟੇ ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਇੱਕ ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਮਾਡਲ ਬਣਾਇਆ ਹੈ, ਜੋ ਸਮੱਗਰੀਆਂ ਦੀ ਇੱਕ ਲੜੀ ਦੇ ਆਧਾਰ 'ਤੇ ਕਿਸੇ ਦੇਸ਼ ਦੇ ਪਕਵਾਨ ਦੀ ਭਵਿੱਖਬਾਣੀ ਕਰ ਸਕਦਾ ਹੈ। ਡਾਟੇ ਦਾ ਵਰਗੀਕਰਨ ਕਰਨ ਲਈ Scikit-learn ਵੱਲੋਂ ਦਿੱਤੇ ਕਈ ਵਿਕਲਪਾਂ ਨੂੰ ਪੜ੍ਹਨ ਲਈ ਕੁਝ ਸਮਾਂ ਕੱਢੋ। ਪਰਦੇ ਪਿੱਛੇ ਕੀ ਹੁੰਦਾ ਹੈ, ਇਹ ਸਮਝਣ ਲਈ 'solver' ਦੀ ਧਾਰਨਾ ਨੂੰ ਹੋਰ ਡੂੰਘਾਈ ਨਾਲ ਜਾਣੋ।

## [ਲੈਕਚਰ ਤੋਂ ਬਾਅਦ ਦੀ ਕਵਿਜ਼](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## ਦੁਹਰਾਈ ਅਤੇ ਸਵੈ-ਅਧਿਐਨ

ਲੌਜਿਸਟਿਕ ਰਿਗ੍ਰੈਸ਼ਨ ਦੇ ਪਿੱਛੇ ਦੇ ਗਣਿਤ ਬਾਰੇ ਥੋੜ੍ਹਾ ਹੋਰ ਜਾਣੋ [ਇਸ ਪਾਠ ਵਿੱਚ](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## ਅਸਾਈਨਮੈਂਟ 

[solvers ਦਾ ਅਧਿਐਨ ਕਰੋ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ਅਸਵੀਕਾਰੋਪਣ**:
ਇਸ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਏਆਈ ਅਨੁਵਾਦ ਸੇਵਾ [Co-op Translator](https://github.com/Azure/co-op-translator) ਦੀ ਵਰਤੋਂ ਕਰਕੇ ਕੀਤਾ ਗਿਆ ਹੈ। ਜਦੋਂ ਕਿ ਅਸੀਂ ਸਹੀਤਾਵਾਂ ਲਈ ਯਤਨਸ਼ੀਲ ਹਾਂ, ਕਿਰਪਾ ਕਰਕੇ ਧਿਆਨ ਰੱਖੋ ਕਿ ਸਵੈਚਾਲਿਤ ਅਨੁਵਾਦਾਂ ਵਿੱਚ ਗਲਤੀਆਂ ਜਾਂ ਅਸਮੱਤਿਆਵਾਂ ਹੋ ਸਕਦੀਆਂ ਹਨ। ਮੂਲ ਦਸਤਾਵੇਜ਼ ਆਪਣੀ ਮੂਲ ਭਾਸ਼ਾ ਵਿੱਚ ਅਧਿਕਾਰਕ ਸਰੋਤ ਮੰਨਿਆ ਜਾਣਾ ਚਾਹੀਦਾ ਹੈ। ਜਰੂਰੀ ਜਾਣਕਾਰੀ ਲਈ, ਪੇਸ਼ੇਵਰ ਮਨੁੱਖੀ ਅਨੁਵਾਦ ਦੀ ਸਿਫ਼ਾਰਸ਼ ਕੀਤੀ ਜਾਂਦੀ ਹੈ। ਅਸੀਂ ਇਸ ਅਨੁਵਾਦ ਦੇ ਉਪਯੋਗ ਤੋਂ ਪੈਦਾ ਹੋਣ ਵਾਲੀਆਂ ਕਿਸੇ ਵੀ ਗਲਤਫਹਿਮੀਆਂ ਜਾਂ ਗਲਤ ਵਿਆਖਿਆਵਾਂ ਲਈ ਜਵਾਬਦੇਹ ਨਹੀਂ ਹਾਂ।
<!-- CO-OP TRANSLATOR DISCLAIMER END -->