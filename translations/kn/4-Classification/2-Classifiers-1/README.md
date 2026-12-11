# ಪಾಕಪದ್ಧತಿ ವರ್ಗೀಕರಣಗಳು 1

ಈ ಪಾಠದಲ್ಲಿ, ಪಾಕಪದ್ಧತಿಗಳ ಕುರಿತಾದ ಸಮತೋಲಿತ, ಸ್ವಚ್ಛ ಡೇಟಾದಿಂದ ತುಂಬಿರುವ ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಉಳಿಸಿದ ಡೇಟಾಸೆಟ್ ಅನ್ನು ಬಳಸುತ್ತೀರಿ.

ಈ ಡೇಟಾಸೆಟ್ ಅನ್ನು ವಿವಿಧ ವರ್ಗೀಕರಣಗಳೊಂದಿಗೆ _ಪದಾರ್ಥಗಳ ಗುಂಪಿನ ಆಧಾರದ ಮೇಲೆ ನಿರ್ದಿಷ್ಟ ರಾಷ್ಟ್ರೀಯ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸಲು_. ಬಳಸುತ್ತೀರಿ. ಹೀಗೆ ಮಾಡುವಾಗ, ವರ್ಗೀಕರಣ ಕಾರ್ಯಗಳಿಗಾಗಿ ಅಲ್ಗಾರಿದಮ್‌ಗಳನ್ನು ಬಳಸಬಹುದಾದ ಕೆಲವು ವಿಧಾನಗಳ ಕುರಿತು ಇನ್ನಷ್ಟು ತಿಳಿಯುತ್ತೀರಿ.

## [ಪೂರ್ವ-ಉಪನ್ಯಾಸ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/21)
# ತಯಾರಿ

ನೀವು ಪೂರ್ಣಗೊಳಿಸಿದ್ದೀರಿ ಎಂದು ಭಾವಿಸಿ [ಪಾಠ 1](../1-Introduction/README.md), _ಸ್ವಚ್ಛಗೊಳಿಸಿದ_cuisines.csv_ ಫೈಲ್ ಈ ನಾಲ್ಕು ಪಾಠಗಳ ಮೂಲ `/data` ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಇದೆಯೇ ಎಂದು ಖಚಿತಪಡಿಸಿಕೊಳ್ಳಿ.

## ಅಭ್ಯಾಸ - ರಾಷ್ಟ್ರೀಯ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸಿ

1. ಈ ಪಾಠದ _notebook.ipynb_ ಫೋಲ್ಡರ್‌ನಲ್ಲಿ ಕೆಲಸ ಮಾಡುತ್ತಾ, Pandas ಲೈಬ್ರರಿಯ ಜೊತೆಗೆ ಆ ಫೈಲ್ ಅನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳಿ:

    ```python
    import pandas as pd
    cuisines_df = pd.read_csv("../data/cleaned_cuisines.csv")
    cuisines_df.head()
    ```

    ಡೇಟಾ ಹೀಗಿದೆ:

|     | Unnamed: 0 | cuisine | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood | yam | yeast | yogurt | zucchini |
| --- | ---------- | ------- | ------ | -------- | ----- | ---------- | ----- | ------------ | ------- | -------- | --- | ------- | ----------- | ---------- | ----------------------- | ---- | ---- | --- | ----- | ------ | -------- |
| 0   | 0          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 1   | 1          | indian  | 1      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 2   | 2          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 3   | 3          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 0      | 0        |
| 4   | 4          | indian  | 0      | 0        | 0     | 0          | 0     | 0            | 0       | 0        | ... | 0       | 0           | 0          | 0                       | 0    | 0    | 0   | 0     | 1      | 0        |
  

1. ಈಗ, ಇನ್ನೂ ಕೆಲವು ಲೈಬ್ರರಿಗಳನ್ನು ಆಮದು ಮಾಡಿಕೊಳ್ಳಿ:

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score,precision_score,confusion_matrix,classification_report, precision_recall_curve
    from sklearn.svm import SVC
    import numpy as np
    ```

1. ತರಬೇತಿಗಾಗಿ X ಮತ್ತು y ನಿರ್ದೇಶಾಂಕಗಳನ್ನು ಎರಡು ಡೇಟಾಫ್ರೇಮ್‌ಗಳಾಗಿ ವಿಭಜಿಸಿ. `cuisine` ಲೇಬಲ್‌ಗಳ ಡೇಟಾಫ್ರೇಮ್ ಆಗಿರಬಹುದು:

    ```python
    cuisines_label_df = cuisines_df['cuisine']
    cuisines_label_df.head()
    ```

    ಇದು ಹೀಗಿರುತ್ತದೆ:

    ```output
    0    indian
    1    indian
    2    indian
    3    indian
    4    indian
    Name: cuisine, dtype: object
    ```

1. ಆ `Unnamed: 0` ಕಾಲಮ್ ಮತ್ತು `cuisine` ಕಾಲಮ್ ಅನ್ನು ತೆಗೆದುಹಾಕಿ, ಅದಕ್ಕೆ `drop()`ಎಂದು ಹೆಸರಿಸಿ. ಉಳಿದ ಡೇಟಾವನ್ನು ತರಬೇತಿ ನೀಡಬಹುದಾದ ವೈಶಿಷ್ಟ್ಯಗಳಾಗಿ ಉಳಿಸಿ:

    ```python
    cuisines_feature_df = cuisines_df.drop(['Unnamed: 0', 'cuisine'], axis=1)
    cuisines_feature_df.head()
    ```

    ನಿಮ್ಮ ವೈಶಿಷ್ಟ್ಯಗಳು ಹೀಗಿವೆ:

|      | almond | angelica | anise | anise_seed | apple | apple_brandy | apricot | armagnac | artemisia | artichoke |  ... | whiskey | white_bread | white_wine | whole_grain_wheat_flour | wine | wood |  yam | yeast | yogurt | zucchini |
| ---: | -----: | -------: | ----: | ---------: | ----: | -----------: | ------: | -------: | --------: | --------: | ---: | ------: | ----------: | ---------: | ----------------------: | ---: | ---: | ---: | ----: | -----: | -------: |
|    0 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    1 |      1 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    2 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    3 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      0 |        0 | 0 |
|    4 |      0 |        0 |     0 |          0 |     0 |            0 |       0 |        0 |         0 |         0 |  ... |       0 |           0 |          0 |                       0 |    0 |    0 |    0 |     0 |      1 |        0 | 0 |

ಈಗ ನಿಮ್ಮ ಮಾದರಿಗೆ ತರಬೇತಿ ನೀಡಲು ನೀವು ಸಿದ್ಧರಾಗಿದ್ದೀರಿ!

## ನಿಮ್ಮ ವರ್ಗೀಕರಣ ವಿಧಾನವನ್ನು ಆಯ್ಕೆಮಾಡುವುದು

ಈಗ ನಿಮ್ಮ ಡೇಟಾ ಸ್ವಚ್ಛವಾಗಿದ್ದು ತರಬೇತಿಗೆ ಸಿದ್ಧವಾಗಿದೆ; ಈ ಕೆಲಸಕ್ಕೆ ಯಾವ ಅಲ್ಗಾರಿದಮ್ ಬಳಸಬೇಕೆಂದು ನೀವು ನಿರ್ಧರಿಸಬೇಕು. 

Scikit-learn ವರ್ಗೀಕರಣವನ್ನು ಮೇಲ್ವಿಚಾರಿತ ಕಲಿಕೆಯ ಅಡಿಯಲ್ಲಿ ವರ್ಗೀಕರಿಸುತ್ತದೆ; ಆ ವಿಭಾಗದಲ್ಲಿ ವರ್ಗೀಕರಣ ಮಾಡಲು ಹಲವು ವಿಧಾನಗಳನ್ನು ಕಾಣಬಹುದು. [ವೈವಿಧ್ಯತೆ](https://scikit-learn.org/stable/supervised_learning.html) ಮೊದಲ ನೋಟಕ್ಕೆ ಗೊಂದಲಮಯವಾಗಿರುತ್ತದೆ. ಕೆಳಗಿನ ವಿಧಾನಗಳೆಲ್ಲವೂ ವರ್ಗೀಕರಣ ತಂತ್ರಗಳನ್ನು ಒಳಗೊಂಡಿವೆ:

- ರೇಖೀಯ ಮಾದರಿಗಳು
- ಬೆಂಬಲ ವೆಕ್ಟರ್ ಯಂತ್ರಗಳು
- ಸ್ಟೋಕಾಸ್ಟಿಕ್ ಗ್ರೇಡಿಯಂಟ್ ಡಿಸೆಂಟ್
- ಅತ್ಯಂತ ಸಮೀಪದ ನೆರೆಹೊರೆಯವರು
- ಗೌಸಿಯನ್ ಪ್ರಕ್ರಿಯೆಗಳು
- ನಿರ್ಧಾರ ವೃಕ್ಷಗಳು
- ಸಮೂಹ ವಿಧಾನಗಳು (ಮತದಾನ ವರ್ಗೀಕರಣ)
- ಬಹುವರ್ಗ ಮತ್ತು ಬಹು-ಔಟ್‌ಪುಟ್ ಅಲ್ಗಾರಿದಮ್‌ಗಳು (ಬಹುವರ್ಗ ಮತ್ತು ಬಹುಲೇಬಲ್ ವರ್ಗೀಕರಣ, ಬಹುವರ್ಗ-ಬಹುಔಟ್‌ಪುಟ್ ವರ್ಗೀಕರಣ)

> ನೀವು [ಡೇಟಾವನ್ನು ವರ್ಗೀಕರಿಸಲು ನ್ಯೂರಲ್ ನೆಟ್‌ವರ್ಕ್‌ಗಳನ್ನೂ](https://scikit-learn.org/stable/modules/neural_networks_supervised.html#classification)ಬಳಸಬಹುದು, ಆದರೆ ಅದು ಈ ಪಾಠದ ವ್ಯಾಪ್ತಿಗೆ ಸೇರಿಲ್ಲ.

### ಯಾವ ವರ್ಗೀಕರಣ ವಿಧಾನವನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು?

ಹಾಗಾದರೆ, ನೀವು ಯಾವ ವರ್ಗೀಕರಣ ವಿಧಾನವನ್ನು ಆಯ್ಕೆಮಾಡಬೇಕು? ಹಲವು ವಿಧಾನಗಳನ್ನು ಪ್ರಯೋಗಿಸಿ, ಉತ್ತಮ ಫಲಿತಾಂಶವನ್ನು ಹುಡುಕುವುದು ಪರೀಕ್ಷಿಸುವ ಒಂದು ಮಾರ್ಗವಾಗಿದೆ. Scikit-learn ರಚಿಸಿದ ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿ [ಪಕ್ಕಪಕ್ಕದ ಹೋಲಿಕೆಯನ್ನು](https://scikit-learn.org/stable/auto_examples/classification/plot_classifier_comparison.html) ನೀಡುತ್ತದೆ. ಇದು KNeighbors, SVC ಯ ಎರಡು ವಿಧಾನಗಳು, GaussianProcessClassifier, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier, AdaBoostClassifier, GaussianNB ಮತ್ತು QuadraticDiscrinationAnalysis ಅನ್ನು ಹೋಲಿಸಿ, ಫಲಿತಾಂಶಗಳನ್ನು ದೃಶ್ಯರೂಪದಲ್ಲಿ ತೋರಿಸುತ್ತದೆ: 

![ವರ್ಗೀಕರಣ ವಿಧಾನಗಳ ಹೋಲಿಕೆ](../../../../translated_images/kn/comparison.edfab56193a85e7f.webp)
> Scikit-learn ದಸ್ತಾವೇಜಿನಲ್ಲಿ ಸೃಷ್ಟಿಸಲಾದ ಗ್ರಾಫ್‌ಗಳು

> AutoML ಈ ಹೋಲಿಕೆಗಳನ್ನು ಕ್ಲೌಡ್‌ನಲ್ಲಿ ನಡೆಸುವ ಮೂಲಕ ಈ ಸಮಸ್ಯೆಯನ್ನು ಸುಲಭವಾಗಿ ಪರಿಹರಿಸುತ್ತದೆ; ಇದರಿಂದ ನಿಮ್ಮ ಡೇಟಾಗೆ ಅತ್ಯುತ್ತಮ ಅಲ್ಗಾರಿದಮ್ ಅನ್ನು ಆಯ್ಕೆಮಾಡಬಹುದು. ಇದನ್ನು [ಇಲ್ಲಿ](https://docs.microsoft.com/learn/modules/automate-model-selection-with-azure-automl/?WT.mc_id=academic-77952-leestott)

### ಇನ್ನೂ ಉತ್ತಮವಾದ ವಿಧಾನ

ಆದರೆ ಊಹಾಪೋಹದಿಂದ ಆಯ್ಕೆಮಾಡುವುದಕ್ಕಿಂತ, ಡೌನ್‌ಲೋಡ್ ಮಾಡಬಹುದಾದ ಈ [ML ಚೀಟ್ ಶೀಟ್‌ನಲ್ಲಿರುವ](https://docs.microsoft.com/azure/machine-learning/algorithm-cheat-sheet?WT.mc_id=academic-77952-leestott)ಆಲೋಚನೆಗಳನ್ನು ಅನುಸರಿಸುವುದು ಉತ್ತಮ ವಿಧಾನವಾಗಿದೆ. ಇಲ್ಲಿ, ನಮ್ಮ ಬಹುವರ್ಗದ ಸಮಸ್ಯೆಗೆ ಕೆಲವು ಆಯ್ಕೆಗಳಿವೆ ಎಂದು ಕಂಡುಕೊಳ್ಳುತ್ತೇವೆ:

![ಬಹುವರ್ಗದ ಸಮಸ್ಯೆಗಳಿಗಾಗಿ ಚೀಟ್ ಶೀಟ್](../../../../translated_images/kn/cheatsheet.07a475ea444d2223.webp)
> ಬಹುವರ್ಗ ವರ್ಗೀಕರಣದ ಆಯ್ಕೆಗಳನ್ನು ವಿವರಿಸುವ Microsoft ನ ಅಲ್ಗಾರಿದಮ್ ಚೀಟ್ ಶೀಟ್‌ನ ಒಂದು ವಿಭಾಗ

✅ ಈ ಚೀಟ್ ಶೀಟ್ ಅನ್ನು ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ, ಮುದ್ರಿಸಿ, ನಿಮ್ಮ ಗೋಡೆಯ ಮೇಲೆ ತೂಗುಹಾಕಿ!

### ತರ್ಕಬದ್ಧ ನಿರ್ಧಾರ

ನಮ್ಮಲ್ಲಿರುವ ನಿರ್ಬಂಧಗಳನ್ನು ಗಮನದಲ್ಲಿಟ್ಟುಕೊಂಡು, ಬೇರೆ ಬೇರೆ ವಿಧಾನಗಳನ್ನು ತರ್ಕಬದ್ಧವಾಗಿ ಪರಿಶೀಲಿಸಬಹುದೇ ಎಂದು ನೋಡೋಣ:

- **ನ್ಯೂರಲ್ ನೆಟ್‌ವರ್ಕ್‌ಗಳು ಅತಿಯಾಗಿ ಭಾರವಾಗಿವೆ**. ನಮ್ಮ ಡೇಟಾಸೆಟ್ ಸ್ವಚ್ಛವಾಗಿದ್ದರೂ ಚಿಕ್ಕದಾಗಿದೆ ಮತ್ತು ನಾವು ನೋಟ್‌ಬುಕ್‌ಗಳ ಮೂಲಕ ಸ್ಥಳೀಯವಾಗಿ ತರಬೇತಿ ನಡೆಸುತ್ತಿದ್ದೇವೆ; ಈ ಕಾರ್ಯಕ್ಕೆ ನ್ಯೂರಲ್ ನೆಟ್‌ವರ್ಕ್‌ಗಳು ಅತಿಯಾಗಿ ಭಾರವಾಗಿವೆ.
- **ಎರಡು-ವರ್ಗದ ವರ್ಗೀಕರಣ ವಿಧಾನ ಬೇಡ**. ನಾವು ಎರಡು-ವರ್ಗದ ವರ್ಗೀಕರಣ ವಿಧಾನವನ್ನು ಬಳಸುವುದಿಲ್ಲ; ಆದ್ದರಿಂದ one-vs-all ಆಯ್ಕೆಯನ್ನು ಕೈಬಿಡಬಹುದು. 
- **ನಿರ್ಧಾರ ವೃಕ್ಷ ಅಥವಾ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಕೆಲಸ ಮಾಡಬಹುದು**. ಬಹುವರ್ಗದ ಡೇಟಾಗೆ ನಿರ್ಧಾರ ವೃಕ್ಷ ಅಥವಾ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಕೆಲಸ ಮಾಡಬಹುದು. 
- **ಬಹುವರ್ಗದ ಬೂಸ್ಟೆಡ್ ನಿರ್ಧಾರ ವೃಕ್ಷಗಳು ಬೇರೆ ಸಮಸ್ಯೆಯನ್ನು ಪರಿಹರಿಸುತ್ತವೆ**. ಬಹುವರ್ಗದ ಬೂಸ್ಟೆಡ್ ನಿರ್ಧಾರ ವೃಕ್ಷವು ಶ್ರೇಯಾಂಕಗಳನ್ನು ನಿರ್ಮಿಸುವ ಉದ್ದೇಶದ ಕಾರ್ಯಗಳಂತಹ, ಪ್ಯಾರಾಮೀಟರ್‌ಗಳಿಲ್ಲದ ಕಾರ್ಯಗಳಿಗೆ ಹೆಚ್ಚು ಸೂಕ್ತವಾಗಿದೆ; ಆದ್ದರಿಂದ ಅದು ನಮಗೆ ಉಪಯುಕ್ತವಲ್ಲ.

### Scikit-learn ಬಳಸುವುದು 

ನಮ್ಮ ಡೇಟಾವನ್ನು ವಿಶ್ಲೇಷಿಸಲು Scikit-learn ಬಳಸುತ್ತೇವೆ. ಆದರೆ Scikit-learn ನಲ್ಲಿ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಬಳಸಲು ಹಲವು ವಿಧಾನಗಳಿವೆ. ರವಾನಿಸಬೇಕಾದ [ಪ್ಯಾರಾಮೀಟರ್‌ಗಳನ್ನು](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).  

ಪರಿಶೀಲಿಸಿ. ಮುಖ್ಯವಾಗಿ, Scikit-learn ಗೆ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ನಡೆಸಲು ಹೇಳುವಾಗ ನಾವು ನಿರ್ದಿಷ್ಟಪಡಿಸಬೇಕಾದ ಎರಡು ಪ್ರಮುಖ ಪ್ಯಾರಾಮೀಟರ್‌ಗಳು `multi_class` ಮತ್ತು `solver` ಆಗಿವೆ. ಈ `multi_class` ಮೌಲ್ಯವು ನಿರ್ದಿಷ್ಟ ವರ್ತನೆಯನ್ನು ಅನ್ವಯಿಸುತ್ತದೆ. solver‌ನ ಮೌಲ್ಯವು ಬಳಸಬೇಕಾದ ಅಲ್ಗಾರಿದಮ್ ಅನ್ನು ಸೂಚಿಸುತ್ತದೆ. ಎಲ್ಲ solver‌ಗಳನ್ನು ಎಲ್ಲ `multi_class` ಮೌಲ್ಯಗಳೊಂದಿಗೆ ಜೋಡಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ.

ದಸ್ತಾವೇಜಿನ ಪ್ರಕಾರ, ಬಹುವರ್ಗದ ಸಂದರ್ಭದಲ್ಲಿ, ತರಬೇತಿ ಅಲ್ಗಾರಿದಮ್:

- **one-vs-rest (OvR) ವಿಧಾನವನ್ನು ಬಳಸುತ್ತದೆ**, ಒಂದು ವೇಳೆ `multi_class` ಆಯ್ಕೆಯನ್ನು ಹೊಂದಿಸಿದರೆ `ovr`
- **ಕ್ರಾಸ್-ಎಂಟ್ರಪಿ ನಷ್ಟವನ್ನು ಬಳಸುತ್ತದೆ**, ಒಂದು ವೇಳೆ `multi_class` ಆಯ್ಕೆಯನ್ನು ಹೊಂದಿಸಿದರೆ `multinomial`. (ಪ್ರಸ್ತುತ `multinomial` ಆಯ್ಕೆಯು ‘lbfgs’, ‘sag’, ‘saga’ ಮತ್ತು ‘newton-cg’ solver‌ಗಳಿಗೆ ಮಾತ್ರ ಬೆಂಬಲಿತವಾಗಿದೆ.)"

> 🎓 ಇಲ್ಲಿನ 'scheme' ಎಂಬುದು 'ovr' (one-vs-rest) ಅಥವಾ 'multinomial' ಆಗಿರಬಹುದು. ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಅನ್ನು ಮೂಲತಃ ದ್ವಿವರ್ಗ ವರ್ಗೀಕರಣಕ್ಕೆ ಬೆಂಬಲ ನೀಡುವಂತೆ ವಿನ್ಯಾಸಗೊಳಿಸಿರುವುದರಿಂದ, ಈ ವಿಧಾನಗಳು ಬಹುವರ್ಗದ ವರ್ಗೀಕರಣ ಕಾರ್ಯಗಳನ್ನು ಉತ್ತಮವಾಗಿ ನಿರ್ವಹಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತವೆ. [ಮೂಲ](https://machinelearningmastery.com/one-vs-rest-and-one-vs-one-for-multi-class-classification/)

> 🎓 'solver' ಅನ್ನು "ಆಪ್ಟಿಮೈಸೇಶನ್ ಸಮಸ್ಯೆಯಲ್ಲಿ ಬಳಸಬೇಕಾದ ಅಲ್ಗಾರಿದಮ್" ಎಂದು ವ್ಯಾಖ್ಯಾನಿಸಲಾಗಿದೆ. [ಮೂಲ](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html?highlight=logistic%20regressio#sklearn.linear_model.LogisticRegression).

ವಿಭಿನ್ನ ರೀತಿಯ ಡೇಟಾ ರಚನೆಗಳಿಂದ ಉಂಟಾಗುವ ಸವಾಲುಗಳನ್ನು solver‌ಗಳು ಹೇಗೆ ನಿರ್ವಹಿಸುತ್ತವೆ ಎಂಬುದನ್ನು ವಿವರಿಸಲು Scikit-learn ಈ ಕೋಷ್ಟಕವನ್ನು ನೀಡುತ್ತದೆ:

![solver‌ಗಳು](../../../../translated_images/kn/solvers.5fc648618529e627.webp)

## ಅಭ್ಯಾಸ - ಡೇಟಾವನ್ನು ವಿಭಜಿಸಿ

ಹಿಂದಿನ ಪಾಠದಲ್ಲಿ ನೀವು ಇತ್ತೀಚೆಗೆ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಬಗ್ಗೆ ಕಲಿತಿರುವುದರಿಂದ, ನಮ್ಮ ಮೊದಲ ತರಬೇತಿ ಪ್ರಯತ್ನಕ್ಕೆ ಅದನ್ನೇ ಬಳಸಬಹುದು.
ಇದನ್ನು ಕರೆದು ನಿಮ್ಮ ಡೇಟಾವನ್ನು ತರಬೇತಿ ಮತ್ತು ಪರೀಕ್ಷಾ ಗುಂಪುಗಳಾಗಿ ವಿಭಜಿಸಿ `train_test_split()`:

```python
X_train, X_test, y_train, y_test = train_test_split(cuisines_feature_df, cuisines_label_df, test_size=0.3)
```

## ಅಭ್ಯಾಸ - ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ಅನ್ವಯಿಸಿ

ನೀವು ಬಹುವರ್ಗದ ಪ್ರಕರಣವನ್ನು ಬಳಸುತ್ತಿರುವುದರಿಂದ, ಯಾವ _ವಿಧಾನವನ್ನು_ ಬಳಸಬೇಕು ಮತ್ತು ಯಾವ _solver ಅನ್ನು_ ಹೊಂದಿಸಬೇಕು ಎಂದು ಆಯ್ಕೆಮಾಡಬೇಕು. ಬಹುವರ್ಗದ ಸೆಟ್ಟಿಂಗ್‌ನೊಂದಿಗೆ LogisticRegression ಬಳಸಿ ಮತ್ತು ತರಬೇತಿಗಾಗಿ **liblinear** solver ಅನ್ನು ಬಳಸಿ.

1. ಇದನ್ನು ಹೊಂದಿಸಿ ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ ರಚಿಸಿ multi_class ಇದಕ್ಕೆ ಹೊಂದಿಸಿ `ovr` ಮತ್ತು solver ಅನ್ನು ಇದಕ್ಕೆ ಹೊಂದಿಸಿ `liblinear`:

    ```python
    lr = LogisticRegression(multi_class='ovr',solver='liblinear')
    model = lr.fit(X_train, np.ravel(y_train))
    
    accuracy = model.score(X_test, y_test)
    print ("Accuracy is {}".format(accuracy))
    ```

    ✅ ಹೀಗೆ ಸಾಮಾನ್ಯವಾಗಿ ಡೀಫಾಲ್ಟ್ ಆಗಿ ಹೊಂದಿಸಿರುವ `lbfgs`ನಂತಹ ಬೇರೆ solver ಅನ್ನು ಪ್ರಯತ್ನಿಸಿ

    > Note, use Pandas [`ravel`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html) function to flatten your data when needed.

    The accuracy is good at over **80%**!

1. ಒಂದು ಡೇಟಾ ಸಾಲನ್ನು ಪರೀಕ್ಷಿಸುವ ಮೂಲಕ ಈ ಮಾದರಿಯ ಕಾರ್ಯವನ್ನು ನೀವು ನೋಡಬಹುದು (#50):

    ```python
    print(f'ingredients: {X_test.iloc[50][X_test.iloc[50]!=0].keys()}')
    print(f'cuisine: {y_test.iloc[50]}')
    ```

    ಫಲಿತಾಂಶವನ್ನು ಮುದ್ರಿಸಲಾಗಿದೆ:

   ```output
   ingredients: Index(['cilantro', 'onion', 'pea', 'potato', 'tomato', 'vegetable_oil'], dtype='object')
   cuisine: indian
   ```

   ✅ ಬೇರೆ ಸಾಲಿನ ಸಂಖ್ಯೆಯನ್ನು ಪ್ರಯತ್ನಿಸಿ, ಫಲಿತಾಂಶಗಳನ್ನು ಪರಿಶೀಲಿಸಿ

1. ಇನ್ನಷ್ಟು ಆಳವಾಗಿ ಪರಿಶೀಲಿಸಲು, ಈ ಮುನ್ಸೂಚನೆಯ ನಿಖರತೆಯನ್ನು ನೋಡಬಹುದು:

    ```python
    test= X_test.iloc[50].values.reshape(-1, 1).T
    proba = model.predict_proba(test)
    classes = model.classes_
    resultdf = pd.DataFrame(data=proba, columns=classes)
    
    topPrediction = resultdf.T.sort_values(by=[0], ascending = [False])
    topPrediction.head()
    ```

    ಫಲಿತಾಂಶವನ್ನು ಮುದ್ರಿಸಲಾಗಿದೆ — ಭಾರತೀಯ ಪಾಕಪದ್ಧತಿಯೇ ಇದರ ಅತ್ಯುತ್ತಮ ಊಹೆ, ಮತ್ತು ಸಂಭವನೀಯತೆಯೂ ಉತ್ತಮವಾಗಿದೆ:

    |          |        0 |
    | -------: | -------: |
    |   indian | 0.715851 |
    |  chinese | 0.229475 |
    | japanese | 0.029763 |
    |   korean | 0.017277 |
    |     thai | 0.007634 |

    ✅ Can you explain why the model is pretty sure this is an Indian cuisine?

1. ಹಿಂಜರಿತದ ಪಾಠಗಳಲ್ಲಿ ಮಾಡಿದಂತೆ, ವರ್ಗೀಕರಣ ವರದಿಯನ್ನು ಮುದ್ರಿಸುವ ಮೂಲಕ ಇನ್ನಷ್ಟು ವಿವರಗಳನ್ನು ಪಡೆಯಿರಿ:

    ```python
    y_pred = model.predict(X_test)
    print(classification_report(y_test,y_pred))
    ```

    |              | ನಿಖರತೆ | ರಿಕಾಲ್ | ಎಫ್1-ಸ್ಕೋರ್ | ಬೆಂಬಲ |
    | ------------ | --------- | ------ | -------- | ------- |
    | ಚೈನೀಸ್      | 0.73      | 0.71   | 0.72     | 229     |
    | ಭಾರತೀಯ       | 0.91      | 0.93   | 0.92     | 254     |
    | ಜಪಾನೀಸ್     | 0.70      | 0.75   | 0.72     | 220     |
    | ಕೊರಿಯನ್       | 0.86      | 0.76   | 0.81     | 242     |
    | ಥಾಯ್         | 0.79      | 0.85   | 0.82     | 254     |
    | ನಿಖರತೆ     |           |        | 0.80     | 1199    |
    | ಮ್ಯಾಕ್ರೋ ಸರಾಸರಿ    | 0.80      | 0.80   | 0.80     | 1199    |
    | ತೂಕಿತ ಸರಾಸರಿ | 0.80      | 0.80   | 0.80     | 1199    |

## 🚀ಸವಾಲು

ಈ ಪಾಠದಲ್ಲಿ, ಪದಾರ್ಥಗಳ ಸರಣಿಯ ಆಧಾರದ ಮೇಲೆ ರಾಷ್ಟ್ರೀಯ ಪಾಕಪದ್ಧತಿಯನ್ನು ಊಹಿಸಬಲ್ಲ ಯಂತ್ರ ಕಲಿಕೆಯ ಮಾದರಿಯನ್ನು ನಿರ್ಮಿಸಲು ನಿಮ್ಮ ಸ್ವಚ್ಛಗೊಳಿಸಿದ ಡೇಟಾವನ್ನು ಬಳಸಿದ್ದೀರಿ. ಡೇಟಾವನ್ನು ವರ್ಗೀಕರಿಸಲು Scikit-learn ಒದಗಿಸುವ ಹಲವು ಆಯ್ಕೆಗಳನ್ನು ಓದಲು ಸ್ವಲ್ಪ ಸಮಯ ತೆಗೆದುಕೊಳ್ಳಿ. ತೆರೆಮರೆಯಲ್ಲಿ ಏನು ನಡೆಯುತ್ತದೆ ಎಂಬುದನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು 'solver' ಪರಿಕಲ್ಪನೆಯನ್ನು ಇನ್ನಷ್ಟು ಆಳವಾಗಿ ಪರಿಶೀಲಿಸಿ.

## [ಉಪನ್ಯಾಸದ ನಂತರದ ರಸಪ್ರಶ್ನೆ](https://ff-quizzes.netlify.app/en/ml/quiz/22)

## ಪುನರವಲೋಕನ ಮತ್ತು ಸ್ವಯಂ ಅಧ್ಯಯನ

ಲಾಜಿಸ್ಟಿಕ್ ಹಿಂಜರಿತದ ಹಿಂದಿನ ಗಣಿತದ ಬಗ್ಗೆ ಇನ್ನಷ್ಟು ತಿಳಿಯಿರಿ [ಈ ಪಾಠದಲ್ಲಿ](https://people.eecs.berkeley.edu/~russell/classes/cs194/f11/lectures/CS194%20Fall%202011%20Lecture%2006.pdf)
## ಕಾರ್ಯಯೋಜನೆ 

[solvers ಅನ್ನು ಅಧ್ಯಯನ ಮಾಡಿ](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**ಅಸ್ವೀಕಾರ**:
ಈ ದಸ್ತಾವೇಜು AI ಅನುವಾದ ಸೇವೆ [Co-op Translator](https://github.com/Azure/co-op-translator) ಬಳಸಿ ಅನುವಾದಿಸಲಾಗಿದೆ. ನಾವು ನಿಖರತೆಯನ್ನು ಸಾಧಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತಿದ್ದರೂ, ದಯವಿಟ್ಟು ಗಮನಿಸಿ, ಸ್ವಯಂಚಾಲಿತ ಅನುವಾದಗಳಲ್ಲಿ ದೋಷಗಳು ಅಥವಾ ಅಸಡ್ಡೆಗಳು ಇರಬಹುದು. ಮೂಲ ಭಾಷೆಯಲ್ಲಿರುವ ಮೂಲ ದಸ್ತಾವೇಜು ಪ್ರಾಮಾಣಿಕ ಮೂಲವೆಂದು ಪರಿಗಣಿಸಬೇಕು. ಪ್ರಮುಖ ಮಾಹಿತಿಗಾಗಿ, ವೃತ್ತಿಪರ ಮಾನವ ಅನುವಾದವನ್ನು ಶಿಫಾರಸು ಮಾಡಲಾಗುತ್ತದೆ. ಈ ಅನುವಾದವನ್ನು ಬಳಸುವ ಮೂಲಕ ಉಂಟಾಗುವ ಯಾವುದೇ ತಪ್ಪು ಅರ್ಥಗಳ ಅಥವಾ ತಪ್ಪು ವ್ಯಾಖ್ಯಾನಗಳ ಬಗ್ಗೆ ನಾವು ಹೊಣೆಗಾರರಲ್ಲ.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->