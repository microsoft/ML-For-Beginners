# Start wit Python and Scikit-learn for regression models

![Summary of regression dem for sketchnote](../../../../translated_images/pcm/ml-regression.4e4f70e3b3ed446e.webp)

> Sketchnote na [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz wey you go do before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/9)

> ### [Dis lesson dey available for R!](../../../../2-Regression/1-Tools/solution/R/lesson_1.html)

## Introduction

For dis four lessons, you go learn how to build regression models. We go soon talk about wetin dem dey do. But before you do anything, make sure say you get the correct tools to start!

For dis lesson, you go learn how to:

- Set up your computer for local machine learning work.
- Work wit Jupyter Notebooks.
- Use Scikit-learn, including how to install am.
- Explore linear regression wit practical exercise.

## Installations and settings

[![ML for beginners - Set up your tools make dem ready to build Machine Learning models](https://img.youtube.com/vi/-DfeD2k2Kj0/0.jpg)](https://youtu.be/-DfeD2k2Kj0 "ML for beginners -Setup your tools ready to build Machine Learning models")

> 🎥 Click di image wey dey above to watch short video wey show how to set up your computer for ML.

1. **Install Python**. Make sure say [Python](https://www.python.org/downloads/) don dey installed for your computer. You go use Python for plenty data science and machine learning work. Most computer systems already get Python installation. If you need guide to set am up, follow di [Python tutorial for Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   But some ways wey people dey use Python need one version of di software, while other ways need different version. Na why e good to work inside [virtual environment](https://docs.python.org/3/library/venv.html).

2. **Install Visual Studio Code**. Make sure say Visual Studio Code don dey installed for your computer. Follow dese instructions to [install Visual Studio Code](https://code.visualstudio.com/) for di basic installation. You go use Python inside Visual Studio Code for dis course, so you fit want learn how to [use Python inside Visual Studio Code](https://code.visualstudio.com/docs/python/python-tutorial).

   > Make yourself sabi Python well by working through dis collection of [Learn modules](https://docs.microsoft.com/users/jenlooper-2911/collections/mp1pagggd5qrq7?WT.mc_id=academic-77952-leestott)
   >
   > [![Set up Python wit Visual Studio Code](https://img.youtube.com/vi/yyQM70vi7V8/0.jpg)](https://youtu.be/yyQM70vi7V8 "Setup Python with Visual Studio Code")
   >
   > 🎥 Click di image wey dey above for video: how to use Python inside VS Code.

3. **Install Scikit-learn**, by following [dese instructions](https://scikit-learn.org/stable/install.html). Since you need make sure say you dey use Python 3, we recommend make you use virtual environment. Note say if you dey install dis library for M1 Mac, special instructions dey for di page wey di link above point to.

1. **Install Jupyter Notebook**. You go need to [install di Jupyter package](https://pypi.org/project/jupyter/).

## Your ML environment for writing code

You go use **notebooks** to develop your Python code and create machine learning models. Dis kind file na common tool for data scientists, and you fit identify dem by dia suffix or extension `.ipynb`.

Notebooks na interactive environment wey allow developer to write code, add notes, and write documentation around di code. Dis one dey very useful for projects wey involve experiments or research.

[![ML for beginners - Set up Jupyter Notebooks to start building regression models](https://img.youtube.com/vi/7E-jC8FLA2E/0.jpg)](https://youtu.be/7E-jC8FLA2E "ML for beginners - Set up Jupyter Notebooks to start building regression models")

> 🎥 Click di image wey dey above to watch short video wey show how to do dis exercise.

### Exercise - work wit notebook

For dis folder, you go find di file _notebook.ipynb_.

1. Open _notebook.ipynb_ inside Visual Studio Code.

   Jupyter server go start wit Python 3+ running. You go find areas for di notebook wey fit be `run`, pieces of code. You fit run code block by selecting di icon wey look like play button.

1. Select di `md` icon and add small markdown, then add dis text **# Welcome to your notebook**.

   Next, add some Python code.

1. Type **print('hello notebook')** inside di code block.
1. Select di arrow to run di code.

   You suppose see di statement wey don print:

    ```output
    hello notebook
    ```

![VS Code wit notebook wey don open](../../../../translated_images/pcm/notebook.4a3ee31f396b8832.webp)

You fit put comments beside your code to explain wetin e dey do inside di notebook.

✅ Take one minute think about how web developer work environment different from data scientist own.

## Start to use Scikit-learn

Now wey you don set up Python for your local environment, and you don sabi use Jupyter Notebooks, make you sabi use Scikit-learn well too (pronounce am `sci` like `science`). Scikit-learn get [plenty API tools](https://scikit-learn.org/stable/modules/classes.html#api-ref) wey go help you do ML work.

As dem talk for dia [website](https://scikit-learn.org/stable/getting_started.html), "Scikit-learn na open source machine learning library wey support supervised and unsupervised learning. E still provide different tools for fitting models, preprocessing data, selecting and evaluating models, and plenty other things."

For dis course, you go use Scikit-learn and other tools to build machine learning models for wetin we dey call 'traditional machine learning' work. We don deliberately leave out neural networks and deep learning, because dem go better fit our 'AI for Beginners' curriculum wey go soon come.

Scikit-learn dey make am easy to build models and evaluate dem for use. E mainly focus on using numeric data, and e get some ready-made datasets wey you fit use to learn. E still get pre-built models wey students fit try. Make we explore how to load data wey don already package and use built-in estimator to create your first ML model wit Scikit-learn and some basic data.

## Exercise - your first Scikit-learn notebook

> Dis tutorial get inspiration from di [linear regression example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_ols.html#sphx-glr-auto-examples-linear-model-plot-ols-py) wey dey Scikit-learn website.


[![ML for beginners - Your First Linear Regression Project in Python](https://img.youtube.com/vi/2xkXL5EUpS0/0.jpg)](https://youtu.be/2xkXL5EUpS0 "ML for beginners - Your First Linear Regression Project in Python")

> 🎥 Click di image wey dey above to watch short video wey show how to do dis exercise.

For di _notebook.ipynb_ file wey dey connected to dis lesson, clear all di cells by pressing di 'trash can' icon.

For dis section, you go work wit small dataset about diabetes wey dey inside Scikit-learn for learning. Imagine say you wan test treatment for patients wey get diabetes. Machine Learning models fit help you know which patients go respond better to di treatment, based on combination of variables. Even very basic regression model fit show information about variables when you display am, and dis fit help you arrange your theoretical clinical trials.

✅ Plenty kinds of regression methods dey, and di one wey you choose depend on di answer wey you dey look for. If you wan predict di likely height of person wey get certain age, you go use linear regression, because you dey look for **number value**. If you dey interested to find out whether dem suppose classify one kind of food as vegan or not, you dey look for **category assignment** so you go use logistic regression. You go learn more about logistic regression later. Think small about some questions wey you fit ask from data, and which of dese methods go fit better.

Make we start dis work.

### Import libraries

For dis work, we go import some libraries:

- **matplotlib**. E na useful [tool for drawing graphs](https://matplotlib.org/) and we go use am create line plot.
- **numpy**. [numpy](https://numpy.org/doc/stable/user/whatisnumpy.html) na useful library for handling numeric data for Python.
- **sklearn**. Dis na di [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) library.

Import some libraries wey go help you do your work.

1. Add imports by typing dis code:

   ```python
   import matplotlib.pyplot as plt
   import numpy as np
   from sklearn import datasets, linear_model, model_selection
   ```

   For di code above, you dey import `matplotlib`, `numpy` and you dey import `datasets`, `linear_model` and `model_selection` from `sklearn`. `model_selection` dey help split data into training and test sets.

### Di diabetes dataset

Di built-in [diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) get 442 data samples about diabetes, wit 10 feature variables. Some of dem include:

- age: age in years
- bmi: body mass index
- bp: average blood pressure
- s1 tc: T-Cells (one kind of white blood cell)

✅ Dis dataset include 'sex' as feature variable wey important for diabetes research. Plenty medical datasets dey use dis kind binary classification. Think small about how classifications like dis fit exclude some people from treatment.

Now, load di X and y data.

> 🎓 Remember, dis na supervised learning, and we need named 'y' target.

For new code cell, load di diabetes dataset by calling `load_diabetes()`. Di input `return_X_y=True` show say `X` go be data matrix, and `y` go be di regression target.

1. Add some print commands to show di shape of di data matrix and di first element:

    ```python
    X, y = datasets.load_diabetes(return_X_y=True)
    print(X.shape)
    print(X[0])
    ```

    Di response wey you dey get back na tuple. Wetin you dey do na to assign di first two values of di tuple to `X` and `y` respectively. Learn more [about tuples](https://wikipedia.org/wiki/Tuple).

    You can see that this data has 442 items shaped in arrays of 10 elements:

    ```text
    (442, 10)
    [ 0.03807591  0.05068012  0.06169621  0.02187235 -0.0442235  -0.03482076
    -0.04340085 -0.00259226  0.01990842 -0.01764613]
    ```

    ✅ Think small about how di data and regression target relate. Linear regression dey predict relationship between feature X and target variable y. You fit find di [target](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) for di diabetes dataset inside di documentation? Wetin dis dataset dey demonstrate, considering di target?

2. Next, select one part of dis dataset to plot by selecting di 3rd column. You fit do dis by using di `:` operator to select all rows, then select di 3rd column wit index (2). You fit also reshape di data into 2D array—as plotting require—by using `reshape(n_rows, n_columns)`. If one of di parameters na -1, e go calculate di matching dimension by itself.

   ```python
   X = X[:, 2]
   X = X.reshape((-1,1))
   ```

   ✅ Any time, print out di data to check its shape.

3. Now wey your data don ready for plotting, you fit see whether machine fit help find logical split between di numbers for dis dataset. To do dis, you need split both di data (X) and di target (y) into test and training sets. Scikit-learn get simple way to do dis; you fit split your test data for any point wey you choose.

   ```python
   X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.33)
   ```

4. Now you don ready to train your model! Load di linear regression model and train am wit your X and y training sets by using `model.fit()`:

    ```python
    model = linear_model.LinearRegression()
    model.fit(X_train, y_train)
    ```

    ✅ `model.fit()` na function wey you go see for plenty ML libraries like TensorFlow

5. Then, create prediction by using test data and di function `predict()`. You go use dis to draw line between data groups

    ```python
    y_pred = model.predict(X_test)
    ```

6. Now na time to show di data for plot. Matplotlib na very useful tool for dis work. Create scatterplot of all di X and y test data, and use di prediction to draw line for di best place between di model data groups.

    ```python
    plt.scatter(X_test, y_test,  color='black')
    plt.plot(X_test, y_pred, color='blue', linewidth=3)
    plt.xlabel('Scaled BMIs')
    plt.ylabel('Disease Progression')
    plt.title('A Graph Plot Showing Diabetes Progression Against BMI')
    plt.show()
    ```

   ![scatterplot wey show datapoints about diabetes](../../../../translated_images/pcm/scatterplot.ad8b356bcbb33be6.webp)

   ✅ Think small about wetin dey happen here. Straight line dey pass through plenty small data dots, but wetin e dey do exactly? You fit see how you suppose use dis line to predict where new data point wey you never see before go fit for di plot y axis? Try explain di practical use of dis model with your own words.

Congratulations, you don build your first linear regression model, create prediction with am, and show am for plot!

---
## 🚀Challenge

Plot different variable from dis dataset. Hint: edit dis line: `X = X[:,2]`. Considering di target for dis dataset, wetin you fit discover about how diabetes dey progress as disease?
## [Quiz wey you go do after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/10)

## Review and self-study

For dis tutorial, you work wit simple linear regression, instead of univariate or multiple linear regression. Read small about di differences between dese methods, or watch [dis video](https://www.coursera.org/lecture/quantifying-relationships-regression-models/linear-vs-nonlinear-categorical-variables-ai2Ef)

Read more about wetin regression mean, and think about the kind questions wey this method fit answer. Use this [tutorial](https://docs.microsoft.com/learn/modules/train-evaluate-regression-models?WT.mc_id=academic-77952-leestott) to make you understand am better.

## Assignment

[Another dataset](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->