# Teknik dem for Machine Learning

Di process wey dem dey use build, use, and maintain machine learning models and di data wey dem dey use different well-well from plenty oda development workflows. For dis lesson, we go make di process clear, and show di main teknik dem wey you need sabi. You go:

- Sabi di processes wey dey under machine learning for high level.
- Explore basic concepts like 'models', 'predictions', and 'training data'.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/7)

[![ML for beginners - Teknik dem for Machine Learning](https://img.youtube.com/vi/4NGM0U2ZSHU/0.jpg)](https://youtu.be/4NGM0U2ZSHU "ML for beginners - Techniques of Machine Learning")

> 🎥 Click di image wey dey on top to watch short video wey go explain dis lesson.

## Introduction

For high level, di work of creating machine learning (ML) processes get plenty steps:

1. **Decide di question**. Most ML processes start by asking question wey simple conditional program or rules-based engine no fit answer. Most times, dem dey ask questions about predictions wey dem base on collection of data.
2. **Collect and prepare data**. To answer your question, you need data. Di quality and, sometimes, di quantity of your data go determine how well you fit answer di question wey you ask first. To make data visual na important part of dis phase. Dis phase still include dividing di data into training and testing groups to build model.
3. **Choose training method**. Depending on your question and di kind data wey you get, you need choose how you wan train model make e represent your data well and make accurate predictions from am. Na dis part of your ML process need special expertise and, many times, plenty experiments.
4. **Train di model**. Use your training data and different algorithms to train model make e recognize patterns for di data. Di model fit use internal weights wey you fit adjust to give some parts of di data more importance pass oda parts, so you fit build better model.
5. **Evaluate di model**. You go use data wey you never see before (your testing data) from di data wey you collect to check how di model dey perform.
6. **Tune parameters**. Based on how your model perform, you fit do di process again with different parameters, or variables, wey dey control how di algorithms wey dem use train di model go behave.
7. **Make prediction**. Use new inputs to test how accurate your model be.

## Wetin question to ask

Computers sabi well to find hidden patterns for data. Dis ability dey very useful for researchers wey get questions about one field wey dem no fit answer easily by creating rules engine wey dey work with conditions. For example, if na actuarial work, data scientist fit create rules by hand about how smokers and people wey no smoke dey die.

But when plenty oda variables enter di equation, ML model fit predict future death rates based on past health history more efficiently. One happier example na to predict di weather for April for one place, based on data wey include latitude, longitude, climate change, how near di ocean dey, jet stream patterns, and more.

✅ Dis [slide deck](https://www2.cisl.ucar.edu/sites/default/files/2021-10/0900%20June%2024%20Haupt_0.pdf) about weather models dey give historical perspective on how people use ML to analyze weather.  

## Tasks before building

Before you start to build your model, you get some tasks to finish. To test your question and form hypothesis based on predictions from model, you need identify and set up some things.

### Data

To answer your question with any kind certainty, you need plenty data of di correct type. You need do two things for dis stage:

- **Collect data**. Remember wetin di last lesson talk about fairness for data analysis, collect your data carefully. Pay attention to where di data come from, any bias wey e fit already get, and write down where e come from.
- **Prepare data**. Data preparation get some steps. You fit need combine data and normalize am if e come from different sources. You fit improve di data quality and quantity with different methods, like changing strings to numbers (as we do for [Clustering](../../5-Clustering/1-Visualize/README.md)). You fit also create new data based on di original (as we do for [Classification](../../4-Classification/1-Introduction/README.md)). You fit clean and edit di data (as we go do before di [Web App](../../3-Web-App/README.md) lesson). Last-last, depending on your training techniques, you fit need randomize am and shuffle am too.

✅ After you collect and process your data, take small time check whether di way e arrange fit help you answer di question wey you wan ask. E fit be say di data no go work well for di task wey you get, as we go discover for our [Clustering](../../5-Clustering/1-Visualize/README.md) lessons!

### Features and Target

One [feature](https://www.datasciencecentral.com/profiles/blogs/an-introduction-to-variable-and-feature-selection) na something wey you fit measure for your data. For plenty datasets, dem dey show am as column heading, like 'date', 'size' or 'color'. Your feature variable, wey dem usually represent as `X` for code, na di input variable wey dem go use train model.

Target na wetin you dey try predict. Target, wey dem usually represent as `y` for code, na di answer to di question wey you wan ask your data: for December, wetin **color** pumpkins go cost less? For San Francisco, which neighborhoods go get di best real estate **price**? Sometimes, dem dey call target label attribute too.

### Choose your feature variable

🎓 **Feature Selection and Feature Extraction** How you go know which variable to choose when you dey build model? You go probably use feature selection or feature extraction to choose di correct variables for di model wey go perform best. But dem no be di same thing: "Feature extraction dey create new features from functions of di original features, but feature selection dey return some of di features." ([source](https://wikipedia.org/wiki/Feature_selection))

### Make your data visual

One important part of di data scientist toolkit na di power to make data visual with some excellent libraries like Seaborn or MatPlotLib. If you show your data visually, e fit help you find hidden connections wey you fit use. Your visualizations fit also help you find bias or data wey no balance (as we go discover for [Classification](../../4-Classification/2-Classifiers-1/README.md)).

### Divide your dataset

Before training, you need divide your dataset into two or more parts wey no be di same size but still represent di data well.

- **Training**. Dem go fit dis part of di dataset to your model to train am. Dis group make up most of di original dataset.
- **Testing**. Test dataset na separate group of data, wey dem often gather from di original data, wey you go use confirm how di model wey dem build perform.
- **Validation**. Validation set na smaller separate group of examples wey you go use tune di model hyperparameters, or architecture, to improve di model. Depending on di size of your data and di question wey you dey ask, you fit no need to build dis third group (as we mention for [Time Series Forecasting](../../7-TimeSeries/1-Introduction/README.md)).

## Build model

Use your training data, your goal na to build model, or statistical representation of your data, with different algorithms to **train** am. When you train model, e dey see data and fit make assumptions about patterns wey e think say e don find, check, and accept or reject.

### Choose training method

Depending on your question and di kind data wey you get, you go choose method to train am. As you go through [Scikit-learn's documentation](https://scikit-learn.org/stable/user_guide.html) - wey we dey use for dis course - you fit explore plenty ways to train model. Depending on your experience, you fit need try different methods to build di best model. You go likely follow process wey data scientists dey use to evaluate how model perform: dem go give am data wey e never see, check accuracy, bias, and oda problems wey reduce quality, then choose di training method wey fit di task best.

### Train model

Now wey you get your training data, you ready to 'fit' am and create model. You go notice say for plenty ML libraries, you go see di code 'model.fit' - na dat time you go send your feature variable as array of values (wey dem usually call 'X') and one target variable (wey dem usually call 'y').

### Evaluate di model

Once training don finish (e fit take plenty rounds, or 'epochs', to train big model), you go fit evaluate di model quality by using test data to check how e perform. Dis data na part of di original data wey di model never analyze before. You fit print table of measurements about di quality of your model.

🎓 **Model fitting**

For machine learning, model fitting mean how accurate di basic function of di model be as e dey try analyze data wey e never see before.

🎓 **Underfitting** and **overfitting** na common problems wey dey reduce di model quality, because di model no fit di data well enough or e fit am too well. Dis one dey make di model predictions too close or too far from di training data. Overfit model dey predict training data too well because e don learn di details and noise for di data too well. Underfit model no dey accurate because e no fit analyze well di training data or data wey e never 'see'.

![overfitting model](../../../../translated_images/pcm/overfitting.1c132d92bfd93cb6.webp)
> Infographic by [Jen Looper](https://twitter.com/jenlooper)

## Tune parameters

Once you finish di first training, check di model quality and think about how to improve am by adjusting di 'hyperparameters'. Read more about di process [for di documentation](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters?WT.mc_id=academic-77952-leestott).

## Prediction

Na dis time you fit use completely new data to test how accurate your model be. For 'applied' ML, where you dey build web assets to use di model for production, dis process fit involve collecting input from users (for example, pressing button) to set variable and send am to di model for inference, or evaluation.

For dese lessons, you go learn how to use dese steps to prepare, build, test, evaluate, and make predictions - all di things wey data scientist dey do and more, as you dey move forward for your journey to become 'full stack' ML engineer.

---

## 🚀Challenge

Draw flow chart wey show di steps wey ML practitioner dey follow. Where you dey for di process now? Where you think say you go get wahala? Wetin look easy to you?

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/8)

## Review and Study by Yourself

Search online for interviews with data scientists wey dey talk about dia everyday work. See [one](https://www.youtube.com/watch?v=Z3IjgbbCEfs).

## Assignment

[Interview data scientist](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->