# Build regression model wit Scikit-learn: regression for four ways

## Note for beginners

Dem dey use linear regression wen we wan predict one **number value** (for example, house price, temperature, or sales).
E dey work by finding one straight line wey represent the relationship between input features and the output pass well.

For dis lesson, we go focus on understanding the idea before we explore more advanced regression techniques.
![Infographic about linear regression and polynomial regression](../../../../translated_images/pcm/linear-polynomial.5523c7cb6576ccab.webp)
> Infographic na by [Dasani Madipalli](https://twitter.com/dasani_decoded)
## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/13)

> ### [Dis lesson dey available for R!](../../../../2-Regression/3-Linear/solution/R/lesson_3.html)
### Introduction 

So far, you don explore wetin regression mean using sample data wey we gather from the pumpkin pricing dataset wey we go use throughout dis lesson. You don also show am with Matplotlib.

Now you ready to learn more about regression for ML. Visualization dey help you understand data, but the real power of Machine Learning come from _training models_. Dem dey train models with old data so dem fit automatically capture how data dey relate, and dem dey help you predict results for new data wey the model never see before.

For dis lesson, you go learn more about two types of regression: _basic linear regression_ and _polynomial regression_, together with some of the maths wey dey behind these techniques. These models go help us predict pumpkin prices based on different input data. 

[![ML for beginners - Understanding Linear Regression](https://img.youtube.com/vi/CRxFT8oTDMg/0.jpg)](https://youtu.be/CRxFT8oTDMg "ML for beginners - Understanding Linear Regression")

> 🎥 Click the image above to watch short video wey explain linear regression.

> Throughout dis curriculum, we assume say you sabi small maths, and we dey try make am easy for students wey come from other fields, so look out for notes, 🧮 maths callouts, diagrams, and other learning tools wey go help you understand.

### Wetin you need to know first

You suppose don sabi the structure of the pumpkin data wey we dey examine by now. You fit find am already loaded and cleaned inside the _notebook.ipynb_ file. Inside the file, the pumpkin price dey show per bushel inside one new data frame. Make sure say you fit run these notebooks inside kernels for Visual Studio Code.

### Preparation

As reminder, you dey load dis data so you fit ask am questions. 

- Wetin time best to buy pumpkins? 
- Wetin price I fit expect for one case of miniature pumpkins?
- Make I buy dem for half-bushel baskets or one 1 1/9 bushel box?
Make we continue to dig into dis data.

For the previous lesson, you create one Pandas data frame and put part of the original dataset inside am, making the prices standard per bushel. But by doing dat, you fit gather only about 400 data points, and only for the fall months. 

Check the data wey we don load inside the notebook wey come with dis lesson. The data don load already, and dem don draw one scatterplot first to show month data. Maybe we fit get more details about the kind of data by cleaning am more.

## One linear regression line

As you learn for Lesson 1, the aim of linear regression exercise na to fit draw one line wey go:

- **Show how variables relate**. Show the relationship between variables
- **Make predictions**. Make accurate predictions about where one new data point go fall compared with that line. 
 
E dey common for **Least-Squares Regression** to draw dis kind line. The term "Least-Squares" mean the process of reducing the total error for our model. For every data point, we measure the up-and-down distance (wey dem call residual) between the real point and our regression line.  

We square these distances for two main reasons:  

1. **Size pass direction:** We wan treat error of -5 the same way as error of +5. Squaring make all values positive.  

2. **Punish outliers:** Squaring give bigger errors more weight, so the line go stay closer to points wey dey far away.  

Then we go add all these squared values together. Our aim na to find the exact line wey this final sum go be the smallest (the smallest value wey possible)—na why dem call am "Least-Squares".  

> **🧮 Show me the maths** 
> 
> Dem dey call dis line _line of best fit_ and we fit write am as [one equation](https://en.wikipedia.org/wiki/Simple_linear_regression): 
> 
> ```
> Y = a + bX
> ```
>
> `X` na the 'explanatory variable'. `Y` na the 'dependent variable'. The slope of the line na `b` and `a` na the y-intercept, wey mean the value of `Y` wen `X = 0`. 
>
>![calculate the slope](../../../../translated_images/pcm/slope.f3c9d5910ddbfcf9.webp)
>
> First, calculate the slope `b`. Infographic na by [Jen Looper](https://twitter.com/jenlooper)
>
> In other words, if we refer to the original question about our pumpkin data: "predict the price of pumpkin per bushel by month", `X` go mean the price and `Y` go mean the month wey dem sell am. 
>
>![complete the equation](../../../../translated_images/pcm/calculation.a209813050a1ddb1.webp)
>
> Calculate the value of Y. If you dey pay around $4, e suppose be April! Infographic na by [Jen Looper](https://twitter.com/jenlooper)
>
> The maths wey calculate the line suppose show the slope of the line, and the intercept dey affect am too, or where `Y` dey when `X = 0`.
>
> You fit see how dem calculate these values for [Math is Fun](https://www.mathsisfun.com/data/least-squares-regression.html) website. Also visit [this Least-squares calculator](https://www.mathsisfun.com/data/least-squares-calculator.html) to see how the values of the numbers dey affect the line.

## Correlation

One more term wey you need understand na the **Correlation Coefficient** between given X and Y variables. You fit quickly see this coefficient with scatterplot. Plot wey the data points arrange for one neat line get high correlation, but plot wey the data points scatter everywhere between X and Y get low correlation.

One good linear regression model go get high (wey near 1 pass 0) Correlation Coefficient using the Least-Squares Regression method with one regression line.

✅ Run the notebook wey come with dis lesson and check the Month-to-Price scatterplot. From wetin you see for the scatterplot, e look like say the data wey connect Month to Price for pumpkin sales get high or low correlation? E go change if you use more detailed measure instead of `Month`, for example *day of the year* (wey mean number of days since the year start)?

For the code wey dey below, we go assume say we don clean the data and get one data frame wey dem call `new_pumpkins`, like dis one:

ID | Month | DayOfYear | Variety | City | Package | Low Price | High Price | Price
---|-------|-----------|---------|------|---------|-----------|------------|-------
70 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364
71 | 9 | 267 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
72 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 18.0 | 18.0 | 16.363636
73 | 10 | 274 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 17.0 | 17.0 | 15.454545
74 | 10 | 281 | PIE TYPE | BALTIMORE | 1 1/9 bushel cartons | 15.0 | 15.0 | 13.636364

> You fit find the code wey dey clean the data for [`notebook.ipynb`](notebook.ipynb). We don do the same cleaning steps as the previous lesson, and calculate `DayOfYear` column with this expression: 

```python
day_of_year = pd.to_datetime(pumpkins['Date']).apply(lambda dt: (dt-datetime(dt.year,1,1)).days)
```

Now wey you don understand the maths behind linear regression, make we create Regression model to see if we fit predict which pumpkin package go get the best pumpkin prices. Person wey dey buy pumpkins for holiday pumpkin patch fit want this information so dem fit make the best choices when buying pumpkin packages for the patch.

## Searching for Correlation

[![ML for beginners - Looking for Correlation: The Key to Linear Regression](https://img.youtube.com/vi/uoRq-lW2eQo/0.jpg)](https://youtu.be/uoRq-lW2eQo "ML for beginners - Looking for Correlation: The Key to Linear Regression")

> 🎥 Click the image above to watch short video wey explain correlation.

From the previous lesson, you don probably see say the average price for different months dey look like dis:

<img alt="Average price by month" src="../../../../translated_images/pcm/barchart.a833ea9194346d76.webp" width="50%"/>

This one suggest say some correlation suppose dey, and we fit try train linear regression model to predict the relationship between `Month` and `Price`, or between `DayOfYear` and `Price`. Na dis scatter plot show the second relationship:

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pcm/scatter-dayofyear.bc171c189c9fd553.webp" width="50%" /> 

Make we check whether correlation dey with the `corr` function:

```python
print(new_pumpkins['Month'].corr(new_pumpkins['Price']))
print(new_pumpkins['DayOfYear'].corr(new_pumpkins['Price']))
```

E look like say the correlation small well-well, -0.15 with `Month` and -0.17 with the `DayOfYear`, but another important relationship fit dey. E look like say different pumpkin types get different groups of prices. To confirm this idea, make we plot each pumpkin category with different color. If we pass one `ax` parameter to the `scatter` plotting function, we fit plot all points for the same graph:

```python
ax=None
colors = ['red','blue','green','yellow']
for i,var in enumerate(new_pumpkins['Variety'].unique()):
    df = new_pumpkins[new_pumpkins['Variety']==var]
    ax = df.plot.scatter('DayOfYear','Price',ax=ax,c=colors[i],label=var)
```

<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pcm/scatter-dayofyear-color.65790faefbb9d54f.webp" width="50%" /> 

Our investigation show say variety dey affect the total price pass the actual selling date. We fit see am with bar graph:

```python
new_pumpkins.groupby('Variety')['Price'].mean().plot(kind='bar')
```

<img alt="Bar graph of price vs variety" src="../../../../translated_images/pcm/price-by-variety.744a2f9925d9bcb4.webp" width="50%" /> 

For now, make we focus only on one pumpkin variety, the 'pie type', and see how the date dey affect the price:

```python
pie_pumpkins = new_pumpkins[new_pumpkins['Variety']=='PIE TYPE']
pie_pumpkins.plot.scatter('DayOfYear','Price') 
```
<img alt="Scatter plot of Price vs. Day of Year" src="../../../../translated_images/pcm/pie-pumpkins-scatter.d14f9804a53f927e.webp" width="50%" /> 

If we calculate the correlation between `Price` and `DayOfYear` using `corr` function, we go get something like `-0.27` - wey mean say e make sense to train predictive model.

> Before we train linear regression model, e important to make sure say our data clean. Linear regression no dey work well with missing values, so e make sense to remove all empty cells:

```python
pie_pumpkins = pie_pumpkins.dropna()
pie_pumpkins.info()
```

Another way na to fill those empty values with the mean values from the matching column.

## Simple Linear Regression

[![ML for beginners - Linear and Polynomial Regression using Scikit-learn](https://img.youtube.com/vi/e4c_UP2fSjg/0.jpg)](https://youtu.be/e4c_UP2fSjg "ML for beginners - Linear and Polynomial Regression using Scikit-learn")

> 🎥 Click the image above to watch short video wey explain linear and polynomial regression.

To train our Linear Regression model, we go use the **Scikit-learn** library.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
```

We go start by separating input values (features) and the output wey we expect (label) into different numpy arrays:

```python
X = pie_pumpkins['DayOfYear'].to_numpy().reshape(-1,1)
y = pie_pumpkins['Price']
```

> Note say we need do `reshape` on the input data so the Linear Regression package fit understand am properly. Linear Regression dey expect 2D-array as input, where each row of the array match one vector of input features. For our case, since we get only one input, we need array wey get shape N&times;1, where N na the size of the dataset.

Then, we need divide the data into train and test datasets, so we fit check our model after training am:

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
```

Last, e go take only two lines of code to train the real Linear Regression model. We go define the `LinearRegression` object, then fit am to our data with the `fit` method:

```python
lin_reg = LinearRegression()
lin_reg.fit(X_train,y_train)
```

Di `LinearRegression` object wey come after `fit`-ting get all di coefficients for di regression, wey you fit access wit `.coef_` property. For our case, na just one coefficient dey, and e suppose dey around `-0.017`. E mean say e look like say prices dey drop small as time dey go, but no too much—around 2 cents every day. We fit still access di point wey di regression cross Y-axis wit `lin_reg.intercept_` —e go dey around `21` for our case, wey dey show di price for di beginning of di year.

To see how accurate our model be, we fit predict prices for test dataset, then measure how close our predictions dey to di expected values. We fit do dis wit root mean square error (RMSE) metrics, wey be di square root of di average of all di squared differences between di expected and predicted value.

```python
pred = lin_reg.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')
```

Our error look like say e dey around 2 points, wey be ~17%. E no too good. Another sign of di model quality na di **coefficient of determination**, wey we fit get like dis:

```python
score = lin_reg.score(X_train,y_train)
print('Model determination: ', score)
```
If di value na 0, e mean say di model no dey use di input data, and e dey work like di *worst linear predictor*, wey simply be di average value of di result. Value of 1 mean say we fit predict every expected output perfectly. For our case, di coefficient dey around 0.06, wey no high at all.

We fit also draw di test data together wit di regression line to see better how regression dey work for our case:

```python
plt.scatter(X_test,y_test)
plt.plot(X_test,pred)
```

<img alt="Linear regression" src="../../../../translated_images/pcm/linear-results.f7c3552c85b0ed1c.webp" width="50%" />

## Polynomial Regression

Another kind of Linear Regression na Polynomial Regression. Sometimes variables get linear relationship—di bigger di pumpkin for volume, di higher di price—but sometimes we no fit draw dese relationships as plane or straight line. 

✅ Here be [some more examples](https://online.stat.psu.edu/stat501/Lesson09#polynomial-regression-examples) of data wey fit use Polynomial Regression

Look again at di relationship between Date and Price. You tink say we must analyze dis scatterplot wit straight line? Prices no fit dey change up and down? For dis case, you fit try polynomial regression.

✅ Polynomials na mathematical expressions wey fit contain one or more variables and coefficients

Polynomial regression dey create curved line to fit nonlinear data better. For our case, if we add one squared `DayOfYear` variable to di input data, we suppose fit our data wit parabolic curve, wey go get one minimum point somewhere inside di year.

Scikit-learn get one useful [pipeline API](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html?highlight=pipeline#sklearn.pipeline.make_pipeline) to join different data processing steps together. One **pipeline** na chain of **estimators**. For our case, we go create pipeline wey first add polynomial features to our model, then train di regression:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())

pipeline.fit(X_train,y_train)
```

To use `PolynomialFeatures(2)` mean say we go include all second-degree polynomials from di input data. For our case, e go just mean `DayOfYear`<sup>2</sup>, but if we get two input variables X and Y, dis go add X<sup>2</sup>, XY and Y<sup>2</sup>. We fit also use higher-degree polynomials if we want.

We fit use pipelines di same way as di original `LinearRegression` object; dat is, we fit `fit` di pipeline, then use `predict` to get di prediction results:

```python
pred = pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test,pred))
print(f'RMSE: {rmse:3.3} ({rmse/np.mean(pred)*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

To draw di smooth approximation curve, we use `np.linspace` to create one even range of input values, instead of drawing straight from di test data wey no dey ordered (wey go make di line zigzag):

```python
X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1,1)
y_range = pipeline.predict(X_range)

plt.scatter(X_test, y_test)
plt.plot(X_range, y_range)
```

Here be di graph wey show di test data and di approximation curve:

<img alt="Polynomial regression" src="../../../../translated_images/pcm/poly-results.ee587348f0f1f60b.webp" width="50%" />

If we use Polynomial Regression, we fit get small lower RMSE and higher determination, but no be by much. We need consider other features!

> You fit see say dem dey observe di lowest pumpkin prices around Halloween. How you go explain dis? 

🎃 Congratulations, you don create model wey fit help predict di price of pie pumpkins. You fit repeat di same steps for all pumpkin types, but dat one go tire person. Make we learn now how to include pumpkin variety for our model!

## Categorical Features

For perfect world, we want fit predict prices for different pumpkin varieties wit di same model. But di `Variety` column dey somehow different from columns like `Month`, because e get values wey no be numbers. Dem dey call dis kind columns **categorical**.

[![ML for beginners - Categorical Feature Predictions with Linear Regression](https://img.youtube.com/vi/DYGliioIAE0/0.jpg)](https://youtu.be/DYGliioIAE0 "ML for beginners - Categorical Feature Predictions with Linear Regression")

> 🎥 Click di image wey dey above to watch short video wey explain how to use categorical features.

Here you fit see how average price depend on variety:

<img alt="Average price by variety" src="../../../../translated_images/pcm/price-by-variety.744a2f9925d9bcb4.webp" width="50%" />

To include variety, first we need change am to number form, or **encode** am. We fit do dis in different ways:

* Simple **numeric encoding** go make table of different varieties, then replace each variety name wit index for di table. Dis no be di best idea for linear regression, because linear regression dey take di actual number value of di index, then add am to di result after multiplying am by some coefficient. For our case, di relationship between di index number and price no be linear at all, even if we make sure say di indices follow one particular order.
* **One-hot encoding** go replace di `Variety` column wit 4 different columns, one for each variety. Each column go contain `1` if di corresponding row na one particular variety, and `0` otherwise. Dis mean say linear regression go get four coefficients, one for each pumpkin variety, wey go set di “starting price” (or better put, “extra price”) for dat particular variety.

Di code wey dey below show how we fit one-hot encode one variety:

```python
pd.get_dummies(new_pumpkins['Variety'])
```

 ID | FAIRYTALE | MINIATURE | MIXED HEIRLOOM VARIETIES | PIE TYPE
----|-----------|-----------|--------------------------|----------
70 | 0 | 0 | 0 | 1
71 | 0 | 0 | 0 | 1
... | ... | ... | ... | ...
1738 | 0 | 1 | 0 | 0
1739 | 0 | 1 | 0 | 0
1740 | 0 | 1 | 0 | 0
1741 | 0 | 1 | 0 | 0
1742 | 0 | 1 | 0 | 0

To train linear regression wit one-hot encoded variety as input, na only to initialize `X` and `y` data the right way:

```python
X = pd.get_dummies(new_pumpkins['Variety'])
y = new_pumpkins['Price']
```

Di rest of di code na di same one we use above to train Linear Regression. If you try am, you go see say di mean squared error dey about di same, but di coefficient of determination don high well well (~77%). To make predictions even more accurate, we fit include more categorical features, plus numeric features like `Month` or `DayOfYear`. To get one big array of features, we fit use `join`:

```python
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']
```

Here we also include `City` and `Package` type, wey give us RMSE 2.84 (10.5%), and determination 0.94!

## Put Everything Together

To make di best model, we fit combine (one-hot encoded categorical + numeric) data from di example above wit Polynomial Regression. Here be di complete code wey you fit use:

```python
# set up training data
X = pd.get_dummies(new_pumpkins['Variety']) \
        .join(new_pumpkins['Month']) \
        .join(pd.get_dummies(new_pumpkins['City'])) \
        .join(pd.get_dummies(new_pumpkins['Package']))
y = new_pumpkins['Price']

# make train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# setup and train the pipeline
pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
pipeline.fit(X_train,y_train)

# predict results for test data
pred = pipeline.predict(X_test)

# calculate RMSE and determination
rmse = mean_squared_error(y_test, pred, squared=False)
print(f'RMSE: {rmse:3.3} ({rmse/pred.mean()*100:3.3}%)')

score = pipeline.score(X_train,y_train)
print('Model determination: ', score)
```

Dis suppose give us di best determination coefficient, almost 97%, and RMSE=2.23 (~8% prediction error).

| Model | RMSE | Determination |
|-------|-----|---------------|
| `DayOfYear` Linear | 2.77 (17.2%) | 0.07 |
| `DayOfYear` Polynomial | 2.73 (17.0%) | 0.08 |
| `Variety` Linear | 5.24 (19.7%) | 0.77 |
| All Features Linear | 2.84 (10.5%) | 0.94 |
| All Features Polynomial | 2.23 (8.25%) | 0.97 |

🏆 Well done! You don create four Regression models for one lesson, and improve di model quality reach 97%. For di last section about Regression, you go learn about Logistic Regression to identify categories. 

---
## 🚀Challenge

Test different variables for dis notebook to see how correlation dey match model accuracy.

## [Quiz after di lesson](https://ff-quizzes.netlify.app/en/ml/quiz/14)

## Review & Self Study

For dis lesson, we learn about Linear Regression. Other important kinds of Regression dey too. Read about Stepwise, Ridge, Lasso and Elasticnet techniques. One good course wey fit teach you more na di [Stanford Statistical Learning course](https://online.stanford.edu/courses/sohs-ystatslearning-statistical-learning)

## Assignment 

[Build one Model](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->