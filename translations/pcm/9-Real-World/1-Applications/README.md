# Postscript: Machine learning for real-life use


![Summary of machine learning for real-life use in a sketchnote](../../../../translated_images/pcm/ml-realworld.26ee274671615577.webp)
> Sketchnote wey [Tomomi Imura](https://www.twitter.com/girlie_mac)

For this curriculum, you don learn plenty ways to prepare data for training and create machine learning models. You build one set of classic regression, clustering, classification, natural language processing, and time series models. Congratulations! Now, you fit dey wonder wetin all this one dey for... wetin be the real-life ways we fit use these models?

Even though AI don attract plenty interest for industry, and e usually dey use deep learning, classical machine learning models still get useful applications. You fit even dey use some of these applications today! For this lesson, you go explore how eight different industries and areas of expertise dey use these kinds of models to make their applications work better, more reliable, smarter, and more useful to users.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/49)

## 💰 Finance

Finance sector get plenty chances to use machine learning. Plenty problems for this area fit use ML models to solve am.

### Credit card fraud detection

We learn about [k-means clustering](../../5-Clustering/2-K-Means/README.md) earlier for the course, but how dem fit use am solve problems wey concern credit card fraud?

k-means clustering dey useful for one credit card fraud detection method wey dem dey call **outlier detection**. Outliers, or differences from the usual observations in one set of data, fit show us whether person dey use credit card normally or whether something unusual dey happen. As the paper wey link below show, you fit sort credit card data with k-means clustering algorithm and put each transaction for one cluster based on how much e look like outlier. Then, you fit check the clusters wey get the most risk for fraudulent and legitimate transactions.
[Reference](https://ijariie.com/manuscript/4783)

### Wealth management

For wealth management, one person or company dey manage investments for their clients. Their work na to protect and grow wealth for long term, so e important to choose investments wey go perform well.

One way to check how one particular investment dey perform na through statistical regression. [Linear regression](../../2-Regression/1-Tools/README.md) na useful tool to understand how one fund dey perform compared with some benchmark. We fit also work out whether the regression results get statistical significance, or how much dem fit affect client investments. You fit even expand your analysis more with multiple regression, where dem fit consider extra risk factors. To see example of how this one fit work for one specific fund, check the paper below wey dey evaluate fund performance with regression.
[Reference](http://www.brightwoodventures.com/evaluating-fund-performance-using-regression/)

## 🎓 Education

Education sector too na one very interesting area wey fit use ML. E get interesting problems to solve, like detecting cheating for tests or essays, or managing bias—whether person intend am or not—for marking.

### Predicting student behavior

[Coursera](https://www.coursera.org/), one online provider of open courses, get one very good tech blog wey dem dey discuss plenty engineering decisions. For this case study, dem draw one regression line to try check whether low NPS (Net Promoter Score) rating get any connection with whether students continue or stop the course.
[Reference](https://medium.com/coursera-engineering/controlled-regression-quantifying-the-impact-of-course-quality-on-learner-retention-31f956bd592a)

### Reducing bias

[Grammarly](https://grammarly.com), one writing assistant wey dey check spelling and grammar errors, dey use advanced [natural language processing systems](../../6-NLP/README.md) for all their products. Dem publish one interesting case study for their tech blog about how dem handle gender bias for machine learning, wey you learn about for our [introductory fairness lesson](../../1-Introduction/3-fairness/README.md).
[Reference](https://www.grammarly.com/blog/engineering/mitigating-gender-bias-in-autocorrect/)

## 👜 Retail

Retail sector fit surely benefit from ML, from creating better customer experience to stocking goods in the best way.

### Personalizing the customer experience

For Wayfair, one company wey dey sell home goods like furniture, e very important to help customers find the right products for their taste and needs. For this article, engineers from the company explain how dem dey use ML and NLP to "show customers the right results". One thing wey stand out be say, dem build their Query Intent Engine to use entity extraction, classifier training, asset and opinion extraction, and sentiment tagging on customer reviews. This na classic example of how NLP dey work for online retail.
[Reference](https://www.aboutwayfair.com/tech-innovation/how-we-use-machine-learning-and-natural-language-processing-to-empower-search)

### Inventory management

Innovative, fast-moving companies like [StitchFix](https://stitchfix.com), one service wey dey send clothes to customers, dey depend plenty on ML for recommendations and inventory management. Their styling teams dey work together with their merchandising teams. In fact: "one of our data scientists experiment with genetic algorithm and use am for clothes to predict which kind of clothing fit succeed, even though e never dey exist today. We carry am go the merchandise team and now dem fit use am as tool."
[Reference](https://www.zdnet.com/article/how-stitch-fix-uses-machine-learning-to-master-the-science-of-styling/)

## 🏥 Health Care

Health care sector fit use ML to improve research work and also solve logistics problems, like patients coming back to hospital or stopping diseases from spreading.

### Managing clinical trials

Toxicity for clinical trials na big worry for drug makers. How much toxicity people fit accept? For this study, analysis of different clinical trial methods lead to one new way to predict the chances of clinical trial results. In particular, dem fit use random forest to produce one [classifier](../../4-Classification/README.md) wey fit tell the difference between groups of drugs.
[Reference](https://www.sciencedirect.com/science/article/pii/S2451945616302914)

### Managing hospital readmissions

Hospital care dey cost plenty, especially when patients need to come back again. This paper talk about one company wey dey use ML to predict the chance of readmission with [clustering](../../5-Clustering/README.md) algorithms. These clusters dey help analysts "find groups of readmissions wey fit get the same cause".
[Reference](https://healthmanagement.org/c/healthmanagement/issuearticle/hospital-readmissions-and-machine-learning)

### Disease management

During COVID-19 pandemic, researchers compare SIR, linear regression, logistic-function, and ARIMA models to predict cases.
[Reference](https://www.aimspress.com/article/id/612750e1ba35de5c028ecb19)

## 🌲 Ecology and Green Tech

Nature and ecology get plenty sensitive systems where animals and nature dey affect each other. E important to measure these systems correctly and take the right action if something happen, like forest fire or drop in animal population.

### Forest management

You learn about [Reinforcement Learning](../../8-Reinforcement/README.md) for previous lessons. E fit really help when you dey try predict patterns for nature. In particular, person fit use am track ecological problems like forest fires and how invasive species dey spread. For Canada, one group of researchers use Reinforcement Learning to build forest wildfire dynamics models from satellite images. With one innovative "spatially spreading process (SSP)", dem picture forest fire as "the agent for any cell inside the landscape." "The actions wey fire fit take from one location at any time include spreading north, south, east, or west, or not spreading.

This method turn the usual RL setup upside down because the dynamics of the Markov Decision Process wey dey involved (MDP) na known function for how wildfire dey spread immediately." Read more about the classic algorithms wey this group use for the link below.
[Reference](https://www.frontiersin.org/articles/10.3389/fict.2018.00006/full)

### Tracking animal movement

Even though deep learning don cause big change for how people dey track animal movement visually (you fit build your own [polar bear tracker](https://docs.microsoft.com/learn/modules/build-ml-model-with-azure-stream-analytics/?WT.mc_id=academic-77952-leestott) here), classic ML still get place for this work.

Sensors for tracking farm animal movement and IoT dey use this kind visual processing, but more basic ML techniques dey useful to prepare data before processing. For example, for this paper, dem monitor and analyze sheep postures with different classifier algorithms. You fit recognize the ROC curve for page 335.
[Reference](https://druckhaus-hofmann.de/gallery/31-wj-feb-2020.pdf)

### ⚡️ Energy Management
  
For our lessons about [time series forecasting](../../7-TimeSeries/README.md), we talk about smart parking meters as a way for town to make money by understanding supply and demand. This article explain in detail how clustering, regression, and time series forecasting join together to help predict future energy use for Ireland, using data from smart meters.
[Reference](https://www.knime.com/sites/default/files/inline-images/knime_bigdata_energy_timeseries_whitepaper.pdf)

## 💼 Insurance

Insurance sector na another area wey dey use ML to build and improve useful financial and actuarial models. 

### Volatility Management

MetLife, one life insurance provider, dey open about how dem analyze and reduce volatility for their financial models. For this article, you go see binary and ordinal classification visualizations. You go also discover forecasting visualizations.
[Reference](https://web.archive.org/web/20260420150821/https://investments.metlife.com/content/dam/metlifecom/us/investments/insights/research-topics/macro-strategy/pdf/MetLifeInvestmentManagement_MachineLearnedRanking_070920.pdf) (saved copy)

## 🎨 Arts, Culture, and Literature

For arts, for example journalism, plenty interesting problems dey. Detecting fake news na big problem because people don prove say e dey influence people opinion and even bring down democracies. Museums fit also benefit from ML, from finding connections between artifacts to planning resources.

### Fake news detection

Detecting fake news don turn cat-and-mouse game for today media. For this article, researchers suggest say dem fit test one system wey combine several ML techniques wey we don study and deploy the best model: "This system dey use natural language processing to extract features from the data, then dem dey use these features to train machine learning classifiers like Naive Bayes, Support Vector Machine (SVM), Random Forest (RF), Stochastic Gradient Descent (SGD), and Logistic Regression(LR)."
[Reference](https://www.irjet.net/archives/V7/i6/IRJET-V7I6688.pdf)

This article show how combining different ML areas fit produce interesting results wey fit help stop fake news from spreading and causing real harm; for this case, the reason na rumors about COVID treatments wey cause mob violence.

### Museum ML

Museums dey near the start of AI revolution, where cataloging and digitizing collections and finding connections between artifacts dey become easier as technology dey improve. Projects like [In Codice Ratio](https://www.sciencedirect.com/science/article/abs/pii/S0306457321001035#:~:text=1.,studies%20over%20large%20historical%20sources.) dey help open up the secrets of collections wey people no fit access easily, like Vatican Archives. But museums fit also benefit from ML models for their business side.

For example, Art Institute of Chicago build models to predict wetin audiences like and when dem go attend exhibitions. The aim na to create visitor experiences wey fit each person and work well every time dem visit the museum. "During fiscal 2017, the model predict attendance and admissions with accuracy within 1 percent, Andrew Simnick, senior vice president for the Art Institute, talk."
[Reference](https://www.chicagobusiness.com/article/20180518/ISSUE01/180519840/art-institute-of-chicago-uses-data-to-make-exhibit-choices)

## 🏷 Marketing

### Customer segmentation

The best marketing strategies dey target customers in different ways based on different groups. Cluster analysis fit help identify customer groups for more targeted marketing. Learn more for this [overview of cluster analysis in marketing](https://business.adobe.com/blog/basics/cluster-analysis).

## 🚀 Challenge

Identify another sector wey fit benefit from some of the techniques you learn for this curriculum, and find out how e dey use ML.

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/50)

## Review & Self Study

The Wayfair data science team get some interesting videos about how dem dey use ML for their company. E worth am to [take a look](https://www.youtube.com/channel/UCe2PjkQXqOuwkW1gw6Ameuw/videos)!

## Assignment

[ML scavenger hunt](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->