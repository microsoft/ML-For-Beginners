# Postscript: Debugging Model for Machine Learning wit Responsible AI dashboard components
 

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/)
 
## Introduction

Machine learning dey affect our everyday life. AI dey enter some of the most important systems wey dey affect us as individuals and our society, from healthcare, finance, education, and employment. For example, systems and models dey involved for everyday decision-making work, like diagnosing health conditions or detecting fraud. Because of this, as AI dey advance and people dey adopt am faster, society expectations dey change and regulation dey increase to respond. We dey constantly see areas wey AI systems still no dey meet expectations; dem dey bring new challenges; and governments don dey start regulate AI solutions. So, e important make dem analyze these models to produce fair, reliable, inclusive, transparent, and accountable results for everybody.

For this curriculum, we go look practical tools wey fit help assess whether model get responsible AI issues. Traditional machine learning debugging techniques usually dey based on number calculations like combined accuracy or average error loss. Imagine wetin fit happen if the data wey you dey use build these models no get certain demographics, like race, gender, political view, religion, or e represent some demographics too much. Wetin if dem interpret the model output to favor some demographic? This fit make these sensitive feature groups show too much or too little, and cause fairness, inclusiveness, or reliability issues for the model. Another thing be say, dem dey see machine learning models as black boxes, so e hard to understand and explain wetin dey drive the model prediction. Na all these challenges data scientists and AI developers dey face when dem no get enough tools to debug and assess whether model dey fair or trustworthy.

For this lesson, you go learn how to debug your models wit:

-	**Error Analysis**: identify where for your data distribution the model dey get high error rates.
-	**Model Overview**: do comparison analysis across different data cohorts to discover differences for your model performance metrics.
-	**Data Analysis**: check where your data fit show too much or too little representation wey fit make your model favor one data demographic pass another.
-	**Feature Importance**: understand which features dey drive your model predictions for the global or local level.

## Wetin You Need Know Beforehand

As something wey you need do beforehand, abeg take the review [Responsible AI tools for developers](https://www.microsoft.com/ai/ai-lab-responsible-ai-dashboard)

> ![GIF about Responsible AI Tools](../../../../9-Real-World/2-Debugging-ML-Models/images/rai-overview.gif)

## Error Analysis

Traditional model performance metrics wey dem dey use measure accuracy mostly na calculations based on correct predictions versus wrong ones. For example, if model dey accurate 89% of the time and e get error loss of 0.001, dem fit consider am good performance. Errors no dey often spread evenly for your underlying dataset. You fit get model accuracy score of 89%, but discover say there are different parts of your data wey the model dey fail 42% of the time. These failure patterns for certain data groups fit cause fairness or reliability issues. E important to understand the areas wey the model dey perform well or no dey perform well. The data areas wey get plenty inaccuracies for your model fit turn out to be important data demographics.  

![Analyze and debug model errors](../../../../translated_images/pcm/ea-error-distribution.117452e1177c1dd8.webp)

The Error Analysis component for the RAI dashboard dey show how model failure dey spread across different cohorts wit tree visualization. This dey useful to identify features or areas wey get high error rate for your dataset. When you see where most of the model inaccuracies dey come from, you fit start investigate the main cause. You fit also create data cohorts to analyze. These data cohorts dey help for debugging to find out why model performance good for one cohort, but get errors for another.   

![Error Analysis](../../../../translated_images/pcm/ea-error-cohort.6886209ea5d438c4.webp)

The visual indicators for the tree map dey help you find the problem areas faster. For example, the darker red color wey a tree node get, the higher the error rate.  

Heat map na another visualization feature wey users fit use investigate error rate with one or two features, to find wetin dey cause model errors across the whole dataset or cohorts.

![Error Analysis Heatmap](../../../../translated_images/pcm/ea-heatmap.8d27185e28cee383.webp)

Use error analysis when you need to:

* Understand well how model failures dey spread across a dataset and across different input and feature dimensions.
* Break down the combined performance metrics to automatically discover cohorts wey get errors, so you fit plan targeted steps to reduce dem.

## Model Overview

To evaluate how well machine learning model dey perform, you need get complete understanding of how e dey behave. You fit do this by checking more than one metric, like error rate, accuracy, recall, precision, or MAE (Mean Absolute Error) to find differences among performance metrics. One performance metric fit look great, but another metric fit expose inaccuracies. Also, comparing the metrics across the whole dataset or cohorts fit show where the model dey perform well or no dey perform well. This dey especially important to see how the model dey perform for sensitive and non-sensitive features (for example, patient race, gender, or age) to discover possible unfairness wey the model fit get. For example, if you discover say the model dey make more errors for a cohort wey get sensitive features, this fit show possible unfairness for the model.

The Model Overview component for the RAI dashboard no just help analyze how data representation dey perform for a cohort, e also let users compare how the model dey behave across different cohorts.

![Dataset cohorts - model overview in RAI dashboard](../../../../translated_images/pcm/model-overview-dataset-cohorts.dfa463fb527a35a0.webp)

The component feature-based analysis function dey let users narrow down data subgroups inside one particular feature to identify unusual things for detailed level. For example, the dashboard get built-in intelligence to automatically create cohorts for a feature wey user select (for example, *"time_in_hospital < 3"* or *"time_in_hospital >= 7"*). This dey let user isolate one particular feature from a bigger data group to see whether e dey strongly affect the model outcomes wey get errors.

![Feature cohorts - model overview in RAI dashboard](../../../../translated_images/pcm/model-overview-feature-cohorts.c5104d575ffd0c80.webp)

The Model Overview component dey support two types of disparity metrics:

**Difference for model performance**: These groups of metrics dey calculate the disparity (difference) between the values of the performance metric wey dem select across data subgroups. Here be some examples:

* Difference for accuracy rate
* Difference for error rate
* Difference for precision
* Difference for recall
* Difference for mean absolute error (MAE)

**Difference for selection rate**: This metric dey show the difference for selection rate (favorable prediction) among subgroups. One example na difference for loan approval rates. Selection rate mean the fraction of data points for each class wey dem classify as 1 (for binary classification) or distribution of prediction values (for regression).

## Data Analysis

> "If you torture the data long enough, e go confess anything" - Ronald Coase

This statement sound extreme, but na true say person fit manipulate data to support any conclusion. Sometimes, this kind manipulation fit happen without person knowing. As humans, we all get bias, and e often hard to know consciously when you dey introduce bias into data. Making sure say AI and machine learning dey fair still be complex challenge. 

Data na big blind spot for traditional model performance metrics. You fit get high accuracy scores, but this no always show the hidden data bias wey fit dey inside your dataset. For example, if 27% of employees for a company dataset wey hold executive positions na women, while men na 73% for the same level, an AI model for job advertising wey dem train with this data fit target mostly men for senior-level job positions. This imbalance for data make the model prediction favor one gender. This show fairness issue because gender bias dey inside the AI model.  

The Data Analysis component for the RAI dashboard dey help identify areas wey get too much or too little representation for the dataset. E dey help users find the main cause of errors and fairness issues wey data imbalance or lack of representation for one data group cause. This dey let users see datasets based on predicted and actual outcomes, error groups, and specific features. Sometimes, when person discover data group wey no get enough representation, e fit also show say the model no dey learn well, and na why inaccuracies plenty. Model wey get data bias no just get fairness issue; e show say the model no inclusive or reliable.

![Data Analysis component for RAI Dashboard](../../../../translated_images/pcm/dataanalysis-cover.8d6d0683a70a5c1e.webp)


Use data analysis when you need to:

* Explore your dataset statistics by selecting different filters to divide your data into different dimensions (wey dem also dey call cohorts).
* Understand how your dataset dey spread across different cohorts and feature groups.
* Find out whether your findings about fairness, error analysis, and causality (wey come from other dashboard components) na because of how your dataset dey spread.
* Decide the areas wey you need collect more data from to reduce errors wey representation issues, label noise, feature noise, label bias, and similar things dey cause.

## Model Interpretability

Machine learning models usually be like black boxes. E fit hard to understand which important data features dey drive the model prediction. E important to explain clearly why model make one particular prediction. For example, if AI system predict say diabetic patient dey at risk of returning to hospital within less than 30 days, e suppose fit show the data wey support the prediction. These supporting data indicators dey bring transparency and help clinicians or hospitals make decisions with enough information. Also, being able to explain why model make prediction for one patient dey support accountability under health regulations. When you dey use machine learning models in ways wey affect people life, e crucial to understand and explain wetin dey influence how model dey behave. Model explainability and interpretability dey help answer questions for situations like:

* Model debugging: Why my model make this mistake? How I fit improve my model?
* Human-AI collaboration: How I fit understand and trust the model decisions?
* Regulatory compliance: My model dey meet legal requirements?

The Feature Importance component for the RAI dashboard dey help you debug and understand completely how model dey make predictions. E also be useful tool for machine learning professionals and decision-makers to explain and show evidence of features wey dey influence how model dey behave, for regulatory compliance. Next, users fit explore both global and local explanations to confirm which features dey drive the model prediction. Global explanations dey list the main features wey affect the model overall prediction. Local explanations dey show which features lead to the model prediction for one particular case. Being able to assess local explanations dey also help when you dey debug or audit one particular case, so you fit understand and explain better why model make correct or wrong prediction. 

![Feature Importance component for the RAI dashboard](../../../../translated_images/pcm/9-feature-importance.cd3193b4bba3fd4b.webp)

* Global explanations: For example, which features dey affect the overall behavior of diabetes hospital readmission model?
* Local explanations: For example, why dem predict say diabetic patient wey pass 60 years and don stay hospital before go return to hospital within 30 days, or no go return?

As you dey debug and check how model dey perform across different cohorts, Feature Importance dey show how much one feature dey affect each cohort. E dey help reveal unusual things when you compare how much the feature dey influence the model predictions wey get errors. The Feature Importance component fit show which values for a feature influence the model outcome positively or negatively. For example, if model make wrong prediction, the component dey let you investigate further and pinpoint which features or feature values drive the prediction. This level of detail no just help with debugging; e also bring transparency and accountability when person dey audit. Finally, the component fit help you identify fairness issues. For example, if sensitive feature like ethnicity or gender dey strongly influence the model prediction, this fit be sign of race or gender bias inside the model.

![Feature importance](../../../../translated_images/pcm/9-features-influence.3ead3d3f68a84029.webp)

Use interpretability when you need to:

* Find out how trustworthy your AI system predictions be by understanding which features dey most important for the predictions.
* Start debugging your model by first understanding am and checking whether e dey use useful features or only false connections.
* Discover possible causes of unfairness by checking whether the model dey base predictions on sensitive features or features wey get strong connection with dem.
* Build users’ trust for your model decisions by creating local explanations to show the results.
* Complete regulatory audit of an AI system to confirm say models dey valid and monitor the effect of model decisions on people.

## Conclusion

All the RAI dashboard components na practical tools wey dey help you build machine learning models wey dey cause less harm and people fit trust more. E dey improve prevention of threats to human rights; discrimination or exclusion of certain groups from life opportunities; and risk of physical or psychological injury. E also dey help build trust for your model decisions by creating local explanations to show the results. Some possible harms fit fall under these groups:

- **Allocation**, if, for example, the system favor one gender or ethnicity over another.
- **Quality of service**. If you train the data for one specific situation but real life get plenty more complications, the service go perform poorly.
- **Stereotyping**. Linking one group to attributes wey dem assign beforehand.
- **Denigration**. To criticize and label something or somebody unfairly.
- **Too much or too small representation**. The idea be say one particular group no dey show for one particular profession, and any service or function wey dey continue to promote that one dey add to the harm.

### Azure RAI dashboard
 
[Azure RAI dashboard](https://learn.microsoft.com/en-us/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu) wey dey use open-source tools wey leading academic institutions and organizations develop, including Microsoft, dey help data scientists and AI developers understand how model dey behave better, find unwanted issues from AI models, and reduce dem.

- Learn how to use the different components by checking out the RAI dashboard [docs.](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-responsible-ai-dashboard?WT.mc_id=aiml-90525-ruyakubu)

- Check out some RAI dashboard [sample notebooks](https://github.com/Azure/RAI-vNext-Preview/tree/main/examples/notebooks) to debug more responsible AI scenarios for Azure Machine Learning. 
  
---
## 🚀 Challenge 
 
To stop statistical or data bias from entering from the beginning, we suppose to: 

- get people wey come from different backgrounds and get different views among those wey dey work on systems 
- put money into datasets wey show the diversity of our society 
- develop better methods to detect and correct bias when e happen 

Think about real-life situations where unfairness dey clear for how people build and use models. Wetin else we suppose consider? 

## [Quiz after the lecture](https://ff-quizzes.netlify.app/en/ml/)
## Review and study by yourself 
 
For this lesson, you don learn some practical tools for adding responsible AI to machine learning.  

Watch this workshop to learn more about these topics: 

- Responsible AI Dashboard: One-stop shop for putting RAI into practice by Besmira Nushi and Mehrnoosh Sameki

[![Responsible AI Dashboard: One-stop shop for putting RAI into practice](https://img.youtube.com/vi/f1oaDNl3djg/0.jpg)](https://www.youtube.com/watch?v=f1oaDNl3djg "Responsible AI Dashboard: One-stop shop for operationalizing RAI in practice")

> 🎥 Click the image above to watch video: Responsible AI Dashboard: One-stop shop for putting RAI into practice by Besmira Nushi and Mehrnoosh Sameki
 
Use these materials to learn more about responsible AI and how to build models wey people fit trust more: 

- Microsoft’s RAI dashboard tools for debugging ML models: [Responsible AI tools resources](https://learn.microsoft.com/azure/machine-learning/concept-responsible-ai-dashboard?WT.mc_id=academic-77952-leestott)

- Explore the Responsible AI toolkit: [Github](https://github.com/microsoft/responsible-ai-toolbox)

- Microsoft’s RAI resource center: [Responsible AI Resources – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoft’s FATE research group: [FATE: Fairness, Accountability, Transparency, and Ethics in AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

## Assignment

[Explore RAI dashboard](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->