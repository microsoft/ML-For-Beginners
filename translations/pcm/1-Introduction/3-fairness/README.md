# Building Machine Learning solutions wey get responsible AI
 
![Summary of responsible AI for Machine Learning for sketchnote](../../../../translated_images/pcm/ml-fairness.ef296ebec6afc98a.webp)
> Sketchnote by [Tomomi Imura](https://www.twitter.com/girlie_mac)

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/5)
 
## Introduction

For dis curriculum, you go start to discover how machine learning dey affect our everyday life, and how e fit affect am. Even now, systems and models dey involved for everyday decision-making tasks, like health care diagnosis, loan approval or detecting fraud. So, e important make these models work well so dem fit give results wey people fit trust. Just like any software application, AI systems fit no meet expectation or give result wey no good. Na why e important to understand and explain how AI model dey behave. 

Imagine wetin fit happen if the data wey you dey use build these models no get some groups of people, like people of different race, gender, political view or religion, or if e represent these groups too much. Wetin if person interpret the model result to favor some group? Wetin go happen to the application? Also, wetin go happen if the model give bad result wey harm people? Who go answer for how the AI system dey behave? Na some of these questions we go explore for dis curriculum. 

For dis lesson, you go: 

- Understand better why fairness matter for machine learning and the harm wey unfairness fit cause.
- Know how to check unusual cases and situations to make sure say things dey reliable and safe
- Understand why we need to empower everybody by designing systems wey include everybody
- Explore how important e be to protect privacy and security of data and people
- See why e important to use glass box approach to explain how AI models dey behave
- Remember say accountability dey important to build trust for AI systems

## Wetin you need know first

Before you start, abeg follow the "Responsible AI Principles" Learn Path and watch the video wey dey below about the topic:

Learn more about Responsible AI by following dis [Learning Path](https://docs.microsoft.com/learn/modules/responsible-ai-principles/?WT.mc_id=academic-77952-leestott)

[![Microsoft way to approach Responsible AI](https://img.youtube.com/vi/dnC8-uUZXSc/0.jpg)](https://youtu.be/dnC8-uUZXSc "Microsoft's Approach to Responsible AI")

> 🎥 Click the image above to watch video: Microsoft's Approach to Responsible AI

## Fairness

AI systems suppose treat everybody fairly and no suppose affect similar groups of people in different ways. For example, when AI systems dey give advice about medical treatment, loan applications or employment, dem suppose give the same recommendations to everybody wey get similar symptoms, financial situation or professional qualifications. Every one of us as human being get biases wey we inherit, and dem dey affect our decisions and actions. These biases fit show for the data wey we dey use train AI systems. Sometimes this kind manipulation fit happen without anybody planning am. E often hard to know when you dey add bias to data. 

**“Unfairness”** mean negative effects, or “harm”, wey affect one group of people, like people wey dem define by race, gender, age or disability. The main harms wey relate to fairness fit fall into these groups: 

- **Sharing resources**, if, for example, dem favor one gender or ethnic group pass another one.
- **Quality of service**. If you train the data for one particular situation, but real life get plenty more complexity, the service fit no work well. For example, one hand soap dispenser wey no dey seem to detect people wey get dark skin. [Reference](https://gizmodo.com/why-cant-this-soap-dispenser-identify-dark-skin-1797931773)
- **Putting people down**. To criticize and label something or somebody unfairly. For example, one image-labeling technology get bad name because e label images of people wey get dark skin as gorillas.
- **Representing too much or too little**. The idea be say dem no dey see one particular group for one profession, and any service or function wey continue to promote that thing dey cause harm.
- **Stereotyping**. Connecting one group of people to attributes wey dem don assign to dem beforehand. For example, one language translation system between English and Turkish fit make mistakes because some words get gender stereotypes attached to dem.

![translation to Turkish](../../../../translated_images/pcm/gender-bias-translate-en-tr.f185fd8822c2d437.webp)
> translation to Turkish

![translation back to English](../../../../translated_images/pcm/gender-bias-translate-tr-en.4eee7e3cecb8c70e.webp)
> translation back to English

When we dey design and test AI systems, we need make sure say AI dey fair and nobody program am to make biased or discriminatory decisions, wey human beings too no suppose make. Making sure say AI and machine learning dey fair still be one complex challenge wey involve both society and technology. 

### Reliability and safety

To build trust, AI systems need to dey reliable, safe and consistent for normal and unexpected situations. E important to know how AI systems go behave for different situations, especially unusual ones. When we dey build AI solutions, we need focus plenty on how to handle the many different situations wey the AI solutions fit face. For example, self-driving car suppose put people safety first. Because of that, the AI wey dey power the car need consider all the situations wey the car fit encounter, like night, thunderstorm or heavy snow, pikin wey dey run cross road, pets, road construction and others. How well AI system fit handle plenty different conditions reliably and safely show the level of planning wey the data scientist or AI developer do when dem dey design or test the system.  

> [🎥 Click here to watch video: Reliability and safety in AI](https://www.microsoft.com/videoplayer/embed/RE4vvIl)

### Inclusiveness

Dem suppose design AI systems to involve and empower everybody. When dem dey design and put AI systems to work, data scientists and AI developers dey identify and remove possible things wey fit block people and make dem no fit use the system without anybody planning am. For example, one billion people around the world get disabilities. As AI dey improve, dem fit access plenty information and opportunities more easily for their everyday life. When we remove these barriers, e dey create chances to innovate and develop AI products wey give better experience and benefit everybody. 

> [🎥 Click here to watch video: Inclusiveness in AI](https://www.microsoft.com/videoplayer/embed/RE4vl9v)

### Security and privacy 

AI systems suppose dey safe and respect people privacy. People no dey trust systems well if dem put their privacy, information or life for danger. When we dey train machine learning models, we dey depend on data to get the best results. As we dey do that, we need consider where the data come from and whether e correct and complete. For example, na users submit the data, or e dey available to everybody? Next, as we dey work with the data, e important to develop AI systems wey fit protect confidential information and stand against attacks. As AI dey spread more, protecting privacy and securing important personal and business information dey become more important and complex. Privacy and data security issues need special attention for AI because AI systems need access to data to make correct and informed predictions and decisions about people. 

> [🎥 Click here to watch video: Security in AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- As one industry, we don make big progress for Privacy & security, especially because of rules like GDPR (General Data Protection Regulation). 
- But with AI systems, we must accept say tension dey between the need to collect more personal data to make systems more personal and effective, and privacy. 
- Just as we see when internet-connected computers first start, we dey also see security problems wey relate to AI increase plenty. 
- At the same time, we don see people use AI to improve security. For example, most modern antivirus scanners dey use AI heuristics today. 
- We need make sure say our Data Science processes work well together with the latest privacy and security practices. 


### Transparency
AI systems suppose dey easy to understand. One important part of transparency na to explain how AI systems and their parts dey behave. To understand AI systems better, people wey get interest in dem need understand how and why dem dey work. This go help dem identify possible problems with performance, safety and privacy concerns, bias, practices wey dey exclude people or results wey nobody intend. We also believe say people wey dey use AI systems suppose talk honestly and clearly about when, why and how dem decide to use dem, as well as the limits of the systems wey dem dey use. For example, if bank dey use AI system to help am make decisions about consumer loans, e important to check the results and understand which data dey affect the recommendations wey the system dey make. Governments don start to regulate AI for different industries, so data scientists and organizations need explain whether AI system dey meet regulatory requirements, especially if e give result wey no good. 

> [🎥 Click here to watch video: Transparency in AI](https://www.microsoft.com/videoplayer/embed/RE4voJF)

- Because AI systems get plenty complexity, e hard to understand how dem dey work and interpret their results. 
- This lack of understanding dey affect how people dey manage, use and document these systems. 
- More importantly, this lack of understanding dey affect the decisions wey people dey make with the results wey these systems produce. 

### Accountability 
 
The people wey design and use AI systems need answer for how their systems dey work. Accountability dey especially important for sensitive technologies like facial recognition. Recently, demand for facial recognition technology don dey grow, especially from law enforcement organizations wey see how dem fit use the technology to find missing children. But governments fit use these technologies to put the basic freedoms of their citizens for danger, for example by making e possible to watch particular people all the time. So, data scientists and organizations need take responsibility for how their AI system dey affect individuals or society.

[![Leading AI Researcher Warns of Mass Surveillance Through Facial Recognition](../../../../translated_images/pcm/accountability.41d8c0f4b85b6231.webp)](https://www.youtube.com/watch?v=Wldt8P5V6D0 "Microsoft's Approach to Responsible AI")

> 🎥 Click the image above to watch video: Warnings of Mass Surveillance Through Facial Recognition 

At the end of the day, one of the biggest questions for our generation, as the first generation wey dey bring AI to society, na how we go make sure say computers go continue to answer to people, and how we go make sure say the people wey design computers go answer to everybody else.

## Impact assessment 

Before you train machine learning model, e important to do impact assessment to understand the purpose of the AI system; wetin dem intend to use am for; where dem go use am; and who go interact with the system. These things dey help reviewer(s) or testers wey dey evaluate the system know the things dem need consider when dem dey identify possible risks and expected consequences.

These na the areas wey you suppose focus on when you dey do impact assessment:

* **Bad effects on individuals**.  To make sure say nobody go use the system in a way wey fit harm individuals, e important to know about any restriction or requirement, use wey no get support, or any known limit wey dey affect how well the system dey work.
* **Data requirements**.  If you understand how and where the system go use data, e go help reviewers check any data requirements wey you need remember (for example, GDPR or HIPAA data regulations). Also, check whether the data source or amount of data plenty enough for training.
* **Impact summary**.  Make list of the harm wey fit come from using the system. As the ML lifecycle dey go on, check whether dem don reduce or address the problems wey dem find.
* **Goals wey apply** for each of the six main principles. Check whether dem meet the goals for each principle and whether anything still miss.


## Debugging with responsible AI  

Just like debugging software application, debugging AI system na necessary process to find and fix problems for the system. Plenty things fit make model no work as expected or responsibly. Most traditional ways to measure model performance na number summaries of how well model dey perform, and dem no dey enough to analyze how model dey break responsible AI principles. Also, machine learning model be like black box, so e hard to understand wetin dey cause the result or explain why e make mistake. Later for dis course, we go learn how to use the Responsible AI dashboard to help debug AI systems. The dashboard na one complete tool wey data scientists and AI developers fit use do these things:

* **Error analysis**.  To find how errors dey spread for the model and how dem fit affect fairness or reliability of the system.
* **Model overview**. To find where the model performance dey different across groups of data.
* **Data analysis**.  To understand how data dey spread and find any possible bias for the data wey fit cause problems with fairness, inclusiveness and reliability.
* **Model interpretability**. To understand wetin dey affect or influence the model predictions. This dey help explain how the model dey behave, wey matter for transparency and accountability.


## 🚀 Challenge 
 
To stop harm before e happen, we suppose: 

- make sure say people wey dey work on systems get different backgrounds and points of view 
- put money and effort into datasets wey show the diversity of our society 
- develop better methods for the whole machine learning lifecycle to detect and correct AI wey no dey responsible whenever e happen 

Think about real-life situations where e clear say model no dey trustworthy, both when dem dey build am and when dem dey use am. Wetin else we suppose consider? 

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/6)

## Review & Self Study 
 
For dis lesson, you don learn some basics about fairness and unfairness for machine learning.  
 
Watch dis workshop to learn more about these topics: 

- In pursuit of responsible AI: Bringing principles to practice by Besmira Nushi, Mehrnoosh Sameki and Amit Sharma

[![Responsible AI Toolbox: open-source framework wey dem fit use build AI wey dey responsible](https://img.youtube.com/vi/tGgJCrA-MZU/0.jpg)](https://www.youtube.com/watch?v=tGgJCrA-MZU "RAI Toolbox: An open-source framework for building responsible AI")

> 🎥 Click di image wey dey up for video: RAI Toolbox: Open-source framework wey dem fit use build AI wey dey responsible, by Besmira Nushi, Mehrnoosh Sameki, and Amit Sharma

Read dis one too: 

- Microsoft RAI resource center: [Resources for Responsible AI – Microsoft AI](https://www.microsoft.com/en-us/ai/tools-practices)

- Microsoft FATE research group: [FATE: Fairness, Accountability, Transparency, and Ethics for AI - Microsoft Research](https://www.microsoft.com/research/theme/fate/) 

RAI Toolbox: 

- [Responsible AI Toolbox GitHub repository](https://github.com/microsoft/responsible-ai-toolbox)

Read about di tools wey Azure Machine Learning get to make sure say dem dey fair:

- [Azure Machine Learning](https://docs.microsoft.com/azure/machine-learning/concept-fairness-ml?WT.mc_id=academic-77952-leestott) 

## Assignment

[Explore RAI Toolbox](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->