# Introduction to natural language processing

Dis lesson go cover short history and important ideas about *natural language processing*, one subfield of *computational linguistics*.

## [Quiz before lesson](https://ff-quizzes.netlify.app/en/ml/quiz/31)

## Introduction

NLP, as people dey usually call am, na one of the areas wey people sabi pass where dem don apply machine learning and use am for software wey dey work for real life.

✅ You fit think of software wey you dey use every day wey probably get some NLP inside? How about your word processing programs or mobile apps wey you dey use often?

You go learn about:

- **The idea of languages**. How languages take develop and wetin be the main areas wey people don study.
- **Definition and concepts**. You go still learn definitions and concepts about how computers dey process text, including parsing, grammar, and how to identify nouns and verbs. Some coding tasks dey inside dis lesson, and dem introduce some important concepts wey you go learn to code later for the next lessons.

## Computational linguistics

Computational linguistics na research and development area wey people don dey study for many decades. E dey study how computers fit work with languages, and even understand, translate, and communicate with dem. Natural language processing (NLP) na related field wey focus on how computers fit process 'natural', or human, languages.

### Example - phone dictation

If you don ever dictate to your phone instead of typing, or ask virtual assistant question, dem go convert wetin you talk enter text, then process am or *parse am* from the language wey you speak. Dem go then process the keywords wey dem detect into format wey the phone or assistant fit understand and use to do something.

![understanding](../../../../translated_images/pcm/comprehension.619708fc5959b0f6.webp)
> Real linguistic understanding hard well well! Image na by [Jen Looper](https://twitter.com/jenlooper)

### How dis technology take possible?

Dis one possible because somebody write computer program to do am. Some science fiction writers predict am some decades ago say people go mostly dey talk to their computers, and the computers go always understand exactly wetin dem mean. Sadly, e turn out say the problem hard pass wetin many people imagine, and even though people understand am much better today, e still get serious challenges to achieve 'perfect' natural language processing when e come to understanding the meaning of sentence. Dis one hard especially when e come to understanding humour or detecting emotions like sarcasm for sentence.

At dis point, you fit dey remember your school lessons where teacher teach the different parts of grammar inside sentence. For some countries, dem dey teach students grammar and linguistics as special subject, but for many places, dem dey include these topics as part of learning language: either your first language for primary school (learning how to read and write) and maybe second language for secondary school or high school. No worry if you no sabi well how to tell nouns from verbs or adverbs from adjectives!

If you dey find am hard to know the difference between *simple present* and *present progressive*, you no dey alone. Plenty people, even people wey grow up speaking one language, dey find am hard. The good news be say computers sabi apply formal rules well well, and you go learn to write code wey fit *parse* sentence just like human being. The bigger challenge wey you go study later na to understand the *meaning*, and *sentiment*, of sentence.

## Prerequisites

For dis lesson, the main thing wey you need na to fit read and understand the language wey dem use for dis lesson. No maths problems or equations dey to solve. Even though the original author write dis lesson for English, dem don translate am to other languages too, so you fit dey read translation. Some examples use plenty different languages (to compare the different grammar rules of different languages). Dem *no dey* translated, but dem translate the explanatory text, so the meaning suppose clear.

For the coding tasks, you go use Python, and the examples dey use Python 3.8.

For dis section, you go need and use:

- **Python 3 comprehension**.  Understanding how to program with Python 3; dis lesson dey use input, loops, file reading, arrays.
- **Visual Studio Code + extension**. We go use Visual Studio Code and im Python extension. You fit also use any Python IDE wey you choose.
- **TextBlob**. [TextBlob](https://github.com/sloria/TextBlob) na simple text processing library for Python. Follow the instructions for the TextBlob site to install am for your system (install the corpora too, as e show below):

   ```bash
   pip install -U textblob
   python -m textblob.download_corpora
   ```

> 💡 Tip: You fit run Python direct inside VS Code environments. Check the [docs](https://code.visualstudio.com/docs/languages/python?WT.mc_id=academic-77952-leestott) to get more information.

## Talking to machines

The history of trying to make computers understand human language don reach many decades back, and one of the earliest scientists wey consider natural language processing na *Alan Turing*.

### The 'Turing test'

When Turing dey do research on *artificial intelligence* for the 1950's, e think about whether dem fit give human and computer conversation test (through typed messages) where the human wey dey talk no sure whether dem dey talk to another human or computer.

If, after dem don talk for some time, the human no fit know whether the answers come from computer or no, then dem fit talk say the computer dey *think*?

### The inspiration - 'the imitation game'

The idea for dis one come from party game wey dem call *The Imitation Game* where one person wey dey ask questions dey alone for room, and dem give am task to find out which of two people (for another room) na man and na woman. The person wey dey ask questions fit send notes, and e gats try think of questions wey the written answers go show the gender of the person wey dem no know. Of course, the players for the other room dey try trick the person wey dey ask questions by answering in a way wey go mislead or confuse am, but still make am look like say dem dey answer honestly.

### How Eliza take develop

For the 1960's, one MIT scientist wey dem call *Joseph Weizenbaum* develop [*Eliza*](https://wikipedia.org/wiki/ELIZA), computer 'therapist' wey go ask the human questions and make am look like say e understand the answers. But even though Eliza fit parse sentence and identify some grammar patterns and keywords so e fit give reasonable answer, nobody fit talk say e *understand* the sentence. If dem give Eliza sentence wey follow this format "**I am** <u>sad</u>" e fit change the order of words and replace some words for the sentence to form response like "How long have **you been** <u>sad</u>". 

Dis one make am look like say Eliza understand the statement and dey ask another question wey follow am, but for real, e just change the tense and add some words. If Eliza no fit identify keyword wey e get response for, e go instead give random response wey fit work for plenty different statements. E easy to trick Eliza; for example, if user write "**You are** a <u>bicycle</u>" e fit answer "How long have **I been** a <u>bicycle</u>?" instead of giving answer wey make more sense.

[![Chatting with Eliza](https://img.youtube.com/vi/RMK9AphfLco/0.jpg)](https://youtu.be/RMK9AphfLco "Chatting with Eliza")

> 🎥 Click the image above to watch video about the original ELIZA program

> Note: If you get ACM account, you fit read the original description of [Eliza](https://cacm.acm.org/magazines/1966/1/13317-elizaa-computer-program-for-the-study-of-natural-language-communication-between-man-and-machine/abstract) wey dem publish for 1966. Or, read about Eliza for [wikipedia](https://wikipedia.org/wiki/ELIZA)

## Exercise - coding a basic conversational bot

Conversational bot, like Eliza, na program wey dey collect wetin user type and e go look like say e understand am and answer with sense. Unlike Eliza, our bot no go get plenty rules wey go make am look like say e dey hold intelligent conversation. Instead, our bot go get only one ability: to keep the conversation going with random answers wey fit work for almost any simple conversation.

### The plan

The steps wey you go follow to build conversational bot:

1. Print instructions wey go tell user how to interact with the bot
2. Start loop
   1. Accept wetin user enter
   2. If user don ask to exit, then exit
   3. Process wetin user enter and decide the response (for dis case, the response na random choice from list of possible general responses)
   4. Print response
3. go back to step 2

### Building the bot

Make we create the bot now. We go start by defining some phrases.

1. Create this bot yourself with Python and these random responses:

    ```python
    random_responses = ["That is quite interesting, please tell me more.",
                        "I see. Do go on.",
                        "Why do you say that?",
                        "Funny weather we've been having, isn't it?",
                        "Let's change the subject.",
                        "Did you catch the game last night?"]
    ```

    Na here be one sample output wey go guide you (user input dey on the lines wey start with `>`):

    ```output
    Hello, I am Marvin, the simple robot.
    You can end this conversation at any time by typing 'bye'
    After typing each answer, press 'enter'
    How are you today?
    > I am good thanks
    That is quite interesting, please tell me more.
    > today I went for a walk     
    Did you catch the game last night?
    > I did, but my team lost
    Funny weather we've been having, isn't it?
    > yes but I hope next week is better
    Let's change the subject.
    > ok, lets talk about music
    Why do you say that?
    > because I like music!
    Why do you say that?
    > bye
    It was nice talking to you, goodbye!
    ```

    One possible way to solve the task na [here](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/1-Introduction-to-NLP/solution/bot.py)

    ✅ Stop and consider

    1. Do you think the random responses would 'trick' someone into thinking that the bot actually understood them?
    2. What features would the bot need to be more effective?
    3. If a bot could really 'understand' the meaning of a sentence, would it need to 'remember' the meaning of previous sentences in a conversation too?

---

## 🚀Challenge

Choose one of the "stop and consider" parts above, then either try to implement am with code or write solution for paper using pseudocode.

For the next lesson, you go learn some other ways to parse natural language and use machine learning.

## [Quiz after lesson](https://ff-quizzes.netlify.app/en/ml/quiz/32)

## Review & Self Study

Check the references below for more things to read.

### References

1. Schubert, Lenhart, "Computational Linguistics", *The Stanford Encyclopedia of Philosophy* (Spring 2020 Edition), Edward N. Zalta (ed.), URL = <https://plato.stanford.edu/archives/spr2020/entries/computational-linguistics/>.
2. Princeton University "About WordNet." [WordNet](https://wordnet.princeton.edu/). Princeton University. 2010. 

## Assignment 

[Search for a bot](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->