# Translation and sentiment analysis wit ML

For di previous lessons, you don learn how to build basic bot wey dey use `TextBlob`, library wey dey use ML for background to do basic NLP work like noun phrase extraction. Another important challenge for computational linguistics na correct _translation_ of sentence from one spoken or written language go another one.

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/quiz/35)

Translation na very hard work, and thousands of languages dey make am harder, plus each one fit get grammar rules wey different well-well. One way na to change the formal grammar rules for one language, like English, enter structure wey no depend on any language, then translate am by changing am back to another language. This way mean say you go take these steps:

1. **Identify**. Identify or tag the words for the input language as nouns, verbs and so on.
2. **Create translation**. Produce direct translation of each word for the format of the target language.

### Example sentence: English go Irish

For 'English', the sentence _I feel happy_ get three words for this order:

- **subject** (I)
- **verb** (feel)
- **adjective** (happy)

But for 'Irish', the same sentence get grammar structure wey different well-well—emotions like "*happy*" or "*sad*" dem dey express as something wey dey *upon* you.

The English phrase `I feel happy` for Irish na `Tá athas orm`. A *direct* translation go be `Happy is upon me`.

Person wey speak Irish and dey translate am go English go talk `I feel happy`, no be `Happy is upon me`, because dem understand the meaning of the sentence, even if the words and sentence structure different.

The formal word order for the sentence for Irish na:

- **verb** (Tá or is)
- **adjective** (athas, or happy)
- **subject** (orm, or upon me)

## Translation

Basic translation program fit translate only the words and ignore the sentence structure.

✅ If you don learn second (or third language or more) as adult, you fit don start by thinking for your native language, translating one idea word by word for your head go the second language, then talking your translation. Naive computer translation programs dey do something similar. E important make you pass this stage so you fit speak fluently!

Naive translation dey cause bad (and sometimes very funny) wrong translations: `I feel happy` dey translate literally as `Mise bhraitheann athas` for Irish. That mean say (literally) `me feel happy` and e no be correct Irish sentence. Even though people dey speak English and Irish for two islands wey dey close to each other, the languages different well-well and get different grammar structures.

> You fit watch some videos about Irish language traditions, like [this one](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Machine learning methods

Up to now, you don learn the formal-rules method for natural language processing. Another method na to ignore the meaning of the words, and _use machine learning instead to find patterns_. This fit work for translation if you get plenty text (one *corpus*) or texts (*corpora*) for both the source and target languages.

For example, make we look at *Pride and Prejudice*, one popular English novel wey Jane Austen write for 1813. If you check the book for English and one human translation of the book for *French*, you fit find phrases for one wey dem don _translate in the natural way_ go the other one. You go try this shortly.

For example, if dem translate English phrase like `I have no money` literally go French, e fit turn to `Je n'ai pas de monnaie`. "Monnaie" na tricky French 'false cognate', because 'money' and 'monnaie' no mean the same thing. Better translation wey human fit do na `Je n'ai pas d'argent`, because e show better say you no get money (instead of 'loose change', wey na the meaning of 'monnaie').

![monnaie](../../../../translated_images/pcm/monnaie.606c5fa8369d5c3b.webp)

> Image by [Jen Looper](https://twitter.com/jenlooper)

If ML model get enough translations wey people do to train am, e fit make translations more correct by finding common patterns for texts wey expert speakers of both languages don translate before.

### Optional exercise - machine translation

`TextBlob.translate()` dem remove am for TextBlob 0.18.0. The sentiment exercises wey dey below use `TextBlob` and no need translation service. If you wan explore machine translation, you fit choose to use `GoogleTranslator` from the `deep-translator` library.

Live translation na optional. If you get internet and Google Translate dey available, install the libraries for your active Python environment:

```bash
python -m pip install deep-translator textblob
```

Try the famous first line of **Pride and Prejudice**. When you run this example, e go send the sentence to Google's outside translation service, so use only this Jane Austen text wey don publish. No ever use personal, private, or sensitive text:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

Google Translate fit produce translation like this: "C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!". Na example only, e no come from your current run; the exact result fit change as dem update the service.

Compare am with the 1932 French translation of the book by V. Leconte and Ch. Pressoir:

"C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles."

The 1932 version add details wey no dey the original sentence. Use the examples to think about how translation choices fit affect meaning and context; machine or human translation no dey always better.

> Wetin dey happen here? For background, `GoogleTranslator` dey use Google Translate, one powerful AI wey fit check millions of phrases to predict the best word strings for the work wey dey in front. This example need internet connection but e no need API key. E dey send the text go outside service, so no use sensitive or private text. Whether the service dey available and rate limits fit affect the exercise.

If you no fit access Google Translate, or e no dey available or e don reach rate limit, skip the live example and use the two examples above. You no need sabi French or install library: the English sentence talk say dem expect wealthy man wey never marry to want wife. The 1932 passage continue to describe how neighbors dey see am as person wey fit marry their daughters. This context help you discuss meaning, but length alone no show whether the translation correct or the tone. Then think about these questions:

- Which ideas from the English sentence dey inside each example? Which extra idea dey inside the 1932 passage?
- How the extra context dey affect the meaning and correctness?
- Wetin you fit notice about the length and wording? To judge the exact meaning or tone, you go need sabi French?
- If translation add details, e automatically mean say e better? Why or why not?

✅ If live translation dey available, try some more sentences. Compare the results with the examples we provide, and discuss when different translation choices fit useful.

## Sentiment analysis

Another area wey machine learning fit work well na sentiment analysis. One method wey no use ML na to find words and phrases wey be 'positive' and 'negative'. Then, when new text come, calculate the total value of the positive, negative and neutral words to find the overall sentiment. 

This method easy to trick, as you fit don see for the Marvin task—the sentence `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` na sarcastic sentence wey get negative sentiment, but the simple algorithm see 'great', 'wonderful', 'glad' as positive and 'waste', 'lost' and 'dark' as negative. These words wey dey conflict dey influence the overall sentiment.

✅ Pause small and think about how we people dey show sarcasm. The way voice dey change pitch get big effect. Try talk the phrase "Well, that film was awesome" in different ways to hear how your voice dey show meaning.

### ML methods

The ML method na to gather negative and positive text by hand—tweets, movie reviews, or anything wey person don give score *and* written opinion. Then NLP methods fit work on the opinions and scores, so patterns go show (for example, positive movie reviews dey use the phrase 'Oscar worthy' more than negative movie reviews, or positive restaurant reviews dey talk 'gourmet' more than 'disgusting').

> ⚖️ **Example**: If you work for politician office and dem dey debate new law, people wey you represent fit send emails to the office to support or oppose the new law. Make we say your work na to read the emails and put dem into two groups, *supporting* and *opposing*. If plenty emails dey, e fit tire you to try read all of dem. E no go good if bot fit read all of dem for you, understand dem, and tell you which group each email belong to? 
> 
> One way to do this na to use Machine Learning. You go train the model with some of the *against* emails and some of the *for* emails. The model go tend to connect phrases and words with the against side and the for side, *but e no go understand any of the content*, only say some words and patterns dey more likely to show for *against* or *for* email. You fit test am with some emails wey you no use train the model, then check whether e reach the same conclusion as you. Once you happy with how correct the model be, you fit process future emails without reading each one.

✅ This process sound like any process wey you don use for previous lessons?

## Exercise - sentences with sentiment

Dem dey measure sentiment with one *polarity* score from -1 to 1. -1 mean say the sentiment dey most negative, and 1 mean say e dey most positive. Dem dey also measure sentiment with score from 0 to 1 for objectivity (0) and subjectivity (1).

Look again at Jane Austen's *Pride and Prejudice*. You fit find the text here for [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). The example below show small program wey dey analyse the sentiment of the first and last sentences for the book, and show their sentiment polarity and subjectivity/objectivity score.

You fit run this exercise for your own computer with TextBlob, wey dey inside the [course requirements](../../../../requirements.txt). If na only this exercise you dey do, install am with `python -m pip install textblob` for your active environment. You no need download the book or `deep-translator` score these two sentences.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Read the `polarity` and `subjectivity` values wey dey print beside each sentence. Which sentence TextBlob give more positive score? Compare the one wey e choose with wetin you understand from the words *good fortune* and *warmest gratitude*.

## Challenge - check sentiment polarity

Your work na to use sentiment polarity find out whether *Pride and Prejudice* get more completely positive sentences than completely negative ones. For this work, you fit assume say polarity score of 1 mean completely positive, and -1 mean completely negative.

**Steps:**

1. Choose **Plain Text UTF-8** for the [Project Gutenberg book page](https://www.gutenberg.org/ebooks/1342). Save am as `pride.txt` beside the notebook wey you go run. Remove the extra information for the beginning and end, make only the book text remain. For this whole-book exercise, TextBlob also need NLTK English sentence tokenizer: run `python -m nltk.downloader punkt_tab` once for your active environment.
2. Open the file for Python and extract the content as string
3. Create TextBlob with the book string
4. Use loop to analyse each sentence for the book
   1. If the polarity na 1 or -1, save the sentence inside array or list of positive or negative messages
5. At the end, print all the positive and negative sentences (separately) and the number of each one.

Here get example [solution](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Check wetin you don learn

1. The sentiment dey depend on the words wey dem use for the sentence, but the code *understand* the words?
2. You think say the sentiment polarity correct? In other words, you *agree* with the scores?
   1. Especially, you agree or disagree say these sentences get completely **positive** polarity?
      * “What an excellent father you have, girls!” she talk after dem close the door.
      * “I presume say your examination of Mr. Darcy don finish,” Miss Bingley talk; “and abeg, wetin be the result?” “I dey completely sure from am say Mr. Darcy no get any fault.
      * How wonderful e be as things like this dey happen!
      * I no like that kind thing pass anything for this world.
      * Charlotte na excellent manager, I go talk.
      * “This one really sweet”!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. Dem mark di next 3 sentences as fully positive, but if you read dem well, dem no be positive sentences. Why sentiment analysis think say dem be positive sentences?
      * I go happy when im stay for Netherfield don finish!” “I wish I fit talk anything to comfort you,” Elizabeth answer; “but e dey completely beyond my power.
      * If only I fit see you happy!
      * Our wahala, my dear Lizzy, big well well.
   3. You agree or disagree with di absolute **negative** polarity of di sentences wey follow?
      - Everybody no like im pride at all.
      - “I like to know how e dey behave among people wey e no know.” “You go hear am then—but get ready for something wey bad well well.
      - Di pause make Elizabeth feel terrible.
      - E go terrible!

✅ Any Jane Austen fan go understand say she often dey use her books to criticize di more ridiculous sides of English society for di Regency period. Elizabeth Bennett, di main character for *Pride and Prejudice*, na person wey sabi observe society well (like di author) and di way she dey use language get plenty hidden shades. Even Mr. Darcy (di person wey she fall in love with for di story) notice Elizabeth playful and teasing way of using language: "I don know you long enough to know say you really enjoy sometimes saying opinions wey no be your own."

---

## 🚀Di Challenge

You fit make Marvin even better by pulling out other features from wetin user enter?

## [Quiz after lecture](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Review and study by yourself

Plenty ways dey to estimate sentiment from text. Think of business uses wey fit use dis method and how dem fit go wrong. Go back to di *Pride and Prejudice* examples wey dey above: wetin context or extra meaning score wey dey based on words alone no catch?

## Work to do 

[Di freedom wey poet get](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->