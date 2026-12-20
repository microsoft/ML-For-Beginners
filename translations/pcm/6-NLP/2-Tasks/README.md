# Common natural language processing tasks and techniques

For plenty *natural language processing* tasks, di text wey dem wan process need make dem break am down, check am, and store di results or compare dem wit rules and sets of data. Dis kind tasks dey allow di programmer derive di _meaning_ or _intent_ or just di _frequency_ of terms and words for one text.

## [Quiz before lecture](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Make we discover common techniques wey dem dey use to process text. When dem combine am wit machine learning, dis techniques dey help you analyze plenty text sharp sharp. But before you use ML for dis tasks, make we understand di problems wey NLP specialist dey face.

## Tasks wey common for NLP

Different ways dey to analyze text wey you dey work on. Some tasks dey wey you fit do, and through dem you fit understand di text and draw conclusions. Most times, you dey do dem one after another.

### Tokenization

Most NLP algorithms probably first need to split text into tokens, or words. E fit sound simple, but when you consider punctuation marks and how different languages dey separate words and sentences, e fit tricky. You fit need different methods to find where di divisions dey.

![tokenization](../../../../translated_images/pcm/tokenization.1641a160c66cd2d9.webp)
> How to tokenize one sentence from **Pride and Prejudice**. Infographic na work of [Jen Looper](https://twitter.com/jenlooper)

### Embeddings

[Word embeddings](https://wikipedia.org/wiki/Word_embedding) na one way to turn your text data into numbers. Dem dey create embeddings so words wey get similar meaning, or words wey dem dey use together, go gather together.

![word embeddings](../../../../translated_images/pcm/embedding.2cf8953c4b3101d1.webp)
> “I get highest respect for your nerves; dem na my old friends.” - Word embeddings for one sentence from **Pride and Prejudice**. Infographic na work of [Jen Looper](https://twitter.com/jenlooper)

✅ Try [dis interesting tool](https://projector.tensorflow.org/) to experiment wit word embeddings. If you click one word, e go show groups of similar words: ‘toy’ dey group wit ‘disney’, ‘lego’, ‘playstation’, and ‘console’.

### Parsing & Part-of-speech Tagging

Dem fit tag every word wey dem tokenize as one part of speech - noun, verb, or adjective. Dem fit tag di sentence `the quick red fox jumped over the lazy brown dog` as POS like dis: fox = noun, jumped = verb.

![parsing](../../../../translated_images/pcm/parse.d0c5bbe1106eae8f.webp)

> How to parse one sentence from **Pride and Prejudice**. Infographic na work of [Jen Looper](https://twitter.com/jenlooper)

Parsing na to recognize which words dey relate to each other for one sentence - for example, `the quick red fox jumped` na adjective-noun-verb sequence wey different from di `lazy brown dog` sequence.  

### Word and Phrase Frequencies

One useful process when you dey analyze plenty text na to build dictionary of every word or phrase wey interest you, and how many times e appear. Di phrase `the quick red fox jumped over the lazy brown dog` get word frequency of 2 for di.

Make we look one example text where we count how many times words appear. Rudyard Kipling poem The Winners get dis verse:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Since phrase frequency fit ignore uppercase and lowercase or treat dem differently, as needed, di phrase `a friend` get frequency of 2, and `the` get frequency of 6, and `travels` na 2.

### N-grams

Dem fit split text into sequences of words wey get one set length: one word (unigram), two words (bigrams), three words (trigrams) or any number of words (n-grams).

For example, `the quick red fox jumped over the lazy brown dog` wit n-gram score of 2, e produce di n-grams wey dey follow:

1. the quick 
2. quick red 
3. red fox
4. fox jumped 
5. jumped over 
6. over the 
7. the lazy 
8. lazy brown 
9. brown dog

E fit easy to picture am as box wey dey slide over di sentence. Na so e be for n-grams of 3 words; di n-gram dey bold for each sentence:

1.   <u>**the quick red**</u> fox jumped over the lazy brown dog
2.   the **<u>quick red fox</u>** jumped over the lazy brown dog
3.   the quick **<u>red fox jumped</u>** over the lazy brown dog
4.   the quick red **<u>fox jumped over</u>** the lazy brown dog
5.   the quick red fox **<u>jumped over the</u>** lazy brown dog
6.   the quick red fox jumped **<u>over the lazy</u>** brown dog
7.   the quick red fox jumped over <u>**the lazy brown**</u> dog
8.   the quick red fox jumped over the **<u>lazy brown dog</u>**

![n-grams sliding window](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> N-gram value of 3: Infographic na work of [Jen Looper](https://twitter.com/jenlooper)

### Noun phrase Extraction

For plenty sentences, noun dey wey be di subject or object of di sentence. For English, you fit often recognize am because ‘a’, ‘an’, or ‘the’ dey come before am. To understand wetin sentence mean, one common task for NLP na to identify di subject or object by ‘extracting di noun phrase’.

✅ For di sentence “I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.”, you fit identify di noun phrases?

For di sentence `the quick red fox jumped over the lazy brown dog` two noun phrases dey: **quick red fox** and **lazy brown dog**.

### Sentiment analysis

Dem fit analyze sentence or text to find di sentiment, or how *positive* or *negative* e be. Dem dey measure sentiment by *polarity* and *objectivity/subjectivity*. Dem dey measure polarity from -1.0 to 1.0 (from negative to positive) and 0.0 to 1.0 (from most objective to most subjective).

✅ Later you go learn say different ways dey to use machine learning find sentiment. But one way na to get list of words and phrases wey human expert don mark as positive or negative, then apply dat model to text to calculate polarity score. You fit see how dis one go work for some situations, but no work well for others?

NLP tools dey learn patterns from di text wey dem use build dem, so dem fit work differently across languages, dialects, and cultural settings. Sentiment score fit miss sarcasm, idioms, negation, or di conversation around am. Treat di score as clue wey you fit investigate, no be judgment about person.

### Inflection

Inflection dey allow you take one word and get di singular or plural form of di word.

### Lemmatization

One *lemma* na di root or headword for group of words, for example *flew*, *flies*, *flying* get di verb *fly*.

Some useful databases dey too for NLP researchers, especially:

### WordNet

[WordNet](https://wordnet.princeton.edu/) na database of words, synonyms, antonyms, and plenty other details about every word for many different languages. E dey very useful when you wan build translations, spell checkers, or any kind language tools.

## NLP Libraries

Thank goodness, you no need build all dis techniques by yourself, because excellent Python libraries dey wey make am easier for developers wey no specialize for natural language processing or machine learning. Di next lessons get more examples of dem, but for here you go learn some useful examples wey go help you wit di next task.

### Exercise - use `TextBlob` library

Make we use library wey dem call TextBlob, because e get useful APIs to handle dis kind tasks. TextBlob “dey stand on di strong shoulders of [NLTK](https://nltk.org) and [pattern](https://github.com/clips/pattern), and e dey work well wit both.” Plenty ML dey built into its API.

> Note: One useful [Quick Start](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) guide dey for TextBlob, and dem recommend am for Python developers wey get experience 

When you dey try identify *noun phrases*, TextBlob get several extractor options wey fit find noun phrases. 

1. Check out `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > Wetin dey happen here? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) na “Noun phrase extractor wey dey use chunk parsing wey dem train wit di ConLL-2000 training corpus.” ConLL-2000 na di 2000 Conference on Computational Natural Language Learning. Every year di conference host workshop to handle one difficult NLP problem, and for 2000 di problem na noun chunking. Dem train one model wit Wall Street Journal, and use “sections 15-18 as training data (211727 tokens) and section 20 as test data (47377 tokens)”. You fit read di [shared-task paper](https://aclanthology.org/W00-0726/) and di [results](https://ifarm.nl/erikt/research/np-chunking.html).

### Challenge - improve your bot wit NLP

For di last lesson, you build one very simple Q&A bot. Now, you go make Marvin show more sympathy by analyzing wetin you type to find sentiment, then print response wey match di sentiment. You go also need identify one `noun_phrase` and ask about am.

Steps to build better conversational bot:

1. Print instructions wey go tell user how to interact wit di bot
2. Start loop 
   1. Accept user input
   2. If user don ask to exit, then exit
   3. Process user input and find di correct sentiment response
   4. If you detect noun phrase for di sentiment, make am plural and ask for more input about dat topic
   5. Print response
3. go back to step 2

Na dis code snippet dey find sentiment wit TextBlob. Note say na only four *levels* of sentiment response dey (you fit add more if you like):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Na dis one sample output wey fit guide you (user input dey for lines wey start wit >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

One possible answer to di task na [here](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Check Wetin You Don Learn

1. You think say di sympathetic responses go ‘trick’ person make dem think say di bot really understand dem?
2. If di bot identify noun phrase, e go make am more ‘believable’?
3. Why e go useful to extract ‘noun phrase’ from sentence?

---

Build di bot for di knowledge check before dis one, then test am on your friend. E fit trick dem? You fit make your bot more ‘believable’?

## 🚀Challenge

Choose one task for di knowledge check before dis one and try build am. Test di bot on your friend. E fit trick dem? You fit make your bot more ‘believable’?

## [Quiz after lecture](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Review & Self Study

For di next few lessons, you go learn more about sentiment analysis. Research dis interesting technique for articles like dis ones on [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Assignment 

[Make bot talk back](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->