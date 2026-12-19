# Freedom wey poet get

## Instructions

Use [Emily Dickinson poems from PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) make you check how well sentiment score dey capture the tone of poem. The response get each poem title and lines. Save the JSON wey dem link as `dickinson.json` near your notebook and load am with Python standard library:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

After you download am this one time, you fit do the numbered steps below offline. TextBlob, wey you install with the [course requirements](../../../../requirements.txt), dey score the poems for your computer without downloading extra data.

1. Choose three poems. Before you score dem, read each one and write down whether the tone seem positive, negative, mixed, or neutral to you. Quote one line wey support how you read am.
2. Join the lines of each poem into one string and use the lesson `TextBlob(text).sentiment` to get the polarity and subjectivity scores. Write down the two scores beside the title and how you interpret am.
3. Compare how you read the poems with the scores. Which words fit explain any score? Where does the poem meaning depend on context wey the score miss?

If you fit use Azure sentiment analysis, you fit also submit the same poems and compare the labels e predict with how you read them and TextBlob polarity. This optional step sends the poems go external service, so submit only these published poems, never personal, private, or sensitive text.

## Rubric

| Criteria | Excellent                                                                  | Okay                                                | Need Improvement        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Dem present notebook with solid analysis of one author sample output | The notebook no complete or e no do analysis | Dem no present notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Dis document don translate wit AI translation service [Co-op Translator](https://github.com/Azure/co-op-translator). Even tho we dey try make am correct, abeg make you know say automated translation fit get errors or mistakes. Di original document for dia own language na im be di correct source. For important info, make person wey sabi human translation do am. We no go responsible for any misunderstanding or wrong understanding wey fit happen because of dis translation.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->