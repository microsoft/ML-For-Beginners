# Uhuru wa kishairi

## Maelekezo

Tumia [mashairi ya Emily Dickinson kutoka PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) kuchunguza jinsi alama ya hisia inavyowakilisha vizuri toni ya shairi. Jibu lina kichwa na mistari ya kila shairi. Hifadhi JSON iliyounganishwa kwa jina la `dickinson.json` karibu na daftari lako, kisha ipakie kwa kutumia maktaba ya kawaida ya Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Baada ya upakuaji huu wa mara moja, unaweza kukamilisha hatua zilizo na nambari hapa chini bila intaneti. TextBlob, iliyosakinishwa pamoja na [mahitaji ya kozi](../../../../requirements.txt), hupima mashairi kwenye kifaa chako bila kupakua data nyingine.

1. Chagua mashairi matatu. Kabla ya kuyapima, soma kila moja na uandike kama unaona toni yake ni chanya, hasi, mchanganyiko au isiyoegemea upande wowote. Nukuu mstari unaounga mkono usomaji wako.
2. Unganisha mistari ya kila shairi iwe mfuatano wa maandishi, kisha utumie `TextBlob(text).sentiment` ya somo ili kupata alama zake za polarity na subjectivity. Andika alama hizo mbili pamoja na kichwa na tafsiri yako.
3. Linganisha usomaji wako na alama. Ni maneno gani yanayoweza kueleza alama fulani? Ni wapi maana ya shairi inategemea muktadha ambao alama haizingatii?

Ikiwa unaweza kufikia huduma ya Azure ya kuchanganua hisia, unaweza pia kuwasilisha mashairi hayohayo na kulinganisha lebo inazotabiri na usomaji wako pamoja na alama za polarity za TextBlob. Hatua hii ya hiari hutuma mashairi kwenye huduma ya nje, kwa hiyo wasilisha mashairi haya yaliyochapishwa pekee, kamwe si maandishi ya kibinafsi, ya faragha au nyeti.

## Vigezo vya tathmini

| Vigezo | Bora kabisa                                                                  | Inatosha                                                | Inahitaji kuboreshwa        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Daftari limewasilishwa likiwa na uchanganuzi thabiti wa matokeo ya mfano wa mwandishi | Daftari halijakamilika au halifanyi uchanganuzi | Hakuna daftari lililowasilishwa |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Kionyozo**:
Hati hii imetafsiriwa kwa kutumia huduma ya tafsiri ya AI [Co-op Translator](https://github.com/Azure/co-op-translator). Ingawa tunajitahidi kupata usahihi, tafadhali fahamu kwamba tafsiri za kiotomatiki zinaweza kuwa na makosa au upungufu wa usahihi. Hati ya asili katika lugha yake halisi inapaswa kuchukuliwa kama chanzo cha mamlaka. Kwa taarifa muhimu, tafsiri ya kitaalamu inayofanywa na binadamu inapendekezwa. Hatutojibu kwa kuelewa vibaya au tafsiri potofu zinazotokea kutokana na matumizi ya tafsiri hii.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->