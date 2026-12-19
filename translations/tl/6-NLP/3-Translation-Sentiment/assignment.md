# Kalayaang patula

## Mga Tagubilin

Gamitin [ang mga tula ni Emily Dickinson mula sa PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) upang siyasatin kung gaano kahusay na naihahatid ng isang sentiment score ang tono ng tula. Nasa tugon ang pamagat at mga taludtod ng bawat tula. I-save ang naka-link na JSON bilang `dickinson.json` sa tabi ng iyong notebook at i-load ito gamit ang karaniwang library ng Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Pagkatapos ng minsanang pag-download na ito, maaari mong kumpletuhin nang offline ang mga may bilang na hakbang sa ibaba. Ang TextBlob, na ini-install kasama ng [mga kinakailangan sa kurso](../../../../requirements.txt), ay nagbibigay ng score sa mga tula nang lokal nang walang karagdagang pag-download ng datos.

1. Pumili ng tatlong tula. Bago bigyan ng score ang mga ito, basahin ang bawat isa at itala kung positibo, negatibo, halo-halo, o neutral ang tono nito para sa iyo. Sumipi ng taludtod na sumusuporta sa iyong pagbasa.
2. Pagsamahin ang mga taludtod ng bawat tula bilang isang string at gamitin ang `TextBlob(text).sentiment` ng aralin upang makuha ang polarity at subjectivity nito. Itala ang dalawang score kasama ng pamagat at ng iyong interpretasyon.
3. Ihambing ang iyong mga pagbasa sa mga score. Aling mga salita ang maaaring magpaliwanag sa isang score? Saan nakasalalay ang kahulugan ng tula sa kontekstong hindi nakukuha ng score?

Kung may access ka sa Azure sentiment analysis, maaari mo ring isumite ang parehong mga tula at ihambing ang mga label na hinulaan nito sa iyong mga pagbasa at sa polarity ng TextBlob. Opsyonal ang hakbang na ito at ipinadadala nito ang mga tula sa isang panlabas na serbisyo, kaya ang mga nailathalang tulang ito lamang ang isumite—huwag kailanman magsumite ng personal, pribado, o sensitibong teksto.

## Rubrik

| Pamantayan | Napakahusay                                                                  | Katamtaman                                                | Nangangailangan ng Pagpapahusay        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | May ipinakitang notebook na naglalaman ng masusing pagsusuri sa sample output ng isang may-akda | Hindi kumpleto ang notebook o hindi ito nagsasagawa ng pagsusuri | Walang ipinakitang notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Pagtatanggi**:
Ang dokumentong ito ay isinalin gamit ang serbisyo ng AI translation na [Co-op Translator](https://github.com/Azure/co-op-translator). Bagama't nagsusumikap kami para sa katumpakan, pakatandaan na ang awtomatikong pagsasalin ay maaaring maglaman ng mga pagkakamali o hindi pagkakatugma. Ang orihinal na dokumento sa orihinal nitong wika ang dapat ituring na pangunahing sanggunian. Para sa mahahalagang impormasyon, inirerekomenda ang propesyonal na pagsasalin ng tao. Hindi kami mananagot sa anumang maling pagkakaintindi o maling interpretasyon na nagmula sa paggamit ng pagsasaling ito.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->