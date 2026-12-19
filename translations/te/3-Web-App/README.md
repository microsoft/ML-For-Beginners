# మీ ML మోడల్‌ను ఉపయోగించడానికి వెబ్ యాప్‌ను రూపొందించండి

ఈ పాఠ్య ప్రణాళికలోని ఈ విభాగంలో, మీరు ఒక ఆచరణాత్మక ML అంశాన్ని పరిచయం చేసుకుంటారు: మీ Scikit-learn మోడల్‌ను ఫైల్‌గా ఎలా సేవ్ చేయాలి, తద్వారా వెబ్ అప్లికేషన్‌లో అంచనాలు చేయడానికి దాన్ని ఉపయోగించవచ్చు. మోడల్‌ను సేవ్ చేసిన తర్వాత, Flaskలో రూపొందించిన వెబ్ యాప్‌లో దాన్ని ఎలా ఉపయోగించాలో నేర్చుకుంటారు. UFOల దర్శనాలకు సంబంధించిన కొంత డేటాను ఉపయోగించి మొదట ఒక మోడల్‌ను రూపొందిస్తారు! తర్వాత, అక్షాంశం మరియు రేఖాంశ విలువతో పాటు సెకన్ల సంఖ్యను నమోదు చేయగల వెబ్ యాప్‌ను రూపొందిస్తారు. UFOను చూసినట్లు ఏ దేశం నివేదించిందో ఇది అంచనా వేస్తుంది.

![UFO పార్కింగ్](../../../translated_images/te/ufo.9e787f5161da9d4d.webp)

ఫోటో <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> లో <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## పాఠాలు

1. [వెబ్ యాప్‌ను రూపొందించండి](1-Web-App/README.md)

## కృతజ్ఞతలు

"వెబ్ యాప్‌ను రూపొందించండి"ను ♥️తో రచించినవారు [Jen Looper](https://twitter.com/jenlooper).

♥️ క్విజ్‌లను Rohan Raj రచించారు.

ఈ డేటాసెట్‌లో National UFO Reporting Centerకు నివేదించిన UFO దర్శనాలు ఉన్నాయి (NUFORC). ఇది మొదట ప్రచురించబడింది [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (ఆర్కైవ్ చేసిన ప్రతి), మరియు ఈ రిపోజిటరీలో ఇది [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

వెబ్ యాప్ నిర్మాణానికి కొంతవరకు సూచనగా నిలిచినది [Abhinav Sagar పని](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**అస్వీకరణ**:
ఈ పత్రం AI అనువాద సేవ [Co-op Translator](https://github.com/Azure/co-op-translator) ఉపయోగించి అనువదించబడింది. మేము ఖచ్చితత్వానికి ప్రయత్నిస్తున్నప్పటికీ, ఆటోమేటెడ్ అనువాదాలు తప్పులు లేదా అసమగ్రతలను కలిగి ఉండవచ్చు. దాని స్వదేశ భాషలో ఉన్న అసలు పత్రాన్ని అధికారం కలిగిన మూలంగా పరిగణించాలి. కీలకమైన సమాచారం కోసం, ప్రొఫెషనల్ మానవ అనువాదాన్ని సిఫారసు చేస్తాము. ఈ అనువాదం ఉపయోగం వల్ల కలిగే ఏవైనా అపార్థాలు లేదా తప్పుదారులు కోసం మేము బాధ్యత వహించము.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->