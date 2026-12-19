# Úvod do strojového učení

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojové učení pro začátečníky – Úvod do strojového učení pro začátečníky](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknutím na obrázek výše si přehrajete krátké video, které vás provede touto lekcí.

Vítejte v tomto kurzu klasického strojového učení pro začátečníky! Ať už jste v tomto tématu úplnými nováčky, nebo zkušenými odborníky na strojové učení, kteří si chtějí osvěžit znalosti v určité oblasti, jsme rádi, že jste se k nám připojili! Chceme vytvořit přátelské prostředí, které vám usnadní začátky se studiem strojového učení, a rádi si přečteme vaše [zpětnou vazbu](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Úvod do strojového učení](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknutím na obrázek výše si přehrajete video, ve kterém John Guttag z MIT představuje strojové učení

---
## Začínáme se strojovým učením

Než začnete s těmito studijními materiály, musíte si připravit počítač tak, aby na něm bylo možné spouštět notebooky lokálně.

- **Nastavte si počítač podle těchto videí**. Na následujících odkazech se dozvíte [jak nainstalovat Python](https://youtu.be/CXZYvNRIAKM) do svého systému a [jak nastavit textový editor](https://youtu.be/EU8eayHWoZg) pro vývoj.
- **Naučte se Python**. Doporučujeme také základní znalost [Pythonu](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programovacího jazyka užitečného pro datové vědce, který v tomto kurzu používáme.
- **Naučte se Node.js a JavaScript**. JavaScript několikrát použijeme také při tvorbě webových aplikací, proto budete potřebovat mít nainstalované [node](https://nodejs.org) a [npm](https://www.npmjs.com/) a také mít k dispozici [Visual Studio Code](https://code.visualstudio.com/) pro vývoj v Pythonu i JavaScriptu.
- **Vytvořte si účet na GitHubu**. Protože jste se k nám dostali na [GitHubu](https://github.com), možná už účet máte. Pokud ne, vytvořte si ho a poté si tento studijní materiál forkněte, abyste ho mohli používat sami. (Klidně nám také dejte hvězdičku 😊)
- **Prozkoumejte Scikit-learn**. Seznamte se s [knihovnou Scikit-learn](https://scikit-learn.org/stable/user_guide.html), souborem knihoven pro strojové učení, na které se v těchto lekcích odkazujeme.

---
## Co je strojové učení?

Pojem „strojové učení“ patří dnes k nejpopulárnějším a nejčastěji používaným výrazům. Pokud máte alespoň nějaké povědomí o technologiích, bez ohledu na obor, ve kterém pracujete, je docela pravděpodobné, že jste se s tímto pojmem už někdy setkali. Většině lidí však principy strojového učení zůstávají záhadou. Začátečníkům může toto téma někdy připadat ohromující. Proto je důležité pochopit, co strojové učení vlastně je, a seznamovat se s ním postupně prostřednictvím praktických příkladů.

---
## Křivka rozruchu

![křivka rozruchu kolem strojového učení](../../../../translated_images/cs/hype.07183d711a17aafe.webp)

> Google Trends zobrazuje nedávnou „křivku rozruchu“ kolem pojmu „strojové učení“

---
## Tajemný vesmír

Žijeme ve vesmíru plném fascinujících záhad. Velcí vědci jako Stephen Hawking, Albert Einstein a mnozí další zasvětili svůj život hledání smysluplných poznatků, které odhalují tajemství světa kolem nás. Učení je součástí lidské podstaty: lidské dítě se při dospívání rok za rokem učí novým věcem a odhaluje strukturu svého světa.

---
## Mozek a smysly dítěte vnímají skutečnosti z jeho okolí a postupně se učí rozpoznávat skryté vzorce života. Ty dítěti pomáhají vytvářet logická pravidla pro rozpoznávání naučených vzorců. Díky procesu učení v lidském mozku jsou lidé nejvyspělejšími živými tvory na tomto světě. Neustálé učení prostřednictvím objevování skrytých vzorců a následné inovování na jejich základě nám umožňuje celý život se zdokonalovat. Tato schopnost učit se a rozvíjet souvisí s pojmem, kterému se říká

plasticita mozku [. Na první pohled lze mezi procesem učení v lidském mozku a koncepty strojového učení najít určité povzbudivé podobnosti.](https://www.simplypsychology.org/brain-plasticity.html)Lidský mozek

---
## Lidský mozek

Lidský mozek [vnímá podněty z reálného světa, zpracovává získané informace, rozhoduje se na základě logického úsudku a podle okolností vykonává určité činnosti. Tomu říkáme inteligentní chování. Když do stroje naprogramujeme napodobeninu inteligentního chování, říká se tomu umělá inteligence](https://www.livescience.com/29365-human-brain.html) AI (Několik pojmů).

---
## Přestože se tyto pojmy mohou plést, strojové učení

ML (je důležitou podmnožinou umělé inteligence.) Strojové učení využívá specializované algoritmy k odhalování smysluplných informací a skrytých vzorců v získaných datech, které pomáhají ověřovat správnost rozhodování založeného na logickém úsudku **AI, ML, hluboké učení**.

---
## AI, ML, hluboké učení, datová věda

![Diagram znázorňující vztahy mezi AI, ML, hlubokým učením a datovou vědou. Infografiku vytvořila](../../../../translated_images/cs/ai-ml-ds.537ea441b124ebf6.webp)

> Jen Looper [inspirováno](https://twitter.com/jenlooper) touto grafikou [Témata, kterými se budeme zabývat](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## V těchto studijních materiálech se budeme věnovat pouze základním konceptům strojového učení, které by měl znát každý začátečník. Zaměříme se na takzvané „klasické strojové učení“ a budeme používat především Scikit-learn, skvělou knihovnu, kterou mnoho studentů využívá k osvojení základů. Dobrá znalost základů strojového učení je nezbytná pro pochopení širších souvislostí umělé inteligence nebo hlubokého učení, a proto vám ji zde chceme nabídnout.

V tomto kurzu se naučíte:

---
## základní koncepty strojového učení

- historii ML
- ML a férovost
- techniky ML pro regresi
- techniky ML pro klasifikaci
- techniky ML pro shlukování
- techniky ML pro zpracování přirozeného jazyka
- techniky ML pro předpovídání časových řad
- posilované učení
- praktické využití ML
- Čemu se věnovat nebudeme

---
## hlubokému učení

- neuronovým sítím
- AI
- Aby pro vás bylo učení přínosnější, vyhneme se složitostem neuronových sítí, „hlubokého učení“ – tvorbě vícevrstvých modelů pomocí neuronových sítí – a AI, kterým se budeme věnovat v jiných studijních materiálech. Připravíme také navazující studijní materiály o datové vědě, které se zaměří na tuto část širšího oboru.

Proč studovat strojové učení?

---
## Z pohledu systémů se strojové učení definuje jako tvorba automatizovaných systémů, které se dokážou učit skryté vzorce z dat a pomáhat tak při inteligentním rozhodování.

Tato myšlenka volně vychází z toho, jak se lidský mozek učí určité věci na základě dat vnímaných z okolního světa.

✅ Zamyslete se na chvíli nad tím, proč by firma chtěla zkusit využívat přístupy strojového učení namísto vytvoření systému založeného na pevně zakódovaných pravidlech.

Proč záleží na kvalitě dat

---
## Kvalitní data zlepšují výkon modelu. Nekvalitní nebo zašuměná data mohou vést k nepřesným předpovědím, a to i při použití pokročilých algoritmů strojového učení.

Využití strojového učení

---
## Strojové učení se dnes uplatňuje téměř všude a je stejně všudypřítomné jako data, která obíhají v našich společnostech a vznikají v našich chytrých telefonech, připojených zařízeních a dalších systémech. S ohledem na obrovský potenciál nejmodernějších algoritmů strojového učení zkoumají vědci jejich schopnost řešit vícerozměrné a mezioborové problémy z reálného světa, a dosahují přitom skvělých výsledků.

Příklady využití ML

---
## Strojové učení můžete využít mnoha způsoby

**K předpovídání pravděpodobnosti onemocnění na základě zdravotní historie nebo zpráv pacienta.**:

- K využití meteorologických dat pro předpovídání počasí.
- K rozpoznávání sentimentu textu.
- K odhalování falešných zpráv a zastavení šíření propagandy.
- Strojové učení se uplatňuje ve financích, ekonomii, vědách o Zemi, průzkumu vesmíru, biomedicínském inženýrství, kognitivní vědě a dokonce i v humanitních oborech, kde pomáhá řešit náročné problémy vyžadující zpracování velkého množství dat.

Závěr

---
## Strojové učení automatizuje proces objevování vzorců tím, že odhaluje smysluplné poznatky z dat z reálného světa nebo ze synteticky vytvořených dat. Ukázalo se jako velmi přínosné mimo jiné v oblasti podnikání, zdravotnictví a financí.

Vzhledem k širokému rozšíření strojového učení bude v blízké budoucnosti nutné, aby lidé z jakéhokoli oboru rozuměli jeho základům.

🚀 Výzva

---
# Načrtněte na papír nebo v online aplikaci, jako je

Excalidraw [, jak chápete rozdíly mezi AI, ML, hlubokým učením a datovou vědou. Uveďte také několik příkladů problémů, k jejichž řešení se jednotlivé přístupy hodí.](https://excalidraw.com/)Kvíz po lekci

# [Opakování a samostatné studium](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Chcete-li se dozvědět více o práci s algoritmy ML v cloudu, projděte si tuto

studijní cestu [Projděte si](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

studijní cestu [o základech ML.](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) Úkol

---
# Začněte pracovat.

[Rozběhněte to](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->