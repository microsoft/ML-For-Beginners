# Úvod do strojového učení

## [Kvíz před lekcí](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojové učení pro začátečníky – úvod do strojového učení pro začátečníky](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknutím na obrázek výše spustíte krátké video, které vás provede touto lekcí.

Vítejte v tomto kurzu klasického strojového učení pro začátečníky! Ať už se s tímto tématem setkáváte poprvé, nebo jste zkušený odborník na ML a chcete si v některé oblasti osvěžit znalosti, jsme rádi, že jste se k nám přidali! Chceme vytvořit přátelské výchozí místo pro vaše studium ML a rádi bychom vaši [zpětnou vazbu](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Úvod do ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknutím na obrázek výše spustíte video, ve kterém John Guttag z MIT představuje strojové učení

---
## Začínáme se strojovým učením

Než začnete tento studijní program, musíte si připravit počítač, abyste na něm mohli spouštět notebooky.

- **Nastavte si počítač pomocí těchto videí**. Pomocí následujících odkazů se naučíte [nainstalovat Python](https://youtu.be/CXZYvNRIAKM) do svého systému a [nastavit textový editor](https://youtu.be/EU8eayHWoZg) pro vývoj.
- **Naučte se Python**. Doporučujeme také mít základní znalosti [Pythonu](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programovacího jazyka užitečného pro datové vědce, který v tomto kurzu používáme.
- **Naučte se Node.js a JavaScript**. Při tvorbě webových aplikací v tomto kurzu několikrát používáme také JavaScript, takže budete potřebovat mít nainstalované [node](https://nodejs.org) a [npm](https://www.npmjs.com/) a také mít k dispozici [Visual Studio Code](https://code.visualstudio.com/) pro vývoj v Pythonu i JavaScriptu.
- **Vytvořte si účet na GitHubu**. Protože jste se dostali až sem na [GitHub](https://github.com), účet už možná máte. Pokud ne, vytvořte si ho a pak si tento studijní program forkněte, abyste ho mohli používat. (Klidně nám také dejte hvězdičku 😊)
- **Seznamte se se Scikit-learn**. Seznamte se s knihovnou [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), sadou knihoven pro ML, na které v těchto lekcích odkazujeme.

---
## Co je strojové učení?

Pojem „strojové učení“ patří dnes k nejpopulárnějším a nejčastěji používaným výrazům. Pokud máte nějakou zkušenost s technologiemi, bez ohledu na to, v jakém oboru pracujete, je velmi pravděpodobné, že jste tento pojem už někdy slyšeli. Principy strojového učení jsou však pro většinu lidí záhadou. Začátečníkům může toto téma někdy připadat nepřehledné. Proto je důležité porozumět tomu, co strojové učení skutečně je, a seznamovat se s ním postupně prostřednictvím praktických příkladů.

---
## Křivka mediálního zájmu

![křivka mediálního zájmu o ML](../../../../translated_images/cs/hype.07183d711a17aafe.webp)

> Google Trends ukazuje nedávnou „křivku mediálního zájmu“ o pojem „strojové učení“

---
## Tajemný vesmír

Žijeme ve vesmíru plném fascinujících záhad. Velcí vědci, jako byli Stephen Hawking, Albert Einstein a mnozí další, zasvětili svůj život hledání smysluplných informací, které odhalují tajemství světa kolem nás. Učení je součástí lidské přirozenosti: lidské dítě se během dospívání každým rokem učí novým věcem a odhaluje strukturu svého světa.

---
## Mozek dítěte

Mozek a smysly dítěte vnímají skutečnosti z jeho okolí a postupně se učí rozpoznávat skryté vzorce života. Ty dítěti pomáhají vytvářet logická pravidla, která mu umožňují rozpoznávat naučené vzorce. Díky procesu učení v lidském mozku jsou lidé nejvyspělejšími živými tvory na světě. Neustálým učením, při němž odhalujeme skryté vzorce a následně na nich stavíme inovace, se můžeme po celý život zdokonalovat. Tato schopnost učit se a rozvíjet souvisí s pojmem [plasticita mozku](https://www.simplypsychology.org/brain-plasticity.html). Mezi procesem učení v lidském mozku a koncepty strojového učení můžeme na první pohled najít určité motivační podobnosti.

---
## Lidský mozek

Lidský [mozek](https://www.livescience.com/29365-human-brain.html) vnímá skutečnosti z reálného světa, zpracovává vnímané informace, činí racionální rozhodnutí a na základě okolností provádí určité činnosti. Tomu říkáme inteligentní chování. Když do stroje naprogramujeme napodobení tohoto inteligentního chování, nazývá se to umělá inteligence (AI).

---
## Několik pojmů

Přestože se tyto pojmy mohou plést, strojové učení (ML) je důležitou podmnožinou umělé inteligence. **ML se zabývá využíváním specializovaných algoritmů k odhalování smysluplných informací a skrytých vzorců ve vnímaných datech, které podporují proces racionálního rozhodování**.

---
## AI, ML, hluboké učení

![AI, ML, hluboké učení, datová věda](../../../../translated_images/cs/ai-ml-ds.537ea441b124ebf6.webp)

> Diagram znázorňující vztahy mezi AI, ML, hlubokým učením a datovou vědou. Infografiku vytvořila [Jen Looper](https://twitter.com/jenlooper) inspirováno [touto grafikou](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Pojmy, které probereme

V tomto studijním programu probereme pouze základní pojmy strojového učení, které by měl znát každý začátečník. Zaměříme se na takzvané „klasické strojové učení“, především s využitím knihovny Scikit-learn, vynikající knihovny, kterou mnoho studentů používá k osvojení základů. Dobrá znalost základů strojového učení je nezbytná pro pochopení širších souvislostí umělé inteligence nebo hlubokého učení, a proto vám ji zde chceme nabídnout.

---
## V tomto kurzu se naučíte:

- základní pojmy strojového učení
- historii ML
- ML a spravedlnost
- techniky regresního ML
- techniky klasifikačního ML
- techniky shlukovacího ML
- techniky ML pro zpracování přirozeného jazyka
- techniky ML pro předpovídání časových řad
- posilované učení
- praktické využití ML

---
## Čemu se věnovat nebudeme

- hluboké učení
- neuronové sítě
- AI

Aby pro vás bylo učení snazší, vyhneme se složitostem neuronových sítí, „hlubokého učení“ – tedy tvorby modelů s mnoha vrstvami pomocí neuronových sítí – a AI. Těmto tématům se budeme věnovat v jiném studijním programu. Připravíme také budoucí studijní program o datové vědě, který se zaměří na tuto oblast širšího oboru.

---
## Proč studovat strojové učení?

Z pohledu systémů lze strojové učení definovat jako tvorbu automatizovaných systémů, které se dokážou z dat učit skryté vzorce a pomáhat tak při inteligentním rozhodování.

Tato motivace volně vychází z toho, jak se lidský mozek učí určitým věcem na základě dat, která vnímá z vnějšího světa.

✅ Zamyslete se na chvíli, proč by firma chtěla vyzkoušet strategie strojového učení namísto vytvoření systému s pevně zakódovanými pravidly.

---
## Proč záleží na kvalitě dat

Kvalitní data zlepšují výkon modelu. Nekvalitní nebo zašuměná data mohou vést k nepřesným předpovědím, a to i při použití pokročilých algoritmů strojového učení.

---
## Využití strojového učení

Strojové učení se dnes využívá téměř všude a je stejně všudypřítomné jako data, která proudí naší společností a která vytvářejí chytré telefony, připojená zařízení a další systémy. S ohledem na obrovský potenciál nejmodernějších algoritmů strojového učení výzkumníci zkoumají jejich schopnost řešit vícerozměrné a mezioborové problémy reálného světa, a dosahují přitom velmi pozitivních výsledků.

---
## Příklady využití ML

**Strojové učení můžete využít mnoha způsoby**:

- K předpovědi pravděpodobnosti onemocnění na základě pacientovy anamnézy nebo lékařských zpráv.
- K využití meteorologických dat pro předpovídání počasí.
- K pochopení sentimentu textu.
- K odhalování falešných zpráv a zastavení šíření propagandy.

Ve financích, ekonomii, vědách o Zemi, výzkumu vesmíru, biomedicínském inženýrství, kognitivních vědách a dokonce i v humanitních oborech se strojové učení používá k řešení náročných problémů daných oborů, které vyžadují rozsáhlé zpracování dat.

---
## Závěr

Strojové učení automatizuje objevování vzorců tím, že nachází smysluplné poznatky v datech z reálného světa nebo ve vygenerovaných datech. Ukázalo se jako velmi přínosné například v podnikání, zdravotnictví a finančnictví.

V blízké budoucnosti bude kvůli širokému rozšíření strojového učení nezbytné, aby lidé z jakéhokoli oboru rozuměli jeho základům.

---
# 🚀 Výzva

Nakreslete na papír nebo v online aplikaci, jako je [Excalidraw](https://excalidraw.com/), jak chápete rozdíly mezi AI, ML, hlubokým učením a datovou vědou. Přidejte několik příkladů problémů, které lze pomocí jednotlivých technik dobře řešit.

# [Kvíz po lekci](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Opakování a samostudium

Chcete-li se dozvědět více o práci s algoritmy ML v cloudu, projděte si tuto [vzdělávací cestu](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Projděte si [vzdělávací cestu](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) o základech ML.

---
# Úkol

[Začít](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->