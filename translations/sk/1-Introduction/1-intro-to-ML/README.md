# Úvod do strojového učenia

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojové učenie pre začiatočníkov – úvod do strojového učenia pre začiatočníkov](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video, ktoré vás prevedie touto lekciou.

Vitajte v tomto kurze klasického strojového učenia pre začiatočníkov! Či už ste v tejto oblasti úplnými nováčikmi alebo skúsenými odborníkmi na strojové učenie, ktorí si chcú zopakovať niektorú tému, teší nás, že ste sa k nám pridali! Chceme vytvoriť prívetivé miesto, kde môžete začať študovať strojové učenie, a radi si prečítame vaše [spätnú väzbu](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Úvod do strojového učenia](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknutím na obrázok vyššie si pozriete video, v ktorom John Guttag z MIT predstavuje strojové učenie

---
## Ako začať so strojovým učením

Pred začatím práce s týmito učebnými materiálmi si musíte nastaviť počítač tak, aby ste na ňom mohli spúšťať notebooky.

- **Nastavte si počítač pomocou týchto videí**. Pomocou nasledujúcich odkazov sa naučíte [nainštalovať Python](https://youtu.be/CXZYvNRIAKM) vo svojom systéme a [nastaviť textový editor](https://youtu.be/EU8eayHWoZg) na vývoj.
- **Naučte sa Python**. Odporúčame tiež základné znalosti jazyka [Python](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programovacieho jazyka užitočného pre dátových vedcov, ktorý používame v tomto kurze.
- **Naučte sa Node.js a JavaScript**. V tomto kurze niekoľkokrát použijeme aj JavaScript pri tvorbe webových aplikácií, preto budete potrebovať mať nainštalované [node](https://nodejs.org) a [npm](https://www.npmjs.com/) a tiež mať k dispozícii [Visual Studio Code](https://code.visualstudio.com/) na vývoj v jazykoch Python aj JavaScript.
- **Vytvorte si účet na GitHube**. Keďže ste nás našli tu na [GitHube](https://github.com), možno už účet máte. Ak nie, vytvorte si ho a potom si vytvorte fork týchto učebných materiálov, aby ste ich mohli používať. (Pokojne nám môžete dať aj hviezdičku 😊)
- **Preskúmajte Scikit-learn**. Oboznámte sa s knižnicou [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), súborom knižníc strojového učenia, na ktoré sa v týchto lekciách odkazujeme.

---
## Čo je strojové učenie?

Pojem „strojové učenie“ patrí v súčasnosti medzi najpopulárnejšie a najčastejšie používané výrazy. Ak máte aspoň nejaké znalosti o technológiách, bez ohľadu na oblasť, v ktorej pracujete, je dosť pravdepodobné, že ste tento pojem už aspoň raz počuli. Väčšine ľudí však princípy strojového učenia zostávajú záhadou. Začiatočníkom môže táto téma niekedy pripadať ohromujúca. Preto je dôležité porozumieť tomu, čo strojové učenie v skutočnosti je, a učiť sa o ňom postupne na praktických príkladoch.

---
## Krivka záujmu

![krivka záujmu o strojové učenie](../../../../translated_images/sk/hype.07183d711a17aafe.webp)

> Google Trends zobrazuje nedávnu „krivku záujmu“ o pojem „strojové učenie“

---
## Tajomný vesmír

Žijeme vo vesmíre plnom fascinujúcich záhad. Veľkí vedci, ako Stephen Hawking, Albert Einstein a mnohí ďalší, zasvätili svoj život hľadaniu zmysluplných informácií, ktoré odhaľujú tajomstvá sveta okolo nás. Taká je ľudská prirodzenosť: ľudské dieťa sa pri dospievaní rok čo rok učí nové veci a odhaľuje štruktúru sveta, v ktorom žije.

---
## Mozog dieťaťa

Mozog a zmysly dieťaťa vnímajú skutočnosti z jeho okolia a postupne sa učia skryté vzorce života, ktoré mu pomáhajú vytvárať logické pravidlá na rozpoznávanie naučených vzorcov. Vďaka procesu učenia v ľudskom mozgu sú ľudia najvyspelejšími živými tvormi na tomto svete. Neustále učenie sa objavovaním skrytých vzorcov a následným vytváraním nových poznatkov na ich základe nám umožňuje neustále sa zlepšovať počas celého života. Táto schopnosť učiť sa a rozvíjať sa súvisí s pojmom [plasticita mozgu](https://www.simplypsychology.org/brain-plasticity.html). Na prvý pohľad môžeme nájsť niekoľko inšpiratívnych podobností medzi procesom učenia v ľudskom mozgu a konceptmi strojového učenia.

---
## Ľudský mozog

Ľudský [mozog](https://www.livescience.com/29365-human-brain.html) vníma podnety z reálneho sveta, spracúva vnímané informácie, prijíma racionálne rozhodnutia a na základe okolností vykonáva určité činnosti. Tomu hovoríme inteligentné správanie. Keď do stroja naprogramujeme napodobenie tohto inteligentného správania, nazývame to umelou inteligenciou (AI).

---
## Terminológia

Hoci si tieto pojmy možno pomýliť, strojové učenie (ML) je dôležitou podmnožinou umelej inteligencie. **Strojové učenie využíva špecializované algoritmy na odhaľovanie zmysluplných informácií a skrytých vzorcov vo vnímaných dátach, ktoré pomáhajú pri racionálnom rozhodovaní**.

---
## AI, strojové učenie, hlboké učenie

![AI, strojové učenie, hlboké učenie, dátová veda](../../../../translated_images/sk/ai-ml-ds.537ea441b124ebf6.webp)

> Diagram znázorňujúci vzťahy medzi AI, strojovým učením, hlbokým učením a dátovou vedou. Infografika od používateľky [Jen Looper](https://twitter.com/jenlooper) inšpirovaná [touto grafikou](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Témy, ktorým sa budeme venovať

V týchto učebných materiáloch sa budeme venovať iba základným konceptom strojového učenia, ktoré by mal poznať každý začiatočník. Zameriame sa na takzvané „klasické strojové učenie“, predovšetkým pomocou knižnice Scikit-learn, vynikajúcej knižnice, ktorú mnohí študenti používajú na osvojenie si základov. Na pochopenie širších konceptov umelej inteligencie alebo hlbokého učenia sú nevyhnutné pevné základy strojového učenia, a preto vám ich chceme ponúknuť tu.

---
## V tomto kurze sa naučíte:

- základné koncepty strojového učenia
- históriu strojového učenia
- strojové učenie a spravodlivosť
- techniky regresie v strojovom učení
- techniky klasifikácie v strojovom učení
- techniky zhlukovania v strojovom učení
- techniky spracovania prirodzeného jazyka v strojovom učení
- techniky prognózovania časových radov v strojovom učení
- posilňovacie učenie
- praktické využitie strojového učenia

---
## Čomu sa venovať nebudeme

- hlboké učenie
- neurónové siete
- AI

Aby bolo učenie efektívnejšie, vyhneme sa zložitostiam neurónových sietí, „hlbokého učenia“ – tvorby viacvrstvových modelov pomocou neurónových sietí – a AI, ktorým sa budeme venovať v inom kurze. Pripravíme aj nadväzujúci kurz dátovej vedy, ktorý sa zameria na túto oblasť širšieho odboru.

---
## Prečo študovať strojové učenie?

Z pohľadu systémov sa strojové učenie definuje ako tvorba automatizovaných systémov, ktoré sa dokážu učiť skryté vzorce z dát a pomáhať pri inteligentnom rozhodovaní.

Táto myšlienka voľne vychádza z toho, ako sa ľudský mozog učí niektoré veci na základe údajov, ktoré vníma z vonkajšieho sveta.

✅ Zamyslite sa, prečo by firma chcela vyskúšať stratégie strojového učenia namiesto vytvorenia systému založeného na pevne zakódovaných pravidlách.

---
## Prečo záleží na kvalite dát

Kvalitné dáta zlepšujú výkonnosť modelu. Nekvalitné alebo zašumené dáta môžu viesť k nepresným predpovediam, a to aj pri použití pokročilých algoritmov strojového učenia.

---
## Využitie strojového učenia

Strojové učenie sa dnes využíva takmer všade a je rovnako všadeprítomné ako dáta, ktoré prúdia našou spoločnosťou a vytvárajú ich smartfóny, pripojené zariadenia a ďalšie systémy. Vzhľadom na obrovský potenciál najmodernejších algoritmov strojového učenia vedci skúmajú ich schopnosť riešiť viacrozmerné a multidisciplinárne problémy z reálneho života s veľmi dobrými výsledkami.

---
## Príklady využitia strojového učenia

**Strojové učenie môžete využiť mnohými spôsobmi**:

- Na predpovedanie pravdepodobnosti ochorenia na základe zdravotnej anamnézy alebo správ pacienta.
- Na využitie údajov o počasí pri predpovedaní poveternostných javov.
- Na určovanie sentimentu textu.
- Na odhaľovanie falošných správ a zastavenie šírenia propagandy.

Financie, ekonómia, vedy o Zemi, výskum vesmíru, biomedicínske inžinierstvo, kognitívna veda a dokonca aj humanitné odbory využívajú strojové učenie na riešenie náročných problémov vo svojich oblastiach, ktoré si vyžadujú intenzívne spracovanie dát.

---
## Záver

Strojové učenie automatizuje proces objavovania vzorcov tým, že nachádza zmysluplné poznatky v dátach z reálneho sveta alebo v generovaných dátach. Ukázalo sa ako veľmi užitočné okrem iného v podnikaní, zdravotníctve a finančných službách.

V blízkej budúcnosti bude pochopenie základov strojového učenia nevyhnutnosťou pre ľudí zo všetkých oblastí, keďže jeho využívanie sa stále rozširuje.

---
# 🚀 Výzva

Načrtnite na papier alebo v online aplikácii, napríklad [Excalidraw](https://excalidraw.com/), ako chápete rozdiely medzi AI, strojovým učením, hlbokým učením a dátovou vedou. Uveďte aj niekoľko príkladov problémov, ktoré sa dajú dobre riešiť jednotlivými technikami.

# [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Opakovanie a samostatné štúdium

Ak sa chcete dozvedieť viac o práci s algoritmami strojového učenia v cloude, prejdite na túto [vzdelávaciu cestu](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Absolvujte [vzdelávaciu cestu](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) o základoch strojového učenia.

---
# Zadanie

[Začnite pracovať](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->