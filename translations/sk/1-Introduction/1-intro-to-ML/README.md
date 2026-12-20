# Úvod do strojového učenia

## [Kvíz pred lekciou](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Strojové učenie pre začiatočníkov – úvod do strojového učenia pre začiatočníkov](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknutím na obrázok vyššie si pozriete krátke video, ktoré vás prevedie touto lekciou.

Vitajte v tomto kurze klasického strojového učenia pre začiatočníkov! Či už sa s touto témou stretávate po prvýkrát, alebo ste skúsený odborník na ML, ktorý si chce zopakovať niektorú oblasť, teší nás, že ste sa k nám pridali! Chceme vytvoriť priateľské prostredie, ktoré vám pomôže začať so štúdiom ML, a radi zhodnotíme vaše [pripomienky](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Úvod do ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknutím na obrázok vyššie si pozriete video: John Guttag z MIT predstavuje strojové učenie

---
## Začíname so strojovým učením

Pred začatím tohto študijného programu si musíte pripraviť počítač tak, aby ste na ňom mohli lokálne spúšťať notebooky.

- **Nastavte si počítač podľa týchto videí**. Pomocou nasledujúcich odkazov sa naučte [nainštalovať Python](https://youtu.be/CXZYvNRIAKM) do svojho systému a [nastaviť textový editor](https://youtu.be/EU8eayHWoZg) na vývoj.
- **Naučte sa Python**. Odporúčame tiež základnú znalosť [Pythonu](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), programovacieho jazyka užitočného pre dátových vedcov, ktorý používame v tomto kurze.
- **Naučte sa Node.js a JavaScript**. Pri tvorbe webových aplikácií v tomto kurze niekoľkokrát používame aj JavaScript, takže budete potrebovať mať nainštalované [node](https://nodejs.org) a [npm](https://www.npmjs.com/) , ako aj [Visual Studio Code](https://code.visualstudio.com/) na vývoj v jazykoch Python a JavaScript.
- **Vytvorte si účet na GitHube**. Keďže ste sa k nám dostali na [GitHube](https://github.com), účet už možno máte. Ak nie, vytvorte si ho a potom si tento študijný program rozvetvite, aby ste ho mohli používať sami. (Pokojne nám dajte aj hviezdičku 😊)
- **Preskúmajte Scikit-learn**. Oboznámte sa s [knižnicou Scikit-learn](https://scikit-learn.org/stable/user_guide.html), súborom knižníc ML, na ktoré sa v týchto lekciách odvolávame.

---
## Čo je strojové učenie?

Pojem „strojové učenie“ patrí v súčasnosti medzi najpopulárnejšie a najčastejšie používané pojmy. Ak máte aspoň nejaké znalosti o technológiách, je dosť pravdepodobné, že ste sa s ním už stretli, bez ohľadu na oblasť, v ktorej pracujete. Ako však strojové učenie funguje, zostáva pre väčšinu ľudí záhadou. Začiatočníkom sa táto téma môže niekedy zdať náročná. Preto je dôležité porozumieť tomu, čo strojové učenie v skutočnosti je, a spoznávať ho postupne prostredníctvom praktických príkladov.

---
## Krivka záujmu

![krivka záujmu o ML](../../../../translated_images/sk/hype.07183d711a17aafe.webp)

> Google Trends zobrazuje nedávnu „krivku záujmu“ o pojem „strojové učenie“

---
## Záhadný vesmír

Žijeme vo vesmíre plnom fascinujúcich záhad. Významní vedci ako Stephen Hawking, Albert Einstein a mnohí ďalší zasvätili svoj život hľadaniu zmysluplných poznatkov, ktoré odhaľujú tajomstvá sveta okolo nás. Učenie je súčasťou ľudskej prirodzenosti: ľudské dieťa sa rok čo rok učí nové veci a odhaľuje štruktúru svojho sveta, až kým nedospeje.

---
## Mozog dieťaťa

Mozog a zmysly dieťaťa vnímajú skutočnosti z jeho okolia a postupne sa učia rozpoznávať skryté vzorce života, ktoré dieťaťu pomáhajú vytvárať logické pravidlá na rozpoznávanie naučených vzorcov. Vďaka učeniu je ľudský mozog človeka najvyspelejším živým tvorom na tomto svete. Neustále sa učíme objavovaním skrytých vzorcov a následným vytváraním nových vecí na ich základe, čo nám počas života umožňuje stále sa zlepšovať. Táto schopnosť učiť sa a rozvíjať sa súvisí s pojmom [plasticita mozgu](https://www.simplypsychology.org/brain-plasticity.html). Na prvý pohľad môžeme nájsť určité motivačné podobnosti medzi procesom učenia ľudského mozgu a pojmami strojového učenia.

---
## Ľudský mozog

Ľudský [mozog](https://www.livescience.com/29365-human-brain.html) vníma skutočnosti z reálneho sveta, spracúva vnímané informácie, prijíma racionálne rozhodnutia a na základe okolností vykonáva určité činnosti. Tomu hovoríme inteligentné správanie. Keď do stroja naprogramujeme napodobneninu procesu inteligentného správania, hovoríme tomu umelá inteligencia (AI).

---
## Niekoľko pojmov

Hoci si tieto pojmy možno zamieňať, strojové učenie (ML) je dôležitou podmnožinou umelej inteligencie. **ML sa zaoberá používaním špecializovaných algoritmov na získavanie zmysluplných informácií a odhaľovanie skrytých vzorcov vo vnímaných údajoch, ktoré pomáhajú potvrdiť proces racionálneho rozhodovania**.

---
## AI, ML, hlboké učenie

![AI, ML, hlboké učenie, dátová veda](../../../../translated_images/sk/ai-ml-ds.537ea441b124ebf6.webp)

> Diagram znázorňujúci vzťahy medzi AI, ML, hlbokým učením a dátovou vedou. Infografiku vytvorila [Jen Looper](https://twitter.com/jenlooper) inšpirovaná [touto grafikou](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Čomu sa budeme venovať

V tomto študijnom programe sa budeme venovať iba základným pojmom strojového učenia, ktoré by mal poznať každý začiatočník. Vysvetlíme si takzvané „klasické strojové učenie“, a to najmä pomocou knižnice Scikit-learn, ktorú mnohí študenti používajú na osvojenie základov. Na pochopenie širších súvislostí umelej inteligencie alebo hlbokého učenia sú nevyhnutné pevné základy strojového učenia, a preto vám ich chceme ponúknuť práve tu.

---
## V tomto kurze sa naučíte:

- základné pojmy strojového učenia
- históriu ML
- ML a spravodlivosť
- techniky regresie v ML
- techniky klasifikácie v ML
- techniky zhlukovania v ML
- techniky spracovania prirodzeného jazyka v ML
- techniky predpovedania časových radov v ML
- posilňované učenie
- praktické využitia ML

---
## Čomu sa nebudeme venovať

- hlbokému učeniu
- neurónovým sieťam
- AI

Aby bolo učenie efektívnejšie, vyhneme sa zložitostiam neurónových sietí, „hlbokému učeniu“ – tvorbe modelov s mnohými vrstvami pomocou neurónových sietí – a AI, ktorým sa budeme venovať v inom študijnom programe. Pripravujeme aj samostatný študijný program o dátovej vede, ktorý sa zameria na túto oblasť širšieho odboru.

---
## Prečo študovať strojové učenie?

Z pohľadu systémov sa strojové učenie definuje ako vytváranie automatizovaných systémov, ktoré sa dokážu učiť skryté vzorce z údajov a pomáhať pri prijímaní inteligentných rozhodnutí.

Táto myšlienka je voľne inšpirovaná tým, ako sa ľudský mozog učí určité veci na základe údajov, ktoré vníma z okolitého sveta.

✅ Zamyslite sa na chvíľu nad tým, prečo by firma chcela vyskúšať stratégie strojového učenia namiesto vytvorenia systému založeného na pevne zakódovaných pravidlách.

---
## Prečo záleží na kvalite údajov

Kvalitné údaje zlepšujú výkonnosť modelu. Nekvalitné alebo zašumené údaje môžu viesť k nepresným predpovediam, a to aj pri použití pokročilých algoritmov strojového učenia.

---
## Využitie strojového učenia

Strojové učenie sa dnes využíva takmer všade a je rovnako všadeprítomné ako údaje, ktoré prúdia našou spoločnosťou a vytvárajú ich smartfóny, pripojené zariadenia a iné systémy. Vzhľadom na obrovský potenciál najmodernejších algoritmov strojového učenia skúmajú výskumníci ich schopnosť riešiť viacrozmerné a interdisciplinárne problémy z reálneho života s veľmi pozitívnymi výsledkami.

---
## Príklady využitia ML

**Strojové učenie môžete využiť mnohými spôsobmi**:

- Na predpovedanie pravdepodobnosti ochorenia na základe zdravotnej anamnézy alebo správ pacienta.
- Na využitie meteorologických údajov pri predpovedaní počasia.
- Na určovanie sentimentu textu.
- Na odhaľovanie falošných správ a zastavenie šírenia propagandy.

Financie, ekonómia, vedy o Zemi, výskum vesmíru, biomedicínske inžinierstvo, kognitívna veda a dokonca aj humanitné odbory využívajú strojové učenie na riešenie náročných problémov vo svojich oblastiach, ktoré si vyžadujú intenzívne spracovanie údajov.

---
## Záver

Strojové učenie automatizuje objavovanie vzorcov tým, že získava zmysluplné poznatky z údajov z reálneho sveta alebo z vytvorených údajov. Ukázalo sa ako veľmi cenné v podnikaní, zdravotníctve, financiách a ďalších oblastiach.

V blízkej budúcnosti bude vzhľadom na jeho široké rozšírenie nevyhnutné, aby ľudia z akejkoľvek oblasti rozumeli základom strojového učenia.

---
# 🚀 Výzva

Na papieri alebo v online aplikácii, napríklad v [Excalidraw](https://excalidraw.com/), načrtnite, ako chápete rozdiely medzi AI, ML, hlbokým učením a dátovou vedou. Pridajte aj niekoľko príkladov problémov, ktoré sa dajú jednotlivými technikami dobre riešiť.

# [Kvíz po lekcii](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Opakovanie a samoštúdium

Ak sa chcete dozvedieť viac o práci s algoritmami ML v cloude, postupujte podľa tejto [vzdelávacej cesty](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Absolvujte [vzdelávaciu cestu](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) o základoch ML.

---
# Zadanie

[Začíname](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->