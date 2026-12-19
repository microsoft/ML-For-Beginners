# Úvod do učení posilováním

Učení posilováním (RL) je vedle učení s učitelem a učení bez učitele považováno za jedno ze základních paradigmat strojového učení. RL je především o rozhodování: o přijímání správných rozhodnutí, nebo alespoň o učení se z nich.

Představte si simulované prostředí, například akciový trh. Co se stane, když zavedete určité nařízení? Má pozitivní, nebo negativní účinek? Pokud se stane něco negativního, musíte toto _negativní posílení_, využít k poučení a změnit směr. Pokud je výsledek pozitivní, musíte na něm stavět — jde o _pozitivní posílení_.

![Petr a vlk](../../../translated_images/cs/peter.779730f9ba3a8a8d.webp)

> Petr a jeho přátelé musí uniknout hladovému vlkovi! Obrázek od [Jen Looper](https://twitter.com/jenlooper)

## Regionální téma: Petr a vlk (Rusko)

[Petr a vlk](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) je hudební pohádka, kterou napsal ruský skladatel [Sergej Prokofjev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Vypráví o mladém pionýrovi Petrovi, který odvážně vychází z domu na lesní mýtinu, aby pronásledoval vlka. V této části natrénujeme algoritmy strojového učení, které Petrovi pomohou:

- **Prozkoumat** okolí a vytvořit optimální navigační mapu
- **Naučit se** používat skateboard a udržovat na něm rovnováhu, aby se mohl pohybovat rychleji.

[![Petr a vlk](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Kliknutím na obrázek výše si poslechnete Petra a vlka od Prokofjeva

## Učení posilováním

V předchozích částech jste se seznámili se dvěma příklady úloh strojového učení:

- **S učitelem**, kdy máme datové sady s příklady řešení úlohy, kterou chceme vyřešit. [Klasifikace](../4-Classification/README.md) a [regrese](../2-Regression/README.md) jsou úlohy učení s učitelem.
- **Bez učitele**, kdy nemáme označená trénovací data. Hlavním příkladem učení bez učitele je [shlukování](../5-Clustering/README.md).

V této části vám představíme nový typ úlohy učení, který nevyžaduje označená trénovací data. Existuje několik typů takových úloh:

- **[Částečně supervidované učení](https://wikipedia.org/wiki/Semi-supervised_learning)**, kdy máme mnoho neoznačených dat, která lze použít k předtrénování modelu.
- **[Učení posilováním](https://wikipedia.org/wiki/Reinforcement_learning)**, při kterém se agent učí, jak se chovat, tím, že provádí pokusy v simulovaném prostředí.

### Příklad – počítačová hra

Předpokládejme, že chcete naučit počítač hrát hru, například šachy nebo [Super Mario](https://wikipedia.org/wiki/Super_Mario). Aby počítač mohl hrát hru, potřebujeme, aby v každém herním stavu předpověděl, jaký tah má provést. Může se zdát, že jde o problém klasifikace, ale není tomu tak — nemáme totiž datovou sadu obsahující stavy a odpovídající akce. Nějaká data sice můžeme mít, například záznamy šachových partií nebo nahrávky hráčů hrajících Super Mario, ale je pravděpodobné, že tato data nebudou dostatečně pokrývat dostatečně velký počet možných stavů.

Místo hledání existujících herních dat **učení posilováním** (RL) vychází z myšlenky *nechat počítač hrát* mnohokrát a pozorovat výsledek. Abychom tedy mohli použít učení posilováním, potřebujeme dvě věci:

- **Prostředí** a **simulátor** které nám umožní hrát hru mnohokrát. Tento simulátor by definoval všechna herní pravidla i možné stavy a akce.

- **Funkci odměny**, která by nám říkala, jak dobře se nám dařilo při každém tahu nebo v celé hře.

Hlavní rozdíl mezi ostatními typy strojového učení a RL spočívá v tom, že u RL obvykle nevíme, zda jsme vyhráli, nebo prohráli, dokud hru nedokončíme. Nemůžeme tedy říct, zda je určitý tah sám o sobě dobrý, či nikoli — odměnu získáme až na konci hry. Naším cílem je navrhnout algoritmy, které nám umožní trénovat model za nejistých podmínek. Seznámíme se s jedním algoritmem RL, který se nazývá **Q-learning**.

## Lekce

1. [Úvod do učení posilováním a Q-Learning](1-QLearning/README.md)
2. [Použití simulačního prostředí Gymnasium](2-Gym/README.md)

## Poděkování

„Úvod do učení posilováním“ napsal s ♥️ [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->