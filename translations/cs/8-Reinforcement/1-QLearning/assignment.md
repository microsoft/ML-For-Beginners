# Realističtější svět

V naší situaci se Peter mohl pohybovat téměř bez únavy a hladu. V realističtějším světě si musíme čas od času sednout a odpočinout si a také se najíst. Udělejme náš svět realističtějším implementací následujících pravidel:

1. Při přesunu z jednoho místa na druhé Peter ztrácí **energii** a získává určitou **únavu**.
2. Peter může získat více energie tím, že bude jíst jablka.
3. Peter se může zbavit únavy odpočinkem pod stromem nebo na trávě (tj. vstupem na políčko hrací desky se stromem nebo trávou – zelené pole)
4. Peter musí najít vlka a zabít ho
5. Aby Peter vlka zabil, musí mít určitou úroveň energie a únavy, jinak souboj prohraje.
## Pokyny

Jako výchozí bod pro své řešení použijte původní [notebook.ipynb](notebook.ipynb) sešit.

Upravte výše uvedenou funkci odměny podle pravidel hry, spusťte algoritmus posilovaného učení, aby se naučil nejlepší strategii pro vítězství ve hře, a porovnejte výsledky náhodného pohybu a svého algoritmu z hlediska počtu vyhraných a prohraných her.

> **Poznámka**: Ve vašem novém světě je stav složitější a kromě pozice člověka zahrnuje také úroveň únavy a energie. Stav můžete reprezentovat jako n-tici (Board,energy,fatigue), nebo definovat třídu pro stav (můžete ji také odvodit od `Board`), nebo dokonce upravit původní `Board` třídu v souboru [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Ve svém řešení ponechte kód zodpovědný za strategii náhodného pohybu a na konci porovnejte výsledky svého algoritmu s náhodným pohybem.

> **Poznámka**: Možná budete muset upravit hyperparametry, aby algoritmus fungoval, zejména počet epoch. Protože úspěch ve hře (souboj s vlkem) je vzácnou událostí, můžete očekávat mnohem delší dobu trénování.
## Hodnoticí kritéria

| Kritéria | Vynikající                                                                                                                                                                                             | Dostatečné                                                                                                                                                                                | Je třeba zlepšit                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Notebook obsahuje definici pravidel nového světa, algoritmus Q-Learning a několik textových vysvětlení. Algoritmus Q-Learning dokáže výrazně zlepšit výsledky ve srovnání s náhodným pohybem. | Notebook je předložen, algoritmus Q-Learning je implementován a zlepšuje výsledky ve srovnání s náhodným pohybem, ale ne výrazně; nebo je notebook nedostatečně zdokumentován a kód nemá dobře strukturovaný. | Byl učiněn určitý pokus o nové definování pravidel světa, ale algoritmus Q-Learning nefunguje nebo není funkce odměny plně definována. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->