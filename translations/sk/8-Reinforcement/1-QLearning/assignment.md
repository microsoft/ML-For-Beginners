# Realistickejší svet

V našej situácii sa Peter mohol pohybovať takmer bez únavy a hladu. V realistickejšom svete si musíme z času na čas sadnúť a oddýchnuť si, a tiež sa najesť. Urobme náš svet realistickejším zavedením nasledujúcich pravidiel:

1. Pri presune z jedného miesta na druhé Peter stráca **energiu** a získava určitú **únavu**.
2. Peter môže získať viac energie jedením jabĺk.
3. Peter sa môže zbaviť únavy odpočinkom pod stromom alebo na tráve (t. j. presunutím sa na políčko hracej plochy so stromom alebo trávou – zelené políčko)
4. Peter musí nájsť a zabiť vlka
5. Aby Peter zabil vlka, musí mať určitú úroveň energie a únavy, inak v súboji prehrá.
## Pokyny

Začnite s pôvodným súborom [notebook.ipynb](notebook.ipynb) ako východiskovým bodom riešenia.

Upravte vyššie uvedenú funkciu odmeny podľa pravidiel hry, spustite algoritmus posilňovaného učenia, aby ste našli najlepšiu stratégiu na výhru v hre, a porovnajte výsledky náhodného pohybu s výsledkami svojho algoritmu z hľadiska počtu vyhraných a prehratých hier.

> **Poznámka**: V novom svete je stav zložitejší a okrem polohy človeka zahŕňa aj úroveň únavy a energie. Stav môžete reprezentovať ako n-ticu (Board,energy,fatigue), alebo definovať triedu pre stav (môžete ju tiež odvodiť od `Board`), alebo dokonca upraviť pôvodnú `Board` triedu v súbore [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

Vo svojom riešení ponechajte kód zodpovedný za stratégiu náhodného pohybu a na konci porovnajte výsledky svojho algoritmu s náhodným pohybom.

> **Poznámka**: Možno bude potrebné upraviť hyperparametre, aby algoritmus fungoval, najmä počet epoch. Keďže úspešné (zdolanie vlka) je zriedkavou udalosťou, môžete očakávať oveľa dlhší čas trénovania.
## Hodnotiace kritériá

| Kritériá | Vynikajúce                                                                                                                                                                                             | Dostatočné                                                                                                                                                                                | Vyžaduje zlepšenie                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Notebook obsahuje definíciu pravidiel nového sveta, algoritmus Q-Learning a textové vysvetlenia. Algoritmus Q-Learning dokáže výrazne zlepšiť výsledky v porovnaní s náhodným pohybom. | Notebook je vytvorený, algoritmus Q-Learning je implementovaný a zlepšuje výsledky v porovnaní s náhodným pohybom, ale nie výrazne; alebo je notebook nedostatočne zdokumentovaný a kód má neprehľadnú štruktúru. | Bol vykonaný určitý pokus o nové definovanie pravidiel sveta, ale algoritmus Q-Learning nefunguje alebo funkcia odmeny nie je úplne definovaná. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->