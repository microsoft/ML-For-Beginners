# Poetická licencia

## Pokyny

Použite [básne Emily Dickinsonovej z PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) na preskúmanie toho, ako dobre skóre sentimentu zachytáva tón básne. Odpoveď obsahuje názov a verše každej básne. Uložte prepojený JSON ako `dickinson.json` vedľa svojho notebooku a načítajte ho pomocou štandardnej knižnice Pythonu:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Po tomto jednorazovom stiahnutí môžete nižšie uvedené očíslované kroky dokončiť offline. TextBlob, nainštalovaný spolu s [požiadavkami kurzu](../../../../requirements.txt), vyhodnocuje básne lokálne bez ďalšieho sťahovania údajov.

1. Vyberte si tri básne. Pred ich vyhodnotením si každú prečítajte a zaznamenajte, či jej tón vnímate ako pozitívny, negatívny, zmiešaný alebo neutrálny. Uveďte verš, ktorý podporuje váš názor.
2. Spojte verše každej básne do jedného reťazca a použite `TextBlob(text).sentiment` na získanie jej polarity a subjektivity. Zaznamenajte tieto dve skóre spolu s názvom a svojou interpretáciou.
3. Porovnajte svoje hodnotenia so skóre. Ktoré slová by mohli skóre vysvetľovať? Kde význam básne závisí od kontextu, ktorý skóre nezachytí?

Ak máte prístup k analýze sentimentu v Azure, môžete odoslať tie isté básne a porovnať jej predpovedané označenia so svojimi hodnoteniami a polaritou TextBlobu. Tento voliteľný krok odosiela básne externej službe, preto odosielajte iba tieto publikované básne, nikdy osobný, súkromný ani citlivý text.

## Hodnotiace kritériá

| Kritériá | Vynikajúce                                                                  | Dostatočné                                                | Vyžaduje zlepšenie        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Notebook obsahuje dôkladnú analýzu ukážkového výstupu autora | Notebook je neúplný alebo neobsahuje analýzu | Notebook nie je odovzdaný |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Vyhlásenie o zodpovednosti**:
Tento dokument bol preložený pomocou AI prekladateľskej služby [Co-op Translator](https://github.com/Azure/co-op-translator). Hoci sa snažíme o presnosť, vezmite prosím na vedomie, že automatické preklady môžu obsahovať chyby alebo nepresnosti. Pôvodný dokument v jeho natívnom jazyku by mal byť považovaný za autoritatívny zdroj. Pre kritické informácie sa odporúča profesionálny ľudský preklad. Nie sme zodpovední za žiadne nedorozumenia alebo nesprávne interpretácie vyplývajúce z použitia tohto prekladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->