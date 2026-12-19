# Básnická licence

## Pokyny

Prozkoumejte [básně Emily Dickinsonové z PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) jak dobře skóre sentimentu zachycuje tón básně. Odpověď obsahuje název a verše každé básně. Uložte propojený soubor JSON jako `dickinson.json` vedle svého notebooku a načtěte jej pomocí standardní knihovny Pythonu:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Po tomto jednorázovém stažení můžete níže uvedené očíslované kroky dokončit offline. TextBlob, nainstalovaný podle [požadavků kurzu](../../../../requirements.txt), skóruje básně lokálně bez dalších stahování dat.

1. Vyberte tři básně. Než je ohodnotíte, každou si přečtěte a zaznamenejte, zda její tón vnímáte jako pozitivní, negativní, smíšený, nebo neutrální. Uveďte verš, který vaše čtení dokládá.
2. Spojte verše každé básně do řetězce a pomocí `TextBlob(text).sentiment` z lekce zjistěte její polaritu a subjektivitu. Obě skóre zaznamenejte spolu s názvem a svou interpretací.
3. Porovnejte svá čtení se skóre. Která slova by mohla skóre vysvětlit? Kde závisí význam básně na kontextu, který skóre nezachycuje?

Pokud máte přístup k analýze sentimentu v Azure, můžete také odeslat stejné básně a porovnat její předpovězené štítky se svým čtením a polaritou z TextBlobu. Tento volitelný krok odešle básně externí službě, proto odesílejte pouze tyto publikované básně, nikdy osobní, soukromý ani citlivý text.

## Hodnoticí kritéria

| Kritéria | Vynikající                                                                  | Vyhovující                                                | Je třeba zlepšit        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Notebook obsahuje důkladnou analýzu ukázkového výstupu autora | Notebook je neúplný nebo neprovádí analýzu | Notebook není předložen |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Prohlášení o omezení odpovědnosti**:
Tento dokument byl přeložen pomocí AI překladatelské služby [Co-op Translator](https://github.com/Azure/co-op-translator). Přestože usilujeme o co největší přesnost, mějte prosím na paměti, že automatizované překlady mohou obsahovat chyby nebo nepřesnosti. Originální dokument v jeho mateřském jazyce by měl být považován za autoritativní zdroj. Pro kritické informace se doporučuje profesionální lidský překlad. Nejsme odpovědní za jakékoli nedorozumění nebo nesprávné interpretace vzniklé použitím tohoto překladu.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->