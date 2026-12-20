# Licență poetică

## Instrucțiuni

Folosiți [poeziile lui Emily Dickinson din PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) pentru a explora cât de bine surprinde un scor de sentiment tonul unei poezii. Răspunsul conține titlul și versurile fiecărei poezii. Salvați fișierul JSON asociat sub numele `dickinson.json` în același director cu notebookul și încărcați-l folosind biblioteca standard Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

După această descărcare unică, puteți parcurge offline pașii numerotați de mai jos. TextBlob, instalat odată cu [cerințele cursului](../../../../requirements.txt), evaluează poeziile local, fără descărcări suplimentare de date.

1. Alegeți trei poezii. Înainte de a le evalua, citiți-le pe fiecare și notați dacă vi se pare că tonul ei este pozitiv, negativ, mixt sau neutru. Citați un vers care vă susține interpretarea.
2. Uniți versurile fiecărei poezii într-un șir de caractere și folosiți metoda din lecție `TextBlob(text).sentiment` pentru a obține polaritatea și subiectivitatea acesteia. Notați cele două scoruri alături de titlu și de interpretarea voastră.
3. Comparați interpretările voastre cu scorurile. Ce cuvinte ar putea explica un scor? În ce locuri depinde sensul poeziei de un context pe care scorul nu îl surprinde?

Dacă aveți acces la analiza sentimentelor Azure, puteți trimite și aceleași poezii și compara etichetele prezise cu interpretările voastre și cu polaritatea calculată de TextBlob. Acest pas opțional trimite poeziile către un serviciu extern; trimiteți, așadar, numai aceste poezii publicate, niciodată texte personale, private sau sensibile.

## Grilă de evaluare

| Criterii | Excelent                                                                  | Satisfăcător                                                | Necesită îmbunătățiri        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Este prezentat un notebook care include o analiză solidă a rezultatului-exemplu al unui autor | Notebookul este incomplet sau nu efectuează nicio analiză | Nu este prezentat niciun notebook |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->