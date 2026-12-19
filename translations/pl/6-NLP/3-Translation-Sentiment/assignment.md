# Licencja poetycka

## Instrukcje

Użyj [wierszy Emily Dickinson z PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) aby sprawdzić, jak dobrze wynik analizy sentymentu oddaje ton wiersza. Odpowiedź zawiera tytuł i wersy każdego wiersza. Zapisz powiązany plik JSON jako `dickinson.json` obok swojego notatnika i wczytaj go za pomocą standardowej biblioteki Pythona:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Po tym jednorazowym pobraniu możesz wykonać poniższe ponumerowane kroki w trybie offline. TextBlob, zainstalowany zgodnie z [wymaganiami kursu](../../../../requirements.txt), ocenia wiersze lokalnie, bez pobierania dodatkowych danych.

1. Wybierz trzy wiersze. Zanim je oceniasz, przeczytaj każdy z nich i zapisz, czy jego ton jest według Ciebie pozytywny, negatywny, mieszany czy neutralny. Zacytuj wers, który uzasadnia Twoją interpretację.
2. Połącz wersy każdego wiersza w jeden ciąg znaków i użyj poznanej na lekcji metody `TextBlob(text).sentiment` aby uzyskać ocenę jego polaryzacji i subiektywności. Zapisz obie wartości obok tytułu i swojej interpretacji.
3. Porównaj swoje interpretacje z wynikami. Które słowa mogą wyjaśniać uzyskany wynik? Gdzie znaczenie wiersza zależy od kontekstu, którego wynik nie uwzględnia?

Jeśli masz dostęp do analizy sentymentu Azure, możesz również przesłać te same wiersze i porównać przewidywane etykiety z własnymi interpretacjami oraz oceną polaryzacji z TextBlob. Ten opcjonalny krok wysyła wiersze do usługi zewnętrznej, dlatego przesyłaj wyłącznie te opublikowane wiersze, nigdy tekstu osobistego, prywatnego ani poufnego.

## Rubryka oceniania

| Kryteria | Wzorowo                                                                  | Zadowalająco                                                | Wymaga poprawy        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Przedstawiono notatnik zawierający rzetelną analizę przykładowego wyniku autora | Notatnik jest niekompletny lub nie zawiera analizy | Nie przedstawiono notatnika |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->