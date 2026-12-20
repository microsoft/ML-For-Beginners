# Wprowadzenie do uczenia maszynowego

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Uczenie maszynowe dla początkujących — wprowadzenie do uczenia maszynowego dla początkujących](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknij obraz powyżej, aby obejrzeć krótki film omawiający tę lekcję.

Witamy na kursie klasycznego uczenia maszynowego dla początkujących! Niezależnie od tego, czy dopiero poznajesz ten temat, czy jesteś doświadczonym praktykiem uczenia maszynowego i chcesz odświeżyć wiedzę z wybranego obszaru — cieszymy się, że do nas dołączasz! Chcemy stworzyć przyjazny punkt wyjścia do nauki uczenia maszynowego i chętnie ocenimy, odpowiemy na i uwzględnimy Twoje [opinie](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Wprowadzenie do uczenia maszynowego](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknij obraz powyżej, aby obejrzeć film, w którym John Guttag z MIT przedstawia uczenie maszynowe

---
## Pierwsze kroki w uczeniu maszynowym

Zanim rozpoczniesz ten program nauczania, musisz skonfigurować komputer tak, aby można było lokalnie uruchamiać notatniki.

- **Skonfiguruj komputer, korzystając z tych filmów**. Skorzystaj z poniższych linków, aby dowiedzieć się [jak zainstalować Pythona](https://youtu.be/CXZYvNRIAKM) w swoim systemie oraz [jak skonfigurować edytor tekstu](https://youtu.be/EU8eayHWoZg) do programowania.
- **Naucz się Pythona**. Warto też znać podstawy [Pythona](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), języka programowania przydatnego analitykom danych, którego używamy w tym kursie.
- **Poznaj Node.js i JavaScript**. W tym kursie kilka razy używamy też JavaScriptu do tworzenia aplikacji internetowych, dlatego musisz mieć zainstalowane [node](https://nodejs.org) i [npm](https://www.npmjs.com/) , a także [Visual Studio Code](https://code.visualstudio.com/) do programowania w Pythonie i JavaScript.
- **Utwórz konto GitHub**. Skoro jesteś tutaj, na [GitHubie](https://github.com), być może masz już konto. Jeśli nie, utwórz je, a następnie utwórz forka tego programu nauczania, aby korzystać z niego samodzielnie. (Możesz też dać nam gwiazdkę 😊)
- **Poznaj Scikit-learn**. Zapoznaj się z [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), zestawem bibliotek uczenia maszynowego, do których odwołujemy się w tych lekcjach.

---
## Czym jest uczenie maszynowe?

Termin „uczenie maszynowe” jest obecnie jednym z najpopularniejszych i najczęściej używanych określeń. Jeśli masz jakąkolwiek styczność z technologią, niezależnie od dziedziny, w której pracujesz, istnieje spora szansa, że słyszałeś(-aś) to określenie przynajmniej raz. Mechanizmy uczenia maszynowego pozostają jednak tajemnicą dla większości ludzi. Początkującym temat ten może czasem wydawać się przytłaczający. Dlatego ważne jest, aby zrozumieć, czym właściwie jest uczenie maszynowe, i poznawać je krok po kroku, na praktycznych przykładach.

---
## Krzywa popularności

![krzywa popularności uczenia maszynowego](../../../../translated_images/pl/hype.07183d711a17aafe.webp)

> Google Trends pokazuje niedawną „krzywą popularności” terminu „uczenie maszynowe”

---
## Tajemniczy wszechświat

Żyjemy we wszechświecie pełnym fascynujących tajemnic. Wielcy naukowcy, tacy jak Stephen Hawking, Albert Einstein i wielu innych, poświęcili życie poszukiwaniu wartościowych informacji, które pozwalają odkrywać tajemnice otaczającego nas świata. To część ludzkiej natury: dziecko z każdym rokiem dorastania uczy się nowych rzeczy i odkrywa strukturę swojego świata.

---
## Mózg dziecka

Mózg i zmysły dziecka odbierają informacje o otoczeniu i stopniowo uczą się ukrytych wzorców życia, które pomagają dziecku tworzyć logiczne reguły i rozpoznawać poznane wzorce. Proces uczenia się ludzkiego mózgu sprawia, że człowiek jest najbardziej zaawansowanym żywym organizmem na świecie. Ciągłe uczenie się przez odkrywanie ukrytych wzorców, a następnie wprowadzanie na ich podstawie innowacji, pozwala nam doskonalić się przez całe życie. Ta zdolność uczenia się i rozwoju wiąże się z pojęciem zwanym [plastycznością mózgu](https://www.simplypsychology.org/brain-plasticity.html). Możemy powierzchownie dostrzec pewne inspirujące podobieństwa między procesem uczenia się ludzkiego mózgu a koncepcjami uczenia maszynowego.

---
## Ludzki mózg

Ludzki [mózg](https://www.livescience.com/29365-human-brain.html) odbiera informacje ze świata rzeczywistego, przetwarza je, podejmuje racjonalne decyzje i wykonuje określone działania w zależności od okoliczności. To nazywamy inteligentnym zachowaniem. Gdy zaprogramujemy maszynę tak, by naśladowała ten inteligentny sposób działania, nazywamy to sztuczną inteligencją (AI).

---
## Kilka pojęć

Choć te pojęcia można ze sobą pomylić, uczenie maszynowe (ML) jest ważnym podzbiorem sztucznej inteligencji. **Uczenie maszynowe polega na wykorzystywaniu wyspecjalizowanych algorytmów do wydobywania wartościowych informacji i znajdowania ukrytych wzorców w odbieranych danych, aby wspierać racjonalny proces podejmowania decyzji**.

---
## AI, uczenie maszynowe i głębokie uczenie

![AI, uczenie maszynowe, głębokie uczenie, nauka o danych](../../../../translated_images/pl/ai-ml-ds.537ea441b124ebf6.webp)

> Schemat przedstawiający związki między AI, uczeniem maszynowym, głębokim uczeniem i nauką o danych. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper) inspirowana [tą grafiką](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Omawiane zagadnienia

W tym programie nauczania omówimy tylko podstawowe zagadnienia z zakresu uczenia maszynowego, które powinien znać początkujący. Skupimy się na tym, co nazywamy „klasycznym uczeniem maszynowym”, i będziemy korzystać głównie z Scikit-learn — doskonałej biblioteki, z której wielu studentów uczy się podstaw. Solidna wiedza z zakresu uczenia maszynowego jest niezbędna do zrozumienia szerszych zagadnień sztucznej inteligencji i głębokiego uczenia, dlatego chcemy ją tutaj przekazać.

---
## W tym kursie poznasz:

- podstawowe zagadnienia z zakresu uczenia maszynowego
- historię uczenia maszynowego
- uczenie maszynowe i sprawiedliwość
- techniki regresji w uczeniu maszynowym
- techniki klasyfikacji w uczeniu maszynowym
- techniki grupowania w uczeniu maszynowym
- techniki przetwarzania języka naturalnego w uczeniu maszynowym
- techniki prognozowania szeregów czasowych w uczeniu maszynowym
- uczenie ze wzmocnieniem
- zastosowania uczenia maszynowego w praktyce

---
## Czego nie będziemy omawiać

- głębokiego uczenia
- sieci neuronowych
- AI

Aby ułatwić naukę, pominiemy złożone zagadnienia sieci neuronowych, „głębokiego uczenia” — tworzenia modeli wielowarstwowych z użyciem sieci neuronowych — oraz AI, które omówimy w innym programie nauczania. W przyszłości udostępnimy też program nauczania poświęcony nauce o danych, aby skupić się na tym aspekcie tej szerokiej dziedziny.

---
## Po co uczyć się uczenia maszynowego?

Z perspektywy systemowej uczenie maszynowe definiuje się jako tworzenie zautomatyzowanych systemów, które potrafią uczyć się ukrytych wzorców z danych, aby wspierać podejmowanie inteligentnych decyzji.

Ta motywacja jest luźno inspirowana tym, jak ludzki mózg uczy się pewnych rzeczy na podstawie danych odbieranych ze świata zewnętrznego.

✅ Zastanów się przez chwilę, dlaczego firma mogłaby chcieć wykorzystać strategie uczenia maszynowego zamiast tworzyć silnik oparty na zakodowanych na sztywno regułach.

---
## Dlaczego jakość danych ma znaczenie

Dane wysokiej jakości poprawiają skuteczność modelu. Słabej jakości lub zaszumione dane mogą prowadzić do niedokładnych prognoz, nawet przy użyciu zaawansowanych algorytmów uczenia maszynowego.

---
## Zastosowania uczenia maszynowego

Zastosowania uczenia maszynowego są dziś niemal wszędzie i są równie powszechne jak dane przepływające przez nasze społeczeństwa, generowane przez smartfony, połączone urządzenia i inne systemy. Biorąc pod uwagę ogromny potencjał najnowocześniejszych algorytmów uczenia maszynowego, naukowcy badają ich możliwości rozwiązywania wielowymiarowych i interdyscyplinarnych problemów życia codziennego, osiągając bardzo pozytywne rezultaty.

---
## Przykłady zastosowań uczenia maszynowego

**Uczenie maszynowe można wykorzystać na wiele sposobów**:

- Do przewidywania prawdopodobieństwa choroby na podstawie historii choroby lub wyników badań pacjenta.
- Do wykorzystania danych pogodowych w celu przewidywania zjawisk atmosferycznych.
- Do rozpoznawania nastroju wypowiedzi w tekście.
- Do wykrywania fałszywych wiadomości, aby powstrzymać szerzenie propagandy.

Finanse, ekonomia, nauki o Ziemi, eksploracja kosmosu, inżynieria biomedyczna, kognitywistyka, a nawet nauki humanistyczne zaadaptowały uczenie maszynowe, aby rozwiązywać trudne, wymagające intensywnego przetwarzania danych problemy w swoich dziedzinach.

---
## Podsumowanie

Uczenie maszynowe automatyzuje proces odkrywania wzorców, pozwalając wydobywać wartościowe informacje z danych rzeczywistych lub wygenerowanych. Dowiodło swojej dużej przydatności między innymi w biznesie, ochronie zdrowia i finansach.

W najbliższej przyszłości znajomość podstaw uczenia maszynowego będzie niezbędna dla osób z każdej dziedziny ze względu na jego powszechne zastosowanie.

---
# 🚀 Wyzwanie

Narysuj na papierze lub w aplikacji internetowej, takiej jak [Excalidraw](https://excalidraw.com/), jak rozumiesz różnice między AI, uczeniem maszynowym, głębokim uczeniem i nauką o danych. Dodaj przykłady problemów, które dobrze nadają się do rozwiązania każdą z tych metod.

# [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Powtórka i samodzielna nauka

Aby dowiedzieć się więcej o pracy z algorytmami uczenia maszynowego w chmurze, skorzystaj z tej [ścieżki nauki](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Wybierz [ścieżkę nauki](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) poświęconą podstawom uczenia maszynowego.

---
# Zadanie

[Przygotuj środowisko do pracy](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->