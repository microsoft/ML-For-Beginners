# Wprowadzenie do uczenia maszynowego

## [Quiz przed lekcją](https://ff-quizzes.netlify.app/en/ml/quiz/1)

---

[![Uczenie maszynowe dla początkujących — wprowadzenie do uczenia maszynowego](https://img.youtube.com/vi/6mSx_KJxcHI/0.jpg)](https://youtu.be/6mSx_KJxcHI "ML for beginners - Introduction to Machine Learning for Beginners")

> 🎥 Kliknij powyższy obraz, aby obejrzeć krótki film omawiający tę lekcję.

Witamy na kursie klasycznego uczenia maszynowego dla początkujących! Niezależnie od tego, czy dopiero poznajesz ten temat, czy jesteś doświadczonym specjalistą ML i chcesz odświeżyć wiedzę z danej dziedziny, cieszymy się, że do nas dołączasz! Chcemy stworzyć przyjazne miejsce, od którego rozpoczniesz naukę ML, i chętnie ocenimy, odpowiemy na i uwzględnimy Twoje [opinie](https://github.com/microsoft/ML-For-Beginners/discussions).

[![Wprowadzenie do ML](https://img.youtube.com/vi/h0e2HAPTGF4/0.jpg)](https://youtu.be/h0e2HAPTGF4 "Introduction to ML")

> 🎥 Kliknij powyższy obraz, aby obejrzeć film, w którym John Guttag z MIT przedstawia uczenie maszynowe

---
## Pierwsze kroki w uczeniu maszynowym

Zanim rozpoczniesz ten program nauczania, musisz skonfigurować komputer tak, aby można było lokalnie uruchamiać notatniki.

- **Skonfiguruj komputer, korzystając z tych filmów**. Skorzystaj z poniższych linków, aby dowiedzieć się [jak zainstalować Pythona](https://youtu.be/CXZYvNRIAKM) w swoim systemie i [skonfigurować edytor tekstu](https://youtu.be/EU8eayHWoZg) na potrzeby programowania.
- **Naucz się Pythona**. Zalecamy również zdobycie podstawowej wiedzy na temat [Pythona](https://docs.microsoft.com/learn/paths/python-language/?WT.mc_id=academic-77952-leestott), języka programowania przydatnego analitykom danych, którego używamy w tym kursie.
- **Poznaj Node.js i JavaScript**. W tym kursie kilka razy używamy również JavaScriptu do tworzenia aplikacji internetowych, dlatego musisz mieć zainstalowane [node](https://nodejs.org) i [npm](https://www.npmjs.com/) , a także [Visual Studio Code](https://code.visualstudio.com/) do programowania w Pythonie i JavaScripcie.
- **Utwórz konto GitHub**. Skoro jesteś tutaj, na [GitHubie](https://github.com), być może masz już konto. Jeśli nie, utwórz je, a następnie rozwidlij ten program nauczania, aby korzystać z niego samodzielnie. (Możesz też dać nam gwiazdkę 😊)
- **Poznaj Scikit-learn**. Zapoznaj się z [Scikit-learn](https://scikit-learn.org/stable/user_guide.html), zestawem bibliotek ML, do których odwołujemy się w tych lekcjach.

---
## Czym jest uczenie maszynowe?

Termin „uczenie maszynowe” jest dziś jednym z najpopularniejszych i najczęściej używanych określeń. Jeśli masz jakąkolwiek styczność z technologią, niezależnie od dziedziny, w której pracujesz, istnieje duże prawdopodobieństwo, że przynajmniej raz o nim słyszałeś. Mechanizmy uczenia maszynowego pozostają jednak dla większości osób tajemnicą. Początkujący mogą czasem uznać ten temat za przytłaczający. Dlatego ważne jest, aby zrozumieć, czym właściwie jest uczenie maszynowe, i poznawać je krok po kroku, na praktycznych przykładach.

---
## Krzywa popularności

![krzywa popularności ML](../../../../translated_images/pl/hype.07183d711a17aafe.webp)

> Google Trends przedstawia niedawną „krzywą popularności” terminu „uczenie maszynowe”

---
## Tajemniczy wszechświat

Żyjemy we wszechświecie pełnym fascynujących tajemnic. Wielcy naukowcy, tacy jak Stephen Hawking, Albert Einstein i wielu innych, poświęcili życie poszukiwaniu istotnych informacji, które pozwalają odkrywać tajemnice otaczającego nas świata. Tak właśnie przebiega ludzkie uczenie się: dziecko poznaje nowe rzeczy i z roku na rok, dorastając, odkrywa strukturę swojego świata.

---
## Mózg dziecka

Mózg i zmysły dziecka odbierają informacje o otoczeniu i stopniowo poznają ukryte wzorce rządzące życiem. Pomaga to dziecku tworzyć logiczne reguły pozwalające rozpoznawać poznane wzorce. Proces uczenia się ludzkiego mózgu sprawia, że człowiek jest najbardziej złożoną istotą żywą na świecie. Nieustanne uczenie się przez odkrywanie ukrytych wzorców, a następnie wprowadzanie na ich podstawie innowacji, pozwala nam przez całe życie stawać się coraz lepszymi. Ta zdolność uczenia się i rozwoju wiąże się z pojęciem zwanym [plastycznością mózgu](https://www.simplypsychology.org/brain-plasticity.html). Na pierwszy rzut oka można dostrzec pewne inspirujące podobieństwa między procesem uczenia się ludzkiego mózgu a koncepcjami uczenia maszynowego.

---
## Ludzki mózg

Ludzki [mózg](https://www.livescience.com/29365-human-brain.html) odbiera informacje ze świata rzeczywistego, przetwarza je, podejmuje racjonalne decyzje i wykonuje określone działania w zależności od okoliczności. To właśnie nazywamy inteligentnym zachowaniem. Gdy zaprogramujemy w maszynie naśladownictwo inteligentnego procesu zachowania, nazywamy to sztuczną inteligencją (AI).

---
## Kilka terminów

Choć te terminy bywają mylone, uczenie maszynowe (ML) jest ważnym podzbiorem sztucznej inteligencji. **ML zajmuje się wykorzystaniem wyspecjalizowanych algorytmów do odkrywania istotnych informacji i ukrytych wzorców w odbieranych danych, co wspiera racjonalny proces podejmowania decyzji**.

---
## AI, ML, głębokie uczenie

![AI, ML, głębokie uczenie, nauka o danych](../../../../translated_images/pl/ai-ml-ds.537ea441b124ebf6.webp)

> Schemat przedstawiający zależności między AI, ML, głębokim uczeniem i nauką o danych. Infografika autorstwa [Jen Looper](https://twitter.com/jenlooper) inspirowana [tą grafiką](https://softwareengineering.stackexchange.com/questions/366996/distinction-between-ai-ml-neural-networks-deep-learning-and-data-mining)

---
## Omawiane zagadnienia

W tym programie nauczania omówimy tylko podstawowe pojęcia uczenia maszynowego, które powinien znać początkujący. Zajmiemy się tym, co nazywamy „klasycznym uczeniem maszynowym”, przede wszystkim z wykorzystaniem Scikit-learn — doskonałej biblioteki, z której wielu studentów korzysta, aby poznać podstawy. Dobra znajomość podstaw uczenia maszynowego jest niezbędna do zrozumienia szerszych zagadnień sztucznej inteligencji i głębokiego uczenia, dlatego chcemy ją tutaj zapewnić.

---
## W tym kursie poznasz:

- podstawowe pojęcia uczenia maszynowego
- historię ML
- ML i sprawiedliwość
- techniki regresji w ML
- techniki klasyfikacji w ML
- techniki grupowania w ML
- techniki przetwarzania języka naturalnego w ML
- techniki prognozowania szeregów czasowych w ML
- uczenie ze wzmocnieniem
- zastosowania ML w świecie rzeczywistym

---
## Czego nie będziemy omawiać

- głębokiego uczenia
- sieci neuronowych
- AI

Aby nauka była skuteczniejsza, pominiemy złożone zagadnienia sieci neuronowych i „głębokiego uczenia” — tworzenia modeli wielowarstwowych z użyciem sieci neuronowych — oraz AI, które omówimy w innym programie nauczania. Przygotujemy także program nauczania poświęcony nauce o danych, aby skupić się na tym aspekcie tej rozległej dziedziny.

---
## Dlaczego warto uczyć się uczenia maszynowego?

Z perspektywy systemowej uczenie maszynowe definiuje się jako tworzenie zautomatyzowanych systemów, które potrafią uczyć się ukrytych wzorców z danych, aby wspierać podejmowanie inteligentnych decyzji.

Ta motywacja luźno nawiązuje do sposobu, w jaki ludzki mózg uczy się pewnych rzeczy na podstawie danych odbieranych ze świata zewnętrznego.

✅ Zastanów się przez chwilę, dlaczego firma mogłaby chcieć korzystać ze strategii uczenia maszynowego zamiast tworzyć silnik oparty na sztywno zakodowanych regułach.

---
## Dlaczego jakość danych ma znaczenie

Dane wysokiej jakości poprawiają skuteczność modelu. Dane złej jakości lub zaszumione mogą prowadzić do niedokładnych prognoz, nawet przy użyciu zaawansowanych algorytmów uczenia maszynowego.

---
## Zastosowania uczenia maszynowego

Zastosowania uczenia maszynowego można dziś znaleźć niemal wszędzie; są tak powszechne jak dane, które przepływają przez nasze społeczeństwa i są generowane przez smartfony, podłączone urządzenia oraz inne systemy. Biorąc pod uwagę ogromny potencjał najnowocześniejszych algorytmów uczenia maszynowego, badacze analizują ich możliwości rozwiązywania rzeczywistych problemów o wielu wymiarach i z różnych dziedzin, osiągając bardzo pozytywne wyniki.

---
## Przykłady zastosowań ML

**Uczenie maszynowe można wykorzystać na wiele sposobów**:

- Do przewidywania prawdopodobieństwa choroby na podstawie historii choroby pacjenta lub jego dokumentacji medycznej.
- Do wykorzystania danych pogodowych w celu prognozowania zjawisk pogodowych.
- Do rozpoznawania wydźwięku tekstu.
- Do wykrywania fałszywych wiadomości i powstrzymywania rozprzestrzeniania się propagandy.

Finanse, ekonomia, nauki o Ziemi, eksploracja kosmosu, inżynieria biomedyczna, kognitywistyka, a nawet nauki humanistyczne wykorzystują uczenie maszynowe do rozwiązywania trudnych problemów w swoich dziedzinach, które wymagają intensywnego przetwarzania danych.

---
## Podsumowanie

Uczenie maszynowe automatyzuje proces odkrywania wzorców, znajdując istotne informacje w danych pochodzących ze świata rzeczywistego lub wygenerowanych. Okazało się niezwykle przydatne między innymi w biznesie, ochronie zdrowia i finansach.

W niedalekiej przyszłości znajomość podstaw uczenia maszynowego będzie konieczna dla osób z każdej dziedziny ze względu na jego powszechne zastosowanie.

---
# 🚀 Wyzwanie

Naszkicuj na papierze lub w aplikacji internetowej, takiej jak [Excalidraw](https://excalidraw.com/), jak rozumiesz różnice między AI, ML, głębokim uczeniem i nauką o danych. Dodaj przykłady problemów, które każda z tych technik dobrze rozwiązuje.

# [Quiz po lekcji](https://ff-quizzes.netlify.app/en/ml/quiz/2)

---
# Powtórka i samodzielna nauka

Aby dowiedzieć się więcej o pracy z algorytmami ML w chmurze, skorzystaj z tej [ścieżki nauki](https://docs.microsoft.com/learn/paths/create-no-code-predictive-models-azure-machine-learning/?WT.mc_id=academic-77952-leestott).

Skorzystaj ze [ścieżki nauki](https://docs.microsoft.com/learn/modules/introduction-to-machine-learning/?WT.mc_id=academic-77952-leestott) poświęconej podstawom ML.

---
# Zadanie

[Rozpocznij pracę](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->