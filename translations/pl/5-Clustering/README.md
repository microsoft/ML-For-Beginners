# Modele klasteryzacji w uczeniu maszynowym

Klasteryzacja to zadanie z zakresu uczenia maszynowego, którego celem jest znajdowanie podobnych do siebie obiektów i grupowanie ich w klastry. Tym, co odróżnia klasteryzację od innych podejść w uczeniu maszynowym, jest to, że odbywa się automatycznie. Można wręcz powiedzieć, że jest przeciwieństwem uczenia nadzorowanego.

## Temat regionalny: modele klasteryzacji a gusta muzyczne nigeryjskich odbiorców 🎧

Zróżnicowana publiczność Nigerii ma różnorodne gusta muzyczne. Korzystając z danych pobranych ze Spotify (inspirując się [tym artykułem](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), przyjrzyjmy się muzyce popularnej w Nigerii. Ten zbiór danych zawiera informacje o różnych utworach: ich „taneczności”, „akustyczności”, głośności, „mowie”, popularności i energii. Odkrywanie wzorców w tych danych będzie interesujące!

![Gramofon](../../../translated_images/pl/turntable.f2b86b13c53302dc.webp)

> Zdjęcie autorstwa <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> w serwisie <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
W tej serii lekcji poznasz nowe sposoby analizowania danych z wykorzystaniem technik klasteryzacji. Klasteryzacja jest szczególnie przydatna, gdy w zbiorze danych brakuje etykiet. Jeśli zbiór je zawiera, bardziej użyteczne mogą być techniki klasyfikacji, takie jak te poznane w poprzednich lekcjach. Klasteryzacja świetnie sprawdza się jednak w odkrywaniu wzorców, gdy chcesz grupować nieoznaczone dane.

> Istnieją przydatne narzędzia low-code, które pomogą Ci poznać pracę z modelami klasteryzacji. Wypróbuj [Azure ML do tego zadania](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lekcje

1. [Wprowadzenie do klasteryzacji](1-Visualize/README.md)
2. [Klasteryzacja metodą K-średnich](2-K-Means/README.md)

## Podziękowania

Lekcje te zostały napisane przy dźwiękach 🎶 przez [Jen Looper](https://www.twitter.com/jenlooper) a pomocne recenzje przygotowali [Rishit Dagli](https://twitter.com/rishit_dagli) oraz [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Zbiór danych [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) pochodzi z serwisu Kaggle i został zebrany ze Spotify.

Przydatne przykłady zastosowania metody K-średnich, które pomogły w przygotowaniu tej lekcji, obejmują to [eksplorację zbioru iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), ten [wprowadzający notatnik](https://www.kaggle.com/prashant111/k-means-clustering-with-python), a także hipotetyczny przykład organizacji pozarządowej autorstwa użytkownika Kaggle ankandash, który nie jest już dostępny.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Zastrzeżenie**:
Niniejszy dokument został przetłumaczony za pomocą usługi tłumaczenia AI [Co-op Translator](https://github.com/Azure/co-op-translator). Choć dążymy do dokładności, prosimy pamiętać, że automatyczne tłumaczenia mogą zawierać błędy lub niedokładności. Oryginalny dokument w jego języku źródłowym należy uznawać za autorytatywne źródło. W przypadku informacji krytycznych zalecane jest skorzystanie z profesjonalnego tłumaczenia wykonanego przez człowieka. Nie ponosimy odpowiedzialności za jakiekolwiek nieporozumienia lub błędne interpretacje wynikające z użycia tego tłumaczenia.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->