# Modele de grupare pentru învățarea automată

Gruparea este o sarcină de învățare automată care urmărește să găsească obiecte asemănătoare și să le grupeze în grupuri numite clustere. Ceea ce diferențiază gruparea de alte abordări de învățare automată este faptul că procesul se desfășoară automat; de fapt, se poate spune că este opusul învățării supervizate.

## Subiect regional: modele de grupare pentru gusturile muzicale ale publicului nigerian 🎧

Publicul divers din Nigeria are gusturi muzicale variate. Folosind date extrase de pe Spotify (inspirate de [acest articol](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), să analizăm muzica populară din Nigeria. Acest set de date include informații despre scorul „danceability”, „acousticness”, loudness, „speechiness”, popularitatea și energia diverselor melodii. Va fi interesant să descoperim tipare în aceste date!

![Un pick-up](../../../translated_images/ro/turntable.f2b86b13c53302dc.webp)

> Fotografie de <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> pe <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
În această serie de lecții, veți descoperi noi modalități de a analiza datele folosind tehnici de grupare. Gruparea este deosebit de utilă atunci când setului de date îi lipsesc etichetele. Dacă are etichete, tehnicile de clasificare, precum cele învățate în lecțiile anterioare, ar putea fi mai utile. Însă, atunci când doriți să grupați date neetichetate, gruparea este o modalitate excelentă de a descoperi tipare.

> Există instrumente utile cu puțin sau fără cod care vă pot ajuta să învățați cum să lucrați cu modelele de grupare. Încercați [Azure ML pentru această sarcină](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lecții

1. [Introducere în grupare](1-Visualize/README.md)
2. [Gruparea K-Means](2-K-Means/README.md)

## Credite

Aceste lecții au fost scrise cu 🎶 de [Jen Looper](https://www.twitter.com/jenlooper) cu recenzii utile din partea lui [Rishit Dagli](https://twitter.com/rishit_dagli) și [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Setul de date [Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) a fost preluat de pe Kaggle, unde fusese colectat de pe Spotify.

Printre exemplele utile de K-Means care au contribuit la crearea acestei lecții se numără acest [explorare a setului de date iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), acest [notebook introductiv](https://www.kaggle.com/prashant111/k-means-clustering-with-python)și un exemplu ipotetic de ONG realizat de utilizatorul Kaggle ankandash, care nu mai este disponibil.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Declinare a responsabilității**:
Acest document a fost tradus folosind serviciul de traducere AI [Co-op Translator](https://github.com/Azure/co-op-translator). În timp ce ne străduim pentru acuratețe, vă rugăm să rețineți că traducerile automate pot conține erori sau inexactități. Documentul original în limba sa nativă trebuie considerat sursa autorizată. Pentru informații critice, se recomandă traducerea profesională realizată de un om. Nu ne asumăm responsabilitatea pentru eventualele neînțelegeri sau interpretări greșite care decurg din utilizarea acestei traduceri.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->