# Modelli di clustering per il machine learning

Il clustering è un'attività di machine learning che consiste nel cercare oggetti simili tra loro e raggrupparli in gruppi chiamati cluster. Ciò che distingue il clustering dagli altri approcci di machine learning è che tutto avviene automaticamente; si può infatti dire che sia l'opposto dell'apprendimento supervisionato.

## Argomento regionale: modelli di clustering per i gusti musicali del pubblico nigeriano 🎧

Il pubblico della Nigeria è eterogeneo e ha gusti musicali altrettanto diversi. Utilizzando dati estratti da Spotify (ispirato da [questo articolo](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), diamo un'occhiata ad alcuni brani popolari in Nigeria. Questo set di dati include informazioni sui punteggi di 'danceability', 'acousticness', loudness, 'speechiness', popolarità ed energia di vari brani. Sarà interessante scoprire gli schemi presenti in questi dati!

![Un giradischi](../../../translated_images/it/turntable.f2b86b13c53302dc.webp)

> Foto di <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> su <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
In questa serie di lezioni scoprirai nuovi modi di analizzare i dati utilizzando tecniche di clustering. Il clustering è particolarmente utile quando il set di dati non contiene etichette. Se invece le etichette sono presenti, potrebbero essere più utili le tecniche di classificazione, come quelle che hai imparato nelle lezioni precedenti. Ma quando si desidera raggruppare dati senza etichette, il clustering è un ottimo modo per scoprire schemi.

> Esistono strumenti low-code utili che possono aiutarti a imparare a lavorare con i modelli di clustering. Prova [Azure ML per questa attività](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lezioni

1. [Introduzione al clustering](1-Visualize/README.md)
2. [Clustering K-Means](2-K-Means/README.md)

## Crediti

Queste lezioni sono state scritte con 🎶 da [Jen Looper](https://www.twitter.com/jenlooper) con le utili revisioni di [Rishit Dagli](https://twitter.com/rishit_dagli) e [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

Il [set di dati Nigerian Songs](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) è stato reperito su Kaggle ed è stato estratto da Spotify.

Tra gli utili esempi di K-Means che hanno contribuito alla creazione di questa lezione ci sono questa [esplorazione dell'iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), questo [notebook introduttivo](https://www.kaggle.com/prashant111/k-means-clustering-with-python)e un esempio ipotetico di ONG realizzato dall'utente Kaggle ankandash, che non è più disponibile.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->