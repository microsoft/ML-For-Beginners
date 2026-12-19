# Crea un'app web per usare il tuo modello ML

In questa sezione del programma di studi, ti verrà presentato un argomento di ML applicato: come salvare il tuo modello Scikit-learn in un file che possa essere usato per fare previsioni all'interno di un'applicazione web. Dopo aver salvato il modello, imparerai a usarlo in un'app web realizzata con Flask. Per prima cosa creerai un modello usando alcuni dati sugli avvistamenti di UFO! Poi realizzerai un'app web che ti permetterà di inserire un numero di secondi, una latitudine e una longitudine per prevedere quale paese ha segnalato l'avvistamento di un UFO.

![Parcheggio per UFO](../../../translated_images/it/ufo.9e787f5161da9d4d.webp)

Foto di <a href="https://unsplash.com/@mdherren?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Michael Herren</a> su <a href="https://unsplash.com/s/photos/ufo?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>

## Lezioni

1. [Crea un'app web](1-Web-App/README.md)

## Riconoscimenti

«Crea un'app web» è stato scritto con ♥️ da [Jen Looper](https://twitter.com/jenlooper).

♥️ I quiz sono stati scritti da Rohan Raj.

Il set di dati contiene avvistamenti di UFO segnalati al National UFO Reporting Center (NUFORC). È stato pubblicato originariamente su [Kaggle](https://web.archive.org/web/20230715233251/https://www.kaggle.com/NUFORC/ufo-sightings) (copia archiviata), e questo repository lo include come [ufos.csv](../../../3-Web-App/1-Web-App/data/ufos.csv).

L'architettura dell'app web è stata suggerita in parte dal lavoro di [Abhinav Sagar](https://github.com/abhinavsagar).

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Disclaimer**:
Questo documento è stato tradotto utilizzando il servizio di traduzione AI [Co-op Translator](https://github.com/Azure/co-op-translator). Sebbene ci impegniamo per garantire la precisione, si prega di notare che le traduzioni automatizzate possono contenere errori o imprecisioni. Il documento originale nella sua lingua nativa deve essere considerato la fonte autorevole. Per informazioni critiche, si raccomanda una traduzione professionale effettuata da un essere umano. Non siamo responsabili per eventuali malintesi o interpretazioni errate derivanti dall’uso di questa traduzione.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->