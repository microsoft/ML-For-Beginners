# Modelos de agrupamiento para aprendizaje automático

El agrupamiento es una tarea de aprendizaje automático cuyo objetivo es encontrar objetos que se parezcan entre sí y agruparlos en conjuntos llamados clústeres. Lo que diferencia el agrupamiento de otros enfoques del aprendizaje automático es que todo ocurre de forma automática; de hecho, es justo decir que es lo opuesto al aprendizaje supervisado.

## Tema regional: modelos de agrupamiento para los gustos musicales de la audiencia nigeriana 🎧

La diversa audiencia de Nigeria tiene gustos musicales diversos. Usando datos extraídos de Spotify (inspirados en [este artículo](https://medium.com/data-science/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421)), veamos algo de la música popular en Nigeria. Este conjunto de datos incluye información sobre las puntuaciones de «bailabilidad», «acousticness», volumen, «speechiness», popularidad y energía de varias canciones. Será interesante descubrir patrones en estos datos!

![Un tocadiscos](../../../translated_images/es/turntable.f2b86b13c53302dc.webp)

> Foto de <a href="https://unsplash.com/@marcelalaskoski?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Marcela Laskoski</a> en <a href="https://unsplash.com/s/photos/nigerian-music?utm_source=unsplash&utm_medium=referral&utm_content=creditCopyText">Unsplash</a>
  
En esta serie de lecciones, descubrirás nuevas formas de analizar datos mediante técnicas de agrupamiento. El agrupamiento es especialmente útil cuando tu conjunto de datos no tiene etiquetas. Si las tiene, las técnicas de clasificación, como las que aprendiste en lecciones anteriores, podrían ser más útiles. Pero cuando buscas agrupar datos sin etiquetas, el agrupamiento es una excelente manera de descubrir patrones.

> Hay herramientas útiles de bajo código que pueden ayudarte a aprender a trabajar con modelos de agrupamiento. Prueba [Azure ML para esta tarea](https://docs.microsoft.com/learn/modules/create-clustering-model-azure-machine-learning-designer/?WT.mc_id=academic-77952-leestott)

## Lecciones

1. [Introducción al agrupamiento](1-Visualize/README.md)
2. [Agrupamiento K-Means](2-K-Means/README.md)

## Créditos

Estas lecciones fueron escritas con 🎶 por [Jen Looper](https://www.twitter.com/jenlooper) con reseñas útiles de [Rishit Dagli](https://twitter.com/rishit_dagli) y [Muhammad Sakib Khan Inan](https://twitter.com/Sakibinan).

El conjunto de datos [Canciones nigerianas](https://www.kaggle.com/datasets/sootersaalu/nigerian-songs-spotify) se obtuvo de Kaggle a partir de datos extraídos de Spotify.

Algunos ejemplos útiles de K-Means que ayudaron a crear esta lección incluyen esta [exploración de iris](https://www.kaggle.com/bburns/iris-exploration-pca-k-means-and-gmm-clustering), este [cuaderno introductorio](https://www.kaggle.com/prashant111/k-means-clustering-with-python)y un ejemplo hipotético de una ONG creado por el usuario de Kaggle ankandash que ya no está disponible.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->