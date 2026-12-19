# Licencia poética

## Instrucciones

Usa [los poemas de Emily Dickinson de PoetryDB](https://poetrydb.org/author/Emily%20Dickinson) para explorar qué tan bien una puntuación de sentimiento capta el tono de un poema. La respuesta contiene el título y los versos de cada poema. Guarda el JSON enlazado como `dickinson.json` junto a tu cuaderno y cárgalo con la biblioteca estándar de Python:

```python
import json

with open("dickinson.json", encoding="utf-8") as file:
    poems = json.load(file)

print(poems[0]["title"])
print("\n".join(poems[0]["lines"]))
```

Después de esta descarga única, puedes completar sin conexión los pasos numerados que aparecen a continuación. TextBlob, instalado con los [requisitos del curso](../../../../requirements.txt), puntúa los poemas localmente sin descargar datos adicionales.

1. Elige tres poemas. Antes de puntuarlos, lee cada uno y anota si consideras que su tono es positivo, negativo, mixto o neutro. Cita un verso que respalde tu interpretación.
2. Une los versos de cada poema en una cadena y usa el método de la lección `TextBlob(text).sentiment` para obtener su polaridad y subjetividad. Anota las dos puntuaciones junto al título y tu interpretación.
3. Compara tus interpretaciones con las puntuaciones. ¿Qué palabras podrían explicar una puntuación? ¿En qué partes depende el significado del poema de un contexto que la puntuación no capta?

Si tienes acceso al análisis de sentimiento de Azure, también puedes enviar los mismos poemas y comparar las etiquetas que predice con tus interpretaciones y la polaridad de TextBlob. Este paso opcional envía los poemas a un servicio externo, así que envía solo estos poemas publicados, nunca textos personales, privados o sensibles.

## Rúbrica

| Criterios | Sobresaliente                                                                  | Adecuado                                                | Necesita mejorar        |
| -------- | -------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------ |
|          | Se presenta un cuaderno con un análisis sólido del resultado de ejemplo de un autor | El cuaderno está incompleto o no realiza ningún análisis | No se presenta ningún cuaderno |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->