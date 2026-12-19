# Un mundo más realista

En nuestra situación, Peter podía desplazarse casi sin cansarse ni tener hambre. En un mundo más realista, tenemos que sentarnos y descansar de vez en cuando, y también alimentarnos. Hagamos que nuestro mundo sea más realista implementando las siguientes reglas:

1. Al desplazarse de un lugar a otro, Peter pierde **energía** y gana algo de **fatiga**.
2. Peter puede recuperar energía comiendo manzanas.
3. Peter puede librarse de la fatiga descansando bajo el árbol o sobre el césped (es decir, desplazándose a una casilla del tablero con un árbol o césped (un campo verde))
4. Peter tiene que encontrar y matar al lobo
5. Para matar al lobo, Peter necesita tener ciertos niveles de energía y fatiga; de lo contrario, perderá la batalla.
## Instrucciones

Usa el archivo original [notebook.ipynb](notebook.ipynb) notebook como punto de partida para tu solución.

Modifica la función de recompensa anterior de acuerdo con las reglas del juego, ejecuta el algoritmo de aprendizaje por refuerzo para aprender la mejor estrategia para ganar el juego y compara los resultados del paseo aleatorio con los de tu algoritmo en cuanto al número de partidas ganadas y perdidas.

> **Nota**: En tu nuevo mundo, el estado es más complejo y, además de la posición de la persona, también incluye los niveles de fatiga y energía. Puedes representar el estado como una tupla (Board,energy,fatigue), o definir una clase para el estado (también puedes derivarla de `Board`), o incluso modificar la clase original `Board` en [rlboard.py](../../../../8-Reinforcement/1-QLearning/rlboard.py).

En tu solución, conserva el código responsable de la estrategia de paseo aleatorio y compara al final los resultados de tu algoritmo con los del paseo aleatorio.

> **Nota**: Puede que tengas que ajustar los hiperparámetros para que funcione, especialmente el número de épocas. Como ganar la partida (luchando contra el lobo) es algo poco frecuente, puedes esperar un tiempo de entrenamiento mucho mayor.
## Rúbrica

| Criterios | Excelente                                                                                                                                                                                             | Adecuado                                                                                                                                                                                | Necesita mejorar                                                                                                                          |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
|          | Se presenta un notebook que define las nuevas reglas del mundo e incluye el algoritmo Q-Learning y algunas explicaciones textuales. Q-Learning mejora significativamente los resultados en comparación con el paseo aleatorio. | Se presenta un notebook y se implementa Q-Learning, que mejora los resultados en comparación con el paseo aleatorio, pero no significativamente; o el notebook está mal documentado y el código no está bien estructurado. | Se hace algún intento de redefinir las reglas del mundo, pero el algoritmo Q-Learning no funciona o la función de recompensa no está completamente definida. |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->