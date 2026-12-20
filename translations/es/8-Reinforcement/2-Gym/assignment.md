# Entrenar Mountain Car

[Gymnasium](https://gymnasium.farama.org/) se ha diseñado de tal manera que todos los entornos proporcionan la misma API, es decir, los mismos métodos `reset`, `step` y `render`, y las mismas abstracciones de **espacio de acciones** y **espacio de observaciones**. En concreto, `reset()` devuelve `(observation, info)`, `step(action)` devuelve `(observation, reward, terminated, truncated, info)`, y la renderización se configura mediante `render_mode` al llamar a `gym.make(...)`. Por lo tanto, debería ser posible adaptar los mismos algoritmos de aprendizaje por refuerzo a distintos entornos con cambios mínimos en el código.

## Un entorno Mountain Car

[entorno Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/) (`MountainCar-v0`) contiene un coche atrapado en un valle:

<img src="../../../../translated_images/es/mountaincar.43d56e588ce581c2.webp" alt="Mountain Car environment: a car sits in a valley below a flag on the hill." width="300"/>

El objetivo es salir del valle y alcanzar la bandera, realizando en cada paso una de las siguientes acciones:

| Valor | Significado |
|---|---|
| 0 | Acelerar hacia la izquierda |
| 1 | No acelerar |
| 2 | Acelerar hacia la derecha |

Sin embargo, el principal desafío de este problema es que el motor del coche no tiene la potencia suficiente para subir la montaña de una sola vez. Por lo tanto, la única manera de tener éxito es conducir de un lado a otro para ganar impulso.

El espacio de observación consta de solo dos valores:

| N.º | Observación  | Mín. | Máx. |
|-----|--------------|-----|-----|
|  0  | Posición del coche | -1.2| 0.6 |
|  1  | Velocidad del coche | -0.07 | 0.07 |

El sistema de recompensas de Mountain Car es bastante complicado:

 * El agente recibe una recompensa de `-1` en cada paso de tiempo hasta que termina el episodio, lo que lo anima a alcanzar la bandera en el menor número de pasos posible (el umbral de recompensa registrado es `-110`).

El episodio termina cuando el coche alcanza la bandera en la posición `>= 0.5` (`terminated=True`), o cuando se alcanza el límite de tiempo de 200 pasos (`truncated=True`).
## Instrucciones

Adapta nuestro algoritmo de aprendizaje por refuerzo para resolver el problema de Mountain Car. Empieza con el código existente de [notebook.ipynb](notebook.ipynb) , sustituye el entorno, cambia las funciones de discretización del estado e intenta entrenar el algoritmo existente con modificaciones mínimas en el código. Optimiza el resultado ajustando los hiperparámetros.

> **Nota**: Es probable que sea necesario ajustar los hiperparámetros para que el algoritmo converja. 
## Rúbrica

| Criterios | Sobresaliente | Adecuado | Necesita mejorar |
| -------- | --------- | -------- | ----------------- |
|          | El algoritmo Q-Learning se ha adaptado correctamente a partir del ejemplo de CartPole, con modificaciones mínimas en el código, y es capaz de resolver el problema de capturar la bandera en menos de 200 pasos. | Se ha adoptado un nuevo algoritmo Q-Learning de Internet, pero está bien documentado; o se ha adaptado un algoritmo existente, pero no alcanza los resultados deseados | El estudiante no pudo adoptar correctamente ningún algoritmo, pero ha dado pasos sustanciales hacia la solución (implementó la discretización de estados, la estructura de datos Q-Table, etc.) |

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->