# Introducción al aprendizaje por refuerzo

El aprendizaje por refuerzo, o RL, se considera uno de los paradigmas básicos del aprendizaje automático, junto con el aprendizaje supervisado y el aprendizaje no supervisado. El RL se centra en las decisiones: en tomar las decisiones correctas o, al menos, aprender de ellas.

Imagina que tienes un entorno simulado, como el mercado de valores. ¿Qué ocurre si impones una regulación determinada? ¿Tiene un efecto positivo o negativo? Si ocurre algo negativo, debes tomar este _refuerzo negativo_, aprender de ello y cambiar de rumbo. Si el resultado es positivo, debes aprovechar ese _refuerzo positivo_.

![Pedro y el lobo](../../../translated_images/es/peter.779730f9ba3a8a8d.webp)

> Pedro y sus amigos necesitan escapar del lobo hambriento! Imagen de [Jen Looper](https://twitter.com/jenlooper)

## Tema regional: Pedro y el lobo (Rusia)

[Pedro y el lobo](https://en.wikipedia.org/wiki/Peter_and_the_Wolf) es un cuento musical escrito por el compositor ruso [Serguéi Prokófiev](https://en.wikipedia.org/wiki/Sergei_Prokofiev). Es una historia sobre Pedro, un joven pionero que sale valientemente de su casa hacia un claro del bosque para perseguir al lobo. En esta sección, entrenaremos algoritmos de aprendizaje automático que ayudarán a Pedro a:

- **Explorar** los alrededores y crear un mapa de navegación óptimo
- **Aprender** a usar un monopatín y mantener el equilibrio en él para desplazarse más rápido.

[![Pedro y el lobo](https://img.youtube.com/vi/Fmi5zHg4QSM/0.jpg)](https://www.youtube.com/watch?v=Fmi5zHg4QSM)

> 🎥 Haz clic en la imagen de arriba para escuchar Pedro y el lobo de Prokófiev

## Aprendizaje por refuerzo

En las secciones anteriores, has visto dos ejemplos de problemas de aprendizaje automático:

- **Supervisado**, cuando tenemos conjuntos de datos que sugieren soluciones de ejemplo para el problema que queremos resolver. [La clasificación](../4-Classification/README.md) y [la regresión](../2-Regression/README.md) son tareas de aprendizaje supervisado.
- **No supervisado**, en el que no tenemos datos de entrenamiento etiquetados. El principal ejemplo de aprendizaje no supervisado es [el agrupamiento](../5-Clustering/README.md).

En esta sección, te presentaremos un nuevo tipo de problema de aprendizaje que no requiere datos de entrenamiento etiquetados. Hay varios tipos de problemas de este tipo:

- **[Aprendizaje semisupervisado](https://wikipedia.org/wiki/Semi-supervised_learning)**, cuando tenemos muchos datos sin etiquetar que se pueden usar para preentrenar el modelo.
- **[Aprendizaje por refuerzo](https://wikipedia.org/wiki/Reinforcement_learning)**, en el que un agente aprende a comportarse realizando experimentos en un entorno simulado.

### Ejemplo: videojuego

Supongamos que quieres enseñar a un ordenador a jugar a un juego, como el ajedrez o [Super Mario](https://wikipedia.org/wiki/Super_Mario). Para que el ordenador juegue a un juego, necesitamos que prediga qué movimiento debe realizar en cada estado del juego. Aunque esto pueda parecer un problema de clasificación, no lo es, porque no tenemos un conjunto de datos con estados y acciones correspondientes. Aunque tengamos algunos datos, como partidas de ajedrez existentes o grabaciones de jugadores jugando a Super Mario, es probable que esos datos no abarquen una cantidad suficientemente grande de estados posibles.

En lugar de buscar datos de partidas existentes, **el aprendizaje por refuerzo** (RL) se basa en la idea de *hacer que el ordenador juegue* muchas veces y observar el resultado. Por lo tanto, para aplicar el aprendizaje por refuerzo, necesitamos dos cosas:

- **Un entorno** y **un simulador** que nos permitan jugar muchas veces. Este simulador definiría todas las reglas del juego, así como los estados y las acciones posibles.

- **Una función de recompensa**, que nos indique qué tal lo hicimos en cada movimiento o partida.

La principal diferencia entre otros tipos de aprendizaje automático y el RL es que, normalmente, en el RL no sabemos si ganamos o perdemos hasta que termina la partida. Por lo tanto, no podemos decir si un movimiento determinado es bueno o no por sí solo: solo recibimos una recompensa al final de la partida. Nuestro objetivo es diseñar algoritmos que nos permitan entrenar un modelo en condiciones de incertidumbre. Aprenderemos sobre un algoritmo de RL llamado **Q-learning**.

## Lecciones

1. [Introducción al aprendizaje por refuerzo y Q-Learning](1-QLearning/README.md)
2. [Uso de un entorno de simulación de Gymnasium](2-Gym/README.md)

## Créditos

«Introducción al aprendizaje por refuerzo» fue escrito con ♥️ por [Dmitry Soshnikov](http://soshnikov.com)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->