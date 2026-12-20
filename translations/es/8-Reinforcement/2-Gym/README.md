# Patinaje con CartPole

El problema que hemos estado resolviendo en la lección anterior podría parecer un problema de juguete, no realmente aplicable a situaciones de la vida real. No es así, porque muchos problemas del mundo real también comparten este escenario, como jugar al ajedrez o al Go. Son similares porque también tenemos un tablero con reglas establecidas y un **estado discreto**.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introducción

En esta lección aplicaremos los mismos principios de Q-Learning a un problema con **estado continuo**, es decir, un estado definido por uno o más números reales. Abordaremos el siguiente problema:

> **Problema**: Si Peter quiere escapar del lobo, debe poder moverse más rápido. Veremos cómo Peter puede aprender a patinar y, en particular, a mantener el equilibrio usando Q-Learning.

![La gran escapada!](../../../../translated_images/es/escape.18862db9930337e3.webp)

> Peter y sus amigos ponen a trabajar su creatividad para escapar del lobo! Imagen de [Jen Looper](https://twitter.com/jenlooper)

Usaremos una versión simplificada del equilibrio, conocida como el problema de **CartPole** . En el mundo de CartPole, tenemos un deslizador horizontal que puede moverse a la izquierda o a la derecha, y el objetivo es equilibrar un poste vertical encima del deslizador.

<img alt="a cartpole" src="../../../../translated_images/es/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Requisitos previos

En esta lección usaremos **Gymnasium** (el sucesor mantenido de la antigua OpenAI Gym) para simular diferentes **entornos**. Puedes ejecutar el código de esta lección localmente (por ejemplo, desde Visual Studio Code o Jupyter Notebook), en cuyo caso crear un entorno con `render_mode="human"` abre la simulación en una ventana nueva. Si se ejecuta en un entorno sin interfaz gráfica o en la nube, omite `render_mode` durante el entrenamiento o usa `render_mode="rgb_array"` para capturar fotogramas como imágenes.

## Gymnasium

En la lección anterior, las reglas del juego y el estado se definían mediante la `Board` clase que definimos nosotros mismos. Aquí usaremos un **entorno de simulación**, especial que simulará la física detrás del equilibrio del poste. Una de las bibliotecas de simulación más populares para entrenar algoritmos de aprendizaje por refuerzo es [Gymnasium](https://gymnasium.farama.org/), que mantiene la [Farama Foundation](https://farama.org/). Con Gymnasium podemos crear distintos **entornos**, que van desde problemas de control clásicos como CartPole hasta juegos de Atari.

> **Nota**: Puedes explorar otros entornos de control clásicos en la [documentación de Gymnasium](https://gymnasium.farama.org/environments/classic_control/).

Primero, instalemos Gymnasium (incluido el `classic-control` complemento para representar CartPole) e importemos las bibliotecas necesarias (bloque de código 1):

```python
import sys
!{sys.executable} -m pip install -q "gymnasium[classic-control]"

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Ejercicio: inicializar un entorno de CartPole

Para trabajar con un problema de equilibrio de CartPole, debemos inicializar el entorno correspondiente. Cada entorno está asociado a un:

- **Espacio de observación** que define la estructura de la información que recibimos del entorno. En el problema de CartPole, recibimos la posición del poste, su velocidad y algunos otros valores.

- **Espacio de acciones** que define las acciones posibles. En nuestro caso, el espacio de acciones es discreto y consta de dos acciones: **izquierda** y **derecha**. (bloque de código 2)

1. Para inicializar el entorno con una ventana de visualización local, pasa `render_mode="human"` a `gym.make`:

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Para ver cómo funciona el entorno, ejecutemos una breve simulación de 100 pasos. En cada paso, proporcionamos una de las acciones que se deben realizar; en esta simulación, simplemente seleccionamos una acción al azar de `action_space`. 

1. Ejecuta el código de abajo y observa qué ocurre. Como el entorno se creó con `render_mode="human"`, Gymnasium representa cada paso automáticamente; no es necesario llamar a `env.render()` manualmente. Restablece el entorno cada vez que termine un episodio (`terminated or truncated`).

    ✅ Recuerda que es preferible ejecutar este código en una instalación local de Python! (bloque de código 3)

    ```python
    obs, info = env.reset()

    for _ in range(100):
        action = env.action_space.sample()
        obs, rew, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```

    Deberías ver algo parecido a esta imagen:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante la simulación, debemos obtener observaciones para decidir cómo actuar. En Gymnasium, `reset()` devuelve `(observation, info)`y `step()` devuelve cinco valores: las observaciones actuales, una recompensa, un `terminated` indicador (de que el poste se cayó o el carro salió de los límites), un `truncated` indicador (de que el episodio alcanzó el límite máximo de pasos)y un `info` diccionario. Un episodio termina cuando se cumple una de estas condiciones: `terminated` o `truncated` es `True`: (bloque de código 4)

    ```python
    env = gym.make("CartPole-v1", render_mode="human")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"{obs} -> {rew}")

    env.close()
    ```

    En la salida del cuaderno deberías ver algo parecido a esto:

    ```text
    [ 0.03403272 -0.24301182  0.02669811  0.2895829 ] -> 1.0
    [ 0.02917248 -0.04828055  0.03248977  0.00543839] -> 1.0
    [ 0.02820687  0.14636075  0.03259854 -0.27681916] -> 1.0
    [ 0.03113408  0.34100283  0.02706215 -0.55904489] -> 1.0
    [ 0.03795414  0.53573468  0.01588125 -0.84308041] -> 1.0
    ...
    [ 0.17299878  0.15868546 -0.20754175 -0.55975453] -> 1.0
    [ 0.17617249  0.35602306 -0.21873684 -0.90998894] -> 1.0
    ```

    El vector de observación que se devuelve en cada paso de la simulación contiene los siguientes valores:
    - Posición del carro
    - Velocidad del carro
    - Ángulo del poste
    - Velocidad de rotación del poste

1. Obtén los valores mínimo y máximo de esos números: (bloque de código 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    También puedes observar que el valor de la recompensa en cada paso de la simulación siempre es 1. Esto se debe a que nuestro objetivo es sobrevivir el mayor tiempo posible; es decir, mantener el poste en una posición razonablemente vertical durante el mayor tiempo posible.

    ✅ In Gymnasium's `CartPole-v1`, episodes run up to 500 steps (`truncated=True` at step 500), and the registered reward threshold is **475** (`gym.spec("CartPole-v1").reward_threshold`), typically evaluated as the average reward over 100 consecutive episodes.

## Discretización del estado

En Q-Learning, necesitamos crear una tabla Q que defina qué hacer en cada estado. Para poder hacerlo, el estado debe ser **discreto**, más precisamente, debe contener un número finito de valores discretos. Por lo tanto, necesitamos de alguna manera **discretizar** nuestras observaciones y asignarlas a un conjunto finito de estados.

Hay varias maneras de hacerlo:

- **Dividir en intervalos**. Si conocemos el intervalo de un valor determinado, podemos dividirlo en varios **intervalos**, y luego reemplazar el valor por el número del intervalo al que pertenece. Esto puede hacerse usando el método de numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . En este caso, conoceremos con precisión el tamaño del estado, ya que dependerá del número de intervalos que seleccionemos para la discretización.
  
✅ Podemos usar interpolación lineal para llevar los valores a un intervalo finito (por ejemplo, de -20 a 20), y después convertir los números en enteros mediante el redondeo. Esto nos da algo menos de control sobre el tamaño del estado, especialmente si no conocemos los rangos exactos de los valores de entrada. Por ejemplo, en nuestro caso, 2 de los 4 valores no tienen límites superiores/ni inferiores, lo que podría dar lugar a un número infinito de estados.

En nuestro ejemplo, usaremos el segundo enfoque. Como verás más adelante, a pesar de no tener límites superiores/ni inferiores definidos, esos valores rara vez quedan fuera de ciertos intervalos finitos, por lo que los estados con valores extremos serán muy poco frecuentes.

1. Aquí está la función que tomará la observación de nuestro modelo y producirá una tupla de 4 valores enteros: (bloque de código 6)

    ```python
    def discretize(x):
        return tuple((x / np.array([0.25, 0.25, 0.01, 0.1])).astype(int).tolist())
    ```

1. Exploremos también otro método de discretización usando intervalos: (bloque de código 7)

    ```python
    def create_bins(i, num):
        return np.arange(num + 1) * (i[1] - i[0]) / num + i[0]

    print("Sample bins for interval (-5,5) with 10 bins\n", create_bins((-5, 5), 10))

    ints = [(-5, 5), (-2, 2), (-0.5, 0.5), (-2, 2)]  # intervals of values for each parameter
    nbins = [20, 20, 10, 10]  # number of bins for each parameter
    bins = [create_bins(ints[i], nbins[i]) for i in range(4)]

    def discretize_bins(x):
        return tuple(int(np.digitize(x[i], bins[i])) for i in range(4))
    ```

1. Ahora ejecutemos una breve simulación y observemos esos valores discretos del entorno. Puedes probar tanto `discretize` como `discretize_bins` y comprobar si hay alguna diferencia.

    ✅ discretize_bins devuelve el número del intervalo, que empieza en 0. Por lo tanto, para los valores de la variable de entrada cercanos a 0, devuelve el número situado en el centro del intervalo (10). En discretize, no nos preocupamos por el rango de los valores de salida y permitimos que fueran negativos; por lo tanto, los valores de estado no se desplazan y 0 corresponde a 0. (bloque de código 8)

    ```python
    env = gym.make("CartPole-v1")
    obs, info = env.reset()

    terminated = False
    truncated = False
    while not (terminated or truncated):
        obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
        # print(discretize_bins(obs))
        print(discretize(obs))

    env.close()
    ```

    ✅ Como omitimos `render_mode`, esta simulación se ejecuta en segundo plano sin interfaz gráfica ni ventana, lo cual es mucho más rápido. Pasa `render_mode="human"` a `gym.make` si quieres observar su ejecución. Usaremos este modo sin interfaz gráfica durante el bucle de entrenamiento de Q-Learning.

## Estructura de la tabla Q

En nuestra lección anterior, el estado era un par sencillo de números de 0 a 8, por lo que resultaba práctico representar la tabla Q con un tensor de numpy de forma 8x8x2. Si usamos la discretización en intervalos, también conoceremos el tamaño del vector de estado, así que podemos usar el mismo enfoque y representar el estado con un arreglo de forma 20x20x10x10x2 (Aquí, 2 es la dimensión del espacio de acciones, y las primeras dimensiones corresponden al número de intervalos que hemos seleccionado para cada uno de los parámetros del espacio de observación).

Sin embargo, a veces no se conocen las dimensiones precisas del espacio de observación. En el caso de la función `discretize` , quizá nunca podamos estar seguros de que nuestro estado se mantenga dentro de ciertos límites, porque algunos de los valores originales no están acotados. Por lo tanto, usaremos un enfoque ligeramente distinto y representaremos la tabla Q con un diccionario. 

1. Usa el par *(estado, acción)* como clave del diccionario, y el valor corresponderá al valor de la entrada en la tabla Q. (bloque de código 9)

    ```python
    Q = {}
    actions = (0, 1)

    def qvalues(state):
        return [Q.get((state, a), 0) for a in actions]
    ```

    Aquí también definimos una función `qvalues()`, que devuelve una lista de los valores de la tabla Q para un estado determinado, correspondientes a todas las acciones posibles. Si la entrada no está en la tabla Q, devolveremos 0 como valor predeterminado.

## Empecemos con Q-Learning

Ahora estamos listos para enseñar a Peter a mantener el equilibrio!

1. Primero, definamos algunos hiperparámetros: (bloque de código 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aquí, `alpha` es la **tasa de aprendizaje** que define hasta qué punto debemos ajustar los valores actuales de la tabla Q en cada paso. En la lección anterior empezamos con 1 y luego redujimos `alpha` a valores menores durante el entrenamiento. En este ejemplo lo mantendremos constante por simplicidad, y más adelante puedes experimentar ajustando los valores de `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Mejorar el algoritmo

También podemos hacer dos mejoras al algoritmo de la lección anterior:

- **Calcular la recompensa acumulada promedio**, a lo largo de varias simulaciones. Imprimiremos el progreso cada 5000 episodios y calcularemos la recompensa acumulada promedio en cada intervalo de 5000 episodios. En Gymnasium `CartPole-v1`, los episodios pueden llegar hasta los 500 pasos, y el umbral de recompensa registrado es **475**.
  
- **Calcular el resultado acumulado promedio máximo**, `Qmax`y almacenar una copia de la tabla Q correspondiente a ese resultado (`Qbest`). Al ejecutar el entrenamiento, notarás que a veces el resultado acumulado promedio empieza a disminuir, y queremos conservar los valores de la tabla Q que correspondan al mejor modelo observado durante el entrenamiento.

1. Recopila todas las recompensas acumuladas de cada simulación en el `rewards` vector para graficarlas más adelante. (bloque de código 11)

    ```python
    def probs(v, eps=1e-4):
        v = v - v.min() + eps
        v = v / v.sum()
        return v

    env = gym.make("CartPole-v1")
    Qmax = 0
    Qbest = {}
    cum_rewards = []
    rewards = []

    for epoch in range(100000):
        obs, info = env.reset()
        terminated = False
        truncated = False
        cum_reward = 0

        # == do the simulation ==
        while not (terminated or truncated):
            s = discretize(obs)
            if random.random() < epsilon:
                # exploitation - choose an action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions, weights=v)[0]
            else:
                # exploration - choose a random action
                a = random.choice(actions)

            obs, rew, terminated, truncated, info = env.step(a)
            cum_reward += rew
            ns = discretize(obs)
            future_q = 0 if terminated else max(qvalues(ns))
            Q[(s, a)] = (1 - alpha) * Q.get((s, a), 0) + alpha * (rew + gamma * future_q)

        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)

        # == Periodically print results and calculate average reward ==
        if (epoch + 1) % 5000 == 0:
            avg_reward = np.mean(cum_rewards)
            print(f"{epoch + 1}: {avg_reward:.2f}, alpha={alpha}, epsilon={epsilon}")
            if avg_reward > Qmax:
                Qmax = avg_reward
                Qbest = Q.copy()
            cum_rewards = []

    env.close()
    ```

Esto es lo que podrías observar en esos resultados:

- **Comparación de los promedios de entrenamiento con el umbral**. Durante el entrenamiento seguimos explorando al azar (`1 - epsilon` del tiempo) y calculamos el promedio de 5000 episodios, por lo que los promedios de entrenamiento pueden ser inferiores a los obtenidos al evaluar la política aprendida de forma codiciosa. Para comprobar si la política alcanza el umbral de recompensa de `CartPole-v1`de Gymnasium, que es **475** (de un máximo de 500 pasos), evalúa `Qbest` durante 100 episodios independientes sin exploración.
  
- **La recompensa empieza a disminuir**. A veces la recompensa empieza a disminuir, lo que significa que podemos «destruir» valores ya aprendidos en la tabla Q y reemplazarlos por otros que empeoran la situación.

Esta observación se aprecia con mayor claridad al graficar el progreso del entrenamiento.

## Graficar el progreso del entrenamiento

Durante el entrenamiento, recopilamos el valor de la recompensa acumulada en cada iteración en el `rewards` vector. Así se ve al graficarlo frente al número de iteración:

```python
plt.plot(rewards)
plt.xlabel("Episode")
plt.ylabel("Cumulative Reward")
plt.title("Training Progress (Raw)")
plt.show()
```

![progreso sin procesar](../../../../translated_images/es/train_progress_raw.2adfdf2daea09c59.webp)

A partir de este gráfico, no es posible deducir nada, porque, debido a la naturaleza estocástica del proceso de entrenamiento, la duración de las sesiones de entrenamiento varía mucho. Para interpretar mejor este gráfico, podemos calcular el **promedio móvil** a lo largo de una serie de experimentos, digamos 100. Esto se puede hacer cómodamente usando `np.convolve`: (bloque de código 12)

```python
def running_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")

plt.plot(running_average(rewards, 100))
plt.xlabel("Episode")
plt.ylabel("Average Reward (100-episode window)")
plt.title("Training Progress (Running Average)")
plt.show()
```

![progreso del entrenamiento](../../../../translated_images/es/train_progress_runav.c71694a8fa9ab359.webp)

## Variación de los hiperparámetros

Para que el aprendizaje sea más estable, tiene sentido ajustar algunos de nuestros hiperparámetros durante el entrenamiento. En particular:

- **Para la tasa de aprendizaje**, `alpha`, podemos empezar con valores cercanos a 1 y luego seguir reduciendo el parámetro. Con el tiempo, obtendremos buenos valores de probabilidad en la Q-Table y, por tanto, deberíamos ajustarlos ligeramente, en lugar de sobrescribirlos por completo con valores nuevos.

- **Aumentar epsilon**. Quizá queramos aumentar `epsilon` lentamente, para explorar menos y aprovechar más. Probablemente tenga sentido empezar con un valor más bajo de `epsilon`, y acercarlo a 1.

> **Tarea 1**: Juega con los valores de los hiperparámetros y comprueba si puedes lograr una recompensa acumulada mayor. ¿Hasta dónde puedes acercarte al `CartPole-v1` umbral de recompensa de 475 (máximo: 500)?

> **Tarea 2**: Evalúa tu política entrenada (`Qbest`) en 100 episodios independientes (con la exploración desactivada) y comprueba si la recompensa media alcanza el `CartPole-v1` umbral de 475!

## Ver el resultado en acción

Sería interesante ver cómo se comporta realmente el modelo entrenado. Ejecutemos la simulación y sigamos la misma estrategia de selección de acciones que durante el entrenamiento, muestreando según la distribución de probabilidad de la Q-Table: (bloque de código 13)

```python
env = gym.make("CartPole-v1", render_mode="human")
obs, info = env.reset()
terminated = False
truncated = False

while not (terminated or truncated):
    s = discretize(obs)
    v = probs(np.array(qvalues(s)))
    a = random.choices(actions, weights=v)[0]
    obs, _, terminated, truncated, info = env.step(a)

env.close()
```

Deberías ver algo parecido a esto:

![un cartpole equilibrándose](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Desafío

> **Tarea 3**: Aquí usamos la copia final de la Q-Table, que quizá no sea la mejor. Recuerda que hemos guardado la Q-Table de mejor rendimiento en la `Qbest` variable! Prueba el mismo ejemplo con la Q-Table de mejor rendimiento copiando `Qbest` a `Q` y comprueba si notas la diferencia.

> **Tarea 4**: Aquí no seleccionábamos la mejor acción en cada paso, sino que muestreábamos según la distribución de probabilidad correspondiente. ¿Tendría más sentido seleccionar siempre la mejor acción, con el valor más alto de la Q-Table? Esto se puede hacer usando la `np.argmax` función para averiguar el número de acción correspondiente al valor más alto de la Q-Table. Implementa esta estrategia y comprueba si mejora el equilibrio.

## [Cuestionario posterior a la clase](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tarea
[Entrena un Mountain Car](assignment.md)

## Conclusión

Ahora hemos aprendido a entrenar agentes para que obtengan buenos resultados simplemente proporcionándoles una función de recompensa que defina el estado deseado del juego y dándoles la oportunidad de explorar inteligentemente el espacio de búsqueda. Hemos aplicado con éxito el algoritmo Q-Learning en entornos discretos y continuos, pero con acciones discretas.

También es importante estudiar situaciones en las que el espacio de acciones es continuo y el espacio de observación es mucho más complejo, como la imagen de la pantalla de un juego de Atari. En esos problemas, a menudo necesitamos usar técnicas de aprendizaje automático más potentes, como las redes neuronales, para obtener buenos resultados. Estos temas más avanzados son el objeto de nuestro próximo curso avanzado de IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->