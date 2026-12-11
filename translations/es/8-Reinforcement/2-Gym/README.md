# Patinaje con CartPole

El problema que resolvimos en la lección anterior podría parecer un problema de juguete, sin aplicación real. No es así, porque muchos problemas del mundo real también comparten este escenario, como jugar al ajedrez o al Go. Son similares porque también tenemos un tablero con reglas establecidas y un **estado discreto**.

## [Cuestionario previo a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/47)

## Introducción

En esta lección aplicaremos los mismos principios de Q-Learning a un problema con **estado continuo**, es decir, un estado representado por uno o varios números reales. Abordaremos el siguiente problema:

> **Problema**: Si Peter quiere escapar del lobo, tiene que poder moverse más rápido. Veremos cómo puede aprender a patinar y, en particular, a mantener el equilibrio usando Q-Learning.

![La gran evasión!](../../../../translated_images/es/escape.18862db9930337e3.webp)

> Peter y sus amigos se ponen creativos para escapar del lobo! Imagen de [Jen Looper](https://twitter.com/jenlooper)

Usaremos una versión simplificada del equilibrio, conocida como el problema del **CartPole** . En el mundo de CartPole, tenemos un deslizador horizontal que puede moverse hacia la izquierda o la derecha, y el objetivo es equilibrar una pértiga vertical sobre el deslizador.

<img alt="a cartpole" src="../../../../translated_images/es/cartpole.b5609cc0494a14f7.webp" width="200"/>

## Requisitos previos

En esta lección usaremos una biblioteca llamada **OpenAI Gym** para simular distintos **entornos**. Puedes ejecutar el código de esta lección localmente (por ejemplo, desde Visual Studio Code), en cuyo caso la simulación se abrirá en una ventana nueva. Si ejecutas el código en línea, quizá tengas que hacer algunos ajustes, como se describe [aquí](https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7).

## OpenAI Gym

En la lección anterior, las reglas del juego y el estado estaban definidos por la `Board` clase que definimos nosotros mismos. Aquí usaremos un **entorno de simulación**, especial que simulará la física detrás del equilibrio de la pértiga. Uno de los entornos de simulación más populares para entrenar algoritmos de aprendizaje por refuerzo se llama [Gym](https://gym.openai.com/), que mantiene [OpenAI](https://openai.com/). Con este Gym podemos crear distintos **entornos** , desde una simulación de CartPole hasta juegos de Atari.

> **Nota**: Puedes ver otros entornos disponibles en OpenAI Gym [aquí](https://gym.openai.com/envs/#classic_control). 

Primero, instalemos Gym e importemos las bibliotecas necesarias (bloque de código 1):

```python
import sys
!{sys.executable} -m pip install gym 

import gym
import matplotlib.pyplot as plt
import numpy as np
import random
```

## Ejercicio: inicializar un entorno de CartPole

Para trabajar con un problema de equilibrio de CartPole, tenemos que inicializar el entorno correspondiente. Cada entorno está asociado a un:

- **Espacio de observación** que define la estructura de la información que recibimos del entorno. En el problema de CartPole, recibimos la posición y la velocidad de la pértiga, además de otros valores.

- **Espacio de acciones** que define las acciones posibles. En nuestro caso, el espacio de acciones es discreto y consta de dos acciones: **izquierda** y **derecha**. (bloque de código 2)

1. Para inicializarlo, escribe el siguiente código:

    ```python
    env = gym.make("CartPole-v1")
    print(env.action_space)
    print(env.observation_space)
    print(env.action_space.sample())
    ```

Para ver cómo funciona el entorno, ejecutemos una simulación breve de 100 pasos. En cada paso, proporcionamos una de las acciones que se realizarán; en esta simulación, simplemente seleccionamos una acción al azar mediante `action_space`. 

1. Ejecuta el código de abajo y observa qué ocurre.

    ✅ Recuerda que es preferible ejecutar este código en una instalación local de Python! (bloque de código 3)

    ```python
    env.reset()
    
    for i in range(100):
       env.render()
       env.step(env.action_space.sample())
    env.close()
    ```

    Deberías ver algo parecido a esta imagen:

    ![non-balancing cartpole](../../../../8-Reinforcement/2-Gym/images/cartpole-nobalance.gif)

1. Durante la simulación, tenemos que obtener observaciones para decidir cómo actuar. De hecho, la función step devuelve las observaciones actuales, una función de recompensa y el indicador done, que señala si tiene sentido continuar la simulación o no: (bloque de código 4)

    ```python
    env.reset()
    
    done = False
    while not done:
       env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       print(f"{obs} -> {rew}")
    env.close()
    ```

    En la salida del notebook deberías ver algo parecido a esto:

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
    - Posición del carrito
    - Velocidad del carrito
    - Ángulo de la pértiga
    - Velocidad de rotación de la pértiga

1. Obtén los valores mínimo y máximo de esos números: (bloque de código 5)

    ```python
    print(env.observation_space.low)
    print(env.observation_space.high)
    ```

    También quizá notes que el valor de recompensa en cada paso de la simulación siempre es 1. Esto se debe a que nuestro objetivo es sobrevivir el mayor tiempo posible; es decir, mantener la pértiga en una posición razonablemente vertical durante el mayor tiempo posible.

    ✅ In fact, the CartPole simulation is considered solved if we manage to get the average reward of 195 over 100 consecutive trials.

## Discretización del estado

En Q-Learning, necesitamos construir una Q-Table que defina qué hacer en cada estado. Para poder hacerlo, el estado debe ser **discreto**, más precisamente, debe contener una cantidad finita de valores discretos. Por eso, de alguna manera tenemos que **discretizar** nuestras observaciones y asignarlas a un conjunto finito de estados.

Hay varias formas de hacerlo:

- **Dividir en intervalos**. Si conocemos el intervalo de un valor, podemos dividirlo en varios **intervalos**, y luego reemplazar el valor por el número del intervalo al que pertenece. Esto se puede hacer usando el método de numpy [`digitize`](https://numpy.org/doc/stable/reference/generated/numpy.digitize.html) . En este caso, conoceremos con precisión el tamaño del estado, ya que dependerá del número de intervalos que elijamos para la discretización.
  
✅ Podemos usar interpolación lineal para llevar los valores a algún intervalo finito (por ejemplo, de -20 a 20), y luego convertir los números a enteros redondeándolos. Esto nos da un poco menos de control sobre el tamaño del estado, sobre todo si desconocemos los rangos exactos de los valores de entrada. Por ejemplo, en nuestro caso 2 de los 4 valores no tienen límites superiores ni/inferiores

En nuestro ejemplo, usaremos el segundo método. Como quizá notes más adelante, a pesar de que no hay límites superiores ni/inferiores definidos, esos valores rara vez quedan fuera de ciertos intervalos finitos, así que los estados con valores extremos serán muy poco frecuentes.

1. Esta es la función que toma la observación de nuestro modelo y genera una tupla de 4 valores enteros: (bloque de código 6)

    ```python
    def discretize(x):
        return tuple((x/np.array([0.25, 0.25, 0.01, 0.1])).astype(np.int))
    ```

1. Exploremos también otro método de discretización que usa intervalos: (bloque de código 7)

    ```python
    def create_bins(i,num):
        return np.arange(num+1)*(i[1]-i[0])/num+i[0]
    
    print("Sample bins for interval (-5,5) with 10 bins\n",create_bins((-5,5),10))
    
    ints = [(-5,5),(-2,2),(-0.5,0.5),(-2,2)] # intervals of values for each parameter
    nbins = [20,20,10,10] # number of bins for each parameter
    bins = [create_bins(ints[i],nbins[i]) for i in range(4)]
    
    def discretize_bins(x):
        return tuple(np.digitize(x[i],bins[i]) for i in range(4))
    ```

1. Ahora ejecutemos una simulación breve y observemos esos valores discretos del entorno. Puedes probar ambos métodos `discretize` y `discretize_bins` ver si hay alguna diferencia.

    ✅ discretize_bins devuelve el número del intervalo, que empieza en 0. Así, para los valores de la variable de entrada cercanos a 0, devuelve el número que corresponde al centro del intervalo (10). En discretize, no nos preocupamos por el rango de los valores de salida y permitimos que sean negativos, por lo que los valores del estado no se desplazan y 0 corresponde a 0. (bloque de código 8)

    ```python
    env.reset()
    
    done = False
    while not done:
       #env.render()
       obs, rew, done, info = env.step(env.action_space.sample())
       #print(discretize_bins(obs))
       print(discretize(obs))
    env.close()
    ```

    ✅ Quita el comentario de la línea que empieza con env.render si quieres ver cómo se ejecuta el entorno. De lo contrario, puedes ejecutarlo en segundo plano, lo cual es más rápido. Usaremos esta ejecución «invisible» durante nuestro proceso de Q-Learning.

## Estructura de la Q-Table

En la lección anterior, el estado era un par sencillo de números del 0 al 8, por lo que resultaba práctico representar la Q-Table mediante un tensor de numpy con una forma de 8x8x2. Si usamos la discretización en intervalos, también se conoce el tamaño del vector de estado, así que podemos usar el mismo método y representar el estado mediante un arreglo de forma 20x20x10x10x2 (donde 2 es la dimensión del espacio de acciones, y las primeras dimensiones corresponden al número de intervalos que elegimos usar para cada uno de los parámetros del espacio de observación).

Sin embargo, a veces no se conocen las dimensiones precisas del espacio de observación. En el caso de la función `discretize` , quizá nunca podamos estar seguros de que nuestro estado se mantenga dentro de ciertos límites, porque algunos de los valores originales no están acotados. Por eso, usaremos un método ligeramente diferente y representaremos la Q-Table mediante un diccionario. 

1. Usa el par *(estado,acción)* como clave del diccionario; el valor corresponderá al valor de la entrada de la Q-Table. (bloque de código 9)

    ```python
    Q = {}
    actions = (0,1)
    
    def qvalues(state):
        return [Q.get((state,a),0) for a in actions]
    ```

    Aquí también definimos una función `qvalues()`, que devuelve una lista de valores de la Q-Table para un estado dado, correspondiente a todas las acciones posibles. Si la entrada no está en la Q-Table, devolveremos 0 como valor predeterminado.

## Empecemos con Q-Learning

¡Ahora estamos listos para enseñarle a Peter a mantener el equilibrio!!

1. Primero, establezcamos algunos hiperparámetros: (bloque de código 10)

    ```python
    # hyperparameters
    alpha = 0.3
    gamma = 0.9
    epsilon = 0.90
    ```

    Aquí, `alpha` es la **tasa de aprendizaje** que define hasta qué punto debemos ajustar los valores actuales de la Q-Table en cada paso. En la lección anterior empezamos con 1 y luego lo redujimos `alpha` a valores más bajos durante el entrenamiento. En este ejemplo lo mantendremos constante por simplicidad, y más adelante puedes experimentar ajustando los valores de `alpha` .

    `gamma` is the **discount factor** that shows to which extent we should prioritize future reward over current reward.

    `epsilon` is the **exploration/exploitation factor** that determines whether we should prefer exploration to exploitation or vice versa. In our algorithm, we will in `epsilon` percent of the cases select the next action according to Q-Table values, and in the remaining number of cases we will execute a random action. This will allow us to explore areas of the search space that we have never seen before. 

    ✅ In terms of balancing - choosing random action (exploration) would act as a random punch in the wrong direction, and the pole would have to learn how to recover the balance from those "mistakes"

### Mejora del algoritmo

También podemos hacer dos mejoras al algoritmo de la lección anterior:

- **Calcular la recompensa acumulada promedio**, a lo largo de varias simulaciones. Imprimiremos el progreso cada 5000 iteraciones y promediaremos la recompensa acumulada durante ese período. Esto significa que, si obtenemos más de 195 puntos, podemos considerar que el problema está resuelto, e incluso con una calidad superior a la requerida.
  
- **Calcular el resultado acumulado promedio máximo**, `Qmax`y guardaremos la Q-Table correspondiente a ese resultado. Al ejecutar el entrenamiento, notarás que a veces el resultado acumulado promedio empieza a disminuir, y queremos conservar los valores de la Q-Table correspondientes al mejor modelo observado durante el entrenamiento.

1. Recopila todas las recompensas acumuladas en cada simulación en el `rewards` vector para graficarlas más adelante. (bloque de código 11)

    ```python
    def probs(v,eps=1e-4):
        v = v-v.min()+eps
        v = v/v.sum()
        return v
    
    Qmax = 0
    cum_rewards = []
    rewards = []
    for epoch in range(100000):
        obs = env.reset()
        done = False
        cum_reward=0
        # == do the simulation ==
        while not done:
            s = discretize(obs)
            if random.random()<epsilon:
                # exploitation - chose the action according to Q-Table probabilities
                v = probs(np.array(qvalues(s)))
                a = random.choices(actions,weights=v)[0]
            else:
                # exploration - randomly chose the action
                a = np.random.randint(env.action_space.n)
    
            obs, rew, done, info = env.step(a)
            cum_reward+=rew
            ns = discretize(obs)
            Q[(s,a)] = (1 - alpha) * Q.get((s,a),0) + alpha * (rew + gamma * max(qvalues(ns)))
        cum_rewards.append(cum_reward)
        rewards.append(cum_reward)
        # == Periodically print results and calculate average reward ==
        if epoch%5000==0:
            print(f"{epoch}: {np.average(cum_rewards)}, alpha={alpha}, epsilon={epsilon}")
            if np.average(cum_rewards) > Qmax:
                Qmax = np.average(cum_rewards)
                Qbest = Q
            cum_rewards=[]
    ```

Esto es lo que quizá notes en esos resultados:

- **Cerca de nuestro objetivo**. Estamos muy cerca de alcanzar el objetivo de obtener 195 recompensas acumuladas en más de 100 ejecuciones consecutivas de la simulación, o quizá ya lo hayamos alcanzado! Aunque obtengamos cifras más bajas, no podemos saberlo con certeza, porque calculamos el promedio sobre 5000 ejecuciones y los criterios formales solo requieren 100.
  
- **La recompensa empieza a disminuir**. A veces la recompensa empieza a disminuir, lo que significa que podemos «deshacer» valores ya aprendidos en la Q-Table y sustituirlos por otros que empeoran la situación.

Esta observación se aprecia mejor si representamos gráficamente el progreso del entrenamiento.

## Representación gráfica del progreso del entrenamiento

Durante el entrenamiento, recopilamos el valor de la recompensa acumulada en cada iteración en el `rewards` vector. Así se ve al representarlo frente al número de iteración:

```python
plt.plot(rewards)
```

![progreso sin procesar](../../../../translated_images/es/train_progress_raw.2adfdf2daea09c59.webp)

Este gráfico no nos permite deducir nada porque, debido a la naturaleza estocástica del proceso de entrenamiento, la duración de las sesiones varía mucho. Para que el gráfico sea más útil, podemos calcular el **promedio móvil** de una serie de experimentos, por ejemplo, 100. Esto se puede hacer fácilmente con `np.convolve`: (bloque de código 12)

```python
def running_average(x,window):
    return np.convolve(x,np.ones(window)/window,mode='valid')

plt.plot(running_average(rewards,100))
```

![progreso del entrenamiento](../../../../translated_images/es/train_progress_runav.c71694a8fa9ab359.webp)

## Variación de los hiperparámetros

Para que el aprendizaje sea más estable, conviene ajustar algunos de nuestros hiperparámetros durante el entrenamiento. En particular:

- **Para la tasa de aprendizaje**, `alpha`, podemos empezar con valores cercanos a 1 y luego ir reduciendo el parámetro. Con el tiempo, obtendremos buenos valores de probabilidad en la Q-Table, por lo que deberíamos ajustarlos ligeramente y no sobrescribirlos por completo con valores nuevos.

- **Aumentar epsilon**. Quizá queramos aumentar el valor de `epsilon` lentamente, para explorar menos y explotar más. Probablemente tenga sentido empezar con un valor más bajo de `epsilon`y acercarnos gradualmente a 1.

> **Tarea 1**: Experimenta con los valores de los hiperparámetros y comprueba si puedes lograr una recompensa acumulada mayor. ¿Superas 195?

> **Tarea 2**: Para resolver formalmente el problema, necesitas obtener una recompensa media de 195 durante 100 ejecuciones consecutivas. Mídela durante el entrenamiento y asegúrate de haber resuelto formalmente el problema!

## Ver el resultado en acción

Sería interesante ver cómo se comporta realmente el modelo entrenado. Ejecutemos la simulación y sigamos la misma estrategia de selección de acciones que durante el entrenamiento, muestreando según la distribución de probabilidad de Q-Table: (bloque de código 13)

```python
obs = env.reset()
done = False
while not done:
   s = discretize(obs)
   env.render()
   v = probs(np.array(qvalues(s)))
   a = random.choices(actions,weights=v)[0]
   obs,_,done,_ = env.step(a)
env.close()
```

Deberías ver algo así:

![un cartpole con carro equilibrándose](../../../../8-Reinforcement/2-Gym/images/cartpole-balance.gif)

---

## 🚀Desafío

> **Tarea 3**: Aquí usamos la copia final de Q-Table, que quizá no sea la mejor. Recuerda que hemos guardado la Q-Table con mejor rendimiento en la `Qbest` variable! Prueba el mismo ejemplo con la Q-Table con mejor rendimiento copiando `Qbest` a `Q` y observa si notas la diferencia.

> **Tarea 4**: Aquí no seleccionábamos la mejor acción en cada paso, sino que muestreábamos según la distribución de probabilidad correspondiente. ¿Tendría más sentido seleccionar siempre la mejor acción, con el valor más alto de Q-Table? Esto se puede hacer usando la función `np.argmax` para averiguar el número de acción correspondiente al valor más alto de Q-Table. Implementa esta estrategia y comprueba si mejora el equilibrio.

## [Cuestionario posterior a la lección](https://ff-quizzes.netlify.app/en/ml/quiz/48)

## Tarea
[Entrena un Mountain Car](assignment.md)

## Conclusión

Ahora hemos aprendido a entrenar agentes para que obtengan buenos resultados con solo proporcionarles una función de recompensa que defina el estado deseado del juego y darles la oportunidad de explorar inteligentemente el espacio de búsqueda. Hemos aplicado con éxito el algoritmo Q-Learning en entornos discretos y continuos, pero con acciones discretas.

También es importante estudiar situaciones en las que el estado de las acciones es continuo y el espacio de observación es mucho más complejo, como la imagen de la pantalla de un juego de Atari. En esos problemas, a menudo necesitamos usar técnicas de aprendizaje automático más potentes, como las redes neuronales, para obtener buenos resultados. Estos temas más avanzados se tratarán en nuestro próximo curso avanzado de IA.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Descargo de responsabilidad**:
Este documento ha sido traducido utilizando el servicio de traducción automática [Co-op Translator](https://github.com/Azure/co-op-translator). Aunque nos esforzamos por la precisión, tenga en cuenta que las traducciones automatizadas pueden contener errores o inexactitudes. El documento original en su idioma nativo debe considerarse la fuente autorizada. Para información crítica, se recomienda una traducción profesional humana. No somos responsables de cualquier malentendido o interpretación errónea que surja del uso de esta traducción.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->