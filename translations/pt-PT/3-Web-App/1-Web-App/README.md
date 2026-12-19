# Criar uma aplicação Web para utilizar um modelo de ML

Nesta lição, irá treinar um modelo de ML com um conjunto de dados de outro mundo: _avistamentos de OVNIs ao longo do último século_, obtido da base de dados da NUFORC.

Irá aprender:

- Como «serializar» um modelo treinado com pickle
- Como utilizar esse modelo numa aplicação Flask

Continuaremos a utilizar notebooks para limpar os dados e treinar o nosso modelo, mas pode ir um passo mais além e explorar a utilização de um modelo «no mundo real», por assim dizer: numa aplicação Web.

Para isso, tem de criar uma aplicação Web com Flask.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/17)

## Criar uma aplicação

Há várias formas de criar aplicações Web que utilizam modelos de aprendizagem automática. A arquitetura Web pode influenciar a forma como o modelo é treinado. Imagine que trabalha numa empresa onde o grupo de ciência de dados treinou um modelo que querem que utilize numa aplicação.

### Aspetos a considerar

Há muitas perguntas que deve fazer:

- **É uma aplicação Web ou uma aplicação móvel?** Se estiver a criar uma aplicação móvel ou precisar de utilizar o modelo num contexto de IoT, pode utilizar [TensorFlow Lite](https://www.tensorflow.org/lite/) e utilizar o modelo numa aplicação Android ou iOS.
- **Onde ficará o modelo?** Na nuvem ou localmente?
- **Suporte offline.** A aplicação tem de funcionar offline?
- **Que tecnologia foi utilizada para treinar o modelo?** A tecnologia escolhida pode influenciar as ferramentas de que precisa.
    - **Utilizar TensorFlow.** Se estiver a treinar um modelo com TensorFlow, por exemplo, esse ecossistema permite converter um modelo TensorFlow para utilização numa aplicação Web através do [TensorFlow.js](https://www.tensorflow.org/js/).
    - **Utilizar PyTorch.** Se estiver a criar um modelo com uma biblioteca como [PyTorch](https://pytorch.org/), pode exportá-lo no formato [ONNX](https://onnx.ai/) (Open Neural Network Exchange) para utilização em aplicações Web JavaScript que possam usar o [Onnx Runtime](https://www.onnxruntime.ai/). Esta opção será explorada numa futura lição dedicada a um modelo treinado com Scikit-learn.
    - **Utilizar Lobe.ai ou Azure Custom Vision.** Se estiver a utilizar um serviço de ML (Software como Serviço) como [Lobe.ai](https://lobe.ai/) ou [Azure Custom Vision](https://azure.microsoft.com/services/cognitive-services/custom-vision-service/?WT.mc_id=academic-77952-leestott) para treinar um modelo, este tipo de software oferece formas de o exportar para muitas plataformas, incluindo a criação de uma API personalizada que a sua aplicação online pode consultar na nuvem.

Também pode criar uma aplicação Web Flask completa, capaz de treinar o próprio modelo num navegador Web. Isto também pode ser feito com TensorFlow.js num contexto JavaScript.

Para os nossos objetivos, uma vez que temos trabalhado com notebooks baseados em Python, vamos explorar os passos necessários para exportar um modelo treinado a partir de um notebook para um formato legível por uma aplicação Web criada em Python.

## Ferramentas

Para esta tarefa, precisa de duas ferramentas: Flask e Pickle, ambas executadas em Python.

✅ O que é o [Flask](https://palletsprojects.com/p/flask/)? Definido pelos seus criadores como uma «microestrutura», o Flask oferece as funcionalidades básicas das estruturas de desenvolvimento Web, recorrendo a Python e a um motor de modelos para criar páginas Web. Consulte [este módulo Learn](https://docs.microsoft.com/learn/modules/python-flask-build-ai-web-app?WT.mc_id=academic-77952-leestott) para praticar a criação de aplicações com Flask.

✅ O que é o [Pickle](https://docs.python.org/3/library/pickle.html)? Pickle 🥒 é um módulo Python que serializa e desserializa a estrutura de um objeto Python. Quando serializa um modelo com «pickle», transforma a sua estrutura num formato utilizável na Web. Tenha cuidado: o pickle não é intrinsecamente seguro, por isso tenha cuidado se lhe for pedido para «desserializar» um ficheiro. Um ficheiro serializado com pickle tem a extensão `.pkl`.

## Exercício — limpar os dados

Nesta lição, irá utilizar dados de 80 000 avistamentos de OVNIs, recolhidos pela [NUFORC](https://nuforc.org) (The National UFO Reporting Center). Estes dados incluem algumas descrições interessantes de avistamentos de OVNIs, por exemplo:

- **Descrição longa de exemplo.** «Um homem emerge de um feixe de luz que ilumina um campo relvado durante a noite e corre em direção ao parque de estacionamento da Texas Instruments».
- **Descrição curta de exemplo.** «as luzes perseguiram-nos».

A folha de cálculo [ufos.csv](../../../../3-Web-App/1-Web-App/data/ufos.csv) inclui colunas sobre a `city`, `state` e `country` onde ocorreu o avistamento, a `shape` do objeto e a sua `latitude` e `longitude`.

No [notebook](notebook.ipynb) em branco incluído nesta lição:

1. import `pandas`, `matplotlib`, e `numpy` tal como fez nas lições anteriores, e importe a folha de cálculo ufos. Pode consultar um conjunto de dados de exemplo:

    ```python
    import pandas as pd
    import numpy as np
    
    ufos = pd.read_csv('./data/ufos.csv')
    ufos.head()
    ```

1. Converta os dados de ufos num pequeno dataframe com títulos novos. Verifique os valores únicos do campo `Country` .

    ```python
    ufos = pd.DataFrame({'Seconds': ufos['duration (seconds)'], 'Country': ufos['country'],'Latitude': ufos['latitude'],'Longitude': ufos['longitude']})
    
    ufos.Country.unique()
    ```

1. Agora, pode reduzir a quantidade de dados com que temos de trabalhar eliminando todos os valores nulos e importando apenas avistamentos com duração entre 1 e 60 segundos:

    ```python
    ufos = ufos.dropna()
    
    ufos = ufos[(ufos['Seconds'] >= 1) & (ufos['Seconds'] <= 60)]
    
    ufos.info()
    ```

1. Importe a biblioteca `LabelEncoder` do Scikit-learn para converter os valores de texto dos países em números:

    ✅ O LabelEncoder codifica os dados por ordem alfabética

    ```python
    from sklearn.preprocessing import LabelEncoder
    
    ufos['Country'] = LabelEncoder().fit_transform(ufos['Country'])
    
    ufos.head()
    ```

    Os seus dados deverão ter este aspeto:

    ```output
    	Seconds	Country	Latitude	Longitude
    2	20.0	3		53.200000	-2.916667
    3	20.0	4		28.978333	-96.645833
    14	30.0	4		35.823889	-80.253611
    23	60.0	4		45.582778	-122.352222
    24	3.0		3		51.783333	-0.783333
    ```

## Exercício — criar o modelo

Agora, pode preparar-se para treinar um modelo, dividindo os dados em grupos de treino e de teste.

1. Selecione as três características com que pretende treinar o seu vetor X, e o vetor y será o `Country`. Deve poder introduzir `Seconds`, `Latitude` e `Longitude` e obter como resultado um ID de país.

    ```python
    from sklearn.model_selection import train_test_split
    
    Selected_features = ['Seconds','Latitude','Longitude']
    
    X = ufos[Selected_features]
    y = ufos['Country']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    ```

1. Treine o modelo com regressão logística:

    ```python
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    print(classification_report(y_test, predictions))
    print('Predicted labels: ', predictions)
    print('Accuracy: ', accuracy_score(y_test, predictions))
    ```

A precisão não é má **(cerca de 95%)**, o que não é surpreendente, dado que `Country` e `Latitude/Longitude` estão correlacionados.

O modelo que criou não é propriamente revolucionário, pois deverá conseguir inferir um `Country` a partir da sua `Latitude` e `Longitude`, mas é um bom exercício para tentar treinar com dados em bruto que limpou e exportou e, em seguida, utilizar este modelo numa aplicação Web.

## Exercício — serializar o modelo com «pickle»

Agora, está na altura de _serializar com pickle_ o seu modelo! Pode fazê-lo com algumas linhas de código. Depois de o _serializar com pickle_, carregue o modelo serializado e teste-o com uma matriz de dados de exemplo que contenha valores de segundos, latitude e longitude,

```python
import pickle
model_filename = 'ufo-model.pkl'
with open(model_filename, 'wb') as model_file:
    pickle.dump(model, model_file)

with open(model_filename, 'rb') as model_file:
    model = pickle.load(model_file)
print(model.predict([[50,44,-12]]))
```

O modelo devolve **'3'**, que é o código do país para o Reino Unido. Espantoso! 👽! 👽

Carregue apenas um ficheiro pickle que tenha criado ou obtido de uma fonte fidedigna: carregar um ficheiro pickle pode executar código Python. Treine e guarde o modelo no mesmo ambiente Python que utiliza para o Flask, para que as versões das bibliotecas sejam compatíveis.

> **Mantenha isto como uma demonstração local de aprendizagem.** A aplicação define `debug=False`, mas o servidor de desenvolvimento integrado do Flask continua a destinar-se à prática local, não à produção. Não o exponha como serviço público; para implementar a aplicação, siga as [orientações do Flask para produção](https://flask.palletsprojects.com/en/stable/deploying/).

## Exercício — criar uma aplicação Flask

Agora, pode criar uma aplicação Flask para chamar o seu modelo e devolver resultados semelhantes, mas de uma forma mais apelativa visualmente.

1. Comece por criar uma pasta chamada **web-app** ao lado do ficheiro _notebook.ipynb_ onde se encontra o seu ficheiro _ufo-model.pkl_ .

1. Nessa pasta, crie mais três pastas: **static**, com uma pasta **css** no seu interior, e **templates**. Deverá ter agora os seguintes ficheiros e diretórios:

    ```output
    web-app/
      static/
        css/
      templates/
    notebook.ipynb
    ufo-model.pkl
    ```

    ✅ Consulte a pasta da solução para ver a aplicação concluída

    To run the finished solution, start in this lesson's `3-Web-App/1-Web-App` directory. Install the app dependencies with `python -m pip install -r solution/web-app/requirements.txt`, then open `solution/notebook.ipynb` in Jupyter. Run **all cells** with `solution` as the notebook's working directory. This reads `data/ufos.csv` from the lesson directory and writes a freshly trained `solution/ufo-model.pkl`. Do not rely on an older saved model from a different environment.

    After running the notebook, return to the lesson directory and run `python solution/web-app/app.py`. Visit `http://127.0.0.1:5000`. The app looks for the model beside the notebook, relative to `app.py`, so it also works when launched from another directory. If the file is missing, the startup message tells you how to generate it; the app does not train a model automatically.

1. O primeiro ficheiro a criar na pasta _web-app_ é o ficheiro **requirements.txt** . Tal como _package.json_ numa aplicação JavaScript, este ficheiro lista as dependências necessárias à aplicação. Em **requirements.txt** adicione as linhas:

    ```text
    scikit-learn
    pandas
    numpy
    flask
    ```

1. Agora, execute este ficheiro, acedendo à pasta _web-app_:

    ```bash
    cd web-app
    ```

1. No terminal, escreva `pip install`, para instalar as bibliotecas listadas em _requirements.txt_:

    ```bash
    pip install -r requirements.txt
    ```

1. Agora, está pronto para criar mais três ficheiros para concluir a aplicação:

    1. Crie **app.py** na pasta raiz.
    2. Crie **index.html** no diretório _templates_ .
    3. Crie **styles.css** no diretório _static/css_ .

1. Desenvolva o ficheiro _styles.css_ com alguns estilos:

    ```css
    body {
    	width: 100%;
    	height: 100%;
    	font-family: 'Helvetica';
    	background: black;
    	color: #fff;
    	text-align: center;
    	letter-spacing: 1.4px;
    	font-size: 30px;
    }
    
    input {
    	min-width: 150px;
    }
    
    .grid {
    	width: 300px;
    	border: 1px solid #2d2d2d;
    	display: grid;
    	justify-content: center;
    	margin: 20px auto;
    }
    
    .box {
    	color: #fff;
    	background: #2d2d2d;
    	padding: 12px;
    	display: inline-block;
    }
    ```

1. Em seguida, desenvolva o ficheiro _index.html_ :

    ```html
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>🛸 UFO Appearance Prediction! 👽</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='css/styles.css') }}">
      </head>
    
      <body>
        <div class="grid">
    
          <div class="box">
    
            <p>According to the number of seconds, latitude and longitude, which country is likely to have reported seeing a UFO?</p>
    
            <form action="{{ url_for('predict')}}" method="post">
              <input type="number" name="seconds" placeholder="Seconds" required="required" min="1" max="60" step="any" />
              <input type="number" name="latitude" placeholder="Latitude" required="required" min="-90" max="90" step="any" />
              <input type="number" name="longitude" placeholder="Longitude" required="required" min="-180" max="180" step="any" />
              <button type="submit" class="btn">Predict country where the UFO is seen</button>
            </form>
    
            <p>{{ prediction_text }}</p>
    
          </div>
    
        </div>
    
      </body>
    </html>
    ```

    Observe os modelos utilizados neste ficheiro. Repare na sintaxe «mustache» à volta das variáveis fornecidas pela aplicação, como o texto da previsão: `{{}}`. Há também um formulário que envia uma previsão para a rota `/predict` .

    Finally, you're ready to build the python file that drives the consumption of the model and the display of predictions:

1. Em `app.py` adicione:

    ```python
    import math
    import pickle
    from pathlib import Path
    
    import pandas as pd
    from flask import Flask, request, render_template

    app = Flask(__name__)
    
    model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run notebook.ipynb in the directory "
            "above web-app to train and save your own model before starting the app."
        )
    with model_path.open("rb") as model_file:
        model = pickle.load(model_file)
    
    
    @app.route("/")
    def home():
        return render_template("index.html")
    
    
    @app.route("/predict", methods=["POST"])
    def predict():
        fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
        error = (
            "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
            "latitude (-90 to 90), and longitude (-180 to 180)."
        )
        if set(request.form) != set(fields) or any(
            len(request.form.getlist(field)) != 1 for field in fields
        ):
            return render_template("index.html", prediction_text=error), 400

        features = []
        for field, (minimum, maximum) in fields.items():
            try:
                value = float(request.form[field])
            except ValueError:
                return render_template("index.html", prediction_text=error), 400
            if not math.isfinite(value) or not minimum <= value <= maximum:
                return render_template("index.html", prediction_text=error), 400
            features.append(value)

        final_features = pd.DataFrame(
            [features], columns=["Seconds", "Latitude", "Longitude"]
        )
        prediction = model.predict(final_features)
    
        output = prediction[0]
    
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
        return render_template(
            "index.html", prediction_text="Likely country: {}".format(countries[output])
        )
    
    
    if __name__ == "__main__":
        app.run(debug=False)
    ```

    > 💡 Sugestão: mantenha o modo de depuração desativado neste exemplo. O servidor integrado do Flask destina-se à aprendizagem local, não ao alojamento em produção.

Se executar `python app.py` ou `python3 app.py` — o servidor Web é iniciado localmente e pode preencher um breve formulário para obter uma resposta à sua pergunta sobre os locais onde foram avistados OVNIs!

Antes de o fazer, observe as partes de `app.py`:

1. Primeiro, as dependências são carregadas e a aplicação é iniciada.
1. Em seguida, o modelo é importado.
1. Depois, index.html é apresentado na rota inicial.

Na rota `/predict` , acontecem várias coisas quando o formulário é enviado:

1. A aplicação verifica se o formulário contém exatamente um valor para cada campo nomeado. Os segundos têm de estar entre 1 e 60, em conformidade com os dados de treino; a latitude tem de estar entre -90 e 90 graus e a longitude entre -180 e 180 graus. São aceites valores decimais. Se os valores estiverem em falta, forem extra, repetidos, não numéricos, não finitos ou estiverem fora do intervalo, o formulário é devolvido com uma explicação e o estado HTTP `400` (pedido inválido).
1. Os valores válidos são colocados num DataFrame de uma linha, com os mesmos nomes e a mesma ordem de colunas dos dados de treino: `Seconds`, `Latitude`, `Longitude`. A ordem dos campos enviados no formulário não altera o significado das características.
2. Os países que queremos apresentar são novamente convertidos em texto legível a partir do código do país previsto, e esse valor é enviado de volta para index.html para ser apresentado no modelo.

Utilizar um modelo desta forma, com Flask e um modelo serializado com pickle, é relativamente simples. A parte mais difícil é compreender a estrutura dos dados que têm de ser enviados ao modelo para obter uma previsão. Isso depende inteiramente da forma como o modelo foi treinado. Neste caso, são necessários três pontos de dados como entrada para obter uma previsão.

Para verificar o exemplo concluído, execute `python -m unittest discover -s solution/web-app -p test_app.py -v` a partir do diretório desta lição. Os testes executam as células Python do notebook da solução numa cópia temporária, geram o seu próprio modelo e verificam previsões válidas, a ordem dos campos, entradas inválidas, a localização do modelo e a definição de depuração. Não substituem o seu modelo nem o notebook.

Num contexto profissional, é possível perceber como é necessária uma boa comunicação entre quem treina o modelo e quem o utiliza numa aplicação Web ou móvel. No nosso caso, é apenas uma pessoa: você!

---

## 🚀 Desafio

Em vez de trabalhar num notebook e importar o modelo para a aplicação Flask, poderia treinar o modelo diretamente na aplicação Flask! Experimente converter o seu código Python no notebook, talvez depois de os seus dados estarem limpos, para treinar o modelo na aplicação através de uma rota chamada `train`. Quais são as vantagens e desvantagens de seguir este método?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/18)

## Revisão e estudo autónomo

Há muitas formas de criar uma aplicação Web que utilize modelos de ML. Faça uma lista das formas como poderia usar JavaScript ou Python para criar uma aplicação Web que tire partido da aprendizagem automática. Pense na arquitetura: o modelo deve permanecer na aplicação ou estar na nuvem? Se estiver na nuvem, como lhe acederia? Desenhe um modelo arquitetural para uma solução Web de aprendizagem automática aplicada.

## Trabalho

[Experimente um modelo diferente](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->