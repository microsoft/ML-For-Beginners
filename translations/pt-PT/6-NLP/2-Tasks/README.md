# Tarefas e técnicas comuns de processamento de linguagem natural

Na maioria das *tarefas de processamento de linguagem natural* , o texto a processar tem de ser dividido, analisado e os resultados armazenados ou associados a regras e conjuntos de dados. Estas tarefas permitem ao programador deduzir o _significado_ ou a _intenção_ ou apenas a _frequência_ dos termos e palavras num texto.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/33)

Vamos descobrir técnicas comuns utilizadas no processamento de texto. Combinadas com a aprendizagem automática, estas técnicas ajudam a analisar grandes quantidades de texto de forma eficiente. No entanto, antes de aplicar a aprendizagem automática a estas tarefas, vamos compreender os problemas com que se depara um especialista em PLN.

## Tarefas comuns em PLN

Existem diferentes formas de analisar um texto com que esteja a trabalhar. Há tarefas que pode executar e, através delas, consegue compreender o texto e tirar conclusões. Normalmente, executa estas tarefas por uma determinada ordem.

### Tokenização

Provavelmente, a primeira coisa que a maioria dos algoritmos de PLN tem de fazer é dividir o texto em tokens, ou palavras. Embora pareça simples, ter em conta a pontuação e os delimitadores de palavras e frases de diferentes línguas pode tornar a tarefa complicada. Poderá ter de utilizar vários métodos para determinar as separações.

![tokenização](../../../../translated_images/pt-PT/tokenization.1641a160c66cd2d9.webp)
> Tokenização de uma frase de **Orgulho e Preconceito**. Infografia de [Jen Looper](https://twitter.com/jenlooper)

### Embeddings

[Os embeddings de palavras](https://wikipedia.org/wiki/Word_embedding) são uma forma de converter dados de texto em valores numéricos. Os embeddings são criados de modo a que as palavras com significados semelhantes, ou utilizadas em conjunto, fiquem agrupadas.

![embeddings de palavras](../../../../translated_images/pt-PT/embedding.2cf8953c4b3101d1.webp)
> «Tenho o maior respeito pelos seus nervos; são velhos amigos meus.» — Embeddings de palavras de uma frase de **Orgulho e Preconceito**. Infografia de [Jen Looper](https://twitter.com/jenlooper)

✅ Experimente [esta ferramenta interessante](https://projector.tensorflow.org/) para experimentar embeddings de palavras. Ao clicar numa palavra, são apresentados grupos de palavras semelhantes: «toy» agrupa-se com «disney», «lego», «playstation» e «console».

### Análise sintática e etiquetagem morfossintática

Todas as palavras tokenizadas podem receber uma etiqueta morfossintática — nome, verbo ou adjetivo. A frase `the quick red fox jumped over the lazy brown dog` poderia ser etiquetada como: fox = nome, jumped = verbo.

![análise sintática](../../../../translated_images/pt-PT/parse.d0c5bbe1106eae8f.webp)

> Análise sintática de uma frase de **Orgulho e Preconceito**. Infografia de [Jen Looper](https://twitter.com/jenlooper)

A análise sintática consiste em reconhecer as relações entre palavras numa frase — por exemplo, `the quick red fox jumped` é uma sequência de adjetivo-nome-verbo, distinta da sequência `lazy brown dog` .  

### Frequências de palavras e expressões

Um procedimento útil para analisar um grande conjunto de texto é criar um dicionário de todas as palavras ou expressões relevantes e registar com que frequência aparecem. A expressão `the quick red fox jumped over the lazy brown dog` tem uma frequência de palavra igual a 2 para «the».

Vejamos um exemplo de texto em que contamos a frequência das palavras. O poema «The Winners», de Rudyard Kipling, contém a seguinte estrofe:

```output
What the moral? Who rides may read.
When the night is thick and the tracks are blind
A friend at a pinch is a friend, indeed,
But a fool to wait for the laggard behind.
Down to Gehenna or up to the Throne,
He travels the fastest who travels alone.
```

Como as frequências das expressões podem ou não distinguir maiúsculas de minúsculas, conforme necessário, a expressão `a friend` tem uma frequência igual a 2 e `the` tem uma frequência igual a 6, e `travels` tem frequência igual a 2.

### N-gramas

Um texto pode ser dividido em sequências de palavras com um comprimento definido: uma palavra (unigrama), duas palavras (bigramas), três palavras (trigramas) ou qualquer número de palavras (n-gramas).

Por exemplo, `the quick red fox jumped over the lazy brown dog` com uma pontuação de n-grama igual a 2, produz os seguintes n-gramas:

1. a raposa 
2. raposa vermelha 
3. vermelha rápida
4. rápida saltou 
5. saltou por cima 
6. por cima de 
7. de o cão 
8. cão preguiçoso castanho 
9. castanho cão

Poderá ser mais fácil visualizá-lo como uma janela deslizante sobre a frase. Aqui está o exemplo para n-gramas de 3 palavras; em cada frase, o n-grama aparece a negrito:

1.   <u>**a raposa vermelha**</u> rápida saltou por cima do cão castanho preguiçoso
2.   a **<u>raposa vermelha rápida</u>** saltou por cima do cão castanho preguiçoso
3.   a raposa **<u>vermelha rápida saltou</u>** por cima do cão castanho preguiçoso
4.   a raposa vermelha **<u>rápida saltou por cima</u>** do cão castanho preguiçoso
5.   a raposa vermelha rápida **<u>saltou por cima do</u>** cão castanho preguiçoso
6.   a raposa vermelha rápida saltou **<u>por cima do cão</u>** castanho preguiçoso
7.   a raposa vermelha rápida saltou por cima <u>**do cão castanho**</u> preguiçoso
8.   a raposa vermelha rápida saltou por cima do **<u>cão castanho preguiçoso</u>**

![janela deslizante de n-gramas](../../../../6-NLP/2-Tasks/images/n-grams.gif)

> Valor do n-grama 3: infografia de [Jen Looper](https://twitter.com/jenlooper)

### Extração de sintagmas nominais

Na maioria das frases, existe um nome que é o sujeito ou o objeto da frase. Em inglês, é muitas vezes possível identificá-lo pela presença de «a», «an» ou «the» antes dele. Identificar o sujeito ou objeto de uma frase através da «extração do sintagma nominal» é uma tarefa comum em PLN quando se pretende compreender o significado de uma frase.

✅ Na frase «I cannot fix on the hour, or the spot, or the look or the words, which laid the foundation. It is too long ago. I was in the middle before I knew that I had begun.», consegue identificar os sintagmas nominais?

Na frase `the quick red fox jumped over the lazy brown dog` existem 2 sintagmas nominais: **raposa vermelha rápida** e **cão castanho preguiçoso**.

### Análise de sentimentos

Uma frase ou um texto pode ser analisado para determinar o sentimento, ou seja, o quão *positivo* ou *negativo* é. O sentimento é medido através da *polaridade* e da *objetividade/subjetividade*. A polaridade é medida de -1,0 a 1,0 (de negativo a positivo) e de 0,0 a 1,0 (de mais objetivo a mais subjetivo).

✅ Mais à frente, irá aprender que existem diferentes formas de determinar o sentimento utilizando aprendizagem automática. Uma delas consiste em dispor de uma lista de palavras e expressões classificadas por um especialista humano como positivas ou negativas e aplicar esse modelo ao texto para calcular uma pontuação de polaridade. Consegue perceber em que situações isto funcionaria bem e em quais não funcionaria tão bem?

As ferramentas de PLN aprendem padrões a partir do texto utilizado para as criar, pelo que podem funcionar de forma diferente consoante a língua, o dialeto e o contexto cultural. Uma pontuação de sentimento pode não detetar sarcasmo, expressões idiomáticas, negações ou o contexto da conversa. Considere a pontuação uma pista a explorar, não um juízo sobre uma pessoa.

### Flexão

A flexão permite obter o singular ou o plural de uma palavra.

### Lematização

Um *lema* é a forma de base ou entrada de dicionário de um conjunto de palavras, por exemplo, *flew*, *flies*, *flying* têm como lema o verbo *fly*.

Existem também bases de dados úteis para quem investiga PLN, nomeadamente:

### WordNet

[A WordNet](https://wordnet.princeton.edu/) é uma base de dados de palavras, sinónimos, antónimos e muitos outros detalhes sobre palavras em várias línguas. É extremamente útil para criar traduções, corretores ortográficos ou ferramentas linguísticas de qualquer tipo.

## Bibliotecas de PLN

Felizmente, não tem de criar todas estas técnicas por si, pois existem excelentes bibliotecas Python que as tornam muito mais acessíveis a programadores sem especialização em processamento de linguagem natural ou aprendizagem automática. As próximas lições incluem mais exemplos destas bibliotecas, mas aqui irá aprender alguns exemplos úteis para a tarefa seguinte.

### Exercício — utilizar a `TextBlob` biblioteca

Vamos utilizar uma biblioteca chamada TextBlob, que inclui APIs úteis para realizar este tipo de tarefas. A TextBlob «assenta nos ombros de gigantes: [NLTK](https://nltk.org) e [pattern](https://github.com/clips/pattern), e funciona bem com ambas». A sua API inclui uma quantidade considerável de aprendizagem automática.

> Nota: Está disponível um útil [guia de início rápido](https://textblob.readthedocs.io/en/dev/quickstart.html#quickstart) da TextBlob, recomendado para programadores Python experientes 

Ao tentar identificar *sintagmas nominais,*, a TextBlob oferece várias opções de extratores para os encontrar. 

1. Consulte `ConllExtractor`.

    ```python
    from textblob import TextBlob
    from textblob.np_extractors import ConllExtractor
    # import and create a Conll extractor to use later 
    extractor = ConllExtractor()
    
    # later when you need a noun phrase extractor:
    user_input = input("> ")
    user_input_blob = TextBlob(user_input, np_extractor=extractor)  # note non-default extractor specified
    np = user_input_blob.noun_phrases                                    
    ```

    > O que está a acontecer aqui? [ConllExtractor](https://textblob.readthedocs.io/en/dev/api_reference.html?highlight=Conll#textblob.en.np_extractors.ConllExtractor) é «um extrator de sintagmas nominais que utiliza análise de constituintes treinada com o corpus de treino ConLL-2000». ConLL-2000 refere-se à Conferência de 2000 sobre Aprendizagem Computacional de Linguagem Natural. Todos os anos, a conferência organizava um workshop para abordar um problema complexo de PLN; em 2000, o tema foi a identificação de constituintes nominais. Foi treinado um modelo com o Wall Street Journal, utilizando «as secções 15–18 como dados de treino (211727 tokens) e a secção 20 como dados de teste (47377 tokens)». Pode ler o [artigo da tarefa partilhada](https://aclanthology.org/W00-0726/) e os [resultados](https://ifarm.nl/erikt/research/np-chunking.html).

### Desafio — melhorar o seu bot com PLN

Na lição anterior, criou um bot de perguntas e respostas muito simples. Agora, vai tornar o Marvin um pouco mais empático, analisando o sentimento do seu texto e apresentando uma resposta adequada. Também terá de identificar um `noun_phrase` e fazer perguntas sobre ele.

Passos para criar um bot de conversação melhor:

1. Apresente instruções a explicar ao utilizador como interagir com o bot
2. Inicie o ciclo 
   1. Aceite a entrada do utilizador
   2. Se o utilizador pedir para sair, termine
   3. Processe a entrada do utilizador e determine uma resposta adequada ao sentimento
   4. Se for detetado um sintagma nominal no sentimento, passe-o para o plural e peça mais informações sobre esse tópico
   5. Apresente a resposta
3. volte ao passo 2

Segue-se um excerto de código para determinar o sentimento com a TextBlob. Note que existem apenas quatro *níveis* de respostas ao sentimento (mas pode acrescentar mais, se quiser):

```python
if user_input_blob.polarity <= -0.5:
  response = "Oh dear, that sounds bad. "
elif user_input_blob.polarity <= 0:
  response = "Hmm, that's not great. "
elif user_input_blob.polarity <= 0.5:
  response = "Well, that sounds positive. "
elif user_input_blob.polarity <= 1:
  response = "Wow, that sounds great. "
```

Segue-se um exemplo de saída para o orientar (a entrada do utilizador aparece nas linhas que começam por >):

```output
Hello, I am Marvin, the friendly robot.
You can end this conversation at any time by typing 'bye'
After typing each answer, press 'enter'
How are you today?
> I am ok
Well, that sounds positive. Can you tell me more?
> I went for a walk and saw a lovely cat
Well, that sounds positive. Can you tell me more about lovely cats?
> cats are the best. But I also have a cool dog
Wow, that sounds great. Can you tell me more about cool dogs?
> I have an old hounddog but he is sick
Hmm, that's not great. Can you tell me more about old hounddogs?
> bye
It was nice talking to you, goodbye!
```

Uma possível solução para a tarefa é [esta](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/2-Tasks/solution/bot.py)

✅ Verificação de conhecimentos

1. Acha que as respostas empáticas «enganariam» alguém, levando-o a pensar que o bot realmente o compreendeu?
2. Identificar o sintagma nominal torna o bot mais «convincente»?
3. Porque seria útil extrair um «sintagma nominal» de uma frase?

---

Implemente o bot da verificação de conhecimentos anterior e teste-o com um amigo. Consegue enganá-lo? Consegue tornar o seu bot mais «convincente»?

## 🚀Desafio

Escolha uma tarefa da verificação de conhecimentos anterior e tente implementá-la. Teste o bot com um amigo. Consegue enganá-lo? Consegue tornar o seu bot mais «convincente»?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/34)

## Revisão e estudo autónomo

Nas próximas lições, irá aprender mais sobre análise de sentimentos. Pesquise esta técnica interessante em artigos como os seguintes, publicados no [KDNuggets](https://www.kdnuggets.com/tag/nlp)

## Trabalho 

[Faça um bot responder](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->