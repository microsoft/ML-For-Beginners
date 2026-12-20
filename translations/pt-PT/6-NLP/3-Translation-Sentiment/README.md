# Tradução e análise de sentimentos com ML

Nas lições anteriores, aprendeu a criar um bot básico utilizando `TextBlob`, uma biblioteca que incorpora ML nos bastidores para realizar tarefas básicas de PLN, como a extração de sintagmas nominais. Outro desafio importante da linguística computacional é a _tradução_ de uma frase de uma língua falada ou escrita para outra.

## [Questionário pré-aula](https://ff-quizzes.netlify.app/en/ml/quiz/35)

A tradução é um problema muito difícil, agravado pelo facto de existirem milhares de línguas, cada uma com regras gramaticais muito diferentes. Uma abordagem consiste em converter as regras gramaticais formais de uma língua, como o inglês, numa estrutura independente da língua e, em seguida, traduzi-la convertendo-a para outra língua. Esta abordagem implica seguir estes passos:

1. **Identificação**. Identificar ou etiquetar as palavras na língua de partida como nomes, verbos, etc.
2. **Criar a tradução**. Produzir uma tradução direta de cada palavra no formato da língua de chegada.

### Exemplo de frase: do inglês para o irlandês

Em «inglês», a frase _Sinto-me feliz_ tem três palavras, nesta ordem:

- **sujeito** (eu)
- **verbo** (sinto)
- **adjetivo** (feliz)

No entanto, na língua «irlandesa», a mesma frase tem uma estrutura gramatical muito diferente — emoções como "*feliz*" ou "*triste*" são expressas como estando *sobre* ti.

A expressão inglesa `I feel happy` em irlandês seria `Tá athas orm`. Uma *literal* tradução seria `Happy is upon me`.

Um falante de irlandês, ao traduzir para inglês, diria `I feel happy`, e não `Happy is upon me`, porque compreende o significado da frase, mesmo que as palavras e a estrutura da frase sejam diferentes.

A ordem formal da frase em irlandês é:

- **verbo** (Tá ou é)
- **adjetivo** (áthas, ou feliz)
- **sujeito** (orm, ou sobre mim)

## Tradução

Um programa de tradução ingénuo poderia traduzir apenas as palavras, ignorando a estrutura da frase.

✅ Se aprendeu uma segunda (ou terceira língua, ou mais) língua na idade adulta, talvez tenha começado por pensar na sua língua materna, traduzindo mentalmente um conceito palavra a palavra para a segunda língua e, depois, dizendo a tradução em voz alta. É algo semelhante ao que fazem os programas de tradução informática ingénuos. É importante ultrapassar esta fase para alcançar a fluência!

Uma tradução ingénua conduz a traduções erradas (e, por vezes, hilariantes) : `I feel happy` traduz-se literalmente como `Mise bhraitheann athas` em irlandês. Isso significa (literalmente) `me feel happy` e não é uma frase válida em irlandês. Embora o inglês e o irlandês sejam línguas faladas em duas ilhas vizinhas, são muito diferentes e têm estruturas gramaticais distintas.

> Pode ver alguns vídeos sobre as tradições linguísticas irlandesas, como [este](https://www.youtube.com/watch?v=mRIaLSdRMMs)

### Abordagens de aprendizagem automática

Até agora, aprendeu a abordagem baseada em regras formais para o processamento de linguagem natural. Outra abordagem consiste em ignorar o significado das palavras e _utilizar, em vez disso, a aprendizagem automática para detetar padrões_. Isto pode funcionar na tradução se tiver muitos textos (um *corpus*) ou textos (*corpora*) tanto na língua de origem como na língua de chegada.

Por exemplo, considere o caso de *Orgulho e Preconceito*, um conhecido romance inglês escrito por Jane Austen em 1813. Se consultar o livro em inglês e uma tradução humana do livro em *francês*, poderá detetar expressões numa língua que são traduzidas _idiomaticamente_ na outra. Vai fazer isso dentro de instantes.

Por exemplo, quando uma expressão inglesa como `I have no money` é traduzida literalmente para francês, pode tornar-se `Je n'ai pas de monnaie`. «Monnaie» é um falso cognato francês complicado, pois «money» e «monnaie» não são sinónimos. Uma tradução melhor, que um tradutor humano poderia fazer, seria `Je n'ai pas d'argent`, pois transmite melhor a ideia de que não tem dinheiro (em vez de «trocos», que é o significado de «monnaie»).

![monnaie](../../../../translated_images/pt-PT/monnaie.606c5fa8369d5c3b.webp)

> Imagem de [Jen Looper](https://twitter.com/jenlooper)

Se um modelo de ML tiver traduções humanas suficientes para ser treinado, poderá melhorar a precisão das traduções ao identificar padrões comuns em textos previamente traduzidos por falantes especialistas de ambas as línguas.

### Exercício opcional — tradução automática

`TextBlob.translate()` foi removido no TextBlob 0.18.0. Os exercícios de análise de sentimentos locais abaixo utilizam `TextBlob` e não precisam de um serviço de tradução. Se quiser explorar a tradução automática, pode opcionalmente utilizar `GoogleTranslator` da biblioteca `deep-translator` .

A tradução em tempo real é opcional. Se tiver acesso à Internet e o Google Translate estiver disponível, instale as bibliotecas no seu ambiente Python ativo:

```bash
python -m pip install deep-translator textblob
```

Experimente a famosa primeira frase de **Orgulho e Preconceito**. A execução deste exemplo envia a frase para o serviço de tradução externo da Google. Utilize apenas este texto publicado de Jane Austen; nunca envie texto pessoal, privado ou sensível:

```python
from deep_translator import GoogleTranslator

text = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife!"
)
print(GoogleTranslator(source="en", target="fr").translate(text))

```

O Google Translate pode produzir uma tradução como: «C'est une vérité universellement reconnue, qu'un homme célibataire en possession d'une bonne fortune doit avoir besoin d'une femme!». Este é um exemplo ilustrativo, não o resultado da sua execução atual; o resultado exato pode mudar à medida que o serviço é atualizado.

Compare-a com a tradução francesa do livro publicada em 1932 por V. Leconte e Ch. Pressoir:

«C'est une vérité universelle qu'un célibataire pourvu d'une belle fortune doit avoir envie de se marier, et, si peu que l'on sache de son sentiment à cet egard, lorsqu'il arrive dans une nouvelle résidence, cette idée est si bien fixée dans l'esprit de ses voisins qu'ils le considèrent sur-le-champ comme la propriété légitime de l'une ou l'autre de leurs filles.»

A versão de 1932 inclui pormenores que não constam da frase original. Utilize os exemplos para ponderar como as escolhas de tradução podem afetar o significado e o contexto; nem a tradução automática nem a humana são sempre melhores.

> O que se passa aqui? Nos bastidores, `GoogleTranslator` utiliza o Google Translate, uma IA sofisticada capaz de analisar milhões de frases para prever as melhores sequências de palavras para a tarefa em questão. Este exemplo requer uma ligação à Internet, mas não uma chave de API. O texto é enviado para um serviço externo, por isso não utilize texto sensível ou privado. A disponibilidade do serviço e os limites de utilização podem afetar o exercício.

Se não conseguir aceder ao Google Translate, se este estiver indisponível ou se tiver atingido o limite de utilização, ignore o exemplo em tempo real e utilize os dois exemplos acima. Não precisa de saber francês nem de instalar uma biblioteca: a frase inglesa diz que se espera que um homem rico e solteiro queira uma esposa. O texto de 1932 continua a descrever os vizinhos a considerá-lo um possível marido para as filhas. Este contexto ajuda a discutir o significado, mas o comprimento, por si só, não demonstra a precisão nem o tom. Depois, reflita sobre o seguinte:

- Que ideias da frase inglesa aparecem em cada exemplo? Que ideia adicional surge no texto de 1932?
- De que forma esse contexto adicional afeta o significado e a precisão?
- O que pode observar quanto ao comprimento e à formulação? Que juízos sobre o significado exato ou o tom exigiriam conhecimentos de francês?
- Acrescentar pormenores torna automaticamente uma tradução melhor? Porquê ou porque não?

✅ Se a tradução em tempo real estiver disponível, experimente mais algumas frases. Compare os resultados com os exemplos fornecidos e discuta em que situações podem ser úteis diferentes escolhas de tradução.

## Análise de sentimentos

Outra área em que a aprendizagem automática pode funcionar muito bem é a análise de sentimentos. Uma abordagem à análise de sentimentos sem ML consiste em identificar palavras e expressões «positivas» e «negativas». Depois, perante um novo texto, calcula-se o valor total das palavras positivas, negativas e neutras para identificar o sentimento geral. 

Esta abordagem é facilmente enganada, como talvez tenha visto na tarefa de Marvin — a frase `Great, that was a wonderful waste of time, I'm glad we are lost on this dark road` exprime um sentimento sarcástico e negativo, mas o algoritmo simples deteta «ótimo», «maravilhoso» e «contente» como palavras positivas, e «desperdício», «perdido» e «sombrio» como negativas. O sentimento geral é influenciado por estas palavras contraditórias.

✅ Pare um instante e pense em como nós, enquanto falantes, transmitimos sarcasmo. A entoação desempenha um papel importante. Experimente dizer a frase «Bem, o filme foi fantástico» de diferentes maneiras para descobrir como a sua voz transmite significado.

### Abordagens de ML

A abordagem de ML consistiria em reunir manualmente conjuntos de textos negativos e positivos — tweets, críticas de filmes ou qualquer conteúdo a que uma pessoa tenha atribuído uma classificação *e* uma opinião escrita. Depois, podem aplicar-se técnicas de PLN às opiniões e às classificações, de modo a que surjam padrões (por exemplo, as críticas positivas de filmes tendem a incluir a expressão «digno de um Óscar» mais do que as críticas negativas, ou as críticas positivas de restaurantes dizem «gourmet» muito mais do que «repugnante»).

> ⚖️ **Exemplo**: Se trabalhasse no gabinete de um político e estivesse a ser debatida uma nova lei, os eleitores poderiam escrever ao gabinete para apoiar ou contestar essa lei. Imagine que lhe pediam para ler os emails e separá-los em dois grupos: *a favor* e *contra*. Se houvesse muitos emails, poderia sentir-se sobrecarregado ao tentar lê-los todos. Não seria ótimo se um bot pudesse lê-los por si, compreendê-los e dizer-lhe a que grupo pertencia cada email? 
> 
> Uma forma de o conseguir seria utilizar a aprendizagem automática. Treinaria o modelo com uma parte dos emails *contra* e uma parte dos emails *a favor* . O modelo tenderia a associar expressões e palavras ao grupo contra e ao grupo a favor, *mas não compreenderia nenhum dos conteúdos*, apenas que determinadas palavras e padrões eram mais suscetíveis de aparecer num email *contra* ou num email *a favor* . Poderia testá-lo com alguns emails que não tivesse utilizado para treinar o modelo e ver se chegava à mesma conclusão que o leitor. Depois, quando estivesse satisfeito com a precisão do modelo, poderia processar emails futuros sem ter de ler cada um.

✅ Este processo parece-se com algum dos processos que utilizou em lições anteriores?

## Exercício — frases com sentimento

O sentimento é medido através de uma *polaridade* de -1 a 1, em que -1 representa o sentimento mais negativo e 1 o mais positivo. O sentimento também é medido através de uma pontuação de 0 a 1 para a objetividade (0) e a subjetividade. (1).

Volte a consultar o romance de Jane Austen *Orgulho e Preconceito*. O texto está disponível aqui, no [Project Gutenberg](https://www.gutenberg.org/files/1342/1342-h/1342-h.htm). O exemplo abaixo mostra um pequeno programa que analisa o sentimento das primeiras e últimas frases do livro e apresenta a respetiva polaridade e subjetividade do sentimento/e pontuação de objetividade.

Este exercício é executado localmente com o TextBlob, incluído nos [requisitos do curso](../../../../requirements.txt). Se for fazer apenas este exercício, instale-o com `python -m pip install textblob` no seu ambiente ativo. Não precisa de descarregar o livro nem de `deep-translator` calcular a pontuação destas duas frases.

```python
from textblob import TextBlob

quote1 = """It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."""

quote2 = """Darcy, as well as Elizabeth, really loved them; and they were both ever sensible of the warmest gratitude towards the persons who, by bringing her into Derbyshire, had been the means of uniting them."""

sentiment1 = TextBlob(quote1).sentiment
sentiment2 = TextBlob(quote2).sentiment

print(quote1 + " has a sentiment of " + str(sentiment1))
print(quote2 + " has a sentiment of " + str(sentiment2))
```

Leia os valores de `polarity` e `subjectivity` apresentados junto a cada frase. Qual das frases é classificada pelo TextBlob como mais positiva? Compare essa escolha com a sua interpretação das palavras *boa fortuna* e *a mais calorosa gratidão*.

## Desafio — verificar a polaridade do sentimento

A sua tarefa consiste em determinar, através da polaridade do sentimento, se *Orgulho e Preconceito* tem mais frases absolutamente positivas do que absolutamente negativas. Para esta tarefa, pode assumir que uma pontuação de polaridade igual a 1 ou -1 corresponde, respetivamente, a um sentimento absolutamente positivo ou negativo.

**Passos:**

1. Selecione **Texto simples UTF-8** na página do livro do [Project Gutenberg](https://www.gutenberg.org/ebooks/1342). Guarde-o como `pride.txt` junto ao bloco de notas que vai executar. Remova os metadados do início e do fim, deixando apenas o texto do livro. Para este exercício com o livro inteiro, o TextBlob também precisa do tokenizador de frases em inglês do NLTK: execute `python -m nltk.downloader punkt_tab` uma vez no seu ambiente ativo.
2. Abra o ficheiro em Python e extraia o conteúdo como uma cadeia de caracteres
3. Crie um TextBlob utilizando a cadeia de caracteres do livro
4. Analise cada frase do livro num ciclo
   1. Se a polaridade for 1 ou -1, guarde a frase numa matriz ou lista de mensagens positivas ou negativas
5. No final, imprima todas as frases positivas e negativas (separadamente) e o número de cada tipo.

Aqui está uma [solução de exemplo](https://github.com/microsoft/ML-For-Beginners/blob/main/6-NLP/3-Translation-Sentiment/solution/notebook.ipynb).

✅ Verificação dos conhecimentos

1. O sentimento baseia-se nas palavras utilizadas na frase, mas será que o código *compreende* as palavras?
2. Acha que a polaridade do sentimento é precisa ou, por outras palavras, *concorda* com as pontuações?
   1. Em particular, concorda ou discorda da polaridade absolutamente **positiva** das seguintes frases?
      * «Que excelente pai tem, minhas filhas!,» disse ela, quando a porta se fechou.
      * «Já terminou de analisar o Sr. Darcy, suponho», disse a Sr.ª Bingley; «e diga-me, qual é o resultado?» «Estou perfeitamente convencida de que o Sr. Darcy não tem defeito.
      * Como estas coisas acontecem de forma maravilhosa!
      * Detesto esse tipo de coisas como ninguém no mundo.
      * A Charlotte é uma excelente governanta, atrevo-me a dizer.
      * «Isto é deveras encantador»!
      * I am so happy!
      * Your idea of the ponies is delightful.
   2. As 3 frases seguintes foram classificadas com um sentimento absolutamente positivo, mas, quando lidas com atenção, não são frases positivas. Porque é que a análise de sentimentos as considerou positivas?
      * Ficarei tão feliz quando a sua estadia em Netherfield terminar!” “Gostava de poder dizer alguma coisa para a consolar”, respondeu Elizabeth; “mas está totalmente fora do meu alcance.
      * Se ao menos pudesse vê-la feliz!
      * A nossa aflição, querida Lizzy, é muito grande.
   3. Concorda ou discorda da polaridade **negativa** absoluta das seguintes frases?
      - Toda a gente está enojada com o seu orgulho.
      - “Gostava de saber como se comporta entre desconhecidos.” “Então ouvirá — mas prepare-se para algo verdadeiramente terrível.”
      - A pausa foi terrível para os sentimentos de Elizabeth.
      - Seria terrível!

✅ Qualquer fã de Jane Austen compreenderá que ela utiliza frequentemente os seus livros para criticar os aspetos mais ridículos da sociedade inglesa da Regência. Elizabeth Bennett, a personagem principal de *Orgulho e Preconceito*, é uma observadora social perspicaz (tal como a autora) e a sua linguagem é muitas vezes profundamente matizada. Até o Sr. Darcy (o interesse amoroso da história) nota o uso lúdico e provocador da linguagem por Elizabeth: “Já tive o prazer de a conhecer há tempo suficiente para saber que sente grande prazer em, ocasionalmente, defender opiniões que, na verdade, não são suas.”

---

## 🚀Desafio

Consegues tornar o Marvin ainda melhor, extraindo outras características dos dados introduzidos pelo utilizador?

## [Questionário pós-aula](https://ff-quizzes.netlify.app/en/ml/quiz/36)

## Revisão e estudo autónomo

Existem muitas formas de estimar o sentimento a partir de texto. Pense em aplicações empresariais que possam utilizar esta técnica e em como poderiam correr mal. Reveja os *Orgulho e Preconceito* exemplos acima: que contexto ou nuance não é captado por uma pontuação baseada em palavras?

## Trabalho 

[Licença poética](assignment.md)

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->