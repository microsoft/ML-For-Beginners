# Análise da saúde do repositório

Data da análise: **9 de dezembro de 2026**. Referência original: `7b31226f1764ee012cdfccd352ddad8de8dc23d9`. As correções posteriores e as validações de candidatos usaram as branches identificadas individualmente descritas abaixo; esta **não é** uma certificação única e limpa de todas as lições após as correções.

A análise seguiu `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, e `TROUBLESHOOTING.md`. O checkout esparso excluiu os arquivos gerados `translations/` e `translated_images/`. As correções visam apenas as fontes em inglês; as traduções curriculares geradas precisam ser sincronizadas novamente pelo Co-op Translator. Os autores, agradecimentos, licenciamento e espaços reservados para exercícios dos alunos existentes foram preservados.

## 1. Resumo executivo

**Saúde geral: 5/10, provisória.** Este é um julgamento de mantenedor, não uma pontuação estatística de qualidade. Execução, precisão técnica, links, validação de segurança e automação de manutenção recebem cada uma 1/2: há melhorias materiais verificadas, mas nenhuma dessas áreas foi totalmente aprovada. A pontuação não deve ser interpretada como aprovação para lançamento.

O registro inicial de execução contém **51 notebooks: 20 aprovados, 22 reprovados e 9 bloqueados porque R não estava disponível**. Dos 42 notebooks Python, 20 foram concluídos inicialmente; exercícios vazios estão incluídos nessas contagens brutas. Novas execuções direcionadas verificaram posteriormente soluções corrigidas, estrutura inicial restaurada, previsões reais do Flask, inferência ONNX, o aplicativo de questionário e a navegação do Docsify. Um notebook inicial vazio aprovado é apenas uma verificação de execução do analisador sintático/e não significa que a lição foi concluída.

Foram abertas nove PRs de correção específicas. Posteriormente, o GitHub informou que todas as nove foram mescladas; essas mesclagens ocorreram fora dos comandos de mesclagem desta sessão. Todas as 25 PRs abertas preexistentes receberam revisões protegidas por verificação de head; duas revisões de execução foram atualizadas após a conclusão de suas longas execuções. As sete issues originais continuam abertas, com encaminhamentos e comentários redigidos abaixo.

### 10 principais riscos e decisões pendentes

1. **Vazamento na avaliação:** os dados de classificação são reamostrados antes da divisão entre treino/e teste no código-fonte original. #1069 é a correção substancial; sua validação combinada de Python com #1070 foi aprovada, mas ainda precisa da revisão de um mantenedor.
2. **Qualificação incompleta entre linguagens:** nove notebooks R e nove fontes Rmd não foram executados nem/renderizados. A compatibilidade dos pacotes R e o HTML gerado por R não podem ser certificados com execuções Python.
3. **APIs legadas de aprendizado por reforço:** #A solução Gymnasium da 1087 é executada, mas a migração continua sendo uma PR funcional existente que requer revisão. Uma execução estocástica teve recompensa média de 190.17; isso não demonstrou que CartPole-v1 foi resolvido.
4. **Pendências de segurança não resolvidas:** a referência continha 26 alertas do Dependabot e 60 de análise de código. Auditorias locais limpas de ambientes selecionados não resolvem esses alertas nem demonstram a segurança do repositório inteiro.
5. **HTML R gerado:** 57 alertas de análise de código dizem respeito a conteúdo de terceiros em HTML R gerado/. Gere novamente com uma cadeia de ferramentas R compatível e faça uma nova varredura; não edite manualmente as bibliotecas/minificadas empacotadas.
6. **Pré-requisitos de dados externos:** as soluções de avaliações de hotéis exigem o conjunto de dados do Kaggle obtido separadamente e os arquivos derivados. Nenhum pré-requisito de autenticação, licenciamento ou download do conjunto de dados foi contornado.
7. **Semântica do ARIMA:** a compatibilidade do tensor/horário foi corrigida, mas as correções dos eixos do horizonte no README/em #1072 continuam sendo uma decisão de revisão separada. Não mescle a tabela de alvos adicionais na #1065.
8. **Pendências de links:** 29 destinos externos únicos inicialmente retornaram 404/410, e não foi possível verificar 32. Onze endpoints desativados de questionários R foram substituídos, mas a verificação completa de links não foi executada novamente em uma única revisão final combinada.
9. **Gates automatizados incompletos:** os workflows de build atuais não qualificam todas as soluções Python/e R, os pré-requisitos de conjuntos de dados e os links em cada PR. A mesclagem automática do repositório está desativada; ela não foi contornada.
10. **A proveniência do lançamento ainda usa artefatos de modelo:** a conexão de saída SLSA foi corrigida, mas o workflow ainda cria artefatos de espaço reservado. Um mantenedor precisa selecionar os itens reais do lançamento ou desativar o modelo não utilizado.

### Ambiente e cobertura

| Área | Resultado medido |
|---|---|
| Python | Ambiente Python 3.11.14 isolado; execução do código-fonte em cópias descartáveis |
| Pilha principal testada | NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, seaborn 0.13.2, statsmodels 0.15.0 |
| Outros ambientes de execução testados | Flask 3.1.3, Werkzeug 3.1.9, TextBlob 0.20.1, NLTK 3.10.4, PyTorch 2.15.0, ONNX Runtime 1.32.0 |
| Node | Node 22.23.5 / npm 10.9.9 |
| R / contêiner | `Rscript` indisponível; mecanismo Linux do Docker indisponível. Não se afirma ter feito um build com R 4.x ou devcontainer |
| Integridade dos questionários | 52 IDs de questionários em inglês, 156 perguntas, exatamente um gabarito por pergunta |
| Inventário de links | 1.409 ocorrências de links extraídas; 570 URLs externas únicas: 509 bem-sucedidas, 29 HTTP 404/410, 32 bloqueadas/não verificadas; quatro destinos internos realmente ausentes |
| Docsify | Versão 4.13.1 renderizada; a barra lateral raiz tinha 19 links; a navegação da lição de ferramentas de regressão foi renderizada com 15 links na barra lateral e IDs de questionários 9/10 |
| Revisão de conteúdo | Revisão técnica direcionada de falhas, APIs, ordem de avaliação, semântica de previsão e questionários; não é uma verificação independente exaustiva de todas as afirmações em prosa, gráficos ou atribuições de autoria |

Dependências/O inventário de importações inclui auxiliares Python e células de notebooks, o manifesto de requisitos Python, os dois manifestos npm/arquivos de lock e declarações de bibliotecas R. As contagens e APIs obsoletas abaixo são mais confiáveis do que presumir que toda dependência declarada esteja fixada ou testada de forma independente.

## 2. Resultados por lição

A tabela diferencia uma solução executada de um notebook inicial que contém exercícios. **R bloqueado** significa que nem o notebook R nem o Rmd correspondente foram qualificados. **N/A** significa que não há notebook correspondente nessa lição, não que sua prosa tenha sido certificada independentemente.

A coluna de links quebrados conta destinos externos únicos que retornaram 404/410 no instantâneo original dentro da árvore dessa lição. Zero não exclui solicitações bloqueadas, conteúdo com soft 404, links genéricos para a página inicial de questionários ou destinos internos ausentes. Todos os 26 pares de questionários do README das lições em inglês avaliados foram corrigidos e conferidos em relação aos títulos ativos em #1097.

| Lição | Execuções (Py/R) | Problemas de precisão / Limitações | APIs desatualizadas | Links quebrados, referência | Ação |
|---|---|---|---|---:|---|
| 1. Introdução ao ML | N/A / N/A | Três conceitos do questionário precisavam de uma redação mais precisa; não se afirma que todo ML simule um cérebro | Nenhum estabelecido na revisão direcionada da prosa | 0 | #1104 altera quatro strings de questionário em inglês |
| 2. História do ML | N/A / N/A | Nenhum defeito técnico específico identificado; as afirmações históricas não foram verificadas exaustivamente em fontes | N/A | 0 | Links dos questionários corrigidos; manter o acompanhamento da revisão de conteúdo |
| 3. Imparcialidade | N/A / N/A | As substituições de recursos sobre IA responsável foram resolvidas de forma independente | Destinos de recursos desativados | 0 | #1046 revisada; mesclagem automática rejeitada pela política do repositório |
| 4. Técnicas de ML | N/A / N/A | Nenhum defeito específico identificado; não é uma certificação completa de precisão | N/A | 0 | Links dos questionários corrigidos |
| 5. Ferramentas de regressão | Solução aprovada; verificação de execução do notebook inicial restaurado também aprovada / R bloqueado | O notebook inicial vazio deve continuar sendo um exercício, não uma solução copiada | Nenhum que bloqueie a solução Python | 1 | #1096 mesclada; a validação R ainda é necessária |
| 6. Dados de regressão | Notebook inicial Python/solução aprovada / R bloqueado | Nenhum novo defeito de execução identificado | Nenhuma API Python bloqueadora encontrada | 0 | Manter a distinção entre a saída da solução e o exercício para iniciantes |
| 7. Regressão / polinomial linear | Python aprovado / R bloqueado | A substituição proposta em #1057 aponta para uma seção sobre transformação logarítmica | Link de recurso, não API de modelo | 3 | Sugestão de âncora para polinômios em linha publicada; #1048 abrange vários links de R/imagens |
| 8. Regressão logística | Python aprovado / R bloqueado | Nenhum novo defeito de execução identificado | O destino removido da documentação do pandas precisa de uma substituição correspondente correta | 1 | Preservar a semântica do modelo; concluir a qualificação de R e dos/links |
| 9. Aplicativo web UFO | Solução aprovada; verificação de execução do notebook inicial aprovada / N/A | Predição real/testes de ordem das características aprovados após correções de/validação e configuração; nenhuma afirmação de precisão | Ainda há avisos no notebook de treinamento inalterado | 0 | #1096 e #1100 mescladas |
| 10. Introdução à classificação | Solução aprovada; também reexecutada com correções candidatas / R bloqueado | O SMOTE deve ocorrer após a divisão dos dados originais; o CSV balanceado antigo precisa ser gerado novamente | Correção da ordem de avaliação, não apenas de sintaxe | 2 | #1069 revisada; quatro execuções combinadas da solução Python aprovadas |
| 11. Primeiros classificadores | Referência reprovada; solução candidata aprovada / R bloqueado | Preservar a intenção explícita de OvR ao remover o argumento obsoleto | Removido `multi_class` | 3 | #1070 + #execução combinada de 1069 aprovada; não é CI independente no head da PR |
| 12. Mais classificadores | Solução aprovada; nova execução candidata aprovada / R bloqueado | Herda o problema da ordem de avaliação dos/dados de classificação | Nenhuma API bloqueadora independente identificada | 2 | #1069; R e links das fontes ainda precisam ser qualificados |
| 13. Classificação aplicada | Solução aprovada; inferência ONNX nativa e no navegador aprovada / N/A | Mesma preocupação com vazamento de dados; a verificação de inferência não valida a precisão | O ambiente de execução CDN existente no navegador também carregou o modelo | 0 | #1069 revisada; vetor de molho de soja produzido `japanese` em ambos os ambientes de execução |
| 14. Visualização de agrupamentos | Referência reprovada; solução completa corrigida aprovada / R bloqueado | Restringir a correlação a características numéricas | `corr` tipos mistos; seaborn `FacetGrid(size=...)` | 3 | #1098 mesclada; invariantes do gráfico numérico/aprovados |
| 15. K-means | Referência reprovada; solução completa corrigida aprovada / R bloqueado | O notebook de teste classifica incorretamente um alvo contínuo; não foi redesenhado intencionalmente | Posicional do seaborn `lineplot`; célula de prosa marcada como Python | 2 | #1098 mesclada; verificações do método do cotovelo e dos/agrupamentos aprovadas; o notebook de teste precisa de uma decisão de modelagem |
| 16. Introdução ao PLN | N/A / N/A | Os recursos do NLTK também precisam ser instalados, além dos pacotes Python | Corpus/pré-requisitos de recursos | 0 | Não trate a instalação de pacotes como instalação de corpus |
| 17. Tarefas de PLN | N/A / N/A | Não há afirmação de execução direcionada para exemplos que contêm apenas prosa | Destino de recurso externo/de corpus desativado | 1 | Selecionar uma substituição para o recurso |
| 18. Tradução / de sentimento | A referência não tinha texto local; posteriormente, todas as seis células da solução foram aprovadas com os pré-requisitos / N/A | Livro em domínio público + `punkt_tab` necessário; o serviço de tradução substituto retornou limitação de taxa | Removido `TextBlob.translate()` da prosa | 0 | #1071/#1062 revisada; aprovação da dependência não resolvida em privado |
| 19. Avaliações de hotéis 1 | Verificação de execução do notebook inicial aprovada; solução bloqueada por pré-requisito / N/A | Conjunto de dados do Kaggle necessário; solução completa não qualificada | Nenhuma conclusão sobre API além do bloqueio por dados | 0 | #1096 mesclada; obter conjunto de dados permitido e executar novamente |
| 20. Avaliações de hotéis 2 | Verificação de execução do notebook inicial aprovada; três soluções bloqueadas por pré-requisitos / N/A | Fonte/é necessário filtrar os dados de hotéis; precisão da saída não verificada | Nenhuma conclusão sobre API além do bloqueio por dados | 0 | #1096 mesclada; executar todas as etapas após a preparação permitida dos dados |
| 21. Introdução a séries temporais | Referência reprovada; solução completa corrigida aprovada em 46.25s / N/A | Preservação exata da entrada de 26,304 linhas verificada | Frequência horária em maiúsculas | 0 | #1101 mesclada; todas as cópias auxiliares incluídas |
| 22. ARIMA | Referência reprovada; solução completa de compatibilidade aprovada em 581.67s / N/A | Horizonte/da prosa/problema dos eixos permanece separado; MAPE informado é específico desta execução | `H` frequência, removida `as_matrix` | 0 | #1101 mesclada; #1072 revisada, #alterações solicitadas em 1065 |
| 23. SVR | Referência reprovada; solução aprovada em 45.81s / N/A | O notebook de trabalho intencionalmente para em `x_train, y_train = None`; não é um defeito de solução incompleta | Removido `as_matrix`, padrões horários | 0 | #1101 mesclada; aviso sobre nomes de características permanece |
| 24. Aprendizado Q | Referência reprovada; ambas as soluções candidatas aprovadas / N/A | Principal: 78.5s, exercício: 156.9s; tempos e saídas estocásticos não são garantias determinísticas | Removido `np.float`; recuo do README | 0 | #1088 revisada com evidências da execução completa final |
| 25. Gym | Referência reprovada; solução candidata completa aprovada em 1,207.9s / N/A | 100,000 episódios de treinamento; recompensa média de avaliação 190.17/100 episódios, não é uma afirmação de que a tarefa foi resolvida | Gym para Gymnasium; APIs de reset/step/e render | 1 | #1087 revisada; consolidar #1082; interface de desktop não verificada |
| 26. Aplicações no mundo real | N/A / N/A | Nenhum defeito técnico específico identificado | Implantação desativada/recursos de segmentação | 2 | Links dos questionários corrigidos; seleção de recursos ainda pendente |
| Pós-escrito adicional de depuração | N/A / N/A | Não há par de questionário em inglês definido; não invente nem reutilize IDs de avaliação sem relação | N/A | 0 | O responsável pelo currículo precisa decidir se será uma lição avaliada ou um pós-escrito não avaliado |
| Complemento: fundamentos do PyTorch | Notebook completo aprovado em 18,6 s / N/A | A execução não é uma certificação pedagógica completa do/conteúdo | Nenhuma API bloqueadora no PyTorch testado | Consulte o inventário raiz | Mantenha separado das 26 avaliações clássicas de aprendizado de máquina |

Todos os 27 arquivos README de/pós-escrito das aulas tinham marcadores de atribuição,/desafio/revisão ou verificação de conhecimento. Esta verificação estrutural não comprova a qualidade nem a completude de cada exercício. A navegação raiz lista 25 aulas numeradas e dois pós-escritos, enquanto o repositório descreve 26 aulas avaliadas; esclareça essa apresentação sem alterar os créditos dos autores nem inventar avaliações.

### Verificações de aplicação

O reparo do Flask conta com dez testes específicos que exercitam um modelo treinado a partir do notebook de solução real em uma árvore de dados temporária. Eles abrangem recursos válidos,/reordenados,/decimais, cardinalidade exata, valores ausentes,/extras,/duplicados,/não numéricos,/não finitos/e entradas fora do intervalo, limites inclusivos, localização do modelo a partir de um diretório de trabalho externo, orientação quando o modelo está ausente e inicialização direta sem depuração. O arquivo pickle antigo rastreado não foi substituído nem apresentado como um modelo portátil.

O modelo ONNX de classificação aplicada foi carregado no ONNX Runtime 1.32.0 e retornou `thai` para uma entrada de teste de vetor zero float32 com formato `(1, 380)`. O aplicativo real no navegador também carregou o runtime de CDN/modelo: selecionar molho de soja produziu `japanese`, correspondendo à inferência nativa com o recurso 327 definido. A seleção vazia gerou a mensagem de validação esperada, sem erros de inferência capturados. Essas são verificações básicas de carregamento,/entrada,/saída e interface, não uma validação da precisão nem de todas as combinações de entrada.

## 3. Triagem de problemas

Todos os sete problemas em aberto foram consultados com `gh issue list --state open --limit 500` e campos estruturados. Os sete são válidos em relação à linha de base original pertinente; nenhum foi silenciosamente fechado como obsoleto nem marcado como corrigido apenas por existir uma PR candidata.

Os comentários a seguir são rascunhos, não comentários publicados nos problemas. Os rótulos são recomendações, não afirmações de que foram aplicados. Nenhuma informação sobre vulnerabilidades deve constar nesses comentários públicos de problemas.

| # | Título | Categoria | Reprodução / status | Ação recomendada |
|---|---|---|---|---|
| #1084 | O link do conjunto de dados da atividade não funciona (Licença poética / Emily Dickinson) | Link quebrado / pré-requisito de dados | Válido; o endpoint substituto do PoetryDB retornou 446 registros de poemas e o teste básico local de sentimento foi aprovado | Link #1085; revisão do mantenedor e, depois, fechar quando for mesclado/confirmado |
| #1081 | 8-Reinforcement/2-Gym desatualizado | Erro / dependência | Falha válida de API legada; #a candidata 1087 executa completamente | Consolidar #1087/#1082; não mesclar a migração automaticamente |
| #1063 | 7-TimeSeries/2-ARIMA: erros | Conteúdo / correção da previsão | Problema válido de horizonte/e gráfico, independente da compatibilidade reparada com pandas | Revisar #1072; preferir em vez de #1065; manter aberto até que a correção semântica seja verificada |
| #1061 | função translate não encontrada em textblob | Erro / API removida | Válido com a versão atual do TextBlob; a substituição proposta foi limitada por taxa de requisições | Consolidar #1071/#1062; decisão sobre dependência permanece privada |
| #1059 | multi_class usado no tutorial foi descontinuado no sklearn 1.5 | Erro / API removida | A solução atual falhou; a candidata com OvR explícito foi aprovada | Revisar #1070 com #1069; preferir em vez de #1060 |
| #1056 | Link do exemplo de regressão polinomial desatualizado | Link quebrado | Válido; a nova página proposta resolve o problema, mas a subseção está errada | Aplicar a sugestão em linha em #1057; tarefa de documentação pequena e adequada, já tem uma PR ativa |
| #1055 | SMOTE antes da train_test_split contaminação da avaliação | Conteúdo / correção da avaliação | Válido; amostras sintéticas não devem entrar na distribuição de teste | Revisar #1069, regenerar os dados e revisar as métricas; não é uma alteração de modelagem adequada para uma boa primeira issue |

**Rascunho para #1084:** “Obrigado por relatar isso. O link do corpus da atividade precisa ser substituído. Verifiquei o endpoint do PoetryDB proposto em #1085: o JSON expõe títulos e versos dos poemas, e o exemplo de sentimento do TextBlob com o arquivo salvo/é executado. Revise essa substituição específica; este problema deve permanecer aberto até que a atualização da atividade seja mesclada e confirmada.”

**Rascunho para #1081:** “Confirmado com as dependências atuais. A solução completa de #1087 agora é executada com Gymnasium, incluindo seus 100.000 episódios de treinamento e a saída GIF em um ambiente sem interface gráfica. Isso valida a execução, não uma pontuação de tarefa resolvida nem a renderização em desktop. Consolide as alterações sobrepostas de #1082 e feche este problema somente depois que a migração for revisada e mesclada.”

**Rascunho para #1063:** “Confirmado. Os reparos de compatibilidade em #1101 não resolvem, por si só, a semântica do alvo de previsão e dos gráficos no README. #1072 trata dessas questões; #1065, em vez disso, acrescenta um alvo extra para um horizonte de três passos. Verifique os horizontes 1 e 3 e mantenha o README e a solução consistentes antes de fechar este problema.”

**Rascunho para #1061:** “Confirmado: o TextBlob atual não expõe mais translate(). #1071 oferece uma dependência de tradução separada, enquanto #1062 torna a chamada antiga não executável. A solicitação à substituição ativa foi limitada por taxa de requisições durante a revisão, portanto não está sendo apresentada como plenamente qualificada. Defina uma abordagem compatível para o serviço opcional antes de fechar este problema.”

**Rascunho para #1059:** “Confirmado no ambiente atual do scikit-learn. Com #1070 e a correção separada da ordem de avaliação em #1069 aplicados em conjunto, todas as quatro soluções de classificação em Python são executadas. Isso é uma evidência baseada no patch combinado, não no CI independente das branches das PRs. Revise a alteração explícita para OneVsRestClassifier em vez de manter a chamada principal obsoleta.”

**Rascunho para #1056:** “Confirmado. A página substituta proposta em #1057 existe, mas seu fragmento aponta para transformação logarítmica, não para exemplos polinomiais. Uma sugestão em linha agora aponta para a seção ativa de exemplos de regressão polinomial. Aplique essa correção específica e permita que as traduções geradas sejam sincronizadas novamente a partir do inglês.”

**Rascunho para #1055:** “Confirmado. Fazer a divisão depois da reamostragem compromete a distribuição de avaliação. #1069 move a reamostragem para os dados de treinamento; todos os quatro notebooks de solução em Python são executados com ela e com #1070. Regenere o CSV limpo original desbalanceado em vez de reutilizar um artefato previamente balanceado e revise as métricas resultantes no conjunto de validação antes de fechar este problema.”

## 4. Revisão de pull requests

O inventário original usava `gh pr list --state open --limit 200`. Todas as 25 PRs existentes foram revisadas quanto ao escopo, revisão da branch, verificações, CLA, conflitos,/estado de mesclagem, traduções geradas e tempo de existência. As revisões foram publicadas somente após confirmar que a PR ainda estava aberta na revisão inspecionada; a âncora incorreta de polinômios recebeu uma sugestão em linha real no GitHub.

A coluna de CI abaixo contém as verificações que o GitHub informou no instantâneo capturado. Uma verificação de CLA ou CodeQL aprovada não significa que um notebook foi executado. Os metadados originais de mesclagem indicavam que era possível mesclar, mas a mesclagem estava bloqueada/porque a revisão era obrigatória; respostas posteriores da lista às vezes retornaram `UNKNOWN`, o que não é evidência de que um conflito ou requisito de revisão tenha desaparecido.

A idade e a inatividade são diferenças em dias corridos UTC até 9 de dezembro de 2026, usando os horários de criação e/atualização capturados antes da publicação destas revisões. Não são medições em horas decorridas nem um motivo para fechar automaticamente uma correção que, de outro modo, é válida.

<!-- PR_TABLE -->

| # | Título | Idade / dias sem atividade | Instantâneo de CI | Risco | Decisão / revisão real |
|---|---|---|---|---|---|
| #1088 | [Reinforcement] Corrige np.float removido e erro de indentação em 1-QLearning | 8 / 8 | licença/cla: SUCCESS | Alteração funcional na aula | Candidata completa aprovada; revisão humana; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1088#pullrequestreview-6264787477) |
| #1087 | [Reinforcement] Migra a aula 2-Gym do Gym legado para Gymnasium | 8 / 8 | licença/cla: SUCCESS | Migração funcional; aprendizado não determinístico | Candidata completa aprovada; consolidar #1082; revisão humana; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1087#pullrequestreview-6264788217) |
| #1086 | [TimeSeries] Corrige o carregamento de dados horários no pandas 3 | 8 / 8 | licença/cla: SUCCESS | Cobertura parcial de compatibilidade | Recomendar fechamento; substituída por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1086#pullrequestreview-6264788944) |
| #1085 | Restaura um corpus de poemas baixável para a atividade de análise de sentimento em NLP | 13 / 13 | licença/cla: SUCCESS | Pequena alteração de documentação de recurso de dados | Endpoint/sentimento local verificado; decisão do mantenedor; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1085#pullrequestreview-6264789745) |
| #1083 | [clustering] Atualização do código do README de clustering | 19 / 19 | licença/cla: SUCCESS | Escopo de fluxo de trabalho misto; notebook inválido | Alterações solicitadas; dividir/remover alterações substituídas; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1083#pullrequestreview-6264790639) |
| #1082 | Migra os exemplos de Gym para Gymnasium | 31 / 18 | licença/cla: QUEUED | Migração funcional sobreposta | Consolidar com #1087; revisão distinta não executada; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1082#pullrequestreview-6264791375) |
| #1080 | chore(i18n): sincroniza traduções com as alterações mais recentes na origem | 33 / 32 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; licença/cla: QUEUED; CodeQL: SUCCESS | Traduções geradas; fora do escopo de edição | Revisão do responsável pelas traduções; sem mesclagem automática; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1080#pullrequestreview-6264792131) |
| #1072 | [TimeSeries] Corrige os alvos de previsão ARIMA e os eixos dos gráficos | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Correção da previsão | Horizonte sugerido/validação dos gráficos; revisão humana; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1072#pullrequestreview-6264792676) |
| #1071 | [NLP] Substitui a API de tradução removida do TextBlob | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Novo serviço/dependência; limite de requisições em tempo de execução | Alterações sugeridas; decisão sobre dependência privada pendente; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1071#pullrequestreview-6264793366) |
| #1070 | [Classification] Substitui o parâmetro LogisticRegression obsoleto multi_class parâmetro | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | API removida; preservar a semântica OvR | Execuções combinadas em Python aprovadas; revisão humana; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1070#pullrequestreview-6264794072) |
| #1069 | [Classification] Aplica SMOTE somente depois de dividir os dados de treinamento e teste | 33 / 0 | Analisar (ações): SUCCESS; Analisar (javascript-typescript): SUCCESS; Analisar (python): SUCCESS; CodeQL: SUCCESS; licença/cla: SUCCESS | Vazamento na avaliação / métricas | Execuções combinadas em Python aprovadas; revisão humana da/revisão; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1069#pullrequestreview-6264794792) |
| #1065 | Corrige a tabela de saída e os gráficos da aula de ARIMA | 33 / 33 | licença/cla: SUCCESS | Quarto alvo incorreto | Alterações solicitadas; preferir #1072; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1065#pullrequestreview-6264795524) |
| #1062 | [NLP] Corrige o exemplo de translate do TextBlob em 3-Translation-Sentiment | 35 / 33 | licença/cla: SUCCESS | O exercício continua não executável | Consolidar a abordagem compatível com #1071; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1062#pullrequestreview-6264796355) |
| #1060 | Correção: erro de multi_class parâmetro obsoleto | 38 / 32 | licença/cla: SUCCESS | Chamada principal obsoleta mantida | Alterações solicitadas; preferir #1070; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1060#pullrequestreview-6264797164) |
| #1057 | Corrige o link quebrado para exemplos de regressão polinomial (#1056) | 41 / 33 | licença/cla: SUCCESS | Destino da subseção incorreto | Alterações solicitadas; substituição em linha publicada; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1057#pullrequestreview-6264798046) |
| #1050 | WEBAPP | 57 / 33 | licença/cla: QUEUED | Projeto raiz não integrado e sem relação | Recomendar fechamento ou proposta separada com escopo definido; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1050#pullrequestreview-6264799046) |
| #1049 | Corrige o notebook vazio restaurando uma estrutura JSON válida (#1010) | 62 / 33 | licença/cla: QUEUED | A solução preenchida substitui o exercício do aluno | Recomendar fechamento; substituída por #1096; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1049#pullrequestreview-6264799841) |
| #1048 | [R lessons] Corrige caminhos de imagem e links quebrados nos notebooks de solução em R | 63 / 33 | licença/cla: SUCCESS | Links de documentação nos códigos-fonte em R | Rebase sugerido; renderização em R indisponível; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1048#pullrequestreview-6264800536) |
| #1047 | Aponta o link de exemplos de regressão polinomial de STAT 501 para a página atual | 72 / 33 | licença/cla: SUCCESS | Traduções geradas; subseção incorreta | Alterações solicitadas; consolidar correção em inglês; [REQUEST_CHANGES](https://github.com/microsoft/ML-For-Beginners/pull/1047#pullrequestreview-6264801325) |
| #1046 | [Fairness] Substitui o link desativado da Microsoft sobre IA responsável | 72 / 26 | licença/cla: SUCCESS | Alteração trivial de link de recurso | Mesclagem automática protegida rejeitada; decisão do mantenedor; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1046#pullrequestreview-6264802028) |
| #1035 | corrige uso obsoleto do pandas as_matrix uso | 88 / 33 | licença/cla: SUCCESS | Parcial/alteração duplicada de auxiliar | Recomendar fechamento; substituída por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1035#pullrequestreview-6264802804) |
| #1034 | [Docs] Adicionar ao README um guia de início rápido do GitHub Codespaces e o roteiro das trilhas do currículo | 88 / 33 | licença/CLA: SUCESSO | Adição substancial de configuração/ao roteiro | Divisão sugerida/esclarecimento dos requisitos; revisão do responsável; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1034#pullrequestreview-6264803598) |
| #1032 | corrigir(documentação): atualizar a formatação do texto no notebook 2-Regression tools | 90 / 33 | licença/CLA: NA FILA | Exemplo prático substitui o conteúdo inicial | Recomenda-se fechar; substituído por #1096; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1032#pullrequestreview-6264804306) |
| #1017 | Substituir as_matrix() por to_numpy() para arrays | 121 / 33 | licença/CLA: SUCESSO | Alteração duplicada do helper central | Recomenda-se fechar; substituído por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1017#pullrequestreview-6264804989) |
| #1016 | Substituir as_matrix() por to_numpy() para compatibilidade | 121 / 33 | licença/CLA: SUCESSO | Apenas um helper local | Recomenda-se fechar; substituído por #1101; [COMENTÁRIO](https://github.com/microsoft/ML-For-Beginners/pull/1016#pullrequestreview-6264805722) |

### Ações de merge

A única tentativa de merge foi protegida `gh pr merge 1046 --squash --auto --match-head-commit <inspected-head>`, após verificar seu escopo restrito e os destinos de substituição. O GitHub a rejeitou porque o auto-merge não está habilitado para este repositório. Não houve merge imediato, uso de uma API alternativa de merge, force push ou contorno das proteções.

Nenhuma migração de versão principal, alteração de workflow, PR de tradução gerada ou mudança substancial de modelagem foi mesclada automaticamente por esta sessão. Posteriormente, o GitHub informou merges de PRs de correção recém-abertos; os estados atuais estão listados abaixo, sem atribuir essas ações externas de merge a esta revisão.

## 5. Constatações e limitações de segurança

Os registros confidenciais dos scanners e a pesquisa de aplicabilidade foram mantidos em artefatos privados da sessão. Nenhum detalhe de vulnerabilidade foi publicado em issues públicas. O rascunho privado de triagem voltado à MSRC **não é** um comunicado submetido e não afirma que as constatações dos scanners tenham sido validadas como vulnerabilidades exploráveis.

A linha de base tinha **26 alertas abertos do Dependabot** (3 críticos, 8 altos, 13 médios, 2 baixos), **60 alertas abertos de análise de código** (43 altos, 17 médios), e nenhum registro de alerta de verificação de segredos foi retornado na resposta da API capturada. As contagens de scanners diferentes se sobrepõem e não devem ser somadas como quantidade de vulnerabilidades exploráveis distintas. Uma resposta vazia da verificação de segredos não prova que não haja segredos no histórico.

| Severidade | Área | Constatação / status das evidências | Correção ou próxima ação | PR |
|---|---|---|---|---|
| CRÍTICO / ALTO / MÉDIO / BAIXO, atribuído pelo scanner | Alertas de dependências | 26 alertas na linha de base; não foi estabelecido o impacto em todo o repositório nem o encerramento | Examinar novamente os grafos mesclados; fazer triagem privada dos alertas restantes específicos dos manifestos | #1102 substitui o grafo do quiz, não todas as dependências do repositório |
| ALTO / MÉDIO, atribuído pelo scanner | Análise de código | 60 alertas na linha de base; 57 dizem respeito a conteúdo HTML gerado por R/conteúdo de fornecedor | Gerar novamente com uma toolchain de R compatível e executar outro scan; avaliar em privado os registros restantes de primeira parte | Sem rejeição indiscriminada nem correção manual de bibliotecas minificadas |
| Constatação de auditoria de dependência, não uma alegação de exploração | Grafo npm do quiz | Auditoria original: 41 constatações; novo grafo com lock: zero relatados | Instalação limpa, build, lint, testes direcionados e verificação completa no navegador aprovados | #1102 |
| REFORÇO DE SEGURANÇA BAIXO | Escopos do token do workflow existente | O job/de build do SLSA não tinha escopos mínimos explícitos | O job de bloqueio de issues foi limitado à escrita em issues; as permissões padrão do build passaram a ser somente leitura; os escopos de proveniência existentes foram mantidos | #1103 |
| CORREÇÃO DE BAIXA PRIORIDADE / integridade | Saída do workflow de proveniência | A etapa de hash emitia uma chave diferente daquela consumida pelo job | Conectar a `digests` chave emitida e verificar os hashes reais dos arquivos | #1103; os artefatos reais de release ainda precisam de uma decisão |
| Reforço de segurança; nenhuma exploração remota foi estabelecida | Tutorial local de Flask | Comportamento/de entrada,/configuração e depuração eram frágeis; só foi observada a carga de modelos locais confiáveis | Recursos com intervalo/finito e validação explícita dos limites, erros explícitos, caminho determinístico do modelo e inicialização sem modo de depuração | #1100 |
| Aplicabilidade não confirmada | Dependência opcional usada apenas para validação | O intervalo aberto de um aviso histórico gerou uma sinalização adicional; não foi estabelecida a maliciosidade em versões posteriores | Adição removida sem suprimir o aviso; a auditoria do ambiente restaurado relata zero; acompanhamento privado mantido | Nenhuma dependência nova desse experimento foi adicionada por esta revisão |
| Não verificado | Ferramentas de PDF da raiz | A auditoria npm da raiz falhou com "must provide string spec" tanto nas tentativas com o registry configurado quanto nas tentativas diretas | Corrigir/e reproduzir a auditoria/do grafo de ferramentas separadamente; não é um resultado limpo | Acompanhamento dos mantenedores |

Todos os cinco workflows atuais inspecionados já usavam referências de ações por SHA de commit. Nenhum `pull_request_target` uso nem interpolação direta em comandos shell de expressões de eventos não confiáveis foi estabelecido pela revisão limitada do código-fonte. Isso não é uma garantia abrangente contra futuras alterações de workflows ou contra o funcionamento interno de ações de terceiros.

Os relatórios do ambiente isolado final `pip-audit` indicam zero vulnerabilidades conhecidas **após a remoção da dependência opcional usada apenas para validação**. Isso não prova que a execução anterior era segura, não estabelece a proveniência dos artefatos, não audita todas as instalações possíveis por alunos nem substitui a triagem de alertas do GitHub. Recrie ambientes descartáveis de validação antes de continuar o trabalho com dependências não confiáveis.

### Formato do resumo da revisão de segurança

A observação confirmada de reforço de segurança abaixo é de baixa gravidade; não se trata de uma vulnerabilidade explorável recém-demonstrada. Os registros encontrados apenas por scanners permanecem separados desta observação feita no nível do código-fonte.

| # | Severidade | Arquivo | Linhas | Vulnerabilidade | Confiança |
|---|----------|------|-------|---------------|------------|
| 1 | ⚪ BAIXA | `.github/workflows/lock.yml` | 10–11, escopo corrigido | Faltava especificar o escopo mínimo do token; corrigido | 10/10 para a observação de configuração |

O mantenedor selecionou "Corrigir todos os problemas" durante a revisão. As correções de escopo definido acima foram implementadas; a aplicabilidade dos alertas ainda não resolvida, a regeneração de R e a qualificação do ambiente permanecem explicitamente em aberto, em vez de serem apresentadas como vulnerabilidades corrigidas.

## 6. PRs de correção abertos

Cada correção usa um tema de branch separado/e mantém o modelo completo de PR de tradução do repositório, com N/A. O código-fonte do quiz em inglês em `quiz-app/src/assets/translations/en.json` não é uma tradução gerada na raiz. Os arquivos-fonte dos quizzes em outros idiomas não foram editados.

Os estados abaixo são registros atuais, não promessas sobre estados futuros. As evidências completas e limitações restantes estão no corpo de cada PR; o relatório deve ser atualizado, em vez de tratar silenciosamente toda mudança posterior no repositório como parte desta revisão.

<!-- FIX_PR_TABLE -->

| PR | Tema | Estado atual | Validação |
|---|---|---|---|
| [#1096](https://github.com/microsoft/ML-For-Beginners/pull/1096) | Restaurar quatro notebooks iniciais vazios válidos | MESCLADO | Quatro verificações básicas de nbformat/links/e nbconvert |
| [#1097](https://github.com/microsoft/ML-For-Beginners/pull/1097) | Adicionar links aos 26 pares de quizzes em inglês do README | MESCLADO | 52 títulos atuais/IDs; lista de permissões exata, somente de conteúdo |
| [#1098](https://github.com/microsoft/ML-For-Beginners/pull/1098) | Compatibilidade de pandas/e seaborn no clustering | MESCLADO | Duas soluções completas mais gráfico/invariantes dos clusters |
| [#1099](https://github.com/microsoft/ML-For-Beginners/pull/1099) | Corrigir links legados de quizzes nos fontes R em inglês | MESCLADO | 14 arquivos / 22 substituições; 11 títulos de endpoints atuais |
| [#1100](https://github.com/microsoft/ML-For-Beginners/pull/1100) | Entradas de previsão do Flask e configuração local | MESCLADO | 10 testes de regressão com o modelo real |
| [#1101](https://github.com/microsoft/ML-For-Beginners/pull/1101) | Compatibilidade do helper/de séries temporais | MESCLADO | Cinco helpers, três testes direcionados, três soluções completas |
| [#1102](https://github.com/microsoft/ML-For-Beginners/pull/1102) | Alinhamento do runtime/do Vue do quiz/com o build | MESCLADO | Instalação limpa, auditoria, testes/lint/build e varredura completa do DOM |
| [#1103](https://github.com/microsoft/ML-For-Beginners/pull/1103) | Escopos de workflows e saída de proveniência | MESCLADO | Pipeline real de hash Bash e invariantes/de fixação no YAML |
| [#1104](https://github.com/microsoft/ML-For-Beginners/pull/1104) | Precisão dos quizzes introdutórios em inglês | MESCLADO | Somente quatro strings; integridade do quiz/lint/build |

Verificações de resultados principais:

- Quatro arquivos iniciais de zero bytes foram transformados em notebooks válidos, vazios e no formato 4. Todos passaram pelas verificações básicas de nbformat e nbconvert; nenhuma solução concluída nem conjunto de dados externo foi copiado para os exercícios.
- Todos os 52 endpoints avaliados de quizzes em inglês do README retornaram HTTP 200 **e o H1 esperado do quiz**, não apenas um fallback da SPA. O acompanhamento dos fontes R corrigiu 22 substituições em 14 arquivos e verificou todos os 11 títulos distintos dos endpoints; não afirmou que o R tivesse sido executado.
- As duas soluções de clustering foram executadas após correções para correlação numérica, seaborn moderno e tipos de célula. Foram verificados dez valores não crescentes para o método do cotovelo e a atribuição completa a três clusters.
- Todos os cinco helpers/de carregamento de séries temporais mantiveram os valores horários exatos e os invariantes dos tensores, inclusive com vários horizontes. As três soluções completas passaram; as limitações existentes dos filtros de avisos de nomes de recursos/e covariância/estão registradas em #1101.
- A varredura final do DOM de produção dos quizzes concluiu os 52 quizzes em inglês, 156 cliques em respostas corretas, 52 verificações de feedback de respostas incorretas, um quiz em cada um dos sete idiomas, redefinições de rota, inicialização direta no idioma francês, fallback de idioma com chaves herdadas e renderização de rota desconhecida. A implantação em subdiretório também exibiu conteúdo em francês com a base correta do roteador e dos/recursos.
- A correção posterior de precisão dos quizzes, com quatro strings, passou nos testes de integridade, lint e build. Não se deve afirmar incorretamente que a varredura anterior dos 52 quizzes no navegador ocorreu após essas alterações posteriores de texto.

## 7. Decisões e acompanhamentos para os mantenedores humanos

Esta revisão não encerrou issues silenciosamente, não excluiu branches de outros contribuidores, não alterou autoria/ou licenciamento nem editou traduções geradas manualmente. Os itens restantes são limitações reais de validação/e responsabilidade, não alegações de que um pré-requisito ausente seja necessariamente um defeito no código.

A próxima qualificação deve usar uma única revisão combinada, após a incorporação das correções aprovadas. Não calcule um novo total totalmente aprovado somando execuções de branches, ambientes, conjuntos de dados e políticas de execução diferentes.

| Decisão / trabalho | Resultado necessário |
|---|---|
| Modelagem de classificação | Revisar #1069/#1070 em conjunto, regenerar o CSV de origem desbalanceado, executar novamente Python e R e avaliar as métricas de validação |
| Semântica de ARIMA | Revisar #1072 após #1101; testar horizontes 1/e 3 e os gráficos; encerrar a alternativa incorreta de alvo extra somente após acordo |
| Migração de aprendizado por reforço | Consolidar #1087/#1082, inspecionar a renderização em desktop, documentar o desempenho de aprendizado não determinístico; considerar #1088 separadamente |
| Exercício de tradução | Escolher um serviço opcional compatível/como dependência após revisão privada das dependências e tratamento de limite de requisições; consolidar #1071/#1062 |
| Toolchain de R | Disponibilizar R 4.x, pacotes CRAN e um kernel de Jupyter para R; executar nove notebooks R e renderizar todos os nove fontes Rmd |
| HTML gerado por R | Gerar novamente e executar outro scan; manter em privado as evidências de aplicabilidade dos scanners |
| Conjuntos de dados de hotéis | Obter os dados conforme os termos, gerar os arquivos filtrados necessários e, em seguida, executar todas as etapas de análise de avaliações de hotéis |
| Links para recursos/internos ausentes | Revisar #1048, aplicar #a correção em linha de 1057 e selecionar os recursos externos restantes listados no apêndice |
| Estrutura da avaliação | Decidir se a depuração é avaliada; conciliar 25 lições numeradas + textos complementares com a apresentação de 26 avaliações; sincronizar intencionalmente os fontes de quizzes localizados |
| Release/Ferramentas de PDF | Substituir os artefatos fictícios do SLSA por artefatos reais ou remover o modelo não utilizado; reproduzir a auditoria/do build de PDF da raiz antes de afirmar que há suporte |
| Política de merge | Manter a proibição atual ou habilitar explicitamente o auto-merge por meio da política normal do repositório; nunca contornar a política |
| Completude do conteúdo | Concluir a revisão independente de gráficos/texto/autoria/disponibilidade de Python e R; verificações de marcadores estruturais e execução não certificam todas as explicações |

### CI sugerida, não implementada nem mesclada

Propor um PR separado para um/workflow semanal de qualificação em `pull_request` com agendamento semanal, permissões padrão somente leitura, ações fixadas por SHA, concorrência limitada/limites de tempo e evidências de falha carregadas como artefatos. Ele deve executar a instalação limpa do quiz,/os testes,/o lint,/o build e as verificações de recursos gerados, verificações de links, soluções completas em Python via nbconvert e notebooks R/e Rmd em um job configurado com R 4.x.

Classifique separadamente os marcadores dos notebooks iniciais e as soluções concluídas. Explique explicitamente os requisitos de conjuntos de dados externos e use fixtures em cache permitidos ou jobs dedicados com acesso aos dados; nunca fabrique um resultado aprovado pulando células de código com falha, suprimindo avisos globalmente ou usando silenciosamente um conjunto de dados diferente. Mantenha credenciais e conjuntos de dados com acesso restrito fora da execução de PRs de forks. Este workflow abrangente é apenas uma proposta; #1103 altera dois workflows existentes, não este novo controle proposto.

## Apêndice de evidências e dependências

As evidências legíveis por máquina são mantidas em artefatos privados da sessão: inventário da linha de base, resultados de todos os 51 notebooks,/tempos,/logs, resultados extraídos de links, resultados finais do navegador, execuções de PRs candidatos, verificações de hashes de workflows, versões de dependências,/resultados desatualizados e IDs das revisões enviadas. O JSON bruto dos alertas de segurança, as notas de avisos privados e os dados de corpus baixados **não estão** incluídos neste relatório.

As seções geradas abaixo expõem apenas evidências não confidenciais de execução,/dependências e/links. Uma verificação bloqueada ou com falha é mantida intencionalmente, em vez de ser substituída por um resumo que aparente sucesso.

<!-- GENERATED_EVIDENCE -->

### A. Inventário de dependências e decisões de versões

As importações Python abaixo são mapeadas para distribuições quando aplicável. Módulos da biblioteca padrão e locais do repositório são separados; um inventário lexical de importações não consegue descobrir todas as dependências que podem ser carregadas dinamicamente. As versões instaladas descrevem o ambiente isolado da revisão, não um arquivo de lock universal e versionado.

O inventário de dependências [legível por máquina](../../REVIEW_DEPENDENCIES.json) inclui mapeamentos de importações por fonte,/mapeamentos de pacotes R e todas as entradas dos dois arquivos de lock do npm, (sem credenciais do registry,/URLs,)manifestos diretos, requisitos e o ambiente isolado de validação. Os valores SHA-256 dos arquivos de lock vinculam esse inventário aos arquivos inspecionados.

| Importação de nível raiz | Distribuição / versão instalada | Arquivos-fonte |
|---|---|---|
| `IPython` | ipython 9.19.1 | 4 |
| `PIL` | Pillow 13.0.0 | 2 |
| `ast` | Biblioteca padrão do Python | 1 |
| `collections` | Biblioteca padrão do Python | 5 |
| `common` | módulo local do repositório | 4 |
| `cv2` | opencv-python 5.1.0.95 | 2 |
| `datetime` | Biblioteca padrão do Python | 5 |
| `flask` | Flask 3.1.3 | 1 |
| `gym` | gym 0.26.2 | 1 |
| `imblearn` | imbalanced-learn 0.14.2 | 1 |
| `math` | Biblioteca padrão do Python | 8 |
| `matplotlib` | matplotlib 3.11.2 | 21 |
| `nltk` | nltk 3.10.4 | 1 |
| `numpy` | numpy 2.4.6 | 26 |
| `os` | Biblioteca padrão do Python | 13 |
| `pandas` | pandas 3.1.2 | 32 |
| `pickle` | Biblioteca padrão do Python | 2 |
| `random` | Biblioteca padrão do Python | 8 |
| `rlboard` | módulo local do repositório | 2 |
| `seaborn` | seaborn 0.13.2 | 6 |
| `skl2onnx` | skl2onnx 1.20.0 | 1 |
| `sklearn` | scikit-learn 1.9.1 | 12 |
| `statsmodels` | statsmodels 0.15.0 | 1 |
| `sys` | Biblioteca padrão do Python | 7 |
| `textblob` | textblob 0.20.1 | 2 |
| `time` | Biblioteca padrão do Python | 3 |
| `torch` | torch 2.15.0 | 1 |
| `warnings` | Biblioteca padrão do Python | 4 |
| `zipfile` | Biblioteca padrão do Python | 4 |

O único arquivo de requisitos do Python rastreado encontrado no escopo é `3-Web-App/1-Web-App/solution/web-app/requirements.txt`: `scikit-learn`, `pandas`, `numpy`, `flask`, todos sem versão fixada. Outras lições dependem de instruções/de importação, em vez de um arquivo de bloqueio compartilhado completo.

**Inventário de pacotes diretos do R:** `cluster`, `corrplot`, `factoextra`, `here`, `lubridate`, `pacman`, `patchwork`, `rmd2jupyter`, `themis`, `tidymodels`, `tidyverse`. Versões/e o status de desatualização não foram verificados sem o R; os pacotes transitivos instalados por esses metapacotes não têm versões fixadas individualmente aqui.

| manifesto npm | Dependência direta | Intervalo declarado |
|---|---|---|
| `package.json` (devDependencies) | `docsify-to-pdf` | `0.0.5` |
| `quiz-app/package.json` (dependencies) | `vue` | `^3.5.45` |
| `quiz-app/package.json` (dependencies) | `vue-i18n` | `^11.4.25` |
| `quiz-app/package.json` (dependencies) | `vue-router` | `^4.6.5` |
| `quiz-app/package.json` (devDependencies) | `@eslint/js` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `@vitejs/plugin-vue` | `^6.1.1` |
| `quiz-app/package.json` (devDependencies) | `@vue/compiler-sfc` | `^3.5.45` |
| `quiz-app/package.json` (devDependencies) | `eslint` | `^9.39.0` |
| `quiz-app/package.json` (devDependencies) | `eslint-plugin-vue` | `^10.4.0` |
| `quiz-app/package.json` (devDependencies) | `vite` | `^8.4.1` |
| `quiz-app/package.json` (devDependencies) | `vue-eslint-parser` | `^10.0.0` |

Foram inventariados os arquivos de bloqueio da raiz e do quiz. O manifesto PDF da raiz declara docsify-to-pdf 0.0.5; o registro também informou que 0.0.5 é a versão mais recente, o que não comprova que seu grafo transitivo ou a execução de PDF sejam seguros. A falha na auditoria continua sem solução.

| Dependência do quiz informada por npm outdated | Atual | Desejada | Mais recente no registro |
|---|---|---|---|
| `@eslint/js` | 9.39.5 | 9.39.5 | 10.0.1 |
| `@vue/compiler-sfc` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `eslint` | 9.39.5 | 9.39.5 | 10.16.0 |
| `vue` | 3.5.46 | 3.5.46 | 3.6.0-rc.17 |
| `vue-i18n` | 11.4.25 | 11.4.25 | 12.0.0-alpha.16 |
| `vue-router` | 4.6.5 | 4.6.5 | 5.6.1 |

Vue/O compilador 3.6 RC e o Vue I18n 12 alpha não foram adotados. Router 5 e ESLint 10 são candidatos a versões principais adicionais; não foram atualizados silenciosamente nem apresentados como testados pela validação com Router 4 / e ESLint 9. Todos os intervalos declarados existentes foram satisfeitos. O único pacote Python instalado apontado como desatualizado foi mpmath 1.3.0, em comparação com 1.4.1; a versão instalada do SymPy exige `mpmath>=1.1.0,<1.4`, portanto uma atualização às cegas violaria essa restrição.

**Interfaces obsoletas/removidas reproduzidas:** sklearn `multi_class`; frequência horária do pandas `H` e `as_matrix`; NumPy `np.float`; tipos mistos `corr`; seaborn `FacetGrid(size=...)` e posicional `lineplot`; TextBlob `translate`; reset legado do Gym/step/renderização. Nenhuma chamada `mean_squared_error(squared=...)` foi encontrada nas fontes inspecionadas de séries temporais em inglês, portanto nenhuma substituição especulativa foi feita.

**Dependências/de CDN do navegador:** O Docsify 4.13.1 foi observado em tempo de execução. O HTML de cuisine faz referência ao ONNX Runtime Web 1.9.0. O aplicativo real do navegador carregou esse runtime/do modelo, rejeitou uma seleção vazia e retornou japanese para molho de soja, correspondendo à inferência nativa do ONNX. Essas verificações rápidas não comprovam todas as combinações, a precisão, a integridade da CDN ou o suporte a versões futuras do navegador.

### B. Registro de execução original dos notebooks

Estes são os resultados da linha de base original, não totais atualizados após correções independentes. As durações são medidas por processo de cada notebook, não são somáveis como tempo total decorrido.

| Notebook | Resultado da linha de base | Segundos |
|---|---|---|
| `2-Regression/1-Tools/notebook.ipynb` | falhou | 4.4 |
| `2-Regression/1-Tools/solution/R/lesson_1-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/1-Tools/solution/notebook.ipynb` | aprovado | 22.9 |
| `2-Regression/2-Data/notebook.ipynb` | aprovado | 5.0 |
| `2-Regression/2-Data/solution/R/lesson_2-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/2-Data/solution/notebook.ipynb` | aprovado | 13.7 |
| `2-Regression/3-Linear/notebook.ipynb` | aprovado | 7.4 |
| `2-Regression/3-Linear/solution/R/lesson_3-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/3-Linear/solution/notebook.ipynb` | aprovado | 10.5 |
| `2-Regression/4-Logistic/notebook.ipynb` | aprovado | 5.5 |
| `2-Regression/4-Logistic/solution/R/lesson_4-R.ipynb` | bloqueado — R indisponível | - |
| `2-Regression/4-Logistic/solution/notebook.ipynb` | aprovado | 33.1 |
| `3-Web-App/1-Web-App/notebook.ipynb` | falhou | 2.8 |
| `3-Web-App/1-Web-App/solution/notebook.ipynb` | aprovado | 9.9 |
| `4-Classification/1-Introduction/notebook.ipynb` | aprovado | 4.5 |
| `4-Classification/1-Introduction/solution/R/lesson_10-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/1-Introduction/solution/notebook.ipynb` | aprovado | 27.8 |
| `4-Classification/2-Classifiers-1/notebook.ipynb` | aprovado | 4.6 |
| `4-Classification/2-Classifiers-1/solution/R/lesson_11-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/2-Classifiers-1/solution/notebook.ipynb` | falhou | 9.5 |
| `4-Classification/3-Classifiers-2/notebook.ipynb` | aprovado | 5.3 |
| `4-Classification/3-Classifiers-2/solution/R/lesson_12-R.ipynb` | bloqueado — R indisponível | - |
| `4-Classification/3-Classifiers-2/solution/notebook.ipynb` | aprovado | 17.5 |
| `4-Classification/4-Applied/notebook.ipynb` | aprovado | 4.9 |
| `4-Classification/4-Applied/solution/notebook.ipynb` | aprovado | 17.0 |
| `5-Clustering/1-Visualize/notebook.ipynb` | aprovado | 4.7 |
| `5-Clustering/1-Visualize/solution/R/lesson_14-R.ipynb` | bloqueado — R indisponível | - |
| `5-Clustering/1-Visualize/solution/notebook.ipynb` | falhou | 11.9 |
| `5-Clustering/2-K-Means/notebook.ipynb` | aprovado | 15.7 |
| `5-Clustering/2-K-Means/solution/R/lesson_15-R.ipynb` | bloqueado — R indisponível | - |
| `5-Clustering/2-K-Means/solution/notebook.ipynb` | falhou | 32.1 |
| `5-Clustering/2-K-Means/solution/tester.ipynb` | falhou | 30.9 |
| `6-NLP/3-Translation-Sentiment/solution/notebook.ipynb` | falhou | 28.7 |
| `6-NLP/4-Hotel-Reviews-1/notebook.ipynb` | falhou | 8.0 |
| `6-NLP/4-Hotel-Reviews-1/solution/notebook.ipynb` | falhou | 17.6 |
| `6-NLP/5-Hotel-Reviews-2/notebook.ipynb` | falhou | 6.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/1-notebook.ipynb` | falhou | 9.4 |
| `6-NLP/5-Hotel-Reviews-2/solution/2-notebook.ipynb` | falhou | 7.9 |
| `6-NLP/5-Hotel-Reviews-2/solution/3-notebook.ipynb` | falhou | 10.5 |
| `7-TimeSeries/1-Introduction/solution/notebook.ipynb` | falhou | 7.0 |
| `7-TimeSeries/1-Introduction/working/notebook.ipynb` | aprovado | 4.6 |
| `7-TimeSeries/2-ARIMA/solution/notebook.ipynb` | falhou | 12.3 |
| `7-TimeSeries/2-ARIMA/working/notebook.ipynb` | aprovado | 6.2 |
| `7-TimeSeries/3-SVR/solution/notebook.ipynb` | falhou | 9.6 |
| `7-TimeSeries/3-SVR/working/notebook.ipynb` | falhou | 10.1 |
| `8-Reinforcement/1-QLearning/notebook.ipynb` | falhou | 7.7 |
| `8-Reinforcement/1-QLearning/solution/assignment-solution.ipynb` | falhou | 7.5 |
| `8-Reinforcement/1-QLearning/solution/notebook.ipynb` | falhou | 6.6 |
| `8-Reinforcement/2-Gym/notebook.ipynb` | falhou | 5.1 |
| `8-Reinforcement/2-Gym/solution/notebook.ipynb` | falhou | 41.7 |
| `PyTorch_Fundamentals.ipynb` | aprovado | 18.6 |

As nove fontes Rmd também foram inventariadas, mas não renderizadas. Erros brutos, avisos e cópias executadas permanecem privados. Alguns notebooks originais suprimem avisos internamente, portanto a captura de avisos não é exaustiva. Os avisos do loop de eventos do Jupyter no Windows/e os avisos não fatais dos modelos não foram reclassificados como correção bem-sucedida de obsolescências.

### C. Destinos externos que retornam 404/410 na linha de base

O status HTTP é um retrato do momento, não uma prova de desativação permanente. Os URLs são apresentados como código para que este apêndice de evidências não exiba destinos sabidamente inválidos como links de aprendizagem recomendados. Onze destinos desativados de quizzes de R foram substituídos em #1099; os destinos restantes da linha de base ainda precisam de curadoria e/revalidação.

| Status | Destino original |
|---|---|
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/stargazers/` |
| 404 | `https://GitHub.com/microsoft/ML-For-Beginners/watchers/` |
| 404 | `https://ai.inqline.com/machine-learning-for-marketing-customer-segmentation/` |
| 404 | `https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.680.1195&rep=rep1&type=pdf` |
| 404 | `https://code.visualstudio.com/learn/educators/installers?WT.mc_id=academic-77952-leestott` |
| 404 | `https://github.com/abhinavsagar/machine-learning-deployment` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2-R.ipynb` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/2-Regression/2-Data/solution/lesson_2.html` |
| 404 | `https://github.com/microsoft/ML-For-Beginners/blob/main/4-Classification/1-Introduction/solution/lesson_10-R.ipynb` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/14/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/15/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/19/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/20/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/21/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/23/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/24/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/27/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/28/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/29/` |
| 404 | `https://gray-sand-07a10f403.1.azurestaticapps.net/quiz/30/` |
| 404 | `https://link.springer.com/referenceworkentry/10.1007%2F978-0-387-30164-8_124` |
| 404 | `https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Series.ravel.html` |
| 404 | `https://skirmer.github.io/presentations/functions_with_r.html` |
| 404 | `https://towardsdatascience.com/country-wise-visual-analysis-of-music-taste-using-spotify-api-seaborn-in-python-77f5b749b421` |
| 404 | `https://towardsdatascience.com/rendering-openai-gym-envs-on-binder-and-google-colab-536f99391cc7` |
| 404 | `https://www.clips.uantwerpen.be/conll2000/chunking/` |
| 404 | `https://www.kaggle.com/NUFORC/ufo-sightings` |
| 404 | `https://www.kaggle.com/ankandash/pca-k-means-clustering-hierarchical-clustering` |
| 404 | `https://www.twitter.com/cassiebreviu` |

Quatro referências internas ausentes eram os dois caminhos de imagem dos notebooks R de regressão (`../images/slope.png`, `../images/calculation.png`) e a ausência de `https://` na URL do janitor no notebook R e no Rmd. #1048 abrange esses caminhos e outros relacionados a lições anteriores; isso não foi tratado como já mesclado.

### D. Famílias de comandos reproduzíveis e limitações

Os scripts de sessão mantidos registram os argumentos exatos e a preparação de cópias descartáveis. A seguir estão famílias de comandos, não uma afirmação de que todas as invocações opcionais foram bem-sucedidas.

```powershell
# In quiz-app, Node >=22.12
npm ci --no-fund --no-audit --fetch-retries=0 --fetch-timeout=20000
npm test
npm run lint
npm run build
npm audit --json
$env:BUILD_KIND='html'; $env:BUILD_ENTRY='dist/index.html'
node --test ..\.github\tests\build-output.test.mjs
# In a disposable lesson copy with the review Python/kernel and required data:
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 notebook.ipynb
# Larger RL budgets were 1200 seconds per cell / 1800 seconds per notebook.
```

Os comandos do quiz acima foram bem-sucedidos no novo grafo; o teste de ativos de produção foi bem-sucedido duas vezes. A `/ml-test/` compilação documentada com caminho base e a rota do navegador também foram bem-sucedidas. O antigo harness de proxy congelado do PR-1089 não é um teste genérico do Vite e não foi apresentado como tendo sido aprovado pela nova aplicação.

Classificação dos candidatos/execuções de reforço usaram cópias descartáveis. Comandos de instalação foram excluídos para evitar modificar o ambiente de validação compartilhado; as células de importação com instalação mista/mantiveram suas importações. Os loops de treinamento não foram encurtados. A falha inicial do Gym por importação ignorada e o tempo limite do Q-learning com orçamento curto eram problemas de orçamento do harness; os resultados finais das execuções completas são registrados separadamente, não apagados./não apagados.

A solução de análise de sentimentos foi posteriormente aprovada nas seis células após a preparação local do livro 1342, de domínio público, do Project Gutenberg e a instalação do recurso do NLTK. `punkt_tab` Esse fixture local não foi enviado e é distinto de uma solicitação bem-sucedida a um serviço externo de tradução, que teve a taxa limitada.

A auditoria do npm na raiz falhou; a renderização do R/execuções do kernel, compilação do contêiner, soluções completas de avaliações de hotéis e uma única nova execução unificada de todo o conteúdo após as correções continuam incompletas. Essas lacunas impedem uma declaração abrangente de que tudo está aprovado ou de que todos os problemas de segurança foram corrigidos.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido usando o serviço de tradução por IA [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, por favor, esteja ciente de que traduções automatizadas podem conter erros ou imprecisões. O documento original em seu idioma nativo deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas decorrentes do uso desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->