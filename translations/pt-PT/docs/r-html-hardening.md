# Proteção do HTML das aulas de R gerado

Os ficheiros incluídos no repositório `lesson_1.html`, `lesson_2.html`, `lesson_4.html`, `lesson_11.html`,
e `lesson_12.html` incorporam o Bootstrap 3.3.5 e o jQuery UI 1.11.4 (lições 1–2) ou
1.13.2 (lições 4, 11–12). Estas são correções locais e específicas dos componentes de terceiros, não uma
atualização da biblioteca a montante. Os avisos de licença existentes são mantidos.

Depois de gerar qualquer um dos respetivos `.Rmd` ficheiros com `rmarkdown::render`, execute
estes comandos a partir da raiz do repositório (Node.js 18 ou posterior):

```powershell
node .github\scripts\harden-r-html.cjs
node .github\scripts\harden-r-html.cjs --check
node --test .github\tests\r-html-hardening.test.cjs
git diff --check
```

O comando processa os cinco caminhos explícitos enumerados no script. Preserva
as terminações de linha, o conteúdo das lições, os estilos, a navegação e a carga útil
do código-fonte incorporado para transferência. A aplicação repetida não faz alterações. Valida todos os dados de entrada antes
de escrever, rejeita código Bootstrap inesperado ou padrões de patch de UI em falta/ou duplicados,
e termina com erro em vez de ignorar silenciosamente um pacote de terceiros alterado.
Quando as ferramentas de geração alterarem estes pacotes, reveja o novo código antes de atualizar
o hash esperado ou os padrões de patch. A impressão digital SHA-256 do Bootstrap é verificada
após normalizar CRLF para LF, pelo que funcionam tanto as terminações de linha da geração como as do checkout.

## Política de patches locais

- Os separadores do UI escapam as barras invertidas **antes** da pontuação. O agrupamento de botões de opção do UI legado
  compara literalmente os nomes DOM, em vez de os interpolar em seletores,
  mantendo o âmbito existente com e sem formulário.
- Os alvos de alertas, carrosséis, painéis recolhíveis, menus pendentes, modais e separadores do Bootstrap utilizam
  consultas apenas por seletor, em vez da construção de cadeias jQuery capazes de conter HTML.
  Os separadores continuam a aceitar alvos DOM/jQuery existentes.
- As/janelas de visualização de popovers e os alvos de affix tratam as cadeias de caracteres como seletores, mantendo
  os alvos DOM, jQuery e window predefinidos. Os callbacks da janela de visualização continuam a ser executados
  uma vez com o contexto e o argumento originais; os resultados em cadeia de caracteres utilizam também consultas apenas por
  seletor.
- O posicionamento do UI legado trata os alvos em cadeia de caracteres `of` como seletores, à semelhança da
  versão mais recente do UI incluída. Ambas as versões do UI também utilizam consultas apenas por seletor para
  contentores em cadeia de caracteres `within` e preservam os contentores element, window e document.
  O posicionamento legado utiliza deslocamentos nulos para os contentores window e/document,
  evitando uma chamada jQuery exclusiva para elementos `offset()` nesses objetos.
- Os títulos das tooltips e das popovers/e o conteúdo são **apenas texto**, incluindo valores
  provenientes de atributos DOM ou de callbacks, mesmo quando `html: true` ou `data-html="true"`
  é fornecido. A marcação é apresentada literalmente. A construção predefinida do modelo de tooltip/e de popover do Bootstrap
  é mantida; os modelos personalizados continuam a ser código fidedigno.

Estas são alterações de defesa em profundidade para as sete ocorrências de escape incompleto e as trinta
ocorrências de gravidade elevada relacionadas com o tratamento do DOM pelo Bootstrap, além de doze ocorrências de gravidade média relativas a
janelas de visualização, affix e posicionamento legado. O tratamento estreitamente relacionado dos `within`
contentores também é reforçado. Não foi confirmado nenhum caminho de entrada controlado por um atacante
nestas páginas estáticas. O tratamento do UI moderno já protegido `of` e a
navegação de localização limitada a fragmentos não são alterados; os respetivos oito alertas parecem ser
falsos positivos, não motivos para remover código de proteção. A aprovação nestas verificações
não comprova a resolução dos alertas do CodeQL; volte a executar o CodeQL para confirmar isso
separadamente. Este comando não ignora quaisquer alertas.

## Validação

Os testes Node sem dependências verificam a sintaxe do JavaScript em linha efetivo e comparam
o conteúdo não pertencente a componentes de terceiros com o Git, `HEAD`além de verificarem a aplicação repetida e a rejeição de
dados de entrada inesperados. Se o Chrome ou o Edge estiver instalado, também executam os **scripts efetivos
dos componentes de terceiros incorporados** no Chromium sem interface gráfica: cadeias perigosas, nomes de
seletor/de botões de opção, navegação normal para alvos, índice flutuante, políticas de texto de
tooltips e/popovers, callbacks da janela de visualização, opções de affix, alvos de posicionamento
e contentores,/bem como a carga útil do nome de ficheiro da transferência do código-fonte./da carga útil.

Os testes detetam instalações padrão do Chrome no Windows/ou do Edge, ou utilizam o caminho do executável
indicado em `R_HTML_BROWSER`. Os testes do navegador são explicitamente ignorados se não for encontrado nenhum;
um teste ignorado não constitui validação no navegador. Os ambientes de teste do navegador e os perfis isolados são
criados em `.github\tests` e removidos posteriormente. O executor exige um relatório do navegador concluído no prazo de 40 segundos e termina apenas os processos que utilizam
o respetivo perfil isolado, pelo que os processos em segundo plano do navegador
de tratamento de falhas não podem manter/o teste à espera indefinidamente. O conjunto de testes não executa
R, a geração de documentos R Markdown nem o CodeQL;
nenhum deles é invocado por este conjunto.

---

<!-- CO-OP TRANSLATOR DISCLAIMER START -->
**Aviso Legal**:
Este documento foi traduzido utilizando o serviço de tradução automática [Co-op Translator](https://github.com/Azure/co-op-translator). Embora nos esforcemos pela precisão, esteja ciente de que traduções automáticas podem conter erros ou imprecisões. O documento original na sua língua nativa deve ser considerado a fonte autorizada. Para informações críticas, recomenda-se tradução profissional humana. Não nos responsabilizamos por quaisquer mal-entendidos ou interpretações incorretas resultantes da utilização desta tradução.
<!-- CO-OP TRANSLATOR DISCLAIMER END -->