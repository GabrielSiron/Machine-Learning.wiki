Olá. Nessa página, minha intenção é introduzir a teoria do algoritmo KNN para classificação. Alguns códigos desse diretório foram implementados usando KNN. até o momento em que escrevo esse artigo, nenhum deles usa um módulo pronto (como o sklearn) para a implementação do algoritmo.

# KNN - Explicação

KNN é um algoritmo de [aprendizagem supervisionada](https://lamfo-unb.github.io/2017/07/27/tres-tipos-am/) usado tanto para classificação tanto para regressão linear. "KNN" significa "K-nearest neighbors", ou "K vizinhos mais próximos". Através de uma métrica, ele determinará a distância entre dois dados (uma amostra não-rotulada, ou seja, não classificada, e um dado com rótulo). Quando esse cálculo é realizado com uma base de testes ampla, ou seja, com vários dados rotulados sendo comparados a uma amostra não-rotulada, vários valores de distância serão determinados. O que o algoritmo faz é pegar os *k* valores menores de distância. Após essa pré-seleção, há uma votação (lembre que os dados de comparação são rotulados). Nessa votação, a classe (ou rotulo) que mais aparecer determina o rótulo da amostra não rotulada. Vamos ver isso na prática!

Suponhamos o seguinte problema: um hospital tem muitos pacientes para tratar e, nesse cenário de pandemia (por conta do covid-19, vulgarmente conhecido como coronavirus), seria muito valioso conseguir isolar pacientes com sintomas de covid-19, para que não tivessem contato com os outros pacientes. Então, com base nos sintomas dos pacientes, um algoritmo KNN deve ser capaz de dizer se alguém tem covid-19 ou não (ou seja, deve rotular a amostra de dados, que, nesse caso, é composta pelos sintomas). De acordo com a OMS, os sintomas são:

* Febre;
* tosse seca;
* cansaço; 
* falta de ar;
* perda de fala ou movimento;
* dor ou pressão no peito;

Um algoritmo KNN receberia esses dados de um paciente e compararia com alguns dados prévios, já rotulados. Essa comparação é feita através da determinação da *distância* entre os dados

Poderiamos ter uma base de dados mais ou menos assim:

*          [Febre (°C), tosse seca, cansaço, falta de ar, perda de fala, dor no peito]
* `dado 1`: 38.9,       sim,        sim,     sim,         sim,           nao -> Paciente com covid-19 
* `dado 2`: 39.5,       sim,        sim,     sim,         sim,           nao -> Paciente com covid-19
* `dado 3`: 38.5,       sim,        nao,     sim,         sim,           nao -> Paciente com covid-19
* `dado 4`: 35.9,       nao,        sim,     nao,         nao,           nao -> Paciente não infectado
* `dado 5`: 36.5,       nao,        nao,     sim,         nao,           nao -> Paciente não infectado
* ...
* `dado n`: 

Nossa base de dados, ou *dataset*, deve possuir, no nosso caso, dois subconjuntos: um com os dados de pacientes infectados, e um grupo de controle. Agora, vamos entender como o programa irá calcular a distância entre dois dados.

# Distância Euclidiana

Existem algumas distâncias que podem ser utilizadas para a construção do KNN, como a distância Manhattam. No entanto, a distância euclidiana é a mais comum. Vamos entendê-la

 ![Fórmula da distância euclidiana entre duas amostras](https://minerandodados.com.br/wp-content/uploads/2019/12/image-50.png)

*x* e *y* são as amostras comparadas (x é a amostra não rotulada e y, a rotulada). Cada sub-índice de *x* ou *y* representa um atributo interno do conjunto de dados (no exemplo do covid-19, um atributo poderia ter a temperatura do paciente).Essas respostas podem ser binárias, como um verdadeiro ou falso, ou podem flutuar entre o mínimo e o máximo. Isso depende da sua implementação. Uma amostra pode ter *n* sub-índices. Como podemos perceber na fórmula, os quadrados das diferenças entre os atributos de x e y vão sendo somados e, após as somas, retira-se a raiz quadrada do total. A fórmula de baskara é um caso especial do calculo da distância euclidiana. Se n = 2 (ou seja, o plano de projeção do KNN é bidimensional), é como se estivéssemos calculando o comprimento dos catetos de um triangulo retângulo para, assim, determinar a sua *hipotenusa*, representando, aqui, a distância euclidiana. Observe a imagem a seguir para entender melhor o que estou dizendo:

![Distância euclidiana e Teorema de pitágoras](https://i.stack.imgur.com/02oMO.png)

Percebeu?

Também, para qualquer valor de n > 3, é impossível visualizar graficamente a distância (pois ela se estenderia por mais de 3 dimensões, o que dá erro no nosso cérebro).

Continuando, o nosso algoritmo KNN fará o cálculo da distância euclidiana para todos os dados de treinamento do seu dataset. Com os resultados em mãos, ele determinará *quais conjuntos estão mais próximos da amostra coletada e, então, determinará o rótulo da amostra*. Mas, como? É simples. Como dito anteriormente, mas não custa repetir, agora com as distâncias em mãos, separa-se os k-vizinhos mais próximos da amostra (e isso dá nome ao algoritmo). Com esses k-itens, ele fará uma votação majoritária: acessando os rótulos de cada item, ele verificará qual rótulo aparece mais vezes nesse grupo com k-itens. Esse rótulo mais reincidente definirá a classificação da amostra, antes não rotulada. 

![KNN](https://miro.medium.com/max/1400/0*jqxx3-dJqFjXD6FA)

Ex: Para uma amostra qualquer (representada pela bolinha vermelha), calcula-se a distância em relação aos outros dados, já rotulados (entre roxo ou amarelo). Determina-se os K-vizinhos mais próximos e o rótulo que mais aparecer determinará a nova classificação. Observe, também, que o valor escolhido para o K pode ser determinante na classificação (para k = 3, bolinha é roxa e, para k = 6, bolinha é amarela). Uma amostra pode ter classificações distintas apenas variando-se o K, fato esse que pode deixar seu programa mais (ou menos) preciso. 

Também é importante escolher um K ímpar, para evitar empates. É claro que isso só faz sentido quando há apenas duas classes possíveis para os rótulos, pois qualquer valor maior que 2 pode resultar num empate com K ímpar (suponho k = 3 e 3 classes de rótulos [roxo, amarelo e azul, por exemplo], cada rótulo pode ter um representante entre os K mais próximos e resultar catastroficamente num empate. Mas, e aí, como determinar K?

Geralmente se uma uma fórmula onde k = n^(1/2), onde n é a quantidade de dados do seu dataset. Contudo, isso pode não funcionar bem para você. O jeito pe testar vários valores de k e ver qual deles se encaixa melhor na sua situação.