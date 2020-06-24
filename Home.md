Olá. Nesse primeiro artigo, minha intenção é desenvolver um algoritmo simples de KNN para classificação. Então, vamos à teoria!

# KNN - Explicação

KNN é um algoritmo de classificação (não só de classificação, mas vamos abstrair isso por enquanto). O que isso quer dizer? Quer dizer que, dada uma amostra de dados, o KNN rotula essa amostra. Mais uma vez: o que isso significa? Vamos explicar mais profundamente.

Suponhamos o seguinte problema: um hospital tem muitos pacientes para tratar e, nesse cenário de pandemia (por conta do covid-19, vulgarmente conhecido como coronavirus), seria muito valioso conseguir isolar pacientes com sintomas de covid-19, para que não tivessem contato com os outros pacientes. Então, com base nos sintomas dos pacientes, um algoritmo KNN deve ser capaz de dizer se alguém tem covid-19 ou não (ou seja, deve rotular a amostra de dados, que, nesse caso, são os sintomas). De acordo com a OMS, os sintomas são:

* Febre;
* tosse seca;
* cansaço; 
* falta de ar;
* perda de fala ou movimento;
* dor ou pressão no peito;

Um algoritmo KNN receberia esses dados de um paciente e compararia com alguns dados prévios, já rotulados. Essa comparação é feita através da determinação da *distância* entre os dados

# Distância Euclidiana

Existem algumas distâncias que podem ser utilizadas para a construção do KNN, como a distância Manhattam. No entanto, a distância euclidiana é a mais comum. Vamos entendê-la

 ![Fórmula da distância euclidiana entre duas amostras](https://minerandodados.com.br/wp-content/uploads/2019/12/image-50.png)

*x* e *y* são as amostras comparadas. É importante ter em mente que o rótulo de uma das amostras é conhecido previamente. Isso significa que você abastecerá seu *dataset* (ou seu conjunto de dados) com amostras que já se sabe a classificação, justamente para ter com o que comparar amostras não rotuladas. Cada sub-índice de *x* ou *y* representam atributos internos. No caso do pré-diagnóstico de covid, os atributos são as respostas para "tem tosse seca?", "sente falta de ar?" etc.. Essas respostas podem ser binárias, como um verdadeiro ou falso, ou podem flutuar entre o mínimo e o máximo. Isso depende da sua implementação. Uma amostra pode ter *n* sub-índices. Vamos trabalhar com os 6 atributos listados anteriormente (os sintomas). Como podemos perceber na fórmula, os quadrados das diferenças entre os atributos de x e y vão sendo somados e, após as somas, retira-se a raiz quadrada do total. Essa fórmula é uma versão n-dimensional de uma fórmula mais conhecida (a fórmula de baskara!). Se n = 2 (ou seja, o plano de projeção do KNN é bidimensional), é como se estivéssemos calculando o comprimento dos catetos de um triangulo retângulo para, assim, determinar a sua *hipotenusa*, representando, aqui, a distância euclidiana. Observe a imagem a seguir para entender melhor o que estou dizendo:

![Distância euclidiana e Teorema de pitágoras](https://i.stack.imgur.com/02oMO.png)

Percebeu?

Continuando, o nosso algoritmo KNN fará o cálculo da distância euclidiana para todos os dados de treinamento do seu dataset. Com os resultados em mãos, ele determinará *quais conjuntos estão mais próximos da amostra coletada e, então, determinará o rótulo da amostra*. Mas, como? É simples. Com as distâncias em mãos, separa-se os k-vizinhos mais próximos da amostra (e isso dá nome ao algoritmo). Com esses k-itens, ele fará uma votação majoritária: acessando os rótulos de cada item, ele verificará qual rótulo aparece mais vezes nesse grupo com k-itens. Esse rótulo mais reincidente definirá a classificação da amostra, antes não rotulada. 

![KNN](https://miro.medium.com/max/1400/0*jqxx3-dJqFjXD6FA)

Para uma amostra qualquer (representada pela bolinha vermelha), calcula-se a distância em relação aos outros dados, já rotulados (entre roxo ou amarelo). Determina-se os K-vizinhos mais próximos e o rótulo que mais aparecer determinará a nova classificação. Observe, também, que o valor escolhido para o K pode ser determinante na classificação (para k = 3, bolinha é roxa e, para k = 6, bolinha é amarela). Uma amostra pode ter classificações distintas apenas variando-se o K, fato esse que pode deixar seu programa mais (ou menos) preciso. 

Também é importante escolher um K ímpar, para evitar empates. É claro que isso só faz sentido quando há apenas duas classes possíveis para os rótulos, pois qualquer valor maior que 2 pode resultar num empate com K ímpar (suponho k = 3 e 3 classes de rótulos [roxo, amarelo e azul, por exemplo], cada rótulo pode ter um representante entre os K mais próximos e resultar catastroficamente num empate. Mas, e aí, como determinar K?

Geralmente se uma uma fórmula onde k = n^(1/2), onde n é a quantidade de dados do seu dataset.