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

*x* e *y* são as amostras comparadas. É importante ter em mente que o rótulo de uma das amostras é conhecido previamente. Isso significa que você abastecerá seu *dataset* (ou seu conjunto de dados) com amostras que já se sabe a classificação, justamente para ter com o que comparar amostras não rotuladas. Cada sub-índice de *x* ou *y* representam atributos internos. No caso do pré-diagnóstico de covid, os atributos são as respostas para "tem tosse seca?", "sente falta de ar?" etc.. Essas respostas podem ser binárias, como um verdadeiro ou falso, ou podem flutuar entre o mínimo e o máximo. Isso depende da sua implementação. Uma amostra pode ter *n* sub-índices. Vamos trabalhar com os 6 atributos listados anteriormente (os sintomas). Como podemos perceber na fórmula, os quadrados das diferenças entre os atributos de x e y vão sendo somados e, após as somas, retira-se a raiz quadrada do total. A fórmula e baskara é um caso especial do calculo da distância euclidiana. Se n = 2 (ou seja, o plano de projeção do KNN é bidimensional), é como se estivéssemos calculando o comprimento dos catetos de um triangulo retângulo para, assim, determinar a sua *hipotenusa*, representando, aqui, a distância euclidiana. Observe a imagem a seguir para entender melhor o que estou dizendo:

![Distância euclidiana e Teorema de pitágoras](https://i.stack.imgur.com/02oMO.png)

Percebeu?

Continuando, o nosso algoritmo KNN fará o cálculo da distância euclidiana para todos os dados de treinamento do seu dataset. Com os resultados em mãos, ele determinará *quais conjuntos estão mais próximos da amostra coletada e, então, determinará o rótulo da amostra*. Mas, como? É simples. Com as distâncias em mãos, separa-se os k-vizinhos mais próximos da amostra (e isso dá nome ao algoritmo). Com esses k-itens, ele fará uma votação majoritária: acessando os rótulos de cada item, ele verificará qual rótulo aparece mais vezes nesse grupo com k-itens. Esse rótulo mais reincidente definirá a classificação da amostra, antes não rotulada. 

![KNN](https://miro.medium.com/max/1400/0*jqxx3-dJqFjXD6FA)

Para uma amostra qualquer (representada pela bolinha vermelha), calcula-se a distância em relação aos outros dados, já rotulados (entre roxo ou amarelo). Determina-se os K-vizinhos mais próximos e o rótulo que mais aparecer determinará a nova classificação. Observe, também, que o valor escolhido para o K pode ser determinante na classificação (para k = 3, bolinha é roxa e, para k = 6, bolinha é amarela). Uma amostra pode ter classificações distintas apenas variando-se o K, fato esse que pode deixar seu programa mais (ou menos) preciso. 

Também é importante escolher um K ímpar, para evitar empates. É claro que isso só faz sentido quando há apenas duas classes possíveis para os rótulos, pois qualquer valor maior que 2 pode resultar num empate com K ímpar (suponho k = 3 e 3 classes de rótulos [roxo, amarelo e azul, por exemplo], cada rótulo pode ter um representante entre os K mais próximos e resultar catastroficamente num empate. Mas, e aí, como determinar K?

Geralmente se usa a fórmula k = n^(1/2), onde n é a quantidade de dados do seu dataset. Mas isso é uma regra geral e pode não funcionar bem em todos os tipos de problemas. A solução para isso é testar valores diferentes para K e perceber qual se aplica melhor na sua situação-problema. 

# O nosso problema

Para introduzi-los a questão, exemplifiquei com os casos de covid. Mas a implementação feita aqui envolve outra questão clínica: pré-diagnóstico de câncer de mama. Para isso, usei o dataset contido neste [link](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Coimbra) (o site em questão possui um vasto banco de dados de datasets, vale a pena dar uma olhada). Os atributos do dataset utilizado são:

* Idade;
* IMC (índice de massa corporal);
* Glicose 
* Insulina
* [HOMA](https://g.co/kgs/bmcygp)
* Leptina
* Adiponectina
* Resistina
* [MCP-1](https://www.thermofisher.com/order/catalog/product/PHC1015?gclid=CjwKCAjw88v3BRBFEiwApwLevTdGHe_HBKM3XE0MJrVe_E9k7atXJck-FI9baMMnRmKwELRGejqX-BoCVpIQAvD_BwE&ef_id=CjwKCAjw88v3BRBFEiwApwLevTdGHe_HBKM3XE0MJrVe_E9k7atXJck-FI9baMMnRmKwELRGejqX-BoCVpIQAvD_BwE:G:s&s_kwcid=AL!3652!3!408157295238!p!!g!!mcp-1&cid=bid_clb_cce_r01_co_cp0000_pjt0000_bid00000_0se_gaw_nt_pur_con#/PHC1015?gclid=CjwKCAjw88v3BRBFEiwApwLevTdGHe_HBKM3XE0MJrVe_E9k7atXJck-FI9baMMnRmKwELRGejqX-BoCVpIQAvD_BwE&ef_id=CjwKCAjw88v3BRBFEiwApwLevTdGHe_HBKM3XE0MJrVe_E9k7atXJck-FI9baMMnRmKwELRGejqX-BoCVpIQAvD_BwE:G:s&s_kwcid=AL!3652!3!408157295238!p!!g!!mcp-1&cid=bid_clb_cce_r01_co_cp0000_pjt0000_bid00000_0se_gaw_nt_pur_con)
* Classificação

(O último atributo é o próprio rótulo dessa instância). No link do dataset estão, também, as informações de unidades para cada um dos atributos da classe. Agora, mãos à obra!

# Implementação

Existem várias formas de se implementar um algoritmo KNN, já que algumas bibliotecas (como a scikit-learn) de machine learning oferecem suporte para isso. No entanto, a implementação aqui não contará com módulos externos. Apenas o que já vem junto com a instalação do próprio python será usado (mais precisamente, apenas os módulos ```math``` e ```random``` serão importados no nosso programa). 

No código, criaremos uma classe KNN para conter os métodos de manipulação dos dados. Assim:

```
class Knn:

    def distEuclidiana(self, dado, teste):
        ...
    def votMajoritaria(self, rotuloTeste, comparador, k):
        ...
    def encontrarKnn():
        ...
```
Primeiramente, desenvolveremos um código para *treinamento* (antes de submeter dados não rotulados ao sistema, precisamos saber se ele funciona). Nesse treinamento, vamos dividir nosso dataset em dois subconjuntos: um de controle, com rótulos explicitamente conhecidos; e outro de teste, com rótulos implíctos (como fazem parte do dataset, sabemos seus rótulos, mas vamos programar *como se* não soubéssemos, para testar o sistema). Agora, vamos desenvolver melhor cada uma das funções, começando por ```disEuclidiana()```. O código de implementação é o seguinte:

```
    def distEuclidiana(self, dado, teste):
        soma = 0
        for item in range(len(dado)):
            soma += math.pow(dado[item] - teste[item], 2)

        return math.sqrt(soma)
```

(```self``` é uma palavra  utilizada para nos referirmos aos objetos que chamaram a função. Se você não souber o que isso significa, pesquise sobre POO em Python) tanto *dado* quanto *teste* são listas. e como os dados estão organizados (cada atributo na sua devida posição), nós apenas vamos somando o quadrado das diferenças progressivamente. Cada nova posição na lista (a variável do loop, item, varia a posição em ambas as listas simultaneamente)representa um novo atributo e, consequentemente, um resultado diferente em ```math.pow(dado[item] - teste[item], 2)```. No final, retornamos a raiz quadrada do somatório total. Isso é exatamente a fórmula que vimos anteriormente. Agora, vamos ver a proxima função!

```
    def knn(self, amostra, base):

        n = {}

        for j in range(len(base)):
            dist = self.distEuclidiana(amostra[:len(amostra) - 1], base[j])
            n.update({dist: amostra[len(amostra) - 1]})

        return n
```

Essa função foi criada, basicamente, para enxugar o código principal. perceba que ela não faz nada além de chamar outra função (da mesma classe) e adicionar os valores num dicionário (os itens no dicionário estão seguindo o modelo {distância: rótulo}). Depois, ela retorna o dicionário com as distâncias. 

```
    def votMajor(self, rotuloTeste, comparacao, k):
        class1, class2 = 0, 0
        for i in range(k):
            rotulo = comparacao[min(comparacao)]
            comparacao.pop(min(comparacao))
            if i != k-1:
                if rotulo == 1:
                    class1 += 1
                else:
                    class2 += 1
            else:
                if rotuloTeste == 1 and class1 > class1:    
                    return True
                elif rotulo Teste == 2 and class2 > class1:
                    return True
                else:
                    return False

```

Aqui, as coisas ficam um pouquinho mais complicadas (ou talvez só maiores mesmo). Vamos por partes: ```rotuloTeste```, como o nome sugere, é a classificação da instância que está sendo comparada; ```comparacao``` é o conjunto de distâncias euclidianas calculadas e seus respectivos rótulos; e ```k``` é, justamente, a quantidade de vizinhos que serão usados como parâmetro do algoritmo. ```class1``` e ```class2``` serão variáveis de controle da votação. Quando um dado de ```comparacao``` tiver rótulo 1, ```class1``` será incrementada, caso contrário, ```class2``` será incrementada. após K incrementações, o resultado final é obtido e, se o algoritmo tiver acertado a classificação, retorna ```True```, se não, retorna ```False```. 