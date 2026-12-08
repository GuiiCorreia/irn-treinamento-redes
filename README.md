# Treinamento de redes neurais na prática (Fashion-MNIST + PyTorch)

Trabalho da disciplina **Introdução a Redes Neurais** (INF/UFG, 2026/2), de Guilherme Correia Dutra.

Treinamos uma rede totalmente conectada (MLP) para classificar fotos de roupas do
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) e medimos como cada decisão
de treinamento muda o resultado:

| Item | Opções testadas |
|---|---|
| Inicialização dos pesos | Normal pequena (σ = 0,01), Xavier, He |
| Learning rate | 0,001 · 0,01 · 0,1 · 1,0, mais o LR range test para escolher o valor |
| Escalonamento do learning rate | constante, step, cosseno, one-cycle |
| Momentum | sem momentum, momentum 0,9, Nesterov 0,9 |
| Otimizador | SGD, RMSProp, Adam (cada um com 4 learning rates) |
| Regularização | L2, dropout, aumento de dados, early stopping |

Cada configuração roda com **3 sementes**; os gráficos mostram média ± desvio-padrão.
No fim, as duas melhores opções de otimizador, escalonamento e regularização são cruzadas numa grade de 8 combinações, e a vencedora
(escolhida na validação) é avaliada uma única vez no conjunto de teste.

**Vídeo de apresentação:** https://youtu.be/ym7qZkUL2uo

## Resultados

**Melhor combinação (escolhida na validação):** inicialização He + Adam (lr 0,001) + escalonamento
step + L2 (5 × 10⁻⁴), 30 épocas.

| Modelo | Acurácia na validação | Acurácia no teste |
|---|---|---|
| Base (He + SGD momentum 0,9 + lr 0,01 + cosseno, sem regularização, 20 épocas) | 89,2% ± 0,1 | 89,1% ± 0,1 |
| Melhor combinação | 89,8% ± 0,2 | 89,6% ± 0,1 |

Principais achados:

- **Inicialização:** a normal pequena (σ = 0,01) não aprende nada (9,5%, chute); o sinal some ao
  passar pelas camadas. Xavier e He empatam nesta rede de 5 camadas, mas só He mantém o sinal estável.
- **Learning rate:** 1,0 diverge, 0,001 é lento; 0,01 (indicado pelo LR range test) foi o melhor para o SGD.
- **Escalonamento:** step e cosseno superam o learning rate constante.
- **Momentum:** sem momentum o SGD fica bem mais lento; Nesterov e momentum clássico empatam.
- **Otimizador:** cada um tem sua faixa de learning rate; ajustado, o Adam foi o melhor e o mais rápido.
- **Regularização:** L2 melhorou a acurácia; dropout e aumento de dados reduziram muito o sobreajuste,
  mas custaram acurácia nesta MLP.

![Combinações](figuras/07a_combinacoes.png)

## Como rodar

Requer Python 3.10 ou mais novo. Roda em CPU: no total, os experimentos levam cerca de 20 minutos num notebook atual.

```bash
python -m venv .venv
source .venv/bin/activate          # no Windows: .venv\Scripts\activate
pip install -r requirements.txt

# opção 1: abrir o notebook (lê os resultados já salvos em resultados/)
jupyter lab treinamento_redes.ipynb

# opção 2: treinar tudo de novo pelo terminal
python -m codigo.experimentos                # roda o que faltar em resultados/
python -m codigo.experimentos regularizacao  # refaz só um experimento
```

O Fashion-MNIST é baixado automaticamente para `dados/` na primeira execução.

## Organização

```
treinamento_redes.ipynb   notebook principal: explicações, gráficos e conclusões
codigo/
  dados.py                carregamento, divisão treino/validação/teste, normalização, aumento de dados
  modelo.py               a MLP, as três inicializações e a medida das ativações
  treino.py               configuração, otimizadores, escalonadores, laço de treino, LR range test
  experimentos.py         definição de todos os experimentos, execução com 3 sementes e cache
  graficos.py             curvas, tabelas, mapa de calor, matriz de confusão
resultados/               históricos de todas as execuções em JSON (o notebook lê daqui)
figuras/                  todas as figuras do notebook em PNG
```

## Metodologia em uma frase

Partimos de uma configuração base (He + SGD com momentum 0,9 + lr 0,01 + cosseno, sem
regularização, 20 épocas, lotes de 128) e mudamos **um fator por vez**. Assim, qualquer
diferença no resultado vem daquele fator. Todas as comparações usam a validação; o teste
só é usado no modelo final.

## Outra atividade da disciplina

O notebook de **forward propagation e backpropagation passo a passo** (rede 2 → 3 → 3 → 2 em NumPy)
está na branch [`atividade-forward-backpropagation`](https://github.com/GuiiCorreia/irn-treinamento-redes/tree/atividade-forward-backpropagation).

## Referências

- Material da disciplina: *Questões de treinamento* e *Regularização* (Prof. Thierson Couto Rosa).
- Glorot e Bengio (2010). *Understanding the difficulty of training deep feedforward neural networks.*
- He et al. (2015). *Delving deep into rectifiers.*
- Smith (2017). *Cyclical learning rates for training neural networks.*
- Smith e Topin (2019). *Super-convergence.*
- Kingma e Ba (2015). *Adam: a method for stochastic optimization.*
- Srivastava et al. (2014). *Dropout: a simple way to prevent neural networks from overfitting.*
- Xiao, Rasul e Vollgraf (2017). *Fashion-MNIST.*
