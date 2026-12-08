# Forward propagation e backpropagation passo a passo

Atividade da disciplina **Introdução a Redes Neurais** (INF/UFG, 2026/2), de Guilherme Correia Dutra.
Professor: Thierson Couto Rosa.

**Vídeo de apresentação:** https://youtu.be/cOq73G5f_KE

Arquivo principal: `forward_backpropagation.ipynb`

A rede 2 → 3 → 3 → 2 faz uma classificação didática em duas classes. As camadas escondidas
usam sigmoide, a saída usa softmax e a perda é a entropia cruzada, derivada da máxima
verossimilhança. Os cálculos e os gradientes usam NumPy, sem diferenciação automática.
Matplotlib gera os gráficos e ipywidgets, os controles.

## Como rodar

Ambiente usado: Python 3.14. As versões estão em `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab forward_backpropagation.ipynb
```

Selecione o kernel Python 3 e use *Kernel > Restart Kernel and Run All Cells*.
O notebook já traz os resultados numéricos e as figuras. O painel interativo da seção 8
precisa do kernel ativo: use *Próxima etapa*, *Etapa anterior* ou a lista *Etapa* para
acompanhar os cálculos; *Reiniciar exemplo* restaura os valores iniciais.

## Organização do notebook

1. Tarefa e parâmetros da rede.
2. Forward, softmax e perda por máxima verossimilhança.
3. Regra da cadeia e gradientes das três camadas.
4. Diagramas e mapas dos gradientes.
5. Uma atualização e comparação da perda.
6. Conferência dos 29 gradientes por diferenças finitas.
7. Repetição do ciclo e exemplo de média em lote.
8. Painel de uma iteração em dez etapas.
9. Interpretação e referências.

Os pesos iniciais, as entradas e as funções estão dentro do notebook; não há datasets ou
arquivos externos. O ajuste a um único exemplo serve para mostrar as operações e não
demonstra generalização para outros pares.

A outra atividade da disciplina (treinamento de redes neurais com Fashion-MNIST) está na
branch `main` deste repositório.
