"""A rede neural usada em todos os experimentos.

Escolhemos de propósito uma rede totalmente conectada (MLP) com 5 camadas
escondidas de 256 neurônios e ReLU. Ela é simples de entender e profunda o
bastante para que a INICIALIZAÇÃO dos pesos faça diferença visível: em redes
rasas quase qualquer inicialização funciona; em redes mais profundas, uma
escolha ruim faz o sinal sumir (ou explodir) camada após camada.

    entrada (784) -> [Linear 256 -> ReLU -> Dropout] x 5 -> Linear 10 (logits)
"""

import math

import torch
from torch import nn

INICIALIZACOES = ("pequena", "xavier", "he")


class MLP(nn.Module):
    def __init__(self, camadas_escondidas: int = 5, largura: int = 256,
                 dropout: float = 0.0, inicializacao: str = "he"):
        super().__init__()
        blocos = []
        entrada = 784
        for _ in range(camadas_escondidas):
            blocos += [nn.Linear(entrada, largura), nn.ReLU()]
            if dropout > 0:
                # Dropout desliga aleatoriamente uma fração dos neurônios
                # em cada passo de treino (só no treino; na avaliação, não).
                blocos.append(nn.Dropout(dropout))
            entrada = largura
        blocos.append(nn.Linear(entrada, 10))
        self.rede = nn.Sequential(*blocos)
        inicializar_pesos(self, inicializacao)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rede(x)

    def camadas_lineares(self) -> list[nn.Linear]:
        return [m for m in self.rede if isinstance(m, nn.Linear)]


def inicializar_pesos(modelo: nn.Module, metodo: str) -> None:
    """Inicializa os pesos das camadas lineares; os vieses começam em zero.

    - "pequena": normal com desvio fixo 0,01, sem olhar o tamanho da camada.
      O sinal é multiplicado por um número pequeno em cada camada e some.
    - "xavier" (Glorot): variância 2 / (n_entrada + n_saida). Pensada para
      ativações simétricas (tanh); com ReLU o sinal ainda encolhe aos poucos.
    - "he" (Kaiming): variância 2 / n_entrada. O fator 2 compensa a ReLU,
      que zera metade das ativações. É a escolha indicada para ReLU.
    """
    if metodo not in INICIALIZACOES:
        raise ValueError(f"inicialização desconhecida: {metodo}")
    for camada in modelo.modules():
        if not isinstance(camada, nn.Linear):
            continue
        n_entrada, n_saida = camada.in_features, camada.out_features
        if metodo == "pequena":
            desvio = 0.01
        elif metodo == "xavier":
            desvio = math.sqrt(2.0 / (n_entrada + n_saida))
        else:  # he
            desvio = math.sqrt(2.0 / n_entrada)
        nn.init.normal_(camada.weight, mean=0.0, std=desvio)
        nn.init.zeros_(camada.bias)


@torch.no_grad()
def desvio_das_ativacoes(modelo: MLP, x: torch.Tensor) -> list[float]:
    """Desvio-padrão da saída de cada camada escondida (após a ReLU).

    Serve para "enxergar" o efeito da inicialização: se o desvio cai para
    perto de zero nas camadas finais, o sinal (e o gradiente) está sumindo.
    """
    modelo.eval()
    desvios = []
    h = x
    for modulo in modelo.rede:
        h = modulo(h)
        if isinstance(modulo, nn.ReLU):
            desvios.append(h.std().item())
    return desvios
