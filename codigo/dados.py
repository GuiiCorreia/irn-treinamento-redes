"""Carregamento e preparação do Fashion-MNIST.

O Fashion-MNIST tem 70 mil imagens 28x28 em tons de cinza de 10 tipos de
roupa e calçado (camiseta, calça, tênis, bolsa...). Usamos:

- 50 mil imagens de treino   -> ajustam os pesos;
- 10 mil imagens de validação -> escolhem as configurações de treinamento;
- 10 mil imagens de teste    -> usadas UMA vez, só no modelo final.

Separar validação de teste evita escolher hiperparâmetros "olhando a prova".
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados"

CLASSES = [
    "Camiseta", "Calça", "Pulôver", "Vestido", "Casaco",
    "Sandália", "Camisa", "Tênis", "Bolsa", "Bota",
]


@dataclass
class Conjuntos:
    """Tensores prontos para o treino (imagens achatadas em vetores de 784)."""

    x_treino: torch.Tensor
    y_treino: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_teste: torch.Tensor
    y_teste: torch.Tensor


def carregar_dados(tamanho_validacao: int = 10_000, semente_divisao: int = 0) -> Conjuntos:
    """Baixa (se preciso) o Fashion-MNIST e devolve treino, validação e teste.

    As imagens são normalizadas com média e desvio calculados SÓ no treino,
    para que nenhuma informação da validação ou do teste vaze para o modelo.
    """
    treino = torchvision.datasets.FashionMNIST(PASTA_DADOS, train=True, download=True)
    teste = torchvision.datasets.FashionMNIST(PASTA_DADOS, train=False, download=True)

    x = treino.data.float().div(255).view(-1, 784)
    y = treino.targets.clone()
    x_teste = teste.data.float().div(255).view(-1, 784)
    y_teste = teste.targets.clone()

    # Divisão fixa (mesma semente sempre) para que todos os experimentos
    # sejam comparados na mesma validação.
    gerador = torch.Generator().manual_seed(semente_divisao)
    ordem = torch.randperm(len(x), generator=gerador)
    idx_val, idx_treino = ordem[:tamanho_validacao], ordem[tamanho_validacao:]

    media = x[idx_treino].mean()
    desvio = x[idx_treino].std()

    def normalizar(t: torch.Tensor) -> torch.Tensor:
        return (t - media) / desvio

    return Conjuntos(
        x_treino=normalizar(x[idx_treino]), y_treino=y[idx_treino],
        x_val=normalizar(x[idx_val]), y_val=y[idx_val],
        x_teste=normalizar(x_teste), y_teste=y_teste,
    )


def aumentar_lote(x: torch.Tensor, gerador: torch.Generator) -> torch.Tensor:
    """Aumento de dados simples, aplicado a cada lote durante o treino.

    - espelhamento horizontal com probabilidade 0,5 (uma camiseta espelhada
      continua sendo camiseta);
    - deslocamento de até 2 pixels na horizontal e na vertical.

    O modelo nunca vê exatamente a mesma imagem duas vezes, o que funciona
    como regularização: fica mais difícil "decorar" o treino.
    """
    imagens = x.view(-1, 28, 28)
    espelhar = torch.rand(len(imagens), generator=gerador) < 0.5
    imagens = torch.where(espelhar[:, None, None], imagens.flip(-1), imagens)
    dy, dx = torch.randint(-2, 3, (2,), generator=gerador).tolist()
    imagens = torch.roll(imagens, shifts=(dy, dx), dims=(1, 2))
    return imagens.reshape(-1, 784)
