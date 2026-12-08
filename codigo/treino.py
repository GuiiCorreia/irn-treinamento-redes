"""Laço de treino, otimizadores, escalonadores de learning rate e LR range test.

Toda execução é descrita por um objeto `Config`. Assim cada experimento é só
"a configuração base com UM campo trocado", e fica fácil ver o que mudou.
"""

import math
import time
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn

from .dados import Conjuntos, aumentar_lote
from .modelo import MLP

OTIMIZADORES = ("sgd", "rmsprop", "adam")
ESCALONADORES = ("constante", "step", "cosseno", "onecycle")


@dataclass(frozen=True)
class Config:
    """Todos os hiperparâmetros de uma execução de treino."""

    # modelo
    inicializacao: str = "he"
    camadas_escondidas: int = 5
    largura: int = 256
    # otimização
    otimizador: str = "sgd"
    lr: float = 0.05
    momentum: float = 0.9
    nesterov: bool = False
    escalonador: str = "cosseno"
    # regularização
    l2: float = 0.0            # peso da penalidade L2 (weight decay)
    dropout: float = 0.0
    aumento_dados: bool = False
    # execução
    epocas: int = 20
    tamanho_lote: int = 128
    semente: int = 0

    def com(self, **mudancas) -> "Config":
        """Cópia da configuração com alguns campos trocados."""
        return replace(self, **mudancas)


def criar_otimizador(cfg: Config, parametros) -> torch.optim.Optimizer:
    """Cria o otimizador pedido.

    - SGD: w <- w - lr * g. Com momentum, acumula uma "velocidade" que
      suaviza o caminho; com Nesterov, calcula o gradiente um passo à frente.
    - RMSProp: divide o passo pela raiz da média móvel de g², então cada peso
      ganha seu próprio learning rate efetivo.
    - Adam: RMSProp + momentum (média móvel de g) + correção de viés.

    A penalidade L2 entra como `weight_decay`, que soma l2 * w ao gradiente
    (equivale a somar (l2/2)·||w||² à perda).
    """
    if cfg.otimizador == "sgd":
        return torch.optim.SGD(parametros, lr=cfg.lr, momentum=cfg.momentum,
                               nesterov=cfg.nesterov, weight_decay=cfg.l2)
    if cfg.otimizador == "rmsprop":
        return torch.optim.RMSprop(parametros, lr=cfg.lr, alpha=0.99,
                                   weight_decay=cfg.l2)
    if cfg.otimizador == "adam":
        return torch.optim.Adam(parametros, lr=cfg.lr, betas=(0.9, 0.999),
                                weight_decay=cfg.l2)
    raise ValueError(f"otimizador desconhecido: {cfg.otimizador}")


def fator_do_learning_rate(escalonador: str, progresso: float) -> float:
    """Multiplicador do learning rate em função do progresso do treino (0 a 1).

    - constante: sempre 1.
    - step: 1 até a metade, 0,1 até 75% e 0,01 no final (degraus).
    - cosseno: desce suavemente de 1 até 0 em meia onda de cosseno.
    - onecycle: sobe de 0,04 a 1 nos primeiros 30% (aquecimento) e depois
      desce em cosseno até quase 0 (Smith, "super-convergence").
    """
    if escalonador == "constante":
        return 1.0
    if escalonador == "step":
        return 1.0 if progresso < 0.5 else (0.1 if progresso < 0.75 else 0.01)
    if escalonador == "cosseno":
        return 0.5 * (1 + math.cos(math.pi * progresso))
    if escalonador == "onecycle":
        aquecimento = 0.3
        if progresso < aquecimento:
            return 0.04 + (1 - 0.04) * progresso / aquecimento
        p = (progresso - aquecimento) / (1 - aquecimento)
        return 0.5 * (1 + math.cos(math.pi * p)) + 1e-4
    raise ValueError(f"escalonador desconhecido: {escalonador}")


@torch.no_grad()
def avaliar(modelo: nn.Module, x: torch.Tensor, y: torch.Tensor,
            tamanho_lote: int = 2048) -> tuple[float, float]:
    """Perda (entropia cruzada) e acurácia médias em um conjunto."""
    modelo.eval()
    perda_total, acertos = 0.0, 0
    for i in range(0, len(x), tamanho_lote):
        logits = modelo(x[i:i + tamanho_lote])
        alvo = y[i:i + tamanho_lote]
        perda_total += nn.functional.cross_entropy(logits, alvo, reduction="sum").item()
        acertos += (logits.argmax(1) == alvo).sum().item()
    return perda_total / len(x), acertos / len(x)


def treinar(cfg: Config, dados: Conjuntos, devolver_modelo: bool = False):
    """Treina um modelo com a configuração `cfg` e devolve o histórico.

    O histórico guarda, por época: perda e acurácia de treino e de validação
    e o learning rate usado. Se a perda virar NaN/infinito (learning rate
    alto demais), o treino é interrompido e marcado como "divergiu".
    """
    torch.manual_seed(cfg.semente)
    gerador = torch.Generator().manual_seed(cfg.semente)

    modelo = MLP(cfg.camadas_escondidas, cfg.largura, cfg.dropout, cfg.inicializacao)
    otimizador = criar_otimizador(cfg, modelo.parameters())

    n = len(dados.x_treino)
    passos_por_epoca = math.ceil(n / cfg.tamanho_lote)
    total_passos = passos_por_epoca * cfg.epocas

    hist = {k: [] for k in ("perda_treino", "acc_treino", "perda_val", "acc_val", "lr")}
    divergiu = False
    passo = 0
    inicio = time.time()

    for _ in range(cfg.epocas):
        modelo.train()
        ordem = torch.randperm(n, generator=gerador)
        for i in range(0, n, cfg.tamanho_lote):
            # 1) ajusta o learning rate conforme o escalonador
            lr_atual = cfg.lr * fator_do_learning_rate(cfg.escalonador, passo / total_passos)
            for grupo in otimizador.param_groups:
                grupo["lr"] = lr_atual

            # 2) monta o lote (com aumento de dados, se ligado)
            idx = ordem[i:i + cfg.tamanho_lote]
            x, y = dados.x_treino[idx], dados.y_treino[idx]
            if cfg.aumento_dados:
                x = aumentar_lote(x, gerador)

            # 3) forward, perda, backward e atualização dos pesos
            perda = nn.functional.cross_entropy(modelo(x), y)
            otimizador.zero_grad()
            perda.backward()
            otimizador.step()
            passo += 1

            if not torch.isfinite(perda):
                divergiu = True
                break
        if divergiu:
            break

        # 4) ao fim de cada época, mede treino e validação com o modelo em modo
        #    de avaliação (sem dropout), para comparar as duas curvas.
        perda_tr, acc_tr = avaliar(modelo, dados.x_treino, dados.y_treino)
        perda_va, acc_va = avaliar(modelo, dados.x_val, dados.y_val)
        hist["perda_treino"].append(perda_tr)
        hist["acc_treino"].append(acc_tr)
        hist["perda_val"].append(perda_va)
        hist["acc_val"].append(acc_va)
        hist["lr"].append(lr_atual)

    resultado = {
        "config": asdict(cfg),
        "historico": hist,
        "divergiu": divergiu,
        "segundos": round(time.time() - inicio, 2),
    }
    if devolver_modelo:
        return resultado, modelo
    return resultado


def lr_range_test(cfg: Config, dados: Conjuntos, lr_min: float = 1e-5,
                  lr_max: float = 10.0, passos: int = 300) -> dict:
    """LR range test (Leslie Smith, 2017).

    Treina por poucas centenas de passos aumentando o learning rate de forma
    exponencial, de `lr_min` até `lr_max`, e registra a perda a cada passo.
    No gráfico perda x learning rate:
    - à esquerda a perda quase não cai (lr pequeno demais);
    - no meio ela cai rápido (faixa boa);
    - à direita ela explode (lr grande demais).
    Uma regra prática é escolher um valor cerca de 10x menor que o ponto
    de perda mínima.
    """
    torch.manual_seed(cfg.semente)
    gerador = torch.Generator().manual_seed(cfg.semente)
    modelo = MLP(cfg.camadas_escondidas, cfg.largura, cfg.dropout, cfg.inicializacao)
    otimizador = criar_otimizador(cfg.com(lr=lr_min), modelo.parameters())
    razao = (lr_max / lr_min) ** (1 / (passos - 1))

    lrs, perdas, suavizada = [], [], None
    modelo.train()
    for passo in range(passos):
        lr = lr_min * razao ** passo
        for grupo in otimizador.param_groups:
            grupo["lr"] = lr
        idx = torch.randint(0, len(dados.x_treino), (cfg.tamanho_lote,), generator=gerador)
        perda = nn.functional.cross_entropy(modelo(dados.x_treino[idx]), dados.y_treino[idx])
        otimizador.zero_grad()
        perda.backward()
        otimizador.step()

        valor = perda.item()
        if not math.isfinite(valor):
            break
        # média móvel exponencial só para o gráfico ficar legível
        suavizada = valor if suavizada is None else 0.9 * suavizada + 0.1 * valor
        lrs.append(lr)
        perdas.append(suavizada)
        if suavizada > 4 * min(perdas):  # já explodiu, não precisa continuar
            break
    return {"config": asdict(cfg), "lr": lrs, "perda": perdas}
