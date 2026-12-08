"""Definição e execução de todos os experimentos.

Estratégia: partimos de uma CONFIGURAÇÃO BASE e mudamos UM fator por vez
(inicialização, learning rate, escalonamento, momentum, otimizador,
regularização). Assim, qualquer diferença no resultado vem daquele fator.
Depois cruzamos as melhores opções numa grade de combinações.

Cada configuração roda com 3 sementes (0, 1 e 2). A semente muda a
inicialização dos pesos e a ordem dos lotes; reportar média e desvio mostra
se uma diferença é real ou só sorte.

Os resultados ficam em `resultados/<experimento>.json`. Rodar de novo só
lê o arquivo (use `forcar=True` para treinar outra vez).

Uso pelo terminal:
    python -m codigo.experimentos            # roda tudo que faltar
    python -m codigo.experimentos otimizador # roda só um experimento
"""

import json
import sys
from pathlib import Path

import torch

from .dados import Conjuntos, carregar_dados
from .modelo import MLP, desvio_das_ativacoes
from .treino import Config, avaliar, lr_range_test, treinar

PASTA_RESULTADOS = Path(__file__).resolve().parent.parent / "resultados"
SEMENTES = (0, 1, 2)

# Configuração base: He + SGD com momentum 0,9 + lr 0,01 (escolhido pelo
# LR range test) + cosseno, sem regularização, 20 épocas.
BASE = Config(inicializacao="he", otimizador="sgd", lr=0.01, momentum=0.9,
              escalonador="cosseno", epocas=20)


def _variacoes() -> dict[str, dict[str, Config]]:
    """Para cada experimento: rótulo legível -> configuração."""
    return {
        "inicializacao": {
            "Normal pequena (σ=0,01)": BASE.com(inicializacao="pequena"),
            "Xavier": BASE.com(inicializacao="xavier"),
            "He": BASE.com(inicializacao="he"),
        },
        "learning_rate": {
            "lr = 0,001": BASE.com(lr=0.001),
            "lr = 0,01": BASE.com(lr=0.01),
            "lr = 0,1": BASE.com(lr=0.1),
            "lr = 1,0": BASE.com(lr=1.0),
        },
        "escalonamento": {
            "Constante": BASE.com(escalonador="constante"),
            "Step (degraus)": BASE.com(escalonador="step"),
            "Cosseno": BASE.com(escalonador="cosseno"),
            "One-cycle": BASE.com(escalonador="onecycle"),
        },
        "momentum": {
            "SGD sem momentum": BASE.com(momentum=0.0),
            "Momentum 0,9": BASE.com(momentum=0.9),
            "Nesterov 0,9": BASE.com(momentum=0.9, nesterov=True),
        },
        "otimizador": {
            f"{nome} | lr = {lr:g}": BASE.com(otimizador=otim, lr=lr)
            for nome, otim in (("SGD+momentum", "sgd"), ("RMSProp", "rmsprop"), ("Adam", "adam"))
            for lr in (1e-4, 1e-3, 1e-2, 1e-1)
        },
        "regularizacao": {
            "Sem regularização": BASE,
            "L2 (5e-4)": BASE.com(l2=5e-4),
            "Dropout 0,2": BASE.com(dropout=0.2),
            "Aumento de dados": BASE.com(aumento_dados=True),
        },
        # Grade final: cruza as DUAS melhores opções de cada fator nos testes
        # isolados (otimizador, escalonamento e regularização). Inicialização
        # (He), learning rate e momentum já ficaram definidos. O aumento de
        # dados saiu porque piorou a validação no experimento 6. Dropout fica:
        # ele quase eliminou o sobreajuste, mas ainda estava melhorando na
        # época 20, então a grade usa 30 épocas para dar tempo a ele.
        "combinacoes": {
            f"{n_otim} + {n_esc} + {n_reg}": BASE.com(epocas=30, escalonador=esc, **otim, **reg)
            for n_otim, otim in (
                ("SGD+momentum", {"otimizador": "sgd", "lr": 0.01}),
                ("Adam", {"otimizador": "adam", "lr": 1e-3}),
            )
            for n_esc, esc in (("step", "step"), ("cosseno", "cosseno"))
            for n_reg, reg in (
                ("L2", {"l2": 5e-4}),
                ("dropout", {"dropout": 0.2}),
            )
        },
    }


EXPERIMENTOS = list(_variacoes()) + ["lr_range", "ativacoes_iniciais", "final"]

_dados_cache: Conjuntos | None = None


def dados() -> Conjuntos:
    global _dados_cache
    if _dados_cache is None:
        _dados_cache = carregar_dados()
    return _dados_cache


def resumo_da_execucao(resultado: dict) -> dict:
    """Métricas de efetividade de uma execução, calculadas do histórico."""
    h = resultado["historico"]
    if resultado["divergiu"] or not h["acc_val"]:
        return {"divergiu": True}
    melhor_epoca = min(range(len(h["perda_val"])), key=h["perda_val"].__getitem__)
    ate_85 = next((i + 1 for i, a in enumerate(h["acc_val"]) if a >= 0.85), None)
    return {
        "divergiu": False,
        "acc_val_final": h["acc_val"][-1],
        "acc_val_max": max(h["acc_val"]),
        "perda_val_final": h["perda_val"][-1],
        "perda_val_min": h["perda_val"][melhor_epoca],
        # "early stopping": época em que a perda de validação foi mínima
        "epoca_melhor_val": melhor_epoca + 1,
        "acc_val_na_melhor_epoca": h["acc_val"][melhor_epoca],
        # diferença treino - validação no fim: mede o sobreajuste
        "gap_treino_val": h["acc_treino"][-1] - h["acc_val"][-1],
        "epocas_ate_85": ate_85,
        "segundos": resultado["segundos"],
    }


def _salvar(nome: str, conteudo) -> None:
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    (PASTA_RESULTADOS / f"{nome}.json").write_text(json.dumps(conteudo, ensure_ascii=False))


def carregar(nome: str):
    caminho = PASTA_RESULTADOS / f"{nome}.json"
    return json.loads(caminho.read_text()) if caminho.exists() else None


def rodar(nome: str, forcar: bool = False, verbose: bool = True):
    """Roda (ou lê do disco) um experimento e devolve seus resultados."""
    if not forcar and (salvo := carregar(nome)) is not None:
        return salvo

    if nome == "lr_range":
        conteudo = {
            rotulo: lr_range_test(BASE.com(otimizador=otim), dados())
            for rotulo, otim in (("SGD+momentum", "sgd"), ("RMSProp", "rmsprop"), ("Adam", "adam"))
        }
    elif nome == "ativacoes_iniciais":
        amostra = dados().x_val[:2000]
        conteudo = {}
        for rotulo, metodo in (("Normal pequena (σ=0,01)", "pequena"), ("Xavier", "xavier"), ("He", "he")):
            torch.manual_seed(0)
            conteudo[rotulo] = desvio_das_ativacoes(MLP(inicializacao=metodo), amostra)
    elif nome == "final":
        conteudo = _rodar_final(verbose)
    else:
        conteudo = []
        for rotulo, cfg in _variacoes()[nome].items():
            for semente in SEMENTES:
                r = treinar(cfg.com(semente=semente), dados())
                r["rotulo"] = rotulo
                r["resumo"] = resumo_da_execucao(r)
                conteudo.append(r)
                if verbose:
                    acc = r["resumo"].get("acc_val_final")
                    print(f"[{nome}] {rotulo} | semente {semente} | "
                          f"acc val = {acc if acc is None else round(acc, 4)} | {r['segundos']} s",
                          flush=True)
    _salvar(nome, conteudo)
    return conteudo


def melhor_combinacao() -> tuple[str, Config]:
    """Combinação com maior acurácia média de VALIDAÇÃO (nunca de teste)."""
    execucoes = rodar("combinacoes")
    medias: dict[str, list[float]] = {}
    for r in execucoes:
        medias.setdefault(r["rotulo"], []).append(r["resumo"]["acc_val_final"])
    rotulo = max(medias, key=lambda k: sum(medias[k]) / len(medias[k]))
    return rotulo, _variacoes()["combinacoes"][rotulo]


def _rodar_final(verbose: bool) -> dict:
    """Retreina a melhor combinação e a avalia UMA vez no conjunto de teste.

    Comparamos com a configuração base (sem regularização) para medir o
    ganho de todo o processo de ajuste.
    """
    rotulo, cfg_melhor = melhor_combinacao()
    saida = {"melhor_rotulo": rotulo, "modelos": {}}
    for nome, cfg in (("Base (sem ajustes)", BASE), (f"Melhor: {rotulo}", cfg_melhor)):
        accs = []
        for semente in SEMENTES:
            _, modelo = treinar(cfg.com(semente=semente), dados(), devolver_modelo=True)
            perda, acc = avaliar(modelo, dados().x_teste, dados().y_teste)
            accs.append({"semente": semente, "acc_teste": acc, "perda_teste": perda})
            if semente == 0:
                with torch.no_grad():
                    modelo.eval()
                    pred = modelo(dados().x_teste).argmax(1)
                matriz = torch.zeros(10, 10, dtype=torch.long)
                for verdadeiro, previsto in zip(dados().y_teste.tolist(), pred.tolist()):
                    matriz[verdadeiro, previsto] += 1
                erros = (pred != dados().y_teste).nonzero().flatten()[:16].tolist()
            if verbose:
                print(f"[final] {nome} | semente {semente} | acc teste = {acc:.4f}", flush=True)
        saida["modelos"][nome] = {
            "config": cfg.__dict__,
            "teste": accs,
            "matriz_confusao": matriz.tolist(),
            "exemplos_de_erro": [
                {"indice": i, "verdadeiro": int(dados().y_teste[i]), "previsto": int(pred[i])}
                for i in erros
            ],
        }
    return saida


if __name__ == "__main__":
    nomes = sys.argv[1:] or EXPERIMENTOS
    for nome in nomes:
        rodar(nome, forcar=bool(sys.argv[1:]))
