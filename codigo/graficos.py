"""Gráficos e tabelas usados no notebook.

Todas as curvas mostram a MÉDIA das 3 sementes (linha) e o intervalo de
um desvio-padrão (faixa sombreada). Faixa estreita = resultado estável.
Cada figura também é salva em `figuras/`.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from .dados import CLASSES
from .treino import fator_do_learning_rate

PASTA_FIGURAS = Path(__file__).resolve().parent.parent / "figuras"
CORES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "legend.frameon": False,
})


def _salvar(fig, nome: str):
    # épocas e camadas são números inteiros: nada de "2,5" no eixo x
    for ax in fig.axes:
        if ax.get_xlabel() in ("época", "camada escondida"):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    PASTA_FIGURAS.mkdir(exist_ok=True)
    fig.savefig(PASTA_FIGURAS / f"{nome}.png", bbox_inches="tight", dpi=150)
    plt.show()


def _agrupar(execucoes: list[dict]) -> dict[str, list[dict]]:
    """Agrupa as execuções pelo rótulo, preservando a ordem de definição."""
    grupos: dict[str, list[dict]] = {}
    for r in execucoes:
        grupos.setdefault(r["rotulo"], []).append(r)
    return grupos


def _media_desvio(series: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(s) for s in series)
    m = np.array([s[:n] for s in series])
    return m.mean(0), m.std(0)


def tabela(execucoes: list[dict]) -> pd.DataFrame:
    """Tabela de efetividade: média ± desvio das 3 sementes por configuração."""
    linhas = []
    for rotulo, grupo in _agrupar(execucoes).items():
        resumos = [r["resumo"] for r in grupo]
        if any(r["divergiu"] for r in resumos):
            linhas.append({"Configuração": rotulo, "Acurácia val. final": "divergiu (NaN)"})
            continue

        def fmt(chave, pct=True, casas=1):
            v = np.array([r[chave] for r in resumos], dtype=float)
            if pct:
                return f"{100 * v.mean():.{casas}f} ± {100 * v.std():.{casas}f}"
            return f"{v.mean():.{casas}f} ± {v.std():.{casas}f}"

        ate85 = [r["epocas_ate_85"] for r in resumos]
        linhas.append({
            "Configuração": rotulo,
            "Acurácia val. final (%)": fmt("acc_val_final"),
            "Melhor acurácia val. (%)": fmt("acc_val_max"),
            "Perda val. mínima": fmt("perda_val_min", pct=False, casas=3),
            "Época da perda val. mínima": fmt("epoca_melhor_val", pct=False, casas=1),
            "Gap treino−val (p.p.)": fmt("gap_treino_val"),
            "Épocas até 85%": "nunca" if None in ate85 else f"{np.mean(ate85):.1f}",
        })
    return pd.DataFrame(linhas).set_index("Configuração")


def curvas(execucoes: list[dict], titulo: str, nome_arquivo: str, log_perda: bool = False):
    """Perda e acurácia de VALIDAÇÃO por época, uma linha por configuração."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    for cor, (rotulo, grupo) in zip(CORES, _agrupar(execucoes).items()):
        if any(r["divergiu"] for r in grupo):
            ax1.plot([], [], color=cor, label=f"{rotulo} (divergiu)")
            continue
        for ax, chave in ((ax1, "perda_val"), (ax2, "acc_val")):
            media, desvio = _media_desvio([r["historico"][chave] for r in grupo])
            if chave == "acc_val":
                media, desvio = 100 * media, 100 * desvio
            epocas = np.arange(1, len(media) + 1)
            ax.plot(epocas, media, color=cor, lw=2, label=rotulo)
            ax.fill_between(epocas, media - desvio, media + desvio, color=cor, alpha=0.18)
    ax1.set(title="Perda na validação", xlabel="época", ylabel="entropia cruzada")
    if log_perda:
        ax1.set_yscale("log")
    ax2.set(title="Acurácia na validação", xlabel="época", ylabel="acurácia (%)")
    ax1.legend(fontsize=10)
    fig.suptitle(titulo, fontsize=15, fontweight="bold")
    fig.tight_layout()
    _salvar(fig, nome_arquivo)


def treino_vs_validacao(execucoes: list[dict], titulo: str, nome_arquivo: str):
    """Um painel por configuração com as curvas de perda de treino e de validação.

    A distância entre as duas curvas mostra o sobreajuste. O ponto marca a
    época em que a perda de validação foi mínima: é onde o early stopping
    pararia o treino.
    """
    grupos = _agrupar(execucoes)
    fig, eixos = plt.subplots(1, len(grupos), figsize=(4.2 * len(grupos), 4.2), sharey=True)
    for ax, cor, (rotulo, grupo) in zip(np.atleast_1d(eixos), CORES, grupos.items()):
        tr, _ = _media_desvio([r["historico"]["perda_treino"] for r in grupo])
        va, _ = _media_desvio([r["historico"]["perda_val"] for r in grupo])
        epocas = np.arange(1, len(tr) + 1)
        ax.plot(epocas, tr, "--", color=cor, lw=2, label="treino")
        ax.plot(epocas, va, "-", color=cor, lw=2, label="validação")
        i = int(np.argmin(va))
        ax.plot(epocas[i], va[i], "o", color="black", ms=8, label=f"mínimo val. (época {i + 1})")
        ax.set(title=rotulo, xlabel="época")
        ax.legend(fontsize=9)
    np.atleast_1d(eixos)[0].set_ylabel("perda (entropia cruzada)")
    fig.suptitle(titulo, fontsize=15, fontweight="bold")
    fig.tight_layout()
    _salvar(fig, nome_arquivo)


def ativacoes_iniciais(desvios: dict[str, list[float]]):
    """Desvio-padrão das ativações em cada camada, ANTES de treinar."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for cor, (rotulo, valores) in zip(CORES, desvios.items()):
        ax.plot(range(1, len(valores) + 1), valores, "o-", color=cor, lw=2, label=rotulo)
    ax.set_yscale("log")
    ax.set(title="Tamanho do sinal em cada camada antes do treino",
           xlabel="camada escondida", ylabel="desvio-padrão da ativação (escala log)")
    ax.set_xticks(range(1, len(valores) + 1))
    ax.legend()
    fig.tight_layout()
    _salvar(fig, "01a_ativacoes_iniciais")


def lr_range(testes: dict[str, dict]):
    """Perda (suavizada) x learning rate no LR range test."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for cor, (rotulo, r) in zip(CORES, testes.items()):
        ax.plot(r["lr"], r["perda"], color=cor, lw=2, label=rotulo)
        i = int(np.argmin(r["perda"]))
        ax.plot(r["lr"][i], r["perda"][i], "o", color=cor, ms=8)
        ax.annotate(f"mín. ≈ {r['lr'][i]:.0e}", (r["lr"][i], r["perda"][i]),
                    textcoords="offset points", xytext=(6, -16), color=cor, fontsize=10)
    ax.set_xscale("log")
    ax.set_ylim(top=3.0)
    ax.set(title="LR range test: perda enquanto o learning rate cresce",
           xlabel="learning rate (escala log)", ylabel="perda de treino (suavizada)")
    ax.legend()
    fig.tight_layout()
    _salvar(fig, "00_lr_range_test")


def formas_dos_escalonadores():
    """Como cada escalonador multiplica o learning rate ao longo do treino."""
    progresso = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for cor, (rotulo, nome) in zip(CORES, (("Constante", "constante"), ("Step (degraus)", "step"),
                                          ("Cosseno", "cosseno"), ("One-cycle", "onecycle"))):
        ax.plot(progresso * 100, [fator_do_learning_rate(nome, p) for p in progresso],
                color=cor, lw=2.5, label=rotulo)
    ax.set(title="Formato de cada escalonador", xlabel="progresso do treino (%)",
           ylabel="lr / lr inicial")
    ax.legend()
    fig.tight_layout()
    _salvar(fig, "03a_formas_escalonadores")


def mapa_otimizador_lr(execucoes: list[dict]):
    """Mapa de calor: acurácia de validação para cada otimizador x learning rate."""
    tabela_acc: dict[str, dict[float, float]] = {}
    for rotulo, grupo in _agrupar(execucoes).items():
        nome = rotulo.split(" | ")[0]
        lr = grupo[0]["config"]["lr"]
        accs = [r["resumo"].get("acc_val_final", np.nan) for r in grupo]
        tabela_acc.setdefault(nome, {})[lr] = 100 * np.nanmean(accs) if not np.all(np.isnan(accs)) else np.nan
    df = pd.DataFrame(tabela_acc).T.sort_index(axis=1)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(df.values, cmap="viridis", vmin=10, vmax=92, aspect="auto")
    ax.set_xticks(range(df.shape[1]), [f"{c:g}" for c in df.columns])
    ax.set_yticks(range(df.shape[0]), df.index)
    ax.grid(False)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            texto = "divergiu" if np.isnan(v) else f"{v:.1f}%"
            ax.text(j, i, texto, ha="center", va="center",
                    color="white" if (np.isnan(v) or v < 60) else "black", fontsize=12)
    ax.set(title="Acurácia de validação por otimizador e learning rate", xlabel="learning rate")
    fig.colorbar(im, ax=ax, label="acurácia (%)")
    fig.tight_layout()
    _salvar(fig, "05a_mapa_otimizador_lr")
    return df


def barras(execucoes: list[dict], titulo: str, nome_arquivo: str):
    """Acurácia de validação final de cada configuração (média ± desvio)."""
    grupos = _agrupar(execucoes)
    rotulos, medias, desvios = [], [], []
    for rotulo, grupo in grupos.items():
        accs = [100 * r["resumo"]["acc_val_final"] for r in grupo]
        rotulos.append(rotulo)
        medias.append(np.mean(accs))
        desvios.append(np.std(accs))
    ordem = np.argsort(medias)
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rotulos) + 1.5))
    cores = [CORES[0]] * len(rotulos)
    cores[ordem[-1]] = CORES[1]
    ax.barh(np.arange(len(rotulos)), np.array(medias)[ordem], xerr=np.array(desvios)[ordem],
            color=np.array(cores)[ordem], capsize=4)
    ax.set_yticks(np.arange(len(rotulos)), np.array(rotulos)[ordem])
    for y, (v, dp) in enumerate(zip(np.array(medias)[ordem], np.array(desvios)[ordem])):
        # rótulo depois da barra de erro, para não ficar por cima dela
        ax.text(v + dp + 0.04, y, f"{v:.2f}%", va="center", fontsize=11)
    ax.set_xlim(min(medias) - 1.0, max(medias) + 0.8)
    ax.set(title=titulo, xlabel="acurácia de validação final (%)")
    fig.tight_layout()
    _salvar(fig, nome_arquivo)


def matriz_confusao(matriz: list[list[int]], titulo: str):
    m = np.array(matriz)
    pct = 100 * m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=10,
                        color="white" if pct[i, j] > 50 else "black")
    ax.set(title=titulo, xlabel="classe prevista", ylabel="classe verdadeira")
    fig.tight_layout()
    _salvar(fig, "07b_matriz_confusao")


def exemplos(x: np.ndarray, rotulos_titulo: list[str], titulo: str, nome_arquivo: str, colunas: int = 8):
    """Grade de imagens 28x28 (desnormalizadas só para visualização)."""
    linhas = int(np.ceil(len(x) / colunas))
    fig, eixos = plt.subplots(linhas, colunas, figsize=(1.6 * colunas, 1.9 * linhas))
    for ax in np.atleast_1d(eixos).flat:
        ax.axis("off")
    for ax, img, rot in zip(np.atleast_1d(eixos).flat, x, rotulos_titulo):
        ax.imshow(img.reshape(28, 28), cmap="gray_r")
        ax.set_title(rot, fontsize=9)
    fig.suptitle(titulo, fontsize=14, fontweight="bold")
    fig.tight_layout()
    _salvar(fig, nome_arquivo)
