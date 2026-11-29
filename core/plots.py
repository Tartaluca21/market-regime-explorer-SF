"""Grafici e file di presentazione."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

NOMI = {"equity": "SPY (azioni USA)", "bond": "TLT (Treasury lunghi)", "gold": "GLD (oro)"}


# --- Grafici esplorativi (notebook 01) ---

def grafico_prezzi_base100(prices: pd.DataFrame):
    """Prezzi adjusted ribasati a 100 alla prima data, in scala logaritmica."""
    base100 = prices / prices.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(11, 4))
    for col in base100.columns:
        ax.plot(base100.index, base100[col], linewidth=1.3, label=NOMI.get(col, col))
    ax.set_yscale("log")
    ax.set_ylabel("Prezzo adjusted, base 100 (scala log)")
    ax.set_title(f"Prezzi ribasati a 100 · {prices.index[0]:%d/%m/%Y} – {prices.index[-1]:%d/%m/%Y}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def grafico_distribuzioni(returns: pd.DataFrame, limite: float = 8):
    """Istogrammi dei rendimenti giornalieri (%) per ogni asset."""
    fig, axes = plt.subplots(1, len(returns.columns), figsize=(12, 3.5), sharey=True)
    for ax, col in zip(axes, returns.columns):
        r = returns[col].dropna() * 100
        ax.hist(r, bins=100)
        ax.set_title(NOMI.get(col, col))
        ax.set_xlabel("Rendimento giornaliero (%)")
        ax.set_xlim(-limite, limite)
    axes[0].set_ylabel("Numero di giorni")
    fig.suptitle(f"Distribuzione dei rendimenti giornalieri (asse x tagliato a ±{limite}%)")
    fig.tight_layout()
    return fig


def grafico_correlazioni(corr: pd.DataFrame, titolo: str):
    """Heatmap di una matrice di correlazione con i valori scritti nelle celle."""
    n = len(corr)
    fig, ax = plt.subplots(figsize=(1.5 + 1.1 * n, 1 + 1.0 * n))
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax)
    ax.set_title(titolo)
    fig.tight_layout()
    return fig

# --- Grafici dei gruppi (notebook 02) ---

COLORI_GRUPPI = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def grafico_timeline_gruppi(indice: pd.Series, label: pd.Series, titolo: str,
                            confini: dict[str, Any] | None = None):
    """Linea dell'indice (es. SPY base 100, scala log) con lo sfondo colorato
    secondo il gruppo assegnato ogni giorno, e linee verticali all'inizio di validation e test."""
    label = label.loc[indice.index]
    k = int(label.max()) + 1
    fig, ax = plt.subplots(figsize=(11, 4))
    # sfondo: un rettangolo colorato per ogni tratto consecutivo con lo stesso gruppo
    valori = label.to_numpy()
    date = label.index
    inizio = 0
    for i in range(1, len(valori) + 1):
        if i == len(valori) or valori[i] != valori[inizio]:
            fine = date[i] if i < len(valori) else date[-1]
            ax.axvspan(date[inizio], fine, color=COLORI_GRUPPI[valori[inizio] % 4], alpha=0.25, linewidth=0)
            inizio = i
    ax.plot(indice.index, indice, color="black", linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("SPY, base 100 (scala log)")
    if confini:
        for nome in ["validation", "test"]:
            data = pd.Timestamp(confini[nome]["start"])
            ax.axvline(data, color="grey", linestyle="--", linewidth=1)
            ax.text(data, ax.get_ylim()[1], f" inizio {nome}", va="top", fontsize=8, color="grey")
    for g in range(k):
        ax.fill_between([], [], color=COLORI_GRUPPI[g % 4], alpha=0.5, label=f"gruppo {g}")
    ax.legend(loc="upper left", ncol=k, fontsize=8)
    ax.set_title(titolo)
    fig.tight_layout()
    return fig
# --- Grafici HMM e valutazione (notebook 03) ---

def _ombreggia_stati(ax, label: pd.Series, alpha: float = 0.22):
    """Sfondo colorato per ogni tratto consecutivo con la stessa label."""
    valori, date = label.to_numpy(), label.index
    inizio = 0
    for i in range(1, len(valori) + 1):
        if i == len(valori) or valori[i] != valori[inizio]:
            fine = date[i] if i < len(valori) else date[-1]
            ax.axvspan(date[inizio], fine, color=COLORI_GRUPPI[int(valori[inizio]) % 4],
                       alpha=alpha, linewidth=0)
            inizio = i


def _linee_confini(ax, confini: dict[str, Any] | None):
    if not confini:
        return
    for nome in ["validation", "test"]:
        data = pd.Timestamp(confini[nome]["start"])
        ax.axvline(data, color="grey", linestyle="--", linewidth=1)
        ax.text(data, 1.0, f" inizio {nome}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="grey")


def _nome_stato(i: int, nomi: dict[int, str] | None) -> str:
    return f"stato {i}" + (f" · {nomi[i]}" if nomi and i in nomi else "")


def build_charts(prices: pd.DataFrame, results: dict[str, Any],
                 settings: dict[str, Any]) -> dict[str, Any]:
    """Figure con nomi stabili:
    - prezzi_stati: prezzi adjusted base 100 (scala log) con lo stato HMM filtrato;
    - probabilita_hmm: probabilità filtrate (causali) impilate, somma = 1;
    - entropia_hmm: entropia normalizzata e media mobile a 20 sedute;
    - profili_training: rendimento e volatilità annualizzati (%) per stato, solo training;
    - transizioni: matrice A e durata teorica 1/(1-a_ii) vs durata media osservata delle label.
    results: {"regime_results", "profiles", "model", "boundaries", "state_names" (opz.)}"""
    import numpy as np

    tab = results["regime_results"]
    if "date" in tab.columns:
        tab = tab.set_index("date")
    modello = results["model"]
    confini = results.get("boundaries")
    nomi = results.get("state_names")
    k = modello.n_components
    periodo = f"{tab.index[0]:%d/%m/%Y} – {tab.index[-1]:%d/%m/%Y}"
    figure: dict[str, Any] = {}

    # 1) prezzi con lo stato HMM
    p = prices.loc[tab.index]
    base100 = p / p.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _ombreggia_stati(ax, tab["hmm_state"])
    for col in base100.columns:
        ax.plot(base100.index, base100[col], linewidth=1.2, label=NOMI.get(col, col))
    for i in range(k):
        ax.fill_between([], [], color=COLORI_GRUPPI[i % 4], alpha=0.5, label=_nome_stato(i, nomi))
    ax.set_yscale("log")
    ax.set_ylabel("Prezzo adjusted, base 100 (scala log)")
    ax.set_title(f"Prezzi ribasati e stato HMM filtrato (dati fino a t) · {periodo}")
    _linee_confini(ax, confini)
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    figure["prezzi_stati"] = fig

    # 2) probabilità filtrate
    cols = [f"hmm_probability_{i}" for i in range(k)]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.stackplot(tab.index, tab[cols].T.to_numpy(), colors=[COLORI_GRUPPI[i % 4] for i in range(k)],
                 labels=[_nome_stato(i, nomi) for i in range(k)], alpha=0.85)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilità filtrata")
    ax.set_title(f"Probabilità HMM filtrate P(stato_t | dati fino a t) · {periodo}")
    _linee_confini(ax, confini)
    ax.legend(loc="upper left", ncol=k, fontsize=8)
    fig.tight_layout()
    figure["probabilita_hmm"] = fig

    # 3) entropia
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(tab.index, tab["hmm_entropy"], color="#9aa5b1", linewidth=0.6, label="giornaliera")
    ax.plot(tab.index, tab["hmm_entropy"].rolling(20).mean(), color="#243447", linewidth=1.4,
            label="media mobile 20 sedute")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Entropia normalizzata (0-1)")
    ax.set_title("Incertezza del filtro HMM: 0 = uno stato certo, 1 = stati equiprobabili")
    _linee_confini(ax, confini)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    figure["entropia_hmm"] = fig

    # 4) profili sul training
    prof = results["profiles"]
    prof = prof[(prof["model"] == "hmm") & (prof["split"] == "train")].set_index("state")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    larghezza = 0.8 / 3
    for j, (metrica, titolo) in enumerate([("ann_return_pct", "Rendimento medio annualizzato (%)"),
                                           ("ann_volatility_pct", "Volatilità annualizzata (%)")]):
        for a_i, a in enumerate(["equity", "bond", "gold"]):
            axes[j].bar(np.arange(k) + (a_i - 1) * larghezza, prof[f"{a}_{metrica}"], larghezza,
                        label=NOMI[a])
        axes[j].set_xticks(range(k), [f"{_nome_stato(i, nomi).replace(' · ', chr(10))}\n({prof.loc[i, 'n_days']} gg)"
                                      for i in range(k)], fontsize=8)
        axes[j].axhline(0, color="black", linewidth=0.8)
        axes[j].set_title(titolo)
    axes[0].legend(fontsize=8)
    fig.suptitle("Profili HMM sul training: statistiche dello stesso giorno, non rendimenti di una strategia")
    fig.tight_layout()
    figure["profili_training"] = fig

    # 5) transizioni e durate
    from .validation import durate_osservate
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    im = axes[0].imshow(modello.transmat_, cmap="Blues", vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            v = modello.transmat_[i, j]
            axes[0].text(j, i, f"{v:.3f}", ha="center", va="center",
                         color="white" if v > 0.5 else "black", fontsize=9)
    axes[0].set_xticks(range(k), [f"a {j}" for j in range(k)])
    axes[0].set_yticks(range(k), [f"da {i}" for i in range(k)])
    axes[0].grid(False)
    axes[0].set_title("Matrice di transizione A (stimata sul training)")
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    teorica = 1 / (1 - np.diag(modello.transmat_))
    osservata = durate_osservate(tab["hmm_state"].astype(int)).groupby(level=0).mean().reindex(range(k))
    x = np.arange(k)
    axes[1].bar(x - 0.2, teorica, 0.4, label="teorica 1/(1-a_ii)", color="#2a78d6")
    axes[1].bar(x + 0.2, osservata, 0.4, label="osservata (tratti di label filtrate)", color="#eb6834")
    axes[1].set_xticks(x, [_nome_stato(i, nomi).replace(" · ", "\n") for i in range(k)], fontsize=8)
    axes[1].set_ylabel("Sedute")
    axes[1].set_title("Durata attesa vs durata media osservata")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    figure["transizioni"] = fig
    return figure


def export_figures(charts: dict[str, Any], output_dir: Path) -> None:
    """Salva ogni figura come PNG (150 dpi) e PDF in output_dir, con il suo nome stabile.
    Non rifà nessun calcolo: esporta solo le figure già costruite."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for nome, fig in charts.items():
        fig.savefig(output_dir / f"{nome}.png", dpi=150, bbox_inches="tight")
        fig.savefig(output_dir / f"{nome}.pdf", bbox_inches="tight")
