"""Valutazione e profili degli stati."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

MODELLI = ["kmeans", "gmm", "hmm"]
BLOCCHI = ["train", "validation", "test"]
ASSET = ["equity", "bond", "gold"]
COPPIE = [("equity", "bond"), ("equity", "gold"), ("bond", "gold")]

# Ruolo di ogni blocco nella valutazione: non sono tre "test" equivalenti
RUOLO_BLOCCO = {
    "train": "retrospettivo (dati usati per il fit)",
    "validation": "selezione (usato per scegliere K)",
    "test": "holdout illustrativo (scelte congelate)",
}


def _tabella_risultati(results: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Accetta il dizionario dei risultati o direttamente la tabella regime_results."""
    tab = results["regime_results"] if isinstance(results, dict) else results
    if "date" in tab.columns:
        tab = tab.set_index("date")
    return tab


def entropia(probabilita: pd.DataFrame) -> pd.Series:
    """Entropia di Shannon normalizzata in [0, 1]: 0 = un solo stato certo, 1 = tutti uguali."""
    p = probabilita.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    return pd.Series(h / np.log(p.shape[1]), index=probabilita.index)


def durate_osservate(label: pd.Series) -> pd.Series:
    """Lunghezza (in sedute) di ogni tratto consecutivo con la stessa label, indicizzata per stato."""
    gruppi = label.ne(label.shift()).cumsum()
    tratti = label.groupby(gruppi).agg(["first", "size"])
    return tratti.set_index("first")["size"].rename_axis("stato")


def build_regime_profiles(prices: pd.DataFrame, results: dict[str, Any] | pd.DataFrame,
                          settings: dict[str, Any], piccolo: int = 20) -> pd.DataFrame:
    """Profilo di TUTTI e tre gli asset per (modello, blocco, stato).
    I rendimenti giornalieri si calcolano sui prezzi completi PRIMA del raggruppamento
    (così il rendimento del primo giorno di un tratto usa il prezzo del giorno prima).
    Unità: rendimenti medi giornalieri in %, rendimenti e volatilità annualizzati in %,
    correlazioni adimensionali. Sono statistiche contemporanee, non rendimenti di una strategia."""
    tab = _tabella_risultati(results)
    giorni_anno = settings["annualization_days"]
    rendimenti = prices[ASSET].pct_change(fill_method=None)
    dati = tab.join(rendimenti, how="left")
    if dati[ASSET].isna().any().any():
        raise ValueError("Rendimenti mancanti per alcune date dei risultati: join sbagliato")

    righe = []
    for modello in [m for m in MODELLI if f"{m}_state" in tab.columns]:
        k = int(tab[f"{modello}_state"].max()) + 1
        for blocco in BLOCCHI:
            parte = dati[dati["split"] == blocco]
            for stato in range(k):
                g = parte[parte[f"{modello}_state"] == stato]
                n = len(g)
                riga = {"model": modello, "split": blocco, "state": stato, "n_days": n,
                        "share": n / len(parte) if len(parte) else np.nan,
                        "piccolo_campione": n < piccolo}
                for a in ASSET:
                    r = g[a]
                    riga[f"{a}_mean_daily_return_pct"] = r.mean() * 100 if n else np.nan
                    riga[f"{a}_ann_return_pct"] = r.mean() * giorni_anno * 100 if n else np.nan
                    riga[f"{a}_ann_volatility_pct"] = (r.std(ddof=1) * np.sqrt(giorni_anno) * 100
                                                       if n > 1 else np.nan)
                for a, b in COPPIE:
                    riga[f"{a}_{b}_correlation"] = g[a].corr(g[b]) if n > 2 else np.nan
                righe.append(riga)
    profili = pd.DataFrame(righe)
    # controllo: ogni giorno di ogni blocco contato una e una sola volta per modello
    conteggi = profili.groupby(["model", "split"])["n_days"].sum()
    attesi = tab["split"].value_counts()
    for (modello, blocco), n in conteggi.items():
        if n != attesi.get(blocco, 0):
            raise ValueError(f"Conteggi sbagliati per {modello}/{blocco}: {n} != {attesi.get(blocco, 0)}")
    return profili


def evaluate_model(results: dict[str, Any], settings: dict[str, Any]) -> pd.DataFrame:
    """Confronto dei tre modelli per blocco, con criteri espliciti:
    occupazione (quota min/max), switching (cambi per 100 sedute, durata media dei tratti),
    incertezza (confidenza ed entropia normalizzata, solo per i modelli probabilistici),
    densità predittiva HMM media e accordo fra seed (ARI medio contro il seed scelto,
    sulle stesse date). Il test si guarda solo dopo la selezione: confidenza alta
    non vuol dire accuratezza predittiva.
    results: {"regime_results": tabella, "seed_labels": {modello: {seed: Series}},
              "selected_seeds": {modello: seed}}"""
    tab = _tabella_risultati(results)
    seed_labels = results.get("seed_labels", {}) if isinstance(results, dict) else {}
    scelti = results.get("selected_seeds", {}) if isinstance(results, dict) else {}

    righe = []
    for modello in [m for m in MODELLI if f"{m}_state" in tab.columns]:
        k = int(tab[f"{modello}_state"].max()) + 1
        prob_cols = [c for c in tab.columns if c.startswith(f"{modello}_probability_")]
        for blocco in BLOCCHI:
            parte = tab[tab["split"] == blocco]
            lab = parte[f"{modello}_state"].astype(int)
            quote = np.bincount(lab, minlength=k) / max(len(lab), 1)
            cambi = int((lab.to_numpy()[1:] != lab.to_numpy()[:-1]).sum())
            riga = {
                "model": modello, "split": blocco, "ruolo": RUOLO_BLOCCO[blocco],
                "start": parte.index[0].strftime("%Y-%m-%d") if len(parte) else "",
                "end": parte.index[-1].strftime("%Y-%m-%d") if len(parte) else "",
                "n_obs": len(parte), "n_states": k,
                "occupancy_min": quote.min(), "occupancy_max": quote.max(),
                "empty_states": int((quote == 0).sum()),
                "switches": cambi,
                "switches_per_100": cambi / max(len(lab) - 1, 1) * 100,
                "mean_run_length": durate_osservate(lab).mean() if len(lab) else np.nan,
            }
            if prob_cols:
                p = parte[prob_cols]
                riga["mean_confidence"] = p.max(axis=1).mean()
                riga["mean_entropy"] = entropia(p).mean()
                riga["share_confidence_below_0.6"] = (p.max(axis=1) < 0.6).mean()
            if modello == "hmm" and "hmm_log_predictive_density" in parte:
                riga["mean_log_predictive_density"] = parte["hmm_log_predictive_density"].mean()

            # accordo fra seed: ARI contro il seed scelto, solo sulle date del blocco
            altri = {s: l for s, l in seed_labels.get(modello, {}).items() if s != scelti.get(modello)}
            if altri and scelti.get(modello) in seed_labels.get(modello, {}):
                rif = seed_labels[modello][scelti[modello]].loc[parte.index]
                ari = [adjusted_rand_score(rif, l.loc[parte.index]) for l in altri.values()]
                riga["seed_ari_mean"] = float(np.mean(ari))
                riga["seed_ari_min"] = float(np.min(ari))
            righe.append(riga)
    return pd.DataFrame(righe)
