"""Proiezione degli stati e piccolo esperimento sul rischio."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BLOCCHI = ["train", "validation", "test"]


def predict_next_states(model: Any, probabilities: pd.DataFrame) -> pd.DataFrame:
    """pi_(t+1|t) = pi_(t|t) @ A: distribuzione degli stati alla seduta successiva,
    calcolata con i dati fino a t (stessa data t, stesso ordine degli stati).
    Non è una label osservata né una previsione di crisi."""
    cols = [c for c in probabilities.columns if c.startswith("probability_")]
    if len(cols) != model.n_components:
        raise ValueError(f"Servono {model.n_components} colonne probability_*, trovate {len(cols)}")
    cols = sorted(cols, key=lambda c: int(c.rsplit("_", 1)[1]))
    prossime = probabilities[cols].to_numpy() @ model.transmat_
    return pd.DataFrame(prossime, index=probabilities.index,
                        columns=[f"next_probability_{i}" for i in range(model.n_components)])


def build_risk_targets(prices: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Alla data t: volatilità annualizzata (ddof=1, sqrt(252)) dei 5 rendimenti SPY
    successivi r_(t+1)..r_(t+5). Le ultime 5 date restano NaN.
    target_end è la data dell'ultimo rendimento usato, per scartare le origini
    il cui target attraversa la fine di un blocco. La soglia NON si calcola qui."""
    h = settings["risk_forecast"]["horizon_sessions"]
    r = prices["equity"].pct_change(fill_method=None)
    futura = r.rolling(h, min_periods=h).std(ddof=1).shift(-h) * np.sqrt(settings["annualization_days"])
    fine = pd.Series(prices.index, index=prices.index).shift(-h)
    return pd.DataFrame({"future_volatility": futura, "target_end": fine})


def _origini_valide(target: pd.DataFrame, split_dates: dict[str, Any], date: pd.Index) -> pd.Series:
    """Blocco di ogni origine, NaN se il target finisce oltre la fine del suo blocco."""
    blocco = pd.Series(np.nan, index=date, dtype="object")
    for nome in BLOCCHI:
        b = split_dates[nome]
        dentro = (date >= pd.Timestamp(b["start"])) & (date <= pd.Timestamp(b["end"]))
        ok = target.loc[date, "target_end"] <= pd.Timestamp(b["end"])
        blocco[dentro & ok.to_numpy()] = nome
    return blocco


def _metriche(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"brier": brier_score_loss(y, p),
            "average_precision": average_precision_score(y, p) if y.any() else np.nan,
            "n_obs": len(y), "n_positive": int(y.sum()), "prevalence": y.mean()}


def evaluate_risk_forecast(features: pd.DataFrame, probabilities: pd.DataFrame,
                           target: pd.DataFrame, split_dates: dict[str, Any],
                           settings: dict[str, Any]) -> pd.DataFrame:
    """Evento: volatilità SPY dei prossimi 5 rendimenti sopra il 75° percentile dei target
    di training validi. Tre modelli: prevalenza di training; logit su equity_volatility
    corrente (20 sedute); stessa logit + K-1 probabilità HMM filtrate (causali).
    Fit sul training, C scelto sulla validation (Brier minimo), poi validation e test.
    Si ripete tutto con origini non sovrapposte (passo prefissato nei settings)."""
    cfg = settings["risk_forecast"]
    prob_cols = sorted([c for c in probabilities.columns if c.startswith("probability_")],
                       key=lambda c: int(c.rsplit("_", 1)[1]))[1:]   # K-1: niente collinearità
    date = features.index.intersection(probabilities.index)
    blocco = _origini_valide(target, split_dates, date)
    dati = pd.concat([features.loc[date, ["equity_volatility"]], probabilities.loc[date, prob_cols],
                      target.loc[date, ["future_volatility"]], blocco.rename("split")], axis=1)
    dati = dati[dati["split"].notna() & dati["future_volatility"].notna()]

    soglia = dati.loc[dati["split"] == "train", "future_volatility"].quantile(cfg["high_risk_quantile"])
    dati["y"] = (dati["future_volatility"] > soglia).astype(int)

    specifiche = {"logit_volatility": ["equity_volatility"],
                  "logit_volatility_hmm": ["equity_volatility"] + prob_cols}
    righe = []
    for schema, passo in [("overlapping", 1), ("non_overlapping", cfg["nonoverlap_step"])]:
        # passo fisso dall'inizio di ogni blocco, deciso prima di guardare i risultati
        parti = {b: dati[dati["split"] == b].iloc[::passo] for b in BLOCCHI}
        y = {b: parti[b]["y"].to_numpy() for b in BLOCCHI}

        prevalenza = y["train"].mean()
        for b in ["validation", "test"]:
            righe.append({"scheme": schema, "model": "train_prevalence", "split": b, "C": np.nan,
                          "threshold": soglia, **_metriche(y[b], np.full(len(y[b]), prevalenza))})

        for nome, colonne in specifiche.items():
            def adatta(c):
                return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000)).fit(
                    parti["train"][colonne].to_numpy(), y["train"])
            brier_val = {c: brier_score_loss(y["validation"],
                                             adatta(c).predict_proba(parti["validation"][colonne].to_numpy())[:, 1])
                         for c in cfg["logistic_C"]}
            c_scelto = min(brier_val, key=brier_val.get)
            modello = adatta(c_scelto)
            for b in ["validation", "test"]:
                p = modello.predict_proba(parti[b][colonne].to_numpy())[:, 1]
                righe.append({"scheme": schema, "model": nome, "split": b, "C": c_scelto,
                              "threshold": soglia, **_metriche(y[b], p)})
    return pd.DataFrame(righe)
