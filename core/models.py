"""Modelli, selezione e inferenza."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans 
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture 

BLOCCHI = ["train", "validation", "test"]


def indice_ordinamento(feature_names: list[str]) -> int:
    """Colonna usata per ordinare gli stati: la volatilità SPY se c'è, altrimenti la prima."""
    return feature_names.index("equity_volatility") if "equity_volatility" in feature_names else 0


def adatta_kmeans(prepared: dict[str, Any], k: int, seed: int):
    """Adatta K-Means con k gruppi sul SOLO training scalato, poi applica il modello
    (fermo, senza riaddestrarlo) a validation e test.
    I gruppi vengono rinumerati: 0 = volatilità SPY media più bassa, k-1 = più alta.
    Restituisce il modello e una Series di label con le date di tutti e tre i blocchi."""
    blocchi = prepared["scaled_blocks"]
    modello = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(blocchi["train"].to_numpy())

    # rinumerazione stabile dei gruppi in base al centro della volatilità SPY
    col = indice_ordinamento(prepared["feature_names"])
    ordine = np.argsort(modello.cluster_centers_[:, col])
    nuovo_numero = np.empty(k, dtype=int)
    nuovo_numero[ordine] = np.arange(k)
    modello.cluster_centers_ = modello.cluster_centers_[ordine]
    modello.labels_ = nuovo_numero[modello.labels_]

    label = pd.concat([pd.Series(modello.predict(blocchi[b].to_numpy()), index=blocchi[b].index)
                       for b in BLOCCHI])
    label.name = "kmeans_state"
    return modello, label

def adatta_gmm(prepared: dict[str, Any], k: int, seed: int, covariance_type: str = "diag"):
    """Adatta una Gaussian Mixture con k componenti (covarianze diagonali) sul SOLO training,
    poi la applica, ferma, a validation e test.
    Restituisce (modello, label, probabilità, info). Se il fit fallisce, modello/label/probabilità
    sono None e info contiene l'errore: così anche i fit falliti restano registrati."""
    blocchi = prepared["scaled_blocks"]
    info = {"k": k, "seed": seed, "stato": "ok", "errore": ""}
    try:
        modello = GaussianMixture(n_components=k, covariance_type=covariance_type,
                                  random_state=seed, max_iter=500).fit(blocchi["train"].to_numpy())
    except Exception as e:
        info["stato"], info["errore"] = "fallito", repr(e)
        return None, None, None, info

    # rinumerazione: 0 = volatilità SPY media più bassa
    col = indice_ordinamento(prepared["feature_names"])
    ordine = np.argsort(modello.means_[:, col])
    for attr in ["weights_", "means_", "covariances_", "precisions_", "precisions_cholesky_"]:
        setattr(modello, attr, getattr(modello, attr)[ordine])

    prob = pd.concat([pd.DataFrame(modello.predict_proba(blocchi[b].to_numpy()), index=blocchi[b].index,
                                   columns=[f"gmm_probability_{i}" for i in range(k)])
                      for b in BLOCCHI])
    label = prob.to_numpy().argmax(axis=1)
    label = pd.Series(label, index=prob.index, name="gmm_state")

    info["convergenza"] = bool(modello.converged_)
    info["iterazioni"] = int(modello.n_iter_)
    info["varianza_minima"] = float(modello.covariances_.min())
    return modello, label, prob, info

def confronta_baseline(prepared: dict[str, Any], settings: dict[str, Any]) -> pd.DataFrame:
    """Prova K-Means e GMM per ogni numero di gruppi e seed dei settings, sugli stessi input
    e le stesse date. Misura tutto su training e validation (MAI sul test).
    Regola di scelta dichiarata:
    - seed: il migliore sul training (K-Means: inerzia minima; GMM: log-likelihood massima);
    - numero di gruppi: il migliore sulla validation (K-Means: silhouette massima;
      GMM: BIC di validation minimo)."""
    cfg = settings["baselines"]
    blocchi = prepared["scaled_blocks"]
    x_val = blocchi["validation"].to_numpy()
    n_feat = x_val.shape[1]
    righe = []

    for k in cfg["cluster_counts"]:
        for seed in cfg["seeds"]:
            # --- K-Means ---
            km, lab = adatta_kmeans(prepared, k, seed)
            riga = {"modello": "kmeans", "k": k, "seed": seed, "stato": "ok", "convergenza": True,
                    "inerzia_train": km.inertia_,
                    "silhouette_validation": silhouette_score(x_val, lab.loc[blocchi["validation"].index])}
            righe.append(_aggiungi_label(riga, lab, blocchi, k))

            # --- GMM ---
            gmm, lab, prob, info = adatta_gmm(prepared, k, seed, cfg["gmm_covariance_type"])
            riga = {"modello": "gmm", "k": k, "seed": seed, "stato": info["stato"], "errore": info["errore"]}
            if gmm is not None:
                n_parametri = (k - 1) + 2 * k * n_feat          # pesi + medie + varianze
                ll_val = gmm.score(x_val) * len(x_val)          # log-likelihood totale sulla validation
                riga.update({
                    "convergenza": info["convergenza"], "varianza_minima": info["varianza_minima"],
                    "loglik_train": gmm.score(blocchi["train"].to_numpy()) * len(blocchi["train"]),
                    "loglik_validation": ll_val,
                    "bic_validation": -2 * ll_val + n_parametri * np.log(len(x_val)),
                })
                riga = _aggiungi_label(riga, lab, blocchi, k)
            righe.append(riga)

    tab = pd.DataFrame(righe)
    tab["miglior_seed"] = False
    tab["scelto"] = False
    for modello, metrica_seed, verso_seed, metrica_k, verso_k in [
        ("kmeans", "inerzia_train", "min", "silhouette_validation", "max"),
        ("gmm", "loglik_train", "max", "bic_validation", "min"),
    ]:
        validi = tab[(tab["modello"] == modello) & (tab["stato"] == "ok") & (tab["convergenza"] == True)]
        migliori = [g[metrica_seed].idxmin() if verso_seed == "min" else g[metrica_seed].idxmax()
                    for _, g in validi.groupby("k")]
        tab.loc[migliori, "miglior_seed"] = True
        finalisti = tab.loc[migliori, metrica_k]
        tab.loc[finalisti.idxmin() if verso_k == "min" else finalisti.idxmax(), "scelto"] = True
    return tab


def _aggiungi_label(riga: dict, label: pd.Series, blocchi: dict, k: int) -> dict:
    """Occupazione minima e numero di cambi di label su training e validation."""
    for b in ["train", "validation"]:
        lab = label.loc[blocchi[b].index].to_numpy()
        quote = np.bincount(lab, minlength=k) / len(lab)
        riga[f"quota_min_{b}"] = quote.min()
        riga[f"stati_vuoti_{b}"] = int((quote == 0).sum())
        riga[f"cambi_{b}"] = int((lab[1:] != lab[:-1]).sum())
    return riga

def fit_baselines(prepared: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Confronta tutte le configurazioni (confronta_baseline), poi riaddestra sul training
    il K-Means e la GMM scelti. Stessi input e stesso scaler che userà l'HMM.
    Restituisce i modelli ("kmeans", "gmm"), le label e le probabilità con le date
    e la tabella di confronto."""
    confronto = confronta_baseline(prepared, settings)
    scelti = confronto[confronto["scelto"]].set_index("modello")

    k_km, seed_km = int(scelti.loc["kmeans", "k"]), int(scelti.loc["kmeans", "seed"])
    k_gmm, seed_gmm = int(scelti.loc["gmm", "k"]), int(scelti.loc["gmm", "seed"])
    kmeans, label_km = adatta_kmeans(prepared, k_km, seed_km)
    gmm, label_gmm, prob_gmm, _ = adatta_gmm(prepared, k_gmm, seed_gmm,
                                            settings["baselines"]["gmm_covariance_type"])
    return {
        "kmeans": kmeans,
        "gmm": gmm,
        "kmeans_labels": label_km,
        "gmm_labels": label_gmm,
        "gmm_probabilities": prob_gmm,
        "comparison": confronto,
        "feature_names": prepared["feature_names"],
    }


def nuovo_budget(settings: dict[str, Any]) -> dict[str, int]:
    """Contatore condiviso dei tentativi HMM per tutta la pipeline (massimo nei settings).
    Ogni chiamata a fit conta, anche se fallisce: va passato a tutte le fit_hmm_candidates."""
    return {"usati": 0, "massimo": int(settings["hmm"]["max_fit_attempts"])}


def _ordina_stati_hmm(modello: Any, col: int) -> Any:
    """Rinumera gli stati: 0 = media (scalata) della volatilità SPY più bassa, K-1 = più alta.
    Si usano solo i parametri stimati sul training, quindi l'ordine resta fisso."""
    ordine = np.argsort(modello.means_[:, col])
    modello.startprob_ = modello.startprob_[ordine]
    modello.transmat_ = modello.transmat_[np.ix_(ordine, ordine)]
    modello.means_ = modello.means_[ordine]
    modello._covars_ = modello._covars_[ordine]
    return modello


def varianze_diagonali(modello: Any) -> np.ndarray:
    """Varianze (K x F) di un GaussianHMM diagonale."""
    return np.array([np.diag(c) for c in modello.covars_])


def fit_hmm_candidates(prepared: dict[str, Any], settings: dict[str, Any],
                       subset_name: str = "principale",
                       budget: dict[str, int] | None = None) -> tuple[list[Any], pd.DataFrame]:
    """Adatta HMM Gaussiani diagonali (2-4 stati x 3 seed dei settings) sul SOLO training
    di un sottoinsieme di input. Ogni tentativo consuma il budget globale, anche se fallisce;
    non si fanno retry. Restituisce i modelli (None se il fit è fallito), allineati alle righe
    della diagnostica: log-likelihood, warning, occupazione, varianze e convergenza
    (tolleranza raggiunta) distinta dal raggiungimento del limite di iterazioni."""
    import logging
    import warnings
    from hmmlearn.hmm import GaussianHMM

    cfg = settings["hmm"]
    if budget is None:
        budget = nuovo_budget(settings)
    x_train = prepared["scaled_blocks"]["train"].to_numpy()
    col = indice_ordinamento(prepared["feature_names"])

    # hmmlearn segnala alcuni problemi con il modulo logging invece che con warnings
    class _Raccogli(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.WARNING)
            self.messaggi: list[str] = []

        def emit(self, record):
            self.messaggi.append(record.getMessage())

    modelli, righe = [], []
    for k in cfg["state_counts"]:
        for seed in cfg["seeds"]:
            riga = {"subset": subset_name, "n_states": k, "seed": seed, "n_features": x_train.shape[1]}
            if budget["usati"] >= budget["massimo"]:
                riga.update({"stato": "saltato_budget", "tentativo": np.nan})
                modelli.append(None)
                righe.append(riga)
                continue
            budget["usati"] += 1
            riga["tentativo"] = budget["usati"]

            raccogli = _Raccogli()
            logger = logging.getLogger("hmmlearn")
            logger.addHandler(raccogli)
            try:
                with warnings.catch_warnings(record=True) as avvisi:
                    warnings.simplefilter("always")
                    modello = GaussianHMM(n_components=k, covariance_type=cfg["covariance_type"],
                                          n_iter=cfg["max_iterations"], tol=cfg["tolerance"],
                                          random_state=seed).fit(x_train)
            except Exception as errore:
                riga.update({"stato": "fallito", "errore": repr(errore)})
                modelli.append(None)
                righe.append(riga)
                continue
            finally:
                logger.removeHandler(raccogli)

            modello = _ordina_stati_hmm(modello, col)
            storia = list(modello.monitor_.history)
            tolleranza_ok = len(storia) >= 2 and (storia[-1] - storia[-2]) < cfg["tolerance"]
            limite = modello.monitor_.iter >= cfg["max_iterations"]
            occupazione = modello.predict_proba(x_train).mean(axis=0)   # smoothing, solo diagnostica
            varianze = varianze_diagonali(modello)
            testi = [str(a.message) for a in avvisi] + raccogli.messaggi

            riga.update({
                "stato": "ok", "errore": "",
                "loglik_train": float(modello.score(x_train)),
                "n_obs_train": len(x_train),
                "iterazioni": int(modello.monitor_.iter),
                "convergenza_tolleranza": bool(tolleranza_ok),
                "limite_iterazioni": bool(limite and not tolleranza_ok),
                "n_warning": len(testi),
                "warning": " | ".join(dict.fromkeys(testi))[:500],
                "occupazione_min_train": float(occupazione.min()),
                "occupazione_train": ";".join(f"{q:.3f}" for q in occupazione),
                "varianza_min": float(varianze.min()),
                "varianza_max": float(varianze.max()),
                "persistenza_min": float(np.diag(modello.transmat_).min()),
            })
            modelli.append(modello)
            righe.append(riga)
    return modelli, pd.DataFrame(righe)


def _densita_log_gaussiane(modello: Any, x: np.ndarray) -> np.ndarray:
    """log N(x_t | mu_k, diag(var_k)) per ogni data t e stato k (matrice T x K)."""
    medie = modello.means_                     # K x F
    varianze = varianze_diagonali(modello)     # K x F
    diff = x[:, None, :] - medie[None, :, :]
    return -0.5 * (x.shape[1] * np.log(2 * np.pi)
                   + np.log(varianze).sum(axis=1)[None, :]
                   + (diff ** 2 / varianze[None, :, :]).sum(axis=2))


def filter_probabilities(model: Any, observations: pd.DataFrame,
                         previous_posterior: Any | None = None) -> pd.DataFrame:
    """Filtro in avanti (causale): P(stato_t | x_1..x_t).
    - primo dato: prior = startprob_ se non c'è un posterior precedente,
      altrimenti previous_posterior @ transmat_ (continuità fra blocchi);
    - poi prior_t = posterior_(t-1) @ transmat_.
    Le densità si combinano in log con log-sum-exp, per stabilità numerica.
    log_predictive_density_t = log p(x_t | x_1..x_(t-1)).
    Restituisce probability_0..K-1 e log_predictive_density alle stesse date."""
    x = observations.to_numpy(dtype=float)
    k = model.n_components
    if previous_posterior is None:
        prior = np.asarray(model.startprob_, dtype=float)
    else:
        prior = np.asarray(previous_posterior, dtype=float) @ model.transmat_

    log_b = _densita_log_gaussiane(model, x)
    posterior = np.empty((len(x), k))
    log_pred = np.empty(len(x))
    with np.errstate(divide="ignore"):
        for t in range(len(x)):
            log_congiunta = np.log(prior) + log_b[t]
            massimo = log_congiunta.max()
            log_c = massimo + np.log(np.exp(log_congiunta - massimo).sum())
            posterior[t] = np.exp(log_congiunta - log_c)
            log_pred[t] = log_c
            prior = posterior[t] @ model.transmat_

    out = pd.DataFrame(posterior, index=observations.index,
                       columns=[f"probability_{i}" for i in range(k)])
    out["log_predictive_density"] = log_pred
    return out


def filtra_blocchi(model: Any, scaled_blocks: dict[str, pd.DataFrame],
                   blocchi: list[str] | None = None) -> pd.DataFrame:
    """Filtro continuo su più blocchi consecutivi: il primo dato di ogni blocco
    usa il posterior dell'ultimo dato del blocco precedente. Aggiunge la colonna split."""
    pezzi, ultimo = [], None
    for nome in blocchi or BLOCCHI:
        f = filter_probabilities(model, scaled_blocks[nome], ultimo)
        ultimo = f.filter(like="probability_").iloc[-1].to_numpy()
        f.insert(0, "split", nome)
        pezzi.append(f)
    return pd.concat(pezzi)


def select_hmm(candidates: list[Any], diagnostics: pd.DataFrame,
               prepared: dict[str, Any], settings: dict[str, Any],
               occupazione_minima: float = 0.02) -> dict[str, Any]:
    """Regola dichiarata (stessi input e stesso scaler per tutti i candidati):
    1) validi: fit riuscito, convergenza per tolleranza (non per limite di iterazioni)
       e ogni stato con almeno il 2% di occupazione attesa sul training;
    2) seed: per ogni numero di stati, log-likelihood di training massima;
    3) numero di stati: densità predittiva (filtro continuo dal training) media
       sulla validation massima. Il test non viene mai letto.
    Restituisce il modello scelto e la diagnostica con le colonne della scelta."""
    diag = diagnostics.copy().reset_index(drop=True)
    blocchi = prepared["scaled_blocks"]
    diag["valido"] = ((diag["stato"] == "ok") & diag["convergenza_tolleranza"].fillna(False).astype(bool)
                      & (diag["occupazione_min_train"] >= occupazione_minima))

    diag["loglik_validation_media"] = np.nan
    for i, modello in enumerate(candidates):
        if modello is not None:
            f = filtra_blocchi(modello, blocchi, ["train", "validation"])
            diag.loc[i, "loglik_validation_media"] = f.loc[f["split"] == "validation",
                                                           "log_predictive_density"].mean()

    diag["miglior_seed"] = False
    diag["scelto"] = False
    validi = diag[diag["valido"]]
    if validi.empty:
        raise ValueError("Nessun HMM valido fra i candidati")
    migliori = [g["loglik_train"].idxmax() for _, g in validi.groupby("n_states")]
    diag.loc[migliori, "miglior_seed"] = True
    scelto = diag.loc[migliori, "loglik_validation_media"].idxmax()
    diag.loc[scelto, "scelto"] = True

    return {
        "model": candidates[scelto],
        "n_states": int(diag.loc[scelto, "n_states"]),
        "seed": int(diag.loc[scelto, "seed"]),
        "indice": int(scelto),
        "diagnostics": diag,
        "feature_names": prepared["feature_names"],
    }
