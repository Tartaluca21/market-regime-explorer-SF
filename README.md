# Market Regime Explorer

## Team

- **Luca Tartaglione (Lead)**
- Francesco Ferraro (Senior)
- Costantino Marzullo
- Lorenzo Spinola
- Luca Fargione


Come cambia il comportamento di azioni USA, Treasury a lunga scadenza e oro quando cambia il contesto di mercato? Il team ha confrontato tre modelli sugli stessi dati storici di SPY, TLT e GLD. Il [notebook 03](notebooks/03_hmm_and_validation.ipynb) raccoglie la timeline dei regimi, le probabilità giornaliere e il confronto finale. Grafici e tabelle sono già visibili nei notebook.

## Risultati per l’associazione

- **Descrizione del mercato.** Sulle 3.617 sedute utilizzabili dopo il periodo iniziale di calcolo delle feature, la configurazione principale del modello di Markov nascosto (HMM) distingue quattro stati. Le baseline selezionate individuano tre gruppi con K-Means e due componenti con la mistura gaussiana. I profili dei tre asset e le probabilità filtrate aiutano a interpretare gli stati e a riconoscere le date di classificazione incerta.
- **Previsione del rischio.** Il team ha verificato se le probabilità degli stati migliorano la stima del rischio di alta volatilità azionaria nelle cinque sedute successive. Sul blocco di test con finestre non sovrapposte, il Brier score passa da **0,1162** con la sola volatilità a **0,1206** aggiungendo l’HMM. Un valore più basso indica una previsione migliore. In questa verifica, gli stati aiutano a leggere il mercato ma non migliorano la previsione rispetto alla sola volatilità.
- **Limiti.** Il campione va dal 18 novembre 2004 al 1º aprile 2020 e comprende solo le prime settimane della crisi pandemica. Il team ha separato cronologicamente training, validazione e test (60/20/20). Il campione era già stato esplorato nella preparazione del progetto, quindi il test finale è una verifica storica a fini didattici.

**English summary.** The team identified four historical market states in its main HMM specification. Adding filtered state probabilities to a volatility-only forecast slightly worsened its test Brier score for high equity volatility over the following five sessions. Notebook 03 presents the evidence and the limits of this historical comparison.

## Percorso di lettura / Reading order

| Notebook | Contenuto |
|---|---|
| [01 · Dati e feature](notebooks/01_data_and_features.ipynb) | Controlli sui prezzi, analisi esplorativa e costruzione di 15 feature. Genera il file di input per le tappe successive. |
| [02 · Selezione e baseline](notebooks/02_selection_and_baselines.ipynb) | Selezione delle feature, standardizzazione sul training e confronto fra K-Means e GMM. |
| [03 · HMM e validazione](notebooks/03_hmm_and_validation.ipynb) | Scelta del modello, probabilità filtrate, profili dei regimi e verifica del rischio a cinque sedute. |

## Riprodurre l’analisi / Reproduce the analysis

Dalla radice del repository, con Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Su Windows PowerShell, creare l’ambiente con `py -3.12 -m venv .venv` e attivarlo con `.venv\Scripts\Activate.ps1`. In JupyterLab selezionare il kernel dell’ambiente ed eseguire tutti i blocchi di ciascun notebook nell’ordine **01 → 02 → 03**. Il primo scrive `results/features.csv`; il terzo salva, tra gli altri, `regime_profiles.csv`, `model_comparison.csv`, `forecast_comparison.csv` e le figure sotto `results/`. I parametri adottati dal team sono in `settings.json`.

## Dati

Il file incluso, `data/market_data.csv`, riunisce SPY, TLT e GLD sulle date comuni. Fonte indicata dal progetto originale: Oleh Onyshchak (jacksoncrow), versione 2, licenza dichiarata CC0. [Stock Market Dataset su Kaggle](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset)
