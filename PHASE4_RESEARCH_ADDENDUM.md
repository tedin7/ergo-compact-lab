# PHASE4_RESEARCH_ADDENDUM.md — Integrazioni Ricerca Ottobre 2026 per Fase 4 (`Candidato G`)

> **Nota di sincronizzazione sicura:** Questo file e stato aggiunto su Google Drive mentre la **Fase 3** era in corso, per evitare duplicati o conflitti di scrittura con `DECISIONS.md` / `STATE.md` / `PLAN.md` gestiti dall'agente via `rclone`. All'avvio della **Fase 4**, l'agente deve integrare `D012` in `DECISIONS.md` e applicare queste specifiche nella pipeline di assemblaggio dei 64 layer.

---

## Decisione proposta da registrare in `DECISIONS.md` come `D012`

### [2026-12-03] D012 — Allocazione SPARE (entropia di routing) + Rarity Weighting / EWU locale per Fase 4 (`Candidato G`)
- **Decisione:** Mantenere invariato il budget dimensionale del **Candidato G (`207.55 GB` / `193.29 GiB`)** — bordi `L1..4` e `L60..63` intatti `256/256` (`down=Q2_K`), media `154/256` sui 55 layer centrali `L5..59` (`down=IQ2_XXS`), `tok_embeddings`/`lm_head`/`attention`/`layer0` in `Q8_0`, `shared_experts` in `Q4_K` — ma potenziare lo streaming di Fase 4 con due tecniche training-free da letteratura ottobre 2026:
  1. **SPARE (`arXiv:2610.29662` — Sparsity Allocation via Routing Entropy):** sostituire il taglio piatto `154/256` sui 55 layer centrali `L5..59` con un'allocazione **non uniforme guidata dal routing entropy gap** $S_\ell = \log K - \bar{H}_\ell$ (con $K = 8$):
     - Layer centrali a bassa entropia / alta specializzazione ($S_\ell$ alto) -> piu esperti preservati (es. `176..208`).
     - Layer centrali ad alta entropia / alta ridondanza ($S_\ell$ basso) -> taglio piu profondo (es. `112..136`), mantenendo la somma totale dei 55 layer centrali pari a `55 * 154 = 8.470` esperti (identico peso finale `207.55 GB` / `193.29 GiB`).
     - Vincoli di sicurezza: clamp per layer `k_l in [112, 224]` (multipli puliti se utile) e bordi `L1..4`, `L60..63` bloccati a `256/256`.
  2. **Token Rarity Weighting + test locale EWU (`arXiv:2610.27123` — Reconstruction-Optimized Pruning):**
     - Nel calcolo degli score REAP sulla calibrazione `0.2:0.25:0.55` (`>= 4.096-8.192` token), applicare un peso inversamente proporzionale alla frequenza dell'esperto (*token rarity weighting*) per non cancellare esperti specializzati rari (coding edge-case e italiano).
     - Valutare su 1-2 layer campione all'inizio di Fase 4 se un **Expert Weight Update (EWU)** locale sui `down_proj` sopravvissuti (prima della quantizzazione `IQ2_XXS`) migliora la cosine hold-out a costo computazionale trascurabile (< 30s/layer); se porta guadagno netto, abilitarlo in streaming sui 55 layer centrali.
- **Scartato esplicitamente:** Router Calibration / Router KD / MoRA (`arXiv:2610.00367`, `arXiv:2603.02217`) perche richiedono backpropagation end-to-end sull'intero modello 1.1T (incompatibile con singola GPU Colab).
- **Conferma strategica (`arXiv:2607.16721` — Half the Experts, All the Code):** su NVIDIA DGX Spark conviene quantizzare fino a ~3 bit prima di potare e potare sotto quella soglia; conferma la scelta del Candidato G (2-bit `IQ2_XXS`/`Q2_K` + pruning REAP/SPARE invece di scendere a 1.5 bit).
- **Dipendenza da Fase 3:** richiede il supporto a `num_experts` variabile per layer in `ds4` (`exp/ergo-compact-support`), gia previsto nel Mini-Prompt 2.

---

## Requisito operativo per Fase 4 (2 passate leggere vs 1 passata)
- Per calcolare l'allocazione globale SPARE sui 55 layer centrali `L5..59` servono gli $S_\ell$ di tutti i layer prima di fissare `k_l`:
  - **Opzione preferita (veloce):** durante la passata di raccolta attivazioni/entropia, calcolare `H_bar_l` e `S_l` per ogni layer mentre si propagano i token di calibrazione, oppure usare una stima iniziale dai router weights / passata di calibrazione e poi fissare il vettore `k[0..63]` prima della scrittura del GGUF.
  - Salvare in `metrics.json` (sotto `phase4_full_64_layers.spare_allocation`) il vettore completo `k[0..63]` e le entropie `H_bar[0..63]` per piena riproducibilita.
