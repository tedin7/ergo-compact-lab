# ergo-compact-lab

Laboratorio separato da `antirez/ds4` (e isolato dalla PR `feat/ergo-dspark`) per la compressione scientifica e l'ottimizzazione runtime di **Amazon Ergo 1.1T (MoE, ReLU², SWA 3:1)** con feedback loop QA oggettivo.

## Ricetta Target Confermata — Candidato G (`207.55 GB` / `193.29 GiB`)
- **Non-routed protetti in `Q8_0`:** `tok_embeddings`, `lm_head` (`top-1 = 100%`), `attention`, `layer0_dense`.
- **Shared experts:** `Q4_K`.
- **Protetti in `FP32`/`BF16`:** router (`ffn_gate_inp`, `exp_probs_b`), sandwich norms, per-expert RMSNorm, residual blend.
- **Routed experts (63 layer MoE):**
  - Bordi `L1..4` e `L60..63` intatti `256/256` (`up=IQ2_XXS`, `down=Q2_K`).
  - 55 layer centrali `L5..59`: somma fissa `8.470` esperti (media `154/256`, `up=IQ2_XXS`, `down=IQ2_XXS`) con **REAP sequenziale** + allocazione non uniforme **SPARE** (`arXiv:2610.29662`, `k_l in [112, 224]`) e calibrazione `0.2:0.25:0.55` con **Token Rarity Weighting** (`arXiv:2610.27123`).

## Stato delle Fasi
- [x] **FASE 0** — Audit `ds4` (`origin/ergo` `7d40ef8`) e budget byte `Amazon-FMR/Ergo-bf16` (368.14 GB baseline → 207.55 GB Candidato G).
- [x] **FASE 1** — Suite QA `qa/eval_suite.py` (52 task) + baseline reale `amazon/ergo-1.0` via OpenRouter (`47/52 = 90.4%`: coding `95%`, math `93.3%`, JSON `100%`, NIAH `100%`).
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100 (`REAP` batte `REAM` su tutti i layer; scartati `1% outlier BF16` e `zero-skipping ReLU² block32`).
- [x] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`, commit `7b98e6c`): supporto `Q8_0`/`Q4_K`/`IQ2_XXS`/`Q2_K` per-layer, `ergo.layer_expert_counts` non uniforme, fix `CUBLAS_COMPUTE_32F_PEDANTIC` su A100 `sm_80` (`35/35` `test_ergo_gpu`), prefetch asincrono SP-MoE (`+26.9%` decode streaming lossless), `--reuse-gating` opt-in (`+8.3%`), `0` errori `compute-sanitizer --tool memcheck` su 5 suite.
- [ ] **FASE 4** — Assemblaggio streaming 64 layer con checkpointing + Feedback Loop QA Livello 2 (in corso).
- [ ] **FASE 5** — `REPORT_FINALE.md`, model card e micro-PR generiche per `antirez/ds4`.

## File di Controllo
- `RULES.md` — Vincoli operativi immutabili (zero pesi su Git/Drive, streaming a shard singolo, zero finti PASS).
- `PLAN.md` — Roadmap Fasi 0–5 e gate QA.
- `STATE.md` — Stato vivo del progetto.
- `DECISIONS.md` — Registro delle decisioni tecniche (`D001`–`D013`).
- `PHASE4_RESEARCH_ADDENDUM.md` — Integrazioni SPARE, Token Rarity Weighting ed EWU locale per la Fase 4.
- `metrics.json` — Metriche numeriche e benchmark completi.
