# DECISIONS.md — Registro Decisioni Tecniche (Feedback Loop)

Ogni decisione presa (o strategia scartata) viene registrata qui in poche righe per evitare di ripetere esperimenti falliti tra sessioni Colab diverse.

---

### [2026-12-02] D001 — Progetto separato da `feat/ergo-dspark`
- **Decisione:** Tenere il laboratorio di compressione in `/tmp/ergo-compact-lab` e isolare eventuali patch runtime sul branch `exp/ergo-compact-support`.
- **Motivo:** Non inquinare la PR di `Ergo-dspark` gia pronta su `antirez/ds4` e separare il modello community potato dalle micro-PR generiche per `ds4`.

### [2026-12-02] D002 — Esclusione di SLBF dal run 64-layer su Colab
- **Decisione:** Non usare SLBF (Shared Low-rank Basis Factorization) per comprimere i 63 layer MoE su Colab; puntare al tournament tra REAP non uniforme e REAM sequenziale.
- **Motivo:** SLBF richiede ottimizzazione iterativa pesante per ogni coppia `(layer, proiezione)` (incompatibile col timeout 24h di Colab su 126 coppie da 256 esperti) e non ha interazione validata con quantizzazione a 2-bit.

### [2026-12-02] D003 — Mix calibrazione `0.0 : 0.3 : 0.7` (C4 : Math : Code) + hold-out separato
- **Decisione:** Usare come baseline di calibrazione per REAP/REAM il mix orientato a GEN (`0.0 : 0.3 : 0.7`), affiancato da un set hold-out generale/italiano per monitorare il trade-off MC vs GEN.
- **Motivo:** Le evidenze sperimentali mostrano che C4 favorisce MC ma penalizza fortemente GEN/coding, mentre il mix `0 : 0.3 : 0.7` massimizza la tenuta su codice e ragionamento.

### [2026-12-02] D004 — Stop di controllo obbligatorio a fine Fase 2
- **Decisione:** Fermare l'agente dopo il tournament sui 6 layer campione prima di avviare lo streaming dei 64 layer (2,2 TB di sorgente BF16).
- **Motivo:** Evitare di consumare ore di GPU G4 se i numeri per-layer mostrano gia che il target `<= 195 GB` richiede un compromesso di qualita inaccettabile.

### [2026-12-03] D005 — VM GPU Colab A100-SXM4-40GB per Fase 2 dopo HTTP 503 su G4/H100
- **Decisione:** Eseguire il tournament di Fase 2 sulla VM Colab `NVIDIA A100-SXM4-40GB` (`40.4 GiB` VRAM, `CUDA 13.0`, `81 GiB` RAM free, `236 GB` `/tmp` free).
- **Motivo:** I runtime Colab G4 e H100 hanno restituito HTTP 503; la A100-SXM4-40GB ha `/tmp` e RAM sufficienti per lo streaming dei 6 layer campione senza bloccare l'avanzamento.

### [2026-12-03] D006 — Fix parser `<think>` / `\boxed{}` in `qa/eval_suite.py` e baseline reale OpenRouter
- **Decisione:** Aggiornare il parser `<think>` e `\boxed{}` in `qa/eval_suite.py` (15/15 unit test, 52/52 mock) e fissare la baseline reale su `amazon/ergo-1.0` via OpenRouter (`47/52 = 90.4%`: coding `95%`, math `93.3%`, think_closure `100%`, JSON `100%`, NIAH `100%`, Italian `40%` per keyword check rigoroso, `1` collapse su `c_03_gcd` in `<think>`).
- **Motivo:** Avere una baseline misurata e riproducibile su `amazon/ergo-1.0` prima di valutare i layer compressi e il modello finale.

### [2026-12-03] D007 — Formula esatta `ERGO_MIX` e quantizzatore GPU `IQ2_XXS` verificato contro `quants.c`
- **Decisione:** Adottare la formula esatta `ERGO_MIX` da `metal/ergo.metal:258-260` (`norm * sigmoid(g) + residual * sqrt((1+branch)/(1+exp(g)))`) e il quantizzatore GPU `IQ2_XXS` su codebook esatto `iq2xxs_grid[256]` verificato contro `quants.c`.
- **Motivo:** Garantire fedelta numerica bit-esatta rispetto al runtime `ds4` (`origin/ergo`) durante la simulazione di quantizzazione e il tournament su GPU.

### [2026-12-03] D008 — Vincitore Axis 2: REAP sequenziale non uniforme; scartati 1% outlier BF16 e zero-skipping ReLU^2 block32
- **Decisione:** Adottare **REAP sequenziale non uniforme** in Fase 4. Scartare **1% outlier BF16** su `lm_head`/`down_proj` (guadagno marginale `+0.0001..0.0005` cos; meglio `Q8_0` su `lm_head` che da `top1=100%`) e **zero-skipping ReLU^2 a blocchi 32** in Fase 3 (`block32_zero_frac = 0.0%` sui layer centrali 20/40/63 nonostante `62-66%` zeri non strutturati).
- **Motivo:** REAP non uniforme batte REAM su tutti e 4 i layer MoE (L1/L20/L40/L63) a ogni taglio (20-50%), mentre il ricalcolo sequenziale delle attivazioni riduce il drift.

### [2026-12-03] D009 — Revisione obbligatoria calibrazione prima di Fase 4
- **Decisione:** In Fase 4 sostituire il mix `0.0:0.3:0.7` con mix `0.2:0.25:0.55` (C4/IT : Math : Code) su `>= 4.096-8.192` token con imatrix damping/smoothing e protezione edge `L1..4` a `256/256` (o max `10-20%` solo se hold-out `>= 0.985`).
- **Motivo:** Il mix `0.0:0.3:0.7` (zero C4/italiano, `1024` token) ha provocato overfit hold-out su Layer 1 (`routed_hold = 0.912` al 20%, `0.673` al 30%) e su `imat_down` (`IQ2_XXS` L1 `0.9637` vs `Q2_K` `0.9847`).

### [2026-12-03] D010 — Stop di controllo fine Fase 2 e verdetto onesto `<= 195 GB`
- **Decisione:** Fermarsi allo stop di controllo di fine Fase 2 prima di toccare `ds4` o avviare i 64 layer, presentando il verdetto `CONDITIONAL_PASS_HIGH_RISK` per il target `<= 195 GB`.
- **Motivo:** Il target `<= 195 GB` e tecnicamente raggiungibile (`190.04 GB` / `176.99 GiB` Candidato E con Edge `256/256`, oppure `187.10 GB` / `174.25 GiB` Candidato A con Attention `Q8_0` e Edge `205/256`), MA con rischio residuo di regressione end-to-end sui 64 layer completi (per `118-132` esperti inattivi nei layer centrali saltati e `Q4_K` attention L40 `branch=0.9901`). Fallback certificabile pronto a `207.55 GB` (`193.29 GiB`) o `219.49 GB`.
