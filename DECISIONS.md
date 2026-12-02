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
