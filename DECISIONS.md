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

### [2026-12-03] D011 — Conferma utente: Candidato G (207.55 GB / 193.29 GiB) e avvio Fase 3
- **Decisione:** Avviare Fase 3 e Fase 4 con il **Candidato G (`207.55 GB` / `193.29 GiB`)**:
  - **Non-routed / dense:** `tok_embeddings`, `lm_head`, `attention` (`attn_qkv`, `attn_output`), `layer0_dense` (`ffn_up`, `ffn_down`) in `Q8_0`; `shared_experts` (`ffn_up_shexp`, `ffn_down_shexp`) in `Q4_K`; router (`ffn_gate_inp` `BF16`, `exp_probs_b` `F32`), norms e residual blend protetti in `FP32`/`BF16`.
  - **Routed experts:** bordi `L1..4` e `L60..63` intatti `256/256` (`up=IQ2_XXS`, `down=Q2_K`); 55 layer centrali `L5..59` a `154/256` (taglio 40% REAP sequenziale, `up=IQ2_XXS`, `down=IQ2_XXS`).
  - **Calibrazione confermata per Fase 4 (da D009):** mix `0.2:0.25:0.55` (C4/IT : Math : Code) su `>= 4.096-8.192` token con imatrix damping.
  - **Scope Fase 3:** branch isolato `exp/ergo-compact-support` in `/tmp/ds4-runtime` (da `origin/ergo` `7d40ef8`, senza toccare `feat/ergo-dspark`); esclusi `1% outlier BF16` e `zero-skipping ReLU^2 block32` (gia scartati in D008); SWA 3:1 ring-buffer invariata (gia bounded da audit Fase 0).
- **Motivo:** Conferma utente a valle dello stop di controllo D010 per privilegiare la tenuta end-to-end certificabile sui 64 layer con margine di sicurezza sotto 210 GB.

### [2026-12-03] D012 — Completamento Fase 3 su A100 `sm_80` (`exp/ergo-compact-support`, commit `7b98e6c`)
- **Decisione:** Chiudere la Fase 3 con esito `PASS` 100% su `NVIDIA A100-SXM4-40GB` (`CUDA 13.0`, branch `exp/ergo-compact-support` `7b98e6c` da `origin/ergo` `7d40ef8`) integrando:
  - Supporto kernel + grafo per `Q8_0` (`type 8`), `Q4_K` (`type 12`), `IQ2_XXS` (`type 16`), `Q2_K` (`type 10`) per-layer e conteggi esperti non uniformi (`ergo.layer_expert_counts`), con allocazione `all_resident` exact-byte (`-32.2%` VRAM esperti su 8L Mini-Ergo, ~`10.0 GB` risparmiati su 64L Candidato G).
  - Fix `CUBLAS_COMPUTE_32F_PEDANTIC` in `ergo_bf16_matmul_cuda` su A100 `sm_80` (risolve il fallimento upstream `type 30 batch 17` da `0.215628` a `0.142679`, `test_ergo_gpu` `35/35 PASS`).
  - Prefetch asincrono SP-MoE lossless sotto `--ssd-streaming` (`+26.9%` decode tok/s `70.6 -> 89.6` con `cache=16`, `562/768` prefetch hits, `memcmp == 0` su tutte e 5 le varianti streaming/chunked).
  - Opzione opt-in `--reuse-gating` (`+8.3%` decode tok/s a `alpha=0.25`, disabilitata di default e forzata OFF a `--temp 0` per identita bit-a-bit).
  - Fix chiave piatta `ergo.expert_preload_order` in `assembler/build_compact_gguf.py` (`l_idx * max_experts + e_idx`).
- **Motivo:** Tutte le suite (`test_ergo_quant`, `test_ergo_gpu` 35/35, `test_ergo_session`, `test_ergo_cli`, `test_ergo_compact --oracle` `min_cos=0.99993205` `8/8 top1`), `compute-sanitizer --tool memcheck` (5 suite, `0` errori) e identita `--temp 0` sono passate senza regressioni.

### [2026-12-03] D013 — Avvio Fase 4: Candidato G + SPARE (entropia di routing) + Token Rarity Weighting + test EWU locale su A100-40GB
- **Decisione:** Avviare la Fase 4 mantenendo invariato il budget del **Candidato G (`207.55 GB` / `193.29 GiB`)** — bordi `L1..4` e `L60..63` intatti `256/256` (`up=IQ2_XXS`, `down=Q2_K`), media `154/256` sui 55 layer centrali `L5..59` (`up=IQ2_XXS`, `down=IQ2_XXS`, somma fissa `55 * 154 = 8.470` esperti), `tok_embeddings`/`lm_head`/`attention`/`layer0` in `Q8_0`, `shared_experts` in `Q4_K`, router/norms/residual blend protetti in `FP32`/`BF16` — integrando le tecniche training-free di `PHASE4_RESEARCH_ADDENDUM.md`:
  - **Allocazione SPARE (`arXiv:2610.29662`):** sui 55 layer centrali `L5..59`, allocazione non uniforme guidata dal routing entropy gap $S_\ell = \log(8) - \bar{H}_\ell$, con clamp `k_l in [112, 224]` e somma esatta `8.470`, sfruttando `ergo.layer_expert_counts` implementato in Fase 3.
  - **Calibrazione D009 + Token Rarity Weighting (`arXiv:2610.27123`):** mix `0.2:0.25:0.55` (C4/IT : Math : Code) su `>= 4.096-8.192` token con imatrix damping e peso inverso alla frequenza sugli score REAP per preservare esperti rari (coding edge-case e italiano).
  - **Test rapido EWU locale (`arXiv:2610.27123`):** valutazione all'inizio di Fase 4 su 1-2 layer centrali (`down_proj` prima di `IQ2_XXS`, `< 30s/layer`), abilitato sui centrali solo se porta guadagno netto su cosine hold-out.
  - **Scartato esplicitamente:** Router Calibration / Router KD / MoRA (backprop end-to-end su 1.1T incompatibile con singola GPU Colab); scelta confermata strategicamente da `arXiv:2607.16721`.
  - **Provisioning GPU Fase 4:** Colab `G4` (`3` tentativi HTTP 503) e `H100` (`2` tentativi HTTP 503) non disponibili; fallback su `NVIDIA A100-SXM4-40GB` (`40 GiB` VRAM, `83 GiB` RAM, `235 GiB` `/tmp` liberi) con caricamento e QA in `--ssd-streaming` + prefetch asincrono SP-MoE.
- **Motivo:** Massimizzare la qualita end-to-end entro il budget invariato del Candidato G senza backprop end-to-end, adattando l'esecuzione al runtime A100-40GB disponibile tramite streaming su SSD.

### [2026-12-04] D014 — Override utente: staging temporaneo `.gguf` su Drive per trasferimento A100 -> G4/H100
- **Decisione:** Su autorizzazione esplicita dell'utente (2026-12-04), consentire lo staging temporaneo di `/tmp/ergo-compact.gguf` (`207.52 GB`) su Google Drive in una cartella dedicata esterna a `Progetti/ergo-compact-lab` (es. `gdrive:_tmp_ergo_g4_transfer/`), suddiviso in `32` chunk verificati via SHA256 tramite `rclone rcat`, per trasferire il modello dalla VM Colab A100 alla VM G4/H100 durante il hunting della GPU. `gdrive:Progetti/ergo-compact-lab` e GitHub (`tedin7/ergo-compact-lab`) restano rigorosamente leggeri (zero pesi/binari), e la cartella temporanea su Drive va rimossa a trasferimento completato.
- **Motivo:** Evitare di dover rigenerare il `.gguf` da `207.52 GB` in caso di cambio runtime Colab (A100 -> G4/H100), garantendo integrita end-to-end dei chunk e pulizia post-trasferimento.

### [2026-12-04] D015 — Ottimizzazione runtime CUDA discreta (Patch `0002`, commit `06bb5f1` su `exp/ergo-compact-support`)
- **Decisione:** Applicare la Patch `0002` (`patches/0002-Ergo-discrete-CUDA-device-VRAM-slabs-async-pinned-H2.patch`, commit `06bb5f1` su `exp/ergo-compact-support`, diff combinato in `patches/exp-ergo-compact-support.diff`, zero push su `antirez/ds4`) su `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h` e `ds4_ergo_graph.inc` con quattro interventi coordinati:
  1. `cudaMalloc` puro (`ds4_gpu_tensor_alloc`) per GPU CUDA discrete non-Spark (`!ds4_gpu_device_is_spark()`, overridabile via `DS4_ERGO_FORCE_MANAGED`), due slab contigui in device VRAM (`slot_up_slab`, `slot_down_slab`) suddivisi con `ds4_gpu_tensor_view` (eliminando ~`12.5 GiB` di frammentazione da allineamento VMM a `2 MiB` su `7,700` chiamate `cudaMalloc` e le allocazioni lazy in inferenza) e `4 GiB` di headroom VRAM in `ergo_memory_budget`.
  2. Uploader asincrono pinned per-thread (`ds4_ergo_uploader`: `cudaStreamNonBlocking` + staging `cudaMallocHost` da `16 MiB` con fallback `posix_memalign`/`malloc`) per sovrapporre gli upload H2D al compute su stream 0 senza sincronizzarlo.
  3. Soppressione automatica di `O_DIRECT` su CUDA discreta quando `host_bytes + budget >= model.size` (overridabile via `DS4_ERGO_FORCE_DIRECT`) per sfruttare la Linux OS page cache nei prefill ampi invece di bypassarla verso disco.
  4. Eviction `POSIX_FADV_DONTNEED` dei pesi residenti in VRAM (`~17.5 GiB`, escluso `E_BIAS` mmap'd) dopo `ergo_model_load` + pinning automatico in VRAM dei layer MoE iniziali (`L1..L4`, `1,024` coppie di esperti = `18.75 GiB`, `age = UINT64_MAX`, anch'essi rimossi dalla page cache) cosi che i restanti `155.23 GiB` di esperti stiano al 100% nella page cache OS da `173 GiB` (`+17.8 GiB` di margine).
- **Motivo:** Su Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, CUDA 13.0, `95.6 GiB` VRAM, `176 GiB` RAM), `cudaMallocManaged` (`ds4_gpu_tensor_alloc_managed`) in `ds4_ergo_graph.inc` raddoppiava `93 GiB` di host RAM sottraendoli alla page cache (`83 GiB`), causando thrashing su disco (`258 MB/s`) a `0.11–0.13 tok/s` decode e `0.17 tok/s` prefill, oltre a `~12.5 GiB` di spreco VMM e overflow della page cache (`193.3 GiB > 174 GiB`). Con la Patch `0002`: `make test-ergo-gpu` `35/35 PASS`, `VmHWM`/`VmRSS` `93 GiB -> 0.41 GiB` (`-99.5%`, `173 GiB` page cache disponibile), VRAM `93,299 / 97,887 MiB` (`4.5 GiB` headroom, `3,850` coppie = `70.50 GiB`), prefill 61 tok `0.17 tok/s (424.7s) -> 8.10–10.58 tok/s (5.77–7.53s)` (`48x–62x`), decode warm `0.11–0.13 tok/s -> 1.89–2.17 tok/s` avg (`2.94 tok/s` peak chunk, `15x–23x`). Suite QA Livello 2 `52/52` (`--think-mode default --max-tokens 2048`) avviata su `ergo-fast-g4` (`phase4_g4_full52_qa.json`).

### [2026-12-04] D016 — Ottimizzazioni kernel CUDA 100%-lossless e pipeline H2D (Patch `0003` e `0004`, commit `05d70b0` / `b423b56` su `exp/ergo-compact-support`)
- **Decisione:** Applicare le Patch `0003` (`patches/0003-Ergo-CUDA-shared-IQ2-grid-popc-signs-vectorized-Q8-Q.patch`, commit `05d70b0`) e `0004` (`patches/0004-Ergo-CUDA-Split-K-Flash-Decoding-65x-parallel-float4.patch`, commit `b423b56`) sul branch locale `exp/ergo-compact-support` (zero push su `antirez/ds4`), mantenendo parita numerica 100%-lossless:
  - **Patch `0003` (`05d70b0`):** eliminata la serializzazione a 32 vie su `__constant__` in `metal/ergo.metal` `IQ2_XXS` tramite `__shared__` split da `2 KB` (`s_grid_lo[256]`, `s_grid_hi[256]`) + segni di parita `__popc` a 1 ciclo (`128/128` bit-identici a `cuda_ksigns_iq2xs`); aggiunti `kernel_ergo_project_t` / `kernel_ergo_project4_t` specializzati a compile-time su `<TYPE>`, caricamenti attivazioni `float4` (`LDG.128`) per `IQ2_XXS`/`Q2_K`/`Q4_K`/`Q8_0` e unroll a 8 blocchi su `Q8_0`; uploader H2D potenziato a 8 worker di lettura (`ERGO_IO_WORKERS=8`) + DMA pinned double-buffered overlapped `up`/`down` (`buf[2]`, singolo `cudaStreamSynchronize`) con `DS4_ERGO_MMAP_COPY=1` opzionale (`pread` mantenuto default per evitare serializzazione di page fault `MAP_PRIVATE` su `mmap_lock`); compilazione nativa `CUDA_ARCH=sm_120` (`-gencode arch=compute_120a,code=sm_120a`).
  - **Patch `0004` (`b423b56`):**
    1. **Split-K Flash-Decoding per `ERGO_ATTN`** (`b=1`, `len >= 64`, fino a 32 split -> fino a 2,048 blocchi, riduzione esatta online-softmax in FP32).
    2. **`kernel_ergo_rows_reduce_fast` multi-warp (`512` thread, `float4`) e `kernel_ergo_rows_elem_fast` multi-block (`float4`)**, oltre allo skip di `ERGO_GATHER` quando `rows==1 && map[0]==0`.
    3. **`kernel_ergo_project_t` a 8 warp (`256` thread/blocco)** per saturare la banda GDDR7.
    4. **Zero `malloc/free` per-layer** (`router_ids`, `router_cursor`, `map_row_views[64]`) + **prefetch SP-MoE solo in decode (`b==1`)** affinche il prefill non attivi il circuit breaker `<25%`.
- **Motivo:** Il micro-benchmark per-kernel su RTX PRO 6000 Blackwell (`sm_120`, CUDA 13.0) ha identificato **l'83% del tempo totale di decode** in due colli di bottiglia: `ERGO_ATTN` (16 blocchi su 188 SM con loop seriale sulla sequenza KV: `142.28 ms/tok` a `pos=1024`, `546.19 ms/tok` a `pos=3072`) e `ergo_rows` a 1 warp (`151.11 ms/tok`, inclusi `41.35 ms/tok` di `ERGO_GATHER` ridondante a `b=1`). Con le Patch `0003` + `0004`:
  - `ERGO_ATTN` Split-K Flash-Decoding: `pos=128` `15.03 -> 2.37 ms` (**`6.3x`**), `pos=1024` `142.28 -> 3.57 ms` (**`39.9x`**), `pos=3072` `546.19 -> 8.40 ms` (**`65.0x`**), parita CPU-vs-GPU `max_abs_err = 1.9e-6 .. 3.8e-6 PASS` (incluso KV ring wrap `pos=300, cap=256`).
  - `TOTAL ergo_rows (b=1)`: **`151.11 -> 8.67 ms` (`17.4x`)** (`ERGO_GATHER` `41.35 -> 0 ms`, `ERGO_ROUTE` `51.81 -> 4.36 ms`, `ERGO_RELU2` `23.01 -> 1.50 ms`, `ERGO_MIX` `14.29 -> 1.34 ms`, `ERGO_NORM` `12.58 -> 1.20 ms`, `ERGO_SUM` `8.06 -> 0.28 ms`), parita `ERGO_MIX max_abs_err = 3.58e-7 PASS` e `ERGO_SUM max_abs_err = 0.000e+00 PASS`.
  - Banda `kernel_ergo_project_t` 8-warp & H2D: `Q8_0 head` **`1,418.5 GB/s`** (79% del picco GDDR7 Blackwell `1,792 GB/s`), `Q4_K shared` **`1,060.3 GB/s`**, `Q8_0 QKV` **`922.6 GB/s`**, `IQ2_XXS down` `0.059 -> 0.046 ms` (`+28%`), `Pinned H2D` **`54.1 GB/s`** (PCIe Gen5).
  - `make test-ergo-gpu`: **35/35 PASS** (`~2e-6` max error).

### [2026-12-04] D017 — Audit forense QA Livello 2 52/52, verdetto onesto condizionato, chiusura Fase 5 e policy `CONTRIBUTING.md` per micro-PR `antirez/ds4`
- **Decisione:** Chiudere la Fase 4 e la Fase 5 registrando il verdetto onesto condizionato (`CONDITIONAL_PASS`, zero falsi PASS) basato sulla suite completa `qa/phase4_g4_full52_qa.json` (`--think-mode default --max-tokens 2048` su G4 Blackwell `OPT4 sm_120a`), e vincolare qualsiasi futura micro-PR upstream su `antirez/ds4` al rispetto integrale di `CONTRIBUTING.md`:
  1. **Risultati QA Livello 2 `52/52` vs baseline BF16 OpenRouter (`qa/openrouter_baseline.json`):**
     - **Totale:** **`44/52 (84.6%)`** automated FAIL vs BF16 **`47/52 (90.4%)`** (`-5.8 pp`, **`49/52 = 94.2%`** accordo task-per-task). Consumo totale: `8,412` prompt + `30,719` completion = `39,131` token in `2,571.08s`.
     - **Coding (Py+C):** `18/20 (90.0%)` PASS (`12/12` Python 100%, `6/8` C) vs BF16 `19/20 (95.0%)` (`-5.0 pp`).
     - **Math:** `12/15 (80.0%)` PASS vs BF16 `14/15 (93.3%)` (`-13.3 pp`).
     - **Think closure:** `15/15 (100.0%)` PASS vs BF16 `15/15 (100.0%)` (`0.0 pp`).
     - **Strict JSON:** `10/10 (100.0%)` PASS vs BF16 `10/10 (100.0%)` (`0.0 pp`).
     - **NIAH (`>512` tok: `1,650` & `3,212` tok):** `2/2 (100.0%)` PASS vs BF16 `2/2 (100.0%)` (`0.0 pp`).
     - **Italian (keyword check automatico):** `2/5 (40.0%)` FAIL vs BF16 `2/5 (40.0%)` (`0.0 pp` delta — `5/5` italiano nativo fluido verificato manualmente).
     - **Collassi:** `3` flag dell'euristica automatica (`py_04_merge_intervals`, `py_05_coin_change`, `c_05_kadane`), tutti e 3 falsi positivi su task PASS -> **veri collassi degenerati = `0/52`** (vs `1` su BF16 `c_03_gcd`).
     - **Esatte 3 regressioni reali vs BF16:** `c_07_crc32` (`0xEDB88321` vs `0xEDB88320`), `math_04` (`lambda=3` vs `6`), `math_14` (`gcd=42` vs `21`).
  2. **Benchmark end-to-end `OPT4 sm_120a` su RTX PRO 6000 Blackwell (`95.6 GiB` VRAM, `176 GiB` RAM):**
     - `VmRSS`: `0.41–0.84 GiB` (vs `93.0 GiB` baseline pre-Patch `0002`).
     - VRAM: `93,303–93,333 / 97,887 MiB` (`4.5 GiB` margine).
     - Disk read steady: `0.0 MB/s` (`173–174 GiB` Linux OS page cache).
     - Prefill: `33.52 tok/s` (`64` tok) fino a `133.53–142.91 tok/s` (`3,212` tok `niah_2048` — fino a `840x` rispetto a `0.17 tok/s` baseline).
     - Decode: `9.2–10.1 tok/s` sostenuto (`11.94 tok/s` peak chunk, `9.36 tok/s` a `ctx=3,312` — `70x–92x` rispetto a `0.11–0.13 tok/s` baseline).
  3. **Raccomandazione conservativa:** Per workload sensibili ad aritmetica esatta / costanti bit-level, raccomandare un fallback conservativo da **`~255–280 GB`** (es. `down_proj` centrale a `Q2_K` o pruning meno aggressivo).
  4. **Policy `CONTRIBUTING.md` per `antirez/ds4`:** Nessuna PR upstream verra aperta su `antirez/ds4` senza aver eseguito e superato l'intera suite richiesta (`make test`, `make cpu`, `make cuda-regression`, `ds4-bench`) ed ottenuto approvazione esplicita dell'utente.
- **Motivo:** Garantire trasparenza assoluta sui numeri reali misurati (evitando falsi PASS su `44/52`), documentare il salto prestazionale end-to-end su Blackwell (`70x–840x`) e proteggere la qualita delle eventuali micro-PR verso `antirez/ds4`.

### [2026-12-04] D018 — Ottimizzazioni CUDA lossless 0005–0008 su `exp/ergo-compact-support` (`b15a6ef`..`6dfa820`)
- **Decisione:** Applicare in locale su `exp/ergo-compact-support` (zero push verso `antirez/ds4`) le quattro patch CUDA 100% lossless `0005`, `0006`, `0007` e `0008` per ridurre ulteriormente la latenza di decode/prefill su RTX PRO 6000 Blackwell (`sm_120a`):
  1. **Patch `0005` (`b15a6ef` — `0005-Ergo-CUDA-adaptive-4-row-matvec-fused-up-ReLU2-pinne.patch`):**
     - `kernel_ergo_project_b1_4r<TYPE, RELU2>` (4 righe/warp, 32 righe/blocco per `rows >= 8192`) + `kernel_ergo_project_t_act<TYPE, RELU2>` (8 righe/blocco per `rows < 8192` per saturare i 188 SM Blackwell).
     - Fusione `ds4_gpu_ergo_project_relu2` (elimina 567 lanci kernel + round-trip VRAM/tok).
     - Buffer router host pinned (`cudaHostAlloc`) + `cudaMemcpyAsync` per `map`/`prob`, skip di 63 `ergo_fence()` ridondanti su CUDA e headroom slab a `2.5 GiB` (`+82` slot VRAM).
  2. **Patch `0006` (`da2f397` — `0006-Ergo-CUDA-2-tier-exact-VRAM-slabs-GQA-shared-KV-attn.patch`):**
     - Pool dinamico VRAM a 2 tier a dimensione esatta (`16.50 MiB` `IQ2_XXS` vs `18.75 MiB` `Q2_K`, eliminando `~6.4 GiB` di padding -> `4,295`–`4,299` slot VRAM = `+445` slot rispetto ai `3,850` di `OPT4`).
     - GQA 8:1 shared-KV Split-K Flash-Decoding (`kernel_ergo_attn_split_gqa`, 8 Q-head/blocco su tile KV da 4 token in `__shared__`).
     - Fusione `ds4_gpu_ergo_mix_norm` (`kernel_ergo_mix_norm_fast`, `saved[4]` in registri, `-127` lanci/tok) e overlap di `ergo_shared` con `ds4_gpu_ergo_read_async` non bloccante (`scores` D2H su stream dedicato) + routing CPU (`b==1` CUDA).
  3. **Patch `0007` (`0432098` — `0007-Ergo-CUDA-O-1-LRU-batched-b-1-ERGO_ROUTE-8x-float4-G.patch`):**
     - LRU doppiamente concatenato `O(1)` per tier dinamico (elimina la scansione lineare di oltre 3.000 slot per miss).
     - `ds4_gpu_ergo_route_batch_b1` batched per `b=1` (`<<<8, 512>>>`, `down_proj` scrive direttamente su `s->routes[slot]`, eliminando 441 lanci + round-trip `s->expert_y`/tok).
     - Caricamenti cooperativi `float4` dei tile KV in `kernel_ergo_attn_split_gqa` + `kernel_ergo_prep_b1_fast` (1 warp/head) + riserva configurabile di page-cache host `ergo_host_pin_reserve` (`DS4_ERGO_PIN_RESERVE_GB`).
  4. **Patch `0008` (`6dfa820` — `0008-Ergo-CUDA-sub-expert-parallel-H2D-striping-12-.patch`):**
     - Striping H2D parallelo sub-expert a 4 vie su 12 reader worker (`ERGO_IO_WORKERS=12`): suddivide dinamicamente `up` e `down` di ciascun miss in half-slice allineate a 4096 byte quando `missing <= 3` (4 sub-job/miss) o 2 slice quando `missing <= 6`, superando il collo di bottiglia `pread` single-thread (`15.44 GB/s` / `1.121 ms/pair` -> `42.82 GB/s` / `0.404 ms/pair` a 4 thread = `2.77x`).
- **Motivo (verifiche su RTX PRO 6000 Blackwell `sm_120a`):**
  - **Patch `0005`:** `0` warning, `35/35` `test_ergo_gpu` PASS, `up+ReLU²` `0.000e+00` BIT-EXACT PASS; `IQ2_XXS down` `0.046 -> 0.019 ms` (`2.42x`), `Q2_K down` `0.046 -> 0.021 ms` (`2.19x`), `Q8_0 QKV` `0.090 -> 0.029 ms` (`3.10x`, `2,877.7 GB/s` L2), `Q8_0 O` `0.078 -> 0.029 ms` (`2.69x`), roofline GPU compute `~35 ms/tok` (`~28.5 tok/s`).
  - **Patch `0006`:** `make cpu` `0` warning, `sm_120a` `0` warning, `35/35` `test_ergo_gpu` PASS; `MIX_NORM` `0.000e+00` BIT-EXACT (`1.310 -> 0.787 ms/tok`, `1.67x`), `ASYNC_D2H` `0.000e+00` BIT-EXACT, `GQA ERGO_ATTN` parita `1.19e-7` (`0.000e+00` su KV ring wrap), `ctx=128`: `1.82 ms`, `ctx=1024`: `2.59 ms` (`54.9x` vs upstream), `ctx=3072`: `5.57 ms` (`98.0x` vs upstream).
  - **Patch `0007`:** `make cpu` `0` warning, `sm_120a` `0` warning, `35/35` `test_ergo_gpu` PASS; `ROUTE_BATCH` `0.000e+00` BIT-EXACT (`2.065 -> 0.258 ms/tok`, `8.00x`), `GQA float4 ERGO_ATTN`: `ctx=128`: `1.70 ms`, `ctx=1024`: `2.46 ms` (`57.8x`), `ctx=3072`: `5.24 ms` (`104.3x` vs upstream `546.2 ms`), `ERGO_PREP_B1`: `0.132 ms/tok`. Live G4 `OPT7`: prefill **`148.10 tok/s`** (chunk `2,048`, `+10.9%` vs `OPT4`, **`871x`** vs baseline), decode `ctx=3,496` **`9.61 tok/s`** (`10.00 tok/s` chunk).
  - **Patch `0008`:** `make cpu` `0` warning, `sm_120a` `0` warning; benchmark live warm-cache `OPT8` accodato su Candidato H (`0` I/O disco).

### [2026-12-04] D019 — Candidato H-v2 (64-layer `207.50 GB` / `193.252 GiB`) QA 52/52 (`46/52 = 88.5%`, `15/15` Math) e benchmark live warm-RAM `OPT8`
- **Decisione:** Validare il build 64-layer **Candidato H-v2** (`207,502,737,408` byte / `193.252 GiB`, metriche per-layer in `assembler/candh_v2_layer_metrics.jsonl`) su runtime `ds4` `exp/ergo-compact-support` con **Patch `0008` (`6dfa820`, `OPT8 sm_120a`)** su RTX PRO 6000 Blackwell, registrando i risultati della suite QA completa `52/52` (`qa/candh_v2_full52_qa.json`, `qa/candh_v2_full52_responses.json`) e del benchmark clean warm-RAM (`qa/opt8_warm_clean_bench.json`).
- **Risultati QA Livello 2 `52/52` (`--think-mode default`, `8,412` prompt + `29,090` completion = `37,502` token in `2,332.399s`):**
  - **Totale:** **`46/52 (88.5%)`** vs OpenRouter BF16 `47/52 (90.4%)` (`-1.92 pp`).
  - **Math:** **`15/15 (100.0%)`** (supera OpenRouter BF16 `14/15 = 93.3%`, `+6.7 pp`).
  - **Coding:** `18/20 (90.0%)`; **Think closure:** `15/15 (100.0%)`; **Strict JSON:** `10/10 (100.0%)`; **NIAH:** `2/2 (100.0%)`; **Italian (keyword check automatico):** `1/5 (20.0%)`.
  - **Parita non-italiano & regressioni:** **`45/47 (95.7%)`** non-Italian — **parita 1:1 con OpenRouter BF16 `2.2 TB`** (`45/47 = 95.7%`), **zero `baseline_regression` failures** (`3` flag euristici di collapse in `qa/candh_v2_full52_qa.json`).
- **Benchmark live warm-RAM `OPT8` (`qa/opt8_warm_clean_bench.json` & telemetria QA):**
  - **Clean warm-RAM (`code_512` / `niah_3.4k`):** decode **`13.51–14.21 tok/s`** (`opt8_warm_code_512`: `13.51 tok/s`, `0.78 MB` disk; `opt8_warm_code2_512`: `13.61 tok/s`, `0.47 MB` disk; `opt8_warm_niah_3.4k`: `14.21 tok/s`, `34.89 MB` disk, prefill `136.87 tok/s`).
  - **Telemetria QA sostenuta:** decode **`15.46 tok/s` avg sostenuto** e **`18.03 tok/s` peak chunk**, prefill **`149.70 tok/s`**.
- **Motivo:** Candidato H-v2 + `OPT8` raggiunge la parita non-italiano 1:1 con BF16 `2.2 TB` (`45/47 = 95.7%`) con `15/15` Math (`100%`) e zero regressioni di baseline, portando il throughput warm-RAM oltre `13.5–15.5 tok/s` sostenuti (`18.03 tok/s` peak, `149.70 tok/s` prefill) entro `193.252 GiB`.

### [2026-12-04] D020 — Backup Drive verificato byte-for-byte di Candidato H-v2 + `OPT9`/`OPT10.1` (`20.76 tok/s` sustained / `22.08 tok/s` peak, `5/5` parita esatta)
- **Decisione:** Archiviare in modo permanente **Candidato H-v2** su Google Drive (`gdrive:Modelli/ergo-compact-h-v2/`) con verifica integrita byte-for-byte di `32/32` chunk (`207,502,737,408` byte totali) e applicare in locale su `exp/ergo-compact-support` le patch **`0009`** (`10351b9`, `OPT9`) e **`0010`** (`61743ca`, `OPT10.1`), registrando i risultati in `qa/opt10_1_bench_results.json`:
  - **Patch `0009` (`10351b9`, `OPT9`):** cache SLRU, pinning Tier1 pesato per esperto, striping adattivo a 16 worker, `SUM_MIX_NORM_B1` e kernel `MULTI_B1` (`IQ2_XXS` `2.00x` `13.79 -> 6.90 ms`, `Q2_K` `2.31x` `20.85 -> 9.01 ms`, `0.000e+00` bit-exact).
  - **Patch `0010` (`61743ca`, `OPT10.1`):** cache L2 in host-RAM pinned (`DS4_ERGO_PIN_RESERVE_GB=28`, `DS4_ERGO_HOST_CACHE_GB=160` -> `154.00 GiB` / `9,110` slot precaricati al 100% con `DS4_ERGO_HOST_PRELOAD=1`), DMA PCIe Gen5 x16 a zero-CPU-wait (`56.62 GB/s` H2D, `DS4_ERGO_NO_PREFETCH=1`), `4,295` slot VRAM (`71.98 GiB`) e prefill L2 + startup preload.
- **Risultati & verifiche (`ergo-fast-g4`, `NVIDIA RTX PRO 6000 Blackwell sm_120a`):**
  - **Build & test:** `0` warning CPU e `sm_120a`, `make test-ergo-gpu` **`35/35 PASS`**.
  - **Parita esatta vs `OPT8`:** **`5/5` PASS**, **`5/5` exact char match (`5,730` caratteri totali identici)** su `py_01_two_sum`, `math_04`, `math_14`, `json_01`, `niah_1024`.
  - **Throughput live:** **`19.28–20.76 tok/s`** decode sostenuto (`opt10_italian_400`: **`20.76 tok/s`** avg / **`22.08 tok/s`** peak chunk; `opt10_code2_512`: `19.64 tok/s` / `21.55 tok/s` peak; `opt10_code_512`: `19.28 tok/s`; `warm_slru_256`: `19.37 tok/s`), **`19.86 tok/s`** @ `ctx=3525` (`opt10_niah_3.4k`, prefill `137.02 tok/s`).
- **Motivo:** Eliminare il collo di bottiglia dei miss da page-cache OS non pinned portando l'intero working set degli esperti (`71.98 GiB` VRAM + `154.00 GiB` L2 pinned RAM) su DMA Gen5 zero-CPU-wait, superando i `20.76 tok/s` sostenuti (`22.08 tok/s` peak) a parita caratteri 1:1 con `OPT8` e garantendo al contempo backup Drive verificato `32/32` chunk di Candidato H-v2.


### [2026-12-04] D021 — Patch `0011` (`2a0a545`, `OPT11`): speculazione router `L+1` residual-lookahead con scratch DMA non inquinante (`20.40 tok/s` avg / `20.95 tok/s` IT / `21.77 tok/s` peak, parita `3/3`)
- **Decisione:** Applicare in locale su `exp/ergo-compact-support` la Patch **`0011`** (`patches/0011-ergo-cuda-OPT11-residual-lookahead-L-1-router-specul.patch`, commit `2a0a545` su `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`), con default `spec_k=6, max_dma=2` (`I_slru_spec2_k6`), e registrare lo sweep apples-to-apples su `ergo-fast-g4` in `qa/opt11_sweep_results.json`.
- **Sweep live apples-to-apples (`ergo-fast-g4`, Candidato H-v2 `207.50 GB`, 1x `RTX PRO 6000 Blackwell 96 GiB`, `4,268` slot VRAM + `9,110` slot L2 pinned = `154 GiB`, `0.00 GiB` disk I/O):**
  - `G_slru_base` (`OPT10.1`, `spec=0`): `code_512=18.99`, `it_400=19.94`, `code2_512=18.85`, **`avg=19.26 tok/s`**.
  - `H_slru_spec1_k5` (`spec_k=5, max_dma=1`): `code_512=20.08`, **`it_400=20.95`**, `code2_512=20.10`, **`avg=20.38 tok/s`** (`+5.8%`, exact char parity `3/3`, `L+1` spec precision `71.9%` = `34,397/47,850`).
  - `I_slru_spec2_k6` (`spec_k=6, max_dma=2`, default Patch `0011`): `code_512=20.16`, `it_400=20.94`, `code2_512=20.09`, **`avg=20.40 tok/s`** (`+5.9%`, peak chunk **`21.77 tok/s`**, exact char parity `3/3`, `L+1` spec precision `64.9%` = `53,135/81,909`).
  - `K_slru_spec2_k8` (`spec_k=8, max_dma=2`): `avg=20.20 tok/s`, parity `3/3`.
  - `J_slru_spec3_k7` (`spec_k=7, max_dma=3`): `avg=19.70 tok/s`, parity `3/3`.
  - `L_slru_spec4_k8` (`spec_k=8, max_dma=4`): `avg=18.82 tok/s` (HOL blocking), parity `3/3`.
- **Esperimenti scartati (rimossi prima del commit `2a0a545`):**
  - `LFU-bypass`: `-5.2%` .. `-6.9%` rispetto a pure SLRU.
  - `N-gram b=4`: `14.7 tok/s`, perdita della parita esatta.
- **Analisi fisica onesta:** A `20.4–20.95 tok/s` (`~48 ms/tok`), il decode impiega `~20 ms` di GPU compute + `~28 ms` di PCIe Gen5 x16 DMA a `56.6 GB/s`, pari al **`90%`** del tetto fisico PCIe Gen5 x16.
