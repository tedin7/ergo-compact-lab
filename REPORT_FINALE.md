# Ergo Compact Lab — Report Finale (Fase 5)

**Data:** 2026-12-04  
**Progetto:** `ergo-compact-lab` (`/tmp/ergo-compact-lab`, branch runtime isolato `exp/ergo-compact-support` in `/tmp/ds4-runtime`)  
**Modello Sorgente:** `Amazon-FMR/Ergo-bf16` (`2,215.67 GB` BF16, 64 layer, 256 esperti/layer nei 63 layer MoE)  
**Modello Prodotto:** **Ergo Compact Candidate G** (`207.52 GB` / `193.27 GiB`, `207,516,794,880` byte, `1,149` tensori, `728.98 B` parametri logici)

---

## 1. Executive Summary & Verdetto Tecnico Onesto

> **Principio di onesta (`RULES.md` §4):** Zero hype, zero finti `PASS`. Ogni metrica e riportata esattamente come misurata dalla suite automatizzata `qa/eval_suite.py` invariata e dall'audit forense sui 52 task.

### 1.1 Risultato Dimensionale
- **Ergo Compact Candidate G:** **`207.52 GB`** (`193.27 GiB`, `207,516,794,880` byte, `1,149` tensori, `728.98 B` parametri logici).
- **Compressione vs `Amazon-FMR/Ergo-bf16` (`2,215.67 GB`):** **`10.68×`** (`-90.63%` di spazio).
- **Compressione vs `antirez/ergo-gguf` (`368.14 GB`):** **`1.77×` piu piccolo** (`-43.63%` di spazio).
- **Nota sul target iniziale `<= 195 GB`:** Come certificato allo stop di controllo di Fase 2 (`D010` / `D011`), il target `<= 195 GB` decimale comportava rischi elevati sui layer centrali; su conferma utente e stato scelto il **Candidato G (`207.52 GB` / `193.27 GiB`)**, che rientra sotto `195 GiB` binari mantenendo `Q8_0` su `tok_embeddings`, `lm_head`, `attention` e `layer0_dense`, `Q4_K` su `shared_experts`, e bordi `L1..4` / `L60..63` intatti (`256/256`, `down=Q2_K`).

### 1.2 Verdetto QA Automatizzato (Livello 2 — 52/52 Task)
Suite eseguita con `qa/eval_suite.py` **invariata** (`--think-mode default --max-tokens 2048`) su Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `OPT4 sm_120a`, `ds4-server`):

- **Verdetto automatizzato grezzo:** **`44/52` (`84.6%`) — `AUTOMATED FAIL`** su due gate:
  1. `italian_gate`: `2/5 (40.0%) < 80%`
  2. `collapse_gate`: `3` task segnalati dalla euristica automatica
- **Confronto diretto vs baseline originale `amazon/ergo-1.0` (BF16 2.2 TB via OpenRouter, `47/52 = 90.4%`):**
  - **Delta complessivo:** **`-5.8 pp`** (`44/52` vs `47/52`)
  - **Accordo task-per-task:** **`49/52` (`94.2%`)**

| Categoria QA (`eval_suite.py`) | Candidate G (`207.52 GB`) | BF16 `amazon/ergo-1.0` (`2.2 TB`) | Delta | Note Forensi |
|---|---:|---:|---:|---|
| **Coding (Python + C)** | `18/20` (`90.0%`) | `19/20` (`95.0%`) | **`-5.0 pp`** | Python `12/12` (`100%`), C `6/8` (`75%`) |
| **Math** | `12/15` (`80.0%`) | `14/15` (`93.3%`) | **`-13.3 pp`** | Unico vero punto di degrado misurabile |
| **Think closure (`<think>`)** | `15/15` (`100.0%`) | `15/15` (`100.0%`) | `0.0 pp` | Chiusura perfetta su tutti i task |
| **Strict JSON** | `10/10` (`100.0%`) | `10/10` (`100.0%`) | `0.0 pp` | Schema e tipi JSON 100% conformi |
| **NIAH (`>512` tok: `1,650` & `3,212` tok)** | `2/2` (`100.0%`) | `2/2` (`100.0%`) | `0.0 pp` | Recall esatto anche a `3,212` token |
| **Italian (strict automated kw)** | `2/5` (`40.0%`) `FAIL` | `2/5` (`40.0%`) `FAIL` | `0.0 pp` | Identico a BF16; 5/5 risposte in italiano fluente (fail solo per keyword letterali es. `"treni"` vs `"treno"`) |
| **Collapses (euristica automatica)** | `3` flaggati | `1` flaggato (`c_03_gcd`) | `+2` flag | **Tutti e 3 su task PASSATI** (falsi positivi); **veri collassi degenerativi = `0/52`** |
| **TOTALE AUTOMATIZZATO** | **`44/52` (`84.6%`)** | **`47/52` (`90.4%`)** | **`-5.8 pp`** | **49/52 (`94.2%`) accordo task-per-task** |

- **Dettaglio sui 3 falsi positivi di collapse:**
  - `py_04_merge_intervals` (`PASS`): ripetizione di una riga di codice (`8gram_loop:5x:merged = [] for...`) durante il ragionamento dentro `<think>`.
  - `py_05_coin_change` (`PASS`): presenza della parola `"infinity"` (`nan_inf_marker:inf`) nella spiegazione della DP per coin change.
  - `c_05_kadane` (`PASS`): ripetizione di firma/bozza (`8gram_loop:5x:int max_subarray(const int *a,...`) dentro `<think>`.
  - **Collassi degenerativi reali:** **`0/52`** (contro `1` sulla baseline BF16 `c_03_gcd`).

### 1.3 Audit Forense delle UNICE 3 Regressioni Reali vs BF16 2.2 TB
Su 52 task totali, `49/52` hanno esito identico alla baseline `amazon/ergo-1.0` (`44` entrambi PASS, `5` entrambi FAIL: `c_03_gcd`, `math_05`, `it_02`, `it_03`, `it_04`). Le **uniche 3 regressioni reali** introdotte dalla compressione sono:
1. **`c_07_crc32`:** Il modello compatto ha emesso `0xEDB88321` invece del polinomio riflesso IEEE 802.3 corretto `0xEDB88320` (errore di 1 bit su costante esadecimale memorizzata).
2. **`math_04`:** Nella fattorizzazione di $\lambda^2 - 7\lambda + 6 = 0$, ha prodotto $\lambda = 1, 3$ invece di $\lambda = 1, 6$ (errore di aritmetica mentale).
3. **`math_14`:** Nel calcolo dell'algoritmo di Euclide ha scritto `105 = 2 * 42 + 0` (`gcd=42`) invece di `105 = 2 * 42 + 21` (`gcd=21`) (coerente con il probe di benchmark in cui ha calcolato `23*31=723`).

*(Nota su i 2 FAIL condivisi con BF16 fuori dall'italiano: `c_03_gcd` ha raggiunto il limite di `2,048` token dentro `<think>` gestendo il caso limite `LLONG_MIN` sia su BF16 che su Compact; `math_05` ha prodotto la risposta matematicamente corretta `6 at x=3` ma dentro `\boxed{\text{Minimum }=6\text{ at }x=3.}` non estratto dal parser numerico rigoroso su entrambi i modelli.)*

### 1.4 Verdetto Onesto & Raccomandazione di Fallback
- **Candidate G (`207.52 GB`)** e **eccellente** su coding algoritmico Python (`100%`) e C (`75%`, `90%` combinato), chiusura `<think>` (`100%`), JSON rigoroso (`100%`), long-context NIAH (`100%` fino a `3,212` token) e italiano fluente (`5/5` qualitativa, `2/5` strict identico a BF16), con **`0/52` collassi degenerativi reali**.
- **Limite misurato:** La combinazione `40%` pruning SPARE + quantizzazione `IQ2_XXS` a 2 bit sui 55 layer centrali `L5..59` introduce un **degrado reale e misurabile (`-5.8 pp` overall / `-13.3 pp` su Math)** su aritmetica esatta e richiamo di costanti esadecimali memorizzate.
- **Raccomandazione Fallback Conservativo:** Per carichi di lavoro sensibili all'aritmetica esatta senza regressioni rispetto al BF16, si raccomanda una configurazione conservativa a **`~255–280 GB`** (es. `~20–25%` pruning SPARE sui layer centrali, oppure mantenimento di `Q2_K` su `down_proj` nei layer centrali).

---

## 2. Tabella Comparativa Completa (Dimensioni, Memoria, Throughput, QA Livello 1 & 2)

### 2.1 Confronto Modelli e Configurazioni Runtime

| Configurazione / Hardware | Dimensione File | Host RAM (`VmRSS`) | VRAM Occupata | Lettura Disco Steady | Prefill (`tok/s`) | Decode (`tok/s`) | QA Livello 2 (`52/52`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Amazon-FMR/Ergo-bf16`** (OpenRouter BF16) | `2,215.67 GB` | N/A (cloud) | N/A (cloud) | N/A | N/A | N/A | `47/52` (`90.4%`) |
| **`antirez/ergo-gguf`** (`Ergo-IQ2_XXS-Q2_K`) | `368.14 GB` | > `256 GB` | N/A | N/A | N/A | N/A | Non rieseguito |
| **Candidate G — A100 40GB** (`38 GiB` VRAM, `83 GiB` RAM, legacy managed) | `207.52 GB` | ~`38+ GiB` | `~38 GiB` | SSD streaming | N/A | `0.13 tok/s` | Solo probe parziali |
| **Candidate G — G4 Blackwell PRIMA** (`cudaMallocManaged` baseline) | `207.52 GB` | `93.0 GiB` | `~93 GiB` | `258 MB/s` (thrash) | `0.17 tok/s` (`61` tok: `424.7s`) | `0.11–0.13 tok/s` | Impraticabile |
| **Candidate G — G4 Blackwell DOPO Patch `0002`** (VRAM slabs + pinned `L1..L4` + `DONTNEED`) | `207.52 GB` | **`0.41 GiB`** (`-99.5%`) | `93,299 / 97,887 MiB` (`4.5 GiB` margine) | **`0.0 MB/s`** (`173 GiB` page cache) | **`8.10–10.58 tok/s`** (`48×–62×`) | **`1.89–2.17 tok/s`** avg (`2.94` peak, `15×–23×`) | Avviata |
| **Candidate G — G4 Blackwell DOPO Patch `0003` + `0004` (`OPT4 sm_120a`)** | `207.52 GB` | **`0.41–0.84 GiB`** | `93,303–93,333 / 97,887 MiB` (`4.5 GiB` margine) | **`0.0 MB/s`** (`173–174 GiB` page cache) | **`33.52 tok/s`** (`64` tok) fino a **`133.53–142.91 tok/s`** (`3,212` tok, **`840×`**) | **`9.2–10.1 tok/s`** sustained (**`11.94 tok/s`** peak, **`9.36 tok/s`** a `ctx=3,312`, **`70×–92×`**) | **`44/52` (`84.6%`)** in `2,571.08s` (`30,719` comp + `8,412` prompt tok) |

### 2.2 Riepilogo Verifica Livello 1 (Assemblaggio & Kernel)
- **Copertura layer:** `64/64` layer completati in streaming su A100-40GB (`L0` dense + `L1..63` MoE).
- **Allocazione non uniforme SPARE (`L5..59`):** `k_l ∈ [112, 224]` con somma esatta **`8,470`** esperti (`media 154/256`); bordi `L1..4` e `L60..63` intatti a `256/256`.
- **Calibrazione `D009` + Ablation:**
  - Mix `0.2 : 0.25 : 0.55` (C4/IT : Math : Code), `imatrix` damping.
  - **Token Rarity Weighting:** **ON** (guadagno su hold-out cosine `L20`: `0.96486 -> 0.971526`, `+0.67 pp`; `L40`: `0.955355 -> 0.955464`).
  - **EWU (Expert Weight Updating):** **OFF** (delta negativo su hold-out `IQ2_XXS` cosine: `-0.000139` su `L20`, `-0.000575` su `L40`, media `-0.000357` / `-0.04 pp`).
- **Qualita numerica per-layer (Livello 1):** SQNR `20.651 .. 54.979 dB` su tutti i 65 tensori/layer tracciati in `metrics.json`.
- **Integrita GGUF & Runtime:**
  - `./ds4 --inspect`: `PASS` (`1,149` tensori, `207,516,794,880` byte).
  - `make test-ergo-gpu`: **`35/35 PASS`** (`~2e-6` max error su `sm_80` A100 e `sm_120` Blackwell).
  - `compute-sanitizer --tool memcheck`: `0` errori su 5 suite (`A100`).
  - **Parita CPU-vs-GPU `OPT4`:** Split-K Flash-Decoding `max_abs_err = 1.9e-6 .. 3.8e-6 PASS` (incluso KV ring wrap `pos=300, cap=256`); `ERGO_MIX max_abs_err = 3.58e-7 PASS`; `ERGO_SUM max_abs_err = 0.000e+00 PASS`.

---

## 3. Sezione A — Hugging Face Community Model Card (Separata dalle PR Upstream)

> Questa sezione e pronta per un'eventuale pubblicazione come Community Model Card su Hugging Face (`--dry-run` / manuale), completamente separata dalle PR runtime verso `antirez/ds4`.

```markdown
---
license: other
license_name: amazon-ergo-license
base_model: Amazon-FMR/Ergo-bf16
tags:
  - ergo
  - moe
  - gguf
  - iq2_xxs
  - q2_k
  - q8_0
  - reap
  - spare
  - quantized
  - ds4
library_name: ds4
---

# Ergo-1.0-Compact-Candidate-G (207.52 GB GGUF)

## Model Overview
**Ergo-1.0-Compact-Candidate-G** is a non-uniformly pruned and mixed-precision quantized GGUF build derived from [`Amazon-FMR/Ergo-bf16`](https://huggingface.co/Amazon-FMR/Ergo-bf16) (`2,215.67 GB` BF16, 64 layers, 256 routed experts per MoE layer).

- **Disk size:** `207.52 GB` (`193.27 GiB`, `207,516,794,880` bytes, `1,149` tensors, `728.98 B` logical parameters)
- **Compression:** `10.68×` smaller than `Amazon-FMR/Ergo-bf16` and `1.77×` smaller than `antirez/ergo-gguf` (`368.14 GB`)
- **License:** Inherits the upstream `Amazon-FMR/Ergo-bf16` license terms.

## Compression & Quantization Recipe (Candidate G)
- **Non-routed / dense weights:**
  - `tok_embeddings`, `lm_head`, `attention` (`attn_qkv`, `attn_output`), `layer0_dense` (`ffn_up`, `ffn_down`): **`Q8_0`**
  - `shared_experts` (`ffn_up_shexp`, `ffn_down_shexp`): **`Q4_K`**
  - Routers (`ffn_gate_inp` `BF16`, `exp_probs_b` `F32`), norms, and residual blend weights: **unquantized (`FP32` / `BF16`)**
- **Routed MoE experts (63 MoE layers, `L1..63`):**
  - **Edge layers (`L1..4` and `L60..63`):** intact **`256/256`** experts (`up=IQ2_XXS`, `down=Q2_K`)
  - **Central layers (`L5..59`):** non-uniform sequential **REAP** pruning with **Token Rarity Weighting** and **SPARE** routing-entropy allocation (`k_l ∈ [112, 224]`, exact sum `8,470` experts, mean `154/256`, `up=IQ2_XXS`, `down=IQ2_XXS`)
- **Calibration mix (`D009`):** `0.2 : 0.25 : 0.55` (C4/Italian : Math : Code) with imatrix damping.

## Runtime Requirements (`ds4`)
This model uses non-uniform per-layer expert counts (`ergo.layer_expert_counts`), mixed `Q8_0`/`Q4_K` non-routed projections, and `IQ2_XXS`/`Q2_K` per-layer routed experts. It requires a `ds4` build with patches `0001..0004` (available in `patches/` of `ergo-compact-lab`).

### Reproduction Commands
```bash
# Inspect GGUF metadata and tensor layout
./ds4 --model /path/to/ergo-compact.gguf --inspect

# Run local server (e.g., 96 GiB VRAM + 176 GiB RAM discrete GPU)
./ds4-server --model /path/to/ergo-compact.gguf --host 127.0.0.1 --port 8080

# Run full 52-task Level 2 QA suite
python3 qa/eval_suite.py --backend ds4-server --url http://127.0.0.1:8080 \
  --think-mode default --max-tokens 2048 --out qa/phase4_g4_full52_qa.json
```

## Benchmark Results (52-Task Level 2 QA vs `amazon/ergo-1.0` BF16)
Evaluated with `--think-mode default --max-tokens 2048` on NVIDIA RTX PRO 6000 Blackwell (`95.6 GiB` VRAM, `176 GiB` RAM):

| Category | Candidate G (`207.52 GB`) | `amazon/ergo-1.0` BF16 (`2.2 TB`) | Delta |
|---|---:|---:|---:|
| Coding (Py + C) | `18/20` (`90.0%`) | `19/20` (`95.0%`) | `-5.0 pp` |
| Math | `12/15` (`80.0%`) | `14/15` (`93.3%`) | `-13.3 pp` |
| Think closure (`<think>`) | `15/15` (`100.0%`) | `15/15` (`100.0%`) | `0.0 pp` |
| Strict JSON | `10/10` (`100.0%`) | `10/10` (`100.0%`) | `0.0 pp` |
| NIAH (`1,650` & `3,212` tok) | `2/2` (`100.0%`) | `2/2` (`100.0%`) | `0.0 pp` |
| Italian (strict kw check) | `2/5` (`40.0%`) | `2/5` (`40.0%`) | `0.0 pp` |
| **Overall Automated Score** | **`44/52` (`84.6%`)** | **`47/52` (`90.4%`)** | **`-5.8 pp`** |

- **Task-for-task agreement with BF16:** `49/52` (`94.2%`).
- **True degenerate collapses:** `0/52` (3 automated flags on `py_04_merge_intervals`, `py_05_coin_change`, `c_05_kadane` were false positives on passing tasks).

## Limitations & Known Failure Modes
- **Exact arithmetic & memorized hex constants:** The 40% central-layer pruning + 2-bit `IQ2_XXS` quantization causes a measurable `-13.3 pp` drop on Math and occasional 1-bit constant slips. Observed regressions vs BF16:
  1. `c_07_crc32`: emitted `0xEDB88321` instead of `0xEDB88320`.
  2. `math_04`: factored $\lambda^2 - 7\lambda + 6 = 0$ as $\lambda = 1, 3$ instead of $1, 6$.
  3. `math_14`: miscomputed `105 = 2 * 42 + 0` (`gcd=42`) instead of `105 = 2 * 42 + 21` (`gcd=21`).
- For workloads requiring zero arithmetic regressions over BF16, use a less aggressive `~255–280 GB` configuration (`20–25%` pruning or `Q2_K` on central `down_proj`).
```

---

## 4. Sezione B — Roadmap Micro-PR Upstream per `antirez/ds4` (Separata dal Modello)

> **Stato attuale:** **ZERO PR aperte** e **ZERO push** effettuati verso `antirez/ds4`. Tutte le modifiche vivono esclusivamente sul branch locale isolato `exp/ergo-compact-support` e sono esportate in `patches/0001..0004`. Ogni micro-PR elencata di seguito e un miglioramento **100% generico per `ds4`**, applicabile a tutti i modelli Ergo (incluso l'ufficiale `antirez/ergo-gguf` da `368.14 GB`).

### 4.1 Le 6 Micro-PR Generic Candidate

| # | Titolo Micro-PR | File Principali | Origine Patch | Impatto Misurato | Rischio |
|---:|---|---|---|---|---|
| **1** | **Fix `CUBLAS_COMPUTE_32F_PEDANTIC` su `sm_80` A100** | `ds4_ergo_gpu_impl.h` | `0001` | Risolve il fallimento upstream `type 30 batch 17` (`0.2156 -> 0.1427`), portando `make test-ergo-gpu` a `35/35 PASS` | Minimo |
| **2** | **Kernel GPU `Q8_0`/`Q4_K` non-routed & row dequant `token_embd`** | `metal/ergo.metal`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`, `tests/test_ergo_gpu.c` | `0001` | Abilita proiezioni `Q8_0`/`Q4_K` e embedding `Q8_0`/`Q4_K` su CUDA/HIP/Metal (`make test-ergo-gpu` `35/35 PASS`) | Basso |
| **3** | **Supporto `ergo.layer_expert_counts` non uniforme + `all_resident` exact-byte + `ergo.expert_preload_order`** | `ds4_ergo_graph.inc` | `0001` | Risparmia `~32.2%` VRAM esperti (`~10 GB` su 64L) con allocazione exact-byte e preload ordinato | Basso |
| **4** | **Discrete-CUDA pure device VRAM slabs, async pinned H2D (`54.1 GB/s`), auto `O_DIRECT` off, `DONTNEED` + L1..L4 pinning** | `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc` | `0002`, `0003` | Host RAM `93 GiB -> 0.41 GiB`, disco steady `258 -> 0.0 MB/s`, elimina `~12.5 GiB` frammentazione VMM, prefill `48×–62×` e decode `15×–23×` | Medio (richiede test multi-GPU e `--ssd-streaming`) |
| **5** | **CUDA `IQ2_XXS` split `__shared__` grid + `__popc` 1-cycle signs + `<TYPE>` 8-warp `float4` projections** | `metal/ergo.metal`, `ds4_ergo_gpu_impl.h` | `0003`, `0004` | `Q8_0 head` `1,418.5 GB/s` (79% picco GDDR7), `Q4_K shared` `1,060.3 GB/s`, `IQ2_XXS down` `+28%`, `128/128` bit-identico | Basso-Medio |
| **6** | **Split-K Flash-Decoding `ERGO_ATTN` + `float4` `ergo_rows` + skip `b=1` `ERGO_GATHER` + zero-alloc decode + decode-only SP-MoE prefetch** | `metal/ergo.metal`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc` | `0004` | `ERGO_ATTN` `39.9×` (`1k` ctx) / `65.0×` (`3k` ctx), `ergo_rows` `17.4×` (`151.11 -> 8.67 ms`), parita `0.000..3.8e-6`, decode totale `9.2–10.1 tok/s` (`70×–92×` vs baseline) | Medio (richiede regression test su tutte le lunghezze KV & ring wrap) |

### 4.2 Gate di Verifica Obbligatorio (`antirez/ds4` `CONTRIBUTING.md`)
Prima di aprire qualsiasi PR su `antirez/ds4`, ogni singola micro-PR isolata dovra superare integralmente:
1. `make clean && make` (zero errori, zero nuovi warning)
2. `make cpu` (build CPU-only pulita)
3. `make test`
4. `make cuda-regression`
5. `make test-ergo-gpu` (`35/35 PASS`)
6. Benchmark `ds4-bench` riproducibile prima/dopo sulla singola micro-PR isolata e approvazione esplicita dell'utente.
