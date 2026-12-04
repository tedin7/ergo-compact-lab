# `ergo-compact-lab`

Laboratorio di compressione e ottimizzazione runtime per **`Amazon-FMR/Ergo-bf16`** (`2,215.67 GB` BF16 -> **`207.52 GB` / `193.27 GiB` Candidate G**, `10.68×` compressione, `1.77×` piu piccolo di `antirez/ergo-gguf` `368.14 GB`).

---

## Risultati Principali (Candidate G + `ds4` `OPT4 sm_120a`)

| Metrica | Baseline / Originale | Ergo Compact Candidate G (`OPT4 sm_120a`) |
|---|---|---|
| **Dimensione su disco** | `2,215.67 GB` (`Ergo-bf16`) / `368.14 GB` (`ergo-gguf`) | **`207.52 GB`** (`193.27 GiB`, `1,149` tensori, `728.98 B` param. logici) |
| **Host RAM (`VmRSS`, G4 Blackwell)** | `93.0 GiB` (`cudaMallocManaged` baseline) | **`0.41–0.84 GiB`** (`173–174 GiB` Linux OS page cache) |
| **VRAM (G4 RTX PRO 6000 `95.6 GiB`)** | `~93 GiB` (con thrashing `258 MB/s`) | **`93.30–93.33 / 97.89 GiB`** (`4.5 GiB` margine, `0.0 MB/s` disco steady) |
| **Throughput Prefill** | `0.17 tok/s` (G4 baseline) | **`33.52 tok/s`** (`64` tok) fino a **`133.53–142.91 tok/s`** (`3,212` tok, `840×`) |
| **Throughput Decode** | `0.11–0.13 tok/s` (G4 baseline) | **`9.2–10.1 tok/s`** sustained (**`11.94 tok/s`** peak, `70×–92×`) |
| **QA Livello 2 (`52/52` invariata)** | `47/52` (`90.4%`, `amazon/ergo-1.0` OpenRouter) | **`44/52` (`84.6%`)** (`-5.8 pp`, `49/52` = `94.2%` accordo; `0/52` veri collassi) |

> **Verdetto Onesto (`RULES.md` §4):** Candidate G e eccellente su Python (`12/12`), `<think>` (`15/15`), JSON (`10/10`) e NIAH (`2/2` fino a `3,212` tok), ma `40%` SPARE + `IQ2_XXS` introduce un degrado reale su aritmetica esatta (`Math`: `12/15` vs `14/15`) e costanti esadecimali (`c_07_crc32`: `0xEDB88321` vs `0xEDB88320`). Per zero regressioni aritmetiche si raccomanda un fallback conservativo a `~255–280 GB`.

---

## Mappa della Repository

- [`REPORT_FINALE.md`](REPORT_FINALE.md) — Report tecnico finale completo (verdetto onesto, audit forense 52/52, tabella comparativa, Model Card HF, roadmap 6 micro-PR per `antirez/ds4`).
- [`STATE.md`](STATE.md) — Stato vivo delle fasi (Fasi 0–5), hardware, metriche recenti e prossimi passi.
- [`DECISIONS.md`](DECISIONS.md) — Registro cronologico delle decisioni tecniche (`D001`–`D017`).
- [`RULES.md`](RULES.md) — Vincoli operativi rigidi (isolamento `antirez/ds4`, streaming 1 layer, zero pesi in repo, onesta assoluta).
- [`patches/README.md`](patches/README.md) — Patch runtime `0001`–`0004` sul branch locale isolato `exp/ergo-compact-support` (`zero` push verso `antirez/ds4`).
- `assembler/` — Pipeline streaming di pruning REAP+SPARE+Rarity e quantizzazione/impacchettamento GGUF.
- `tournament/` — Tournament Fase 2 su 6 layer reali (`A100-SXM4-40GB`) e parity `quants.c`.
- `qa/` — Suite automatizzata `eval_suite.py` (52 task, test unitari e report JSON).
- `audit/` & `scripts/` — Audit iniziale byte-budget e utilita di supporto.
- `metrics.json` — Telemetria strutturata di tutte le fasi.

---

## Igiene Repository (Zero Pesi / Zero Binari)

Questa repository **non contiene** file `.gguf`, `.safetensors`, `.bin`, `.pt` o binari compilati.  
Tutte le modifiche a `ds4` sono esportate come patch testuali in `patches/` e restano isolate dal repository upstream `antirez/ds4` (nessuna PR aperta, nessun `git push` effettuato).
