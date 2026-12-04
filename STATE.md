# STATE.md — Stato Vivo del Progetto (`ergo-compact-lab`)

- **Ultimo aggiornamento:** 2026-12-04 07:30 UTC+1 (`2026-12-04T07:30:00+01:00`)
- **Fase corrente:** FASE 5 — COMPLETATA (Chiusura progetto, Audit QA 52/52, Benchmark `OPT4 sm_120a`, Verdetto Onesto Condizionato)
- **Stato globale:** TUTTE LE FASI 0–5 COMPLETATE — Runtime `ds4` ottimizzato su `exp/ergo-compact-support` (Patch `0001..0004`, `OPT4 sm_120a` su RTX PRO 6000 Blackwell): `VmRSS 0.41–0.84 GiB`, VRAM `93,303–93,333 / 97,887 MiB`, `0.0 MB/s` disk read steady (`173–174 GiB` page cache), prefill `33.52–142.91 tok/s` (fino a `840x`), decode `9.2–10.1 tok/s` (`11.94 tok/s` peak chunk, `9.36 tok/s` a `ctx=3,312`, `70x–92x`). QA Livello 2 `52/52` (`qa/phase4_g4_full52_qa.json`): **`44/52 (84.6%)`** automated FAIL vs BF16 `47/52 (90.4%)` (`-5.8 pp`, `49/52 = 94.2%` task-for-task agreement, `0/52` veri collassi, 3 regressioni reali: `c_07_crc32`, `math_04`, `math_14`).
- **Target dimensionale:** <= 195 GB (Colab G4/H100 + Mac/Linux 256 GB) -> Candidato G eseguito a **`207.52 GB` (`193.29 GiB`)** (D011)
- **Branch runtime `ds4`:** `exp/ergo-compact-support` (`b423b56` da `origin/ergo` `7d40ef8`, isolato da `feat/ergo-dspark`, zero push/PR su `antirez/ds4` senza test `CONTRIBUTING.md` completi + ok utente)

## Checklist Fasi
- [x] **FASE 0** — Audit hardware Colab, audit `ds4` (`origin/ergo`), budget byte `Amazon-FMR/Ergo-bf16`
- [x] **FASE 1** — Creazione e validazione `qa/eval_suite.py` (Livello 1 + Livello 2) + baseline OpenRouter (`47/52 = 90.4%`)
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100-SXM4-40GB (REAP vs REAM sequenziale + non-routed `Q8_0`/`Q4_K` + parity `quants.c`) -> **STOP DI CONTROLLO** + conferma Candidato G (D011)
- [x] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`, commit `7b98e6c`) + QA/benchmark su Mini-Ergo (A100 `sm_80`: `35/35` `test_ergo_gpu`, `0` errori memcheck su 5 suite, `--oracle` `min_cos=0.99993205`, `+25.4%` prefill / `+26.9%` decode prefetch)
- [x] **FASE 4** — Assemblaggio streaming 64 layer (`ergo-compact.gguf` `207.52 GB`, SPARE + Token Rarity Weighting) + ottimizzazioni G4 Blackwell (`0002`–`0004`, `OPT4 sm_120a`) + QA Livello 2 completa `52/52` (`44/52 = 84.6%`, `39,131` tok, `2,571.08s`)
- [x] **FASE 5** — Audit forense QA, verdetto onesto condizionato (`D017`), `REPORT_FINALE.md`, separazione rilasci e policy `CONTRIBUTING.md` per eventuali micro-PR `antirez/ds4`

## Risorse, Artifact Finali e Ultimo Check
- **Hardware G4 (`ergo-fast-g4`):** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120a`, `CUDA 13.0`, `95.6 GiB` VRAM, `176 GiB` RAM) — **VM ancora attiva** in attesa di decisione utente su verifica PR upstream `ds4` / eventuale upload Hugging Face.
- **Controller VPS:** `16` vCPU AVX2+FMA, `31 GiB` RAM, no GPU.
- **Artifact principali:** `/tmp/ergo-compact.gguf` (`207.52 GB` / `193.29 GiB` su G4), `qa/phase4_g4_full52_qa.json`, `qa/openrouter_baseline.json`, `patches/0001..0004` + `patches/exp-ergo-compact-support.diff`, `metrics.json`, `DECISIONS.md`, `STATE.md`, `REPORT_FINALE.md`.
- **Verdetto onesto (D017):** `CONDITIONAL_PASS` (nessun falso PASS): `44/52 (84.6%)` vs BF16 `47/52 (90.4%)` (`-5.8 pp`, `94.2%` accordo task-per-task), `18/20` Coding (`12/12` Py, `6/8` C), `12/15` Math, `15/15` Think closure, `10/10` JSON, `2/2` NIAH (`1,650` & `3,212` tok), `2/5` Italian automated (`5/5` italiano nativo verificato), `0/52` veri collassi (`3` flag automatici tutti falsi positivi su task PASS). Per workload di aritmetica esatta/bit-level si raccomanda il fallback conservativo `~255–280 GB` (router/central `down_proj` a `Q2_K` o pruning ridotto).
- **Drive staging (`D014`):** `gdrive:_tmp_ergo_g4_transfer/` pianificata/completata per purge finale post-trasferimento.
- **`HF_TOKEN` / `OPENROUTER_API_KEY`:** verificati (presenti in file `0600` fuori repo).

## NEXT_STEP
Attendere decisione esplicita dell'utente su: (1) eventuale verifica `CONTRIBUTING.md` (`make test`, `make cpu`, `make cuda-regression`, `ds4-bench`) per micro-PR upstream su `antirez/ds4`, (2) eventuale upload community su Hugging Face del modello compresso, e (3) spegnimento/rilascio finale della VM `ergo-fast-g4` e purge definitivo di `gdrive:_tmp_ergo_g4_transfer/`.
