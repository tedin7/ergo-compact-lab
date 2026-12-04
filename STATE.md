# STATE.md — Stato Vivo del Progetto (`ergo-compact-lab`)

- **Ultimo aggiornamento:** 2026-12-04 16:30 UTC+1 (`2026-12-04T16:30:00+01:00`)
- **Fase corrente:** FASE 5 — COMPLETATA (Candidato H-v2 `193.252 GiB` + `OPT10.1 sm_120a`: `19.28–20.76 tok/s` sustained, `22.08 tok/s` peak, `5/5` 5,730-char parity vs `OPT8`, QA `46/52 = 88.5%`)
- **Stato globale:** TUTTE LE FASI 0–5 COMPLETATE — Runtime `ds4` ottimizzato su `exp/ergo-compact-support` (Patch `0001..0010`, `OPT10.1 sm_120a` su RTX PRO 6000 Blackwell) + **Candidato H-v2** (`207,502,737,408` byte / `193.252 GiB`, backup Drive verificato byte-for-byte `32/32` chunk @ `gdrive:Modelli/ergo-compact-h-v2/`): **`OPT10.1`** (`4,295` slot VRAM `71.98 GiB` + `9,110` slot L2 pinned host-RAM `154.00 GiB` precaricati al 100%, PCIe Gen5 `56.62 GB/s` H2D) raggiunge **`19.28–20.76 tok/s`** decode sostenuto (**`22.08 tok/s` peak chunk**), **`19.86 tok/s` @ `ctx=3525`** (`opt10_niah_3.4k`, prefill `137.02 tok/s`), con **`5/5` exact char match (`5,730` char)** vs `OPT8`, `35/35` `test_ergo_gpu` PASS e `0` warning CPU/`sm_120a`. QA Livello 2 `52/52` (`qa/candh_v2_full52_qa.json`): **`46/52 (88.5%)`**, **`15/15 (100%)` Math** (supera OpenRouter BF16 `14/15`), `18/20` Coding, `10/10` JSON, `2/2` NIAH, **`45/47 (95.7%)` non-Italian parity 1:1 con BF16 `2.2 TB`**, zero `baseline_regression` failures.
- **Target dimensionale:** <= 195 GB (Colab G4/H100 + Mac/Linux 256 GB) -> Candidato G `207.52 GB` (`193.29 GiB`, D011) -> **Candidato H-v2 `207,502,737,408` byte (`193.252 GiB`, D019/D020)**
- **Branch runtime `ds4`:** `exp/ergo-compact-support` (`61743ca` da `origin/ergo` `7d40ef8`, isolato da `feat/ergo-dspark`, zero push/PR su `antirez/ds4` senza test `CONTRIBUTING.md` completi + ok utente)

## Checklist Fasi
- [x] **FASE 0** — Audit hardware Colab, audit `ds4` (`origin/ergo`), budget byte `Amazon-FMR/Ergo-bf16`
- [x] **FASE 1** — Creazione e validazione `qa/eval_suite.py` (Livello 1 + Livello 2) + baseline OpenRouter (`47/52 = 90.4%`)
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100-SXM4-40GB (REAP vs REAM sequenziale + non-routed `Q8_0`/`Q4_K` + parity `quants.c`) -> **STOP DI CONTROLLO** + conferma Candidato G (D011)
- [x] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`, commit `7b98e6c`) + QA/benchmark su Mini-Ergo (A100 `sm_80`: `35/35` `test_ergo_gpu`, `0` errori memcheck su 5 suite, `--oracle` `min_cos=0.99993205`, `+25.4%` prefill / `+26.9%` decode prefetch)
- [x] **FASE 4** — Assemblaggio streaming 64 layer (`ergo-compact.gguf` `207.52 GB`, SPARE + Token Rarity Weighting) + ottimizzazioni G4 Blackwell (`0002`–`0008`, `OPT8 sm_120a`) + Candidato H-v2 (`207,502,737,408` byte / `193.252 GiB`) + QA Livello 2 completa `52/52` (`46/52 = 88.5%`, `37,502` tok, `2,332.399s`)
- [x] **FASE 5** — Audit forense QA, verdetto aggiornato (`D019`), `REPORT_FINALE.md`, separazione rilasci e policy `CONTRIBUTING.md` per eventuali micro-PR `antirez/ds4`

## Risorse, Artifact Finali e Ultimo Check
- **Hardware G4 (`ergo-fast-g4`):** `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`sm_120a`, `CUDA 13.0`, `95.6 GiB` VRAM, `176 GiB` RAM) — **VM ancora attiva** in attesa di decisione utente su verifica PR upstream `ds4` / eventuale upload Hugging Face.
- **Controller VPS:** `16` vCPU AVX2+FMA, `31 GiB` RAM, no GPU.
- **Artifact principali:** Candidato H-v2 (`207,502,737,408` byte / `193.252 GiB` su G4 + backup verificato `32/32` chunk @ `gdrive:Modelli/ergo-compact-h-v2/`), `qa/candh_v2_full52_qa.json`, `qa/candh_v2_full52_responses.json`, `qa/opt8_warm_clean_bench.json`, `qa/opt10_1_bench_results.json`, `assembler/candh_v2_layer_metrics.jsonl`, `qa/phase4_g4_full52_qa.json`, `qa/openrouter_baseline.json`, `patches/0001..0010` + `patches/exp-ergo-compact-support.diff`, `metrics.json`, `DECISIONS.md`, `STATE.md`, `REPORT_FINALE.md`.
- **Verdetto aggiornato (D019/D020 — Candidato H-v2 + `OPT10.1`):** **`46/52 (88.5%)`** vs BF16 `47/52 (90.4%)`, **`15/15 (100%)` Math** (supera BF16 `14/15`), `18/20` Coding, `15/15` Think closure, `10/10` JSON, `2/2` NIAH, `1/5` Italian automated, **`45/47 (95.7%)` non-Italian parity 1:1 con OpenRouter BF16 `2.2 TB`**, zero `baseline_regression` failures; **`OPT10.1`** **`19.28–20.76 tok/s`** sustained (**`22.08 tok/s` peak chunk**, **`19.86 tok/s` @ `ctx=3525`**) con **`5/5` (`5,730`-char) exact parity vs `OPT8`**. (Precedente `OPT8`: `13.51–14.21 tok/s` clean / `15.46 tok/s` avg / `18.03 tok/s` peak; Candidato G D017: `44/52 = 84.6%`).
- **Drive staging (`D014`):** `gdrive:_tmp_ergo_g4_transfer/` pianificata/completata per purge finale post-trasferimento.
- **`HF_TOKEN` / `OPENROUTER_API_KEY`:** verificati (presenti in file `0600` fuori repo).

## NEXT_STEP
Attendere decisione esplicita dell'utente su: (1) eventuale verifica `CONTRIBUTING.md` (`make test`, `make cpu`, `make cuda-regression`, `ds4-bench`) per micro-PR upstream su `antirez/ds4`, (2) eventuale upload community su Hugging Face del modello compresso, e (3) spegnimento/rilascio finale della VM `ergo-fast-g4` e purge definitivo di `gdrive:_tmp_ergo_g4_transfer/`.
