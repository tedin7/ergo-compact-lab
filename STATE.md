# STATE.md — Stato Vivo del Progetto (`ergo-compact-lab`)

- **Ultimo aggiornamento:** 2026-12-03 01:02 CET
- **Fase corrente:** FINE FASE 2 — STOP DI CONTROLLO OBBLIGATORIO
- **Stato globale:** IN ATTESA CONFERMA UTENTE PER FASE 3 (Target <= 195 GB CONDIZIONALMENTE FATTIBILE: 190.04 GB / 187.10 GB con riserva qualita su 64 layer)
- **Target dimensionale:** <= 195 GB (Colab G4/H100 + Mac/Linux 256 GB)
- **Branch runtime `ds4`:** non ancora creato (`exp/ergo-compact-support` da `origin/ergo` `7d40ef8`)

## Checklist Fasi
- [x] **FASE 0** — Audit hardware Colab, audit `ds4` (`origin/ergo`), budget byte `Amazon-FMR/Ergo-bf16`
- [x] **FASE 1** — Creazione e validazione `qa/eval_suite.py` (Livello 1 + Livello 2)
- [x] **FASE 2** — Tournament sui 6 layer reali su Colab A100-SXM4-40GB (REAP vs REAM sequenziale + non-routed `Q8_0`/`Q4_K` + parity `quants.c`) -> **STOP DI CONTROLLO**
- [ ] **FASE 3** — Patch runtime `ds4` (`exp/ergo-compact-support`) + QA/benchmark su Mini-Ergo
- [ ] **FASE 4** — Assemblaggio streaming 64 layer con checkpointing + Feedback Loop QA Livello 2
- [ ] **FASE 5** — `REPORT_FINALE.md` e separazione rilasci (HF community vs micro-PR `antirez/ds4`)

## Risorse e Ultimo Check
- Hardware: Colab `NVIDIA A100-SXM4-40GB` (`40.4 GiB` VRAM, `CUDA 13.0`, `12` vCPU, `83 GiB` RAM / `81 GiB` free, PyTorch `2.14.1+cu130`; G4/H100 HTTP 503) + controller VPS (`16` vCPU AVX2+FMA, `31 GiB` RAM, no GPU)
- Spazio `/tmp`: Colab A100 `0` shard residui in `/tmp/ergo-shard-cache`, `236 GB` `/tmp` liberi (`12 GB` tmpfs free su controller VPS)
- `HF_TOKEN`: verificato (presente in file `0600` fuori repo)
- `OPENROUTER_API_KEY`: verificato (presente in file `0600` fuori repo)
- Ultimo errore risolto: rimozione `tournament/_build` residuo e fix parser `<think>` / `\boxed{}` in `qa/eval_suite.py`

## NEXT_STEP
Attendere conferma utente su ricetta Fase 3/4 (`Candidato E 190.04 GB` vs `Candidato A 187.10 GB` ricalibrato `0.2:0.25:0.55` vs fallback `207.55 GB`) prima di creare `exp/ergo-compact-support` in `/tmp/ds4-runtime`.
