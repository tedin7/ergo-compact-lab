# RULES.md — Vincoli Operativi Rigidi (Immutabili)

Questo file contiene le regole non derogabili del progetto `ergo-compact-lab`. Rileggilo sempre all'inizio di ogni sessione prima di eseguire qualsiasi comando.

## 1. Isolamento totale da `antirez/ds4` e dalla PR `feat/ergo-dspark`
- Tutto il codice del laboratorio (script, calibrazione, QA, report, file di stato) vive in `/tmp/ergo-compact-lab` con un proprio repository Git locale.
- Clona `https://github.com/antirez/ds4` (branch `origin/ergo`) in `/tmp/ds4-runtime` solo come motore di esecuzione/test.
- Qualsiasi eventuale modifica a `ds4` va isolata sul branch locale `exp/ergo-compact-support`. NON toccare mai il branch o la PR di `feat/ergo-dspark`.
- NON aprire PR pubbliche e NON fare `git push` su GitHub senza conferma esplicita dell'utente.

## 2. Gestione disco Colab (~205 GB liberi) e streaming 1 layer alla volta
- Controlla sempre `df -h /tmp` prima di qualsiasi download.
- NON scaricare MAI piu di **1 layer** (o gli shard strettamente necessari a 1 layer) alla volta da `Amazon-FMR/Ergo-bf16`.
- Elabora in streaming, salva solo i tensori compressi o le metriche JSON, e **cancella immediatamente** gli shard BF16 grezzi prima di passare al layer successivo.
- Se `HF_TOKEN` manca nell'ambiente, segnalalo negli `[UPDATE]` e gestisci i download con retry esponenziale anti-429.

## 3. Persistenza su Google Drive (solo file leggeri)
- Alla fine di ogni step significativo aggiorna `STATE.md`, `DECISIONS.md` e `metrics.json`.
- Sincronizza su `gdrive:Progetti/ergo-compact-lab` via `rclone` SOLO codice, script, file `.md`, `.json`, log testuali e report.
- **VIETATO** caricare in `gdrive:Progetti/ergo-compact-lab` o in Git (`tedin7/ergo-compact-lab`) file `.gguf`, `.safetensors`, `.bin`, `.pt`, pesi o binari compilati (`.o`, eseguibili): usa sempre filtri `--exclude` espliciti in `rclone`. **Eccezione esplicita dell'utente (2026-12-04):** e consentito lo staging temporaneo di `.gguf` in una cartella dedicata esterna a `Progetti/ergo-compact-lab` (es. `gdrive:_tmp_ergo_g4_transfer/`) per trasferimenti rapidi VM-to-VM (es. A100 -> G4/H100), da ripulire al termine dell'uso.

## 4. Onesta assoluta sulla qualita (Zero finti PASS)
- Un modello `<= 195 GB` che genera codice rotto, loop ripetitivi, NaN/Inf o perde ragionamento e un **FALLIMENTO**, non un successo.
- Non saltare test falliti, non inventare metriche, non nascondere regressioni.
- Se un livello di compressione fallisce i gate QA, attiva il feedback loop di correzione; se il target `<= 195 GB` non regge la qualita nemmeno dopo il tuning, dichiara onestamente il fallimento del target e certifica la soglia minima in GB a cui tutti i gate QA restano verdi.

## 5. Formato obbligatorio degli aggiornamenti
Dopo ogni azione significativa stampa subito questo blocco in italiano:

```text
[UPDATE | FASE X.Y | STATO: IN CORSO / OK / ROLLBACK-TUNING / BLOCCATO]
- Fatto: <operazione appena completata>
- Metriche / QA: <cosine, SQNR, pass-rate, tok/s, GB stimati o reali>
- Risorse: <spazio libero /tmp, VRAM e RAM in uso>
- Decisione feedback loop: <AVANTI / RICALIBRA / STOP e perche>
- Prossimo passo: <azione immediata successiva>
```
