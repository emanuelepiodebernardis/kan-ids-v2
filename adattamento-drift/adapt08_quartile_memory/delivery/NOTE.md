# ADAPT-08 — esito del preflight

**Esito: nessuna delle due catture è idonea al pilot preregistrato.**
Il preflight ha applicato i requisiti del [protocollo](../PROTOCOL.md) ai
due log Zeek completi. Ciascuna cattura richiede più di 200.000 flussi
ammissibili in D e la presenza di entrambe le classi dopo il riscaldamento.

| Cattura | Flussi nel log | Completi sulle otto feature | Completi in D (benigni / attacchi) | Valutabili dopo il warm-up |
|---|---:|---:|---:|---:|
| 60-1, primaria | 3.581.028 | 624 | 250 (237 / 13) | 0 |
| 9-1, riserva | 6.378.293 | 16.612 | 6.645 (6.583 / 62) | 0 |

In entrambe le catture le righe escluse sono prive dei valori richiesti in
`duration`, `orig_bytes` e `resp_bytes`. Sono 3.580.404 nella 60-1 e
6.361.681 nella 9-1. Il catalogo conta tutti i flussi del log. Il preflight
misura invece la popolazione utilizzabile con le otto feature e l’ordine
temporale richiesti. La selezione della riserva è avvenuta dopo il blocco
strutturale della 60-1 e prima di qualsiasi confronto fra politiche.

Il confronto fra memoria a fasce fissata e aggiornata resta da misurare.
Qui il preflight si è concluso prima di stimare quartili, addestrare o
calibrare il modello ed eseguire predizioni. La diagnosi riguarda quindi
l’idoneità dei dati e non fornisce un esito sul merito del raggruppamento.

Il [rendiconto del preflight](PREFLIGHT.json) riporta gli SHA-256 dei due
log, la provenienza del codice, i supporti per tratto e gli intervalli UTC.
Protocollo `cadd42d3202643dc7c71ee9c46ec84854a41f140`. Preflight eseguito
al commit `f207e28825cc51ad6736de6872bde6a8794e2d7c`.

Una seconda lettura dei log ha confermato gli hash, i campi mancanti,
i tagli temporali e i supporti per classe. Passano 138 test mirati,
inclusi gli 11 del nuovo runner.
