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

Il preflight termina con `BLOCKED`, `selected: null` e codice 2, prima
della stima dei quartili, del fit, della calibrazione e delle predizioni.
Il confronto fra memoria a fasce fissata e aggiornata resta da misurare
su una cattura idonea.

Il [rendiconto del preflight](PREFLIGHT.json) riporta gli SHA-256 dei due
log, gli hash del codice, i supporti per tratto, gli intervalli UTC e
l’ambiente. Il protocollo è al commit `cadd42d3202643dc7c71ee9c46ec84854a41f140`.
Il preflight iniziale (`f207e28`) e la rigenerazione (`c238d76`) producono
gli stessi conteggi, impronte dei log e motivi di esclusione.

Una seconda lettura dei log ha confermato gli hash, i campi mancanti,
i tagli temporali e i supporti per classe. Passano 143 test mirati, inclusi
i 16 di ADAPT-08. Un test con un log sintetico idoneo percorre l’intero
runner e verifica la scrittura dei quattro risultati, dei confronti e
del manifest. Due controprove rifiutano ciascun preflight reale alterato
a `PASS` senza correggerne i supporti, prima di avviare il fit.
