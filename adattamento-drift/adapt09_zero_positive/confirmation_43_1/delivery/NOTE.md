# ADAPT-09 — esito del preflight sulla 43-1

**La 43-1 non è idonea al replay preregistrato.** D contiene 28.338
flussi completi, di cui 213 benigni e 28.125 d’attacco. Il warm-up di
200.000 flussi li esaurisce. Il segmento valutabile è vuoto, quindi
il controllo si ferma prima del fit, della calibrazione e del replay.

| Segmento | Flussi completi | Benigni | Attacchi |
|---|---:|---:|---:|
| A | 28.338 | 406 | 27.932 |
| B | 14.169 | 4 | 14.165 |
| D completo | 28.338 | 213 | 28.125 |
| D assorbito dal warm-up | 28.338 | 213 | 28.125 |
| D dopo il warm-up | 0 | 0 | 0 |

Il log ufficiale contiene 67.321.809 osservazioni con UID univoco.
Di queste, 70.845 hanno tutte le otto caratteristiche ammissibili
(623 benigni e 70.222 attacchi). Le 67.250.964 esclusioni coincidono
con le righe prive di valori ammissibili per `duration`, `orig_bytes`
e `resp_bytes`. I supporti della tabella si riferiscono ai flussi completi
ordinati per completamento e divisi cronologicamente al 40/20/40%.

Il download ha restituito 9.363.261.631 byte con il marcatore di chiusura.
Lo SHA-256 del log, confermato da una verifica indipendente, è
`b2b485367edf1319a78914da346cc12fc54f4d178822efccd4e86b016599c5e7`.
[Log ufficiale IoT-23](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/)

Il protocollo è stato fissato in `147847f4a914d6b10ca3a23957067423e6eb1c02`.
Il preflight è stato eseguito da `03165986ccfe81698d708a38ef06d06c91024b85`.
[Protocollo](../PROTOCOL.md) · [Comando](../COMMANDS.md) ·
[Tabella dei supporti](SUPPORT.csv) · [Rendiconto e hash](PREFLIGHT.json)
