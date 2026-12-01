# ADAPT-08 — esito dello screening delle nuove catture

La **52-1** è la prima cattura idonea nell’ordine fissato dall’emendamento
`cb1d49a8df706bbda4265d8d0ea89120448546ee`.

| Cattura esaminata | Flussi completi in D | Benigni dopo il warm-up | Attacchi dopo il warm-up | Esito |
|---|---:|---:|---:|---|
| 7-1 | 14.069 | 0 | 0 | Esclusa. Il warm-up esaurisce D. |
| 52-1 | 7.912.550 | 730 | 7.711.820 | Idonea. Entrambe le classi restano rappresentate dopo il warm-up. |

Sono state applicate le otto caratteristiche e la separazione temporale
del protocollo, con 200.000 flussi di riscaldamento. Nella 52-1 il segmento
valutabile contiene 7.712.550 flussi. Il criterio di arresto si applica al
PASS della 52-1. La terza cattura, 43-1, rimane inesaminata.

Il [rendiconto](PREFLIGHT.json) conserva gli SHA-256 dei log, i supporti
per tratto e i motivi di esclusione. Lo screening è stato eseguito al
commit `d15126832e60cf583658e5ff0e7eebe1dc56b8db`. I conteggi appaiati
delle politiche saranno oggetto del replay da concordare.

Una seconda lettura dei due log ha confermato gli hash e i conteggi
cronologici per classe nei segmenti A, B, D e D dopo il warm-up.
