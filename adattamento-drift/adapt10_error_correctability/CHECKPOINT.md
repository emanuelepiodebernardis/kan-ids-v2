# ADAPT-10 — Riconciliazione TON seed 42 e IoT-23 48-1

## Confronto con i risultati originali

La tabella riporta i conteggi comuni alla ricostruzione e ai
riferimenti 06I e 07. Tutte le politiche sono valutate dal blocco 20
sugli stessi ID. I numeri coincidono in ogni blocco, comprese le
transizioni appaiate. [CSV di riconciliazione](risultati/RECONCILIATION.csv)

| Fonte | Politica | TP | FP | FN | TN |
|---|---|---:|---:|---:|---:|
| TON, seed 42 | Frozen/B | 662.716 | 38.848 | 2.383.650 | 264.759 |
| TON, seed 42 | Fixed | 676.492 | 40.965 | 2.369.874 | 262.642 |
| TON, seed 42 | Live | 678.411 | 31.918 | 2.367.955 | 271.689 |
| IoT-23 48-1, seed 42 | Frozen/B, Fixed e Live | 1.155.740 | 2 | 864 | 1.129 |

| Fonte | Blocchi valutati | Righe valutate | Istantanee FIT verificate | Calendario |
|---|---:|---:|---:|---|
| TON, seed 42 | 335 | 3.349.973 | 355 | ID e ruoli 06E verificati |
| IoT-23 48-1, seed 42 | 116 | 1.157.735 | 136 | ID e ruoli 07 verificati |

Gli stati e le soglie provengono dagli artefatti A/B. Su TON, Live
recupera 16.230 attacchi, ne perde 535, corregge 7.987 falsi allarmi
e ne aggiunge 1.057 rispetto a Frozen/B. Il saldo è +15.695 TP e
−6.930 FP. Sulla 48-1, Fixed e Live coincidono con Frozen/B
anche per famiglia. [Manifest di riconciliazione](risultati/RECONCILIATION_MANIFEST.json)

## Opportunità sulla 48-1

Il requisito temporale di tre ID distinti da almeno due blocchi
entro k−2 è soddisfatto in **6 FN su 864 (0,69%)**. Per 773 FN la chiave
compare per la prima volta e in altri 85 il tempo disponibile è
insufficiente a raggiungere il requisito.

| Famiglia | Attacchi valutati | FN Frozen/B | Prima comparsa | Tempo insufficiente | Opportunità con selezione FIT insufficiente |
|---|---:|---:|---:|---:|---:|
| Attack | 841 | 443 | 439 | 4 | 0 |
| C&C-HeartBeat-Attack | 788 | 421 | 334 | 81 | 6 |
| Totale delle famiglie con FN | 1.629 | 864 | 773 | 85 | 6 |

La distinzione tra ostacoli e correzioni riguarda anche questi sei
casi. La storia completa offre supporto numerico e temporale, ma
la FIT effettivamente arrivata è insufficiente. Nella verifica
storica 07, 863 FN precedono l’arrivo di qualunque FIT della stessa
chiave. In un caso è arrivata un’etichetta della classe effettiva
e la chiave è già uscita dalla memoria. Il conteggio storico
richiede l’arrivo di almeno un’etichetta. Il requisito temporale
conta tre ID da due blocchi. Le predizioni appaiate mostrano **zero
correzioni Live o Fixed** sui FN di Frozen/B. Nei due FP, la
chiave compare per la prima volta. Su questa cattura il risultato
è coerente con l’ipotesi sulla scarsità di precedenti.
[Ostacoli e fattori per blocco](risultati/OSTACOLI_PER_BLOCCO.csv) ·
[Supporti per famiglia](risultati/METRICHE_PER_FAMIGLIA.csv)

## Lettura esplorativa di TON

Con il seed 42, il requisito temporale è soddisfatto da 579.673 FN
su 2.383.650 e da 32.008 FP su 38.848. Le cause principali sono
esclusive. I fattori sovrapposti, incluso il conflitto negli stati
passati, arrivati e residenti, restano disponibili nel CSV.

| Esito o primo ostacolo osservato | FN | FP |
|---|---:|---:|
| Prima comparsa | 1.661.275 | 6.808 |
| Ritardo | 2.847 | 1.543 |
| Tempo insufficiente | 142.354 | 32 |
| Selezione | 500.427 | 753 |
| Permanenza | 23.795 | 1.346 |
| Conflitto | 35.715 | 20.379 |
| Decisione con evidenza utilizzabile | 1.007 | 0 |
| Correzione Live osservata | 16.230 | 7.987 |
| Indeterminato | 0 | 0 |

Tra gli errori con opportunità sufficiente, ritardo, selezione
e permanenza sono il primo ostacolo per 526.721 FN su 579.673.
Tra i FP con opportunità, il conflitto è il primo ostacolo per
20.379 casi su 32.008 e ritardo, selezione e permanenza ne
contano 3.642. Questo riscontro riguarda il seed 42.

Fra le righe valutate, il minimo empirico d’errore di una regola
fissa per chiave su TON è 48.104 su 3.349.973. Consentendo una
decisione separata per ogni chiave e blocco, il minimo empirico
scende a 26.975. Sulla 48-1 non emergono conflitti fra le etichette
degli stessi vettori nelle righe valutate. I conteggi empirici usano
le etichette offline. Il conflitto nella sola storia disponibile
è rendicontato per blocco con il denominatore del prefisso k−2.
[Conflitti globali](risultati/CONFLITTI_GLOBALI.csv) ·
[Conflitti e storia disponibile](risultati/CONFLITTI_PER_BLOCCO.csv)

XSS è già presente prima del blocco 62, con 52.190 flussi su
620.000. Nei blocchi 62–272 conta 2.056.754 flussi su 2.110.000.
Nella transizione 270–275 si contano 53.150 normali su 60.000 flussi.
Gli intervalli derivano dall’osservazione della stessa cattura
e sono descrittivi. I tassi per riga e con peso uniforme per
chiave sono disponibili per gli strati visto e nuovo in A/B/C.
Per esempio, negli strati benigni già visti, il FPR passa dal
18,10% al 14,18% per riga. A peso uniforme per chiave passa
dal 4,86% al 4,91%. [Finestre](risultati/TON_FINESTRE.csv) ·
[Strati e pesi](risultati/TON_STRATI_CHIAVI.csv)

Il perimetro di questo checkpoint comprende soltanto le due fonti
al seed 42. La tabella è pronta per il riesame prima di valutare
gli altri seed o catture. [Protocollo](PROTOCOLLO.md) ·
[Comandi](COMANDI.md) · [Manifest della diagnosi](risultati/DIAGNOSTIC_MANIFEST.json)
