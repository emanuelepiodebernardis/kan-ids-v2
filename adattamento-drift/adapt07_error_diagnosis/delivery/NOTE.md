# ADAPT-07 — disponibilità del feedback al momento degli errori

I tre metodi del confronto primario hanno prodotto le stesse decisioni.
Abbiamo riconciliato i **954 errori** di Frozen/B, dopo i
20 blocchi di riscaldamento, con le confusioni per blocco e per gruppo.
La diagnosi usa gli stati A/B già salvati, lo stesso 1% di richieste e
lo stesso ritardo. Un’etichetta FIT richiesta in `k` diventa utilizzabile in
`k+2`. CONTROL resta fuori dalla memoria. La chiave usa soltanto le feature
disponibili alla previsione.

| Cattura | Gruppo | Errori / flussi della classe | FIT già arrivata | Ancora in FIT192 | Supporto concorde sufficiente | Errori confermati da FIT192 |
|---|---|---:|---:|---:|---:|---:|
| 35-1 | C&C-FileDownload | 1 FN / 1 attacco | 0 | 0 | 0 | 0 |
| 35-1 | DDoS | 87 FN / 1.163.902 attacchi | 11 | 0 | 0 | 0 |
| 48-1 | Benigno | 2 FP / 1.131 benigni | 0 | 0 | 0 | 0 |
| 48-1 | Attack | 443 FN / 841 attacchi | 0 | 0 | 0 | 0 |
| 48-1 | C&C-HeartBeat-Attack | 421 FN / 788 attacchi | 1 | 0 | 0 | 0 |

Ogni colonna FIT conta i flussi errati per cui era vera la condizione al
momento della predizione, per la stessa chiave. FN indica gli attacchi mancati
e FP i falsi allarmi.

Su **48-1**, i 864 attacchi mancati sono tutti nei
gruppi `Attack` e `C&C-HeartBeat-Attack`. Fra gli errori dei due gruppi, il
CSV conta rispettivamente 442 e
347 chiavi distinte. La chiave più frequente
in ciascun gruppo ricorre rispettivamente in
2 e
5 errori. La concentrazione nelle due
categorie di traffico comprende quindi molte chiavi esatte.

Nelle due catture, 942 errori precedono l’arrivo di
qualsiasi etichetta FIT per la stessa chiave. In altri
12 casi era già arrivata almeno un’etichetta,
ma nessun esempio della chiave era ancora in memoria. Il numero di errori con
un’etichetta FIT già arrivata della classe effettiva, per la stessa chiave,
è 1. Le conferme errate sono
0 con FIT192 aggiornata e
0 con la memoria fissata a inizio blocco 20.
Il ritorno alla decisione di base per mancanza di evidenza non conta come conferma.

La [tabella per cattura e gruppo](ERRORS_BY_GROUP.csv) distingue le sei
categorie esclusive dalle misure di supporto, che si sovrappongono. Il
supporto del gruppo è il denominatore della classe pertinente all’errore.
Una chiave ammissibile richiede tre ID distinti, almeno due blocchi di
osservazione e unanimità. I conteggi descrivono il feedback effettivamente
disponibile nella traiettoria osservata. L’effetto di una diversa politica
di acquisizione o di una chiave meno restrittiva rimane da verificare.
