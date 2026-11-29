# ADAPT-07 — disponibilità del feedback al momento degli errori

I tre metodi del confronto primario hanno prodotto le stesse decisioni.
Abbiamo riconciliato i **954 errori** di Frozen/B, dopo i
20 blocchi di riscaldamento, con le confusioni per blocco e per gruppo.
La diagnosi usa gli stati A/B già salvati, lo stesso 1% di richieste e
lo stesso ritardo. Un’etichetta FIT richiesta in `k` diventa utilizzabile in
`k+2`. CONTROL resta fuori dalla memoria. La chiave usa soltanto le feature
disponibili alla previsione.

Su **48-1** i 864 attacchi mancati sono tutti in due gruppi.

- `Malicious:Attack` con 443/841 attacchi mancati, 442 chiavi fra gli errori e al massimo 2 errori sulla stessa chiave.
- `Malicious:C&C-HeartBeat-Attack` con 421/788 attacchi mancati, 347 chiavi fra gli errori e al massimo 5 errori sulla stessa chiave.

Fra questi attacchi mancati, il numero di casi con almeno un’etichetta FIT
già arrivata per la stessa chiave è 1. I casi con
un esempio ancora in FIT192 sono 0 e quelli
con supporto concorde sufficiente sono 0.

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
