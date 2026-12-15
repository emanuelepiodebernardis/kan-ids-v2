# ADAPT-09 — prima tabella sulla cattura 52-1

La nuova memoria aggiornata soddisfa il criterio preregistrato sulla 52-1
al seed 42. Rispetto a Frozen/B rileva **45 flussi d’attacco in più** e
produce **un falso allarme in meno**. Il confronto riguarda 772 blocchi
dopo il warm-up, con 7.711.820 flussi d’attacco e 730 benigni per politica.
Un falso allarme equivale a circa 0,137 punti percentuali di FPR.

| Politica | TP | FP | FN | TN | Attacchi | Benigni | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen/B | 7.710.892 | 41 | 928 | 689 | 7.711.820 | 730 | 99,98797% | 5,616% |
| Fasce originali aggiornate | 7.711.088 | 206 | 732 | 524 | 7.711.820 | 730 | 99,99051% | 28,219% |
| Nuove fasce fissate | 7.710.937 | 41 | 883 | 689 | 7.711.820 | 730 | 99,98855% | 5,616% |
| Nuove fasce aggiornate | 7.710.937 | 40 | 883 | 690 | 7.711.820 | 730 | 99,98855% | 5,479% |

## Confronti appaiati

La candidata è sempre la nuova memoria aggiornata. Un recupero è un
flusso d’attacco rilevato dalla candidata e mancato dal controllo. Una
perdita è la transizione inversa. Un FP aggiunto o corretto è un allarme
che rispettivamente compare o scompare su un benigno.

| Controllo | Attacchi recuperati | Attacchi persi | FP aggiunti | FP corretti | ΔTP | ΔFP |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen/B, confronto principale** | **45** | **0** | **0** | **1** | **+45** | **−1** |
| Fasce originali aggiornate | 37 | 188 | 0 | 166 | −151 | −166 |
| Nuove fasce fissate | 0 | 0 | 0 | 1 | 0 | −1 |

Rispetto alle nuove fasce fissate, l’aggiornamento corregge un falso
allarme. Le due nuove politiche rilevano gli stessi flussi d’attacco.
Su questa cattura il recupero dei 45 attacchi è quindi già presente con
la codifica zero/positivo e la memoria fissata dopo il warm-up.

## Che cosa succede sugli stessi flussi

| Eventi ADAPT-08 rispetto a Frozen/B | Eventi originari | Conservati | Tornati alla decisione Frozen/B |
|---|---:|---:|---:|
| Attacchi recuperati | 196 | 8 | 188 |
| Falsi allarmi aggiunti | 165 | 0 | 165 |

Fuori dai due gruppi originari, le nuove fasce aggiornate cambiano
**38 decisioni**: 37 recuperi su altri flussi d’attacco e un falso
allarme di Frozen/B corretto. In totale cambiano 391 decisioni rispetto
alle fasce originali aggiornate (188 + 165 + 38). I 45 recuperi rispetto a
Frozen/B comprendono quindi gli 8 conservati e i 37 nuovi.

## Riproducibilità

Il replay ripristina lo stato A/B e la soglia `7.312579692657117` di
ADAPT-08. Frozen/B e le fasce originali aggiornate riproducono le
confusioni pubblicate per blocco e nei totali. Le 792 istantanee FIT,
compreso il warm-up, e il digest del calendario coincidono con ADAPT-08.
Le 79.125 richieste in D si dividono in 19.781 CONTROL e 59.344 RANDOM_FIT.
Il protocollo è al commit `3035b7fab92c2fa9a81415644d68e24d3f02fb90`
e il codice eseguito al commit `9b8729219163ec24026cf3ec2b09fe69bb5a4b61`.
Sono passati 166 test mirati, inclusi tre controlli sui file consegnati
che si possono eseguire senza la cattura. Il risultato riguarda un solo
replay di sviluppo sulla 52-1. La 43-1 resta disponibile per verifica
indipendente.

[Risultati](RESULTS.csv) · [Confronti](PAIRS.csv) · [Attribuzione](ATTRIBUTION.csv) ·
[Blocchi](BLOCKS.csv) · [Manifest](MANIFEST.json) · [Comandi](../COMMANDS.md)

**Aggiornamento del 15 dicembre 2026.** Il preflight successivo sulla 43-1
ha contato 28.338 flussi completi in D, tutti assorbiti dal warm-up
preregistrato di 200.000 flussi. La verifica si è fermata prima del replay.
[Esito e rendiconto del preflight 43-1](../confirmation_43_1/delivery/NOTE.md)
