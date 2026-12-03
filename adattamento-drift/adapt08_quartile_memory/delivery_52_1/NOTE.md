# ADAPT-08 — pilot sulla cattura 52-1

Il confronto usa un solo replay, seed 42, su 772 blocchi valutati dopo i
20 blocchi di warm-up. Tutte le politiche condividono 7.711.820 flussi
etichettati come attacchi e 730 benigni. I conteggi appaiati si riferiscono
a flussi. Un solo falso allarme equivale
a circa **0,137 punti percentuali di FPR**. I tassi sotto usano i
denominatori complessivi, con il blocco finale di 2.550 flussi incluso.

| Politica | TP / attacchi | FN | FP / benigni | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| Frozen/B | 7.710.892 / 7.711.820 | 928 | 41 / 730 | 99,98797% | 5,616% |
| FIT192 esatta aggiornata | 7.710.892 / 7.711.820 | 928 | 41 / 730 | 99,98797% | 5,616% |
| FIT192 a fasce fissata | 7.711.820 / 7.711.820 | 0 | 730 / 730 | 100,00000% | 100,000% |
| FIT192 a fasce aggiornata | 7.711.088 / 7.711.820 | 732 | 206 / 730 | 99,99051% | 28,219% |

## Confronti appaiati

La candidata è sempre la memoria a fasce aggiornata. Un attacco è
*recuperato* se il controllo lo manca e la candidata lo rileva. È *perso*
nel caso inverso. Su un flusso benigno, un falso allarme è *aggiunto* se
compare con la candidata e *corretto* se scompare. I saldi ΔTP e ΔFP sono
rispettivamente recuperati meno persi e aggiunti meno corretti. Il criterio
preregistrato richiede ΔTP > 0 e ΔFP ≤ 0 nei totali.

| Controllo | Attacchi recuperati | Attacchi persi | FP aggiunti | FP corretti | ΔTP | ΔFP | Criterio soddisfatto |
|---|---:|---:|---:|---:|---:|---:|---|
| **Fasce fissate** | **0** | **732** | **0** | **524** | **−732** | **−524** | No |
| Frozen/B | 196 | 0 | 165 | 0 | +196 | +165 | No |
| Chiave esatta aggiornata | 196 | 0 | 165 | 0 | +196 | +165 | No |

Nel confronto principale, la memoria fissata segnala tutti i flussi
valutati. L’aggiornamento riduce il FPR dal 100,000% al 28,219%
(−71,781 punti percentuali), con 732 flussi d’attacco persi. Le due
politiche producono decisioni diverse in 502 blocchi su 772, a partire
dal blocco 193 (indici da zero). Rispetto a Frozen/B e alla chiave esatta,
i 196 recuperi si accompagnano a 165 falsi allarmi aggiuntivi. Tutti e tre
i confronti mancano il criterio preregistrato. Il risultato descrive
questa cattura e questo seed.

## Copertura e feedback

| Memoria | Flussi con chiave ammissibile | Copertura | Chiavi ammissibili distinte incontrate | Flussi con chiave in conflitto | Chiavi in conflitto distinte incontrate |
|---|---:|---:|---:|---:|---:|
| Chiave esatta aggiornata | 7.389.022 | 95,805% | 17 | 0 | 0 |
| Fasce fissate | 7.712.550 | 100,000% | 3 | 0 | 0 |
| Fasce aggiornate | 5.971.839 | 77,430% | 3 | 1.717.143 | 1 |

Per cinque delle otto caratteristiche, i tre quartili stimati su A
confluiscono nel solo confine zero. Con la regola di uguaglianza alla fascia
superiore, questi cinque campi assegnano tutti i valori ammissibili alla
stessa fascia. I dettagli sono nei [quartili salvati](QUARTILES.json).
Le tre chiavi ammissibili fissate a inizio blocco 20 avevano solo etichette
di attacco e coprono tutti i flussi poi valutati. Questo spiega il FPR del
100% della memoria fissata sulla 52-1.

La copertura è la quota di **flussi valutati** la cui chiave è ammissibile
al momento della decisione. Include i casi in cui la classe restituita
coincide con Frozen/B. Le chiavi distinte si contano sull’unione dei
blocchi valutati. Il calendario comune totalizza 79.125
richieste in D, di cui 19.781 CONTROL e 59.344 RANDOM_FIT, con budget
dell’1% per blocco arrotondato per difetto. Il [registro per blocco](FEEDBACK.csv)
conserva i conteggi e le istantanee FIT.

## Provenienza e controlli

Esecuzione `4946a5960383b46eddb2a132bb8734407b7d45c8`, a partire dal
[preflight approvato](../../adapt08_capture_screening/delivery/PREFLIGHT.json).
Le fasi misurate sono caricamento 410,6 s, quartili 4,3 s, fit 20,9 s,
calibrazione 42,3 s e replay 321,5 s. Gli SHA-256, lo stato A/B e
l’ambiente sono registrati nel [manifest](MANIFEST.json).

Sono passati 155 test mirati. Il dettaglio per blocco riconcilia confusioni,
transizioni appaiate e copertura. Una ricostruzione indipendente dal log
originale ha confermato il digest degli ID e dei ruoli delle richieste e
le 792 istantanee causali di FIT, riscaldamento incluso.
[Risultati](RESULTS.csv) · [Confronti](PAIRS.csv) · [Comandi](../PILOT_52_1.md)
