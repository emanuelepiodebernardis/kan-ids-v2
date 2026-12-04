# ADAPT-08 — emendamento per la selezione della cattura

Preregistrazione del 1 dicembre 2026. Si parte dalla consegna iniziale
`865e8bc967d3409e0a2e69fb623a5abd9ddbc8af`, conservata nella Draft PR #28.
Le esclusioni di 60-1 e 9-1 restano nel [rendiconto iniziale](../adapt08_quartile_memory/delivery/PREFLIGHT.json).

## Ordine fissato prima dei log

| Priorità | Cattura IoT-23 v1.0.0 | Periodo descritto dal publisher | Log Zeek etichettato |
|---:|---|---|---|
| 1 | `CTU-IoT-Malware-Capture-7-1` | Luglio 2018, avvio il 20 luglio | `bro/conn.log.labeled`, circa 1,5 GiB |
| 2 | `CTU-IoT-Malware-Capture-52-1` | Marzo 2019, avvio l’8 marzo | `bro/conn.log.labeled`, circa 2,9 GiB |
| 3 | `CTU-IoT-Malware-Capture-43-1` | Gennaio 2019, timeline del 10 gennaio | `labeled/conn.log.labeled`, circa 8,7 GiB |

Il catalogo riporta flussi benigni e malevoli e volumi grezzi compatibili
con il controllo. Fra le tre sessioni selezionate si procede per dimensione
del log crescente. Le date di catalogo orientano la scelta; gli intervalli
effettivi si ricavano dai log. La cronologia Git locale di `adattamento-drift`
e i rendiconti disponibili non mostrano un uso precedente di queste tre
sessioni. La preregistrazione usa catalogo, timeline e indici dei file.
L’accesso al contenuto dei log avviene soltanto dopo questo commit.

[Catalogo IoT-23](https://www.stratosphereips.org/datasets-iot23) ·
[Release v1.0.0](https://doi.org/10.5281/zenodo.4743746) ·
[7-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-7-1/bro/) ·
[52-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-52-1/bro/) ·
[43-1](https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios/CTU-IoT-Malware-Capture-43-1/labeled/)

## Criteri e arresto

Si usano i criteri del [protocollo iniziale](../adapt08_quartile_memory/PROTOCOL.md).
Le otto feature restano `duration`, `orig_bytes`, `resp_bytes`, `missed_bytes`,
`orig_pkts`, `orig_ip_bytes`, `resp_pkts` e `resp_ip_bytes`. Il preflight
verifica integrità del log, schema, UID, etichette, timestamp, completezza
delle feature e compatibilità temporale con le catture già esaminate
(1-1, 35-1, 48-1, 60-1 e 9-1). L’ordinamento resta per `ts + duration` a
microsecondi, con spareggio per riga. I tagli A/B/D restano 40/20/40%
con le frontiere spostate dopo i pari. Occorrono entrambe le classi in
A, B e D dopo il warm-up, e più di 200.000 flussi completi in D. Il
warm-up resta di 20 blocchi da 10.000 flussi.

Si esamina una cattura alla volta. Un problema di trasporto o un file
incompleto richiede di recuperare lo stesso log prima di procedere. Solo
un’esclusione strutturale documentata permette di passare alla successiva.
Il controllo termina alla prima idonea oppure all’esclusione della terza.
Si riportano, per ciascuna esaminata, flussi completi in D, benigni e attacchi
dopo il warm-up ed esito. Se un difetto strutturale impedisce il conteggio,
i supporti si marcano come non disponibili con il motivo. Si conservano
gli SHA-256 e il rendiconto del preflight. La fase termina con la proposta
della cattura idonea o con il verbale delle esclusioni. Il replay verrà
concordato separatamente.
