# Stato progetto EcoPercept — fine settimana 5

## Completato (settimana 1-4)
- Ambiente PyBullet KUKA iiwa, task reach
- Metrica J/STR
- Baseline scripted: 0.163 J (jetson), 0.383 J (laptop)
- MLP behavior cloning (57k campioni), 100% success
- Pareto search: hidden=64 ottimale (0.412 J su laptop)
- Grafico frontiera: results/pareto_laptop.png

## Completato (settimana 5): ONNX + quantizzazione
- Export ONNX float32 e int8
- Valutazione comparativa PyTorch vs ONNX f32 vs ONNX int8
- Risultati (20 episodi/modello):

| name              | profile | J/STR  | std    | success |
|-------------------|---------|--------|--------|---------|
| onnx_f32          | jetson  | 0.0837 | 0.0545 | 100%    |
| onnx_int8         | jetson  | 0.1422 | 0.0475 | 100%    |
| pytorch_f32       | jetson  | 0.1469 | 0.0991 | 100%    |
| scripted          | jetson  | 0.1631 | 0.0367 | 100%    |
| mlp_pytorch       | jetson  | 0.1661 | 0.1019 | 100%    |
| onnx_f32          | laptop  | 0.2148 | 0.1364 | 100%    |
| mlp_pytorch       | laptop  | 0.3700 | 0.2371 | 100%    |
| scripted          | laptop  | 0.3831 | 0.0905 | 100%    |
| onnx_int8         | laptop  | 0.3982 | 0.1349 | 100%    |
| pytorch_f32       | laptop  | 0.4275 | 0.2650 | 100%    |

## Risultato chiave
ONNX Runtime float32 riduce J/STR del 44-49% vs scripted e del 49-50% vs PyTorch,
mantenendo 100% success. La quantizzazione int8 NON conviene su reti < 10k
parametri (overhead dequantizzazione > risparmio).

## Artefatti
- results/SUMMARY.md (tabella completa)
- results/onnx_laptop.csv, onnx_jetson.csv
- scripts/export_onnx.py, quantize_onnx.py, eval_onnx.py, summary_all.py

## Prossimo (settimana 6-8)
- Technical report v0.1 (docs/report_v0.md)
- Figura principale: bar chart J/STR per tutti i modelli
- README aggiornato con risultati
- Eventuale demo video
