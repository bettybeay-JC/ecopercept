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

## Settimana 7-8: Pick-and-place + Vision

### Pick-and-place (fallimento onesto)
- Dataset: 90.585 campioni (stato 9-dim)
- MLP feedforward: 5% success, J/STR 1.70 J
- LSTM (seq 10): 0% success, energia 3.4-13.9 J/ep
- Causa: policy esperta discontinua (grasp -> place), behavior cloning ingenuo fallisce

### Vision (CNN)
- Dataset: 5.000 immagini 64x64 + azioni
- CNN (3 conv + 2 FC): val MSE 2.4e-4
- Success rate: 60%, J/STR 20.36 J
- Costo: forward convoluzionale ~100x piu' caro della MLP su stato

### Risultati complessivi (5 modelli, laptop)
| Modello | Task | Success | J/STR |
|---------|------|---------|-------|
| onnx_f32 | reach | 100% | 0.215 |
| mlp_pytorch | reach | 100% | 0.370 |
| cnn | reach vision | 60% | 20.36 |
| mlp_pp | pick-place | 5% | 1.70 |
| lstm_pp | pick-place | 0% | n/a |

### Prossimo
- Video demo con GUI
- Hardware reale (sim-to-real): misuratore USB + Jetson/Raspberry

## Video demo (completato)
- results/demo_v1.mp4 (121 KB, 30 fps, 3 sequenze: scripted -> MLP -> scripted)
- Generato con PyBullet getCameraImage + ffmpeg (soluzione nativa, no OBS)
- Script: scripts/demo_video.py
