# Stato progetto EcoPercept — fine settimana 4

## Completato (settimana 1-3)
- Ambiente PyBullet KUKA iiwa, task reach
- Metrica J/STR
- Baseline scripted: 0.163 J (jetson), 0.383 J (laptop)
- MLP behavior cloning (57k campioni): 0.166 J (jetson), 0.370 J (laptop)

## Completato (settimana 4)
- Pareto search su hidden size: 16, 32, 64, 128, 256
- Risultati (20 episodi/config, laptop):

| id | hidden | success | J/STR | std   |
|----|--------|---------|-------|-------|
| 1  | 16     | 85%     | 0.853 | 0.476 |
| 2  | 32     | 100%    | 0.689 | 0.472 |
| 3  | 64     | 100%    | 0.412 | 0.249 |
| 4  | 128    | 100%    | 0.621 | 0.275 |
| 5  | 256    | 100%    | 0.659 | 0.252 |

- Grafico frontiera: results/pareto_laptop.png
- Script: scripts/pareto_search.py, scripts/plot_pareto.py

## Interpretazione onesta
- hidden=16 troppo piccolo: 85% success, J/STR penalizzato dai fallimenti
- hidden=64 e' il miglior compromesso (0.412 J)
- Reti piu' grandi (128, 256) consumano di piu' senza guadagno in success
- La varianza energetica resta alta (std 0.25-0.48) su tutte le configurazioni

## Prossimo (settimana 5-6)
- Quantizzazione ONNX int8 come seconda dimensione della search
- Confronto PyTorch vs ONNX Runtime (latenza, J/STR)
- Technical report v0.1

## Comandi chiave
python scripts\pareto_search.py --episodes 20 --profile laptop --out pareto_laptop.csv
python scripts\plot_pareto.py
