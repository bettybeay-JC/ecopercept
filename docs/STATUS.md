# Stato progetto EcoPercept — fine settimana 1-2

## Completato
- Ambiente PyBullet con KUKA iiwa (task: reach)
- Metrica J/STR (Joule per Successful Task) implementata e testata
- Baseline scripted (IK) con success rate 100%
- Profili di potenza: laptop_i7_1165g7 (20W), jetson_orin_nano (8W)
- Confronto laptop vs jetson: 0.43 J vs 0.16 J per task riuscito

## Prossimo (settimana 3-4)
- Baseline MLP (rete neurale che imita la scripted)
- Baseline CNN (percezione da camera)
- Misura J/STR di ciascuna

## Comandi chiave
python scripts\run_baseline.py --episodes 20
python scripts\run_baseline.py --episodes 20 --profile jetson
python scripts\compare_profiles.py
