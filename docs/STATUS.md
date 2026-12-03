# Stato progetto EcoPercept — fine settimana 3

## Completato
- Ambiente PyBullet con KUKA iiwa (task: reach)
- Metrica J/STR (Joule per Successful Task) implementata e testata
- Baseline scripted (IK) con success rate 100%
- Dataset behavior cloning: 57.044 campioni (stato 6-dim -> azione 7-dim)
- MLP (64-64 hidden, 3 layer) addestrata: val MSE 0.000123, no overfitting
- Confronto pulito (20 episodi per run):

| Policy   | Profilo | J/STR (J) | std   | Success |
|----------|---------|-----------|-------|---------|
| Scripted | jetson  | 0.163     | 0.037 | 100%    |
| MLP      | jetson  | 0.166     | 0.102 | 100%    |
| Scripted | laptop  | 0.383     | 0.091 | 100%    |
| MLP      | laptop  | 0.370     | 0.237 | 100%    |

## Risultato onesto
La MLP eguaglia la IK come success rate. Su laptop consuma ~3% in meno in media
ma con varianza molto maggiore. L'inferenza neurale non e' automaticamente
piu' efficiente della IK classica su questo task.

## Prossimo (settimana 4-6)
- Pareto search: successo vs energia
- Riduzione varianza MLP (quantizzazione, pruning, regolarizzazione)
- Aggiornamento comparison.md e technical report v0.1

## Comandi chiave
python scripts\run_baseline.py --episodes 20 --profile laptop
python scripts\run_baseline.py --episodes 20 --profile jetson
python scripts\eval_mlp.py --episodes 20 --profile laptop
python scripts\eval_mlp.py --episodes 20 --profile jetson
python scripts\compare_profiles.py
