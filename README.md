# EcoPercept
**Energy-aware perception & control for embodied AI.**

## Idea
Un framework che cerca automaticamente architetture di percezione e policy di controllo
per robot, ottimizzando **Joule per task riuscito (J/STR)** e misurando onestamente
il **sim-to-real gap** su hardware limitato (Jetson / Raspberry / ESP32).

## Metrica centrale
**J/STR = energia totale consumata durante un episodio riuscito.**

## Stack (zero budget)
- Simulazione: PyBullet (CPU)
- Policy: scripted -> MLP -> CNN
- Edge inference: ONNX Runtime, int8 quantization, thread-limited
- Hardware reale (fase 2): smartphone come camera, Raspberry/ESP32, misuratore USB

## Licenza
MIT
