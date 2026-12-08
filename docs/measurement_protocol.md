# Measurement Protocol: Real-Hardware J/STR

This document describes how to measure J/STR on real hardware using a USB-C
power meter, and how to compare it with the simulated values.

## Equipment

- USB-C power meter (YOJOCK, Pimoroni, or similar) with:
  - Voltage, current, power (W) display
  - Cumulative energy (Wh or mWh) if available
- Laptop (i7-1165G7, 20W TDP) or Jetson Orin Nano (8W)
- USB-C charger and cables (with E-marker for high current)
- (Optional) Webcam UVC for vision tasks

## Procedure

### 1. Baseline: idle power

Before running any policy, measure the **idle power** of the device:
- Connect the power meter between the charger and the device
- Close all applications
- Wait 30 seconds for stabilization
- Record the idle power (W) for 60 seconds, every 5 seconds
- Compute the mean idle power: P_idle

This is the power the device consumes even when doing nothing. It must be
subtracted from the total power during the episode.

### 2. Episode: scripted policy

- Launch python scripts/measure_real.py --sample-every 1
- When prompted, read the power meter and type the value (W)
- The script will run one episode of scripted policy
- At the end, note the energy (J) and J/STR (J)
- Repeat 3 times, take the mean

### 3. Episode: MLP policy

- Same as above, but select the MLP policy when prompted
- Repeat 3 times, take the mean

### 4. Compute net energy

Net energy = total energy - (P_idle * duration)

This isolates the energy attributable to the policy from the idle baseline.

### 5. Compare with simulation

| Policy | Simulated J/STR (J) | Real J/STR (J) | Ratio |
|---|---|---|---|
| scripted | 0.383 | ? | ? |
| mlp_pytorch | 0.370 | ? | ? |

If the ratio is close to 1, the simulation is accurate. If not, investigate:
- Is the power profile (TDP) accurate?
- Is the duration measured correctly?
- Is there overhead (Python, PyBullet) not captured in simulation?

## Data to record

For each run, save a CSV with:
- timestamp
- policy (scripted / mlp)
- profile (laptop / jetson)
- duration_s
- energy_j (total)
- energy_net_j (after subtracting idle)
- j_per_success
- notes (e.g., "room temperature 22C", "battery 80%")

## Caveats

- **Manual reading is error-prone.** If the meter supports serial/USB logging,
  automate it (modify measure_real.py to read from the serial port).
- **Idle power varies** with background processes. Close everything you can.
- **Thermal throttling** may reduce power after long runs. Keep episodes short.
- **USB-C negotiation** may affect power delivery. Use the same charger and cable
  for all runs.

## What success looks like

A successful measurement campaign produces:
- A table comparing simulated vs real J/STR for 2+ policies
- A discussion of the sim-to-real gap (if any)
- An updated report (v1.1) with the new data

