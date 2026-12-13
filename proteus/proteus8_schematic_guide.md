# Proteus 8 Professional Schematic & Co-Simulation Guide — `avionics-bite-hil`

## 1. Software & Firmware Artifacts
- **Simulator:** Proteus 8 Professional (`C:\Program Files (x86)\Labcenter Electronics\Proteus 8 Professional\BIN\PDS.EXE`)
- **Compiled Firmware `.hex` Files:**
  - Hardware Sanity Check: `build/hw_sanity_check.ino.hex`
  - Main HIL / FDIR Node: `build/bite_hil_node.ino.hex`
- **Target MCU Clock:** `16 MHz` (`ATMEGA328P` / `ARDUINO UNO R3`)

---

## 2. Component List (Proteus Pick Devices)
| RefDes | Proteus Part Name | Function | Notes |
|---|---|---|---|
| `U1` | `ATMEGA328P` or `ARDUINO UNO` | Main MCU (16 MHz) | Load `.hex` in Program File property; set `CKDIV8=Unprogrammed`, `Clock=16MHz` |
| `U2` | `DHT11` | Compartment Temperature/Humidity | Add `4.7 kΩ` pull-up resistor `R1` to `+5V` on DATA line |
| `U3` | `PCF8574` | I2C I/O Expander (`0x27` / `0x3F`) | Tie `A0=A1=A2=5V` (`0x27` for PCF8574) or `0x3F` for PCF8574A; add `4.7 kΩ` I2C pull-ups (`R2, R3`) on SDA/SCL |
| `LCD1` | `LM016L` | 16x2 Alphanumeric Display | Driven in 4-bit mode via `U3` (`P0=RS, P1=RW, P2=EN, P3=BL, P4..P7=D4..D7`) |
| `M1` | `MOTOR-PWMSERVO` | SG90 Ventilation Flap Actuator | Min `-90°` / Max `+90°` or `0..180°`, powered from separate `+5V` rail (virtual current probe optional) |
| `RV1` | `POT-HG` | MQ-135 Gas Sensor Analog Output (`AO`) | `10 kΩ` potentiometer between `+5V` and `GND`, wiper to `A0` (`PC0`); physical rig requires 180 s preheat and computes $R_L$-canceled $r_g = (V_{cc}/V_{out}-1)/(V_{cc}/V_0-1)$ |
| `SW_MQ` | `LOGICSTATE` | MQ-135 Digital Alarm (`DO`) | Active-LOW comparator emulation (`1`=normal, `0`=gas alarm) |
| `SW_PIR` | `LOGICSTATE` | HC-SR501 PIR Maintenance Interlock | `0`=clear, `1`=personnel motion detected (triggers `INT1` on `D3`) |
| `U4` | `SRF04` / `HC-SR04` (or `PULSE` test jig) | Flap Position Ultrasonic Feedback | If Proteus library lacks `HC-SR04`, use an analog-controlled pulse delay or voltage-controlled monostable feeding `D8` (`ECHO`) triggered by `D7` (`TRIG`) |
| `P1` | `COMPIM` | Physical/Virtual COM Port Bridge | Set `115200 baud`, `8N1`, connect `TXD/RXD` to `U1` (`PD0/PD1`) for live `hil_runner.py` co-simulation via com0com |
| `VT1` | `VIRTUAL TERMINAL` | UART Monitor (Debug) | Set `115200 baud`, `8N1`, tap `PD1 (TX)` and `PD0 (RX)` |

---

## 3. Complete Netlist / Pin Mapping Table
| Arduino Uno Pin | ATmega328P Port | Signal Name | Connected Device Pin | Electrical / Pull-up Notes |
|---|---|---|---|---|
| `D0 (RX)` | `PD0` | `UART_RX` | `COMPIM.TXD` / `VT1.TXD` | 115200 baud |
| `D1 (TX)` | `PD1` | `UART_TX` | `COMPIM.RXD` / `VT1.RXD` | 115200 baud |
| `D2` | `PD2` | `DHT11_DATA` | `U2.DATA` | `4.7 kΩ` pull-up to `+5V` |
| `D3 (INT1)` | `PD3` | `PIR_INTERLOCK` | `SW_PIR` (or `HC-SR501.OUT`) | External interrupt `RISING`; `10 kΩ` pull-down optional |
| `D4` | `PD4` | `MQ_DO` | `SW_MQ` | Active-LOW gas threshold |
| `D7` | `PD7` | `US_TRIG` | `U4.TRIG` | 10 µs trigger pulse |
| `D8` | `PB0` | `US_ECHO` | `U4.ECHO` | Echo pulse width $t = 2d / 0.0343\text{ }\mu\text{s}$ |
| `D9 (OC1A)` | `PB1` | `SERVO_PWM` | `M1.PWM` | 50 Hz servo control (`1000–2000 µs`) |
| `A0` | `PC0` | `MQ_AO` | `RV1.WIPER` | 0–5 V analog (`0–1023` ADC) |
| `A4` | `PC4` | `I2C_SDA` | `U3.SDA` | `4.7 kΩ` pull-up to `+5V` |
| `A5` | `PC5` | `I2C_SCL` | `U3.SCL` | `4.7 kΩ` pull-up to `+5V` |

### PCF8574 (`U3`) to 1602A LCD (`LCD1`) Wiring
| PCF8574 Pin | `LCD1` Pin | Function |
|---|---|---|
| `P0` | `RS` (Pin 4) | Register Select |
| `P1` | `RW` (Pin 5) | Read/Write (`0` during writes) |
| `P2` | `E` (Pin 6) | Enable Strobe |
| `P3` | `BL_EN` | Backlight transistor control (optional) |
| `P4..P7` | `D4..D7` (Pins 11–14) | 4-bit Data Bus |

---

## 4. Loading `.hex` and Running Co-Simulation
1. Double-click `U1` (`ATMEGA328P` / `ARDUINO UNO R3`).
2. Under **Program File**, browse to:
   `avionics-bite-hil\04_proteus_fw\build\bite_hil_node.ino.hex`
3. Set **Clock Frequency** = `16MHz`.
4. Ensure `SW_PIR = 0`, `SW_MQ = 1`, `RV1` = `25%` (~`1.25 V`, ADC ~`256`), and `U4` echo delay corresponds to `~7.04 cm` (`410 µs`) at startup `30°`.
5. Click **Play** in Proteus. Verify the Virtual Terminal outputs:
   `t_ms,temp_c,hum_pct,mq_adc,rs_r0,dist_cm,d_exp_cm,pir,servo_cmd,servo_en,fault_mask,loop_us`
   followed by `10 Hz` telemetry lines (`100 ms` cadence) and `LCD1` displays `T:... R:...` / `D:... F:0x00`.
6. To test **USB-safe `FAULT_SERVO_JAM` (`0x08`)**: toggle `U4` echo delay away from `d_exp_cm` by `> 1.20 cm` (`> 70 µs` mismatch) or send `CMD:INJ=SERVO_JAM` via Virtual Terminal/COMPIM; verify `servo_en` drops from `1` to `0` (`M1` stops receiving 50 Hz PWM pulses) within `<= 250 ms` (`<= 3` cycles) and `fault_mask` bits include `0x08`.
7. To test **`MAINT_INTERLOCK` (`0x10`)**: toggle `SW_PIR` to `1`; verify immediate `servo_en = 0`, then return `SW_PIR = 0` and send `CMD:REARM` to restore operation.
