/*
 * Embedded HIL / FDIR Firmware for avionics-bite-hil
 * Target: Arduino Uno (ATmega328P, 16 MHz, 2 KB SRAM, USB 5V / 500 mA)
 *
 * Pinout:
 *   DHT11 Data   -> D2
 *   HC-SR501 PIR -> D3 (INT1)
 *   MQ Gas DO    -> D4
 *   HC-SR04 TRIG -> D7
 *   HC-SR04 ECHO -> D8
 *   SG90 Servo   -> D9 (PWM)
 *   MQ Gas AO    -> A0
 *   1602A LCD    -> I2C (SDA=A4, SCL=A5)
 *
 * Constraints enforced:
 *   - Zero dynamic String allocations (fixed char buffers only)
 *   - Main FDIR/control rate: 10 Hz (100 ms), DHT11 rate: 0.5 Hz (2000 ms)
 *   - Execution profiling via micros() reported as loop_us
 *   - MQ-135 sensor (180 s preheat recommended prior to baseline CMD:CAL_R0):
 *     processed strictly as raw ADC (0-1023), V_out, and R_L-independent
 *     resistance ratio r_g = R_s/R_0 = (Vcc/Vout - 1)/(Vcc/V0 - 1) (no ppm)
 *   - Symmetric N_clr = 3 healthy-band auto-clear for bits 0..2; bit 3 latched until CMD:REARM
 *   - USB-safe actuator fail-safe: servo.detach() within <= 250 ms of persistent jam
 */

#include <Wire.h>
#include <Servo.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <avr/power.h>

/* --- Hardware Pin Definitions --- */
static const uint8_t PIN_DHT11 = 2;
static const uint8_t PIN_PIR   = 3;
static const uint8_t PIN_MQ_DO = 4;
static const uint8_t PIN_TRIG  = 7;
static const uint8_t PIN_ECHO  = 8;
static const uint8_t PIN_SERVO = 9;
static const uint8_t PIN_MQ_AO = A0;

/* --- FDIR Bitmask Flags --- */
static const uint8_t FAULT_TEMP_BIAS = 0x01;
static const uint8_t FAULT_TEMP_STUCK = 0x02;
static const uint8_t FAULT_GAS_DRIFT  = 0x04;
static const uint8_t FAULT_SERVO_JAM  = 0x08;
static const uint8_t MAINT_INTERLOCK  = 0x10;

/* --- Software Fault Injection Modes --- */
enum InjMode {
  INJ_NONE = 0,
  INJ_TEMP_BIAS = 1,
  INJ_TEMP_STUCK = 2,
  INJ_GAS_DRIFT = 3,
  INJ_SERVO_JAM = 4
};

/* --- Fixed Buffers (Zero Dynamic String) --- */
static char rx_buf[48];
static uint8_t rx_len = 0;

/* --- Physical & FDIR Parameters --- */
static const uint32_t CONTROL_PERIOD_MS = 100UL;   // 10 Hz
static const uint32_t DHT_PERIOD_MS     = 2000UL;  // 0.5 Hz
static const uint32_t LCD_PERIOD_MS     = 2000UL;  // 0.5 Hz (matches hw_sanity_check)

static const float TEMP_BIAS_THRESH_C   = 5.0f;
static const uint8_t TEMP_BIAS_PERSIST  = 3;
static const uint8_t TEMP_STUCK_PERSIST = 6;       // 6 * 2 s = 12 s
static const float GAS_RSR0_THRESH      = 0.65f;
static const uint8_t GAS_PERSIST        = 3;
static const uint8_t FDIR_CLEAR_PERSIST = 3;       // N_clr = 3 normal samples to auto-clear bits 0..2
static const float JAM_ERR_THRESH_CM    = 1.20f;   // 12 mm residual threshold
static const uint8_t JAM_PERSIST        = 3;       // 3 samples @ 100 ms = 200 ms <= 250 ms
static const uint32_t SERVO_SETTLE_MS   = 200UL;
static const uint32_t JAM_MAX_USB_MS    = 240UL;   // Hard ceiling under 250 ms rule

/* --- Runtime State --- */
static Servo flap_servo;
static uint8_t lcd_addr = 0x00;

static volatile uint8_t pir_isr_latched = 0;

static uint8_t inj_mode = INJ_NONE;
static uint8_t servo_cmd_deg = 45;
static uint8_t servo_curr_deg = 45;
static uint8_t servo_en = 0;
static uint8_t fault_mask = 0;
static uint8_t jam_latched = 0;
static uint8_t interlock_latched = 0;
static uint32_t last_servo_step_ms = 0;
static uint8_t servo_settled_ok_cnt = 0;

static float temp_c = 25.0f;
static float hum_pct = 45.0f;
static float temp_init_c = 25.0f;
static float temp_ema_c = 25.0f;
static float temp_slope_c = 0.0f;
static uint8_t temp_ema_init = 0;
static float prev_dht_temp = -999.0f;
static float prev_dht_hum = -999.0f;
static float stuck_latched_temp = 25.0f;
static float stuck_latched_hum = 45.0f;
static uint8_t stuck_latched_valid = 0;

static uint8_t dht_err_cnt = 0;
static uint8_t temp_bias_cnt = 0;
static uint8_t temp_bias_clr_cnt = 0;
static uint8_t temp_stuck_cnt = 0;
static uint8_t temp_stuck_clr_cnt = 0;
static uint8_t gas_drift_cnt = 0;
static uint8_t gas_drift_clr_cnt = 0;
static uint8_t jam_cnt = 0;
static uint8_t us_timeout_cnt = 0;
static uint32_t jam_first_err_ms = 0;
static uint32_t last_angle_cmd_ms = 0;

static float mq_v0_ratio = 3.0f;  // (Vcc / V0 - 1), algebraic R_L cancellation
static float last_rs_r0 = 1.0f;
static int last_mq_adc = 256;
static float last_dist_cm = 7.04f;
static uint32_t last_loop_us = 0;

/* --- PIR Interrupt Handler (D3 / INT1) --- */
void isr_pir_change(void) {
  pir_isr_latched = 1;
}

/* --- Parametric CAD Kinematic Model: d(theta) = 6.50 - 2.00 * tan(theta - 45 deg) [cm] --- */
static float expected_dist_cm(uint8_t angle_deg) {
  float diff_rad = ((float)angle_deg - 45.0f) * 0.0174532925f;
  return 6.50f - 2.00f * tanf(diff_rad);
}

/* --- Inline PCF8574 I2C 1602A LCD Driver --- */
static void pcf8574_write(uint8_t data) {
  if (lcd_addr == 0x00) return;
  Wire.beginTransmission(lcd_addr);
  Wire.write(data | 0x08);
  Wire.endTransmission();
}

static void lcd_pulse_en(uint8_t data) {
  pcf8574_write(data | 0x04);
  delayMicroseconds(1);
  pcf8574_write(data & ~0x04);
  delayMicroseconds(50);
}

static void lcd_write4(uint8_t nibble_hi, uint8_t mode) {
  uint8_t val = (nibble_hi & 0xF0) | mode;
  pcf8574_write(val);
  lcd_pulse_en(val);
}

static void lcd_cmd(uint8_t cmd) {
  lcd_write4(cmd & 0xF0, 0x00);
  lcd_write4((cmd << 4) & 0xF0, 0x00);
}

static void lcd_data(uint8_t ch) {
  lcd_write4(ch & 0xF0, 0x01);
  lcd_write4((ch << 4) & 0xF0, 0x01);
}

static void lcd_init_4bit(void) {
  if (lcd_addr == 0x00) return;
  delay(40);
  lcd_write4(0x30, 0x00); delay(5);
  lcd_write4(0x30, 0x00); delayMicroseconds(150);
  lcd_write4(0x30, 0x00);
  lcd_write4(0x20, 0x00);
  lcd_cmd(0x28);
  lcd_cmd(0x0C);
  lcd_cmd(0x06);
  lcd_cmd(0x01);
  delay(2);
}

static void lcd_print_row(uint8_t row, const char *text) {
  if (lcd_addr == 0x00) return;
  lcd_cmd(row == 0 ? 0x80 : 0xC0);
  for (uint8_t i = 0; i < 16; i++) {
    char c = text[i];
    if (c == '\0') {
      while (i < 16) {
        lcd_data(' ');
        i++;
      }
      break;
    }
    lcd_data((uint8_t)c);
  }
}

static uint8_t append_uint_buf(char *dst, uint8_t pos, uint8_t cap, uint32_t val, uint8_t min_digits) {
  char tmp[10];
  uint8_t n = 0;
  do {
    tmp[n++] = (char)('0' + (val % 10UL));
    val /= 10UL;
  } while (val > 0UL && n < sizeof(tmp));
  while (n < min_digits && n < sizeof(tmp)) {
    tmp[n++] = '0';
  }
  while (n > 0 && pos < cap) {
    dst[pos++] = tmp[--n];
  }
  return pos;
}

static void lcd_update_status_row(float dist_cm, float t_c) {
  char row[17];
  uint8_t p = 0;
  row[p++] = 'D';
  row[p++] = ':';
  if (dist_cm < 0.0f || dist_cm > 999.99f) {
    const char *na = "---.--";
    while (*na && p < 16) row[p++] = *na++;
  } else {
    uint32_t d100 = (uint32_t)lroundf(dist_cm * 100.0f);
    p = append_uint_buf(row, p, 16, d100 / 100UL, 1);
    if (p < 16) row[p++] = '.';
    p = append_uint_buf(row, p, 16, d100 % 100UL, 2);
  }
  if (p < 16) row[p++] = ' ';
  if (p < 16) row[p++] = 'T';
  if (p < 16) row[p++] = ':';
  long t10 = lroundf(t_c * 10.0f);
  if (t10 < 0) {
    if (p < 16) row[p++] = '-';
    t10 = -t10;
  }
  uint32_t ut10 = (uint32_t)t10;
  p = append_uint_buf(row, p, 16, ut10 / 10UL, 1);
  if (p < 16) row[p++] = '.';
  p = append_uint_buf(row, p, 16, ut10 % 10UL, 1);
  row[p] = '\0';
  lcd_print_row(1, row);
}

static void detect_i2c_lcd(void) {
  const uint8_t candidates[2] = {0x27, 0x3F};
  for (uint8_t i = 0; i < 2; i++) {
    Wire.beginTransmission(candidates[i]);
    if (Wire.endTransmission() == 0) {
      lcd_addr = candidates[i];
      lcd_init_4bit();
      return;
    }
  }
  lcd_addr = 0x00;
}

/* --- Inline interrupt-safe DHT11 reader (cycle-ratio comparison) --- */
static uint16_t dht_expect_pulse(uint8_t level) {
  uint16_t count = 0;
  while (digitalRead(PIN_DHT11) == level) {
    if (++count >= 2500) {
      return 0;
    }
  }
  return count;
}

static bool read_dht11(float *out_temp_c, float *out_hum_pct) {
  uint8_t data[5] = {0, 0, 0, 0, 0};
  uint16_t cycles[80];

  pinMode(PIN_DHT11, INPUT_PULLUP);
  delay(1);
  pinMode(PIN_DHT11, OUTPUT);
  digitalWrite(PIN_DHT11, LOW);
  delay(20);

  noInterrupts();
  digitalWrite(PIN_DHT11, HIGH);
  delayMicroseconds(40);
  pinMode(PIN_DHT11, INPUT_PULLUP);
  delayMicroseconds(10);

  if (dht_expect_pulse(LOW) == 0 || dht_expect_pulse(HIGH) == 0) {
    interrupts();
    return false;
  }
  for (int i = 0; i < 80; i += 2) {
    cycles[i]     = dht_expect_pulse(LOW);
    cycles[i + 1] = dht_expect_pulse(HIGH);
  }
  interrupts();

  for (int i = 0; i < 40; i++) {
    uint16_t low_c = cycles[2 * i];
    uint16_t hi_c  = cycles[2 * i + 1];
    if (low_c == 0 || hi_c == 0) {
      return false;
    }
    data[i / 8] <<= 1;
    if (hi_c > low_c) {
      data[i / 8] |= 1;
    }
  }

  if ((uint8_t)(data[0] + data[1] + data[2] + data[3]) != data[4]) {
    return false;
  }
  *out_hum_pct = (float)data[0] + 0.1f * (float)data[1];
  *out_temp_c  = (float)data[2] + 0.1f * (float)data[3];
  return true;
}

/* --- HC-SR04 Ultrasonic Reader (15 ms timeout + clone ECHO unlatch recovery) --- */
static void hcsr04_unlatch_echo(void) {
  pinMode(PIN_ECHO, OUTPUT);
  digitalWrite(PIN_ECHO, LOW);
  delayMicroseconds(100);
  pinMode(PIN_ECHO, INPUT);
  delayMicroseconds(50);
}

static unsigned long hcsr04_trigger_pulse_us(void) {
  if (digitalRead(PIN_ECHO) == HIGH) {
    hcsr04_unlatch_echo();
  }
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  return pulseIn(PIN_ECHO, HIGH, 15000UL);
}

static float read_hcsr04_cm(void) {
  unsigned long dur = hcsr04_trigger_pulse_us();
  if (dur == 0UL) {
    hcsr04_unlatch_echo();
    dur = hcsr04_trigger_pulse_us();
  }
  if (dur == 0UL) {
    return -1.0f;
  }
  return (float)dur * 0.0343f * 0.5f;
}

/* --- MQ-135 Resistance Ratio (ADC -> V_out -> r_g = (Vcc/Vout - 1)/(Vcc/V0 - 1), NO ppm) --- */
static float compute_mq_div_ratio(int adc_val) {
  if (adc_val <= 1) adc_val = 1;
  if (adc_val >= 1022) adc_val = 1022;
  float v_out = ((float)adc_val / 1023.0f) * 5.0f;
  return (5.0f / v_out) - 1.0f;
}

static void calibrate_mq_r0(void) {
  long sum_adc = 0;
  for (uint8_t i = 0; i < 8; i++) {
    sum_adc += analogRead(PIN_MQ_AO);
    delay(5);
  }
  int avg_adc = (int)(sum_adc / 8L);
  float ratio0 = compute_mq_div_ratio(avg_adc);
  if (ratio0 > 0.05f) {
    mq_v0_ratio = ratio0;
  }
}

/* --- Actuator Safety Control --- */
static void actuator_detach_safe(void) {
  if (servo_en) {
    flap_servo.detach();
    servo_en = 0;
  }
}

static void actuator_set_angle(uint8_t angle_deg) {
  if (angle_deg > 90) angle_deg = 90;
  servo_cmd_deg = angle_deg;
  last_angle_cmd_ms = millis();
  last_servo_step_ms = last_angle_cmd_ms;
  servo_settled_ok_cnt = 0;
  jam_cnt = 0;
  us_timeout_cnt = 0;
  jam_first_err_ms = 0;

  if (!interlock_latched && !jam_latched && digitalRead(PIN_PIR) == LOW) {
    if (!servo_en) {
      // Pre-write current angle before attach() to prevent default 90 deg slam
      flap_servo.write(servo_curr_deg);
      flap_servo.attach(PIN_SERVO);
      servo_en = 1;
    }
  } else {
    actuator_detach_safe();
  }
}

/* --- UART Command Parser (Fixed char Buffer, Zero String) --- */
static void handle_command(const char *cmd) {
  if (strncmp(cmd, "CMD:ANGLE=", 10) == 0) {
    int val = atoi(cmd + 10);
    if (val < 0) val = 0;
    if (val > 90) val = 90;
    actuator_set_angle((uint8_t)val);
  } else if (strncmp(cmd, "CMD:INJ=", 8) == 0) {
    const char *mode = cmd + 8;
    if (strcmp(mode, "NONE") == 0) {
      // Clear injection only; FDIR fault bits 0..2 auto-clear via N_clr = 3 residual checks
      inj_mode = INJ_NONE;
      stuck_latched_valid = 0;
    } else if (strcmp(mode, "TEMP_BIAS") == 0) {
      inj_mode = INJ_TEMP_BIAS;
    } else if (strcmp(mode, "TEMP_STUCK") == 0) {
      inj_mode = INJ_TEMP_STUCK;
      stuck_latched_temp = temp_c;
      stuck_latched_hum = hum_pct;
      stuck_latched_valid = 1;
    } else if (strcmp(mode, "GAS_DRIFT") == 0) {
      inj_mode = INJ_GAS_DRIFT;
    } else if (strcmp(mode, "SERVO_JAM") == 0) {
      inj_mode = INJ_SERVO_JAM;
      // Shift commanded setpoint to full-stroke extreme (90 or 0 deg) while holding
      // physical servo PWM frozen so residual |dist_cm - d_exp_cm| > 1.20 cm.
      uint8_t new_cmd = (servo_cmd_deg <= 45) ? 90 : 0;
      servo_cmd_deg = new_cmd;
      last_angle_cmd_ms = millis() - SERVO_SETTLE_MS;
      jam_cnt = 0;
      us_timeout_cnt = 0;
      jam_first_err_ms = 0;
    }
  } else if (strcmp(cmd, "CMD:REARM") == 0) {
    if (digitalRead(PIN_PIR) == LOW) {
      pir_isr_latched = 0;
      interlock_latched = 0;
      jam_latched = 0;
      jam_cnt = 0;
      us_timeout_cnt = 0;
      jam_first_err_ms = 0;
      fault_mask &= (uint8_t)(~(FAULT_SERVO_JAM | MAINT_INTERLOCK));
      if (inj_mode == INJ_SERVO_JAM) {
        inj_mode = INJ_NONE;
      }
      actuator_set_angle(servo_cmd_deg);
    }
  } else if (strcmp(cmd, "CMD:CAL_R0") == 0) {
    calibrate_mq_r0();
  }
}

static void poll_serial_commands(void) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r' || c == '\n') {
      if (rx_len > 0) {
        rx_buf[rx_len] = '\0';
        handle_command(rx_buf);
        rx_len = 0;
      }
    } else if (rx_len < (uint8_t)(sizeof(rx_buf) - 1)) {
      rx_buf[rx_len++] = c;
    } else {
      // Overflow guard: reset buffer cleanly
      rx_len = 0;
    }
  }
}

void setup(void) {
#if F_CPU == 8000000L
  cli();
  clock_prescale_set(clock_div_2);
  sei();
#endif
  Serial.begin(38400);
  while (!Serial) { ; }

  pinMode(PIN_PIR, INPUT);
  pinMode(PIN_MQ_DO, INPUT);
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  digitalWrite(PIN_TRIG, LOW);

  attachInterrupt(digitalPinToInterrupt(PIN_PIR), isr_pir_change, RISING);

  Wire.begin();
  Wire.setWireTimeout(3000, true);
  detect_i2c_lcd();
  if (lcd_addr != 0x00) {
    lcd_print_row(0, "AVIONICS BITE");
    lcd_print_row(1, "HIL 10HZ READY");
  }

  calibrate_mq_r0();
  delay(500);

  float t_init = 25.0f, h_init = 45.0f;
  if (read_dht11(&t_init, &h_init)) {
    temp_c = t_init;
    hum_pct = h_init;
  }
  temp_ema_c = temp_c;
  temp_init_c = temp_c;
  temp_ema_init = 1;
  prev_dht_temp = temp_c;
  prev_dht_hum = hum_pct;

  servo_curr_deg = 45;
  servo_cmd_deg = 45;
  servo_en = 0;  // Boot detached at 45 deg; attach cleanly upon CMD:ANGLE

  Serial.println(F("t_ms,temp_c,hum_pct,mq_adc,rs_r0,dist_cm,d_exp_cm,pir,servo_cmd,servo_en,fault_mask,loop_us"));
  Serial.flush();
}

void loop(void) {
  static uint32_t last_ctrl_ms = 0;
  static uint32_t last_dht_ms  = 0;
  static uint32_t last_us_ms   = 0;

  poll_serial_commands();

  uint32_t now_ms = millis();

  /* --- Non-blocking SG90 soft-step (1 deg / 25 ms) to suppress USB/rail inrush --- */
  if (servo_en && !interlock_latched && !jam_latched && inj_mode != INJ_SERVO_JAM) {
    if (servo_curr_deg != servo_cmd_deg && (uint32_t)(now_ms - last_servo_step_ms) >= 25UL) {
      last_servo_step_ms = now_ms;
      if (servo_curr_deg < servo_cmd_deg) {
        servo_curr_deg++;
      } else if (servo_curr_deg > 0) {
        servo_curr_deg--;
      }
      flap_servo.write(servo_curr_deg);
      last_angle_cmd_ms = now_ms;
    }
  }

  if ((uint32_t)(now_ms - last_ctrl_ms) < CONTROL_PERIOD_MS) {
    return;
  }
  last_ctrl_ms = now_ms;

  uint32_t t_start_us = micros();

  /* --- 1. PIR Maintenance Interlock (Highest Priority) --- */
  uint8_t pir_active = (digitalRead(PIN_PIR) == HIGH || pir_isr_latched) ? 1 : 0;
  if (pir_active) {
    interlock_latched = 1;
    actuator_detach_safe();
    fault_mask |= MAINT_INTERLOCK;
  } else {
    pir_isr_latched = 0;
  }

  /* --- 2. DHT11 0.5 Hz Sampling & Thermal FDIR (timeout-protected) --- */
  uint8_t lcd_due = 0;
  if ((uint32_t)(now_ms - last_dht_ms) >= DHT_PERIOD_MS) {
    last_dht_ms = now_ms;
    lcd_due = 1;
    float raw_t = temp_c, raw_h = hum_pct;
    bool dht_ok = read_dht11(&raw_t, &raw_h);

    if (dht_ok) {
      dht_err_cnt = 0;
      if (inj_mode == INJ_TEMP_STUCK && stuck_latched_valid) {
        temp_c = stuck_latched_temp;
        hum_pct = stuck_latched_hum;
      } else {
        temp_c = raw_t + ((inj_mode == INJ_TEMP_BIAS) ? 8.5f : 0.0f);
        hum_pct = raw_h;
      }

      if (!temp_ema_init) {
        temp_ema_c = temp_c;
        temp_slope_c = 0.0f;
        temp_ema_init = 1;
      }

      // Rule 1: FAULT_TEMP_BIAS (evaluated ONLY on valid DHT11 reads)
      float t_resid = fabsf(temp_c - temp_ema_c);
      if (t_resid > TEMP_BIAS_THRESH_C || temp_c > 60.0f || temp_c < -5.0f) {
        if (temp_bias_cnt < 255) temp_bias_cnt++;
        temp_bias_clr_cnt = 0;
        temp_ema_c += temp_slope_c;
        temp_slope_c *= 0.90f;
      } else {
        temp_bias_cnt = 0;
        if (temp_bias_clr_cnt < 255) temp_bias_clr_cnt++;
        if (temp_bias_clr_cnt >= FDIR_CLEAR_PERSIST) {
          fault_mask &= (uint8_t)(~FAULT_TEMP_BIAS);
        }
        if (inj_mode != INJ_TEMP_STUCK) {
          float prev_ema = temp_ema_c;
          temp_ema_c = 0.70f * temp_ema_c + 0.30f * temp_c;
          float delta_ema = temp_ema_c - prev_ema;
          if (delta_ema > 0.30f) delta_ema = 0.30f;
          if (delta_ema < -0.30f) delta_ema = -0.30f;
          temp_slope_c = 0.80f * temp_slope_c + 0.20f * delta_ema;
        }
      }
      if (temp_bias_cnt >= TEMP_BIAS_PERSIST) {
        fault_mask |= FAULT_TEMP_BIAS;
      }

      // Rule 2: FAULT_TEMP_STUCK (active only under thermal gradient |T - T_init| > 1.5 C without bias, INJ_TEMP_STUCK, or dht_err_cnt >= 3)
      bool thermal_grad_active = (fabsf(temp_c - temp_init_c) > 1.5f) && (t_resid <= TEMP_BIAS_THRESH_C);
      if (fabsf(temp_c - prev_dht_temp) < 0.01f && fabsf(hum_pct - prev_dht_hum) < 0.01f &&
          (thermal_grad_active || inj_mode == INJ_TEMP_STUCK)) {
        if (temp_stuck_cnt < 255) temp_stuck_cnt++;
      } else {
        temp_stuck_cnt = 0;
      }
      if (temp_stuck_cnt >= TEMP_STUCK_PERSIST) {
        temp_stuck_clr_cnt = 0;
        fault_mask |= FAULT_TEMP_STUCK;
      } else {
        if (temp_stuck_clr_cnt < 255) temp_stuck_clr_cnt++;
        if (temp_stuck_clr_cnt >= FDIR_CLEAR_PERSIST) {
          fault_mask &= (uint8_t)(~FAULT_TEMP_STUCK);
        }
      }
      prev_dht_temp = temp_c;
      prev_dht_hum = hum_pct;
    } else {
      // Timeout/checksum guard: keep last valid temp_c/hum_pct, skip BIAS/EMA update
      if (dht_err_cnt < 255) dht_err_cnt++;
      if (dht_err_cnt >= 3) {
        temp_stuck_clr_cnt = 0;
        fault_mask |= FAULT_TEMP_STUCK;
      }
    }
  }

  /* --- 3. MQ-135 Gas Sampling & Drift FDIR (R_L-canceled r_g, N_clr = 3, NO ppm) --- */
  int mq_adc = analogRead(PIN_MQ_AO);
  if (inj_mode == INJ_GAS_DRIFT) {
    mq_adc = (mq_adc + 350 > 1000) ? 1000 : (mq_adc + 350);
  }
  last_mq_adc = mq_adc;
  last_rs_r0 = compute_mq_div_ratio(mq_adc) / mq_v0_ratio;
  (void)digitalRead(PIN_MQ_DO);  // Uncalibrated onboard pot MQ_DO excluded from FDIR

  if (last_rs_r0 < GAS_RSR0_THRESH) {
    if (gas_drift_cnt < 255) gas_drift_cnt++;
    gas_drift_clr_cnt = 0;
  } else {
    gas_drift_cnt = 0;
    if (gas_drift_clr_cnt < 255) gas_drift_clr_cnt++;
    if (gas_drift_clr_cnt >= FDIR_CLEAR_PERSIST) {
      fault_mask &= (uint8_t)(~FAULT_GAS_DRIFT);
    }
  }
  if (gas_drift_cnt >= GAS_PERSIST) {
    fault_mask |= FAULT_GAS_DRIFT;
  }

  /* --- 4. HC-SR04 Flap Feedback & USB-Safe Jam FDIR (<= 250 ms) --- */
  // Adaptive ultrasonic cadence: 10 Hz (100 ms) while servo active/jammed, 2 Hz (500 ms) when detached
  float d_meas = last_dist_cm;
  if (servo_en || inj_mode == INJ_SERVO_JAM || (uint32_t)(now_ms - last_us_ms) >= 500UL) {
    last_us_ms = now_ms;
    d_meas = read_hcsr04_cm();
    if (d_meas > 0.0f) {
      last_dist_cm = d_meas;
    }
  }
  float d_exp = expected_dist_cm(servo_cmd_deg);

  if ((servo_en || inj_mode == INJ_SERVO_JAM) && !interlock_latched && !jam_latched) {
    if ((servo_curr_deg == servo_cmd_deg || inj_mode == INJ_SERVO_JAM) &&
        (uint32_t)(now_ms - last_angle_cmd_ms) >= SERVO_SETTLE_MS) {
      if (d_meas < 0.0f) {
        // Transient ultrasonic timeout: ignore until >= 10 consecutive timeouts (1.0 s)
        servo_settled_ok_cnt = 0;
        if (us_timeout_cnt < 255) us_timeout_cnt++;
        if (us_timeout_cnt >= 10) {
          actuator_detach_safe();
          jam_latched = 1;
          fault_mask |= FAULT_SERVO_JAM;
        }
      } else {
        us_timeout_cnt = 0;
        float jam_err = fabsf(d_meas - d_exp);
        if (jam_err > JAM_ERR_THRESH_CM) {
          servo_settled_ok_cnt = 0;
          if (jam_cnt == 0) {
            jam_first_err_ms = now_ms;
          }
          if (jam_cnt < 255) jam_cnt++;
          if (jam_cnt >= JAM_PERSIST || (uint32_t)(now_ms - jam_first_err_ms) >= JAM_MAX_USB_MS) {
            actuator_detach_safe();
            jam_latched = 1;
            fault_mask |= FAULT_SERVO_JAM;
          }
        } else {
          jam_cnt = 0;
          jam_first_err_ms = 0;
          // Detach once flap settles at target to save USB 5V holding current
          if (inj_mode != INJ_SERVO_JAM && ++servo_settled_ok_cnt >= 3) {
            actuator_detach_safe();
          }
        }
      }
    }
  }

  /* --- 5. Measure WCET / Execution Time before Telemetry --- */
  uint32_t exec_us = (uint32_t)(micros() - t_start_us);
  last_loop_us = exec_us;

  /* --- 6. Emit CSV Telemetry at 38400 baud (direct streaming, zero snprintf/dtostrf) --- */
  Serial.print((unsigned long)now_ms);
  Serial.print(',');
  Serial.print(temp_c, 1);
  Serial.print(',');
  Serial.print(hum_pct, 1);
  Serial.print(',');
  Serial.print(last_mq_adc);
  Serial.print(',');
  Serial.print(last_rs_r0, 3);
  Serial.print(',');
  Serial.print(last_dist_cm, 2);
  Serial.print(',');
  Serial.print(d_exp, 2);
  Serial.print(',');
  Serial.print((unsigned)pir_active);
  Serial.print(',');
  Serial.print((unsigned)servo_cmd_deg);
  Serial.print(',');
  Serial.print((unsigned)servo_en);
  Serial.print(',');
  Serial.print((unsigned)fault_mask);
  Serial.print(',');
  Serial.println((unsigned long)last_loop_us);

  if (lcd_due && lcd_addr != 0x00) {
    lcd_update_status_row(last_dist_cm, temp_c);
  }
}
