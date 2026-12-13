/*
 * Hardware Bench Sanity Check Sketch for avionics-bite-hil
 * Target: Arduino Uno (ATmega328P, 16 MHz, USB 5V / 500 mA)
 *
 * Pinout:
 *   DHT11 Data   -> D2
 *   HC-SR501 PIR -> D3 (INT1)
 *   MQ-135 DO    -> D4
 *   HC-SR04 TRIG -> D7
 *   HC-SR04 ECHO -> D8
 *   SG90 Servo   -> D9 (PWM)
 *   MQ-135 AO    -> A0 (recommended 180 s preheat before R_0 baseline)
 *   1602A LCD    -> I2C (SDA=A4, SCL=A5)
 *
 * Rules: Zero dynamic String allocations; USB-safe SG90 step test (45->60->45 deg)
 * followed by servo.detach().
 */

#include <Wire.h>
#include <Servo.h>
#include <math.h>
#include <stdio.h>
#include <avr/power.h>

static const uint8_t PIN_DHT11   = 2;
static const uint8_t PIN_PIR     = 3;
static const uint8_t PIN_MQ_DO   = 4;
static const uint8_t PIN_TRIG    = 7;
static const uint8_t PIN_ECHO    = 8;
static const uint8_t PIN_SERVO   = 9;
static const uint8_t PIN_MQ_AO   = A0;

static Servo test_servo;
static volatile uint16_t pir_edge_count = 0;
static uint8_t lcd_addr = 0x00;

void isr_pir_rising(void) {
  pir_edge_count++;
}

/* --- Minimal PCF8574 I2C 1602A LCD driver (no external library required) --- */
static void pcf8574_write(uint8_t data) {
  if (lcd_addr == 0x00) return;
  Wire.beginTransmission(lcd_addr);
  Wire.write(data | 0x08);  // Backlight ON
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
  delay(50);
  lcd_write4(0x30, 0x00); delay(5);
  lcd_write4(0x30, 0x00); delayMicroseconds(150);
  lcd_write4(0x30, 0x00);
  lcd_write4(0x20, 0x00);
  lcd_cmd(0x28);  // 4-bit, 2 lines
  lcd_cmd(0x0C);  // Display ON, cursor OFF
  lcd_cmd(0x06);  // Increment
  lcd_cmd(0x01);  // Clear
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

  uint8_t checksum = (uint8_t)(data[0] + data[1] + data[2] + data[3]);
  if (checksum != data[4]) {
    return false;
  }
  *out_hum_pct = (float)data[0] + 0.1f * (float)data[1];
  *out_temp_c  = (float)data[2] + 0.1f * (float)data[3];
  return true;
}

static float read_hcsr04_cm(void) {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);

  unsigned long dur = pulseIn(PIN_ECHO, HIGH, 25000UL);
  if (dur == 0UL) {
    return -1.0f;
  }
  return (float)dur * 0.0343f * 0.5f;
}

static void scan_i2c_bus(void) {
  Serial.println(F("I2C_SCAN_START"));
  uint8_t found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission();
    if (err == 0) {
      char buf[32];
      snprintf(buf, sizeof(buf), "I2C_FOUND=0x%02X", addr);
      Serial.println(buf);
      if (addr == 0x27 || addr == 0x3F || lcd_addr == 0x00) {
        lcd_addr = addr;
      }
      found++;
    }
  }
  if (found == 0) {
    Serial.println(F("I2C_NONE_FOUND"));
  }
}

static void soft_step_servo(uint8_t from_deg, uint8_t to_deg) {
  int16_t cur = (int16_t)from_deg;
  int16_t tgt = (int16_t)to_deg;
  while (cur != tgt) {
    if (cur < tgt) {
      cur = (cur + 2 > tgt) ? tgt : (cur + 2);
    } else {
      cur = (cur - 2 < tgt) ? tgt : (cur - 2);
    }
    test_servo.write((uint8_t)cur);
    delay(20);
  }
}

static void run_safe_servo_step_test(void) {
  Serial.println(F("SERVO_STEP_TEST_START: 45->60->45 (2 deg/20 ms soft-step, then detach)"));
  delay(400);
  // Pre-write initial position BEFORE attach() to prevent default 90 deg jump
  test_servo.write(45);
  test_servo.attach(PIN_SERVO);
  delay(120);
  soft_step_servo(45, 60);
  delay(100);
  soft_step_servo(60, 45);
  delay(60);
  test_servo.detach();
  Serial.println(F("SERVO_STEP_TEST_DONE (detached)"));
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

  attachInterrupt(digitalPinToInterrupt(PIN_PIR), isr_pir_rising, RISING);

  Wire.begin();
  Wire.setWireTimeout(3000, true);

  Serial.println(F("=== avionics-bite-hil HW SANITY CHECK (MQ-135 / DHT11 / HC-SR04 / PIR / SG90 / LCD) ==="));
  Serial.flush();
  scan_i2c_bus();
  if (lcd_addr != 0x00) {
    lcd_init_4bit();
    lcd_print_row(0, "AVIONICS BITE");
    lcd_print_row(1, "SANITY CHECK OK");
  }

  run_safe_servo_step_test();
  Serial.println(F("Send 'T' over serial to repeat safe servo step test."));
}

void loop(void) {
  static uint32_t last_ms = 0;
  static float last_temp = -99.0f;
  static float last_hum  = -99.0f;

  if (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == 'T' || c == 't') {
      run_safe_servo_step_test();
    }
  }

  uint32_t now = millis();
  if (now - last_ms >= 2000UL) {
    last_ms = now;

    float t_c = 0.0f, h_pct = 0.0f;
    bool dht_ok = read_dht11(&t_c, &h_pct);
    if (dht_ok) {
      last_temp = t_c;
      last_hum  = h_pct;
    }

    int mq_adc = analogRead(PIN_MQ_AO);
    float v_out = ((float)mq_adc / 1023.0f) * 5.0f;
    int mq_do = digitalRead(PIN_MQ_DO);
    int pir_now = digitalRead(PIN_PIR);
    float dist_cm = read_hcsr04_cm();

    char line[128];
    char s_t[10], s_h[10], s_v[10], s_d[10];
    dtostrf(last_temp, 4, 1, s_t);
    dtostrf(last_hum, 4, 1, s_h);
    dtostrf(v_out, 4, 2, s_v);
    dtostrf(dist_cm, 5, 2, s_d);

    snprintf(
      line, sizeof(line),
      "t_ms=%lu dht_ok=%d T=%sC H=%s%% MQ_ADC=%d Vout=%sV MQ_DO=%d DIST=%scm PIR=%d PIR_CNT=%u LCD=0x%02X",
      (unsigned long)now, dht_ok ? 1 : 0, s_t, s_h, mq_adc, s_v, mq_do, s_d, pir_now, pir_edge_count, lcd_addr
    );
    Serial.println(line);

    if (lcd_addr != 0x00) {
      char r0[17], r1[17];
      snprintf(r0, sizeof(r0), "T:%sC H:%s%%", s_t, s_h);
      snprintf(r1, sizeof(r1), "D:%scm MQ:%4d", s_d, mq_adc);
      lcd_print_row(0, r0);
      lcd_print_row(1, r1);
    }
  }
}
