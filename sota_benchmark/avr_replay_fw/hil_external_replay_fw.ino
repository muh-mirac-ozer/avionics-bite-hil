/*
 * Hardware-in-the-Loop External Dataset Replay Firmware (ATmega328P, 8 MHz, 38400 baud)
 * Executes on-chip PI-UB-FDIR residual, GUM guard band, and symmetric N_set/N_clr=3
 * state machine over real streamed NASA PCoE battery and UAV-FD actuator samples.
 * Zero dynamic heap allocation; XOR hex checksum framing on all RX/TX packets.
 */

#include <avr/power.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static char rx_buf[72];
static uint8_t rx_len = 0;

static uint8_t active_mode = 1; // 1 = NASA thermal, 2 = UAV-FD actuator
static float ema = 40.5f;
static float slope = 0.0f;
static float uav_guard = 0.95f;
static uint8_t cnt_set = 0;
static uint8_t cnt_clr = 0;
static uint8_t fault_state = 0;

static uint8_t compute_xor_cs(const char *s, int len) {
  uint8_t cs = 0;
  for (int i = 0; i < len; ++i) {
    cs ^= (uint8_t)s[i];
  }
  return cs;
}

static void send_framed(const char *payload) {
  int n = (int)strlen(payload);
  uint8_t cs = compute_xor_cs(payload, n);
  Serial.print(payload);
  Serial.print('*');
  if (cs < 16) Serial.print('0');
  Serial.println(cs, HEX);
}

static void reset_nasa(void) {
  active_mode = 1;
  ema = 40.5f;
  slope = 0.0f;
  cnt_set = 0;
  cnt_clr = 0;
  fault_state = 0;
}

static void reset_uavfd(float mu_vy, float sigma_vy) {
  active_mode = 2;
  ema = mu_vy;
  slope = 0.0f;
  uav_guard = 2.0f * sigma_vy + 0.45f;
  cnt_set = 0;
  cnt_clr = 0;
  fault_state = 0;
}

static void process_line(char *line) {
  // Check optional *CS checksum suffix
  char *star = strchr(line, '*');
  if (star != NULL) {
    *star = '\0';
    uint8_t rx_cs = (uint8_t)strtoul(star + 1, NULL, 16);
    uint8_t calc_cs = compute_xor_cs(line, (int)(star - line));
    if (rx_cs != calc_cs) {
      send_framed("ERR,CRC");
      return;
    }
  }

  if (strcmp(line, "PING") == 0) {
    send_framed("PONG,8MHZ,38400");
    return;
  }

  if (strcmp(line, "MODE:NASA") == 0) {
    reset_nasa();
    send_framed("ACK,NASA");
    return;
  }

  if (strncmp(line, "MODE:UAVFD,", 11) == 0) {
    char *p1 = line + 11;
    char *comma = strchr(p1, ',');
    float mu_vy = (float)atof(p1);
    float sig_vy = (comma != NULL) ? (float)atof(comma + 1) : 0.25f;
    reset_uavfd(mu_vy, sig_vy);
    send_framed("ACK,UAVFD");
    return;
  }

  if (line[0] == 'S' && line[1] == ',') {
    char *p_seq = line + 2;
    char *comma = strchr(p_seq, ',');
    if (comma == NULL) {
      send_framed("ERR,FMT");
      return;
    }
    *comma = '\0';
    uint32_t seq = (uint32_t)atol(p_seq);
    float val = (float)atof(comma + 1);

    uint32_t t0 = micros();
    float resid = 0.0f;

    if (active_mode == 1) {
      resid = val - (ema + 2.38f);
      if (resid > 2.2f || val >= 45.0f) {
        cnt_set++;
        cnt_clr = 0;
        ema += slope * 0.25f;
        if (ema > 41.5f) ema = 41.5f;
      } else {
        cnt_set = 0;
        cnt_clr++;
        float prev_e = ema;
        float clamped = (val < 42.5f) ? val : 42.5f;
        ema = 0.85f * ema + 0.15f * clamped;
        float d = ema - prev_e;
        if (d > 0.20f) d = 0.20f;
        if (d < -0.20f) d = -0.20f;
        slope = 0.80f * slope + 0.20f * d;
      }
      if (cnt_set >= 3) fault_state = 1;
      else if (cnt_clr >= 3) fault_state = 0;
    } else {
      resid = val - ema;
      if (resid > uav_guard) {
        cnt_set++;
        cnt_clr = 0;
      } else {
        cnt_set = 0;
        cnt_clr++;
        ema = 0.90f * ema + 0.10f * val;
      }
      if (cnt_set >= 3) fault_state = 1;
      else if (cnt_clr >= 3) fault_state = 0;
    }

    uint32_t dt_us = micros() - t0;

    char out[72];
    char s_ema[14];
    char s_res[14];
    dtostrf((double)ema, 1, 3, s_ema);
    dtostrf((double)resid, 1, 3, s_res);
    // Avoid snprintf float formatting on AVR; assemble deterministically
    ltoa((long)seq, out, 10);
    // Prepend R,
    char full[80];
    strcpy(full, "R,");
    strcat(full, out);
    strcat(full, ",");
    strcat(full, fault_state ? "1" : "0");
    strcat(full, ",");
    strcat(full, s_ema);
    strcat(full, ",");
    strcat(full, s_res);
    strcat(full, ",");
    ultoa((unsigned long)dt_us, out, 10);
    strcat(full, out);
    send_framed(full);
    return;
  }

  send_framed("ERR,CMD");
}

void setup(void) {
  clock_prescale_set(clock_div_2);  // 8 MHz USB-safe derating
  Serial.begin(38400);
  reset_nasa();
  delay(50);
  send_framed("READY,8MHZ,38400");
}

void loop(void) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rx_buf[rx_len] = '\0';
      if (rx_len > 0) {
        process_line(rx_buf);
      }
      rx_len = 0;
    } else if (rx_len < (sizeof(rx_buf) - 1)) {
      rx_buf[rx_len++] = c;
    }
  }
}
