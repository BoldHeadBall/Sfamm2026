

#include <Wire.h>
#include <math.h>

#define NUM_IMUS 3                    // 3 = hand + forearm + upper arm

#define BUS_A_SDA 21
#define BUS_A_SCL 22
#define BUS_B_SDA 18
#define BUS_B_SCL 19

struct ImuCfg {
  TwoWire *bus;
  uint8_t  addr;
};
static const ImuCfg imus[3] = {
  { &Wire1, 0x6B },    // IMU 1 = HAND      (bus B, GPIO 18/19) 
  { &Wire,  0x6B },    // IMU 2 = FOREARM   (bus A, GPIO 21/22, default address)
  { &Wire,  0x6A },    // IMU 3 = UPPER ARM (bus A, SDO_AG tied to GND -> 0x6A)
};

static const uint32_t I2C_HZ    = 400000;
static const uint32_t SAMPLE_US = 4000;       // 250 Hz

//LSM9DS1 accel/gyro registers
#define REG_WHO_AM_I    0x0F    // reads 0x68
#define REG_CTRL1_G     0x10    // gyro: ODR, full scale, bandwidth
#define REG_CTRL6_XL    0x20    // accel: ODR, full scale
#define REG_CTRL8       0x22    // BDU, address auto-increment, software reset
#define REG_CTRL4       0x1E    // gyro axis enables
#define REG_CTRL5_XL    0x1F    // accel axis enables
#define REG_OUT_X_L_G   0x18    // gyro X low (6 bytes: X, Y, Z)
#define REG_OUT_X_L_XL  0x28    // accel X low (6 bytes: X, Y, Z)

static uint32_t nextTick = 0;
static uint32_t lastErrMsg = 0;

//low level I2C
static void writeReg(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t val) {
  w.beginTransmission(addr);
  w.write(reg);
  w.write(val);
  w.endTransmission();
}

static int readReg(TwoWire &w, uint8_t addr, uint8_t reg) {
  w.beginTransmission(addr);
  w.write(reg);
  if (w.endTransmission(false) != 0) return -1;
  if (w.requestFrom((int)addr, 1) != 1) return -1;
  return w.read();
}

static bool initIMU(const ImuCfg &c) {
  TwoWire &w = *c.bus;
  if (readReg(w, c.addr, REG_WHO_AM_I) != 0x68) return false;

  writeReg(w, c.addr, REG_CTRL8, 0x05);      // software reset
  delay(20);
  writeReg(w, c.addr, REG_CTRL8, 0x44);      // BDU = 1, IF_ADD_INC = 1
  writeReg(w, c.addr, REG_CTRL4, 0x38);      // gyro X, Y, Z enabled 
  writeReg(w, c.addr, REG_CTRL5_XL, 0x38);   // accel X, Y, Z enabled 
  writeReg(w, c.addr, REG_CTRL1_G, 0xC8);    // gyro: 952 Hz, 500 dps
  writeReg(w, c.addr, REG_CTRL6_XL, 0xD0);   // accel: 952 Hz, +-4 g
  delay(100);                                // gyro start-up time
  return true;
}

static bool read6(const ImuCfg &c, uint8_t reg, int16_t out[3]) {
  TwoWire &w = *c.bus;
  w.beginTransmission(c.addr);
  w.write(reg);
  if (w.endTransmission(false) != 0) return false;
  if (w.requestFrom((int)c.addr, 6) != 6) return false;
  uint8_t b[6];
  for (int i = 0; i < 6; i++) b[i] = w.read();
  for (int i = 0; i < 3; i++) out[i] = (int16_t)(((uint16_t)b[2 * i + 1] << 8) | b[2 * i]);
  return true;
}

static bool readSample(const ImuCfg &c, int16_t v[6]) {
  int16_t g[3], a[3];
  if (!read6(c, REG_OUT_X_L_G, g)) return false;
  if (!read6(c, REG_OUT_X_L_XL, a)) return false;
  v[0] = a[0]; v[1] = a[1]; v[2] = a[2];
  v[3] = g[0]; v[4] = g[1]; v[5] = g[2];
  return true;
}

static void selfCheck() {
  for (int i = 0; i < NUM_IMUS; i++) {
    int16_t v[6];
    long sx = 0, sy = 0, sz = 0;
    int same = 0, n = 0;
    for (int k = 0; k < 100; k++) {
      if (!readSample(imus[i], v)) continue;
      sx += v[0]; sy += v[1]; sz += v[2];
      if (v[0] == v[5]) same++;
      n++;
      delay(4);
    }
    if (n == 0) { Serial.print(F("# self-check: no data from IMU ")); Serial.println(i + 1); continue; }
    float ax = sx / (float)n * 0.000122f, ay = sy / (float)n * 0.000122f, az = sz / (float)n * 0.000122f;
    char msg[140];
    snprintf(msg, sizeof(msg), "# self-check IMU %d: accel g = %.3f %.3f %.3f  |a| = %.3f  (still: should be 1.00)  ax==gz in %d of %d samples",
             i + 1, ax, ay, az, sqrtf(ax * ax + ay * ay + az * az), same, n);
    Serial.println(msg);
    if (same > n / 2) Serial.println(F("# WARNING: accel X equals gyro Z: the accel X read is still wrong"));
  }
}


static void scanBus(TwoWire &w, const char *name) {
  char msg[120];
  int n = snprintf(msg, sizeof(msg), "# scan bus %s:", name);
  for (uint8_t a = 1; a < 127; a++) {
    w.beginTransmission(a);
    if (w.endTransmission() == 0) n += snprintf(msg + n, sizeof(msg) - n, " 0x%02X", a);
  }
  Serial.println(msg);
}

void setup() {
  Serial.setTxBufferSize(1024);
  Serial.begin(921600);
  delay(1000);

  Wire.begin(BUS_A_SDA, BUS_A_SCL);
  Wire.setClock(I2C_HZ);
  Wire.setTimeOut(5);
  Wire1.begin(BUS_B_SDA, BUS_B_SCL);
  Wire1.setClock(I2C_HZ);
  Wire1.setTimeOut(5);

  scanBus(Wire,  "A (21/22)");
  scanBus(Wire1, "B (18/19)");

  bool ok[3] = { false, false, false };
  bool all = false;
  while (!all) {
    all = true;
    for (int i = 0; i < NUM_IMUS; i++) {
      if (!ok[i]) ok[i] = initIMU(imus[i]);
      if (!ok[i]) {
        all = false;
        char msg[96];
        snprintf(msg, sizeof(msg), "# IMU %d not found at 0x%02X, retrying%s", i + 1, imus[i].addr,
                 (i == 2) ? " (is SDO_AG of IMU 3 tied to GND?)" : "");
        Serial.println(msg);
      }
    }
    if (!all) delay(1000);
  }
  selfCheck();
  Serial.println(F("# all IMUs ready, streaming"));

  nextTick = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - nextTick) < 0) return;
  nextTick += SAMPLE_US;
  if ((int32_t)(now - nextTick) > (int32_t)(10 * SAMPLE_US)) nextTick = now + SAMPLE_US;  // fell far behind, resync

  uint32_t t = micros();
  int16_t s[3][6];
  for (int i = 0; i < NUM_IMUS; i++) {
    if (!readSample(imus[i], s[i])) {
      
      if (millis() - lastErrMsg > 1000) {
        lastErrMsg = millis();
        Serial.print(F("# i2c read error on IMU "));
        Serial.println(i + 1);
      }
      return;
    }
  }

  char line[160];
  int n = snprintf(line, sizeof(line), "%lu", (unsigned long)t);
  for (int i = 0; i < NUM_IMUS; i++)
    for (int j = 0; j < 6; j++)
      n += snprintf(line + n, sizeof(line) - n, ",%d", s[i][j]);
  line[n++] = '\n';
  Serial.write((const uint8_t *)line, n);
}