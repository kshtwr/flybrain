// Colour follow for the XIAO ESP32-S3 Sense on a Petoi Bittle.
//
// The XIAO looks for a colour range (default: amber) in each camera frame and walks the dog toward it
// by sending OpenCat text commands down the wire to the dog's UART2 Grove socket:
//   target left/right a lot  -> turn in place (kvtL / kvtR)
//   target left/right a bit  -> walk with a curve (kwkL / kwkR)
//   target ahead and small   -> walk forward (kwkF)
//   target big (close)       -> stand (kbalance)
//   target lost 0.5 s        -> stand;  lost 3 s -> rest (d)
//
// Link to the dog, both at once (whichever is there works):
//  - Bluetooth LE: the XIAO connects to the dog by name (default "BittleCD"; "n NAME" over USB,
//    saved). The dog takes one Bluetooth connection: close the phone app / laptop demos first.
//  - Wire (dog UART2 socket "GND +5V TX2(10) RX2(9)" -> XIAO):
//    TX2 -> D7 (RX),  RX2 -> D6 (TX),  GND -> GND,  +5V -> 5V only with the XIAO's USB unplugged.
//
// On USB it also streams a debug view (matched pixels painted magenta) that ../camera_test/viewer.py
// shows, plus "# ..." status lines. USB commands (one per line):
//   p                     pause (dog rests)        g  go
//   r hmin hmax smin smax vmin   colour range       o N  camera orientation (see below)
//   n NAME                dog's Bluetooth name (part of it is enough, e.g. BittleCD)
// "r", "o" and "n" are saved in flash, so the XIAO keeps them when it runs on the dog's battery.
// The BOOT button toggles pause too.

#include <Arduino.h>
#include "esp_camera.h"
#include "img_converters.h"
#include <Preferences.h>
#include <BLEDevice.h>

// ---- settings ------------------------------------------------------------------------------
// The colour range to follow, as hue (degrees, wraps through 0) / saturation / brightness.
// Default "amber" (#F2AD37 = hue 38, sat 0.77): orange through golden yellow, strongly coloured
// and bright, so skin (hue 10-25, less saturated) and grey backgrounds stay out. Over USB:
//   "r 28 50 0.5 1 0.45"  = hue_min hue_max sat_min sat_max val_min   (saved)
// Other ranges tried: green "r 80 160 0.4 1 0.35", pink "r 300 10 0.12 0.75 0.35" (wraps
// through 0). Greys (low saturation) match walls and shadows: avoid them.
#define DEF_HUE_MIN 28.0f
#define DEF_HUE_MAX 50.0f
#define DEF_SAT_MIN 0.50f
#define DEF_SAT_MAX 1.0f
#define DEF_VAL_MIN 0.45f
static float hue_min, hue_max, sat_min, sat_max, val_min;
// Which image direction is the dog's RIGHT ("o N", saved): 0 = +x (camera upright),
// 1 = -x (mirrored), 2 = +y (down in the image), 3 = -y (up in the image; camera turned 90).
static int orient = 0;
static Preferences prefs;
static String dog_name = "BittleCD";  // matched case-insensitively inside the advertised name

// ---- Bluetooth LE link to the dog (Nordic UART service, as the laptop demos use) ----------
static BLEUUID NUS_SERVICE("6e400001-b5a3-f393-e0a9-e50e24dcca9e");
static BLEUUID NUS_RX("6e400002-b5a3-f393-e0a9-e50e24dcca9e");  // XIAO -> dog
static BLEClient *ble_client = nullptr;
static BLERemoteCharacteristic *ble_rx = nullptr;
static volatile bool ble_ok = false;
static String ble_seen_name = "";

static bool ble_connect_once() {
  BLEScan *scan = BLEDevice::getScan();
  scan->setActiveScan(true);
  BLEScanResults found = scan->start(4, false);
  String want = dog_name;
  want.toLowerCase();
  for (int i = 0; i < found.getCount(); i++) {
    BLEAdvertisedDevice d = found.getDevice(i);
    if (!d.haveName()) continue;
    String nm = d.getName().c_str();
    String low = nm;
    low.toLowerCase();
    if (low.indexOf(want) < 0) continue;
    if (Serial) Serial.printf("# ble: found %s, connecting\n", nm.c_str());
    if (!ble_client) ble_client = BLEDevice::createClient();
    if (!ble_client->connect(&d)) continue;
    BLERemoteService *svc = ble_client->getService(NUS_SERVICE);
    BLERemoteCharacteristic *rx = svc ? svc->getCharacteristic(NUS_RX) : nullptr;
    if (!rx) {
      ble_client->disconnect();
      continue;
    }
    ble_rx = rx;
    ble_seen_name = nm;
    scan->clearResults();
    return true;
  }
  scan->clearResults();
  return false;
}

static void ble_task(void *) {
  BLEDevice::init("flybrain-xiao");
  while (true) {
    if (!ble_ok) {
      if (ble_connect_once()) {
        ble_ok = true;
        if (Serial) Serial.printf("# ble: connected to %s\n", ble_seen_name.c_str());
      } else if (Serial) {
        Serial.printf("# ble: no dog named like '%s' found, retrying\n", dog_name.c_str());
      }
    } else if (!ble_client->isConnected()) {
      ble_ok = false;
      ble_rx = nullptr;
      if (Serial) Serial.println("# ble: disconnected");
    }
    vTaskDelay(pdMS_TO_TICKS(500));
  }
}

static void ble_send(const char *cmd) {
  if (!ble_ok || !ble_rx) return;
  String m = String(cmd) + "\n";
  ble_rx->writeValue((uint8_t *)m.c_str(), m.length(), false);  // commands are < 20 bytes
}
#define MIN_FRAC 0.004f        // fraction of the image that must match to count as "seen"
#define CLOSE_FRAC 0.18f       // this much of the image = close enough, stop
#define TURN_IN_PLACE_X 0.45f  // |x| above this: turn on the spot (x is -1 left .. +1 right)
#define CURVE_X 0.15f          // |x| above this: walk with a curve
#define MIN_HOLD_MS 400        // keep a command at least this long (no flapping)
#define LOST_STAND_MS 500
#define LOST_REST_MS 3000
#define DOG_BAUD 115200
#define DOG_RX_PIN D7
#define DOG_TX_PIN D6
#define BOOT_BTN 0

// XIAO ESP32-S3 Sense camera pins.
#define XCLK_GPIO_NUM 10
#define SIOD_GPIO_NUM 40
#define SIOC_GPIO_NUM 39
#define Y9_GPIO_NUM 48
#define Y8_GPIO_NUM 11
#define Y7_GPIO_NUM 12
#define Y6_GPIO_NUM 14
#define Y5_GPIO_NUM 16
#define Y4_GPIO_NUM 18
#define Y3_GPIO_NUM 17
#define Y2_GPIO_NUM 15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM 47
#define PCLK_GPIO_NUM 13

static const uint8_t MAGIC[4] = {'F', 'R', 'M', '!'};
static bool paused = false;
static const char *current = "";
static uint32_t current_since = 0, last_seen = 0;
static uint8_t *dbg = nullptr;  // debug copy of the frame (PSRAM)

static void rgb_to_hsv(float r, float g, float b, float &h, float &s, float &v) {
  float mx = max(r, max(g, b)), mn = min(r, min(g, b)), d = mx - mn;
  v = mx;
  s = mx > 0 ? d / mx : 0;
  if (d <= 0) { h = 0; return; }
  if (mx == r) h = 60.0f * fmodf((g - b) / d + 6.0f, 6.0f);
  else if (mx == g) h = 60.0f * ((b - r) / d + 2.0f);
  else h = 60.0f * ((r - g) / d + 4.0f);
}

static bool matches(uint16_t p) {
  float r = ((p >> 11) & 0x1f) / 31.0f, g = ((p >> 5) & 0x3f) / 63.0f, b = (p & 0x1f) / 31.0f;
  float h, s, v;
  rgb_to_hsv(r, g, b, h, s, v);
  if (v < val_min || s < sat_min || s > sat_max) return false;
  if (hue_min <= hue_max) return h >= hue_min && h <= hue_max;
  return h >= hue_min || h <= hue_max;  // range wraps through 0 (e.g. 300..10)
}

static void print_range() {
  Serial.printf("# range: hue %.0f..%.0f  sat %.2f..%.2f  val >= %.2f  orient %d  dog '%s'\n",
                hue_min, hue_max, sat_min, sat_max, val_min, orient, dog_name.c_str());
}

static void load_settings() {
  prefs.begin("colorfollow", false);
  hue_min = prefs.getFloat("hmin", DEF_HUE_MIN);
  hue_max = prefs.getFloat("hmax", DEF_HUE_MAX);
  sat_min = prefs.getFloat("smin", DEF_SAT_MIN);
  sat_max = prefs.getFloat("smax", DEF_SAT_MAX);
  val_min = prefs.getFloat("vmin", DEF_VAL_MIN);
  orient = prefs.getInt("orient", 0);
  dog_name = prefs.getString("dog", "BittleCD");
}

static void save_settings() {
  prefs.putFloat("hmin", hue_min);
  prefs.putFloat("hmax", hue_max);
  prefs.putFloat("smin", sat_min);
  prefs.putFloat("smax", sat_max);
  prefs.putFloat("vmin", val_min);
  prefs.putInt("orient", orient);
  prefs.putString("dog", dog_name);
}

static void send_dog(const char *cmd, bool force = false) {
  uint32_t now = millis();
  if (!force && strcmp(cmd, current) == 0) return;
  if (!force && now - current_since < MIN_HOLD_MS) return;
  Serial1.print(cmd);
  Serial1.print('\n');
  ble_send(cmd);
  current = cmd;
  current_since = now;
  if (Serial) Serial.printf("# -> dog: %s\n", cmd);
}

static bool start_camera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = -1; c.pin_reset = -1;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_QQVGA;  // 160x120
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  return esp_camera_init(&c) == ESP_OK;
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.setTxTimeoutMs(0);  // never block when no laptop is listening
  Serial.begin(115200);
  Serial1.begin(DOG_BAUD, SERIAL_8N1, DOG_RX_PIN, DOG_TX_PIN);
  pinMode(BOOT_BTN, INPUT_PULLUP);
  load_settings();
  xTaskCreatePinnedToCore(ble_task, "ble", 8192, nullptr, 1, nullptr, 0);
  delay(1500);
  Serial.println("# color_follow");
  print_range();
  if (!start_camera()) {
    while (true) {
      Serial.println("# camera init FAILED");
      delay(2000);
    }
  }
  dbg = (uint8_t *)ps_malloc(160 * 120 * 2);
  last_seen = millis() - LOST_REST_MS;  // start resting until the colour is seen
  send_dog("d", true);
}

void loop() {
  static uint32_t frame_no = 0;
  static bool btn_was = true;

  // USB commands, one per line (see the top of the file). BOOT button = pause/go.
  static String line;
  bool btn = digitalRead(BOOT_BTN);
  bool toggle = btn_was && !btn;
  btn_was = btn;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\n' && ch != '\r') { if (line.length() < 80) line += ch; continue; }
    line.trim();
    if (line == "p") { paused = true; send_dog("d", true); }
    else if (line == "g") paused = false;
    else if (line.startsWith("r ")) {
      float a, b, c, d, e;
      if (sscanf(line.c_str() + 2, "%f %f %f %f %f", &a, &b, &c, &d, &e) == 5) {
        hue_min = a; hue_max = b; sat_min = c; sat_max = d; val_min = e;
        save_settings();
      }
      print_range();
    } else if (line.startsWith("o ")) {
      int o = line.substring(2).toInt();
      if (o >= 0 && o <= 3) { orient = o; save_settings(); }
      print_range();
    } else if (line.startsWith("n ")) {
      dog_name = line.substring(2);
      dog_name.trim();
      save_settings();
      if (ble_ok && ble_client) ble_client->disconnect();  // reconnect to the new name
      print_range();
    } else if (line == "r" || line == "o") {
      print_range();
    }
    line = "";
  }
  if (toggle) {
    paused = !paused;
    if (paused) send_dog("d", true);
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { delay(20); return; }
  const int W = fb->width, H = fb->height;
  const uint8_t *px = fb->buf;
  uint32_t count = 0, sum_x = 0, sum_y = 0;
  bool want_dbg = Serial && dbg && (frame_no % 3 == 0);
  if (want_dbg) memcpy(dbg, px, W * H * 2);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      int i = (y * W + x) * 2;
      uint16_t p = (px[i] << 8) | px[i + 1];  // RGB565, big-endian from the camera
      if (matches(p)) {
        count++;
        sum_x += x;
        sum_y += y;
        if (want_dbg) { dbg[i] = 0xF8; dbg[i + 1] = 0x1F; }  // paint magenta
      }
    }
  }
  esp_camera_fb_return(fb);

  float frac = (float)count / (W * H);
  bool seen = frac >= MIN_FRAC;
  // target bearing for the dog: -1 = far left .. +1 = far right
  float tx = 0;
  if (seen) {
    float ix = ((float)sum_x / count / (W - 1)) * 2.0f - 1.0f;  // -1 image left .. +1 right
    float iy = ((float)sum_y / count / (H - 1)) * 2.0f - 1.0f;  // -1 image top .. +1 bottom
    tx = orient == 0 ? ix : orient == 1 ? -ix : orient == 2 ? iy : -iy;
  }
  uint32_t now = millis();
  if (seen) last_seen = now;

  const char *cmd;
  if (paused) cmd = "d";
  else if (!seen) cmd = (now - last_seen >= LOST_REST_MS) ? "d" : (now - last_seen >= LOST_STAND_MS ? "kbalance" : current);
  else if (frac >= CLOSE_FRAC) cmd = "kbalance";
  else if (tx <= -TURN_IN_PLACE_X) cmd = "kvtL";
  else if (tx >= TURN_IN_PLACE_X) cmd = "kvtR";
  else if (tx <= -CURVE_X) cmd = "kwkL";
  else if (tx >= CURVE_X) cmd = "kwkR";
  else cmd = "kwkF";
  if (*cmd) send_dog(cmd);

  if (want_dbg) {
    uint8_t *jpg = nullptr;
    size_t len = 0;
    if (fmt2jpg(dbg, W * H * 2, W, H, PIXFORMAT_RGB565, 80, &jpg, &len)) {
      uint32_t n = len;
      Serial.write(MAGIC, 4);
      Serial.write((uint8_t *)&n, 4);
      Serial.write(jpg, len);
      free(jpg);
    }
    Serial.printf("# %s seen=%d x=%+.2f area=%.3f cmd=%s ble=%s\n", paused ? "PAUSED" : "running",
                  seen, tx, frac, current, ble_ok ? "on" : "off");
  }
  frame_no++;
}
