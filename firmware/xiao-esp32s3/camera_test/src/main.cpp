// Camera test for the XIAO ESP32-S3 Sense.
//
// Takes JPEG pictures and sends them to the laptop over the USB cable AND over WiFi, framed as:
//   "FRM!" magic (4 bytes) | length (uint32, little-endian) | JPEG bytes
// Text lines starting with "# " are status messages (boot, errors, frame rate) on USB.
// viewer.py on the laptop shows the frames in a browser.
//
// WiFi: by default the XIAO makes its own network (WIFI_AP_SSID / WIFI_AP_PASS); join it from
// the laptop and read tcp://192.168.4.1:8888 (one reader at a time). To use a phone hotspot or
// another network instead, set WIFI_SSID / WIFI_PASS below: the XIAO then joins it and prints
// its address on USB ("# wifi: ...").

#include <Arduino.h>
#include "esp_camera.h"
#include <WiFi.h>

// ---- WiFi ------------------------------------------------------------------------------------
// To join an existing network (e.g. a phone hotspot, 2.4 GHz only), put
//   #define WIFI_SSID "name"
//   #define WIFI_PASS "password"
// in src/wifi_secrets.h (git ignores it, so the password stays on this computer).
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif
#ifndef WIFI_SSID
#define WIFI_SSID ""
#define WIFI_PASS ""
#endif
#define WIFI_AP_SSID "flybrain-cam"  // otherwise the XIAO makes this network
#define WIFI_AP_PASS "flybrain123"   // at least 8 characters
#define TCP_PORT 8888
// Lower transmit power = smaller current spikes, so a weak power bank or thin cable does not
// brown the board out (it resets when the 5 V dips). Costs range: fine with the laptop within
// a few metres. Full power is WIFI_POWER_19_5dBm.
#define WIFI_TX_POWER WIFI_POWER_8_5dBm
static WiFiServer server(TCP_PORT);
static WiFiClient client;
static String wifi_addr;

// XIAO ESP32-S3 Sense camera pins (Seeed wiki).
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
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
// The laptop's control loop uses 10 pictures a second; capping the rate saves power, which
// matters on a long USB cable (the board froze or dropped off USB at full rate).
#define MAX_FPS 10
// No picture from the camera for this long: restart the board (the laptop reconnects).
#define STALL_RESTART_MS 3000
static bool camera_ok = false;
static esp_err_t init_err = ESP_OK;

static bool start_camera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;
  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;
  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 10000000;  // half the usual clock: less power, still ~15 fps at QVGA
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;  // 640x480: a target a metre away is still enough pixels
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  init_err = esp_camera_init(&c);
  return init_err == ESP_OK;
}

static void start_wifi() {
  WiFi.setSleep(false);  // power saving adds 100+ ms gaps to the stream
  if (strlen(WIFI_SSID) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    WiFi.setTxPower(WIFI_TX_POWER);
    for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) delay(250);
    wifi_addr = WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : String("");
    if (wifi_addr.length() == 0) Serial.printf("# wifi: could not join %s\n", WIFI_SSID);
  }
  if (wifi_addr.length() == 0) {
    WiFi.mode(WIFI_AP);
    WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS);
    WiFi.setTxPower(WIFI_TX_POWER);
    wifi_addr = WiFi.softAPIP().toString();
    Serial.printf("# wifi: network %s (password %s)\n", WIFI_AP_SSID, WIFI_AP_PASS);
  }
  server.begin();
  server.setNoDelay(true);
  Serial.printf("# wifi: frames at tcp://%s:%d\n", wifi_addr.c_str(), TCP_PORT);
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.setTxTimeoutMs(0);  // never block on USB when no laptop is plugged in
  Serial.begin(115200);
  delay(1500);  // let the host open the port
  Serial.printf("# flybrain xiao camera_test, psram=%s\n", psramFound() ? "yes" : "no");
  esp_reset_reason_t why = esp_reset_reason();  // BROWNOUT = the supply dipped
  Serial.printf("# last reset: %s\n", why == ESP_RST_BROWNOUT ? "BROWNOUT (power dipped)"
                                       : why == ESP_RST_POWERON ? "power on"
                                       : why == ESP_RST_PANIC   ? "crash"
                                                                : "other");
  camera_ok = start_camera();
  if (camera_ok) {
    sensor_t *s = esp_camera_sensor_get();
    Serial.printf("# camera ok, sensor PID=0x%x\n", s ? s->id.PID : 0);
  } else {
    Serial.printf("# camera init FAILED: 0x%x\n", init_err);
  }
  // On a laptop's USB cable the frames go over USB: skip WiFi, the biggest power draw (a long
  // cable drops the voltage, and WiFi bursts on top of the camera can reset the board).
  if (Serial) {
    Serial.println("# wifi: off (USB host connected)");
  } else {
    start_wifi();
  }
}

void loop() {
  static uint32_t frames = 0, t0 = millis();
  if (!camera_ok) {
    Serial.printf("# camera init FAILED: 0x%x (check the camera ribbon on the Sense board)\n",
                  init_err);
    delay(2000);
    return;
  }
  static uint32_t last_ok = millis(), last_frame = 0;
  uint32_t since = millis() - last_frame;
  if (since < 1000 / MAX_FPS) delay(1000 / MAX_FPS - since);
  last_frame = millis();
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("# frame capture failed");
    if (millis() - last_ok > STALL_RESTART_MS) {
      Serial.println("# camera stalled: restarting");
      delay(50);
      ESP.restart();
    }
    delay(100);
    return;
  }
  last_ok = millis();
  uint32_t n = fb->len;
  if (Serial) {  // a laptop on the USB cable
    Serial.write(MAGIC, 4);
    Serial.write((uint8_t *)&n, 4);
    Serial.write(fb->buf, fb->len);
  }
  if (!client || !client.connected()) {
    WiFiClient c = server.available();  // a new reader replaces the old one
    if (c) {
      client = c;
      client.setNoDelay(true);
      Serial.printf("# wifi: reader %s connected\n", client.remoteIP().toString().c_str());
    }
  }
  if (client && client.connected()) {
    uint8_t hdr[8];
    memcpy(hdr, MAGIC, 4);
    memcpy(hdr + 4, &n, 4);
    if (client.write(hdr, 8) != 8 || client.write(fb->buf, fb->len) != fb->len) client.stop();
  }
  esp_camera_fb_return(fb);
  frames++;
  if (millis() - t0 >= 5000) {
    Serial.printf("# %.1f fps, wifi reader %s\n", frames * 1000.0 / (millis() - t0),
                  client && client.connected() ? "on" : "off");
    frames = 0;
    t0 = millis();
  }
}
