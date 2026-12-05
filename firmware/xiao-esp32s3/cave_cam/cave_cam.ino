// cave_cam: the XIAO ESP32-S3 Sense camera sends every frame to the laptop over its USB cable.
//
// Output on the USB serial port, one frame after another:
//     FRAME <n>\n<n bytes of JPEG>
// and its own messages as text lines starting with '#'. Read by demos/cave-rescue (camera.py).
//
// Arduino IDE: board "XIAO_ESP32S3" (esp32 by Espressif), Tools > PSRAM: "OPI PSRAM",
// Tools > USB CDC On Boot: "Enabled". See README.md in this folder.

#include "esp_camera.h"

// XIAO ESP32-S3 Sense camera pins (Seeed's camera_pins.h, CAMERA_MODEL_XIAO_ESP32S3)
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

static const framesize_t FRAME_SIZE = FRAMESIZE_QVGA;  // 320 x 240
static const int JPEG_QUALITY = 15;                    // 0-63, lower = better and bigger
static const uint32_t MIN_FRAME_MS = 80;               // at most ~12 frames a second

static bool camera_ok = false;

void setup() {
  Serial.begin(921600);  // USB CDC: the number is ignored, the port runs at USB speed
  delay(500);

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
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAME_SIZE;
  c.jpeg_quality = JPEG_QUALITY;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;  // always the newest picture, never a queue of old ones

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("# camera init failed: 0x%x (is the camera board seated? PSRAM on?)\n", err);
    return;
  }
  camera_ok = true;
  Serial.println("# cave_cam ready");
}

void loop() {
  static uint32_t last = 0;
  if (!camera_ok) {
    delay(2000);
    Serial.println("# camera not running");
    return;
  }
  uint32_t now = millis();
  if (now - last < MIN_FRAME_MS) {
    delay(1);
    return;
  }
  last = now;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("# capture failed");
    delay(50);
    return;
  }
  Serial.printf("FRAME %u\n", (unsigned)fb->len);
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}
