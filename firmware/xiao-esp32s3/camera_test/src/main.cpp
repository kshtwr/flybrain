// Camera test for the XIAO ESP32-S3 Sense.
//
// Takes JPEG pictures and sends them to the laptop over the USB cable, framed as:
//   "FRM!" magic (4 bytes) | length (uint32, little-endian) | JPEG bytes
// Text lines starting with "# " are status messages (boot, errors, frame rate).
// viewer.py on the laptop shows the frames in a browser.

#include <Arduino.h>
#include "esp_camera.h"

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
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QVGA;  // 320x240: small enough for USB at a good frame rate
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.fb_location = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  init_err = esp_camera_init(&c);
  return init_err == ESP_OK;
}

void setup() {
  Serial.setTxBufferSize(16384);
  Serial.begin(115200);
  delay(1500);  // let the host open the port
  Serial.printf("# flybrain xiao camera_test, psram=%s\n", psramFound() ? "yes" : "no");
  camera_ok = start_camera();
  if (camera_ok) {
    sensor_t *s = esp_camera_sensor_get();
    Serial.printf("# camera ok, sensor PID=0x%x\n", s ? s->id.PID : 0);
  } else {
    Serial.printf("# camera init FAILED: 0x%x\n", init_err);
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
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("# frame capture failed");
    delay(100);
    return;
  }
  uint32_t n = fb->len;
  Serial.write(MAGIC, 4);
  Serial.write((uint8_t *)&n, 4);
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
  frames++;
  if (millis() - t0 >= 5000) {
    Serial.printf("# %.1f fps\n", frames * 1000.0 / (millis() - t0));
    frames = 0;
    t0 = millis();
  }
}
