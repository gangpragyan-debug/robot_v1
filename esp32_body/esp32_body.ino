// ESP32 DevKit V1 mood controller firmware for robot_v1
// Serial: 115200 baud | Built-in LED: GPIO 2 (smooth PWM breathing/heartbeat)
// Supports both simple commands ("loving") and extended protocol:
//   MOOD:<mood> <valence> <arousal> <warmth>
//   SPEAK:<0..100>
//   SERVO:<pan>,<tilt>   (hook ready for pan/tilt servos)
//   PING                 -> PONG
//   STATUS               -> STATUS:<mood>
//
// Optional expansion hooks (uncomment when hardware is wired):
//   - Touch sensor on GPIO 4 (emits EVENT:TOUCH to Python)
//   - Pan/Tilt servos on GPIO 18 / 19 (requires ESP32Servo library)
//   - WS2812B RGB ring on GPIO 5 (requires Adafruit_NeoPixel library)
//   - SSD1306 I2C OLED on SDA=21, SCL=22

#include <Arduino.h>
#include <math.h>

const int LED_PIN = 2;
const int TOUCH_PIN = 4;  // Optional capacitive touch pad (active HIGH with module)
const bool ENABLE_TOUCH_SENSOR = false;

// Optional PWM compatibility across ESP32 Arduino Core 2.x and 3.x
const int PWM_CHANNEL = 0;
const int PWM_FREQ = 5000;
const int PWM_RES = 8;

String currentMood = "calm";
String inputBuffer = "";
float curValence = 0.35f;
float curArousal = -0.20f;
float curWarmth = 0.60f;
int speakLevel = 0;
unsigned long moodStartMs = 0;
unsigned long lastTouchMs = 0;
unsigned long lastSpeakMs = 0;
int lastDuty = -1;

void initPwm() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(LED_PIN, PWM_FREQ, PWM_RES);
#else
  ledcSetup(PWM_CHANNEL, PWM_FREQ, PWM_RES);
  ledcAttachPin(LED_PIN, PWM_CHANNEL);
#endif
}

void writeLedBrightness(int duty) {
  duty = constrain(duty, 0, 255);
  if (duty == lastDuty) return;
  lastDuty = duty;
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(LED_PIN, duty);
#else
  ledcWrite(PWM_CHANNEL, duty);
#endif
}

void setMood(const String &mood) {
  currentMood = mood;
  moodStartMs = millis();
  Serial.print("ACK:");
  Serial.println(currentMood);
}

void processLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line.equalsIgnoreCase("PING")) {
    Serial.println("PONG");
    return;
  }

  if (line.equalsIgnoreCase("STATUS")) {
    Serial.print("STATUS:");
    Serial.println(currentMood);
    return;
  }

  if (line.startsWith("SPEAK:") || line.startsWith("speak:")) {
    speakLevel = constrain(line.substring(6).toInt(), 0, 100);
    lastSpeakMs = millis();
    return;
  }

  if (line.startsWith("SERVO:") || line.startsWith("servo:")) {
    // Hook for future pan/tilt servos: format SERVO:<pan>,<tilt>
    // int comma = line.indexOf(',');
    // if (comma > 6) {
    //   int pan = constrain(line.substring(6, comma).toInt(), 45, 135);
    //   int tilt = constrain(line.substring(comma + 1).toInt(), 60, 120);
    //   panServo.write(pan); tiltServo.write(tilt);
    // }
    return;
  }

  if (line.startsWith("MOOD:") || line.startsWith("mood:")) {
    String rest = line.substring(5);
    rest.trim();
    int sp1 = rest.indexOf(' ');
    if (sp1 < 0) {
      rest.toLowerCase();
      setMood(rest);
      return;
    }
    String m = rest.substring(0, sp1);
    m.toLowerCase();
    // Parse optional V A W floats
    int sp2 = rest.indexOf(' ', sp1 + 1);
    int sp3 = sp2 >= 0 ? rest.indexOf(' ', sp2 + 1) : -1;
    if (sp2 > sp1 && sp3 > sp2) {
      curValence = rest.substring(sp1 + 1, sp2).toFloat();
      curArousal = rest.substring(sp2 + 1, sp3).toFloat();
      curWarmth = rest.substring(sp3 + 1).toFloat();
    }
    setMood(m);
    return;
  }

  // Plain legacy command (e.g., "loving\n")
  line.toLowerCase();
  setMood(line);
}

void handleSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      processLine(inputBuffer);
      inputBuffer = "";
    } else if (inputBuffer.length() < 96) {
      inputBuffer += c;
    }
  }
}

void updateLedPattern() {
  unsigned long now = millis();
  unsigned long t = now - moodStartMs;

  if (currentMood == "sleep") {
    writeLedBrightness(0);
    return;
  }

  // Subtle voice amplitude overlay while robot speaks
  int speakBoost = 0;
  if (now - lastSpeakMs < 200 && speakLevel > 5) {
    speakBoost = (int)(speakLevel * 0.8);
  }

  int baseDuty = 100;

  if (currentMood == "loving") {
    // Soft double-heartbeat (lub-dub)
    unsigned long p = t % 1200;
    if (p < 140) baseDuty = (int)(255.0 * sinf((p / 140.0f) * PI));
    else if (p >= 220 && p < 360) baseDuty = (int)(200.0 * sinf(((p - 220) / 140.0f) * PI));
    else baseDuty = 18;
  } else if (currentMood == "caring") {
    // Slow warm sine breathing
    float s = 0.5f + 0.5f * sinf((t % 2400) / 2400.0f * 2.0f * PI);
    baseDuty = 35 + (int)(s * 185.0f);
  } else if (currentMood == "helping") {
    // Crisp focused double-blip + steady attentive glow
    unsigned long p = t % 1000;
    if (p < 120 || (p >= 200 && p < 320)) baseDuty = 255;
    else baseDuty = 70;
  } else if (currentMood == "excited") {
    // Fast bright sparkle pulse
    float s = 0.5f + 0.5f * sinf((t % 320) / 320.0f * 2.0f * PI);
    baseDuty = 40 + (int)(s * 215.0f);
  } else if (currentMood == "calm") {
    // Gentle tranquil fade
    float s = 0.5f + 0.5f * sinf((t % 3200) / 3200.0f * 2.0f * PI);
    baseDuty = 20 + (int)(s * 120.0f);
  } else if (currentMood == "sad") {
    // Low moody steady glow with slow dip
    float s = 0.5f + 0.5f * sinf((t % 4500) / 4500.0f * 2.0f * PI);
    baseDuty = 30 + (int)(s * 45.0f);
  } else if (currentMood == "comfort") {
    // Reassuring steady soft-medium glow
    baseDuty = 140;
  }

  writeLedBrightness(min(255, baseDuty + speakBoost));
}

void pollTouchSensor() {
  if (!ENABLE_TOUCH_SENSOR) return;
  unsigned long now = millis();
  if (digitalRead(TOUCH_PIN) == HIGH && (now - lastTouchMs > 1800)) {
    lastTouchMs = now;
    Serial.println("EVENT:TOUCH");
  }
}

void setup() {
  if (ENABLE_TOUCH_SENSOR) {
    pinMode(TOUCH_PIN, INPUT);
  }
  initPwm();
  writeLedBrightness(0);
  Serial.begin(115200);
  delay(150);
  Serial.println("READY");
  moodStartMs = millis();
}

void loop() {
  handleSerial();
  updateLedPattern();
  pollTouchSensor();
}
