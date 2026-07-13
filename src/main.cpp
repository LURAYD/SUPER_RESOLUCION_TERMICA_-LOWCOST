#include <Arduino.h>
#include <Wire.h> 
#include <Adafruit_MLX90640.h>

#define SDA_PIN 8
#define SCL_PIN 9
#define I2C_SPEED 800000UL

#define WIDTH 32
#define HEIGHT 24
#define PIXELS 768

#define HEADER_1 0xAA
#define HEADER_2 0x55

Adafruit_MLX90640 mlx;

float frame[PIXELS];
int16_t thermalData[PIXELS];
uint16_t frameID = 0;

uint16_t checksumBytes(const uint8_t *data, size_t len) {
    uint32_t sum = 0;
    for (size_t i = 0; i < len; i++) {
        sum += data[i];
    }
    return (uint16_t)(sum & 0xFFFF);
}

void sendThermalFrame() {
    int status = mlx.getFrame(frame);

    if (status != 0) {
        return;
    }

    for (int i = 0; i < PIXELS; i++) {
        float temp = frame[i];

        if (isnan(temp) || temp < -40.0 || temp > 300.0) {
             temp = 25.0;
        }

        if (temp > 327.0) {
            temp = 327.0;
        }

        if (temp < -327.0) {
            temp = -327.0;
        }

        thermalData[i] = (int16_t)(temp * 100.0);
    }

    uint16_t payloadLength = PIXELS * sizeof(int16_t);
    uint8_t header[6];

    header[0] = HEADER_1;
    header[1] = HEADER_2;
    header[2] = frameID & 0xFF;
    header[3] = (frameID >> 8) & 0xFF;
    header[4] = payloadLength & 0xFF;
    header[5] = (payloadLength >> 8) & 0xFF;

    uint8_t *payloadBytes = (uint8_t *)thermalData;
    uint16_t checksum = checksumBytes(payloadBytes, payloadLength);

    uint8_t checksumArray[2];
    checksumArray[0] = checksum & 0xFF;
    checksumArray[1] = (checksum >> 8) & 0xFF;

    Serial.write(header, 6);
    Serial.write(payloadBytes, payloadLength);
    Serial.write(checksumArray, 2);

    frameID++;
}

void setup() {
    Serial.begin(921600);
    delay(3000);

    // FIX: Iniciar I2C explicitamente antes de pasarlo a la libreria
    Wire.begin(SDA_PIN, SCL_PIN);
    
    // FIX: Comenzamos con velocidad estandar de 100kHz para la inicializacion
    // A veces 400kHz falla al leer la EEPROM inicial del sensor.
    Wire.setClock(100000UL); 
    
    delay(100);

    // Intentar inicializar varias veces
    bool success = false;
    for (int i = 0; i < 5; i++) {
        if (mlx.begin(MLX90640_I2CADDR_DEFAULT, &Wire)) {
            success = true;
            break;
        }
        delay(500);
    }

    if (!success) {
        while (1) {
            Serial.println("Error: MLX90640 no detectado durante la inicializacion de Adafruit.");
            delay(1000);
        }
    }

    // Una vez inicializado, subimos la velocidad a 400kHz
    Wire.setClock(I2C_SPEED);

    mlx.setMode(MLX90640_CHESS);
    mlx.setResolution(MLX90640_ADC_16BIT);
    mlx.setRefreshRate(MLX90640_8_HZ); 

    delay(500);
}

void loop() {
    sendThermalFrame();
}
