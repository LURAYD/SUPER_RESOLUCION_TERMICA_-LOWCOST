import serial
import struct
import time
import sys
import numpy as np
import cv2

# ==========================
# CONFIGURACION GENERAL
# ==========================

WIDTH = 32
HEIGHT = 24
PIXELS = WIDTH * HEIGHT

PORT = "COM6"
BAUDRATE = 921600

# Dimensiones invertidas para modo vertical (retrato)
DISPLAY_WIDTH = 480
DISPLAY_HEIGHT = 640

HEADER = b"\xAA\x55"

# Suavizado temporal
# alpha bajo = imagen mas estable
# alpha alto = imagen mas rapida pero mas nerviosa
ALPHA = 0.45

# Filtro espacial
# Debe ser numero impar: 3, 5, 7, 9, 11, 15
GAUSSIAN_KERNEL = (7, 7)

# Rango valido aproximado de temperatura
TEMP_MIN_VALID = -20.0
TEMP_MAX_VALID = 150.0


# ==========================
# FUNCIONES SERIAL
# ==========================

def read_exact(ser, n):
    data = b""

    while len(data) < n:
        chunk = ser.read(n - len(data))

        if not chunk:
            return None

        data += chunk

    return data


def find_header(ser):
    last = b""

    while True:
        byte = ser.read(1)

        if not byte:
            return False

        last += byte

        if len(last) > 2:
            last = last[-2:]

        if last == HEADER:
            return True


def checksum(data):
    return sum(data) & 0xFFFF


# ==========================
# PROCESAMIENTO DE IMAGEN
# ==========================

def clean_thermal_data(thermal):
    thermal = thermal.astype(np.float32)

    thermal = np.where(
        (thermal < TEMP_MIN_VALID) | (thermal > TEMP_MAX_VALID),
        np.nan,
        thermal
    )

    mean_temp = np.nanmean(thermal)

    if np.isnan(mean_temp):
        mean_temp = 25.0

    thermal = np.nan_to_num(thermal, nan=mean_temp)

    return thermal


def normalize_thermal_image(thermal):
    tmin = np.percentile(thermal, 2)
    tmax = np.percentile(thermal, 98)

    if abs(tmax - tmin) < 0.1:
        tmin = np.min(thermal)
        tmax = np.max(thermal)

    thermal_clipped = np.clip(thermal, tmin, tmax)

    normalized = ((thermal_clipped - tmin) / (tmax - tmin + 0.001)) * 255.0
    normalized = normalized.astype(np.uint8)

    return normalized, tmin, tmax


def create_color_image(normalized):
    resized = cv2.resize(
        normalized,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_CUBIC
    )

    resized = cv2.GaussianBlur(resized, GAUSSIAN_KERNEL, 0)

    color_image = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)

    return color_image


def draw_text(image, fps, frame_id, tmin, tmax, center, good_frames, bad_frames):
    cv2.putText(image, f"FPS: {fps:.1f} | Frame: {frame_id}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(image, f"Tmin:{tmin:.1f}C | Tmax:{tmax:.1f}C | C:{center:.1f}C", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(image, f"OK: {good_frames} | Bad: {bad_frames}", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ==========================
# PROGRAMA PRINCIPAL
# ==========================

def main():
    global PORT

    if len(sys.argv) >= 2:
        PORT = sys.argv[1]

    print("===================================")
    print("MLX90640 Thermal Viewer")
    print("Puerto:", PORT)
    print("Baudrate:", BAUDRATE)
    print("Resolucion termica:", WIDTH, "x", HEIGHT)
    print("===================================")

    ser = serial.Serial()
    ser.port = PORT
    ser.baudrate = BAUDRATE
    ser.timeout = 1
    ser.dtr = False  # Evita que el ESP32 se reinicie al abrir el puerto
    ser.rts = False

    try:
        ser.open()
    except Exception as e:
        print(f"Error abriendo el puerto {PORT}: {e}")
        sys.exit(1)

    time.sleep(2)
    ser.reset_input_buffer() # Limpia basura residual

    print("Leyendo datos binarios desde", PORT)

    last_time = time.time()
    fps = 0.0

    good_frames = 0
    bad_frames = 0

    smooth_thermal = None

    while True:
        if not find_header(ser):
            continue

        header_rest = read_exact(ser, 4)

        if header_rest is None:
            bad_frames += 1
            continue

        frame_id, payload_len = struct.unpack("<HH", header_rest)

        if payload_len != PIXELS * 2:
            ser.reset_input_buffer()
            bad_frames += 1
            continue

        payload = read_exact(ser, payload_len)

        if payload is None:
            bad_frames += 1
            continue

        checksum_bytes = read_exact(ser, 2)

        if checksum_bytes is None:
            bad_frames += 1
            continue

        received_checksum = struct.unpack("<H", checksum_bytes)[0]
        calculated_checksum = checksum(payload)

        if received_checksum != calculated_checksum:
            bad_frames += 1
            continue

        raw = np.frombuffer(payload, dtype=np.int16)

        # 1. Convertimos y damos forma original
        thermal = raw.astype(np.float32).reshape((HEIGHT, WIDTH)) / 100.0

        # 2. ROTAMOS LA MATRIZ MATEMÁTICA (-1 es horario, 1 es antihorario)
        # Cambia el -1 por 1 si ves que la cámara queda de cabeza
        thermal = np.rot90(thermal, k=1)

        # 3. Limpiamos los datos
        thermal = clean_thermal_data(thermal)

        if smooth_thermal is None:
            smooth_thermal = thermal.copy()
        else:
            smooth_thermal = ALPHA * thermal + (1.0 - ALPHA) * smooth_thermal

        thermal = smooth_thermal

        # 4. Encontramos el centro usando las dimensiones dinámicas de la matriz
        center = thermal[thermal.shape[0] // 2, thermal.shape[1] // 2]

        normalized, tmin, tmax = normalize_thermal_image(thermal)

        color_image = create_color_image(normalized)

        now = time.time()
        dt = now - last_time

        if dt > 0:
            fps = 1.0 / dt

        last_time = now
        good_frames += 1

        draw_text(
            color_image,
            fps,
            frame_id,
            tmin,
            tmax,
            center,
            good_frames,
            bad_frames
        )

        cv2.imshow("MLX90640 Thermal Viewer - Vertical", color_image)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

    ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()