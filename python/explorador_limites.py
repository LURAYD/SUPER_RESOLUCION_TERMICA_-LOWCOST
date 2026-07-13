import cv2
import numpy as np
import serial
import struct
import time
import sys
import os

WIDTH, HEIGHT = 32, 24
PIXELS = WIDTH * HEIGHT
PORT = "COM6"
BAUDRATE = 921600
HEADER = b"\xAA\x55"

W_THERMAL, H_THERMAL = 480, 640
AI_IMAGE_SIZE = 256  # Tamaño de la RGB (guia de alta resolucion)
# Resolucion NATIVA del sensor para la termica pequeña que espera el modelo del
# compañero (thermal_lr = 24 alto x 32 ancho en su dataset.py). cv2 usa (ancho, alto).
THERMAL_W, THERMAL_H = 32, 24

# Guardamos TODOS los formatos a la vez para no tener que recapturar:
#   dataset/Imgs/NNNNN.png     -> RGB 256x256 PNG  (guia grande, formato del compañero)
#   dataset/Thermal/NNNNN.png  -> termica 24x32 en GRISES PNG (resolucion NATIVA del sensor,
#                                 mismo recorte/FOV que la RGB; = thermal_lr de su modelo)
#   dataset/termica_npy/NNNNN.npy -> termica 24x32 en °C reales, float32 (temperaturas absolutas)
#   dataset/Termica_color/NNNNN.png -> vista INFERNO 256 para inspeccion humana (no la usa la red)
# NOTA: Imgs/ (256x256) y Thermal/ (24x32) usan el MISMO nombre (00000.png) y el MISMO recorte,
#       solo cambian de resolucion -> quedan alineados. Es lo que pidio el compañero.
os.makedirs("dataset/Imgs", exist_ok=True)
os.makedirs("dataset/Thermal", exist_ok=True)
os.makedirs("dataset/termica_npy", exist_ok=True)
os.makedirs("dataset/Termica_color", exist_ok=True)
os.makedirs("dataset/RGB_full", exist_ok=True)  # RGB alineada SIN recortar (opcion B del compañero)

# Cargar calibracion: nuevo formato (homografia + FOV comun) con fallback legacy
H = None
CROP_INICIAL = None       # [x0, y0, x1, y1] del FOV comun
RGB_SIZE_CALIB = None     # resolucion de webcam usada al calibrar
try:
    _calib = np.load("calibracion.npz")
    H = _calib["H"]
    CROP_INICIAL = _calib["crop"]
    RGB_SIZE_CALIB = _calib["rgb_size"]
except FileNotFoundError:
    try:
        H = np.load("matriz_alineacion.npy")  # legacy: [zoom, off_x, off_y] o 3x3
        print("AVISO: usando calibracion legacy (matriz_alineacion.npy).")
        print("       Recomendado: ejecuta el nuevo calibracion.py (homografia).")
    except FileNotFoundError:
        sys.exit("ERROR: Falta calibracion.npz. Ejecuta calibracion.py primero.")

def read_exact(ser, n):
    data = b""
    while len(data) < n:
        chunk = ser.read(n - len(data))
        if not chunk: return None
        data += chunk
    return data

def find_header(ser):
    last = b""
    while True:
        byte = ser.read(1)
        if not byte: return False
        last += byte
        if last[-2:] == HEADER: return True

def checksum(data):
    return sum(data) & 0xFFFF

def clean_thermal_data(thermal):
    thermal = np.where((thermal < -20.0) | (thermal > 150.0), np.nan, thermal)
    mean_temp = np.nanmean(thermal)
    if np.isnan(mean_temp): mean_temp = 25.0
    return np.nan_to_num(thermal, nan=mean_temp)

def nada(x):
    pass

def main():
    global PORT, H
    if len(sys.argv) >= 2:
        PORT = sys.argv[1]

    ser = serial.Serial(PORT, BAUDRATE, timeout=1)
    ser.dtr, ser.rts = False, False
    time.sleep(2)
    ser.reset_input_buffer()

    cap = cv2.VideoCapture(0)
    # MISMA resolucion que en calibracion.py: la homografia se calculo
    # en esas coordenadas de pixel y no es valida en otra resolucion.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Verificar la resolucion real entregada por la webcam y, si no
    # coincide con la usada al calibrar, reescalar la homografia.
    ret, frame_test = cap.read()
    if not ret:
        sys.exit("ERROR: no se pudo leer la webcam.")
    h_act, w_act = frame_test.shape[:2]
    if RGB_SIZE_CALIB is not None and H.shape == (3, 3):
        w_cal, h_cal = int(RGB_SIZE_CALIB[0]), int(RGB_SIZE_CALIB[1])
        if (w_act, h_act) != (w_cal, h_cal):
            S = np.float64([[w_cal / w_act, 0, 0],
                            [0, h_cal / h_act, 0],
                            [0, 0, 1]])
            H = H @ S
            print(f"AVISO: webcam entrega {w_act}x{h_act} pero se calibro a "
                  f"{w_cal}x{h_cal}. Homografia reescalada automaticamente.")

    # Continuar numeracion desde lo ya guardado (no sobrescribe capturas previas)
    contador_dataset = len(os.listdir("dataset/Imgs"))
    print(f"Dataset actual: {contador_dataset} imagenes guardadas.")

    # Ventana con sliders para ajustar el boundary box.
    # Si hay calibracion nueva, arrancan en el FOV comun calculado
    # automaticamente (la zona que AMBAS camaras ven).
    if CROP_INICIAL is not None:
        x0_ini, y0_ini, x1_ini, y1_ini = [int(v) for v in CROP_INICIAL]
    else:
        x0_ini, y0_ini, x1_ini, y1_ini = 60, 50, 420, 590

    cv2.namedWindow("Generador U-Net")
    cv2.createTrackbar("Y_MIN", "Generador U-Net", y0_ini, H_THERMAL - 1, nada)
    cv2.createTrackbar("Y_MAX", "Generador U-Net", y1_ini, H_THERMAL, nada)
    cv2.createTrackbar("X_MIN", "Generador U-Net", x0_ini, W_THERMAL - 1, nada)
    cv2.createTrackbar("X_MAX", "Generador U-Net", x1_ini, W_THERMAL, nada)

    while True:
        ret, frame_rgb = cap.read()
        if not ret or not find_header(ser): continue
        
        # Espejar la camara RGB horizontalmente (igual que en calibracion.py)
        frame_rgb = cv2.flip(frame_rgb, 1)
        
        header_rest = read_exact(ser, 4)
        if not header_rest: continue
        
        frame_id, payload_len = struct.unpack("<HH", header_rest)
        if payload_len != PIXELS * 2:
            ser.reset_input_buffer()
            continue
            
        payload = read_exact(ser, payload_len)
        checksum_bytes = read_exact(ser, 2)
        if not payload or not checksum_bytes: continue

        # Validar checksum
        received_checksum = struct.unpack("<H", checksum_bytes)[0]
        if received_checksum != checksum(payload):
            continue

        raw = np.frombuffer(payload, dtype=np.int16)
        thermal = raw.astype(np.float32).reshape((HEIGHT, WIDTH)) / 100.0
        thermal = np.rot90(thermal, k=1) 
        thermal = clean_thermal_data(thermal)

        # Alinear la RGB al espacio termico
        if H.shape == (3, 3):  # Formato actual: homografia de calibracion.npz
            aligned_rgb = cv2.warpPerspective(frame_rgb, H, (W_THERMAL, H_THERMAL))
        else:  # Legacy: [zoom, off_x, off_y] del calibrador viejo por sliders
            zoom, off_x, off_y = H
            M = np.float32([
                [zoom, 0, off_x],
                [0, zoom, off_y]
            ])
            aligned_rgb = cv2.warpAffine(frame_rgb, M, (W_THERMAL, H_THERMAL))

        # Leer valores de los sliders
        Y_MIN = cv2.getTrackbarPos("Y_MIN", "Generador U-Net")
        Y_MAX = cv2.getTrackbarPos("Y_MAX", "Generador U-Net")
        X_MIN = cv2.getTrackbarPos("X_MIN", "Generador U-Net")
        X_MAX = cv2.getTrackbarPos("X_MAX", "Generador U-Net")

        # Validar que los rangos tengan sentido
        if Y_MAX <= Y_MIN: Y_MAX = Y_MIN + 10
        if X_MAX <= X_MIN: X_MAX = X_MIN + 10
        Y_MAX = min(Y_MAX, H_THERMAL)
        X_MAX = min(X_MAX, W_THERMAL)

        # --- Convertir el recorte a un CUADRADO centrado ---
        # Al reescalar un cuadrado a 256x256 NO se estira (antes el recorte era
        # rectangular y al forzarlo a cuadrado se deformaba la imagen).
        # El MISMO cuadrado se usa para RGB y termica -> siguen perfectamente alineadas.
        w_sel = X_MAX - X_MIN
        h_sel = Y_MAX - Y_MIN
        lado = min(w_sel, h_sel)
        cx = (X_MIN + X_MAX) // 2
        cy = (Y_MIN + Y_MAX) // 2
        sx0 = max(0, min(cx - lado // 2, W_THERMAL - lado))
        sy0 = max(0, min(cy - lado // 2, H_THERMAL - lado))
        sx1, sy1 = sx0 + lado, sy0 + lado

        rgb_cropped = aligned_rgb[sy0:sy1, sx0:sx1]
        thermal_resized = cv2.resize(thermal, (W_THERMAL, H_THERMAL), interpolation=cv2.INTER_CUBIC)
        thermal_cropped = thermal_resized[sy0:sy1, sx0:sx1]

        # Reescalar a 256x256 (cuadrado -> cuadrado, sin deformar)
        rgb_final = cv2.resize(rgb_cropped, (AI_IMAGE_SIZE, AI_IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        thermal_final = cv2.resize(thermal_cropped, (AI_IMAGE_SIZE, AI_IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)

        tmin, tmax = np.min(thermal_final), np.max(thermal_final)
        norm_vis = np.clip(thermal_final, tmin, tmax)
        norm_vis = ((norm_vis - tmin) / (tmax - tmin + 0.001)) * 255.0
        color_termica_vis = cv2.applyColorMap(norm_vis.astype(np.uint8), cv2.COLORMAP_INFERNO)

        fusion = cv2.addWeighted(color_termica_vis, 0.6, rgb_final, 0.4, 0)
        cv2.putText(fusion, f"Fotos: {contador_dataset} | 's'=guardar 'q'=salir", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(fusion, f"Cuadrado {lado}x{lado} (sin estirar)", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Vista completa: rectangulo de los sliders (gris) y cuadrado real que se guarda (verde)
        preview = aligned_rgb.copy()
        cv2.rectangle(preview, (X_MIN, Y_MIN), (X_MAX, Y_MAX), (120, 120, 120), 1)
        cv2.rectangle(preview, (sx0, sy0), (sx1, sy1), (0, 255, 0), 2)
        cv2.putText(preview, "Verde = cuadrado que se guarda (sin estirar)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow("Generador U-Net", fusion)
        cv2.imshow("Preview Recorte", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            nombre = f"{contador_dataset:05d}"  # 5 digitos, estilo dataset CAMO (00000.png)

            # Termica PEQUEÑA a resolucion nativa (24x32), MISMO recorte que la RGB.
            # Al reducir el recorte 480x640 a 32x24 mantenemos el mismo campo de vision
            # que la RGB de 256 -> quedan alineadas (solo cambia la resolucion).
            thermal_native = cv2.resize(thermal_cropped, (THERMAL_W, THERMAL_H),
                                        interpolation=cv2.INTER_AREA)  # °C reales, 24x32
            tmin_n, tmax_n = float(thermal_native.min()), float(thermal_native.max())
            thermal_gray_small = np.clip(
                (thermal_native - tmin_n) / (tmax_n - tmin_n + 0.001) * 255.0, 0, 255
            ).astype(np.uint8)  # grises 0-255, 24x32

            # 1) Par para el compañero (OPCION A): RGB cuadrada 256 SIN estirar + Termica 24x32, alineadas
            cv2.imwrite(f"dataset/Imgs/{nombre}.png", rgb_final)             # 256x256 RGB (sin deformar)
            cv2.imwrite(f"dataset/Thermal/{nombre}.png", thermal_gray_small) # 24x32 grises
            # 2) Temperaturas reales en °C, tambien 24x32 nativo
            np.save(f"dataset/termica_npy/{nombre}.npy", thermal_native)
            # 3) Vista a color 256 solo para revisar con el ojo (la red no la usa)
            cv2.imwrite(f"dataset/Termica_color/{nombre}.png", color_termica_vis)
            # 4) OPCION B: RGB alineada a la termica pero SIN recortar (480x640).
            #    Si tu compañero prefiere recortar el mismo, usa esta + calibracion.npz.
            cv2.imwrite(f"dataset/RGB_full/{nombre}.png", aligned_rgb)

            print(f"Guardado {nombre} | RGB 256x256 + Termica {THERMAL_W}x{THERMAL_H} "
                  f"| Recorte X[{X_MIN}:{X_MAX}] Y[{Y_MIN}:{Y_MAX}] | T: {tmin_n:.1f}-{tmax_n:.1f}C")
            contador_dataset += 1
        elif key in [ord('q'), 27]: break

    cap.release(); ser.close(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
