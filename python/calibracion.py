import cv2
import numpy as np
import serial
import struct
import time
import sys

# ==========================================================
# CALIBRACION RGB <-> TERMICA POR HOMOGRAFIA (puntos calientes)
#
# Metodo:
#   1. Coloca un objeto pequeno y caliente (punta de cuchara
#      caliente, dedo, taza) dentro de la escena, A LA DISTANCIA
#      DE TRABAJO (la misma a la que luego capturaras el dataset).
#   2. El script marca automaticamente el punto mas caliente
#      en la ventana "Termica".
#   3. Haz CLIC en esa misma posicion fisica en la ventana "RGB".
#      Eso guarda un par de puntos correspondientes.
#   4. Repite 8+ veces cubriendo toda la zona compartida
#      (centro, esquinas, bordes).
#   5. Con 4+ puntos aparece la fusion en vivo. Cuando se vea
#      alineada, pulsa 's' para guardar.
#
# Teclas: clic = capturar par | u = deshacer | r = reiniciar
#         s = guardar y salir | q/ESC = cancelar
#
# Guarda "calibracion.npz" con:
#   H        -> homografia 3x3 (RGB -> espacio termico 480x640)
#   crop     -> [x0, y0, x1, y1] recorte del FOV comun
#   rgb_size -> resolucion real de la webcam usada al calibrar
# ==========================================================

WIDTH, HEIGHT = 32, 24          # Resolucion nativa MLX90640 (apaisado)
PIXELS = WIDTH * HEIGHT
PORT = "COM6"
BAUDRATE = 921600
HEADER = b"\xAA\x55"
ALPHA = 0.45                    # Suavizado temporal de la termica

# Espacio de trabajo termico en retrato (tras rot90)
W_THERMAL, H_THERMAL = 480, 640

# Resolucion de la webcam.
# IMPORTANTE: explorador_limites.py lee la resolucion real desde
# calibracion.npz, asi que todo queda consistente automaticamente.
CAM_W, CAM_H = 1280, 720

# Escala de la ventana RGB en pantalla (los clics se corrigen por este factor)
RGB_VIEW_SCALE = 0.6

MIN_PUNTOS = 4                  # Minimo matematico; se recomiendan 8+
ARCHIVO_CALIB = "calibracion.npz"


# ==========================
# SERIAL
# ==========================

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


# ==========================
# TERMICA
# ==========================

def clean_thermal_data(thermal):
    thermal = np.where((thermal < -20.0) | (thermal > 150.0), np.nan, thermal)
    mean_temp = np.nanmean(thermal)
    if np.isnan(mean_temp): mean_temp = 25.0
    return np.nan_to_num(thermal, nan=mean_temp)

def detectar_hotspot(thermal):
    """Devuelve (x, y, temp) del punto mas caliente, en coordenadas del
    display termico (480x640), refinado a sub-pixel por centro de masa."""
    fila, col = np.unravel_index(np.argmax(thermal), thermal.shape)
    tmax = float(thermal[fila, col])

    # Centro de masa en una ventana 5x5 alrededor del maximo
    f0, f1 = max(fila - 2, 0), min(fila + 3, thermal.shape[0])
    c0, c1 = max(col - 2, 0), min(col + 3, thermal.shape[1])
    ventana = thermal[f0:f1, c0:c1]
    pesos = np.clip(ventana - (tmax - 2.0), 0, None)
    if pesos.sum() > 0:
        fs, cs = np.mgrid[f0:f1, c0:c1]
        cy = float(np.average(fs, weights=pesos))
        cx = float(np.average(cs, weights=pesos))
    else:
        cy, cx = float(fila), float(col)

    sx = W_THERMAL / thermal.shape[1]
    sy = H_THERMAL / thermal.shape[0]
    return (cx + 0.5) * sx, (cy + 0.5) * sy, tmax


# ==========================
# HOMOGRAFIA Y RECORTE
# ==========================

def calcular_homografia(pts_rgb, pts_term):
    # Usamos transformacion AFIN (6 DOF: rotacion + escala x/y independiente +
    # traslacion), NO homografia. Para dos camaras casi paralelas y pegadas la
    # perspectiva es casi nula; estimarla con clics a mano la sobreajusta y mete
    # un "sesgo"/keystone falso. La afin no puede inclinar -> alineacion estable.
    # La devolvemos como matriz 3x3 (con fila [0,0,1]) para que el resto del codigo
    # y explorador_limites.py la usen igual que una homografia (warpPerspective).
    if len(pts_rgb) < MIN_PUNTOS:
        return None
    src = np.float32(pts_rgb).reshape(-1, 1, 2)
    dst = np.float32(pts_term).reshape(-1, 1, 2)
    try:
        A, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                    ransacReprojThreshold=10.0)
        if A is None:
            return None
        Hm = np.vstack([A, [0.0, 0.0, 1.0]]).astype(np.float64)
    except cv2.error:
        return None
    return Hm

def calcular_recorte(Hm, w_rgb, h_rgb):
    """Rectangulo interior de la interseccion entre la RGB deformada
    y el marco termico: la zona donde ambas camaras ven lo mismo."""
    esquinas = np.float32([[0, 0], [w_rgb, 0], [w_rgb, h_rgb], [0, h_rgb]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(esquinas, Hm).reshape(4, 2)
    x0 = int(np.ceil(max(q[0, 0], q[3, 0], 0)))
    x1 = int(np.floor(min(q[1, 0], q[2, 0], W_THERMAL)))
    y0 = int(np.ceil(max(q[0, 1], q[1, 1], 0)))
    y1 = int(np.floor(min(q[2, 1], q[3, 1], H_THERMAL)))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    return np.array([x0, y0, x1, y1])


def nada(x):
    pass


# Estado del raton (el callback corre asincrono)
estado = {"click": None}

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        estado["click"] = (x / RGB_VIEW_SCALE, y / RGB_VIEW_SCALE)


def main():
    global PORT
    if len(sys.argv) >= 2:
        PORT = sys.argv[1]

    ser = serial.Serial(PORT, BAUDRATE, timeout=1)
    ser.dtr, ser.rts = False, False
    time.sleep(2)
    ser.reset_input_buffer()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    print("==============================================")
    print(" CALIBRACION POR PUNTOS CALIENTES")
    print("==============================================")
    print(" 1. Pon un objeto pequeno y CALIENTE en escena")
    print("    (a la DISTANCIA DE TRABAJO del dataset).")
    print(" 2. Miralo marcado en la ventana 'Termica'.")
    print(" 3. Haz CLIC en el mismo punto en la ventana 'RGB'.")
    print(" 4. Repite 8+ veces cubriendo toda la zona comun.")
    print("    u=deshacer  r=reiniciar  s=guardar  q=salir")
    print("==============================================")

    cv2.namedWindow("RGB")
    cv2.setMouseCallback("RGB", on_mouse)
    cv2.namedWindow("Termica")
    cv2.namedWindow("Fusion")
    cv2.createTrackbar("Transparencia", "Fusion", 50, 100, nada)

    puntos_rgb = []
    puntos_term = []
    H_mat = None
    crop = None
    smooth_thermal = None
    rgb_size_real = None

    while True:
        ret, frame_rgb = cap.read()
        if not ret or not find_header(ser): continue

        # Espejar RGB (consistente con explorador_limites.py)
        frame_rgb = cv2.flip(frame_rgb, 1)
        h_rgb, w_rgb = frame_rgb.shape[:2]
        rgb_size_real = (w_rgb, h_rgb)

        header_rest = read_exact(ser, 4)
        if not header_rest: continue

        frame_id, payload_len = struct.unpack("<HH", header_rest)
        if payload_len != PIXELS * 2:
            ser.reset_input_buffer()
            continue

        payload = read_exact(ser, payload_len)
        checksum_bytes = read_exact(ser, 2)
        if not payload or not checksum_bytes: continue

        received_checksum = struct.unpack("<H", checksum_bytes)[0]
        if received_checksum != checksum(payload): continue

        raw = np.frombuffer(payload, dtype=np.int16)
        thermal = raw.astype(np.float32).reshape((HEIGHT, WIDTH)) / 100.0
        thermal = np.rot90(thermal, k=1)
        thermal = clean_thermal_data(thermal)

        if smooth_thermal is None: smooth_thermal = thermal.copy()
        else: smooth_thermal = ALPHA * thermal + (1.0 - ALPHA) * smooth_thermal
        thermal = smooth_thermal

        # --- Hotspot actual ---
        hx, hy, tmax_spot = detectar_hotspot(thermal)

        # --- Imagen termica coloreada ---
        tmin = np.percentile(thermal, 2)
        tmax = np.percentile(thermal, 98)
        if abs(tmax - tmin) < 0.1: tmin, tmax = np.min(thermal), np.max(thermal)
        normalized = np.clip(thermal, tmin, tmax)
        normalized = ((normalized - tmin) / (tmax - tmin + 0.001)) * 255.0
        resized_termica = cv2.resize(normalized.astype(np.uint8), (W_THERMAL, H_THERMAL), interpolation=cv2.INTER_CUBIC)
        color_termica = cv2.applyColorMap(resized_termica, cv2.COLORMAP_INFERNO)

        # --- Procesar clic pendiente: capturar par de puntos ---
        if estado["click"] is not None:
            puntos_rgb.append(estado["click"])
            puntos_term.append((hx, hy))
            estado["click"] = None
            print(f"Par #{len(puntos_rgb)}: RGB{tuple(round(v) for v in puntos_rgb[-1])} <-> "
                  f"Termica({hx:.0f},{hy:.0f}) [{tmax_spot:.1f}C]")
            H_mat = calcular_homografia(puntos_rgb, puntos_term)
            crop = calcular_recorte(H_mat, w_rgb, h_rgb) if H_mat is not None else None

        # --- Ventana Termica: hotspot + puntos capturados ---
        vista_term = color_termica.copy()
        cv2.drawMarker(vista_term, (int(hx), int(hy)), (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
        cv2.putText(vista_term, f"{tmax_spot:.1f}C", (int(hx) + 15, int(hy) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        for i, (px, py) in enumerate(puntos_term):
            cv2.circle(vista_term, (int(px), int(py)), 6, (255, 255, 255), 1)
            cv2.putText(vista_term, str(i + 1), (int(px) + 8, int(py) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(vista_term, f"Puntos: {len(puntos_rgb)} (min {MIN_PUNTOS}, ideal 8+)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Termica", vista_term)

        # --- Ventana RGB: puntos capturados ---
        vista_rgb = frame_rgb.copy()
        for i, (px, py) in enumerate(puntos_rgb):
            cv2.circle(vista_rgb, (int(px), int(py)), 8, (0, 255, 0), 2)
            cv2.putText(vista_rgb, str(i + 1), (int(px) + 10, int(py) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(vista_rgb, "Clic = donde esta el objeto caliente",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        vista_rgb = cv2.resize(vista_rgb, None, fx=RGB_VIEW_SCALE, fy=RGB_VIEW_SCALE)
        cv2.imshow("RGB", vista_rgb)

        # --- Ventana Fusion (cuando ya hay homografia) ---
        if H_mat is not None:
            alpha = cv2.getTrackbarPos("Transparencia", "Fusion") / 100.0
            aligned_rgb = cv2.warpPerspective(frame_rgb, H_mat, (W_THERMAL, H_THERMAL))
            fusion = cv2.addWeighted(color_termica, 1.0 - alpha, aligned_rgb, alpha, 0)
            if crop is not None:
                x0, y0, x1, y1 = crop
                cv2.rectangle(fusion, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(fusion, "FOV comun", (x0 + 5, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(fusion, "'s' guardar si esta alineada", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Fusion", fusion)
        else:
            placeholder = np.zeros((H_THERMAL, W_THERMAL, 3), dtype=np.uint8)
            cv2.putText(placeholder, f"Captura {MIN_PUNTOS - len(puntos_rgb)} puntos mas",
                        (60, H_THERMAL // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Fusion", placeholder)

        # --- Teclado ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('u') and puntos_rgb:
            puntos_rgb.pop(); puntos_term.pop()
            H_mat = calcular_homografia(puntos_rgb, puntos_term)
            crop = calcular_recorte(H_mat, w_rgb, h_rgb) if H_mat is not None else None
            print(f"Punto deshecho. Quedan {len(puntos_rgb)}.")
        elif key == ord('r'):
            puntos_rgb.clear(); puntos_term.clear()
            H_mat, crop = None, None
            print("Puntos reiniciados.")
        elif key == ord('s'):
            if H_mat is None:
                print(f"Faltan puntos: hay {len(puntos_rgb)}, se necesitan {MIN_PUNTOS}+.")
                continue
            if crop is None:
                print("AVISO: el FOV comun salio vacio/minusculo. Revisa los puntos (usa 'u').")
                continue
            np.savez(ARCHIVO_CALIB,
                     H=H_mat,
                     crop=crop,
                     rgb_size=np.array(rgb_size_real),
                     puntos_rgb=np.float32(puntos_rgb),
                     puntos_term=np.float32(puntos_term))
            print("=====================================")
            print(f"EXITO! Guardado en {ARCHIVO_CALIB}")
            print(f"  Puntos usados: {len(puntos_rgb)}")
            print(f"  Homografia:\n{H_mat}")
            print(f"  FOV comun (x0,y0,x1,y1): {crop.tolist()}")
            print(f"  Resolucion RGB: {rgb_size_real[0]}x{rgb_size_real[1]}")
            print("=====================================")
            break
        elif key in [ord('q'), 27]:
            break

    cap.release(); ser.close(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
