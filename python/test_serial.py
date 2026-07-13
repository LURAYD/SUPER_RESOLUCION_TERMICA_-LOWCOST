import serial
import struct
import time
import sys

PORT = "COM6"
BAUDRATE = 921600
HEADER = b"\xAA\x55"
WIDTH, HEIGHT = 32, 24
PIXELS = WIDTH * HEIGHT
EXPECTED_PAYLOAD = PIXELS * 2  # 1536 bytes

if len(sys.argv) >= 2:
    PORT = sys.argv[1]

print("=" * 50)
print("  TEST DE CONEXION ESP32 + MLX90640")
print("=" * 50)
print(f"  Puerto: {PORT}")
print(f"  Baudrate: {BAUDRATE}")
print("=" * 50)

# ========== TEST 1: Abrir puerto ==========
print("\n[TEST 1] Abriendo puerto serial...")
try:
    ser = serial.Serial()
    ser.port = PORT
    ser.baudrate = BAUDRATE
    ser.timeout = 3
    ser.dtr = False
    ser.rts = False
    ser.open()
    print(f"  [OK] Puerto {PORT} abierto correctamente")
except Exception as e:
    print(f"  [FAIL] ERROR abriendo puerto: {e}")
    print("  -> Cierra cualquier programa que use el puerto (Monitor Serial, otro script, etc.)")
    sys.exit(1)

time.sleep(2)
ser.reset_input_buffer()

# ========== TEST 2: Recibir datos brutos ==========
print("\n[TEST 2] Esperando datos brutos (3 segundos)...")
data = ser.read(500)

if len(data) == 0:
    print("  [FAIL] NO se recibieron datos")
    print("  -> El ESP32 no esta enviando nada")
    print("  -> Verifica que el firmware este flasheado")
    print("  -> Presiona el boton RESET del ESP32")
    ser.close()
    sys.exit(1)

print(f"  [OK] Recibidos {len(data)} bytes")

# ========== TEST 3: Verificar si son mensajes de error ==========
print("\n[TEST 3] Verificando contenido...")
try:
    texto = data.decode("utf-8", errors="ignore")
    if "Error" in texto or "error" in texto:
        print("  [FAIL] El ESP32 esta enviando MENSAJES DE ERROR:")
        print(f"  -> \"{texto.strip().splitlines()[0]}\"")
        if "MLX90640" in texto or "SDA" in texto or "SCL" in texto:
            print("\n  [!] EL SENSOR MLX90640 NO ESTA CONECTADO BIEN")
            print("  Revisa:")
            print("    GPIO 8 (SDA) -> SDA del sensor")
            print("    GPIO 9 (SCL) -> SCL del sensor")
            print("    3.3V         -> VCC del sensor")
            print("    GND          -> GND del sensor")
        ser.close()
        sys.exit(1)
except:
    pass

# ========== TEST 4: Buscar header AA55 ==========
print("\n[TEST 4] Buscando header AA55 en datos...")
ser.reset_input_buffer()
data = ser.read(3000)

header_found = False
for i in range(len(data) - 1):
    if data[i] == 0xAA and data[i + 1] == 0x55:
        print(f"  [OK] Header AA55 encontrado en posicion {i}")
        header_found = True
        break

if not header_found:
    print("  [FAIL] No se encontro header AA55")
    print(f"  Primeros 30 bytes (hex): {data[:30].hex()}")
    print("  -> Los datos no tienen el formato esperado")
    ser.close()
    sys.exit(1)

# ========== TEST 5: Leer un frame completo ==========
print("\n[TEST 5] Intentando leer un frame completo...")
ser.reset_input_buffer()

frames_ok = 0
frames_bad = 0

for intento in range(10):
    # Buscar header
    last = b""
    found = False
    start = time.time()
    while time.time() - start < 2:
        byte = ser.read(1)
        if not byte:
            break
        last += byte
        if last[-2:] == HEADER:
            found = True
            break

    if not found:
        frames_bad += 1
        continue

    # Leer header rest (frame_id + payload_len)
    header_rest = ser.read(4)
    if len(header_rest) < 4:
        frames_bad += 1
        continue

    frame_id, payload_len = struct.unpack("<HH", header_rest)

    if payload_len != EXPECTED_PAYLOAD:
        frames_bad += 1
        ser.reset_input_buffer()
        continue

    # Leer payload
    payload = ser.read(payload_len)
    if len(payload) != payload_len:
        frames_bad += 1
        continue

    # Leer checksum
    checksum_bytes = ser.read(2)
    if len(checksum_bytes) < 2:
        frames_bad += 1
        continue

    # Validar checksum
    received = struct.unpack("<H", checksum_bytes)[0]
    calculated = sum(payload) & 0xFFFF

    if received != calculated:
        frames_bad += 1
        continue

    frames_ok += 1

    if frames_ok == 1:
        # Mostrar info del primer frame bueno
        import numpy as np
        raw = np.frombuffer(payload, dtype=np.int16)
        thermal = raw.astype(np.float32).reshape((HEIGHT, WIDTH)) / 100.0

        print(f"  [OK] Frame #{frame_id} recibido correctamente")
        print(f"    Payload: {payload_len} bytes")
        print(f"    Checksum: OK ({received})")
        print(f"    Temp min: {thermal.min():.1f} C")
        print(f"    Temp max: {thermal.max():.1f} C")
        print(f"    Temp centro: {thermal[HEIGHT//2, WIDTH//2]:.1f} C")
        print(f"    Temp promedio: {thermal.mean():.1f} C")

print(f"\n  Resultado: {frames_ok}/10 frames OK, {frames_bad}/10 fallidos")

ser.close()

# ========== RESUMEN ==========
print("\n" + "=" * 50)
if frames_ok > 0:
    print("  [OK] TODO FUNCIONA CORRECTAMENTE")
    print(f"  El ESP32 + MLX90640 estan enviando datos bien")
    print(f"  Ya puedes ejecutar imagen.py")
else:
    print("  [FAIL] NO SE PUDO LEER NINGUN FRAME VALIDO")
    print("  Revisa las conexiones del sensor")
print("=" * 50)
