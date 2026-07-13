import cv2
import numpy as np
import sys

# ==========================================================
# REVISAR CALIDAD DE LA CALIBRACION
# Calcula el error de reproyeccion de los puntos que marcaste
# y genera una imagen-reporte para inspeccion visual.
# ==========================================================

W_THERMAL, H_THERMAL = 480, 640
# El display 480x640 representa la termica nativa de 24x32.
# => 1 pixel termico real = 480/24 = 20 px de display.
PX_POR_PIXEL_TERMICO = W_THERMAL / 24.0  # = 20.0

ARCHIVO = "calibracion.npz"

def main():
    try:
        d = np.load(ARCHIVO)
    except FileNotFoundError:
        sys.exit(f"ERROR: no encuentro {ARCHIVO}. Ejecuta calibracion.py primero (en esta carpeta).")

    H = d["H"]
    crop = d["crop"]
    pts_rgb = d["puntos_rgb"].reshape(-1, 1, 2)
    pts_term = d["puntos_term"].reshape(-1, 2)
    n = len(pts_term)

    # Proyectar los puntos RGB al espacio termico con la homografia
    proy = cv2.perspectiveTransform(pts_rgb.astype(np.float32), H).reshape(-1, 2)

    # Error por punto = distancia entre donde CAE la RGB y donde estaba la termica
    errores = np.linalg.norm(proy - pts_term, axis=1)

    err_medio = float(np.mean(errores))
    err_mediana = float(np.median(errores))
    err_max = float(np.max(errores))
    err_medio_termico = err_medio / PX_POR_PIXEL_TERMICO

    print("=" * 55)
    print(f"  REPORTE DE CALIBRACION  ({n} puntos)")
    print("=" * 55)
    print(f"  Error de reproyeccion (en pixeles del display 480x640):")
    print(f"     Promedio : {err_medio:6.2f} px")
    print(f"     Mediana  : {err_mediana:6.2f} px")
    print(f"     Maximo   : {err_max:6.2f} px")
    print(f"  Equivalente en pixeles TERMICOS reales (24x32):")
    print(f"     Promedio : {err_medio_termico:5.2f} pixeles termicos")
    print("-" * 55)

    # Veredicto interpretado segun la resolucion real del sensor
    if err_medio_termico < 0.5:
        veredicto = "EXCELENTE (sub-pixel termico). Listo para capturar."
        color = (0, 200, 0)
    elif err_medio_termico < 1.0:
        veredicto = "BUENA (< 1 pixel termico). Sirve bien."
        color = (0, 200, 0)
    elif err_medio_termico < 2.0:
        veredicto = "ACEPTABLE (1-2 px termicos). Usable, mejorable."
        color = (0, 180, 220)
    else:
        veredicto = "FLOJA (> 2 px termicos). Conviene recalibrar."
        color = (0, 0, 230)
    print(f"  VEREDICTO: {veredicto}")
    print("=" * 55)

    # Puntos con peor error (candidatos a haber sido mal marcados)
    peores = np.argsort(errores)[::-1][:3]
    print("  Puntos con mayor error (posibles clics imprecisos):")
    for i in peores:
        print(f"     Punto {i+1}: {errores[i]:.1f} px")

    # ---------- IMAGEN-REPORTE ----------
    canvas = np.full((H_THERMAL, W_THERMAL, 3), 30, dtype=np.uint8)

    # Rectangulo del FOV comun
    x0, y0, x1, y1 = [int(v) for v in crop]
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)
    cv2.putText(canvas, "FOV comun", (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)

    for i in range(n):
        pt_t = tuple(np.round(pts_term[i]).astype(int))
        pt_p = tuple(np.round(proy[i]).astype(int))
        # Linea de error (cuanto se desvia)
        cv2.line(canvas, pt_t, pt_p, (0, 140, 255), 1)
        # Verde = donde marcaste el hotspot termico (verdad)
        cv2.circle(canvas, pt_t, 5, (0, 220, 0), 1)
        # Rojo = donde cae la RGB segun la homografia (prediccion)
        cv2.drawMarker(canvas, pt_p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
        cv2.putText(canvas, str(i + 1), (pt_t[0] + 6, pt_t[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    # Leyenda
    cv2.putText(canvas, "Verde = termica (marcaste)", (10, H_THERMAL - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
    cv2.putText(canvas, "Rojo = RGB proyectada (homografia)", (10, H_THERMAL - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.putText(canvas, f"Error medio: {err_medio:.1f}px = {err_medio_termico:.2f}px termicos", (10, H_THERMAL - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    salida = "calibracion_reporte.png"
    cv2.imwrite(salida, canvas)
    print(f"\n  Imagen guardada: {salida}")
    print("  (Verde y rojo pegados = buena alineacion. Separados = error.)")

    # Mostrar en ventana si hay display
    try:
        cv2.imshow("Reporte de Calibracion", canvas)
        print("\n  Ventana abierta. Pulsa cualquier tecla para cerrar.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        pass

if __name__ == "__main__":
    main()
