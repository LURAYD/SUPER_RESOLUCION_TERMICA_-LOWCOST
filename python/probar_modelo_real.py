"""
PRUEBA DEL MODELO CON CAPTURAS REALES (MLX90640)
=================================================
Toma cada par real (RGB 256x256 + termica 24x32) capturado con
explorador_limites.py, le pasa el modelo ELWRYM_Fusion entrenado, y guarda
una tira comparativa de 4 paneles:

   [ RGB guia | Termica LR real | Bicubico (baseline) | Salida de la red ]

Esta es la figura estrella para el paper y la demo: muestra que la red
reconstruye detalle real que el simple reescalado (bicubico) no logra.

Uso:
    python probar_modelo_real.py
"""
import os
import sys
import glob
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

# ----- Rutas -----
DIR_PROYECTO = "/home/luisr/Downloads/Proyecto Final"   # donde esta model.py
DIR_PESOS = os.path.join(DIR_PROYECTO, "Resultado", "pesos", "mejor_modelo.pth")
DIR_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
DIR_SALIDA = os.path.join(DIR_DATASET, "resultados_prueba")
os.makedirs(DIR_SALIDA, exist_ok=True)

# Importar la arquitectura del compañero
sys.path.insert(0, DIR_PROYECTO)
from model import ELWRYM_Fusion

AI_SIZE = 256


def colorizar(img01, tam=AI_SIZE, interp=cv2.INTER_NEAREST):
    """array [0,1] -> imagen BGR con colormap INFERNO al tamano dado."""
    u8 = np.clip(img01 * 255.0, 0, 255).astype(np.uint8)
    if u8.shape[:2] != (tam, tam):
        u8 = cv2.resize(u8, (tam, tam), interpolation=interp)
    return cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)


def etiqueta(img, texto):
    """Pone una barra negra con texto arriba de un panel."""
    barra = np.zeros((32, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(barra, texto, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([barra, img])


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dev}")

    # ----- Cargar modelo (misma config que train.py: num_blocks=4) -----
    modelo = ELWRYM_Fusion(ch_features=16, num_blocks=4).to(dev)
    ckpt = torch.load(DIR_PESOS, map_location=dev, weights_only=False)
    estado = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    modelo.load_state_dict(estado)
    modelo.eval()
    print(f"Modelo cargado desde: {DIR_PESOS}")

    to_tensor = T.ToTensor()

    rgb_files = sorted(glob.glob(os.path.join(DIR_DATASET, "Imgs", "*.png")))
    if not rgb_files:
        sys.exit(f"No hay capturas en {DIR_DATASET}/Imgs. Captura con explorador_limites.py primero.")
    print(f"Procesando {len(rgb_files)} capturas reales...")

    tiras = []
    for rgb_path in rgb_files:
        nombre = os.path.splitext(os.path.basename(rgb_path))[0]
        th_path = os.path.join(DIR_DATASET, "Thermal", f"{nombre}.png")
        if not os.path.exists(th_path):
            continue

        # --- Entradas, preprocesadas IGUAL que en el entrenamiento (dataset.py) ---
        rgb_img = Image.open(rgb_path).convert("RGB").resize((AI_SIZE, AI_SIZE))
        rgb_t = to_tensor(rgb_img).unsqueeze(0).to(dev)              # (1,3,256,256)

        th_img = Image.open(th_path).convert("L")                   # 24x32 grises
        th_lr_t = to_tensor(th_img).unsqueeze(0).to(dev)            # (1,1,24,32) en [0,1]

        # --- Inferencia ---
        with torch.no_grad():
            pred = modelo(th_lr_t, rgb_t)                           # (1,1,256,256)
        pred_np = pred.squeeze().cpu().numpy()

        # --- Paneles ---
        lr_np = th_lr_t.squeeze().cpu().numpy()                     # 24x32
        bicubico = cv2.resize(lr_np, (AI_SIZE, AI_SIZE), interpolation=cv2.INTER_CUBIC)

        p_rgb  = cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)
        p_lr   = colorizar(lr_np, interp=cv2.INTER_NEAREST)   # entrada real (bloques)
        p_bic  = colorizar(bicubico)                          # baseline sin red
        p_pred = colorizar(pred_np)                           # salida de la red

        p_rgb  = etiqueta(p_rgb,  "1. RGB guia")
        p_lr   = etiqueta(p_lr,   "2. Termica real 24x32")
        p_bic  = etiqueta(p_bic,  "3. Bicubico (baseline)")
        p_pred = etiqueta(p_pred, "4. Salida ELWRYM (red)")

        sep = np.full((p_rgb.shape[0], 4, 3), 255, dtype=np.uint8)
        tira = np.hstack([p_rgb, sep, p_lr, sep, p_bic, sep, p_pred])
        cv2.imwrite(os.path.join(DIR_SALIDA, f"comparacion_{nombre}.png"), tira)
        tiras.append(tira)

    print(f"Guardadas {len(tiras)} comparaciones en: {DIR_SALIDA}")

    # ----- Montaje: las primeras 6 apiladas, para una figura de paper -----
    if tiras:
        montaje = np.vstack([np.pad(t, ((0, 6), (0, 0), (0, 0)), constant_values=255)
                             for t in tiras[:6]])
        ruta_montaje = os.path.join(DIR_SALIDA, "MONTAJE_resultados.png")
        cv2.imwrite(ruta_montaje, montaje)
        print(f"Montaje para el paper: {ruta_montaje}")


if __name__ == "__main__":
    main()
