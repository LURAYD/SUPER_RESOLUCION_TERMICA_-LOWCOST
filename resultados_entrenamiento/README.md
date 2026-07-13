# Resultados de entrenamiento — ELWRYM-Fusion

Entrenamiento realizado por Luis sobre el modelo `ELWRYM_Fusion`
(arquitectura y dataset CAMO-RGB-Thermal aportados por el compañero),
usando GPU local (RTX 4060), 300 épocas.

## Contenido

- **`pesos/`** — checkpoints del modelo (`.pth`), incluyendo `mejor_modelo.pth`
  (mejor PSNR alcanzado durante el entrenamiento) y checkpoints cada 50 épocas.
- **`dashboards/`** — evolución visual del entrenamiento (curvas de loss,
  PSNR, SSIM) generadas sobre el set de validación de CAMO-RGB-Thermal.
- **`bitacora_entrenamiento.csv`** — registro numérico por época
  (loss, PSNR, SSIM, duración).
- **`pruebas_reales/`** — inferencia del modelo entrenado sobre capturas
  reales del sensor MLX90640 (hardware propio), comparando RGB guía,
  térmica real de 24×32, upsampling bicúbico (baseline) y salida de la red.

## Métricas finales

| Métrica | Valor |
|---|---|
| PSNR (mejor) | 25.24 dB |
| SSIM | 0.783 |
| Épocas | 300 |
| Parámetros del modelo | 31,009 |
| VRAM usada | < 1 GB |
