# Reciclaje Inteligente con Inteligencia Artificial

## Descripción

Sistema de visión por computadora para detectar,
clasificar y seguir residuos en tiempo real mediante
una cámara web y modelos de inteligencia artificial.

## Funcionalidades

- Reconocimiento automático de residuos.
- Detección simultánea de múltiples objetos.
- Seguimiento de objetos en movimiento.
- Clasificación en tiempo real.
- Iluminación automática de contenedores.
- Contadores por categoría.
- Porcentaje de confianza.
- Filtro de falsas detecciones.
- Procesamiento optimizado de la cámara.

## Categorías de residuos

- Plástico.
- Metal.
- Papel.
- Cartón.
- Vidrio.
- Mascarillas.

## Tecnologías utilizadas

- Python 3.12.10
- YOLO11
- YOLO-World
- OpenCV 4.11.0
- PyTorch
- Tkinter
- Pillow
- NumPy

## Instalación en Windows

### 1. Instalar Python 3.12.10

https://www.python.org/downloads/release/python-31210/

Marcar la opción Add Python to PATH durante
la instalación.

### 2. Instalar Git

https://git-scm.com/downloads

### 3. Clonar el repositorio

    git clone https://github.com/cesarcabanillas1921-bit/ReciclajeInteligente.git

### 4. Ingresar al proyecto

    cd ReciclajeInteligente

### 5. Crear el entorno virtual

    py -3.12 -m venv .venv

### 6. Habilitar PowerShell temporalmente

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

### 7. Activar el entorno virtual

    .\.venv\Scripts\Activate.ps1

### 8. Instalar las dependencias

    python -m pip install -r requirements.txt

### 9. Ejecutar la aplicación

    python main.py

Seleccionar el modo automático y presionar
INICIAR CÁMARA.

## Consideraciones

La primera ejecución puede requerir conexión a
Internet para descargar los pesos de CLIP.

El rendimiento depende del procesador, la cámara
y las condiciones de iluminación.

## Limitaciones

Los modelos pueden presentar falsos positivos
o confundir materiales visualmente similares.

## Créditos

- AprendeIngenia
- Ultralytics
- YOLO-World
- OpenCV

Proyecto académico de reciclaje inteligente.
