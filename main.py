import tkinter as tk
from tkinter import messagebox
from pathlib import Path

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

# ========================================
# RECICLAJE INTELIGENTE - CLASIFICACION YOLO
# ========================================
BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / 'Modelos' / 'best.pt'

FONDO = '#003B3D'
PANEL = '#006B63'
CENTRO = '#008577'
BLANCO = '#FFFFFF'
VERDE = '#00BFA6'
NARANJA = '#FF8800'
UMBRAL_CONFIANZA = 0.65  # Umbral orientativo; no garantiza aciertos

RESIDUOS = {
    'metal': {
        'nombre': 'METALES', 'color': '#FFD700',
        'contenedor': 'Segun norma local',
        'info': 'Latas y envases metalicos limpios.'
    },
    'organico': {
        'nombre': 'ORGANICOS', 'color': '#8BC34A',
        'contenedor': 'Segun norma local',
        'info': 'Restos de frutas, verduras y alimentos.'
    },
    'papel_y_carton': {
        'nombre': 'PAPEL Y CARTON', 'color': '#D2A679',
        'contenedor': 'Segun norma local',
        'info': 'Papel y carton secos y limpios.'
    },
    'plastico': {
        'nombre': 'PLASTICOS', 'color': '#25D366',
        'contenedor': 'Segun norma local',
        'info': 'Botellas y envases plasticos limpios.'
    },
    'vidrio': {
        'nombre': 'VIDRIO', 'color': '#00BFFF',
        'contenedor': 'Segun norma local',
        'info': 'Botellas y frascos de vidrio.'
    }
}


class ReciclajeInteligente:
    def __init__(self, root):
        self.root = root
        self.root.title('RECICLAJE INTELIGENTE')
        self.root.geometry('1280x720')
        self.root.resizable(False, False)
        self.root.configure(bg=FONDO)
        self.cap = None
        self.activo = False
        self.after_id = None
        self.modelo = None
        self.crear_interfaz()
        self.root.protocol('WM_DELETE_WINDOW', self.cerrar)

        if not RUTA_MODELO.is_file():
            self.estado.config(text='Falta el archivo Modelos/best.pt')
            messagebox.showerror('Falta el modelo',
                                 f'Coloca el modelo entrenado en:\n{RUTA_MODELO}')
            return

        try:
            self.modelo = YOLO(str(RUTA_MODELO))
            if self.modelo.task != 'classify':
                raise ValueError('El archivo best.pt no es un modelo de clasificacion.')
            self.estado.config(text='Modelo cargado. Listo para iniciar la camara.')
            print('Modelo cargado:', self.modelo.names)
        except Exception as error:
            self.estado.config(text='Error al cargar el modelo')
            messagebox.showerror('Error de modelo', str(error))

    def crear_interfaz(self):
        tk.Label(self.root, text='RECICLAJE INTELIGENTE',
                 font=('Arial', 28, 'bold'), bg=FONDO, fg=BLANCO).pack(pady=(14, 2))
        self.estado = tk.Label(self.root, text='Preparando el sistema...',
                               font=('Arial', 12), bg=FONDO, fg='#A0DDDA')
        self.estado.pack()

        cuerpo = tk.Frame(self.root, bg=FONDO)
        cuerpo.pack(pady=(22, 12))

        izquierda = tk.Frame(cuerpo, bg=PANEL, width=220, height=490)
        izquierda.grid(row=0, column=0, padx=(0, 10), sticky='n')
        izquierda.grid_propagate(False)
        tk.Label(izquierda, text='CLASIFICACION', font=('Arial', 15, 'bold'),
                 bg=PANEL, fg=BLANCO).pack(pady=(25, 20))
        self.simbolo = tk.Label(izquierda, text='?', font=('Arial', 90, 'bold'),
                                bg=PANEL, fg=BLANCO)
        self.simbolo.pack(pady=(15, 15))
        self.clasificacion = tk.Label(izquierda, text='Sin clasificacion',
                                      font=('Arial', 15, 'bold'), bg=PANEL,
                                      fg=BLANCO, wraplength=205)
        self.clasificacion.pack(pady=(12, 10))
        self.confianza = tk.Label(izquierda, text='Confianza: --',
                                  font=('Arial', 12), bg=PANEL, fg=BLANCO)
        self.confianza.pack()

        centro = tk.Frame(cuerpo, bg=CENTRO, width=660, height=490)
        centro.grid(row=0, column=1, padx=0, sticky='n')
        centro.grid_propagate(False)
        tk.Label(centro, text='CAMARA EN TIEMPO REAL',
                 font=('Arial', 15, 'bold'), bg=CENTRO, fg=BLANCO).pack(pady=(15, 12))
        # Reservar un espacio fijo para la camara desde el inicio.
        contenedor_video = tk.Frame(centro, width=640, height=400, bg='#001F20')
        contenedor_video.pack()
        contenedor_video.pack_propagate(False)
        self.video = tk.Label(contenedor_video, bg='#001F20',
                              text='Presiona INICIAR CAMARA',
                              font=('Arial', 15), fg='#A0DDDA')
        self.video.pack(fill='both', expand=True)

        derecha = tk.Frame(cuerpo, bg=PANEL, width=280, height=490)
        derecha.grid(row=0, column=2, padx=(10, 0), sticky='n')
        derecha.grid_propagate(False)
        tk.Label(derecha, text='INFORMACION', font=('Arial', 17, 'bold'),
                 bg=NARANJA, fg=BLANCO).pack(fill='x', pady=(25, 35))
        self.titulo_info = tk.Label(derecha, text='Esperando residuo...',
                                    font=('Arial', 16, 'bold'), bg=PANEL,
                                    fg=BLANCO, wraplength=245)
        self.titulo_info.pack(pady=(12, 18))
        self.descripcion = tk.Label(derecha, text='Coloca un residuo frente a la camara.',
                                    font=('Arial', 12), bg=PANEL, fg=BLANCO,
                                    wraplength=245, justify='center')
        self.descripcion.pack(pady=(0, 20))
        self.contenedor = tk.Label(derecha, text='', font=('Arial', 12, 'bold'),
                                   bg=PANEL, fg='#FDD777', wraplength=245)
        self.contenedor.pack()

        botones = tk.Frame(self.root, bg=FONDO)
        botones.pack(pady=(0, 10))
        tk.Button(botones, text='INICIAR CAMARA', command=self.iniciar_camara,
                  font=('Arial', 12, 'bold'), bg=VERDE, fg='#002B29',
                  width=20).grid(row=0, column=0, padx=10)
        tk.Button(botones, text='DETENER CAMARA', command=self.detener_camara,
                  font=('Arial', 12, 'bold'), bg='#FF5252', fg=BLANCO,
                  width=20).grid(row=0, column=1, padx=10)
        tk.Button(botones, text='SALIR', command=self.cerrar,
                  font=('Arial', 12, 'bold'), bg='#555555', fg=BLANCO,
                  width=14).grid(row=0, column=2, padx=10)

    def iniciar_camara(self):
        if self.activo or self.modelo is None:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            messagebox.showerror('Camara', 'No se pudo abrir la camara.')
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 400)
        self.activo = True
        self.estado.config(text='Escaneando...')
        self.actualizar_video()

    def actualizar_video(self):
        self.after_id = None
        if not self.activo or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.detener_camara()
            messagebox.showwarning('Camara', 'No se pudo capturar la imagen.')
            return
        frame = cv2.flip(cv2.resize(frame, (640, 400)), 1)

        try:
            resultado = self.modelo.predict(source=frame, imgsz=224,
                                            verbose=False)[0]
            if resultado.probs is not None:
                indice = int(resultado.probs.top1)
                confianza = float(resultado.probs.top1conf)
                clase = str(resultado.names[indice])

                if confianza >= UMBRAL_CONFIANZA and clase in RESIDUOS:
                    self.mostrar_clasificacion(clase, confianza)
                    texto = f'{RESIDUOS[clase]["nombre"]}: {confianza:.1%}'
                    color = (0, 255, 255)
                else:
                    self.limpiar_clasificacion()
                    self.estado.config(text='Clasificacion no confiable. Acerca el residuo.')
                    texto = f'No concluyente: {confianza:.1%}'
                    color = (170, 170, 255)

                cv2.rectangle(frame, (0, 0), (550, 44), (0, 0, 0), -1)
                cv2.putText(frame, texto, (12, 31),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            else:
                self.limpiar_clasificacion()
                self.estado.config(text='El modelo no devolvio probabilidades.')
        except Exception as error:
            self.estado.config(text='Error durante la clasificacion')
            print('Error de prediccion:', error)
            self.detener_camara()
            messagebox.showerror('Prediccion', str(error))
            return

        imagen = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.video.config(image=imagen, text='')
        self.video.image = imagen
        if self.activo:
            self.after_id = self.root.after(30, self.actualizar_video)

    def mostrar_clasificacion(self, clase, confianza):
        datos = RESIDUOS[clase]
        self.simbolo.config(text='♻', fg=datos['color'])
        self.clasificacion.config(text=datos['nombre'], fg=datos['color'])
        self.confianza.config(text=f'Confianza: {confianza:.1%}')
        self.titulo_info.config(text=datos['nombre'], fg=datos['color'])
        self.descripcion.config(text=datos['info'])
        self.contenedor.config(text=f'Contenedor: {datos["contenedor"]}')
        self.estado.config(text=f'Clasificacion: {datos["nombre"]}')

    def limpiar_clasificacion(self):
        self.simbolo.config(text='?', fg=BLANCO)
        self.clasificacion.config(text='Sin clasificacion', fg=BLANCO)
        self.confianza.config(text='Confianza: --')
        self.titulo_info.config(text='Esperando residuo...', fg=BLANCO)
        self.descripcion.config(text='Coloca un residuo frente a la camara.')
        self.contenedor.config(text='')

    def detener_camara(self):
        self.activo = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.estado.config(text='Camara detenida')

    def cerrar(self):
        self.detener_camara()
        self.root.destroy()


if __name__ == '__main__':
    ventana = tk.Tk()
    app = ReciclajeInteligente(ventana)
    ventana.mainloop()
