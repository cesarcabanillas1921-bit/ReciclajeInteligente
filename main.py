import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from ultralytics import YOLO, YOLOWorld

BASE = Path(__file__).resolve().parent
RECURSOS = BASE / 'setUp'
MODELOS = {
    'Rapido': BASE / 'Modelos' / 'yolov11_residuos.pt',
    'Completo': BASE / 'Modelos' / 'best_deteccion.pt',
}
# Los IDs de YOLO11 no coinciden con los del modelo de cinco clases.
MAPA_RAPIDO = {0: 3, 1: 0, 2: 2}
CAMARA = 0
TAMANO_IA = 416  # 320 si el equipo es lento
CONFIANZA = 0.35
CONFIANZA_ETIQUETA = 0.65
CONFIRMACIONES = 2
# Umbrales iniciales por clase: ajustar con pruebas reales.
UMBRALES_RAPIDO = {0: .60, 2: .55, 3: .75}
UMBRALES_WORLD = {1: .25, 4: .19, 5: .25}
UMBRAL_PLASTICO_PROTECCION = .45
INTERVALO_COMPLETO = 0.65
TAMANO_COMPLETO = 416
CONFIANZA_COMPLETO = 0.40
VIGENCIA_COMPLETO = 2.5
ANCHO, ALTO = 1280, 720
VX, VY, VW, VH = 447, 145, 640, 480
CATEGORIAS = {
    0: ('Metal', (0, 255, 255)),
    1: ('Vidrio', (255, 255, 255)),
    2: ('Plastico', (255, 150, 0)),
    3: ('Carton', (190, 190, 190)),
    4: ('Mascarilla', (0, 0, 255)),
    5: ('Papel', (190, 190, 190)),
    6: ('Residuo medico', (0, 0, 255)),
}

CLASES_WORLD = [
    "white sheet of paper", "graph paper sheet", "notebook paper",
    "clear glass drinking cup", "glass jar", "glass bottle",
    "blue surgical mask", "light blue disposable face mask",
    "blue pleated medical mask with white ear loops", "surgical face mask",
    "person", "human face", "plastic water bottle", "clear plastic bottle"
]
MAPA_WORLD = {0:5, 1:5, 2:5, 3:1, 4:1, 5:1, 6:4, 7:4, 8:4, 9:4}
# Mantener las descripciones de la prueba exitosa.
TAMANO_WORLD = 416  # Cambiar a 640 si la prueba exitosa uso ese valor.

def cargar_world():
    candidatos = [BASE / 'yolov8s-worldv2.pt', BASE / 'Modelos' / 'yolov8s-worldv2.pt']
    ruta = next((str(p) for p in candidatos if p.exists()), 'yolov8s-worldv2.pt')
    m = YOLOWorld(ruta)
    m.set_classes(CLASES_WORLD)
    return m

class Sesion:
    def __init__(self):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        self.captura = 0.0
        self.resultado = None
        self.error = None

    def fallar(self, error):
        with self.lock:
            self.error = str(error)
        self.stop.set()

class Aplicacion:
    def __init__(self, root):
        self.root = root
        self.sesion = None
        self.hilos = []
        self.modo = tk.StringVar(value="Automatico")
        self.selector = tk.OptionMenu(root, self.modo, "Automatico", "Rapido", "Completo")
        self.selector.configure(bg="#004c4c", fg="white", highlightthickness=0, relief="flat")
        self.foto_video = None
        self.tracks = []
        self.resumen = {}
        self.seq_resultado = -1
        self.seq_video = -1
        self.gris_anterior = None
        root.title('Reciclaje Inteligente - Sistema IA')
        root.geometry('1152x648')
        root.minsize(800, 450)
        root.configure(bg='#003438')
        self.canvas = tk.Canvas(root, bg='#003438', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.fondo = self.crear_fondo()
        self.foto_fondo = None
        self.escala = 1
        self.ox = self.oy = 0
        self.botones = []
        for texto, color, accion in [('INICIAR CAMARA','#008f7d',self.iniciar),
                                      ('DETENER CAMARA','#b43b36',self.detener),
                                      ('SALIR','#425b63',self.cerrar)]:
            b = tk.Button(self.canvas, text=texto, bg=color, fg='white',
                          relief='flat', cursor='hand2', command=accion)
            self.botones.append(b)
        self.canvas.bind('<Configure>', self.redimensionar)
        root.protocol('WM_DELETE_WINDOW', self.cerrar)
        root.after(33, self.actualizar)

    def crear_fondo(self):
        # Conserva el marco y gradiente del recurso original.
        fondo = Image.open(RECURSOS / 'Canva.png').convert('RGB').resize((ANCHO, ALTO))
        d = ImageDraw.Draw(fondo)
        # Cubre los titulos y el panel de informacion originales.
        d.rounded_rectangle((301, 43, 1227, 635), radius=30, fill='#033235')
        d.rectangle((437, 135, 1097, 635), fill='#008579')
        d.rectangle((447, 145, 1086, 624), fill='#001f23')
        d.rectangle((490, 660, 790, 709), fill='#004c4c')
        # Los PNG ya tienen nombre. Se elimina su fondo oscuro y borde.
        for i, nombre in enumerate(['medical','vidrio','carton','metal','plastico']):
            img = Image.open(RECURSOS / (nombre + '.png')).convert('RGBA')
            # Recorta borde y marca superior, conserva contenedor y texto.
            img = img.crop((5, 34, 195, 190))
            pix = img.load()
            for y in range(img.height):
                for x in range(img.width):
                    r,g,b,a = pix[x,y]
                    if r < 35 and 28 < g < 90 and 25 < b < 90 and abs(g-b) < 25:
                        pix[x,y] = (r,g,b,0)
            img.thumbnail((126, 91), Image.Resampling.LANCZOS)
            fondo.paste(img, (174-img.width//2, 143+i*97), img)
        return fondo

    def pos(self, x, y):
        return self.ox+x*self.escala, self.oy+y*self.escala

    def redimensionar(self, evento):
        self.escala = min(evento.width/ANCHO, evento.height/ALTO)
        w,h = max(1,round(ANCHO*self.escala)), max(1,round(ALTO*self.escala))
        self.ox, self.oy = (evento.width-w)/2, (evento.height-h)/2
        self.canvas.delete('all')
        self.foto_fondo = ImageTk.PhotoImage(self.fondo.resize((w,h), Image.Resampling.BILINEAR))
        self.canvas.create_image(*self.pos(0,0), image=self.foto_fondo, anchor='nw')
        def texto(x,y,t,size,color='#D9FFF8',bold=False):
            return self.canvas.create_text(*self.pos(x,y), text=t, fill=color,
                font=('Segoe UI',max(8,round(size*self.escala)), 'bold' if bold else 'normal'))
        texto(768,76,'Detección y Clasificación de Residuos',27,bold=True)
        self.estado = texto(768,115,'Cámara desactivada',13)
        self.video = self.canvas.create_image(*self.pos(VX+VW/2,VY+VH/2))
        self.aviso = texto(VX+VW/2,VY+VH/2,'CÁMARA DESACTIVADA',20,bold=True)
        self.contador = texto(765,650,'Residuos detectados: 0',12)
        self.indicadores = {}
        for i, clase in enumerate([4,1,3,0,2]):
            y = 143+i*97
            x1,y1 = self.pos(105,y-3)
            x2,y2 = self.pos(243,y+90)
            borde = self.canvas.create_rectangle(x1,y1,x2,y2,outline='#6effbc',width=3,state='hidden')
            numero = texto(251,y+44,'',12,color='#FFFFFF',bold=True)
            self.indicadores[clase] = (borde,numero)
        self.canvas.create_window(*self.pos(174,690),window=self.selector,width=round(180*self.escala),height=round(30*self.escala))
        self.actualizar_contenedores(self.resumen)
        for i,b in enumerate(self.botones):
            b.configure(font=('Segoe UI',max(8,round(11*self.escala)),'bold'))
            self.canvas.create_window(*self.pos(555+i*210,690),window=b,
                width=round(195*self.escala),height=round(36*self.escala))

    def actualizar_contenedores(self, resumen):
        self.resumen = resumen
        for clase,(borde,numero) in getattr(self,'indicadores',{}).items():
            n = resumen.get(clase,0) + (resumen.get(5,0) if clase == 3 else resumen.get(6,0) if clase == 4 else 0)
            self.canvas.itemconfigure(borde,state='normal' if n else 'hidden')
            self.canvas.itemconfigure(numero,text=str(n) if n else '')

    def iniciar(self):
        if self.sesion and not self.sesion.stop.is_set():
            return
        if any(h.is_alive() for h in self.hilos):
            messagebox.showinfo('Cámara','La sesión anterior está terminando. Intenta nuevamente.')
            return
        self.tracks = []
        self.resumen = {}
        self.seq_resultado = self.seq_video = -1
        self.gris_anterior = None
        s = self.sesion = Sesion()
        s.modo = self.modo.get()
        self.selector.configure(state="disabled")
        self.hilos = [threading.Thread(target=self.capturar,args=(s,),daemon=True),
                      threading.Thread(target=self.inferir,args=(s,),daemon=True)]
        for h in self.hilos: h.start()

    def capturar(self,s):
        cap = None
        try:
            cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(CAMARA)
            if not cap.isOpened():
                raise RuntimeError('No se pudo abrir la cámara.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            fallos = 0
            while not s.stop.is_set():
                ok,frame = cap.read()
                if not ok:
                    fallos += 1
                    if fallos >= 20: raise RuntimeError('No se puede leer la cámara.')
                    s.stop.wait(.05)
                    continue
                fallos = 0
                with s.lock:
                    s.frame = frame
                    s.seq += 1
                    s.captura = time.monotonic()
        except Exception as e:
            s.fallar(e)
        finally:
            if cap is not None: cap.release()

    @staticmethod
    def solapamiento(a,b):
        x1,y1=max(a[0],b[0]),max(a[1],b[1])
        x2,y2=min(a[2],b[2]),min(a[3],b[3])
        inter=max(0,x2-x1)*max(0,y2-y1)
        menor=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
        return inter/max(1,menor)

    def inferir(self,s):
        try:
            automatico = s.modo == 'Automatico'
            principal = 'Rapido' if automatico else s.modo
            modelo = YOLO(str(MODELOS[principal]))
            secundario = cargar_world() if automatico else None
            rostro = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            anterior = -1
            historial = {}
            ciclo = 0
            historial_world = []
            gris_historial_world = None
            extras = []
            gris_extra = None
            instante_extra = 0
            proximo_extra = 0
            personas = []
            gris_personas = None
            instante_personas = 0
            while not s.stop.is_set():
                with s.lock:
                    frame,seq,instante = s.frame,s.seq,s.captura
                if frame is None or seq == anterior:
                    s.stop.wait(.02)
                    continue
                anterior = seq
                inicio = time.monotonic()
                gris = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                r = modelo.track(frame, conf=CONFIANZA, iou=.45,
                    imgsz=TAMANO_IA, verbose=False, persist=True,
                    tracker='bytetrack.yaml', device='cpu')[0]
                caras = self.caras(gris, rostro)
                if automatico and personas:
                    if instante-instante_personas <= VIGENCIA_COMPLETO:
                        personas = self.seguir(gris_personas,gris,personas)
                        gris_personas = gris
                    else:
                        personas = []
                cajas = []
                candidatos_rapidos = []
                ciclo += 1
                for b in r.boxes:
                    coords = tuple(map(int,b.xyxy[0].tolist()))
                    clase = int(b.cls.item())
                    if principal == 'Rapido':
                        clase = MAPA_RAPIDO.get(clase,-1)
                    confianza = float(b.conf.item())
                    if clase not in CATEGORIAS:
                        continue
                    if principal == "Rapido" and clase == 2 and confianza >= UMBRAL_PLASTICO_PROTECCION:
                        if not self.es_rostro(coords, clase, caras) and not self.es_persona(coords, clase, personas):
                            candidatos_rapidos.append((coords, clase, confianza))
                    if b.id is None:
                        continue
                    ident = int(b.id.item())
                    previo = historial.get(ident)
                    umbral = UMBRALES_RAPIDO.get(clase, CONFIANZA_ETIQUETA) if principal == 'Rapido' else (0.70 if clase == 3 else 0.40 if clase in (1,4) else CONFIANZA_ETIQUETA)
                    if confianza < umbral or self.es_rostro(coords, clase, caras) or self.es_persona(coords, clase, personas):
                        historial.pop(ident,None)
                        continue
                    n = previo[1]+1 if previo and previo[0]==clase and previo[2]==ciclo-1 else 1
                    historial[ident] = (clase,n,ciclo)
                    if n >= CONFIRMACIONES:
                        cajas.append((coords,6 if principal == "Completo" and clase == 4 else clase,confianza))
                historial = {k:v for k,v in historial.items() if ciclo-v[2]<=5}
                if automatico and extras:
                    if instante-instante_extra <= VIGENCIA_COMPLETO:
                        extras = self.seguir(gris_extra,gris,extras)
                        gris_extra = gris
                    else:
                        extras = []
                # Prioridad a las detecciones confirmadas del modelo ligero.
                extras = [e for e in extras if not self.es_rostro(e[0],e[1],caras) and not self.es_persona(e[0],e[1],personas)]
                combinadas = self.fusionar(cajas, extras, candidatos_rapidos)
                fin = time.monotonic()
                with s.lock:
                    s.resultado = (combinadas,instante,fin,fin-inicio,seq,gris)
                # Ejecutar el modelo pesado en serie, nunca en paralelo con YOLO11.
                if automatico and fin >= proximo_extra and not s.stop.is_set():
                    with s.lock:
                        f2,t2 = s.frame,s.captura
                    gris2 = cv2.cvtColor(f2,cv2.COLOR_BGR2GRAY)
                    caras2 = self.caras(gris2, rostro)
                    rr = secundario.predict(f2, conf=.15, iou=.45, imgsz=TAMANO_WORLD,
                        agnostic_nms=True, verbose=False, device='cpu')[0]
                    nuevos = []
                    candidatos_world = []
                    plasticos_world = []
                    personas = []
                    for box in rr.boxes:
                        idx = int(box.cls.item())
                        conf = float(box.conf.item())
                        coords = tuple(map(int,box.xyxy[0].tolist()))
                        if idx in (12,13) and conf >= .22:
                            plasticos_world.append((coords, 2, conf))
                        if idx in (10,11) and conf >= .20:
                            personas.append((coords,idx,conf))
                    gris_personas = gris2
                    instante_personas = t2
                    for box in rr.boxes:
                        idx = int(box.cls.item())
                        clase = MAPA_WORLD.get(idx)
                        if clase is None:
                            continue
                        conf = float(box.conf.item())
                        coords = tuple(map(int,box.xyxy[0].tolist()))
                        if self.es_rostro(coords, clase, caras2) or self.es_persona(coords,clase,personas):
                            continue
                        if conf < UMBRALES_WORLD[clase]:
                            continue
                        if clase == 1 and any(self.mismo_objeto(coords, p[0]) and p[2] >= conf for p in plasticos_world):
                            continue
                        candidatos_world.append((coords,clase,conf))
                    # Confirmar resultados debiles en dos analisis; los fuertes entran directamente.
                    anteriores = self.seguir(gris_historial_world, gris2, historial_world) if historial_world and gris_historial_world is not None else []
                    for c in candidatos_world:
                        fuerte = c[2] >= {1:.45,4:.30,5:.40}[c[1]]
                        estable = any(p[1]==c[1] and self.mismo_objeto(p[0],c[0]) for p in anteriores)
                        if fuerte or estable:
                            nuevos.append(c)
                    historial_world = candidatos_world
                    gris_historial_world = gris2
                    extras = nuevos
                    gris_extra = gris2
                    instante_extra = t2
                    proximo_extra = time.monotonic()+INTERVALO_COMPLETO
                s.stop.wait(.025)
        except Exception as e:
            s.fallar(e)

    @staticmethod
    def caras(gris, detector):
        if detector.empty():
            return []
        pequeno = cv2.resize(gris, None, fx=.5, fy=.5)
        return [(int(x*2),int(y*2),int((x+w)*2),int((y+h)*2))
                for x,y,w,h in detector.detectMultiScale(pequeno,1.15,5,minSize=(25,25))]

    @classmethod
    def es_rostro(cls, caja, clase, caras):
        # Una mascarilla puede estar cerca de un rostro: no bloquear clase médica.
        if clase == 4:
            return False
        x1,y1,x2,y2 = caja
        cx,cy = (x1+x2)/2,(y1+y2)/2
        return any(f[0]-.15*(f[2]-f[0])<=cx<=f[2]+.15*(f[2]-f[0])
                   and f[1]-.15*(f[3]-f[1])<=cy<=f[3]+.15*(f[3]-f[1])
                   and cls.solapamiento(caja,f)>.30 for f in caras)

    @classmethod
    def es_persona(cls, caja, clase, personas):
        # No eliminar objetos pequenos sostenidos delante del cuerpo.
        if clase == 4:
            return False
        area = max(1,(caja[2]-caja[0])*(caja[3]-caja[1]))
        for p, tipo, _ in personas:
            area_p = max(1,(p[2]-p[0])*(p[3]-p[1]))
            ratio = area/area_p
            if cls.solapamiento(caja,p) > .70 and ratio >= (.35 if tipo == 11 else .55):
                return True
        return False

    @staticmethod
    def mismo_objeto(a,b):
        inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        aa = max(1,(a[2]-a[0])*(a[3]-a[1]))
        ab = max(1,(b[2]-b[0])*(b[3]-b[1]))
        return inter/(aa+ab-inter) >= .35 or (inter/min(aa,ab) >= .75 and min(aa,ab)/max(aa,ab) >= .40)

    @classmethod
    def fusionar(cls, principales, extras, candidatos_rapidos=()):
        salida = list(principales)
        for e in sorted(extras,key=lambda x:x[2],reverse=True):
            # Una botella candidata a plastico no se convierte en vidrio durante
            # los fotogramas necesarios para confirmar el seguimiento rapido.
            if e[1]==1 and any(p[1]==2 and cls.mismo_objeto(e[0],p[0]) for p in candidatos_rapidos):
                continue
            choques = [i for i,c in enumerate(salida) if cls.mismo_objeto(e[0],c[0])]
            if not choques:
                salida.append(e)
            elif len(choques)==1:
                i=choques[0]; c=salida[i]
                # Prioridad por especialidad, no comparacion de scores entre modelos.
                if c[1]==3 and e[1] in (1,4,5):
                    salida[i]=e
        return salida

    @staticmethod
    def dibujar(frame,cajas):
        for (x1,y1,x2,y2),clase,conf in cajas:
            nombre,color = CATEGORIAS.get(clase,('Desconocido',(255,255,255)))
            texto = f'{nombre} {conf*100:.0f}%' 
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            (w,h),_ = cv2.getTextSize(texto,cv2.FONT_HERSHEY_SIMPLEX,.55,2)
            x = max(0,min(x1,frame.shape[1]-w-10))
            y = max(h+10,y1)
            cv2.rectangle(frame,(x,y-h-10),(x+w+10,y),(0,0,0),-1)
            cv2.rectangle(frame,(x,y-h-10),(x+w+10,y),color,1)
            cv2.putText(frame,texto,(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)

    @staticmethod
    def seguir(gris0, gris1, cajas):
        # Flujo optico local: actualiza las cajas sin ejecutar YOLO.
        if gris0 is None or gris0.shape != gris1.shape:
            return []
        if gris0 is gris1:
            return cajas
        alto, ancho = gris1.shape
        nuevas = []
        for (x1,y1,x2,y2), clase, conf in cajas:
            x1,y1 = max(0,x1),max(0,y1)
            x2,y2 = min(ancho,x2),min(alto,y2)
            if x2-x1 < 8 or y2-y1 < 8:
                continue
            roi = gris0[y1:y2,x1:x2]
            puntos = cv2.goodFeaturesToTrack(roi, maxCorners=35, qualityLevel=.015, minDistance=5)
            if puntos is None or len(puntos)<4:
                continue
            puntos += np.array([[[x1,y1]]],dtype=np.float32)
            q, st, _ = cv2.calcOpticalFlowPyrLK(gris0,gris1,puntos,None,winSize=(31,31),maxLevel=3)
            if q is None or st is None:
                continue
            back, sb, _ = cv2.calcOpticalFlowPyrLK(gris1,gris0,q,None,winSize=(31,31),maxLevel=3)
            if back is None or sb is None:
                continue
            validos = (st.ravel()==1)&(sb.ravel()==1)&(np.linalg.norm((back-puntos).reshape(-1,2),axis=1)<2.5)
            a,b = puntos.reshape(-1,2)[validos],q.reshape(-1,2)[validos]
            if len(a)<4:
                continue
            delta = np.median(b-a,axis=0)
            coherentes = np.linalg.norm(b-a-delta,axis=1)<max(5,.08*max(x2-x1,y2-y1))
            if np.count_nonzero(coherentes)<4:
                continue
            dx,dy = np.median((b-a)[coherentes],axis=0)
            caja = (max(0,round(x1+dx)),max(0,round(y1+dy)),min(ancho-1,round(x2+dx)),min(alto-1,round(y2+dy)))
            if caja[2]-caja[0]>8 and caja[3]-caja[1]>8:
                nuevas.append((caja,clase,conf))
        return nuevas

    def actualizar(self):
        if hasattr(self,'estado'):
            s = self.sesion
            if s:
                with s.lock:
                    frame,resultado,error,seq = s.frame,s.resultado,s.error,s.seq
                    if error: s.error = None
                if error:
                    self.detener()
                    messagebox.showerror('Error',error)
                elif not s.stop.is_set():
                    estado = 'Preparando cámara y modelo...'
                    cuenta = 'Residuos detectados: 0'
                    resumen = {}
                    if frame is not None:
                        frame = frame.copy()
                        estado = 'Escaneando...'
                        gris = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                        if resultado is not None:
                            cajas,instante,fin,duracion,seq_ia,gris_ia = resultado
                            edad = time.monotonic()-instante
                            if edad <= 2.0:
                                if seq_ia != self.seq_resultado:
                                    self.tracks = cajas if seq_ia == seq else self.seguir(gris_ia,gris,cajas)
                                    self.seq_resultado = seq_ia
                                elif seq != self.seq_video:
                                    self.tracks = self.seguir(self.gris_anterior,gris,self.tracks)
                                self.dibujar(frame,self.tracks)
                                cuenta = f'Residuos detectados: {len(self.tracks)}'
                                for _, clase, _ in self.tracks:
                                    resumen[clase] = resumen.get(clase,0)+1
                            else:
                                self.tracks = []
                            estado = f'{s.modo}: seguimiento  |  IA principal: {duracion:.2f} s'
                        self.gris_anterior = gris
                        self.seq_video = seq
                        img = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                        img.thumbnail((max(1,round(VW*self.escala)),max(1,round(VH*self.escala))),Image.Resampling.BILINEAR)
                        self.foto_video = ImageTk.PhotoImage(img)
                        self.canvas.itemconfigure(self.video,image=self.foto_video)
                        self.canvas.itemconfigure(self.aviso,state='hidden')
                    self.canvas.itemconfigure(self.estado,text=estado)
                    self.canvas.itemconfigure(self.contador,text=cuenta)
                    self.actualizar_contenedores(resumen)
        self.root.after(33,self.actualizar)

    def detener(self):
        if self.sesion: self.sesion.stop.set()
        self.selector.configure(state="normal")
        if hasattr(self,'video'):
            self.canvas.itemconfigure(self.video,image='')
            self.canvas.itemconfigure(self.aviso,state='normal')
            self.canvas.itemconfigure(self.estado,text='Cámara desactivada')
            self.canvas.itemconfigure(self.contador,text='Residuos detectados: 0')
        self.foto_video = None
        self.actualizar_contenedores({})

    def cerrar(self):
        self.detener()
        self.root.destroy()

if __name__ == '__main__':
    root = tk.Tk()
    try:
        app = Aplicacion(root)
    except Exception as e:
        messagebox.showerror('Error al iniciar',str(e))
        root.destroy()
    else:
        root.mainloop()
