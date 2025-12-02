"""
U1 - Sistema de Detección y Tracking de Vehículos
Componentes:
1. Preprocesamiento adaptativo (CLAHE + Gamma)
2. Detección con YOLOv8
3. Tracking con filtro de Kalman (con predicción activa)
4. Salida estructurada para U2
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import time
import json

# PREPROCESAMIENTO DE IMAGEN

class ImagePreprocessor:
    """Mejora la calidad de imagen para condiciones adversas"""
    
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    
    def analizar_histograma(self, img):
        """Detecta si la imagen está muy oscura o muy clara"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        
        if mean_brightness < 80:
            return "oscuro"
        elif mean_brightness > 170:
            return "claro"
        else:
            return "normal"
    
    def mejorar_iluminacion(self, img):
        """Aplica CLAHE en canal Y de YCrCb"""
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y_clahe = self.clahe.apply(y)
        ycrcb_mejorado = cv2.merge((y_clahe, cr, cb))
        return cv2.cvtColor(ycrcb_mejorado, cv2.COLOR_YCrCb2BGR)
    
    def correccion_gamma(self, img, gamma=1.2):
        """Ajusta el brillo global de la imagen"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 
                         for i in range(256)]).astype("uint8")
        return cv2.LUT(img, table)
    
    def procesar(self, frame):
        """Pipeline completo de preprocesamiento"""
        condicion = self.analizar_histograma(frame)
        
        if condicion == "oscuro":
            frame = self.mejorar_iluminacion(frame)
            frame = self.correccion_gamma(frame, gamma=0.8)
        elif condicion == "claro":
            frame = self.correccion_gamma(frame, gamma=1.4)
        else:
            frame = self.mejorar_iluminacion(frame)
        
        return frame


# TRACKING CON FILTRO DE KALMAN

class KalmanTracker:
    """Filtro de Kalman para tracking de vehículos y estimación de velocidad"""
    
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        
        # Matrices del filtro
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.1
        
        self.is_initialized = False
    
    def predict(self):
        """Predice el siguiente estado"""
        return self.kf.predict()
    
    def update(self, x, y):
        """Actualiza el filtro con una nueva medición"""
        measurement = np.array([[x], [y]], dtype=np.float32)
        if not self.is_initialized:
            self.kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
            self.is_initialized = True
        self.kf.correct(measurement)
        return self.kf.statePost
    
    def get_velocity(self):
        """Obtiene la velocidad actual (vx, vy)"""
        return float(self.kf.statePost[2]), float(self.kf.statePost[3])


#  SISTEMA PRINCIPAL DE DETECCIÓN Y TRACKING

class VehicleDetectionSystem:
    """Sistema completo U1: Detección + Tracking"""
    
    def __init__(self, model_path="yolov8s.pt", conf_threshold=0.5):
        print("🔄 Cargando modelo YOLOv8...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.preprocessor = ImagePreprocessor()
        self.trackers = {}
        self.next_id = 0
        self.max_disappeared = 30
        self.disappeared = defaultdict(int)
        self.vehicle_classes = ['car', 'truck', 'bus', 'motorcycle']
        print("✅ Sistema inicializado\n")
    
    def _calcular_distancia(self, box1, box2):
        """Distancia entre centros"""
        x1, y1 = (box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2
        x2, y2 = (box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2
        return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    def _asignar_ids(self, detecciones_actuales):
        """Asigna IDs persistentes usando distancia euclidiana"""
        if len(self.trackers) == 0:
            for det in detecciones_actuales:
                self.trackers[self.next_id] = {
                    'kalman': KalmanTracker(),
                    'box': det['box'],
                    'clase': det['clase']
                }
                det['id'] = self.next_id
                self.next_id += 1
            return detecciones_actuales
        
        detecciones_con_id = []
        ids_usados = set()
        
        for det in detecciones_actuales:
            mejor_id = None
            menor_distancia = float('inf')
            
            for track_id, tracker_data in self.trackers.items():
                if track_id in ids_usados:
                    continue
                distancia = self._calcular_distancia(det['box'], tracker_data['box'])
                if distancia < menor_distancia and distancia < 100:
                    menor_distancia = distancia
                    mejor_id = track_id
            
            if mejor_id is not None:
                det['id'] = mejor_id
                ids_usados.add(mejor_id)
                self.trackers[mejor_id]['box'] = det['box']
                self.disappeared[mejor_id] = 0
            else:
                det['id'] = self.next_id
                self.trackers[self.next_id] = {
                    'kalman': KalmanTracker(),
                    'box': det['box'],
                    'clase': det['clase']
                }
                ids_usados.add(self.next_id)
                self.next_id += 1
            
            detecciones_con_id.append(det)
        
        for track_id in list(self.trackers.keys()):
            if track_id not in ids_usados:
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    del self.trackers[track_id]
                    del self.disappeared[track_id]
        
        return detecciones_con_id
    
    def detectar_vehiculos(self, frame):
        """Detecta vehículos y actualiza Kalman con predicción"""
        frame_mejorado = self.preprocessor.procesar(frame)
        results = self.model.predict(frame_mejorado, conf=self.conf_threshold, verbose=False)
        
        detecciones = []
        for result in results:
            for box in result.boxes:
                clase_id = int(box.cls[0])
                clase_nombre = self.model.names[clase_id]
                if clase_nombre in self.vehicle_classes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    detecciones.append({
                        'box': [float(x1), float(y1), float(x2), float(y2)],
                        'clase': clase_nombre,
                        'confianza': conf
                    })
        
        detecciones = self._asignar_ids(detecciones)
        
        for det in detecciones:
            vehicle_id = det['id']
            x1, y1, x2, y2 = det['box']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            
            kalman = self.trackers[vehicle_id]['kalman']
            kalman.predict()              
            kalman.update(cx, cy)
            vx, vy = kalman.get_velocity()
            det['velocidad'] = (vx, vy)
        
        return detecciones, frame_mejorado
    
    def dibujar_detecciones(self, frame, detecciones):
        """Dibuja las detecciones"""
        for det in detecciones:
            x1, y1, x2, y2 = [int(v) for v in det['box']]
            vx, vy = det['velocidad']
            color = (0, 255, 0) if det['clase'] == 'car' else (255, 0, 0)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            texto = f"ID:{det['id']} {det['clase']} {det['confianza']:.2f}"
            cv2.putText(frame, texto, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            cv2.arrowedLine(frame, (cx, cy),
                            (int(cx + vx * 10), int(cy + vy * 10)),
                            (0, 255, 255), 2, tipLength=0.3)
        return frame
    
    def procesar_video(self, video_path, output_path=None, mostrar=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error al abrir {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"📹 Video: {width}x{height} @ {fps}fps, {total_frames} frames\n")
        
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        datos_u2 = []
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            detecciones, frame_proc = self.detectar_vehiculos(frame)
            timestamp = frame_count / fps
            
            for det in detecciones:
                datos_u2.append({
                    'frame': frame_count,
                    'timestamp': timestamp,
                    'id': det['id'],
                    'clase': det['clase'],
                    'x': (det['box'][0] + det['box'][2]) / 2,
                    'y': (det['box'][1] + det['box'][3]) / 2,
                    'vx': det['velocidad'][0],
                    'vy': det['velocidad'][1],
                    'confianza': det['confianza']
                })
            
            frame_output = self.dibujar_detecciones(frame_proc.copy(), detecciones)
            cv2.putText(frame_output, f"Frame: {frame_count}/{total_frames} | Vehiculos: {len(detecciones)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if writer:
                writer.write(frame_output)
            
            if mostrar:
                cv2.imshow('U1 - Deteccion y Tracking', frame_output)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("⏸️ Detenido por usuario")
                    break
        
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        elapsed = time.time() - start_time
        print(f"\n✅ Procesamiento completado en {elapsed:.1f}s")
        print(f"📊 Total detecciones: {len(datos_u2)}")
        
        return datos_u2




if __name__ == "__main__":
    sistema = VehicleDetectionSystem(
        model_path="yolov8s.pt",
        conf_threshold=0.5
    )
    
    VIDEO_INPUT = "a.mp4"
    VIDEO_OUTPUT = "output_u1.mp4"
    
    datos_salida = sistema.procesar_video(
        video_path=VIDEO_INPUT,
        output_path=VIDEO_OUTPUT,
        mostrar=True
    )
    
    with open('datos_u2.json', 'w') as f:
        json.dump(datos_salida, f, indent=2)
    
    print("\n📁 Datos guardados en 'datos_u2.json'")
    print("🎬 Video procesado guardado en:", VIDEO_OUTPUT)
