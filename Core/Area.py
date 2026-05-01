import cv2
import numpy as np

class Area():
    def __init__(self, xInicial, yInicial, ancho, alto):
        self.xInicial = xInicial
        self.yInicial = yInicial
        self.ancho = ancho
        self.alto = alto

    def _asegurar_canal_alfa(self, seccion):
        # Si la imagen no tiene canal alpha (transparencia), se lo agregamos
        if seccion.shape[2] == 3:
            seccion = cv2.cvtColor(seccion, cv2.COLOR_BGR2BGRA)
        return seccion

    def refinarPorColor(self, seccion, tolerancia=(0, 0, 0), punto_semilla=(0,0)):
        """
        Refinamiento de color mediante floodFill (crecimiento de región por semilla).
        Los pixeles conectados al punto_semilla con un color similar se vuelve transparente.
        Args:
            seccion: imagen a refinar (BGR o BGRA).
            tolerancia: tupla (tolerancia_bajo, tolerancia_alto) para el rango de colores a incluir.
            punto_semilla: coordenada (x, y) dentro de la sección que sirve como semilla para el crecimiento.
        Returns:
            seccion refinada con canal alfa (BGRA) donde el fondo es transparente.
        """
        seccion = self._asegurar_canal_alfa(seccion)
        
        # Crear copia de la imagen en BGR para operaciones de floodFill (ignora alpha transitorio)
        bgr = cv2.cvtColor(seccion, cv2.COLOR_BGRA2BGR)
        h, w = bgr.shape[:2]
        mascara = np.zeros((h + 2, w + 2), np.uint8)
        
        # Aplicamos Region Growing (FloodFill)
        # Rellena todo de negro (0) en la máscara donde se cumpla la condición del color
        cv2.floodFill(bgr, mascara, punto_semilla, (255, 255, 255), tolerancia, tolerancia, cv2.FLOODFILL_MASK_ONLY)
        
        # La máscara resultante tiene tamaño h+2, w+2. Quitamos los bordes extra
        mascara = mascara[1:-1, 1:-1]
        
        # Los lugares rellenados en la máscara los volvemos transparentes en la sección
        seccion[mascara == 1, 3] = 0
        return seccion

    def refinarPorBorde(self, seccion, bandera=0):
        """
        Refinamiento por bordes utilizando el algoritmo de Canny. 
         - Se suaviza la imagen mediante un filtro Gaussiano
         - Se detectan los bordes con el operador Canny
         - Se aplica operatoria morfológica para cerrar los contornos y una dilatación
         - Se encuentra el contorno más grande para crear una máscara de silueta
        Args:
            seccion: imagen a refinar (BGR o BGRA).
            bandera: 0 para mantener el contorno principal, 1 para mantener el fondo.
        Returns:
            seccion refinada con canal alfa (BGRA) donde el fondo es transparente.
        """
        seccion = self._asegurar_canal_alfa(seccion)
        img_gray = cv2.cvtColor(seccion, cv2.COLOR_BGRA2GRAY)
        
        # Suavizar la imagen para reducir texturas internas y ruido
        img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
        
        # Detectar bordes con Canny
        bordes = cv2.Canny(img_blur, 50, 150)
        
        # Operatoria morfológica para conectar bordes rotos y formar una silueta cerrada
        kernel = np.ones((5,5), np.uint8)
        bordes_cerrados = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, kernel)
        bordes_cerrados = cv2.dilate(bordes_cerrados, kernel, iterations=1)
        
        # Encontrar contornos externos (la silueta principal)
        contornos, _ = cv2.findContours(bordes_cerrados, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        mascara = np.zeros_like(img_gray)
        # Dibujar y rellenar solo el contorno más grande para evitar basura del fondo
        if contornos:
            contorno_mayor = max(contornos, key=cv2.contourArea)
            cv2.drawContours(mascara, [contorno_mayor], -1, (255), thickness=cv2.FILLED)
        
        if bandera == 0:
            # Los puntos fuera del contorno se vuelven transparentes
            seccion[mascara == 0, 3] = 0
        else:
            # Los puntos dentro del contorno se vuelven transparentes
            seccion[mascara == 255, 3] = 0
            
        return seccion
    
    def refinarPorMascara(self, seccion, mascara_binaria):
        """
        Refinamiento de la imagen mediante una máscara binaria (blanco y negro) ya sea manual o automática. 
        Se asegura que la mascara coincida con la sección definida; 
        
        """
        seccion = self._asegurar_canal_alfa(seccion)
        
        # Redimensionar la mascara para que coincida con la seccion si es de otro tamaño
        if mascara_binaria.shape[:2] != seccion.shape[:2]:
            mascara_binaria = cv2.resize(mascara_binaria, (seccion.shape[1], seccion.shape[0]))
            
        # Si la máscara está en escala de grises o a color, convertir a binaria pura (0 y 255)
        if len(mascara_binaria.shape) == 3:
            mascara_binaria = cv2.cvtColor(mascara_binaria, cv2.COLOR_BGR2GRAY)
            
        _, mascara_binaria = cv2.threshold(mascara_binaria, 127, 255, cv2.THRESH_BINARY)
        
        # Todo lo que en la máscara sea 0 (negro), se hace transparente
        seccion[mascara_binaria == 0, 3] = 0
        
        return seccion
