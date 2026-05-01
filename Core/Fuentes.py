import cv2
import numpy as np
from Core.Color import Color

class Fuentes():
    def __init__(self,ruta_imagen, area, posicion_inicial, posicion_final, numero_imagenes=24):
        self.ruta_imagen= ruta_imagen
        self.area = area
        self.posicion_inicial = posicion_inicial
        self.posicion_final = posicion_final
        self.numero_imagenes=numero_imagenes
        self.imagen = self.leer_imagen()

    def leer_imagen(self):
        imagen = cv2.imread(self.ruta_imagen)
        if imagen is None:
            print("La imagen no existe")
            return None
        return imagen

    def seleccionar_area(self, tipo_refinamiento, mascara_binaria=None):
        """
        Extrae la sección deseada de la imagen y aplica el refinamiento seleccionado.
        Refinamiento por color: utiliza floodFill para eliminar el fondo basado en una semilla y tolerancia de color.
        Refinamiento por bordes: utiliza Canny para detectar bordes y luego encuentra el contorno más grande para crear una máscara de silueta.
        Refinamiento por mascara binaria: utiliza una máscara externa (manual o automática) para definir qué partes de la sección se vuelven transparentes.
        Args:
            tipo_refinamiento (int): 0 para color, 1 para bordes, 2 para mascara binaria.
            mascara_binaria (numpy array): Imagen en escala de grises que define la máscara para el refinamiento por mascara binaria.
        Returns:
            seccion refinada con canal alfa (BGRA) donde el fondo es transparente.
        """
        
        seccion = self.imagen[self.area.yInicial:self.area.yInicial + self.area.alto, self.area.xInicial:self.area.xInicial + self.area.ancho]
        
        if tipo_refinamiento == 0: # refinamiento por color
            print("Refinando por color ...")
            # Semilla en (5,5) para asegurar caer en asfalto, y tolerancia de 50 para absorber la textura del pavimento
            seccion = self.area.refinarPorColor(seccion.copy(), tolerancia=(5, 5, 5), punto_semilla=(5, 5))
        
        if tipo_refinamiento == 1: # refinamiento por bordes
            print("Refinando por bordes ...")
            seccion = self.area.refinarPorBorde(seccion.copy(), bandera=0)
                                                                                                                
        if tipo_refinamiento == 2: # refinamiento por mascara binaria
            if mascara_binaria is not None:
                # Se utiliza la mascara manual. Se pasa a refinar la sección con la mascara dada (donde la mascara es blanca se vuelve transparente)
                print("Refinando por mascara binaria manual ...")
                seccion = self.area.refinarPorMascara(seccion.copy(), mascara_binaria=mascara_binaria)
            else:
                # Se genera una mascara automática a partir de un umbral en escala de grises.
                print("Refinando por mascara binaria automática ...")
                seccion_gray = cv2.cvtColor(seccion, cv2.COLOR_BGR2GRAY)
                _, mascara = cv2.threshold(seccion_gray, 120, 255, cv2.THRESH_BINARY)
                seccion = self.area.refinarPorMascara(seccion.copy(), mascara_binaria=mascara)
            
        return seccion

    def calcular_tabla_posiciones(self):
        """
        Precalcula la trayectoria de la animación. Esta es la 'Tabla de Caché de Posiciones'.
        Returns:
            lista de tuplas [(x1, y1), (x2, y2), ..., (xn, yn)] con las posiciones para cada frame.
        """
        tabla_posiciones = []
        # Evitamos divisiones por cero si numero_imagenes es 1
        pasos = max(1, self.numero_imagenes - 1)
        dx = (self.posicion_final.posX - self.posicion_inicial.posX) / pasos
        dy = (self.posicion_final.posY - self.posicion_inicial.posY) / pasos

        for i in range(self.numero_imagenes):
            x = int(self.posicion_inicial.posX + dx * i)
            y = int(self.posicion_inicial.posY + dy * i)
            tabla_posiciones.append((x, y))
            
        return tabla_posiciones

    def generar_fuentes(self, tipo_refinamiento, mascara_binaria=None):
        """
        Genera las imagenes desplazadas del objeto deseado utilizando el área seleccionada y el tipo de refinamiento.
         - Precalcula la sección refinada (sprite) UNA SOLA VEZ para evitar procesamientos repetitivos.
         - Precalcula la tabla de posiciones para la animación.
         - Renderiza cada frame aplicando alpha blending para mantener la transparencia del fondo.
         - Guarda cada frame como una imagen individual en la carpeta de salida.
        """                                                           
        if self.imagen is None:
            return

        # Extraer y refinar el "Sprite" (coche) UNA SOLA VEZ antes del bucle.
        print("Precalculando extracción y refinamiento de la sección...")
        sprite_cache = self.seleccionar_area(tipo_refinamiento, mascara_binaria)
        
        # Precalculamos el camino de la animación
        print("Generando tabla de posiciones [X, Y]...")
        tabla_posiciones = self.calcular_tabla_posiciones()

        # Renderizamos cada frame utilizando la sección refinada (sprite) y la tabla de posiciones precalculada.
        for i, (nueva_posicion_x, nueva_posicion_y) in enumerate(tabla_posiciones):
            imagen_modificada = self.imagen.copy()

            # Calculamos el área efectiva contra el sprite guardado en caché
            alto_efectivo = min(sprite_cache.shape[0], imagen_modificada.shape[0] - nueva_posicion_y)
            ancho_efectivo = min(sprite_cache.shape[1], imagen_modificada.shape[1] - nueva_posicion_x)

            if alto_efectivo <= 0 or ancho_efectivo <= 0:
                print(f"Advertencia: En el frame {i+1} la sección desplazada está fuera de límites.")
                continue

            # Tomamos la porción del sprite (en cache) que sí cabe en el mapa
            seccion_para_insertar = sprite_cache[:alto_efectivo, :ancho_efectivo]

            # Alpha Blending (Mezcla de colores y transparencia)
            if seccion_para_insertar.shape[2] == 4:
                bgr_seccion = seccion_para_insertar[:, :, :3]
                alpha_seccion = seccion_para_insertar[:, :, 3] / 255.0
                
                alpha_3d = np.stack([alpha_seccion] * 3, axis=2)

                roi_fondo = imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                              nueva_posicion_x:nueva_posicion_x + ancho_efectivo]

                mezcla = (bgr_seccion * alpha_3d + roi_fondo * (1.0 - alpha_3d)).astype(np.uint8)

                imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                  nueva_posicion_x:nueva_posicion_x + ancho_efectivo] = mezcla
            else:
                imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                  nueva_posicion_x:nueva_posicion_x + ancho_efectivo] = seccion_para_insertar

            cv2.imwrite(f'imagenes_salida/imagen_desplazada_{i + 1:02d}.jpg', imagen_modificada)
            print(f"Renderizando frame {i + 1}/{self.numero_imagenes} procesado en [X:{nueva_posicion_x}, Y:{nueva_posicion_y}]")

