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
                # Se utiliza la mascara manual
                print("Refinando por mascara binaria manual ...")
                seccion = self.area.refinarPorMascara(seccion.copy(), mascara_binaria=mascara_binaria)
            else:
                print("Refinando por mascara binaria automática ...")
                seccion_gray = cv2.cvtColor(seccion, cv2.COLOR_BGR2GRAY)
                _, mascara = cv2.threshold(seccion_gray, 120, 255, cv2.THRESH_BINARY)
                seccion = self.area.refinarPorMascara(seccion.copy(), mascara_binaria=mascara)
            
        return seccion

    def generar_fuentes(self, tipo_refinamiento, mascara_binaria=None):
        if self.imagen is None:
            return

        dx = (self.posicion_final.posX - self.posicion_inicial.posX) / (self.numero_imagenes - 1)
        dy = (self.posicion_final.posY - self.posicion_inicial.posY) / (self.numero_imagenes - 1)

        for i in range(self.numero_imagenes):
            imagen_modificada = self.imagen.copy()

            nueva_posicion_x = int(self.posicion_inicial.posX + dx * i)
            nueva_posicion_y = int(self.posicion_inicial.posY + dy * i)

            seccion_desplazada = self.seleccionar_area(tipo_refinamiento, mascara_binaria)

            # Calcular el área efectiva de la sección desplazada que puede ser insertada
            alto_efectivo = min(seccion_desplazada.shape[0], imagen_modificada.shape[0] - nueva_posicion_y)
            ancho_efectivo = min(seccion_desplazada.shape[1], imagen_modificada.shape[1] - nueva_posicion_x)

            if alto_efectivo <= 0 or ancho_efectivo <= 0:
                print("La sección desplazada está fuera de los límites de la imagen.")
                continue

            # Asegurarse de que solo se inserte la parte de la sección desplazada que encaja dentro de la imagen destino
            seccion_para_insertar = seccion_desplazada[:alto_efectivo, :ancho_efectivo]

            # Alpha Blending (Mezcla de colores y transparencia)
            if seccion_para_insertar.shape[2] == 4:
                # Separar el RGB (color) del A (transparencia) del personaje
                bgr_seccion = seccion_para_insertar[:, :, :3]
                alpha_seccion = seccion_para_insertar[:, :, 3] / 255.0 # Mapear canal Alpha entre 0.0 - 1.0
                
                # Para realizar operaciones de matrices nativas más rápido, apilamos la matriz alpha en 3 canales 
                # (uno para Blue, uno Green, otro para Red).
                alpha_3d = np.stack([alpha_seccion] * 3, axis=2)

                # Tomar la porción idéntica del fondo (ROI -> Region of Interest) de la imagen grandota y original
                roi_fondo = imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                              nueva_posicion_x:nueva_posicion_x + ancho_efectivo]

                # Aplicar fórmula de Blend: (Color del frente * Transparencia del frente) + (Color del fondo * (1 - Transparencia frente))
                mezcla = (bgr_seccion * alpha_3d + roi_fondo * (1.0 - alpha_3d)).astype(np.uint8)

                # Insertar la nueva caja mezclada encima de la original
                imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                  nueva_posicion_x:nueva_posicion_x + ancho_efectivo] = mezcla
            else:
                # Si la imagen recortada solo tiene 3 canales o ningún refinamiento (sin Canal Alpha), se incrusta normal y cuadrada
                imagen_modificada[nueva_posicion_y:nueva_posicion_y + alto_efectivo,
                                  nueva_posicion_x:nueva_posicion_x + ancho_efectivo] = seccion_para_insertar

            cv2.imwrite(f'imagenes_salida/imagen_desplazada_{i + 1:02d}.jpg', imagen_modificada)

