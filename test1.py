from Core.Fuentes import Fuentes
from Core.Area import Area
from Core.Posicion2D import Posicion2D
import cv2

# imagen de autos de carreras (auto blanco con naranja)
x_inicial = 1135
y_inicial = 603
x_final = 294
y_final = 607
alto = 933 - 607
ancho = 1496 - 1135

# imagen de autos de carreras (auto azul oscuro)
# x_inicial = 1123 # y: 1410
# y_inicial = 1003
# x_final = 298
# y_final = 607
# alto = 1406 - 1003
# ancho = 1620 - 1123

mascara_binaria = cv2.imread("mascara_auto-naranja.png", cv2.IMREAD_GRAYSCALE)
fuentes = Fuentes("prueba_autos.jpg", Area(x_inicial, y_inicial, ancho, alto), Posicion2D(x_inicial, y_inicial), Posicion2D(x_final, y_final))
# 0: refinamiento por color
# 1: refinamiento por bordes
# 2: refinamiento por mascara binaria (manual o automática)
fuentes.generar_fuentes(1, mascara_binaria)

