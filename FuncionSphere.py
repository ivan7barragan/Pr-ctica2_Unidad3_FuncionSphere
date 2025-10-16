import numpy as np
import matplotlib.pyplot as plt

lower, upper = -5.12, 5.12

best_x = np.array([-0.02007843, -0.02007843], dtype=float)

xs = np.linspace(lower, upper, 200)
ys = np.linspace(lower, upper, 200)
XX, YY = np.meshgrid(xs, ys)
ZZ = XX**2 + YY**2  # esfera: x1^2 + x2^2


plt.figure()
cs = plt.contour(XX, YY, ZZ, levels=20)
plt.clabel(cs, inline=True, fontsize=8)
plt.scatter([best_x[0]], [best_x[1]], marker='x', s=80)
plt.title('Contornos de la función esfera y mejor punto encontrado')
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()