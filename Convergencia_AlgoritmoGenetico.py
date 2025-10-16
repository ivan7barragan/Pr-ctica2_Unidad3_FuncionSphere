import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if 'history_df' not in globals():
    history_df = pd.DataFrame({
        'Generación': np.arange(0, 37),
        'Mejor_fx':   [1.0, 0.04, 0.004, 0.004, 0.004, 0.004] +
                      [0.0008062868] * 31
    })


plt.figure()
plt.plot(history_df['Generación'], history_df['Mejor_fx'])
plt.title('Convergencia del AG (mejor f(x) por generación)')
plt.xlabel('Generación')
plt.ylabel('f(x)')
plt.yscale('log')        
plt.grid(True, which='both')
plt.show()
