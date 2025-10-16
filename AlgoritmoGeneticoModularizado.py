import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

d = 2
bits_per_var = 8
lower, upper = -5.12, 5.12
L = d * bits_per_var                     
rng = np.random.default_rng(42)          

def encode_real_to_bits(x):
    bits = []
    for i in range(d):
        xi = np.clip(x[i], lower, upper)
        max_int = (1 << bits_per_var) - 1
        val = int(round((xi - lower) * max_int / (upper - lower)))
        b = [(val >> k) & 1 for k in range(bits_per_var - 1, -1, -1)]
        bits.extend(b)
    return np.array(bits, dtype=np.uint8)

def decode_bits_to_real(bits):
    xs = []
    for i in range(d):
        start = i * bits_per_var
        end = start + bits_per_var
        sub = bits[start:end]
        val = 0
        for bit in sub:
            val = (val << 1) | int(bit)
        max_int = (1 << bits_per_var) - 1
        xi = lower + (upper - lower) * val / max_int
        xs.append(xi)
    return np.array(xs, dtype=float)

def sphere(x):                # f(x) = x1^2 + x2^2
    return float(np.sum(x**2))

def fitness(individual_bits): 
    return sphere(decode_bits_to_real(individual_bits))

def random_population(n):
    return rng.integers(0, 2, size=(n, L), dtype=np.uint8)

def tournament_selection(pop, k=3):
    idx = rng.integers(0, len(pop), size=k)
    cand = pop[idx]
    objs = np.array([fitness(c) for c in cand])
    return cand[np.argmin(objs)]   

def single_point_crossover(p1, p2, pc=0.9):
    if rng.random() < pc:
        point = rng.integers(1, L)  
        c1 = np.concatenate([p1[:point], p2[point:]])
        c2 = np.concatenate([p2[:point], p1[point:]])
        return c1, c2, point
    else:
        return p1.copy(), p2.copy(), None

def mutate(bits, pm=None):
    if pm is None:
        pm = 1.0 / L            
    mask = rng.random(L) < pm
    return bits ^ mask.astype(np.uint8), int(mask.sum())

def run_ga(pop_size=50, generations=200, k_tournament=3,
           pc=0.9, pm=None, early_stop_no_improve=30):

    pop = random_population(pop_size)
    history = []
    best_bits, best_obj = None, np.inf
    no_imp = 0

    for g in range(generations):
        objs = np.array([fitness(ind) for ind in pop])
        g_best_idx = np.argmin(objs)
        g_best_bits = pop[g_best_idx].copy()
        g_best_x = decode_bits_to_real(g_best_bits)
        g_best_obj = objs[g_best_idx]

        # Elitismo y registro
        if g_best_obj + 1e-12 < best_obj:
            best_obj, best_bits, no_imp = g_best_obj, g_best_bits.copy(), 0
        else:
            no_imp += 1

        history.append({
            "Generación": g,
            "Mejor_fx": g_best_obj,
            "Mejor_x1": g_best_x[0],
            "Mejor_x2": g_best_x[1],
            "Promedio_fx": float(objs.mean()),
            "Peor_fx": float(objs.max())
        })

        if no_imp >= early_stop_no_improve:
            break

        new_pop = [g_best_bits.copy()]      # elitismo
        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, k=k_tournament)
            p2 = tournament_selection(pop, k=k_tournament)
            c1, c2, _ = single_point_crossover(p1, p2, pc=pc)
            c1, _ = mutate(c1, pm=pm)
            if len(new_pop) < pop_size: new_pop.append(c1)
            if len(new_pop) < pop_size:
                c2, _ = mutate(c2, pm=pm)
                new_pop.append(c2)
        pop = np.array(new_pop, dtype=np.uint8)

    best_x = decode_bits_to_real(best_bits)
    return best_x, best_obj, pd.DataFrame(history), pop

best_x, best_fx, history_df, final_pop = run_ga()
print("Mejor x:", best_x, "Mejor f(x):", best_fx)
