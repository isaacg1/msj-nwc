import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
filename = 'simulation-constant-fraction.csv'
outnames = ['original-sim.eps', 'equal-area-sim.eps', '1nd-sim.eps', 'three-classes-sim.eps']
datas = []
metas = [[]]
with open(filename) as f:
    for line in f:
        if not line: continue
        if line[0] == 'a':
            metas[-1].append(line)
            datas.append([])
            metas.append([])
        elif line[0] in '0123456789':
            datas[-1].append([float(f) for f in line.strip().split(';') if f])
        else:
            metas[-1].append(line)
for (i, data) in enumerate(datas):
    plt.figure(figsize=(5, 3))
    N = len(data[0])
    plt.rcParams["axes.prop_cycle"] = plt.cycler("color", plt.cm.plasma(np.linspace(0,1,N)))
    alphas = [row[0] for row in data]
    for col in range(1, len(data[0])):
        labels = [float(f) for f in metas[i][-1].strip().split(";")[1:] if f]
        mean_num = [row[col] for row in data]
        plt.plot(alphas, mean_num, label="{}% Capacity".format(int(labels[col-1]*100)))
    plt.ylabel("$E[N]$")
    plt.xlabel("$\\alpha$")
    plt.ylim((0, 100))
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.savefig(outnames[i], bbox_inches="tight")

