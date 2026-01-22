import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
filenames = ['calculation-original-equal-area.csv', 'calculation-nod.csv']
outnames = [['original-calc-mu.eps', 'original-calc-delta.eps'], ['area-calc-mu.eps', 'area-calc-delta.eps'], ['nod-calc.eps']]
old_datas = []
for filename in filenames:
    with open(filename) as f:
        data = []
        for line in f:
            if not line: continue
            if line[0] in '0123456789':
                data[-1].append([float(f) for f in line.strip().split(';') if f])
            elif line[0] == 'a':
                data.append([])
        old_datas.append(data)

datas = [old_datas[0][::2], old_datas[0][1::2], old_datas[1]]
ns = [100, 1000, 10000, 100000]
norm_pow = [1, 2, 1]
labels = [["$\\mu/n$", "$E[\\Delta(Y_d)]/n$"], ["$\\mu/n^2$", "$E[\\Delta(Y_d)]/n^2$"], ["$\\mu/n$"]]
for (i, data) in enumerate(datas):
    alphas = [row[0] for row in data[0]]
    for col in range(1, len(data[0][0])):
        plt.figure(figsize=(5, 3))
        N = len(data)
        plt.rcParams["axes.prop_cycle"] = plt.cycler("color", plt.cm.plasma(np.linspace(0,0.9,N)))
        for dataset in range(len(data)):
            norm = ns[dataset] ** norm_pow[i]
            values = [row[col]/norm for row in data[dataset]]
            plt.plot(alphas, values, label="n={}".format(ns[dataset]))
        plt.xlabel("$\\alpha$")
        plt.ylabel(labels[i][col-1])
        plt.legend()
        plt.savefig(outnames[i][col-1], bbox_inches="tight")

