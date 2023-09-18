import sys
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

filename = sys.argv[1]
data_sets = []
previous = False
with open(filename) as f:
    count = 0
    current_dataset = []
    for line in f:
        if line[0] not in "0123456789" and previous == True:
            previous = False
            data_sets.append(current_dataset)
            current_dataset = []
        elif line[0] in "0123456789":
            to_append = [float(i) for i in line.strip().split(";")]
            current_dataset.append(to_append)
            previous = True
    data_sets.append(current_dataset)
plt.figure(figsize=(5, 3))
labels=["Varying $p_1$", "Varying $\\mu_1$"]
for i in [1,0]:
    data = data_sets[i]
    deltas = [row[1] for row in data]
    relative_errors = [100 * (row[3] - row[2])/row[2] for row in data]
    plt.plot(
        deltas,
        relative_errors,
        label=labels[i]
    )
plt.xlabel("Relative completions $\Delta(Y_d)$")
plt.ylabel("Relative error $E([T^{pred}] - E[T])/E[T]$")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
plt.legend()
filename = "delta-convergence.eps"
plt.savefig(filename, bbox_inches="tight")
plt.clf()
