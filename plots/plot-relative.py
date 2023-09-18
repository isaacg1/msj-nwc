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
        if line[0] != "0" and previous == True:
            previous = False
            data_sets.append(current_dataset)
            current_dataset = []
        elif line[0] == "0":
            to_append = [float(i) for i in line.strip().split(";")][:2]
            current_dataset.append(to_append)
            previous = True
    data_sets.append(current_dataset)
groups = [
    (0.7168141592920354, 1.160819171430809, 3, "green"),
    (0.7426255836800787, 1.3407306506345755, 20, "purple"),
    (0.5412908340061939, 1.3271131264666494, 4, "red"),
    (0.5410539156231272, 2.849858138651129, 10, "blue"),
]
plt.figure(figsize=(8, 3))
for i, (lstar, numerator, kind, color1) in enumerate(groups):
    data = data_sets[i]
    rhos = [row[0] for row in data]
    numbers = [row[1] for row in data]
    lambdas = [rho * lstar for rho in rhos]
    responses = [number / l for (number, l) in zip(numbers, lambdas)]
    plt.xlabel("Load $\\lambda/\\lambda^*$")
    plt.xlim(0,1)
    plt.ylim(-25,25)
    plt.ylabel("Relative error $E([T^{pred}] - E[T])/E[T]$")
    predicted_responses = [1 / lstar * numerator / (1 - rho) for rho in rhos]
    relative_errors = [100 * (pred - resp)/resp for (resp, pred) in zip(responses, predicted_responses)]
    plt.plot(
        rhos,
        relative_errors,
        label=("$k={}$".format(kind)),
        color=color1,
    )
plt.plot(rhos, [0 for _ in rhos], label="0 error", color="black")
plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter())
filename = "response-relative-error.eps"
plt.legend()
plt.savefig(filename, bbox_inches="tight")
plt.clf()
