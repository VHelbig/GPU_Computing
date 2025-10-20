import matplotlib.pyplot as plt

sizes = []
times = []

filename="gpu_results"

with open(filename+".txt") as f:
    next(f)  # Skip header
    for line in f:
        parts = line.strip().split()
        if len(parts) != 3:
            continue
        size, time, _ = parts
        sizes.append(int(size))
        times.append(float(time))

plt.figure(figsize=(8, 5))
plt.plot(sizes, times, marker='o')
plt.xlabel('Matrix Size')
plt.ylabel('Time (ms)')
plt.title(filename)
plt.grid(True)
plt.tight_layout()
plt.savefig(filename+"_plot.png")
# plt.show()  # No longer needed