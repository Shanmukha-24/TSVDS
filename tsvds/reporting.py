from collections.abc import Mapping

import matplotlib.pyplot as plt


def show_summary_chart(counts: Mapping[str, int]) -> None:
    labels = sorted(counts)
    values = [counts[label] for label in labels]

    figure, axis = plt.subplots(figsize=(7, 4))
    if labels:
        bars = axis.bar(labels, values, color="#d9534f")
        axis.bar_label(bars, padding=3)
        axis.set_ylim(0, max(values) * 1.15 + 1)
    else:
        axis.text(0.5, 0.5, "No violations recorded", ha="center", va="center")
        axis.set_axis_off()

    axis.set_title("Red-light violations by vehicle class")
    axis.set_ylabel("Violations")
    axis.set_xlabel("Vehicle class")
    figure.tight_layout()
    plt.show()
