"""Render publication figures from the actual constructed model metadata."""

from pathlib import Path


def render_model_figures(details: dict, directory: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.switch_backend("Agg")
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})

    def box(ax, x, y, width, height, title, caption, fill):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.01",
                linewidth=1.1,
                edgecolor="#385061",
                facecolor=fill,
            )
        )
        ax.text(x, y + height * 0.18, title, weight="bold", ha="center", va="center")
        ax.text(
            x, y - height * 0.19, caption, ha="center", va="center", fontsize=9, color="#344054"
        )

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate(
            "", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "->", "lw": 1.15, "color": "#385061"}
        )

    def canvas(title, size):
        fig, ax = plt.subplots(figsize=size)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=title)
        ax.title.set_weight("bold")
        ax.axis("off")
        return fig, ax

    def save(fig, name, note):
        fig.text(0.06, 0.035, note, color="#344054", fontsize=9)
        fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(
            directory / f"{name}.pdf",
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)

    layers = details["layers"]
    fig, ax = canvas("Shared HTTP request CNN", (7, 9.5))
    distance = 0.9 / len(layers)
    height = distance * 0.70
    for index, layer in enumerate(layers):
        y = 0.95 - distance * index
        size = " × ".join(str(dim) for dim in layer["output_shape"][1:])
        descriptor = f"{size}   |   {layer['parameters']:,} parameters"
        box(
            ax,
            0.5,
            y,
            0.66,
            height,
            layer["display"],
            descriptor,
            "#e6f4f3" if layer["parameters"] else "#edf1f7",
        )
        if index < len(layers) - 1:
            arrow(ax, 0.5, y - height / 2, 0.5, y - distance + height / 2)
    save(
        fig,
        "architecture",
        "Output dimensions omit the batch axis. Counts come from the Keras model.",
    )

    fig, ax = canvas("Controlled encoder comparison", (10, 5))
    box(
        ax,
        0.5,
        0.86,
        0.50,
        0.14,
        "Frozen development requests",
        "Same partition and sample ordinals",
        "#edf1f7",
    )
    box(
        ax,
        0.25,
        0.61,
        0.40,
        0.15,
        "Track A · Dictionary",
        "33,999 known terms + shared OOV",
        "#e6f4f3",
    )
    box(
        ax,
        0.75,
        0.61,
        0.40,
        0.15,
        "Track D · Full feature hashing",
        "34,000 positions · methodological extension",
        "#f9eee8",
    )
    box(
        ax,
        0.50,
        0.36,
        0.54,
        0.14,
        "Bounded binary float32 batches",
        "Same 200 × 170 × 1 shape",
        "#edf1f7",
    )
    box(
        ax,
        0.50,
        0.13,
        0.54,
        0.14,
        "Shared CNN architecture",
        "Matched initialization and training settings",
        "#e6f4f3",
    )
    for x in (0.25, 0.75):
        arrow(ax, 0.50, 0.78, x, 0.69)
        arrow(ax, x, 0.53, 0.50, 0.43)
    arrow(ax, 0.5, 0.28, 0.5, 0.21)
    save(
        fig,
        "data_flow",
        "The model receives matrices only. Labels are paired separately for training.",
    )
