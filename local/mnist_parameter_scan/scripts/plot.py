"""Plot all physical scans and the matched-RMS analogue of Fig. 5."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

base = Path(__file__).resolve().parents[1] / "latent_dim_10"
out = base / "figures"
res = base / "results"
names = [
    "Gaussian blur",
    "Gaussian noise",
    "Ink intensity",
    "Stroke width",
    "Image scale",
    "Rotation",
    "Translation",
    "Shear",
]
labels = [
    "Blur SD (px)",
    "Noise SD",
    "Intensity change (%)",
    "Erosion  ←  blend  →  Dilation",
    "Scale change (%)",
    "Angle (degrees)",
    "Horizontal shift (px)",
    "Horizontal shear",
]
colors = ["#0072B2", "#C74521", "#00916B", "#8A56A7", "#BB7400", "#CE5483", "#334666", "#559920"]
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "axes.titlepad": 6,
    }
)


def style(ax):
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))


def save(fig, name):
    for ext, dpi in [("png", 300), ("pdf", 300), ("png", 112)]:
        fig.savefig(out / (name + ("_preview" if dpi == 112 else "") + "." + ext), dpi=dpi)
    plt.close(fig)


def plot_responses():
    out.mkdir(exist_ok=True)
    data = pd.read_csv(res / "coordinates.csv")
    summary = pd.read_csv(res / "summary.csv")
    keys = data.parameter.unique()
    assert len(keys) == 8 and summary.matched.sum() == 56
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.6), width_ratios=[1.18, 1])
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.105, top=0.797, wspace=0.42, hspace=0.35)
    fig.text(0.09, 0.957, "MNIST   /   Matched pixel RMS", fontsize=15, weight="bold")
    fig.text(0.98, 0.957, r"$d_z=10$     $\beta=0.1$     10,000 images", ha="right", fontsize=12)
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker="o", lw=1.2, ms=3, label=n)
            for c, n in zip(colors, names)
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.946),
        frameon=False,
        ncol=4,
        columnspacing=2,
    )
    slopes = []
    for row, (sign, title) in enumerate(
        [(1, "Increasing parameter"), (-1, "Decreasing parameter")]
    ):
        left, right = axes[row]
        sel = data[(data.matched == 1) & (data.step * sign > 0)]
        left.axhline(0, color=".65", lw=0.6)
        right.axvline(0, color=".65", lw=0.6)
        start = 0 if sign == 1 else 2
        for j in range(start, 8):
            k, c = keys[j], colors[j]
            part = sel[sel.parameter == k].pivot(index="rms", columns="index", values="delta")
            x = part.index.to_numpy()
            np.testing.assert_allclose(x, [0.01, 0.015, 0.02, 0.025], atol=0.00005)
            y = part.to_numpy()
            assert y.shape == (4, 10)
            s = np.polyfit(x, y, 1)[0]
            slopes.append(
                dict(
                    parameter=k,
                    direction=sign,
                    mean=s.mean(),
                    sd=s.std(),
                    coherence=abs(s.mean()) / np.sqrt(np.mean(s * s)),
                    **{f"slope_{i}": v for i, v in enumerate(s)},
                )
            )
            left.plot(
                np.r_[0, x],
                np.vstack([np.zeros(10), y]),
                lw=0.65,
                color=c,
                alpha=0.42,
                marker="o",
                ms=2.2,
                mew=0,
            )
            right.errorbar(s.mean(), j, xerr=s.std(), color=c, fmt="o", ms=4, capsize=2.7, lw=1)
        left.set_title(f"({'ac'[row]})  {title}", loc="left")
        right.set_title(f"({'bd'[row]})  Average response", loc="left")
        left.set_ylabel(r"$\Delta\langle\ln\sigma_j^2\rangle$")
        left.set_xticks([0, 0.005, 0.01, 0.015, 0.02, 0.025])
        left.set_xlim(-0.0005, 0.026)
        left.yaxis.set_major_locator(MaxNLocator(5))
        right.set_yticks(range(start, 8), names[start:])
        right.set_ylim(7.65, start - 0.65)
        for ax in (left, right):
            style(ax)
    df = pd.DataFrame(slopes)
    df.to_csv(res / "slopes.csv", index=False)
    for ax in axes[:, 1]:
        ax.set_xlim((df["mean"] - df.sd).min() - 1, (df["mean"] + df.sd).max() + 1)
    axes[1, 0].set_xlabel("Pixel RMS change from original")
    axes[1, 1].set_xlabel("Mean fitted slope per unit RMS")
    save(fig, "fig5_matched")

    fig, axs = plt.subplots(4, 2, figsize=(9, 10.1))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.907, bottom=0.06, wspace=0.24, hspace=0.65)
    fig.text(0.09, 0.963, "MNIST   /   Full parameter scans", fontsize=15, weight="bold")
    fig.text(0.98, 0.963, r"$d_z=10$     $\beta=0.1$     10,000 images", ha="right", fontsize=12)
    fig.text(
        0.09,
        0.937,
        "Thin lines show 10 active dimensions. The dark line shows their mean.",
        color=".25",
    )
    for i, ax in enumerate(axs.flat):
        k = keys[i]
        part = data[(data.parameter == k) & (data.matched == 0)].pivot(
            index="step", columns="index", values="delta"
        )
        x = part.index.to_numpy() * (100 if i in (2, 4) else 1)
        y = part.to_numpy()
        ax.axhline(0, color=".65", lw=0.6)
        if i >= 2:
            ax.axvline(0, color=".68", lw=0.6, ls=":")
        ax.plot(x, y, color=colors[i], alpha=0.56, lw=0.85, marker="o", ms=2.7, mew=0)
        ax.plot(x, y.mean(1), color="#162237", lw=1.55, marker="o", ms=2.9)
        ax.set_title(f"({chr(97+i)})  {names[i]}", loc="left")
        ax.set_xlabel(labels[i])
        ax.set_ylabel(r"$\Delta\langle\ln\sigma_j^2\rangle$")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        style(ax)
    save(fig, "full_scan")
    print(df.iloc[:, :5].round(3).to_string(index=False))


def plot_examples(original, transform):
    """Show test image 0 at actual settings from the full scan."""
    units = [
        "SD (px)",
        "SD",
        "Change (%)",
        "Erode / dilate",
        "Change (%)",
        "Angle (deg)",
        "Shift (px)",
        "Horizontal",
    ]
    levels = dict(
        blur=[0, 0.4, 0.6, 0.8, 1, 1.5, 2, 2.5, 3],
        noise=[0, 0.02, 0.04, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3],
        intensity=[0.1, 0.2, 0.3, 0.4],
        width=[0.2, 0.4, 0.6, 1],
        scale=[0.04, 0.1, 0.2, 0.3],
        rotation=[5, 10, 20, 30],
        translation=[0.5, 1, 2, 4],
        shear=[0.04, 0.1, 0.2, 0.3],
    )

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8}):
        fig = plt.figure(figsize=(10, 10))
        fig.text(0.034, 0.963, "MNIST   /   Full scan", fontsize=16, weight="bold")
        fig.text(0.965, 0.965, "Test image 0     •     32 × 32 pixels", ha="right", fontsize=10)
        fig.text(
            0.035,
            0.933,
            "Selected settings in native units. Blue outlines mark the original image.",
            color="#425063",
            fontsize=10,
        )
        for i, (key, values) in enumerate(levels.items()):
            y = 0.811 - i * 0.111
            fig.text(0.034, y + 0.044, names[i], fontsize=10.5, weight="bold")
            fig.text(0.034, y + 0.023, units[i], fontsize=9, color="#425063")
            steps = values if i < 2 else [-v for v in reversed(values)] + [0] + values
            for col, t in enumerate(steps):
                a = original if t == 0 else transform(key, t, 1)[0, 0].numpy()
                ax = fig.add_axes([0.188 + col * 0.088, y, 0.078, 0.078])
                ax.imshow(a, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(t == 0)
                    spine.set_linewidth(2)
                    spine.set_color("#1785bf")
                value = t * 100 if key in ("intensity", "scale") else t
                label = "Original" if t == 0 else (f"{value:.3g}" if i < 2 else f"{value:+.3g}")
                ax.set_xlabel(
                    label, fontsize=8.5, labelpad=3, color="#00679e" if t == 0 else "#1d2939"
                )
        fig.savefig(out / "examples_full.png", dpi=240)
        plt.close(fig)


if __name__ == "__main__":
    plot_responses()
