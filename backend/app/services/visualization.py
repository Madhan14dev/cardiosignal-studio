import io
import json
import uuid
import base64

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "generated"

OUTPUT_DIR.mkdir(
    exist_ok=True,
    parents=True
)

CLASS_NAMES = {
    0: "Background",
    1: "P-wave",
    2: "QRS",
    3: "T-wave"
}

CLASS_COLORS = {
    0: "lightgray",
    1: "royalblue",
    2: "red",
    3: "green"
}


def save_ecg_segmentation_plot(
    ecg,
    pred_mask,
    metadata=None
):

    time_axis = np.arange(len(ecg))

    fig, ax = plt.subplots(
        figsize=(18, 5)
    )

    ax.plot(
        time_axis,
        ecg,
        color="black",
        linewidth=1
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        if cls_id == 0:
            continue

        mask = pred_mask == cls_id

        ax.fill_between(
            time_axis,
            ecg.min(),
            ecg.max(),
            where=mask,
            alpha=0.25,
            color=CLASS_COLORS[cls_id],
            label=cls_name
        )

    ax.set_title("ECG Segmentation")

    ax.set_xlabel("Time")

    ax.set_ylabel("Amplitude")

    ax.grid(True)

    ax.legend()

    if metadata:
        fig.suptitle(
            json.dumps(metadata),
            fontsize=8
        )

    filename = f"{uuid.uuid4().hex}.png"

    save_path = OUTPUT_DIR / filename

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(save_path)


def save_mel_spectrogram(mel):

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    im = ax.imshow(
        mel,
        aspect="auto",
        origin="lower"
    )

    plt.colorbar(im)

    ax.set_title("Log-Mel Spectrogram")

    filename = f"{uuid.uuid4().hex}.png"

    save_path = OUTPUT_DIR / filename

    plt.savefig(
        save_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(save_path)


def ecg_plot_to_base64(
    ecg,
    pred_mask
):

    time_axis = np.arange(len(ecg))

    fig, ax = plt.subplots(
        figsize=(18, 5)
    )

    ax.plot(
        time_axis,
        ecg,
        color="black",
        linewidth=1
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        if cls_id == 0:
            continue

        mask = pred_mask == cls_id

        ax.fill_between(
            time_axis,
            ecg.min(),
            ecg.max(),
            where=mask,
            alpha=0.25,
            color=CLASS_COLORS[cls_id],
            label=cls_name
        )

    ax.legend()

    ax.grid(True)

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close(fig)

    buffer.seek(0)

    encoded = base64.b64encode(
        buffer.read()
    ).decode("utf-8")

    return encoded


def generate_ecg_plotly_json(
    ecg,
    pred_mask
):

    time_axis = np.arange(len(ecg)).tolist()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=ecg.tolist(),
            mode="lines",
            name="ECG"
        )
    )

    for cls_id, cls_name in CLASS_NAMES.items():

        if cls_id == 0:
            continue

        indices = np.where(
            pred_mask == cls_id
        )[0]

        if len(indices) == 0:
            continue

        fig.add_trace(
            go.Scatter(
                x=indices.tolist(),
                y=ecg[indices].tolist(),
                mode="markers",
                name=cls_name,
                marker=dict(
                    size=3,
                    color=CLASS_COLORS[cls_id]
                )
            )
        )

    fig.update_layout(
        title="ECG Segmentation",
        xaxis_title="Time",
        yaxis_title="Amplitude",
        template="plotly_white",
        height=500
    )

    return fig.to_json()