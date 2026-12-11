"""Spectrogram figure and slow-motion video of the jet."""

import subprocess
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal

INK, MUTED, WALL = "#191919", "#666666", "#8c8c8c"
LINE = "#257de0"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#257de0", "#efefef", "#ec4647", "#8f1d1e"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#071f40"]
)
DIVERGING.set_bad(WALL)

STYLE = {
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#bfbfbf",
    "axes.titlelocation": "left",
    "axes.titlesize": 10,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


@dataclass
class VideoConfig:
    """Parameters of the video.

    Attributes:
        start_ms: Simulated time of the first frame.
        end_ms: Simulated time of the last frame.
        interval_ms: Simulated time between frames.
        fps: Playback rate.
        pressure_limit_pa: Color limit of the pressure panel.
        vorticity_limit: Color limit of the vorticity panel in 1/s.
    """

    start_ms: float = 0.0
    end_ms: float = 30.0
    interval_ms: float = 0.05
    fps: int = 30
    pressure_limit_pa: float = 300.0
    vorticity_limit: float = 30000.0


def save_spectrogram(path, sources: list, rate: int, offset_s: float, caption: str) -> None:
    """Save the waveform and spectrogram of each audio source.

    Args:
        path: Output PNG.
        sources: Tuples of (title, unit, samples in physical units).
        rate: Sample rate in Hz.
        offset_s: Simulated time of the first sample.
        caption: Provenance of the data, printed below the panels.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(sources),
            2,
            figsize=(12, 3.2 * len(sources) + 0.4),
            squeeze=False,
            layout="constrained",
        )
        for (title, unit, x), (left, right) in zip(sources, axes):
            t = offset_s + np.arange(len(x)) / rate
            left.plot(t, x, color=LINE, linewidth=0.6)
            left.set(title=title, xlabel="Time (s)", ylabel=unit, xlim=(t[0], t[-1]))
            left.grid(color="#e5e5e5", linewidth=0.6)
            left.spines[["top", "right"]].set_visible(False)

            size = min(1024, len(x))
            freq, ts, power = signal.spectrogram(
                x, rate, window="hann", nperseg=size, noverlap=size * 3 // 4
            )
            level = 10.0 * np.log10(power[1:] / power[1:].max() + 1e-12)
            mesh = right.pcolormesh(
                offset_s + ts, freq[1:], level, vmin=-80, vmax=0, cmap=SEQUENTIAL, shading="gouraud"
            )
            right.set(title="Spectrogram", xlabel="Time (s)", ylabel="Frequency (Hz)")
            right.set(yscale="log", ylim=(freq[1], 20000))
            bar = fig.colorbar(mesh, ax=right, label="Level (dB re. maximum)")
            bar.outline.set_visible(False)
        fig.supxlabel(caption, fontsize=7, color=MUTED)
        fig.savefig(path, dpi=130, metadata={"Software": None})
        plt.close(fig)


def save_aperture_trial(path, panels: list, rate: int, caption: str) -> None:
    """Save the opening, waveform and spectrum of each prescribed motion.

    Args:
        path: Output PNG.
        panels: Tuples of (title, time step, opening in m, audio samples).
        rate: Sample rate of the audio in Hz.
        caption: Provenance of the data, printed below the panels.
    """
    duration = min(len(x) for _, _, _, x in panels) / rate
    length = min(0.06, duration)
    start = min(0.2, 0.5 * (duration - length))
    with plt.rc_context({**STYLE, "font.size": 8, "axes.titlesize": 9}):
        fig, axes = plt.subplots(
            len(panels),
            3,
            figsize=(12, 1.45 * len(panels)),
            squeeze=False,
            layout="constrained",
            sharex="col",
        )
        for (title, dt, h, x), (left, middle, right) in zip(panels, axes):
            fine = slice(int(start / dt), int((start + length) / dt), 8)
            left.plot(np.arange(len(h))[fine] * dt * 1e3, h[fine] * 1e3, color=LINE, linewidth=1)
            left.set(title=title, ylabel="Opening (mm)", ylim=(0, 3.7))
            t = np.arange(len(x)) / rate
            near = slice(int(start * rate), int((start + length) * rate))
            middle.plot(t[near] * 1e3, x[near], color=LINE, linewidth=0.8)
            middle.set(ylabel="dQ/dt (m³/s²)")
            freq, power = signal.welch(x, rate, nperseg=4096)
            level = 10.0 * np.log10(power / power.max() + 1e-12)
            right.plot(freq[1:], level[1:], color=LINE, linewidth=0.8)
            right.set(ylabel="Level (dB)", xscale="log", xlim=(30, 20000), ylim=(-80, 5))
            for ax in (left, middle, right):
                ax.grid(color="#e5e5e5", linewidth=0.6)
                ax.spines[["top", "right"]].set_visible(False)
        for ax, label in zip(axes[-1], ("Time (ms)", "Time (ms)", "Frequency (Hz)")):
            ax.set_xlabel(label)
        fig.supxlabel(caption, fontsize=7, color=MUTED)
        fig.savefig(path, dpi=100, metadata={"Software": None})
        plt.close(fig)


class VideoWriter:
    """Streams vorticity and pressure frames to an H.264 file through ffmpeg.

    Args:
        path: Output MP4. The last frame is also saved next to it as a PNG.
        solver: The solver whose snapshots are drawn.
        config: Parameters of the video.
    """

    def __init__(self, path, solver, config: VideoConfig):
        self.path = path
        dx = solver.config.dx_mm
        origin_x, origin_y = solver.x1 * dx, solver.ny // 2 * dx
        extent = (
            -origin_x,
            solver.nx * dx - origin_x,
            -origin_y,
            solver.ny * dx - origin_y,
        )
        slowdown = 1000.0 / (config.interval_ms * config.fps)
        with plt.rc_context(STYLE):
            self.fig, axes = plt.subplots(
                1, 2, figsize=(12.8, 4.8), dpi=100, layout="constrained", sharey=True
            )
            panels = (
                ("Vorticity", "1/s", config.vorticity_limit),
                ("Gauge pressure", "Pa", config.pressure_limit_pa),
            )
            blank = np.zeros((solver.ny // 2, solver.nx // 2))
            self.images = []
            for ax, (title, unit, limit) in zip(axes, panels):
                image = ax.imshow(
                    blank,
                    origin="lower",
                    extent=extent,
                    cmap=DIVERGING,
                    vmin=-limit,
                    vmax=limit,
                    interpolation="nearest",
                )
                ax.set(title=title, xlabel="Distance from slit exit (mm)")
                for x, y in solver.config.mics_mm:
                    ax.plot(x, y, "o", ms=6, mfc="none", mec=INK, mew=1.2)
                    ax.annotate("mic", (x, y), xytext=(5, 4), textcoords="offset points")
                bar = self.fig.colorbar(image, ax=ax, label=unit, extend="both", shrink=0.8)
                bar.outline.set_visible(False)
                self.images.append(image)
            axes[0].set_ylabel("Distance from axis (mm)")
            self.label = self.fig.suptitle("", x=0.01, ha="left", fontsize=11)
            self.suffix = f"{slowdown:.0f}x slow motion"
        self.fig.canvas.draw()
        self.fig.set_layout_engine("none")  # freeze the layout so that frames do not jitter
        width, height = self.fig.canvas.get_width_height()
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba"]
        command += ["-s", f"{width}x{height}", "-r", str(config.fps), "-i", "-"]
        command += ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
        command += ["-movflags", "+faststart", str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, solver) -> None:
        """Append a frame with the current state of the solver."""
        pressure, vorticity = solver.snapshot()
        for image, values in zip(self.images, (vorticity, pressure)):
            image.set_data(values[::2, ::2].T)
        self.label.set_text(f"t = {solver.time_ms:6.2f} ms   ({self.suffix})")
        self.fig.canvas.draw()
        self.process.stdin.write(self.fig.canvas.buffer_rgba())

    def close(self) -> None:
        """Finish the file.

        Raises:
            RuntimeError: If ffmpeg failed.
        """
        self.process.stdin.close()
        code = self.process.wait()
        self.fig.savefig(self.path.with_suffix(".png"), dpi=100, metadata={"Software": None})
        plt.close(self.fig)
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with status {code}")
