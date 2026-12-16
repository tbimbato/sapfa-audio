"""SAPFA player: the annotated spectrogram with playback and a spectral band filter.

space play/pause · click seek · drag pan · wheel zoom · shift+drag select a band · esc clear bands
Runs in its own process (see sapfa.menu): closing the window ends the process.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
from scipy import fft

from sapfa import ACCENT, draw, note_name, read_audio

EDGE_HZ = 3  # soft edge of the band mask: a hard cut rings
HELP = "space play/pause · click seek · drag pan · wheel zoom · shift+drag select band · esc clear"


class Player:
    def __init__(self, path, x, sr, times, tracks, df):
        # playback keeps the original channels; the mask is a single FFT of the whole file,
        # since a band selection does not change over time
        y, self.sr = read_audio(path)
        self.y = y.astype(np.float32)
        self.n = fft.next_fast_len(len(self.y), real=True)
        self.spec = fft.rfft(self.y, self.n, axis=0)
        self.freqs = fft.rfftfreq(self.n, 1 / self.sr)
        self.out, self.pos, self.playing = self.y, 0, False
        self.bands, self.spans = [], []
        self.pan = self.sel = self.bg = None

        plt.style.use("dark_background")
        self.fig, self.ax = plt.subplots(figsize=(14, 8), num=f"SAPFA - {path.name}")
        draw(self.ax, x, sr, times, tracks, df, fontsize=7)
        for label in self.ax.texts:
            label.set_clip_on(True)  # zoomed in, labels would spill out of the plot
        self.ax.set_title(HELP, fontsize=8, color="gray")
        self.ax.format_coord = self.coord
        self.head = self.ax.axvline(0, color="white", lw=1, animated=True)
        for event, handler in [("draw_event", self.on_draw), ("button_press_event", self.on_press),
                               ("motion_notify_event", self.on_motion), ("button_release_event", self.on_release),
                               ("scroll_event", self.on_scroll), ("key_press_event", self.on_key)]:
            self.fig.canvas.mpl_connect(event, handler)
        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self.tick)
        self.timer.start()
        with sd.OutputStream(self.sr, channels=self.y.shape[1], callback=self.callback):
            plt.show()

    def callback(self, outdata, frames, time, status):
        chunk = self.out[self.pos:self.pos + frames] if self.playing else self.out[:0]
        outdata[:len(chunk)] = chunk
        outdata[len(chunk):] = 0
        self.pos += len(chunk)
        self.playing &= self.pos < len(self.out)

    def apply(self):
        """Keep only the selected bands, silence the rest."""
        if not self.bands:
            self.out = self.y
            return
        lo, hi = np.array(self.bands).T
        f = self.freqs[:, None]
        mask = np.clip(np.minimum(f - lo, hi - f) / EDGE_HZ + 0.5, 0, 1).max(axis=1)
        self.out = fft.irfft(self.spec * mask[:, None], self.n, axis=0)[:len(self.y)].astype(np.float32)

    def coord(self, t, f):
        note, cents = note_name(f)
        return f"{t:.2f} s   {f:.1f} Hz {note} {cents:+d}c"

    # playhead: blitted over a cached background, so the spectrogram is not redrawn
    def on_draw(self, event):
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.ax.draw_artist(self.head)

    def tick(self):
        if not plt.fignum_exists(self.fig.number):
            os._exit(0)  # window closed: the macOS event loop may never return, the player has its own process
        t = self.pos / self.sr
        if self.bg is None or t == self.head.get_xdata()[0]:
            return
        self.head.set_xdata([t])
        self.fig.canvas.restore_region(self.bg)
        self.ax.draw_artist(self.head)
        self.fig.canvas.blit(self.fig.bbox)

    def on_press(self, e):
        if e.inaxes is not self.ax or e.button != 1 or self.fig.canvas.widgetlock.locked():
            return
        if e.key == "shift":
            self.sel = [e.ydata, e.ydata]
            self.spans.append(self.ax.axhspan(e.ydata, e.ydata, color=ACCENT, alpha=0.2))
        else:
            self.pan = (e.x, e.y)
            self.ax.start_pan(e.x, e.y, 1)

    def on_motion(self, e):
        if self.sel and e.inaxes is self.ax:
            self.sel[1] = e.ydata
            self.spans[-1].remove()
            self.spans[-1] = self.ax.axhspan(*sorted(self.sel), color=ACCENT, alpha=0.2)
            self.fig.canvas.draw_idle()
        elif self.pan:
            self.ax.drag_pan(1, None, e.x, e.y)
            self.fig.canvas.draw_idle()

    def on_release(self, e):
        if self.sel:
            lo, hi = sorted(self.sel)
            self.sel = None
            if hi > lo:
                self.bands.append((lo, hi))
                self.apply()
            else:  # shift+click without dragging
                self.spans.pop().remove()
                self.fig.canvas.draw_idle()
        elif self.pan:
            self.ax.end_pan()
            if np.hypot(e.x - self.pan[0], e.y - self.pan[1]) < 3 and e.inaxes is self.ax:  # a click, not a drag
                self.pos = int(np.clip(e.xdata, 0, len(self.y) / self.sr) * self.sr)
            self.pan = None

    def on_scroll(self, e):
        if e.inaxes is not self.ax:
            return
        k = 0.9 ** np.clip(e.step, -3, 3)  # < 1 zooms in, around the pointer
        b = self.ax.bbox
        (x0, y0), (x1, y1) = self.ax.transData.inverted().transform(
            [(e.x + (b.x0 - e.x) * k, e.y + (b.y0 - e.y) * k), (e.x + (b.x1 - e.x) * k, e.y + (b.y1 - e.y) * k)])
        self.ax.set(xlim=(x0, x1), ylim=(y0, y1))
        self.fig.canvas.draw_idle()

    def on_key(self, e):
        if e.key == " ":
            if self.pos >= len(self.y):
                self.pos = 0
            self.playing = not self.playing
        elif e.key == "escape" and self.bands:
            for s in self.spans:
                s.remove()
            self.bands, self.spans = [], []
            self.apply()
            self.fig.canvas.draw_idle()
