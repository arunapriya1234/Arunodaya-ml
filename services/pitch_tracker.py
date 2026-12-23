import threading

import numpy as np
import sounddevice as sd


SWARAS = (
    ("Sa", 0),
    ("Ri", 2),
    ("Ga", 4),
    ("Ma", 5),
    ("Pa", 7),
    ("Dha", 9),
    ("Ni", 11),
)


def nearest_swara(frequency: float, sa_frequency: float = 240.0) -> tuple[str, float]:
    """Find the nearest basic equal-tempered Swara and its cents deviation."""
    if frequency <= 0 or sa_frequency <= 0:
        raise ValueError("Frequencies must be positive")

    best_name = ""
    best_cents = 0.0
    best_absolute_cents = float("inf")
    for octave in range(-4, 5):
        for name, semitones in SWARAS:
            target = sa_frequency * 2 ** ((12 * octave + semitones) / 12)
            cents = 1200 * np.log2(frequency / target)
            if abs(cents) < best_absolute_cents:
                best_name = name
                best_cents = float(cents)
                best_absolute_cents = abs(cents)
    return best_name, best_cents


class PitchTracker:
    """Read microphone audio and estimate the nearest basic Carnatic Swara."""

    def __init__(self, sa_frequency: float = 240.0, sample_rate: int = 22050):
        if sa_frequency <= 0:
            raise ValueError("The Sa reference frequency must be positive")
        self.sa_frequency = sa_frequency
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._frequency = 0.0
        self._last_callback_time = 0.0
        self._callback_status = ""
        self.stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            blocksize=4096,
            callback=self._on_audio,
        )
        self.stream.start()

    def _on_audio(self, audio, frames, timing, status):
        samples = audio[:, 0].astype(np.float32)
        if frames != len(samples) or not len(samples) or float(np.sqrt(np.mean(samples * samples))) < 0.01:
            frequency = 0.0
        else:
            windowed = samples * np.hanning(len(samples))
            spectrum = np.abs(np.fft.rfft(windowed))
            frequencies = np.fft.rfftfreq(len(samples), 1 / self.sample_rate)
            valid = np.flatnonzero((frequencies >= 70) & (frequencies <= 1000))
            peak = valid[int(np.argmax(spectrum[valid]))]
            frequency = float(frequencies[peak])
        with self._lock:
            self._frequency = frequency
            self._last_callback_time = timing.currentTime
            self._callback_status = str(status) if status else ""

    def feedback(self) -> tuple[str, float, bool]:
        with self._lock:
            frequency = self._frequency
            last_callback_time = self._last_callback_time
            callback_status = self._callback_status
        if callback_status:
            return "Microphone warning", 0.0, False
        if last_callback_time and self.stream.time - last_callback_time > 1.0:
            return "Microphone inactive", 0.0, False
        if frequency == 0:
            return "Sing a note", 0.0, False
        swara, cents = nearest_swara(frequency, self.sa_frequency)
        return swara, cents, abs(cents) <= 35

    def close(self):
        self.stream.stop()
        self.stream.close()
