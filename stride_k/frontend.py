"""Which input-side stride a frontend admits (thesis Sections 3.2 and 6.7).

Everything here follows from the analysis window, hop, and convolutions, so an encoder can be
screened without running it.
"""
from dataclasses import dataclass

from .ops import strided_length


@dataclass(frozen=True)
class Frontend:
    """A windowed analysis followed by a stack of 1-D convolutions.

    window_ms : W, length of one analysis frame
    hop_ms    : h, step between frames
    convs     : (kernel, stride) of each convolution over frames, in order
    """

    window_ms: float
    hop_ms: float
    convs: tuple

    @property
    def frames_per_token(self):
        """m, the number of consecutive frames that form one token."""
        m, step = 1, 1
        for kernel, stride in self.convs:
            m += (kernel - 1) * step
            step *= stride
        return m

    @property
    def spacing_ms(self):
        """S, the time between two neighboring tokens."""
        step = 1
        for _, stride in self.convs:
            step *= stride
        return step * self.hop_ms

    @property
    def receptive_field_ms(self):
        """R = W + (m - 1)h (Equation 2)."""
        return self.window_ms + (self.frames_per_token - 1) * self.hop_ms

    def overlap_ms(self, k):
        """Overlap left between neighboring kept tokens, max(0, R - kS) (Equation 3)."""
        return max(0, self.receptive_field_ms - k * self.spacing_ms)

    def gap_ms(self, k):
        """Signal heard by no kept token, max(0, kS - R) (Equation 4)."""
        return max(0, k * self.spacing_ms - self.receptive_field_ms)

    def coverage(self, k, duration_ms=30_000):
        """(overlap ratio, loss ratio) over the whole input, as in Table 1."""
        pairs = strided_length(int(duration_ms / self.spacing_ms), k) - 1
        return (
            min(1.0, self.overlap_ms(k) * pairs / duration_ms),
            self.gap_ms(k) * pairs / duration_ms,
        )

    def max_stride(self, every_frame_used=True):
        """Largest input-side stride that satisfies the frontend condition.

        every_frame_used=True  : kS <= mh, every frame stays in some kept token. The recommended rule.
        every_frame_used=False : kS <= R (Equation 5), no gap opens. Necessary but not sufficient.
        """
        limit = self.frames_per_token * self.hop_ms if every_frame_used else self.receptive_field_ms
        return max(1, int(limit // self.spacing_ms))


WHISPER = Frontend(25, 10, ((3, 1), (3, 2)))
PHI4_MM = Frontend(25, 10, ((3, 2), (3, 2), (3, 2)))
# wav2vec 2.0, HuBERT and WavLM read 16 kHz samples directly, so a "frame" is a single sample.
RAW_WAVEFORM = Frontend(1 / 16, 1 / 16, ((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)))
