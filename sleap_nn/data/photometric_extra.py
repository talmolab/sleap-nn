"""Appearance augmentations meant for recording setups unlike the training data.

Experimental: these may change or be removed in a later release without a
deprecation period, and they showed no measured benefit in the developers' tests.
Off by default. Configured through new keys of ``augmentation_config.intensity``
(:class:`~sleap_nn.config.data_config.IntensityConfig`) and applied by
:class:`~sleap_nn.data.topdown_warp.WarpAug` (pose crops) and, with
``intensity.frame_photometric: true``, by
:class:`~sleap_nn.data.custom_datasets.DetrBBoxDataset` (whole detector frames).

Each op acts on a uint8 ``(H, W, C)`` image (``C`` = 1 or 3) and draws only from
the generator it is given:

* ``gray_p``: replace the colour image by its luminance, replicated to 3 channels
  (colour cameras vs IR/gray ones).
* ``channel_shuffle_p``: random permutation of the 3 channels.
* ``channel_gain_p``: multiply each channel by ``U(1 - g, 1 + g)``,
  ``g = channel_gain_max`` (colour cast: red light, tinted IR, white balance).
* ``gamma_p``: ``255 * (x / 255) ** gamma``, ``log(gamma) ~ U(log min, log max)``
  (dim or overexposed cages).
* ``invert_p``: ``255 - x`` (a light animal on a dark floor looks like a dark
  animal on a light floor).
* ``downup_p``: downsample by ``f ~ U(downup_min, downup_max)`` (area) and resize
  back (bilinear): an animal filmed with few pixels, upsampled into the crop.
* ``jpeg_p``: JPEG re-encode at quality ``U[jpeg_quality_min, jpeg_quality_max]``.
* ``dhf_p`` (with ``dhf_bank``): add a tile of real high-pass sensor noise from a
  ``.npz`` bank (:class:`DHFNoiseInjection`), e.g. noise of other cameras.

Order: colour (gray, shuffle, gain), tone (gamma, invert; one lookup table),
then sensor noise (DHF), resolution (down-up), then compression (JPEG).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

#: Loaded noise banks by path (shared by every injector of a worker).
_DHF_BANK_CACHE = {}

#: Arrays a sensor-noise bank must hold.
DHF_BANK_ARRAYS = ("noise_tiles", "rms")


def _read_npz_member_dtype(zf, name: str) -> np.dtype:
    """Read an ``.npz`` member's ``.npy`` header dtype without loading its data."""
    names = set(zf.namelist())
    member = f"{name}.npy" if f"{name}.npy" in names else name
    with zf.open(member) as fp:
        version = np.lib.format.read_magic(fp)
        if version == (1, 0):
            _, _, dtype = np.lib.format.read_array_header_1_0(fp)
        elif version in ((2, 0), (3, 0)):
            _, _, dtype = np.lib.format.read_array_header_2_0(fp)
        else:
            raise ValueError(f"unsupported .npy format version {version}")
    return dtype


def validate_npz_bank(path, arrays, what: str) -> None:
    """Check that ``path`` is a readable ``.npz`` holding ``arrays`` (no pickle).

    Banks are loaded lazily, in each data-loader worker, at their first use;
    this check runs when the augmentation is built so a wrong path or layout
    fails at once, in the main process, with a clear message. Only each
    required array's ``.npy`` header is inspected, so pickled object-dtype
    arrays are rejected up front without loading the bank's data into memory.

    Args:
        path: The bank's path.
        arrays: Names of the arrays it must hold.
        what: The option that names it, for messages.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If it is not a pickle-free ``.npz`` with ``arrays``.
    """
    from pathlib import Path

    if not Path(str(path)).is_file():
        raise FileNotFoundError(f"{what}: no such file {path!r}.")
    missing: list = []
    object_array: Optional[str] = None
    try:
        with np.load(str(path), allow_pickle=False) as data:
            if not hasattr(data, "zip") or not hasattr(data, "files"):
                raise ValueError("not an .npz archive")
            files = set(data.files)
            missing = [a for a in arrays if a not in files]
            if not missing:
                for a in arrays:
                    dtype = _read_npz_member_dtype(data.zip, a)
                    if dtype.hasobject:
                        object_array = a
                        break
    except Exception as e:
        raise ValueError(f"{what}: {path!r} is not a readable .npz file ({e}).") from e
    if missing:
        raise ValueError(
            f"{what}: {path!r} lacks the array(s) {missing}; it must hold "
            f"{list(arrays)}."
        )
    if object_array is not None:
        raise ValueError(
            f"{what}: {path!r} array {object_array!r} has object dtype "
            "(requires pickle; allow_pickle=False)."
        )


class DHFNoiseInjection:
    """Add a tile of real high-pass sensor noise to an image.

    Experimental (``intensity.dhf_*``). With probability ``p``, and only for
    images whose mean is at least ``min_luma``: one noise tile is drawn from the
    bank, flipped / rotated by a multiple of 90 degrees / circularly shifted at
    random, tiled to the image size, scaled by ``strength * max(3 * rms,
    min(noise_scale_px, 32))`` with ``strength ~ U(strength_range)`` (capped at
    0.25) and ``rms`` the tile's stored RMS (clipped to ``[2, 16]``), and added to
    the image's non-black pixels (black letterbox padding stays black).

    The bank is a ``.npz`` (loaded with ``allow_pickle=False``) with
    ``noise_tiles`` (``(N, th, tw, 3)``, unit-RMS high-pass noise residuals, e.g.
    the difference between frames and their low-pass filtered copies) and ``rms``
    (``(N,)``, each residual's RMS in 0-255 units before normalization).

    Args:
        bank_path: Path to the ``.npz`` bank.
        p: Probability of applying it (one draw for a set of images, see
            :meth:`draw` / :meth:`apply`).
        strength_range: ``(min, max)`` strength; ``max`` is capped at 0.25.
        noise_scale_px: Amplitude reference in 0-255 units.
        min_luma: Images with a lower mean are left unchanged.
    """

    def __init__(
        self,
        bank_path: str,
        p: float = 0.25,
        strength_range: Tuple[float, float] = (0.08, 0.25),
        noise_scale_px: float = 48.0,
        min_luma: float = 18.0,
    ):
        """Check the bank and store the options; the bank loads on first use."""
        validate_npz_bank(bank_path, DHF_BANK_ARRAYS, "dhf_bank")
        self.bank_path = str(bank_path)
        self.p = float(p)
        lo = max(0.0, float(strength_range[0]))
        hi = min(0.25, max(lo, float(strength_range[1])))
        self.strength_range = (lo, hi)
        self.noise_scale_px = float(noise_scale_px)
        self.min_luma = float(min_luma)
        self._bank = None

    def _ensure_loaded(self):
        if self._bank is not None:
            return self._bank
        cached = _DHF_BANK_CACHE.get(self.bank_path)
        if cached is None:
            with np.load(self.bank_path, allow_pickle=False) as data:
                tiles = np.asarray(data["noise_tiles"], dtype=np.float16)
                rms = np.asarray(data["rms"], dtype=np.float32)
            cached = {"tiles": tiles, "rms": rms, "n": int(tiles.shape[0])}
            _DHF_BANK_CACHE[self.bank_path] = cached
        self._bank = cached
        return cached

    def draw(self, mean_luma: float, rng: np.random.Generator) -> Optional[dict]:
        """Draw one application (or ``None``): tile, flips, rotation, shift, strength.

        Args:
            mean_luma: Mean of the (first) image; below ``min_luma`` nothing is
                applied.
            rng: The generator.
        """
        if self.p <= 0.0 or float(rng.random()) >= self.p:
            return None
        if mean_luma < self.min_luma:
            return None
        bank = self._ensure_loaded()
        if bank["n"] <= 0:
            return None
        idx = int(rng.integers(0, bank["n"]))
        th, tw = bank["tiles"].shape[1:3]
        params = {
            "idx": idx,
            "flip_x": rng.random() < 0.5,
            "flip_y": rng.random() < 0.5,
            "turns": int(rng.integers(0, 4)),
        }
        if params["turns"] % 2 == 1:
            th, tw = tw, th
        # A random circular shift so repeats do not line up across frames.
        params["shift"] = (int(rng.integers(0, th)), int(rng.integers(0, tw)))
        params["strength"] = float(
            rng.uniform(self.strength_range[0], self.strength_range[1])
        )
        return params

    def apply(self, img: np.ndarray, params: dict) -> np.ndarray:
        """``img`` (uint8 ``(H, W[, C])``) with the drawn noise added."""
        bank = self._ensure_loaded()
        t = bank["tiles"][params["idx"]].astype(np.float32)
        if params["flip_x"]:
            t = t[:, ::-1]
        if params["flip_y"]:
            t = t[::-1, :]
        if params["turns"]:
            t = np.rot90(t, params["turns"])
        t = np.roll(np.roll(t, params["shift"][0], axis=0), params["shift"][1], axis=1)
        th, tw = t.shape[:2]
        h, w = img.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        reps_y = (h + th - 1) // th
        reps_x = (w + tw - 1) // tw
        if reps_y > 1 or reps_x > 1:
            t = np.tile(t, (reps_y, reps_x, 1))
        t = t[:h, :w]
        if c == 1:
            t = t.mean(axis=-1, keepdims=True)
        elif c != t.shape[-1]:
            t = t[:, :, :c]
        real_rms = float(np.clip(bank["rms"][params["idx"]], 2.0, 16.0))
        amp = params["strength"] * max(real_rms * 3.0, min(self.noise_scale_px, 32.0))
        im_f = img.astype(np.float32)
        if im_f.ndim == 2:
            im_f = im_f[:, :, None]
        nz = np.any(im_f > 0.5, axis=-1, keepdims=True)
        out = np.where(nz, np.clip(im_f + amp * t, 0.0, 255.0), im_f)
        out_u8 = np.rint(out).astype(np.uint8)
        return out_u8[:, :, 0] if img.ndim == 2 else out_u8

    def __call__(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """The noised uint8 ``(H, W[, C])`` image (or ``img`` itself)."""
        params = self.draw(float(img.mean()), rng)
        return img if params is None else self.apply(img, params)


@dataclass
class ExtraPhotometric:
    """The appearance ops (experimental; see the module docstring)."""

    gray_p: float = 0.0
    red_light_p: float = 0.0
    channel_shuffle_p: float = 0.0
    channel_gain_max: float = 0.0
    channel_gain_p: float = 0.0
    gamma: Tuple[float, float] = (1.0, 1.0)
    gamma_p: float = 0.0
    invert_p: float = 0.0
    downup: Tuple[float, float] = (1.0, 1.0)
    downup_p: float = 0.0
    jpeg_quality: Tuple[int, int] = (95, 95)
    jpeg_p: float = 0.0
    dhf_bank: Optional[str] = None
    dhf_p: float = 0.0
    dhf_strength: Tuple[float, float] = (0.08, 0.25)
    _dhf_injector: Optional[DHFNoiseInjection] = None

    @classmethod
    def from_intensity(cls, intensity) -> "ExtraPhotometric":
        """From an ``augmentation_config.intensity`` section (dict-like) or None."""
        e = cls()
        if intensity is None:
            return e
        i = dict(intensity)

        def f(key, default):
            v = i.get(key)
            return default if v is None else v

        e.gray_p = float(f("gray_p", 0.0))
        e.red_light_p = float(f("red_light_p", 0.0))
        e.channel_shuffle_p = float(f("channel_shuffle_p", 0.0))
        e.channel_gain_max = float(f("channel_gain_max", 0.0))
        e.channel_gain_p = float(f("channel_gain_p", 0.0))
        e.gamma = (float(f("gamma_min", 1.0)), float(f("gamma_max", 1.0)))
        e.gamma_p = float(f("gamma_p", 0.0))
        e.invert_p = float(f("invert_p", 0.0))
        e.downup = (float(f("downup_min", 1.0)), float(f("downup_max", 1.0)))
        e.downup_p = float(f("downup_p", 0.0))
        e.jpeg_quality = (
            int(f("jpeg_quality_min", 95)),
            int(f("jpeg_quality_max", 95)),
        )
        e.jpeg_p = float(f("jpeg_p", 0.0))
        e.dhf_bank = f("dhf_bank", None)
        e.dhf_p = float(f("dhf_p", 0.0))
        e.dhf_strength = (
            float(f("dhf_strength_min", 0.08)),
            min(0.25, float(f("dhf_strength_max", 0.25))),
        )
        if e.dhf_bank and e.dhf_p > 0.0:
            e._dhf_injector = DHFNoiseInjection(
                bank_path=str(e.dhf_bank), p=e.dhf_p, strength_range=e.dhf_strength
            )
        if min(e.gamma) <= 0:
            raise ValueError(f"gamma_min/gamma_max must be > 0, got {e.gamma}.")
        if min(e.downup) < 1.0:
            raise ValueError(f"downup_min/downup_max must be >= 1, got {e.downup}.")
        return e

    @property
    def active(self) -> bool:
        """Whether any op can fire."""
        return any(
            p > 0
            for p in (
                self.gray_p,
                self.red_light_p,
                self.channel_shuffle_p,
                self.channel_gain_p,
                self.gamma_p,
                self.invert_p,
                self.downup_p,
                self.jpeg_p,
                self.dhf_p if self.dhf_bank else 0.0,
            )
        )

    def color(self, imgs, rng: np.random.Generator):
        """Gray / red-light / channel shuffle / channel gain on 3-channel images (same draw)."""
        if imgs[0].shape[-1] != 3:
            return imgs
        if self.gray_p > 0 and rng.random() < self.gray_p:
            imgs = [
                np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[:, :, None], 3, axis=-1)
                for im in imgs
            ]
        if self.red_light_p > 0 and rng.random() < self.red_light_p:
            # Simulate red-light dark-phase recordings (70%) or single-channel/tinted IR cameras (30%)
            x = np.arange(256, dtype=np.float32)
            if rng.random() < 0.70:
                gains = np.array(
                    [
                        rng.uniform(0.75, 1.15),
                        rng.uniform(0.02, 0.25),
                        rng.uniform(0.00, 0.12),
                    ],
                    dtype=np.float32,
                )
            else:
                dom = int(rng.integers(0, 3))
                gains = rng.uniform(0.02, 0.35, size=3).astype(np.float32)
                gains[dom] = float(rng.uniform(0.80, 1.15))
            luts = [np.clip(np.rint(x * gi), 0, 255).astype(np.uint8) for gi in gains]
            out = []
            for im in imgs:
                lum = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                out.append(np.stack([cv2.LUT(lum, luts[c]) for c in range(3)], axis=-1))
            imgs = out
        if self.channel_shuffle_p > 0 and rng.random() < self.channel_shuffle_p:
            perm = rng.permutation(3)
            imgs = [np.ascontiguousarray(im[:, :, perm]) for im in imgs]
        if self.channel_gain_p > 0 and rng.random() < self.channel_gain_p:
            g = rng.uniform(1 - self.channel_gain_max, 1 + self.channel_gain_max, 3)
            x = np.arange(256, dtype=np.float32)
            luts = [np.clip(np.rint(x * gi), 0, 255).astype(np.uint8) for gi in g]
            imgs = [
                np.stack([cv2.LUT(im[:, :, c], luts[c]) for c in range(3)], axis=-1)
                for im in imgs
            ]
        return imgs

    def tone_lut(self, rng: np.random.Generator) -> Optional[np.ndarray]:
        """Gamma then inversion as one uint8 lookup table (None: identity)."""
        lut = None
        x = np.arange(256, dtype=np.float32) / 255.0
        if self.gamma_p > 0 and rng.random() < self.gamma_p:
            lo, hi = np.log(self.gamma[0]), np.log(self.gamma[1])
            g = float(np.exp(rng.uniform(lo, hi)))
            x = x**g
            lut = True
        if self.invert_p > 0 and rng.random() < self.invert_p:
            x = 1.0 - x
            lut = True
        if lut is None:
            return None
        return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    def degrade(self, imgs, rng: np.random.Generator):
        """Sensor noise, down-up sampling and JPEG (same draws for every image)."""
        if self._dhf_injector is not None:
            # One draw (decided on the first image) for every image.
            params = self._dhf_injector.draw(float(imgs[0].mean()), rng)
            if params is not None:
                imgs = [self._dhf_injector.apply(im, params) for im in imgs]
        if self.downup_p > 0 and rng.random() < self.downup_p:
            fct = float(rng.uniform(*self.downup))
            out = []
            for im in imgs:
                h, w = im.shape[:2]
                small = cv2.resize(
                    im,
                    (max(1, int(round(w / fct))), max(1, int(round(h / fct)))),
                    interpolation=cv2.INTER_AREA,
                )
                back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                out.append(back[:, :, None] if back.ndim == 2 else back)
            imgs = out
        if self.jpeg_p > 0 and rng.random() < self.jpeg_p:
            q = int(rng.integers(self.jpeg_quality[0], self.jpeg_quality[1] + 1))
            out = []
            for im in imgs:
                rgb = im.shape[-1] == 3
                enc = cv2.cvtColor(im, cv2.COLOR_RGB2BGR) if rgb else im
                ok, buf = cv2.imencode(".jpg", enc, [cv2.IMWRITE_JPEG_QUALITY, q])
                dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if ok else enc
                if rgb:
                    dec = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
                out.append(dec[:, :, None] if dec.ndim == 2 else dec)
            imgs = out
        return imgs
