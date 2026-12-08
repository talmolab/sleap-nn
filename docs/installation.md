# Installation

## Before You Start

SLEAP-NN uses [**uv**](https://docs.astral.sh/uv/) for installation and environment management. If you're coming from conda/pip, this section explains why.

??? question "Why uv?"

    **GPU dependencies are complex.** PyTorch requires matching CUDA versions, platform-specific wheels, and careful index configuration. Traditional pip/conda installs often result in CPU-only PyTorch or version conflicts.

    **uv solves this** with the `--torch-backend` flag:

    - `auto` – Detects your GPU and installs the right PyTorch
    - `cu130` / `cu128` – Explicit CUDA versions
    - `cpu` – CPU-only (smaller install)

    **One command, correct GPU support.** No manual index URLs or environment debugging.

    !!! info "uv version requirement"
        The `--torch-backend` flag for `uv tool install` requires **uv 0.9.20+**. Run `uv self update` if you encounter errors.

??? question "Can I still use pip/conda?"

    Yes. See the [pip installation](#pip) section below. You'll need to manually configure PyTorch index URLs.

---

## Install SLEAP-NN

=== "Linux / Windows"

    **Step 1: Install uv**

    === "Linux / macOS / WSL"
        ```bash
        curl -LsSf https://astral.sh/uv/install.sh | sh
        ```

    === "Windows (PowerShell)"
        ```powershell
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        ```

    **Step 2: Install sleap-nn**

    !!! warning "Python 3.14 not supported"
        If you don't have Python installed, uv will automatically download the latest version (Python 3.14), which is not yet supported. Add `--python 3.13` to specify a compatible version:
        ```bash
        uv tool install --python 3.13 sleap-nn --torch-backend auto
        ```

    ```bash
    uv tool install sleap-nn --torch-backend auto
    ```

    This auto-detects your GPU and installs the correct PyTorch build. You can also specify a backend explicitly:

    ```bash
    # Explicit CUDA 13.0
    uv tool install sleap-nn --torch-backend cu130

    # CPU-only (smaller install)
    uv tool install sleap-nn --torch-backend cpu
    ```

    **Step 3: Verify**

    ```bash
    sleap-nn system
    ```

=== "macOS"

    **Step 1: Install uv**

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    **Step 2: Install sleap-nn**

    !!! warning "Python 3.14 not supported"
        If you don't have Python installed, uv will automatically download the latest version (Python 3.14), which is not yet supported. Add `--python 3.13` to specify a compatible version:
        ```bash
        uv tool install --python 3.13 sleap-nn
        ```

    ```bash
    uv tool install sleap-nn
    ```

    !!! note "Apple Silicon"
        PyTorch uses Metal Performance Shaders (MPS) for GPU acceleration on M1/M2/M3 Macs. No additional configuration needed.

    **Step 3: Verify**

    ```bash
    sleap-nn system
    ```

=== "CPU Only"

    **Step 1: Install uv**

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    **Step 2: Install sleap-nn**

    !!! warning "Python 3.14 not supported"
        If you don't have Python installed, uv will automatically download the latest version (Python 3.14), which is not yet supported. Add `--python 3.13` to specify a compatible version:
        ```bash
        uv tool install --python 3.13 sleap-nn --torch-backend cpu
        ```

    ```bash
    uv tool install sleap-nn --torch-backend cpu
    ```

    **Step 3: Verify**

    ```bash
    sleap-nn system
    ```

---

## Optional Extras

Some features need packages the default install leaves out. Add them as extras:

```bash
uv tool install "sleap-nn[backbones]" --torch-backend auto   # uv
pip install "sleap-nn[backbones]"                             # pip
```

| Extra | Needed for |
|-------|------------|
| `backbones` | Pretrained Hugging Face / timm backbones, including every ViT backbone (DINOv2, DINOv3, ...) and the `bbox_detr` box detector |
| `export` / `export-gpu` | ONNX export and ONNX Runtime (CPU / GPU) |
| `tensorrt` | TensorRT engines (Linux and Windows) |
| `coco` | `pycocotools`, only to cross-check the built-in COCO evaluator |
| `sam` / `sam3` | SAM-prompted segmentation |
| `share` | Uploading models to SLEAP Share with [`sleap-nn share`](reference/cli.md#sleap-nn-share) |

## Which PyTorch Build You Get

- **`uv tool install ... --torch-backend auto`** picks the PyTorch build that fits the
  GPU and driver uv detects; `--torch-backend cu130`, `cu128` or `cpu` chooses one.
- **From source**, `uv sync` installs the CUDA 13.0 build on Linux and Windows x86-64
  (and the MPS build on macOS). This is the build sleap-nn is developed and tested
  with. See [From Source](#from-source) for other builds.
- **pip** installs whatever PyTorch build pip resolves from the indexes it is given.
  That may not be the CUDA version your driver supports. Run `sleap-nn system` to see
  which build you have, and use one of the index URLs in [pip](#pip) to choose.

## Pretrained Weights

Pretrained backbones are not shipped with sleap-nn. They are downloaded on first use
and cached: Hugging Face Hub models (DINOv2, DINOv3, ConvNeXtV2, ...) under
`~/.cache/huggingface`, and the ImageNet weights of the ConvNeXt and Swin backbones
through torchvision. Each set of weights comes under its publisher's own terms, which
apply to your trained models too. In particular, the DINOv3 weights, which the config
generator's default `bbox_detr` preset and the ViT sample configs use, are under Meta's
DINOv3 License, not an open-source licence. The short names that
`sleap-nn import-rfdetr` accepts (`nano`, `small`, `medium`, `large`) are RF-DETR's
Apache-2.0 checkpoints; a Hub id or directory you pass instead carries its own
licence, which sleap-nn does not check.
The licence of each tested backbone is listed in
[Pretrained Backbones](guides/pretrained-backbones.md#tested-model-families); read
the model card before you redistribute a model trained from it.

---

## Updating


=== "Update to latest"
    ```bash
    uv tool upgrade sleap-nn
    ```

    !!! note
        This preserves the torch backend from your original installation. If you need to change the torch backend, use the reinstall option.

=== "Update to specific version"
    ```bash
    uv tool install "sleap-nn==0.1.0" --torch-backend auto --force
    ```

=== "Reinstall (fix issues)"
    ```bash
    uv tool install sleap-nn --torch-backend auto --reinstall
    ```

    !!! tip "When to use `--reinstall`"
        Use this when you've updated CUDA drivers, changed GPUs, or have import errors.

=== "Downgrade"
    ```bash
    uv tool install "sleap-nn==0.0.5" --torch-backend auto --force
    ```

=== "Uninstall"
    ```bash
    uv tool uninstall sleap-nn
    ```

---

## Pre-release Versions

Pre-releases are alphas (`X.Y.ZaN`, for example `0.4.0a3`). Install one by its
version:

```bash
# uv: name sleap-io's pre-release as well. sleap-io is a dependency of sleap-nn, and
# uv takes a dependency's pre-release only when you ask for it.
uv tool install "sleap-nn==0.4.0a3" --with "sleap-io>=0.10.0a1" --torch-backend auto

# uv in an environment
uv pip install "sleap-nn==0.4.0a3" "sleap-io>=0.10.0a1" --torch-backend auto

# pip: the pinned version is enough (pip takes the sleap-io pre-release that
# sleap-nn's requirement names)
pip install "sleap-nn==0.4.0a3"
```

!!! note "Avoid `--prerelease allow` and `pip --pre`"
    They also install pre-releases of unrelated dependencies (for example release
    candidates of omegaconf, protobuf or sympy). Name the two packages instead, as
    above.

---

## Alternative Methods

### uvx (No Install)

Run sleap-nn without permanent installation. Each command creates a temporary environment.

```bash
# Train
uvx --from sleap-nn --torch-backend auto sleap-nn train --config config.yaml

# Inference
uvx --from sleap-nn --torch-backend auto sleap-nn predict -i video.mp4 -m models/
```

!!! tip "Always latest"
    uvx uses the latest version each run. Great for testing or one-off tasks.

---

### pip

Use pip when working within conda/mamba environments.

**Create environment:**

```bash
conda create -n sleap-nn python=3.13
conda activate sleap-nn
```

**Install with GPU support:**

=== "Default (PyPI)"
    ```bash
    pip install sleap-nn
    ```

    !!! note
        PyTorch wheels on PyPI include CUDA support on Linux and Windows. This is the simplest option and works for most users.

=== "CUDA 12.8"
    ```bash
    pip install sleap-nn \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu128
    ```

=== "CUDA 11.8"
    ```bash
    pip install sleap-nn \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cu118
    ```

=== "CPU Only"
    ```bash
    pip install sleap-nn \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cpu
    ```

=== "macOS"
    ```bash
    pip install sleap-nn
    ```

!!! tip "Other CUDA versions"
    You can install any CUDA version supported by PyTorch by changing the index URL. Replace `cu128` with your desired version (e.g., `cu124`, `cu121`, `cu118`). See [PyTorch Get Started](https://pytorch.org/get-started/locally/) for available versions.

**Verify:**

```bash
sleap-nn system
```

---

### From Source

For development and contributing.

**Step 1: Clone repository**

```bash
git clone https://github.com/talmolab/sleap-nn.git
cd sleap-nn
```

**Step 2: Install uv (if needed)**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Step 3: Install in development mode**

```bash
uv sync
```

`gpu` is a **default dependency group**, so a plain `uv sync` installs the
CUDA 13.0 build on Windows/Linux x86-64 (and the Apple-MPS build on macOS)
automatically, and `uv run` keeps it. A GPU is not required — the CUDA wheel
also runs on CPU.

??? note "Escape hatch: CPU-only wheel or a specific CUDA version"
    Drop the default group with `--no-group gpu` and add an extra:

    | Command | Backend |
    |---------|---------|
    | `uv sync --no-group gpu --extra cpu` | smaller CPU-only wheel (also Linux aarch64) |
    | `uv sync --no-group gpu --extra torch-cuda128` | CUDA 12.8 |
    | `uv sync --no-group gpu --extra torch-cuda118` | CUDA 11.8 |

    The `gpu` / `torch-cuda130` extras (`uv sync --extra gpu`) resolve to the same
    cu130 wheel as the default group, so they don't need `--no-group gpu`. On
    Windows the CUDA runtime (incl. cuDNN) ships *inside* the torch wheel; on Linux
    `nvidia-cudnn-cu13` is a separate dependency.

**Step 4: Run commands**

```bash
uv run sleap-nn --help
```

```bash
uv run pytest tests/
```

See [Contributing](https://github.com/talmolab/sleap-nn/blob/main/CONTRIBUTING.md) for development guidelines.

---

## System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Python | 3.11 | 3.13 |
| RAM | 8 GB | 16+ GB |

!!! note "Apple Silicon"
    M1/M2/M3 Macs are fully supported via Metal Performance Shaders (MPS).

!!! warning "Python 3.14"
    Not yet supported. Use `--python 3.13` with uv commands.

---

## Troubleshooting

??? question "Command not found after install"

    Restart your terminal or source your shell config:

    ```bash
    source ~/.bashrc  # or ~/.zshrc on macOS
    ```

    Verify the tool is installed:

    ```bash
    uv tool list
    ```

??? question "CUDA not detected"

    1. **Check NVIDIA drivers:**
       ```bash
       nvidia-smi
       ```

    2. **Check sleap-nn detects CUDA:**
       ```bash
       sleap-nn system
       ```

    3. **Reinstall with explicit CUDA version:**
       ```bash
       uv tool install sleap-nn --torch-backend cu128 --reinstall
       ```

??? question "Import errors or missing modules"

    Reinstall sleap-nn:

    ```bash
    uv tool install sleap-nn --torch-backend auto --reinstall
    ```

??? question "Wrong Python version"

    Specify the Python version explicitly:

    ```bash
    uv tool install --python 3.13 sleap-nn --torch-backend auto
    ```

??? question "uv version too old"

    The `--torch-backend` flag requires uv 0.9.20+.

    ```bash
    # Check version
    uv --version

    # Update uv
    uv self update
    ```

---

## Next Steps

<div class="grid cards" markdown>

-   :material-rocket-launch: **Quick Start**

    Train your first model in 5 minutes.

    [:octicons-arrow-right-24: Get started](getting-started/quickstart.md)

-   :material-school: **Your First Model**

    Complete walkthrough from data to predictions.

    [:octicons-arrow-right-24: Tutorial](getting-started/first-model.md)

</div>
