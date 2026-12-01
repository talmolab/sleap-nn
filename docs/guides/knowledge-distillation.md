# Knowledge Distillation

Train a small centered-instance model with a larger trained one as its teacher. The
small model (the student) keeps its size and speed, and learns from the teacher's
confidence maps as well as from the labels.

---

## When to Use It

You have a centered-instance model that is accurate but too slow for what you need,
for example one with a large [pretrained backbone](pretrained-backbones.md), and you
need a small UNet that runs fast. Training the small model on the labels alone leaves
accuracy behind. Distillation passes on what the large model knows:

- **How sure it is.** A label says only "the nose is here". The teacher's map also says
  how confident it is, and where else the part might be.
- **On every augmented crop.** The teacher looks at exactly the crop the student is
  trained on, after rotation, scaling and intensity augmentation.

The teacher can also label unlabelled frames for you (run `sleap-nn track` with it and
train on its predictions). The two combine: pseudo-labels give the student more frames,
distillation gives it the teacher's maps on each of them.

---

## How It Works

On every training step:

1. **The teacher's crop.** The dataset cuts a second crop for the teacher, at its own
   crop size, from the same augmented frame and around the same center as the
   student's crop. So the student's crop is the middle of the teacher's.
2. **The teacher's maps** for that crop, under fp16 autocast on CUDA, with no gradients.
3. **On the student's grid.** Each map is blurred so its spot has the width of the
   student's label spots (both measured in frame pixels, so different `sigma`, `scale`
   and `output_stride` are fine). Each map keeps its peak height. Then it is sampled
   bilinearly at the student's output pixels.
4. **Peak floor.** A body part whose teacher peak is at least `peak_floor` is rescaled
   to a peak of 1, like a label. A fainter one (a part the teacher is unsure of) keeps
   its low peak.
5. **The loss:**

$$
\text{loss} = (1 - \alpha)\ \text{MSE}(\text{student}, \text{label maps}) + \alpha\ \text{MSE}(\text{student}, \text{teacher maps})
$$

Minimising both terms is the same as aiming at their weighted average, so with
`alpha: 0.5` the student aims halfway between the label and the teacher where they
disagree.

Validation, early stopping and the choice of `best.ckpt` are unchanged: they use the
label loss on the validation frames. The teacher is not trained, not saved in the
student's checkpoint, and adds nothing to the student's size or inference speed.
Training does get slower: the teacher runs on every training batch.

!!! note "Without the peak floor"
    With `peak_floor: 0`, the student copies the teacher's peak heights, which are
    usually below 1. More of its body parts then fall under the inference peak
    threshold (`0.2` by default) and are left out.

---

## Enabling in Config

```yaml
trainer_config:
  distillation:
    teacher_model_path: models/large_centered_instance
    alpha: 0.5
    peak_floor: 0.3
    teacher_crop_size: null  # null = the teacher's own crop_size
```

or on the command line:

```bash
sleap-nn train --config-dir configs --config-name student \
  trainer_config.distillation.teacher_model_path=models/large_centered_instance
```

Requirements:

- **Centered-instance models only**, with fixed-size crops
  (`preprocessing.crop_mode: fixed`, the default).
- **Body parts are matched by name.** The teacher must have every body part of the
  student; it may have more.
- **The teacher's crop** must be at least the student's `crop_size`. It is cut at the
  frame's pixel size and then resized by the teacher's own `preprocessing.scale`.
- **Starting point.** Fine-tuning an existing student (`pretrained_backbone_weights`
  and `pretrained_head_weights`) with a low learning rate is what was tested (results
  below). Training a student from scratch with a teacher was not tested to the end.

`train/label_loss` and `train/teacher_loss` are logged each epoch.

---

## Example Results

A 2-mouse, 8-camera dataset. The teacher: a centered-instance model with a pretrained
DINOv2-small backbone on 450 px crops at full resolution. The students: UNets on
320 px crops shrunk to 128 px (scale 0.4), with 16 or 24 filters, max stride 32.
Students were fine-tuned from models trained on the labels, with `alpha: 0.5`,
`peak_floor: 0.3` and a learning rate of 5e-5, for up to 80 epochs, on the labelled
frames plus about 27,000 frames pseudo-labelled by the teacher (kept only where 8
cameras agreed in 3D). Scored on 400 held-out labelled mice, every model with the same
centroid model, in PyTorch fp16:

| Centered-instance model | Wrong mouse (of 400) | Median error | Within 5 px | Median 3D error |
|---|---|---|---|---|
| Teacher (DINOv2-small) | 14 | 3.97 px | 54.0% | 4.19 mm |
| 24 filters, labels + earlier pseudo-labels | 23 | 5.97 px | 42.4% | 5.35 mm |
| 24 filters, more pseudo-labels, no teacher term | 20 | 5.33 px | 46.6% | 4.83 mm |
| 24 filters, more pseudo-labels, distilled | **14** | **4.90 px** | **49.6%** | **4.43 mm** |
| 16 filters, more pseudo-labels, no teacher term | 15 | 5.72 px | 44.0% | 5.27 mm |
| 16 filters, more pseudo-labels, distilled | 17 | 5.34 px | 46.4% | 5.21 mm |

"Within 5 px" counts body parts a model leaves out as misses. Most of the gain came
from the extra pseudo-labelled frames. The distilled rows trained for up to 80 epochs
and the rows without the teacher term for 40. Three more distilled 24-filter runs, with
other seeds and 40 epochs, scored 4.90–5.44 px and 4.56–4.88 mm, so the teacher's maps
helped at equal length too, by less. The 16-filter student put 2 more skeletons on the
wrong mouse with the teacher term than without, while its body parts came closer.
Each distilled row was picked by validation loss among its runs, never by these scores.

What did not help there: `alpha: 1` (no label term) and `peak_floor: 0`.
