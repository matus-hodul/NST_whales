# Original training notebook

`training.ipynb` is the original training notebook, kept for reference.
It is the copy in `Whales_Dev_Code.zip` (`Training/training.ipynb`).
Its outputs were cleared. The code is unchanged.
The configuration cell holds the settings of the last run made with it. They are not the settings of any detector in the paper.

## The accumulating-folder bug

Cell 2 creates `training_splits/train|val|test/whale|nonwhale` with `exist_ok=True`.
It then copies the selected images into these folders.
The folders are never emptied.
So each new run in the same folder also trains, validates and tests on the images of all earlier runs.
The originally submitted detectors were most likely trained this way.

## Where the retrained version differs

The detectors in the revised paper were retrained with `../train_detector.py`, `../make_splits.py` and `../decode_t8.py`.
They keep the original recipe: the same VGG16 model and head, two phases (50 epochs with the base frozen, then 20 epochs with block 5 unfrozen), SGD with learning rate 1e-4 and momentum 0.9, binary cross-entropy, batch size 90, the same augmentation, `steps_per_epoch = N // 90`, and the same 70/20/10 split with `random.seed(1337)`.

They differ in these points:

1. No split folders. `make_splits.py` writes the file list of each split, and `decode_t8.py` turns each list into arrays. Each detector sees only its own images.
2. The bank listing is sorted before the seeded shuffle, because the original `os.listdir` order cannot be reproduced. macOS `._` files are ignored.
3. Images are decoded with Pillow as Keras `load_img` does (RGB), resized to 224 with `prep.resize224` (bilinear, the same resize as the test tiles), then fed to the same `ImageDataGenerator` with `.flow()` instead of `.flow_from_directory()`. The decoded images were checked against `load_img` for every image.
4. Every detector uses the same non-whale bank (`water_fixed`: the `water_mixed` windows cut again with the fixed stretch). Test tiles near these non-whale tiles are left out of scoring (`6_scoring/a2_mask.py`).
5. Each detector is trained five times, with `keras.utils.set_random_seed(S)` for S = 1337 to 1341, and with TensorFlow op determinism on. The original code seeded only the split.
6. The VGG16 ImageNet weights are read from a local file.
7. Technical changes for the container's Keras 3.3.2: a callback that resets the validation iterator (monitoring only), a checkpoint at the end of phase 1, and checks of the number of optimizer steps.

8. Training and inference prepare images the same way: `prep.preprocess` (Keras VGG16 `preprocess_input`) after augmentation in training, and on every test tile in inference. The original notebook subtracted no mean in training, while the original inference subtracted one.
