"""TASK-008 S2 (DEC-008; RUN_LOG §1.3): the single input-preparation module used by training and inference.

resize224(rgb_u8)  : cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR) on an RGB uint8 image (any size), uint8
                     out. Used for the inference pre-224 cache (run_T2_preprocess.py) and for every training image
                     (decode_t8.py). cv2 exists only in envs/pdfmath.
preprocess(x)      : keras.applications.vgg16.preprocess_input on a float32 copy (RGB -> BGR, ImageNet mean
                     subtracted: the preprocessing the ImageNet VGG16 weights expect). Used by train_detector.py (as the
                     ImageDataGenerator preprocessing_function, applied after augmentation) and run_z_infer.py.
                     Works on one image (H, W, 3) or a batch (N, H, W, 3); never modifies its input. Container only.
Imports are lazy so each environment needs only its own half."""
import numpy as np

SIZE = (224, 224)


def resize224(rgb_u8):
    import cv2
    x = np.ascontiguousarray(rgb_u8)
    assert x.dtype == np.uint8 and x.ndim == 3 and x.shape[2] == 3, (x.dtype, x.shape)
    return cv2.resize(x, SIZE, interpolation=cv2.INTER_LINEAR)


def preprocess(x):
    from keras.applications.vgg16 import preprocess_input
    return preprocess_input(np.array(x, dtype=np.float32, copy=True))
