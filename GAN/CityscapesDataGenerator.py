import math, os
import numpy
from PIL import Image
from keras.utils import PyDataset

IMG_SUFFIX = '_leftImg8bit.png'
LABEL_SUFFIX = '_gtFine_labelIds.png'
INST_SUFFIX = '_gtFine_instanceIds.png'
"""
SCENE: 
One photo together with its label map. For example, these two files are one scene:

leftImg8bit/val/.../xxx_leftImg8bit.png        (the photo)
gtFine/val/.../xxx_gtFine_labelIds.png         (its label map)

One example from the data generator, and in the GauGAN validation image it's one row.
"""
def scale_width(img, target_width, method):
    '''
    Function that scales an image to target_width while retaining aspect ratio.
    '''
    w, h = img.size
    if w == target_width: return img
    target_height = target_width * h // w
    return img.resize((target_width, target_height), method)

class CityscapesDataGenerator(PyDataset):
    '''
    Cityscapes data generator for GauGAN and Pix2PixHD (channels-last / NHWC).
    Values:
        paths: (a list of) paths to load examples from, a list or string
        n_classes: the number of object classes, a scalar
        img_size: (height, width) to resize every example to, a tuple (GauGAN style)
        target_width: width to resize to, keeping aspect ratio, a scalar (Pix2PixHD style)
                      (give img_size or target_width, or neither to keep the original size)
        with_instances: also load instance maps and return instance + boundary maps, a bool
        batch_size: number of examples per batch, a scalar
        shuffle: reshuffle the examples at the end of every epoch, a bool
        flip: mirror each example left-right with probability 0.5 every time it is loaded (training only), a bool
    Each item is one batch:
        with_instances=False -> (img, label)
        with_instances=True  -> (img, label, inst, bound)
        img:   (B, H, W, 3)         float32 in [-1, 1]
        label: (B, H, W, n_classes) float32 one-hot semantic label map
        inst:  (B, H, W, 1)         int32 instance ids
        bound: (B, H, W, 1)         float32 instance boundary map (0/1)
    '''
    def __init__(self, paths, n_classes=35, img_size=None, target_width=None,
                 with_instances=False, batch_size=1, shuffle=True, flip=False, **kwargs):
        super().__init__(**kwargs)
        if img_size is not None and target_width is not None:
            raise ValueError('Give either `img_size` or `target_width`, not both')

        self.n_classes = n_classes
        self.img_size = tuple(img_size) if img_size is not None else None
        self.target_width = target_width
        self.with_instances = with_instances
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.flip = flip

        # Collect list of examples
        self.examples = {}
        if isinstance(paths, str):
            self.load_examples_from_dir(paths)
        elif isinstance(paths, (list, tuple)):
            for path in paths:
                self.load_examples_from_dir(path)
        else:
            raise ValueError('`paths` should be a single path or list of paths')

        needed = {'orig_img', 'label_map'} | ({'inst_map'} if with_instances else set())
        incomplete = [p for p, e in self.examples.items() if not needed <= e.keys()]
        if incomplete:
            raise ValueError(f'{len(incomplete)} examples are missing one of {sorted(needed)}, '
                             f'e.g. {incomplete[0]}: {self.examples[incomplete[0]]}')
        if not self.examples:
            raise ValueError(f'No Cityscapes examples found in {paths}')
        self.examples = [self.examples[p] for p in sorted(self.examples)]
        self.indices = numpy.arange(len(self.examples))
        self.on_epoch_end()

    def load_examples_from_dir(self, abs_path):
        '''
        Given a folder of examples, this function collects paired examples by file-name prefix.
        '''
        if not os.path.isdir(abs_path):
            raise ValueError(f'{abs_path} is not a directory')

        suffixes = [(IMG_SUFFIX, 'orig_img'), (LABEL_SUFFIX, 'label_map')]
        if self.with_instances:
            suffixes.append((INST_SUFFIX, 'inst_map'))

        for root, _, files in os.walk(abs_path):
            for f in files:
                for suffix, attr in suffixes:
                    if f.endswith(suffix):
                        self.examples.setdefault(f[:-len(suffix)], {})[attr] = os.path.join(root, f)
                        break

    def _resize(self, img, method):
        if self.img_size is not None:
            h, w = self.img_size
            return img.resize((w, h), method)  # PIL takes (width, height)
        if self.target_width is not None:
            return scale_width(img, self.target_width, method)
        return img

    def load_example(self, idx):
        '''
        Loads one example as numpy arrays, each (H, W, C).
        '''
        example = self.examples[idx]

        # Load and resize: bicubic for the photo, nearest for maps so ids are never blended
        img = self._resize(Image.open(example['orig_img']).convert('RGB'), Image.Resampling.BICUBIC)
        label = self._resize(Image.open(example['label_map']), Image.Resampling.NEAREST)

        # Real image: [0, 255] -> [-1, 1]  (same as ToTensor + Normalize(0.5, 0.5))
        img = numpy.asarray(img, dtype=numpy.float32) / 127.5 - 1.0

        # Convert labels to one-hot vectors (ids outside [0, n_classes) become all-zero)
        label = numpy.asarray(label, dtype=numpy.int32)
        valid = (label >= 0) & (label < self.n_classes)
        label = numpy.eye(self.n_classes, dtype=numpy.float32)[numpy.clip(label, 0, self.n_classes - 1)] \
                * valid[..., None]

        if not self.with_instances:
            return (img, label)

        inst = self._resize(Image.open(example['inst_map']), Image.Resampling.NEAREST)
        inst = numpy.asarray(inst, dtype=numpy.int32)[..., None]

        # Convert instance map to instance boundary map
        bound = numpy.zeros(inst.shape, dtype=bool)
        h_diff = inst[:, 1:] != inst[:, :-1]
        v_diff = inst[1:, :] != inst[:-1, :]
        bound[:, 1:] |= h_diff
        bound[:, :-1] |= h_diff
        bound[1:, :] |= v_diff
        bound[:-1, :] |= v_diff
        return (img, label, inst, bound.astype(numpy.float32))

    def __getitem__(self, idx):
        batch = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        examples = [self.load_example(i) for i in batch]
        if self.flip:
            # Mirror the photo and its maps together, so they stay aligned: every array is (H, W, C)
            examples = [tuple(part[:, ::-1] for part in example) if numpy.random.random() < 0.5 else example
                        for example in examples]
        return self.collate_fn(examples)

    def __len__(self):
        return math.ceil(len(self.examples) / self.batch_size)

    def on_epoch_end(self):
        if self.shuffle:
            numpy.random.shuffle(self.indices)

    @staticmethod
    def collate_fn(batch):
        # NumPy arrays: JAX takes them as they are, and TensorFlow ops convert them
        return tuple(numpy.stack(parts, axis=0) for parts in zip(*batch))

class GauGANCityscapeDataGenerator(CityscapesDataGenerator):
    '''GauGAN defaults: fixed 256x512, returns (img, label).'''
    def __init__(self, paths, img_size=(256, 512), n_classes=35, **kwargs):
        super().__init__(paths, n_classes=n_classes, img_size=img_size, with_instances=False, **kwargs)

class Pix2PixCityscapeDataGenerator(CityscapesDataGenerator):
    '''Pix2PixHD defaults: width 1024 keeping aspect ratio, returns (img, label, inst, bound).'''
    def __init__(self, paths, target_width=1024, n_classes=35, **kwargs):
        super().__init__(paths, n_classes=n_classes, target_width=target_width, with_instances=True, **kwargs)
