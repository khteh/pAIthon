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

File	                    What each pixel contains	                                    Used by
..._gtFine_labelIds.png	    The class, e.g. 26 = car	                                    GauGAN, Pix2PixHD
..._gtFine_instanceIds.png	Which object it is, e.g. 26000 = first car, 26001 = second car	GauGAN (boundary map only), Pix2PixHD

The number is class x 1000 + a counter. Classes without separate objects, such as road (7) or sky (23), simply keep their class number.
An example: two parked cars that overlap in the photo.

labelIds:      26    26    26    26    26    26      one blue area, no border visible
instanceIds:   26000 26000 26000 26001 26001 26001   two cars
                               ↑ border

"gtFine/" folder: the files ending in _gtFine_labelIds.png are label maps.
Example:
data/CityScapes/gtFine/train/<city>/<city>_<sequence>_<frame>_gtFine_labelIds.png
data/CityScapes/gtFine/val/<city>/<city>_<sequence>_<frame>_gtFine_labelIds.png

Each one belongs to the photo with the same start of the file name, for example:

photo:      data/CityScapes/leftImg8bit/train/aachen/aachen_000000_000019_leftImg8bit.png
label map:  data/CityScapes/gtFine/train/aachen/aachen_000000_000019_gtFine_labelIds.png

"gtFine" is short for "ground truth, fine": people outlined every object in the photos by hand, in detail. It comes from the download gtFine_trainvaltest.zip

There are four files per photo in gtFine:

File ending	        What it holds	                                        Used by your code
_labelIds.png	    One class number per pixel, e.g. 7 = road, 26 = car	    Yes: this is the label map
_instanceIds.png	Which object each pixel belongs to, e.g. 26000, 26001	Yes: the boundary map is made from it
_color.png	        The label map in colours, for people to look at	        No
_polygons.json	    The hand-drawn outlines the other three are made from	No

- _labelIds.png  looks almost black, because the numbers only go up to 33. The coloured version in your validation images is made by ColouriseLabels, not read from _color.png.
- "test/" folder is not used. Cityscapes keeps those labels private, so its label maps are only placeholders.

"leftImg8bit/" holds the photos themselves: the street scenes filmed from a car. The first column of the validation images comes from there.

data/CityScapes/leftImg8bit/train/<city>/<city>_<sequence>_<frame>_leftImg8bit.png

The name describes the files:

left: the car had a stereo camera with two lenses, and these are the pictures from the left one. The label maps were drawn on these.
Img: image.
8bit: each colour value has 8 bits, so it goes from 0 to 255, as in an ordinary photo. The camera recorded 16 bits, and Cityscapes offers those versions as a separate download.

It has the same subfolders as gtFine:
Folder	Photos	Used for
train	2,975	Training GauGAN
val	    500	    Validation images and validation vgg, never for training
test	1,525	Not used, because their real label maps aren't public
"""
# Cityscapes colour for each label id 0..33 (cityscapesScripts' labels.py), to draw label maps; unknown ids are black
CITYSCAPES_COLOURS = numpy.array([
    (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), (111, 74, 0), (81, 0, 81), (128, 64, 128),      # 0-7: ..., dynamic, ground, road
    (244, 35, 232), (250, 170, 160), (230, 150, 140), (70, 70, 70), (102, 102, 156), (190, 153, 153),      # 8-13: sidewalk ... fence
    (180, 165, 180), (150, 100, 100), (150, 120, 90), (153, 153, 153), (153, 153, 153), (250, 170, 30),    # 14-19: guard rail ... traffic light
    (220, 220, 0), (107, 142, 35), (152, 251, 152), (70, 130, 180), (220, 20, 60), (255, 0, 0),            # 20-25: traffic sign ... rider
    (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 0, 90), (0, 0, 110), (0, 80, 100), (0, 0, 230), (119, 11, 32),  # 26-33: car ... bicycle
], dtype=numpy.uint8)

def ColouriseLabels(label_map):
    """
    A label map isn't a picture. For each pixel it only stores a class number: 7 for road, 26 for car, 23 for sky. 
    The function ColouriseLabels replaces each number with a colour so you can see it: purple for road, dark blue for car, light blue for sky.
    
    One-hot label maps (B, H, W, n_classes) -> RGB uint8 images (B, H, W, 3) in the Cityscapes colours.
    """
    label_map = numpy.asarray(label_map)
    ids = numpy.argmax(label_map, axis=-1)
    colours = numpy.zeros((label_map.shape[-1], 3), numpy.uint8)
    n = min(len(colours), len(CITYSCAPES_COLOURS))
    colours[:n] = CITYSCAPES_COLOURS[:n]
    rgb = colours[ids]
    rgb[label_map.max(axis=-1) == 0] = 0  # pixels with no label
    return rgb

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
        Returns:
            four separate arrays: (img, label, inst, bound)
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
        """
        'example' has no single shape: it's a tuple of arrays for one scene. What's in it depends on the generator:
        Array           GauGAN	                                                    Pix2PixHD (phase 1)
        Photo	        (128, 256, 3)	                                            (128, 256, 3)
        Label map	    (128, 256, 36), with the boundary map as the last channel	(128, 256, 35)
        Instance map	-	                                                        (128, 256, 1)
        Boundary map	-	                                                        (128, 256, 1)

        Every array is (height, width, channels). There's no batch dimension yet: collate_fn adds it afterwards.
        Decides once per scene: about half are mirrored, and the others stay as they are. It's decided again every time a scene is loaded, so the same scene can be mirrored in one epoch and not in the next.
        """
        batch = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        examples = [self.load_example(i) for i in batch]
        if self.flip:            
            # Mirror the photo and its maps together, so they stay aligned: every array is (H, W, C)
            # Height stays the same, width is reversed, channels stay the same.
            examples = [tuple(part[:, ::-1] for part in example) if numpy.random.random() < 0.5 else example
                        for example in examples]
        return self.collate_fn(examples) # Add batch dimension: (H, W, C) -> (B, H, W, C)

    def __len__(self):
        return math.ceil(len(self.examples) / self.batch_size)

    def on_epoch_end(self):
        if self.shuffle:
            numpy.random.shuffle(self.indices)

    @staticmethod
    def collate_fn(batch):
        # NumPy arrays: JAX takes them as they are, and TensorFlow ops convert them
        # Add batch dimension: (H, W, C) -> (B, H, W, C)
        return tuple(numpy.stack(parts, axis=0) for parts in zip(*batch))

class GauGANCityscapeDataGenerator(CityscapesDataGenerator):
    '''
    GauGAN defaults: fixed 256x512, returns (img, condition).
    condition: (B, H, W, n_classes + 1) float32: the one-hot label map, then the instance boundary map (0/1) as the last channel.
    The boundaries show where one object ends and the next begins, which the label map can't: a row of parked cars is one area of class car.
    '''
    def __init__(self, paths, img_size=(256, 512), n_classes=35, **kwargs):
        super().__init__(paths, n_classes=n_classes, img_size=img_size, with_instances=True, **kwargs)

    def load_example(self, idx):
        img, label, _, bound = super().load_example(idx) # drop the instance map
        return (img, numpy.concatenate((label, bound), axis=-1)) # 35 + 1 = 36 channels

class Pix2PixCityscapeDataGenerator(CityscapesDataGenerator):
    '''Pix2PixHD defaults: width 1024 keeping aspect ratio, returns (img, label, inst, bound).'''
    def __init__(self, paths, target_width=1024, n_classes=35, **kwargs):
        super().__init__(paths, n_classes=n_classes, target_width=target_width, with_instances=True, **kwargs)
