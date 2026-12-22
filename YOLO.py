import numpy
from utils.TermColour import bcolors
#from yad2k.models.keras_yolo import yolo_head
#from yad2k.utils.utils import draw_boxes, get_colors_for_classes, scale_boxes, read_classes, read_anchors, preprocess_image
# YOLO's post-processing in NumPy: it runs after the model, on the NumPy output of model.predict(), whatever the Keras backend.
# Outside a compiled function, the number of boxes that survive each step can depend on the image: inside jax.jit, every array's shape must be fixed.

"""
Compute box scores by doing the elementwise product as described in Figure 4 ( 𝑝×𝑐 ).
The following code may help you choose the right operator:

a = rng.standard_normal((19, 19, 5, 1))
b = rng.standard_normal((19, 19, 5, 80))
c = a * b # shape of c will be (19, 19, 5, 80)
This is an example of broadcasting (multiplying vectors of different sizes).

For each box, find:

the index of the class with the maximum box score

the corresponding box score

Useful References

numpy.argmax
numpy.max
Helpful Hints

For the axis parameter of argmax and max, if you want to select the last axis, one way to do so is to set axis=-1. This is similar to Python array indexing, where you can select the last position of an array using arrayname[-1].
Applying max normally collapses the axis for which the maximum is applied. keepdims=False is the default option, and allows that dimension to be removed. You don't need to keep the last dimension after applying the maximum here.
Create a mask by using a threshold. As a reminder: (numpy.array([0.9, 0.3, 0.4, 0.5, 0.1]) < 0.4) returns: [False, True, False, False, True]. The mask should be True for the boxes you want to keep.

Use boolean indexing to apply the mask to box_class_scores, boxes and box_classes to filter out the boxes you don't want. You should be left with just the subset of boxes you want to keep.

Boolean indexing: array[mask] keeps the elements of array where mask is True. The mask covers the first axes of the array, and the remaining axes are kept:
with a mask of shape (19, 19, 5) and k True values, box_class_scores[mask] has shape (k,), and boxes[mask] has shape (k, 4).
"""
def yolo_filter_boxes(boxes, box_confidence, box_class_probs, threshold = .6):
    """Filters YOLO boxes by thresholding on object and class confidence.
    
    Arguments:
        boxes -- tensor of shape (19, 19, 5, 4) containing the midpoint and dimensions (𝑏𝑥,𝑏𝑦,𝑏ℎ,𝑏𝑤) for each of the 5 boxes in each cell.
        box_confidence -- tensor of shape (19, 19, 5, 1) containing 𝑝𝑐 (confidence probability that there's some object) for each of the 5 boxes predicted in each of the 19x19 cells.
        box_class_probs -- tensor of shape (19, 19, 5, 80) containing the "class probabilities" (𝑐1,𝑐2,...𝑐80) for each of the 80 classes for each of the 5 boxes per cell.
        threshold -- real value, if [ highest class probability score < threshold],
                     then get rid of the corresponding box

    Returns:
        scores -- tensor of shape (None,), containing the class probability score for selected boxes
        boxes -- tensor of shape (None, 4), containing (b_x, b_y, b_h, b_w) coordinates of selected boxes
        classes -- tensor of shape (None,), containing the index of the class detected by the selected boxes

    Note: "None" is here because you don't know the exact number of selected boxes, as it depends on the threshold. 
    For example, the actual output size of scores would be (10,) if there are 10 boxes.
    """
    print(f"\n=== {yolo_filter_boxes.__name__} ===")
    boxes, box_confidence, box_class_probs = numpy.asarray(boxes), numpy.asarray(box_confidence), numpy.asarray(box_class_probs)
    # Step 1: Compute box scores
    ##(≈ 1 line)
    box_scores = box_confidence * box_class_probs
    #print(f"box_scores: {box_scores.shape}")
    # Step 2: Find the box_classes using the max box_scores, keep track of the corresponding score
    ##(≈ 2 lines)
    # IMPORTANT: set axis to -1
    box_classes = numpy.argmax(box_scores, axis=-1)
    box_class_scores = numpy.max(box_scores, axis=-1) #, keepdims=True)
    #print(f"box_classes: {box_classes.shape}")
    #print(box_classes[0,0,0])
    #print(f"box_class_scores: {box_class_scores.shape}")
    #print(box_class_scores[0])
    # Step 3: Create a filtering mask based on "box_class_scores" by using "threshold". The mask should have the
    # same dimension as box_class_scores, and be True for the boxes you want to keep (with probability >= threshold)
    ## (≈ 1 line)
    filtering_mask = (box_class_scores >= threshold)
    #print(f"filtering_mask: {filtering_mask.shape}")
    # Step 4: Apply the mask to box_class_scores, boxes and box_classes
    ## (≈ 3 lines)
    # Indexing with a boolean mask keeps the boxes where the mask is True: shape (k,), (k, 4) and (k,) for k selected boxes
    scores = box_class_scores[filtering_mask]
    #print(f"scores: {scores.shape}")
    boxes = boxes[filtering_mask]
    classes = box_classes[filtering_mask]
    return scores, boxes, classes

def IoU(box1, box2):
    """Implement the intersection over union (IoU) between box1 and box2

    Arguments:
    box1 -- first box, (box1_x1, box1_y1, box1_x2, box_1_y2)
    box2 -- second box, (box2_x1, box2_y1, box2_x2, box2_y2), or an array of shape (n, 4) of boxes: then the IoU of box1 with each of them
    The corners can come in either order: (x1, x2) is the same box side as (x2, x1).
    Returns:
    the IoU, or an array of shape (n,) of them. 0 for boxes that don't overlap, or only touch at an edge or a vertex.
    """
    box1, box2 = numpy.asarray(box1, dtype=float), numpy.asarray(box2, dtype=float)
    x1_min, x1_max = numpy.minimum(box1[..., 0], box1[..., 2]), numpy.maximum(box1[..., 0], box1[..., 2])
    y1_min, y1_max = numpy.minimum(box1[..., 1], box1[..., 3]), numpy.maximum(box1[..., 1], box1[..., 3])
    x2_min, x2_max = numpy.minimum(box2[..., 0], box2[..., 2]), numpy.maximum(box2[..., 0], box2[..., 2])
    y2_min, y2_max = numpy.minimum(box2[..., 1], box2[..., 3]), numpy.maximum(box2[..., 1], box2[..., 3])
    # The intersection is the box between the larger of the 2 minimums and the smaller of the 2 maximums, on each axis. Negative: no overlap
    inter_width = numpy.maximum(0.0, numpy.minimum(x1_max, x2_max) - numpy.maximum(x1_min, x2_min))
    inter_height = numpy.maximum(0.0, numpy.minimum(y1_max, y2_max) - numpy.maximum(y1_min, y2_min))
    inter_area = inter_width * inter_height
    # Calculate the Union area by using Formula: Union(A,B) = A + B - Inter(A,B)
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    # compute the IoU. 0 when both boxes have no area
    return numpy.divide(inter_area, union_area, out=numpy.zeros_like(inter_area), where=union_area > 0)
"""
The key steps are as follows:

Select the box with the highest score.
Compute the overlap of this box with all other boxes of the same class. Remove any boxes that significantly overlap (IoU > iou_threshold).
Repeat the process: go back to step 1 with the boxes that remain, until no boxes are left or max_boxes boxes have been kept.
This process effectively eliminates boxes that overlap significantly with the selected boxes, leaving only the "best" candidates.

For implementation, consider using a divide-and-conquer approach:

Divide all the boxes by class.
Apply non-max suppression for each class individually.
Finally, merge the results from each class into a single set of boxes.
This approach is recommended for the upcoming exercise, as it simplifies the implementation while ensuring accuracy across multiple classes.


Exercise 3 - yolo_non_max_suppression
yolo_non_max_suppression() is written with NumPy and the IoU() function above, which takes one box and an array of boxes, and returns the IoU with each of them.

Reference documentation:

numpy.unique(classes)
  The classes that have boxes, each once and sorted.
numpy.flatnonzero(classes == label)
  The indices of the True values: the boxes of one class.
numpy.argsort(-scores, kind="stable")
  The indices that sort the scores, the highest first: argsort sorts in ascending order, so sort the negative scores.
  kind="stable" keeps boxes with equal scores in their original order.
IoU(boxes[best], boxes[indices])
  The IoU of the best box with each remaining box. IoU(...) <= iou_threshold is the mask of the boxes to keep.
array[indices]
  Indexing with an array of indices selects those elements, in that order: scores[nms_indices], boxes[nms_indices] and classes[nms_indices].
"""
def yolo_non_max_suppression(scores, boxes, classes, max_boxes = 10, iou_threshold = 0.5):
    """
    Applies Non-max suppression (NMS) to set of boxes
    
    Arguments:
    scores -- tensor of shape (None,), output of yolo_filter_boxes()
    boxes -- tensor of shape (None, 4), output of yolo_filter_boxes() that have been scaled to the image size (see later)
    classes -- tensor of shape (None,), output of yolo_filter_boxes()
    max_boxes -- integer, maximum number of predicted boxes you'd like
    iou_threshold -- real value, "intersection over union" threshold used for NMS filtering
    
    Returns:
    scores -- tensor of shape (None, ), predicted score for each box
    boxes -- tensor of shape (None, 4), predicted box coordinates
    classes -- tensor of shape (None, ), predicted class for each box
    
    Note: The "None" dimension of the output tensors has obviously to be less than max_boxes. Note also that this
    function will transpose the shapes of scores, boxes, classes. This is made for convenience.
    """
    print(f"\n=== {yolo_non_max_suppression.__name__} ===")
    boxes = numpy.asarray(boxes, dtype=numpy.float32)
    scores = numpy.asarray(scores, dtype=numpy.float32)
    classes = numpy.asarray(classes)
    nms_indices = []
    classes_labels = numpy.unique(classes) # Get unique classes
    print(f"boxes: {boxes.shape}, scores: {scores.shape}, classes: {classes}, classes_labels: {classes_labels}")

    for label in classes_labels:
        print(f"Process label: {label}...")
        # The indices of this class's boxes, the highest score first
        indices = numpy.flatnonzero(classes == label)
        indices = indices[numpy.argsort(-scores[indices], kind="stable")]
        # Greedy non-max suppression: keep the best remaining box, drop the boxes that overlap it by more than iou_threshold, repeat
        kept = []
        while indices.size and len(kept) < max_boxes:
            best, indices = indices[0], indices[1:]
            kept.append(best)
            indices = indices[IoU(boxes[best], boxes[indices]) <= iou_threshold]
        nms_indices.extend(kept)

    nms_indices = numpy.array(nms_indices, dtype=int)
    scores = scores[nms_indices]
    boxes = boxes[nms_indices]
    classes = classes[nms_indices]

    # Sort by scores and return the top max_boxes
    sort_order = numpy.argsort(-scores, kind="stable")[:max_boxes]
    return scores[sort_order], boxes[sort_order], classes[sort_order]

def yolo_boxes_to_corners(box_xy, box_wh):
    """Convert YOLO box predictions to bounding box corners."""
    box_mins = box_xy - (box_wh / 2.)
    box_maxes = box_xy + (box_wh / 2.)

    return numpy.concatenate([
        box_mins[..., 1:2],  # y_min
        box_mins[..., 0:1],  # x_min
        box_maxes[..., 1:2],  # y_max
        box_maxes[..., 0:1]  # x_max
    ], axis=-1)
"""
takes the output of the YOLO encoding and filters the boxes using score threshold and NMS. There's just one last implementational detail you have to know. There're a few ways of representing boxes, such as via their corners or via their midpoint and height/width. YOLO converts between a few such formats at different times, using the following functions (which are provided):

boxes = yolo_boxes_to_corners(box_xy, box_wh) 
which converts the yolo box coordinates (x,y,w,h) to box corners' coordinates (x1, y1, x2, y2) to fit the input of yolo_filter_boxes

boxes = scale_boxes(boxes, image_shape)
YOLO's network was trained to run on 608x608 images. If you are testing this data on a different size image -- for example, the car detection dataset had 720x1280 images -- this step rescales the boxes so that they can be plotted on top of the original 720x1280 image.
"""
def scale_boxes(boxes, image_shape):
    """ Scales the predicted boxes in order to be drawable on the image"""
    height = float(image_shape[0])
    width = float(image_shape[1])
    image_dims = numpy.array([[height, width, height, width]], dtype=numpy.float32) # (1, 4)
    boxes = boxes * image_dims
    return boxes

def yolo_eval(yolo_outputs, image_shape = (720, 1280), max_boxes=10, score_threshold=.6, iou_threshold=.5):
    """
    Converts the output of YOLO encoding (a lot of boxes) to your predicted boxes along with their scores, box coordinates and classes.
    
    Arguments:
    yolo_outputs -- output of the encoding model (for image_shape of (608, 608, 3)), contains 4 tensors:
                    box_xy: tensor of shape (None, 19, 19, 5, 2)
                    box_wh: tensor of shape (None, 19, 19, 5, 2)
                    box_confidence: tensor of shape (None, 19, 19, 5, 1)
                    box_class_probs: tensor of shape (None, 19, 19, 5, 80)
    image_shape -- tensor of shape (2,) containing the input shape, in this notebook we use (608., 608.) (has to be float32 dtype)
    max_boxes -- integer, maximum number of predicted boxes you'd like
    score_threshold -- real value, if [ highest class probability score < threshold], then get rid of the corresponding box
    iou_threshold -- real value, "intersection over union" threshold used for NMS filtering
    
    Returns:
    scores -- tensor of shape (None, ), predicted score for each box
    boxes -- tensor of shape (None, 4), predicted box coordinates
    classes -- tensor of shape (None,), predicted class for each box
    """
    # Retrieve outputs of the YOLO model (≈1 line)
    box_xy, box_wh, box_confidence, box_class_probs = (numpy.asarray(output) for output in yolo_outputs)
    
    # Convert boxes to be ready for filtering functions (convert boxes box_xy and box_wh to corner coordinates)
    boxes = yolo_boxes_to_corners(box_xy, box_wh)
    
    # Use the function `yolo_filter_boxes` you've implemented to perform Score-filtering with a threshold of score_threshold
    scores, boxes, classes = yolo_filter_boxes(boxes, # Use boxes
                                  box_confidence, # Use box confidence
                                  box_class_probs, # Use box class probability
                                  score_threshold  # Use threshold=score_threshold
                                 )
    
    # Scale boxes back to original image shape.
    boxes = scale_boxes(boxes, image_shape)
    
    # Use the function `yolo_non_max_suppression` you've implemented to perform Non-max suppression with 
    # maximum number of boxes set to max_boxes and a threshold of iou_threshold
    scores, boxes, classes = yolo_non_max_suppression(scores, # Use scores
                                  boxes, # Use boxes
                                  classes, # Use classes
                                  max_boxes, # Use max boxes
                                  iou_threshold  # Use iou_threshold=iou_threshold
                                 )
    return scores, boxes, classes

# Drawing helpers for the test figures. matplotlib is imported inside them, so the YOLO functions above don't depend on it.
_BLUE, _ORANGE, _INK, _MUTED, _GRID = "#257de0", "#f47230", "#1a1a1a", "#6b6b6b", "#e5e5e5"

def _draw_box(ax, box, color, dashed=False):
    """Draws box (x1, y1, x2, y2) with a translucent fill, or as a dashed outline only"""
    from matplotlib.patches import Rectangle
    x1, y1, x2, y2 = box
    xy, width, height = (min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1)
    if not dashed:
        ax.add_patch(Rectangle(xy, width, height, facecolor=color, alpha=0.3, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle(xy, width, height, facecolor="none", edgecolor=color, linewidth=2, linestyle="--" if dashed else "-", zorder=2))

def _draw_overlap(ax, box1, box2):
    """Hatches the intersection of 2 boxes, if it has an area"""
    from matplotlib.patches import Rectangle
    x1, y1 = max(min(box1[0], box1[2]), min(box2[0], box2[2])), max(min(box1[1], box1[3]), min(box2[1], box2[3]))
    x2, y2 = min(max(box1[0], box1[2]), max(box2[0], box2[2])), min(max(box1[1], box1[3]), max(box2[1], box2[3]))
    if x2 > x1 and y2 > y1:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="none", edgecolor=_INK, hatch="///", linewidth=0, zorder=3))

def _label_box(ax, box, other, text, y_down=False):
    """Writes text inside box, in its corner farthest from the centre of the other box. y_down: the y axis points down, as in an image"""
    x1, x2 = sorted((box[0], box[2]))
    y1, y2 = sorted((box[1], box[3]))
    centre_x, centre_y = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
    left, low = abs(x1 - centre_x) > abs(x2 - centre_x), abs(y1 - centre_y) >= abs(y2 - centre_y)
    x = x1 + 0.06 * (x2 - x1) if left else x2 - 0.06 * (x2 - x1)
    y = y1 + 0.08 * (y2 - y1) if low else y2 - 0.08 * (y2 - y1)
    vertical = ("top" if low else "bottom") if y_down else ("bottom" if low else "top")
    ax.text(x, y, text, color=_INK, fontsize=10, ha="left" if left else "right", va=vertical, zorder=4)

def yolo_filter_boxes_test():
    rng = numpy.random.default_rng(1)
    box_confidence = rng.normal(1, 4, (19, 19, 5, 1)).astype(numpy.float32)
    boxes = rng.normal(1, 4, (19, 19, 5, 4)).astype(numpy.float32)
    box_class_probs = rng.normal(1, 4, (19, 19, 5, 80)).astype(numpy.float32)
    scores, boxes, classes = yolo_filter_boxes(boxes, box_confidence, box_class_probs, threshold = 0.5)

    print("scores[2] = " + str(scores[2]))
    print("boxes[2] = " + str(boxes[2]))
    print("classes[2] = " + str(classes[2]))
    print("scores.shape = " + str(scores.shape))
    print("boxes.shape = " + str(boxes.shape))
    print("classes.shape = " + str(classes.shape))
    assert numpy.all(scores >= 0.5) and boxes.shape == (scores.shape[0], 4) and classes.shape == scores.shape, f"{bcolors.FAIL}Wrong filtering: {scores.shape}, {boxes.shape}, {classes.shape}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}yolo_filter_boxes keeps the {scores.shape[0]} boxes with a score of at least 0.5{bcolors.DEFAULT}")

def IoUTest():
    cases = [] # (title, box1, box2) of each test case, for the figure
    box1 = (2, 1, 4, 3)
    box2 = (1, 2, 3, 4)
    cases.append(("Crossing", box1, box2))

    print("iou for intersecting boxes = " + str(IoU(box1, box2)))
    assert IoU(box1, box2) < 1, "The intersection area must be always smaller or equal than the union area."
    assert numpy.isclose(IoU(box1, box2), 0.14285714), "Wrong value. Check your implementation. Problem with intersecting boxes"

    ## Test case 2: boxes do not intersect
    box1 = (1,2,3,4)
    box2 = (5,6,7,8)
    cases.append(("Separate", box1, box2))
    print("iou for non-intersecting boxes = " + str(IoU(box1,box2)))
    assert IoU(box1, box2) == 0, "Intersection must be 0"

    ## Test case 3: boxes intersect at vertices only
    box1 = (1,1,2,2)
    box2 = (2,2,3,3)
    cases.append(("Touch at a vertex", box1, box2))
    print("iou for boxes that only touch at vertices = " + str(IoU(box1,box2)))
    assert IoU(box1, box2) == 0, "Intersection at vertices must be 0"

    ## Test case 4: boxes intersect at edge only
    box1 = (1,1,3,3)
    box2 = (2,3,3,4)
    cases.append(("Touch at an edge", box1, box2))
    print("iou for boxes that only touch at edges = " + str(IoU(box1,box2)))
    assert IoU(box1, box2) == 0, "Intersection at edges must be 0"    

    ## Test case 5: one box inside the other: the intersection is the smaller box
    box1 = (0,0,10,10)
    box2 = (2,2,3,3)
    cases.append(("One inside the other", box1, box2))
    print("iou for a box inside another = " + str(IoU(box1,box2)))
    assert numpy.isclose(IoU(box1, box2), 0.01), f"{bcolors.FAIL}A 1x1 box inside a 10x10 box should have an IoU of 1/100: {IoU(box1, box2)}{bcolors.DEFAULT}"

    ## Test case 6: one box crosses the other's whole height
    box1 = (0,0,4,4)
    box2 = (1,-1,3,5)
    cases.append(("One across the other", box1, box2))
    print("iou for a box across another = " + str(IoU(box1,box2)))
    assert numpy.isclose(IoU(box1, box2), 0.4), f"{bcolors.FAIL}Intersection 2x4 = 8, union 16 + 12 - 8 = 20, so the IoU should be 0.4: {IoU(box1, box2)}{bcolors.DEFAULT}"

    ## Test case 7: a box against several boxes at once
    ious = IoU((0,0,10,10), numpy.array([(2,2,3,3), (20,20,30,30), (0,0,10,10)]))
    assert numpy.allclose(ious, [0.01, 0, 1]), f"{bcolors.FAIL}Wrong IoUs against an array of boxes: {ious}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}IoU is right for crossing, separate, touching, nested and identical boxes, one at a time or as an array{bcolors.DEFAULT}")

    # The figure: each test case's boxes, with their intersection hatched
    import matplotlib.pyplot as plt
    from utils.FigureUtils import SaveOrShow
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, (title, box1, box2) in zip(axes.flat, cases):
        _draw_box(ax, box1, _BLUE)
        _draw_box(ax, box2, _ORANGE)
        _draw_overlap(ax, box1, box2)
        _label_box(ax, box1, box2, "box1")
        _label_box(ax, box2, box1, "box2")
        xs, ys = [box1[0], box1[2], box2[0], box2[2]], [box1[1], box1[3], box2[1], box2[3]]
        pad = 0.15 * max(max(xs) - min(xs), max(ys) - min(ys))
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_aspect("equal")
        ax.grid(color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{title}\nIoU = {float(IoU(box1, box2)):.3g}", color=_INK, fontsize=12)
    fig.suptitle("IoU test cases: intersection (hatched) ÷ union of the two boxes", fontsize=14, color=_INK, fontweight="bold")
    SaveOrShow(fig, "output/YOLO/IoU_tests.png")

def yolo_non_max_suppression_test():
    cases = [] # (title, classes, iou_threshold, the scores kept) of each call, for the figure
    scores = numpy.array([0.855, 0.828])
    boxes = numpy.array([[0.45, 0.2,  1.01, 2.6], [0.42, 0.15, 1.7, 1.01]])
    classes = numpy.array([0, 1])

    print(f"iou:    \t{IoU(boxes[0], boxes[1])}")

    # It must return both boxes, as they belong to different classes: boxes of different classes are never compared, whatever the iou_threshold
    scores2, boxes2, classes2 = yolo_non_max_suppression(scores, boxes, classes, iou_threshold = 0.9)
    cases.append(("Different classes", [0, 1], 0.9, scores2))

    assert numpy.allclose(scores2, [0.855, 0.828]), f"Wrong value on scores {scores2}"
    assert numpy.allclose(boxes2, [[0.45, 0.2,  1.01, 2.6], [0.42, 0.15, 1.7, 1.01]]), f"Wrong value on boxes {boxes2}"
    assert numpy.array_equal(classes2, [0, 1]), f"Wrong value on classes {classes2}"

    scores2, boxes2, classes2 = yolo_non_max_suppression(scores, boxes, classes, iou_threshold = 0.1)
    cases.append(("Different classes", [0, 1], 0.1, scores2))

    assert numpy.allclose(scores2, [0.855, 0.828]), f"Wrong value on scores {scores2}"
    assert numpy.allclose(boxes2, [[0.45, 0.2,  1.01, 2.6], [0.42, 0.15, 1.7, 1.01]]), f"Wrong value on boxes {boxes2}"
    assert numpy.array_equal(classes2, [0, 1]), f"Wrong value on classes {classes2}"

    classes = numpy.array([0, 0])

    # Both boxes belong to the same class, and their IoU (0.228) is over the iou_threshold (0.15): the box with the lower score is suppressed
    scores2, boxes2, classes2 = yolo_non_max_suppression(scores, boxes, classes, iou_threshold = 0.15)
    cases.append(("Same class", [0, 0], 0.15, scores2))

    assert numpy.allclose(scores2, [0.855]), f"Wrong value on scores {scores2}"
    assert numpy.allclose(boxes2, [[0.45, 0.2,  1.01, 2.6]]), f"Wrong value on boxes {boxes2}"
    assert numpy.array_equal(classes2, [0]), f"Wrong value on classes {classes2}"

    # Only the box with the higher score is left
    print(f"scores:  \t{scores2}")
    print(f"boxes:  \t{boxes2}")     
    print(f"classes:\t{classes2}")

    # Both boxes belong to the same class, but their IoU (0.228) is under the iou_threshold (0.9): neither box is suppressed
    scores2, boxes2, classes2 = yolo_non_max_suppression(scores, boxes, [0, 0], iou_threshold = 0.9)
    cases.append(("Same class", [0, 0], 0.9, scores2))

    assert numpy.allclose(scores2, [0.855, 0.828]), f"Wrong value on scores {scores2}"
    assert numpy.allclose(boxes2, [[0.45, 0.2,  1.01, 2.6], [0.42, 0.15, 1.7, 1.01]]), f"Wrong value on boxes {boxes2}"
    assert numpy.array_equal(classes2, [0, 0]), f"Wrong value on classes {classes2}"
    print(f"{bcolors.OKGREEN}yolo_non_max_suppression keeps boxes of different classes, and drops a box that overlaps a better one of the same class{bcolors.DEFAULT}")

    # The figure: the 2 boxes in each call, the kept ones filled, a dropped one dashed. The boxes are (y1, x1, y2, x2), and y points down, as in an image
    import matplotlib.pyplot as plt
    from utils.FigureUtils import SaveOrShow
    iou = float(IoU(boxes[0], boxes[1]))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout="constrained")
    for ax, (title, labels, threshold, kept_scores) in zip(axes.flat, cases):
        for i, color in ((0, _BLUE), (1, _ORANGE)):
            y1, x1, y2, x2 = boxes[i]
            other_y1, other_x1, other_y2, other_x2 = boxes[1 - i]
            kept = numpy.isclose(kept_scores, scores[i]).any()
            _draw_box(ax, (x1, y1, x2, y2), color if kept else _MUTED, dashed=not kept)
            _label_box(ax, (x1, y1, x2, y2), (other_x1, other_y1, other_x2, other_y2), f"class {labels[i]}, score {scores[i]}\n{'kept' if kept else 'dropped'}", y_down=True)
        ax.set_xlim(0.05, 2.7)
        ax.set_ylim(0.35, 1.8)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.grid(color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("x", color=_MUTED)
        ax.set_ylabel("y", color=_MUTED)
        if labels[0] != labels[1]:
            rule = "different classes are never compared"
        elif iou > threshold:
            rule = f"IoU {iou:.3f} > {threshold}: the lower score is dropped"
        else:
            rule = f"IoU {iou:.3f} ≤ {threshold}: both kept"
        ax.set_title(f"{title}, iou_threshold = {threshold}\n{rule}", color=_INK, fontsize=12)
    fig.suptitle(f"Non-max suppression test cases: two boxes with an IoU of {iou:.3f}", fontsize=14, color=_INK, fontweight="bold")
    SaveOrShow(fig, "output/YOLO/NMS_tests.png")

def yolo_eval_test():
    rng = numpy.random.default_rng(1)
    yolo_outputs = tuple(rng.normal(1, 4, shape).astype(numpy.float32) for shape in ((19, 19, 5, 2), (19, 19, 5, 2), (19, 19, 5, 1), (19, 19, 5, 80)))
    scores, boxes, classes = yolo_eval(yolo_outputs)
    print("scores[2] = " + str(scores[2]))
    print("boxes[2] = " + str(boxes[2]))
    print("classes[2] = " + str(classes[2]))
    print("scores.shape = " + str(scores.shape))
    print("boxes.shape = " + str(boxes.shape))
    print("classes.shape = " + str(classes.shape))

    assert scores.shape == (10,), f"{bcolors.FAIL}Wrong shape {scores.shape}{bcolors.DEFAULT}"
    assert boxes.shape == (10, 4), f"{bcolors.FAIL}Wrong shape {boxes.shape}{bcolors.DEFAULT}"
    assert classes.shape == (10,), f"{bcolors.FAIL}Wrong shape {classes.shape}{bcolors.DEFAULT}"
    assert numpy.all(numpy.diff(scores) <= 0), f"{bcolors.FAIL}The boxes should be sorted by score, the highest first: {scores}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}yolo_eval returns the 10 best boxes, sorted by score{bcolors.DEFAULT}")

    # The following assertions need np.random.seed(10)
    #assert numpy.isclose(scores[2].numpy(), 171.60194), "Wrong value on scores"
    #assert numpy.allclose(boxes[2].numpy(), [-1240.3483, -3212.5881, -645.78, 2024.3052]), "Wrong value on boxes"
    #assert numpy.isclose(classes[2].numpy(), 16), "Wrong value on classes"    

if __name__ == "__main__":
    yolo_filter_boxes_test()
    IoUTest()
    yolo_non_max_suppression_test()
    yolo_eval_test()