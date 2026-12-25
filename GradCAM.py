import os
os.environ.setdefault("KERAS_BACKEND", "jax") # must be set before anything imports keras
import matplotlib.pyplot as plt, pandas as pd, numpy, cv2, jax
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm
from keras import Model, ops
from keras.utils import load_img, plot_model
from keras.applications.densenet import DenseNet121
from keras.layers import Dense, GlobalAveragePooling2D
from utils.FigureUtils import SaveOrShow
from utils.GPU import InitializeGPU
from utils.Plots import PlotClassFrequency
from utils.TermColour import bcolors
class GradCAM():
    """
    Grad-CAM, a powerful technique for interpreting Convolutional Neural Networks. Grad-CAM stands for Gradient-weighted Class Activation Mapping.
    CNN's are very flexible models and their great predictive power comes at the cost of losing interpretability (something that is true for all Artificial Neural Networks). 
    Grad-CAM attempts to solve this by giving us a graphical visualisation of parts of an image that are the most relevant for the CNN when predicting a particular class.
    """
    _path:str = None
    _labels = None
    _width:int = None
    _height:int = None
    _train_df = None
    _test_df = None
    _model: Model = None
    _feature_model: Model = None # image -> feature maps of the last convolutional block
    _head_model: Model = None # feature maps -> predictions
    def __init__(self, path:str, width:int, height:int):
        self._path = path
        self._width = width
        self._height = height
        self._PrepareData()

    def BuildModel(self):
        # create the base pre-trained model
        # weights=None: load_weights() below sets the weights of all the layers, these ones included
        base_model = DenseNet121(weights=None, include_top=False)
        # add a global spatial average pooling layer
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        # and a logistic layer
        predictions = Dense(len(self._labels), activation="sigmoid")(x)

        self._model = Model(inputs=base_model.input, outputs=predictions)
        self._model.load_weights("models/pretrained_model.h5")
        #self._model.summary()
        # Grad-CAM needs the gradient of a prediction with respect to the feature maps, in the middle of the network. jax.grad differentiates a function with respect to its input,
        # so split the network there: the feature maps are the output of the first part and the input of the second. Both share the layers, and the weights, of self._model.
        feature_maps = base_model.get_layer('conv5_block16_concat').output
        self._feature_model = Model(inputs=base_model.input, outputs=feature_maps)
        self._head_model = Model(inputs=feature_maps, outputs=predictions)
        # self._model.summary() Too long and senseless.
        plot_model(
            self._model,
            dpi=1000,
            to_file="output/DenseNetGradCAM.png",
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="T", # rankdir argument passed to PyDot, a string specifying the format of the plot: "TB" creates a vertical plot; "LR" creates a horizontal plot.
            expand_nested=True,
            show_layer_activations=True)

    def _Heatmap(self, feature_maps, category:int):
        """
        The Grad-CAM heatmap of one class: which parts of the image raise its prediction, between 0 and 1, at the image's size.

        Args:
            feature_maps: output of self._feature_model for a batch of one image: (1, h, w, channels)
            category: index of the class in self._labels
        """
        weights = [v.value for v in self._head_model.trainable_variables]
        other = [v.value for v in self._head_model.non_trainable_variables]
        def prediction(feature_maps):
            predictions, _ = self._head_model.stateless_call(weights, other, feature_maps, training=False)
            return predictions[0, category]
        # The gradients of the prediction with respect to the feature maps
        gradients = jax.grad(prediction)(feature_maps)
        # This is a vector where each entry is the mean intensity of the gradient
        # over a specific feature map channel
        pooled_grads = ops.mean(gradients, axis=(0, 1, 2))
        # We multiply each channel in the feature map array
        # by "how important this channel is" with regard to this class
        # then sum all the channels to obtain the heatmap class activation
        heatmap = ops.maximum(feature_maps[0] @ pooled_grads, 0) # ReLU so we only get positive importance
        heatmap = cv2.resize(ops.convert_to_numpy(heatmap), (self._width, self._height), interpolation=cv2.INTER_LINEAR)
        # For visualization purpose, we will also normalize the heatmap between 0 & 1. A heatmap without any positive importance stays all 0.
        return heatmap / max(heatmap.max(), 1e-12)

    def Evaluate(self, batch_size:int = 8):
        """
        AUC of each label on the test set (0.5: guessing, 1: perfect). The ROC curves are saved in output/GradCAM_ROC.png. Returns the AUCs: a series with a value for each label.
        An AUC of 0.779 means that if you pick one X-ray with a disease and one without, the model gives the higher probability to the right one about 78% of the time, averaged over the 14 diseases. 
        That is a much more modest result than the 0.85 to 0.95 on your three examples suggests.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        paths = [f"{self._path}/images-small/{img}" for img in self._test_df["Image"]]
        truth = self._test_df[self._labels].values
        predictions = numpy.concatenate([self._model.predict_on_batch(numpy.concatenate([self._load_image(path) for path in paths[i:i + batch_size]]))
                                        for i in range(0, len(paths), batch_size)])
        aucs = pd.Series(roc_auc_score(truth, predictions, average=None), index=self._labels)
        print(f"AUC on {len(paths)} test X-rays:")
        print(aucs.to_string(float_format="{:.3f}".format))
        print(f"{bcolors.OKGREEN}Mean AUC: {aucs.mean():.3f}{bcolors.DEFAULT}")
        self._PlotROCCurves(truth, predictions, aucs)
        return aucs

    def _PlotROCCurves(self, truth, predictions, aucs):
        """One plot for each label."""
        fig, axes = plt.subplots(3, 5, figsize=(16, 10), constrained_layout=True, sharex=True, sharey=True)
        axes = axes.flatten()
        for i, label in enumerate(tqdm(self._labels)):
            fpr, tpr, _ = roc_curve(truth[:, i], predictions[:, i])
            axes[i].plot(fpr, tpr, color="tab:blue", label="Model")
            axes[i].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Guessing")
            axes[i].set_title(f"{label.replace('_', ' ')}\nAUC {aucs[label]:.3f}", fontsize=13)
        # 14 labels on a 3 x 5 grid: the last place holds the legend
        axes[-1].axis("off")
        axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center", fontsize=14, frameon=False)
        fig.supxlabel("False-Positive Rate", fontsize=16)
        fig.supylabel("True-Positive Rate", fontsize=16)
        fig.suptitle(f"ROC curves on {len(truth)} test X-rays (mean AUC {aucs.mean():.3f})", fontsize=20, fontweight="bold")
        SaveOrShow(fig, "output/GradCAM_ROC.png")

    def compute_gradcam(self, img, selected_labels):
        """
        Compute GradCAM for many specified labels for an image of the test set. According to the notebook that pretrained_model.h5 comes from, the model was not trained on these patients.
        In the figure, the title of a heatmap is green if the patient has that disease, and black if not. https://keras.io/examples/vision/grad_cam/

        224 of the 420 test X-rays have more than one disease, but the old code kept only the first one, so it could have marked a correct prediction as wrong. 
        All of them are listed, and the colours mean:

        1. Green title: the patient has this disease.
        2. Black title: the patient doesn't have it.

        Red is gone. It marked a wrong top prediction, which doesn't make sense when several diseases can be true at once.

        Args:
            img (string): Image name we want to compute GradCAM for. It must be in test.csv
            selected_labels ([str]): The labels we want to compute the GradCAM for.
        """
        print(f"\n=== {self.compute_gradcam.__name__} ===")
        img_path = f"{self._path}/images-small/{img}"
        image = self._load_image(img_path, preprocess=False)
        image_normalized = self._load_image(img_path, preprocess=True)
        row = self._test_df[self._test_df["Image"] == img].iloc[0]
        truth = [label for label in self._labels if row[label] == 1] # An X-ray can have several diseases
        truth_str = ", ".join(truth).replace("_", " ")
        print(f"Image: {img} Ground Truth: {truth_str}")
        feature_maps = self._feature_model.predict_on_batch(image_normalized)
        predictions = self._head_model.predict_on_batch(feature_maps)[0] # (labels,)
        fig, ax = plt.subplots(1, 1 + len(selected_labels), constrained_layout=True, figsize=(16, 5)) # figsize = (width, height)
        ax[0].set_title('Original', fontsize=22)
        ax[0].imshow(image, cmap='gray')
        ax[0].axis("off")
        j = 1
        # Loop through all labels
        for category in tqdm(range(len(self._labels))): # complete this line
            # Compute CAM and show plots for each selected label.
            # Check if the label is one of the selected labels
            if self._labels[category] in selected_labels: # complete this line
                heatmap = self._Heatmap(feature_maps, category)
                label = self._labels[category]
                tqdm.write(f"{bcolors.OKGREEN if label in truth else bcolors.DEFAULT}Generating heatmap for class {label} (p={predictions[category]:.4f}), ground truth: {'yes' if label in truth else 'no'}{bcolors.DEFAULT}")
                ax[j].set_title(f"{label.replace('_', ' ')} ({predictions[category]:.4f})", fontsize=22, color="green" if label in truth else "black")
                ax[j].axis('off')
                ax[j].imshow(image, cmap='gray')
                # strength: heatmap x probability, on the same scale (0 to 1) for all the diseases, so that an unlikely disease looks faint. It sets the colour and alpha.
                # alpha: how much the colour covers the X-ray, for each pixel. 0 (only the X-ray) where the strength is 0, up to 0.7 (mostly colour) where it is 1.
                # To see where the model looked for an unlikely disease, draw the heatmap without multiplying it by the probability.
                strength = heatmap * predictions[category]
                ax[j].imshow(strength, cmap='magma', vmin=0, vmax=1, alpha=0.7 * strength)
                j += 1
        fig.suptitle(f"{img} (Ground truth: {truth_str})", fontsize=22, fontweight="bold")
        plt.savefig(f"output/{Path(img).stem}_heatmap.png")
        plt.close(fig)

    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        self._labels = ['Cardiomegaly', 'Emphysema', 'Effusion', 'Hernia', 'Infiltration', 'Mass', 'Nodule', 'Atelectasis',
                'Pneumothorax', 'Pleural_Thickening', 'Pneumonia', 'Fibrosis', 'Edema', 'Consolidation']
        print(f"{len(self._labels)} labels: {self._labels}")
        self._train_df = pd.read_csv(f"{self._path}/train-small.csv")
        self._test_df = pd.read_csv(f"{self._path}/test.csv")
        PlotClassFrequency(self._train_df[self._labels], f"Frequency of each class in {len(self._train_df)} training X-rays", ylabel="X-rays with the disease", path="output/DiseaseClassFrequency.png")

    def _load_image(self, path, preprocess=True):
        """
        Load an image and, if preprocess, normalize it with its own mean and standard deviation.

        Why not the same mean and standard deviation for all the images, e.g. those of 100 training images?
        1. The brightness and contrast (mean and standard deviation of the pixels, which are between 0 and 255) differ a lot between X-rays:
           in 30 random training images, the mean is between 91 and 163, and the standard deviation between 35 and 80.
           If every image is normalized with the same mean and standard deviation, a dark X-ray stays dark and a pale one stays pale.
           If each image is normalized with its own, every X-ray ends up with mean 0 and standard deviation 1.
        2. The brightness and contrast of an X-ray should not change the diagnosis. Test: make 30 copies of an X-ray, each with a different brightness and contrast,
           and predict the probability of the patient's disease for each copy. The lowest and highest of the 30 probabilities, which should be close together:

           X-ray (disease)                Every copy normalized with        Each copy normalized with
                                          mean 120.6 and std 59.9           its own mean and std
           00029108_002 (Edema)           0.58 to 0.94                      0.77 to 0.86
           00025810_000 (Cardiomegaly)    0.78 to 0.94                      0.85 to 0.93
           00009953_012 (Mass)            0.92 to 0.97                      0.96 to 0.97
           00004090_002 (Edema)           0.70 to 0.89                      0.68 to 0.86

           120.6 and 59.9 are the mean and standard deviation of all the pixels of the 30 training images in 1. put together.
           Each of the 30 copies has the brightness and contrast (mean and standard deviation) of one of those 30 images.
        3. pretrained_model.h5 separates X-rays with and without a disease slightly better. AUC on the 420 test images:

                                          Every image normalized with the   Each image normalized with
                                          mean and std of 100 training      its own mean and std
                                          images put together
           Mean of the 14 diseases        0.762                             0.779
           Biggest gain: Fibrosis         0.725                             0.777
           Biggest loss: Hernia           0.772                             0.761

           The AUC is higher for 12 of the 14 diseases, and lower for Hernia and Mass. With only 50 to 61 cases of each disease, the difference for a single disease
           can be due to chance. The conclusion rests on most of the diseases improving.

        How the three points fit together:
        Point	What it shows	                                Role
        1	    X-rays differ a lot in brightness and contrast	the problem
        2	With their own mean and std, the prediction depends less on brightness and contrast	how it helps
        3	The model tells sick from healthy slightly better	the result

        Only point 3 measures whether the predictions are right. Point 2 measures whether they're steady, which isn't the same: Mass was steadier in point 2, but its AUC didn't improve.
        """
        x = numpy.array(load_img(path, target_size=(self._height, self._width)))
        if preprocess:
            x = x.astype("float32")
            x = (x - x.mean()) / (x.std() + 1e-7)
            x = numpy.expand_dims(x, axis=0)
        return x

if __name__ == "__main__":
    InitializeGPU()
    gradcam = GradCAM("data/nih", 320, 320)
    gradcam.BuildModel()
    gradcam.Evaluate()
    # One X-ray for each of 3 diseases: the first in test.csv with only that disease, and with that disease ranked first of the 14 by the model.
    # They show correct predictions. See Evaluate() for how often the model is right.
    gradcam.compute_gradcam("00025810_000.png", ['Cardiomegaly', 'Mass', 'Edema'])
    gradcam.compute_gradcam("00009953_012.png", ['Cardiomegaly', 'Mass', 'Edema'])
    gradcam.compute_gradcam("00029108_002.png", ['Cardiomegaly', 'Mass', 'Edema'])
