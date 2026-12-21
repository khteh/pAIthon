import glob, matplotlib.pyplot as plt, imageio, imageio.v3 as iio
from .TermColour import bcolors
#import tkinter as tk
from tkinter import *
from PIL import Image as PILImage, ImageTk
import io    

def show_graph(graph, title: str):
    root = Tk()
    root.title(title)
    
    # Get the image in memory buffer
    img_bytes = graph.get_graph().draw_mermaid_png()
    img_buffer = io.BytesIO()
    img_buffer.write(img_bytes)
    # graph.get_graph().draw_mermaid_png(img_buffer)

    img_buffer.seek(0)
    
    img = PILImage.open(img_buffer)
    #img.show() This does NOT block
    img = ImageTk.PhotoImage(img)
    panel = Label(root, image=img)
    panel.pack(side="bottom", fill="both", expand="yes")
    # Save the PNG data to a file
    with open(f"output/{title}.png", "wb") as f:
        f.write(img_bytes)
    root.mainloop()# This blocks

def ShowImage(path: int):
  image = iio.imread(path)
  plt.figure(figsize=(10, 10))
  plt.tight_layout(pad=0.1,rect=[0, 0, 1, 0.98]) #[left, bottom, right, top]
  plt.axis('off')
  plt.imshow(image)
  plt.show()

def CreateGIF(gif_path: str, input_images: str, duration:float = 0.2):
    """
    Use imageio to create an animated gif using the images saved during training.
    """
    filenames = glob.glob(input_images)
    filenames = sorted(filenames)
    images = [iio.imread(f) for f in filenames]
    # Save the frames as a GIF that plays once (loop=1)
    imageio.mimsave(gif_path, images, duration=duration, loop=1)
    print(f"{bcolors.OKGREEN}{gif_path} created successfully!{bcolors.DEFAULT}")

# Assuming 'images' is a TensorFlow tensor of shape (batch_size, H, W, C)
def make_image_grid(images, num_rows, num_cols):
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 2, num_rows * 2))
    axes = axes.flatten()
    for i, img in enumerate(images):
        if i < len(axes):
            axes[i].imshow(img.numpy()) # .numpy() to convert tensor to numpy array for matplotlib
            axes[i].axis('off')
    plt.tight_layout()
    plt.show()

def show_tensor_images(image_tensor, num_images=16, nrow=4, to_file: str = None):
    '''
    Function for visualizing images: Given a tensor of images in [-1, 1] with shape (batch_size, H, W, C), number of images,
    and images per row, plots the images in an uniform grid.
    to_file: save the grid to this file instead of showing it, so training scripts don't stop and wait for a window to be closed.
    '''
    import numpy
    from pathlib import Path
    images = numpy.clip((numpy.asarray(image_tensor, dtype=numpy.float32)[:num_images] + 1) / 2, 0, 1)
    n, h, w, c = images.shape
    ncol = min(nrow, n)
    rows = -(-n // ncol)
    grid = numpy.zeros((rows * h, ncol * w, c), dtype=numpy.float32)
    for i, img in enumerate(images):
        r, col = divmod(i, ncol)
        grid[r * h:(r + 1) * h, col * w:(col + 1) * w] = img
    fig = plt.figure(figsize=(ncol * w / 100, rows * h / 100), dpi=100)
    plt.imshow(grid.squeeze(), cmap='gray' if c == 1 else None)
    plt.axis('off')
    if to_file:
        Path(to_file).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(to_file, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    else:
        plt.show()
