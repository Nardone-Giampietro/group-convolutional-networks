# Group Equivariant Convolutional Networks

This computer vision project implements a group equivariant CNN in PyTorch and tests whether it can classify clothing images presented at orientations it did not see during training. It compares a `p4` group CNN with a standard CNN of the same parameter count on Fashion-MNIST.

[Open the Jupyter notebook](Group_Convolutional_Networks.ipynb)

## How group convolution works

The `p4` group combines planar translations with rotations through 0°, 90°, 180°, and 270°. A lifting convolution applies four rotated copies of each learned filter to the input image, producing a feature map with an orientation axis. Subsequent group convolutions preserve that axis. A right-angle rotation of the input rotates the spatial grid and cyclically shifts the orientation channels. The final pooling layer aggregates across orientations before classification.

![Lifting convolution gives the same output whether the input is rotated before convolution or the feature map is rotated afterward](assets/lifting-equivariance.png)

*The notebook checks equivariance with a 90° rotation of an off-center square. The two paths give identical outputs in this example.*

## Fashion-MNIST experiment

Both models have 393,290 trainable parameters. They train for 30 epochs on 50,000 upright images and use a further 10,000 upright images for validation. For the 10,000 test images, the transform chooses one of the four right-angle orientations at random for each image. [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)

![Five Fashion-MNIST test images, including rotated clothing items, with class IDs](assets/rotated-fashion-mnist.png)

| Model | Rotated test accuracy recorded in the notebook |
| --- | ---: |
| `p4` group CNN | **89.01%** |
| Standard CNN | 33.86% |

The `p4` model scores **55.15 percentage points** higher on the rotated test set in the recorded run. Both models use the checkpoint with the lowest validation loss.

| Training and validation loss for the `p4` CNN | Training and validation loss for the standard CNN |
| --- | --- |
| ![p4 CNN training and validation loss over 30 epochs](assets/p4-cnn-loss.png) | ![Standard CNN training and validation loss over 30 epochs](assets/standard-cnn-loss.png) |

## Run locally

From the repository folder, install the dependencies in a Python environment and open the notebook. Use the kernel from that environment.

```bash
python -m pip install torch torchvision numpy matplotlib tqdm ipywidgets jupyterlab
jupyter lab Group_Convolutional_Networks.ipynb
```

The notebook uses TorchVision to download Fashion-MNIST into `data/`. If the download mirror is unavailable, obtain the four `*.gz` files from the dataset repository and decompress them into `data/FashionMNIST/raw/`. [Fashion-MNIST data files](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)

- **Evaluate the supplied weights.** Run the notebook in order, skipping the two cells that call `training(...)` and the two cells that plot the training histories. Keep [`p4_model.pt`](p4_model.pt) and [`std_model.pt`](std_model.pt) next to the notebook.
- **Train from scratch.** Run all cells in order. Training writes the best weights to `p4_model.pt` and `std_model.pt`, replacing the supplied copies.

## Reference

Taco Cohen and Max Welling. *Group Equivariant Convolutional Networks*. ICML 2016. [Paper](https://proceedings.mlr.press/v48/cohenc16.html)
