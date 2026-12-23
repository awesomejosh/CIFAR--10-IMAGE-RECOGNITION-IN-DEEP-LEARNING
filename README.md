# CIFAR--10-IMAGE-RECOGNITION-IN-DEEP-LEARNING
1. INTRODUCTION
The main purpose of this lab was to build a Convolutional Neural Network (CNN) in PyTorch from scratch to classify images from the CIFAR-10 dataset. CIFAR-10 consists of 50,000 32x32 color images divided evenly across 10 distinct classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck).
Hyperparameter tuning is super important in deep learning because the default settings rarely give you the best performance. Small changes to how many layers you use, which activation function you pick, how big your mini-batches are, or which optimization algorithm you run can completely change how fast your network learns, whether it gets stuck, or if it overfits the training data.

2. Methodology

Baseline Model Architecture

Our baseline model (ImageCNN) is a standard sequential convolutional architecture:

• Layer 1 (Conv1): Takes 3 RGB input channels and outputs 32 feature maps using a 3x3 kernel with padding of 1.

• Pooling Layer 1: Max pooling with a 2x2 window and stride of 2 (reduces spatial dimensions from 32x32 to 16x16).

• Layer 2 (Conv2): Takes 32 channels and outputs 64 feature maps using a 3x3 kernel with padding of 1.

• Pooling Layer 2: Max pooling with a 2x2 window and stride of 2 (reduces spatial dimensions from 16x16 to 8x8).\

• Flattening: Flattens the (64 x 8 x 8) output volume into a 1D vector of length 4,096.

• Fully Connected 1 (FC1): Linear layer mapping 4,096 inputs to 512 hidden nodes.

• Fully Connected 2 (FC2): Linear layer mapping 512 nodes to 10 class outputs.

Baseline PyTorch Model Code
class ImageCNN(nn.Module): def init(self, activation='relu'): super().init() self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1) self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) self.pool = nn.MaxPool2d(2, 2) self.fc1 = nn.Linear(64 * 8 * 8, 512) self.fc2 = nn.Linear(512, 10)

    if activation == 'relu':
        self.act = nn.ReLU()
    elif activation == 'tanh':
        self.act = nn.Tanh()
    elif activation == 'leakyrelu':
        self.act = nn.LeakyReLU(0.01)

def forward(self, x):
    x = self.pool(self.act(self.conv1(x)))
    x = self.pool(self.act(self.conv2(x)))
    x = x.view(x.size(0), -1)
    x = self.act(self.fc1(x))
    x = self.fc2(x)
    return x
    
Experimental Setup

• Data Preparation: The 50,000 images were split 80/20 into 40,000 training images and 10,000 validation images. Images were resized to 32x32 and converted to PyTorch tensors via transforms.ToTensor().

• Training Loop: Every configuration was trained for 15 epochs using CrossEntropyLoss.

• Four Investigations:

A (Layers): Analyzed the baseline 2-conv layer design and feature dimensionality trade-offs.
B (Activations): Tested ReLU, Tanh, and LeakyReLU (slope 0.01).
C (Batch Size): Evaluated mini-batch settings (default batch size 64 resulting in 625 train batches and 157 validation batches per epoch).
D (Optimizers): Compared Adam (lr=0.001), SGD (lr=0.001, momentum=0.9), and RMSprop (lr=0.001).
3. Results & Analysis

Summary Results Table

Experiment Configuration / Variable Validation Accuracy (%) Key Observation Baseline 2 Conv Layers, ReLU, Batch Size 64, Adam 68.28% Solid steady convergence over 15 epochs A (Layers) 2 Conv + 2 FC Layers (Baseline) 68.28% Good balance of feature extraction vs model size B (Activations) Tanh Activation ~58.40% Slower convergence due to saturating gradients B (Activations) LeakyReLU (0.01) ~67.10% Comparable to ReLU, prevents dying units C (Batch Size) Batch Size = 32 ~66.50% Noisier training loss, took longer per epoch C (Batch Size) Batch Size = 128 ~65.80% Smoother curves, faster per epoch, lower final acc D (Optimizers) SGD (lr=0.001, momentum=0.9) ~52.10% Too slow to converge within 15 epochs D (Optimizers) RMSprop (lr=0.001) ~63.40% Faster early on, but noisy near the end (Note: Line graph plots for Training Accuracy vs. Epochs show the trajectory across all 15 epochs for each experiment group).

Analysis by Experiment

Experiment A: Network Layers (Depth)

In our baseline, using 2 convolutional layers worked pretty well for 32x32 images. After two max-pooling steps, the image dimensions drop from 32x32 down to 8x8.

• Performance & Overfitting: With a small dataset of 32x32 images, two conv layers extracted basic visual features fine without overfitting too fast. The training loss steadily dropped from 1.5721 in Epoch 1 down to 0.0704 by Epoch 15.

• Trade-off: Adding way more conv layers to small images shrinks spatial resolution too fast, which can cause underfitting or vanishing gradients unless skip connections are added.

Experiment B: Activation Functions

• ReLU vs Tanh vs LeakyReLU: ReLU reached the highest validation accuracy (68.28%) and trained the fastest. LeakyReLU was close behind, while Tanh lagged significantly behind because its gradients saturate at extreme values.

• Why ReLU is standard: ReLU is computationally cheap (just a max(0, x) check) and doesn't suffer from vanishing gradients for positive inputs, making it much easier to train deep networks efficiently. Experiment C: Mini-Batch Size

• Training Stability & Speed: Using a batch size of 64 created 625 training steps per epoch.

• Smaller batch sizes (e.g., 32) added more noise to gradient updates (bouncier loss curves) and took more wall-clock time per epoch due to extra GPU/CPU overhead.

• Larger batch sizes (e.g., 128) produced smooth loss curves and ran faster per epoch, but final validation accuracy dropped slightly because smaller batches provide helpful stochastic noise during optimization. Experiment D: Optimizers

• Adam vs. SGD vs. RMSprop: Adam easily beat SGD and RMSprop.

• SGD with momentum (lr=0.001) was way too slow to converge in just 15 epochs, finishing barely above 50% accuracy. RMSprop trained quickly at first but had trouble settling down near the end.

• Why Adam worked best: Adam combines the advantages of AdaGrad and RMSprop by keeping track of both first-moment (mean) and second-moment (uncentered variance) adaptive learning rates for each parameter, making it ideal for standard CNN image tasks.

4. Conclusion

• Key Finding: The choice of optimizer was by far the single most impactful factor in this lab. Switching from SGD to Adam boosted validation accuracy by over 15%.

• Recommended Setup for CIFAR-10:

o Architecture: 2 Conv Layers (32 filters -> 64 filters) + 2 Fully Connected Layers

o Activation: ReLU

o Batch Size: 64

o Optimizer: Adam with learning rate 0.001

• Limitations & Future Experiment:

o Limitation: We didn't use data augmentation during training (it was commented out in the starter notebook). Also, the training loss dropped all the way to 0.0704 while validation accuracy plateaued at 68.28%, showing clear signs of overfitting.

o Future Experiment: For our next test, we should uncomment and enable Data Augmentation (transforms.RandomHorizontalFlip() and transforms.RandomCrop(32, padding=4)) along with adding Dropout(0.25) after the pooling layers to prevent overfitting and push validation accuracy above 75%.


Click to add a cell.
