# Experiment 8: Object Detection Using CNN

## Aim

To implement CNN-based object detection using
the Pascal VOC dataset and detect objects
within images using bounding boxes and
class labels.

## Software Requirements

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow
- Google Colab with GPU recommended

## Theory

### Convolutional Neural Network

A Convolutional Neural Network (CNN) is
a deep learning architecture designed
to learn spatial features from images.

CNNs automatically extract features
such as edges, textures, shapes and
complex object representations.

## Object Detection

Object detection is a computer vision
task that identifies and localizes
objects within an image.

An object detection model predicts:

1. Object class
2. Bounding box coordinates
3. Confidence score

## Image Classification vs Object Detection

| Image Classification | Object Detection |
|----------------------|------------------|
| Predicts image class | Predicts object classes |
| Does not localize objects | Localizes objects |
| Usually one image-level prediction | Supports multiple objects |
| Produces class probabilities | Produces labels, boxes and scores |

## Bounding Box

A bounding box is a rectangular region
that represents the location of an object.

The bounding box format used is:

    [xmin, ymin, xmax, ymax]

Where:

- xmin: Left boundary
- ymin: Top boundary
- xmax: Right boundary
- ymax: Bottom boundary

## CNN Components

### Convolutional Layer

Extracts spatial features using
trainable filters.

### Activation Function

Introduces nonlinearity into the network.

ReLU:

    f(x) = max(0, x)

### Pooling Layer

Reduces spatial dimensions of feature maps.

### Feature Extraction

Transforms images into useful feature
representations for object detection.

## Faster R-CNN

Faster R-CNN is a two-stage object
detection architecture.

Its main components are:

1. CNN backbone
2. Feature Pyramid Network
3. Region Proposal Network
4. RoI Align
5. Classification head
6. Bounding box regression head

## Model Architecture

    Input Image
         |
         v
    ResNet-50 CNN Backbone
         |
         v
    Feature Pyramid Network
         |
         v
    Region Proposal Network
         |
         v
    RoI Align
         |
         v
    Classification and Box Regression
         |
         v
    Detected Objects

## ResNet-50

ResNet-50 is a convolutional neural
network that uses residual connections.

Residual connections help improve
gradient propagation in deep networks.

## Feature Pyramid Network

A Feature Pyramid Network combines
features at different spatial scales.

It helps detect objects of different sizes.

## Region Proposal Network

The Region Proposal Network generates
candidate regions that may contain objects.

## RoI Align

Region of Interest Align extracts
fixed-size features from proposed
object regions while preserving
spatial alignment.

## Transfer Learning

Transfer learning uses knowledge
learned from an existing model to
perform a related task.

This experiment initializes Faster R-CNN
with pretrained COCO detection weights.

The classification and bounding box
prediction head is replaced to support
Pascal VOC classes.

The resulting detector is fine-tuned
using Pascal VOC training images.

This is not training from scratch.

## Dataset

Pascal VOC 2007 Object Detection Dataset.

| Property | Value |
|----------|-------|
| Training images | 2501 |
| Validation images | 2510 |
| Testing images | 4952 |
| Object categories | 20 |
| Annotation format | XML |
| Background class | 1 |
| Total model classes | 21 |

The default experiment uses subsets
of the original training and validation
splits to reduce computational cost.

The test split is not used.

## Pascal VOC Object Classes

1. Aeroplane
2. Bicycle
3. Bird
4. Boat
5. Bottle
6. Bus
7. Car
8. Cat
9. Chair
10. Cow
11. Dining table
12. Dog
13. Horse
14. Motorbike
15. Person
16. Potted plant
17. Sheep
18. Sofa
19. Train
20. TV monitor

Class index 0 represents background.

## Data Preprocessing

1. Download Pascal VOC 2007.
2. Load images and XML annotations.
3. Convert images to RGB.
4. Extract object class labels.
5. Extract bounding box coordinates.
6. Convert images to floating-point tensors.
7. Convert annotations into PyTorch tensors.
8. Preserve difficult-object annotations
   for evaluation.
9. Create training and validation loaders.

The Faster R-CNN model internally handles
image resizing and normalization.

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Architecture | Faster R-CNN |
| Backbone | ResNet-50 FPN |
| Pretrained weights | COCO |
| Dataset | Pascal VOC 2007 |
| Default training samples | 1000 |
| Default validation samples | 250 |
| Batch size | 2 |
| Epochs | 5 |
| Optimizer | SGD |
| Learning rate | 0.005 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Random seed | 42 |
| Visualization confidence | 0.5 |

## Object Detection Loss

Faster R-CNN combines multiple losses:

1. Region proposal objectness loss
2. Region proposal bounding box loss
3. Object classification loss
4. Bounding box regression loss

Total loss is the sum of these components.

## Intersection over Union

Intersection over Union (IoU) measures
the overlap between two bounding boxes.

    IoU = Intersection Area / Union Area

IoU ranges from zero to one.

Higher IoU indicates better overlap.

## Non-Maximum Suppression

Non-Maximum Suppression (NMS) removes
redundant overlapping predictions.

It retains high-confidence detections
and suppresses lower-confidence boxes
that overlap excessively.

## Evaluation Metrics

### Precision

    Precision = TP / (TP + FP)

Measures the proportion of positive
predictions that are correct.

### Recall

    Recall = TP / (TP + FN)

Measures the proportion of actual
objects that are successfully detected.

### Average Precision

Average Precision summarizes the
precision-recall relationship for
an object class.

### Mean Average Precision

Mean Average Precision is the average
of Average Precision across evaluated
object classes.

The experiment uses:

- mAP across IoU thresholds 0.50 to 0.95
- mAP at IoU 0.50
- mAP at IoU 0.75
- Mean Average Recall

TorchMetrics COCO-style evaluation
is used on Pascal VOC annotations.

Difficult objects are marked as crowd
regions for evaluation. This is an
educational approximation and does not
reproduce the official VOC evaluation
protocol exactly.

## Algorithm

1. Import required libraries.
2. Load Pascal VOC dataset.
3. Extract XML annotations.
4. Convert images and annotations to tensors.
5. Create training and validation loaders.
6. Load pretrained Faster R-CNN.
7. Replace the detection prediction head.
8. Configure the optimizer.
9. Train the detector.
10. Calculate detection losses.
11. Evaluate validation predictions.
12. Calculate mAP and recall.
13. Visualize ground truth bounding boxes.
14. Visualize predicted bounding boxes.
15. Save trained model weights and reports.

## Complexity Analysis

Approximate convolutional layer complexity:

    O(H * W * K^2 * Cin * Cout)

Where:

- H and W are output dimensions.
- K is the convolution kernel size.
- Cin is the input channel count.
- Cout is the output channel count.

Overall detection complexity depends on
image resolution, backbone architecture,
feature maps and region proposals.

## Applications

- Autonomous vehicles
- Traffic monitoring
- Industrial inspection
- Robotics
- Retail inventory management
- Agricultural monitoring
- Wildlife monitoring
- Image analysis

## Advantages

- Detects multiple objects within an image.
- Predicts object locations and classes.
- Supports objects of different sizes.
- Transfer learning reduces training effort.

## Limitations

- Requires annotated training data.
- Training can be computationally expensive.
- Small or occluded objects may be missed.
- Predictions can contain false positives.
- Performance depends on dataset quality.
- Subset evaluation is not an official
  full-dataset benchmark.

## Result

A CNN-based Faster R-CNN object detector
is implemented using Pascal VOC 2007.

The detector is fine-tuned to predict
object classes and bounding boxes.

Performance is evaluated using mAP,
recall and visual detection results.

Actual measurements must be recorded
after executing the program.

## References

1. Faster R-CNN: Towards Real-Time Object
   Detection with Region Proposal Networks.

   https://arxiv.org/abs/1506.01497

2. Deep Residual Learning for Image Recognition.

   https://arxiv.org/abs/1512.03385

3. Feature Pyramid Networks for Object Detection.

   https://arxiv.org/abs/1612.03144

4. Pascal VOC Dataset.

   http://host.robots.ox.ac.uk/pascal/VOC/

5. Torchvision Object Detection Documentation.

   https://pytorch.org/vision/stable/models/faster_rcnn.html

6. TorchMetrics Mean Average Precision.

   https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html
