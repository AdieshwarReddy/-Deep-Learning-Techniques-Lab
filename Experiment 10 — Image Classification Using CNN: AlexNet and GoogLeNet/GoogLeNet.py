"""
Experiment 10B: GoogLeNet Image Classification

CIFAR-10-adapted Inception v1 architecture.
"""

import argparse

import tensorflow as tf

from tensorflow.keras import layers, models

from common import (
    create_augmentation,
    run_experiment,
    NUM_CLASSES,
    EPOCHS,
    BATCH_SIZE
)


# Inception module

def inception_module(

    x,

    filters_1x1,

    filters_3x3_reduce,

    filters_3x3,

    filters_5x5_reduce,

    filters_5x5,

    filters_pool,

    name

):

    # Branch 1: 1x1 convolution

    branch1 = layers.Conv2D(

        filters_1x1,

        kernel_size=(1, 1),

        padding="same",

        activation="relu",

        name=f"{name}_branch1"

    )(x)

    # Branch 2: 1x1 followed by 3x3

    branch2 = layers.Conv2D(

        filters_3x3_reduce,

        kernel_size=(1, 1),

        padding="same",

        activation="relu",

        name=f"{name}_branch2_reduce"

    )(x)

    branch2 = layers.Conv2D(

        filters_3x3,

        kernel_size=(3, 3),

        padding="same",

        activation="relu",

        name=f"{name}_branch2"

    )(branch2)

    # Branch 3: 1x1 followed by 5x5

    branch3 = layers.Conv2D(

        filters_5x5_reduce,

        kernel_size=(1, 1),

        padding="same",

        activation="relu",

        name=f"{name}_branch3_reduce"

    )(x)

    branch3 = layers.Conv2D(

        filters_5x5,

        kernel_size=(5, 5),

        padding="same",

        activation="relu",

        name=f"{name}_branch3"

    )(branch3)

    # Branch 4: MaxPooling followed by 1x1

    branch4 = layers.MaxPooling2D(

        pool_size=(3, 3),

        strides=1,

        padding="same",

        name=f"{name}_pool"

    )(x)

    branch4 = layers.Conv2D(

        filters_pool,

        kernel_size=(1, 1),

        padding="same",

        activation="relu",

        name=f"{name}_branch4"

    )(branch4)

    # Concatenate all branch outputs

    output = layers.Concatenate(

        axis=-1,

        name=f"{name}_concat"

    )([

        branch1,

        branch2,

        branch3,

        branch4

    ])

    return output


# Construct GoogLeNet

def build_googlenet():

    inputs = layers.Input(
        shape=(32, 32, 3)
    )

    # Training-only augmentation

    x = create_augmentation()(inputs)

    # Resize input

    x = layers.Resizing(64, 64)(x)

    # Initial convolution

    x = layers.Conv2D(

        64,

        kernel_size=(7, 7),

        strides=2,

        padding="same",

        activation="relu"

    )(x)

    x = layers.MaxPooling2D(

        pool_size=(3, 3),

        strides=2,

        padding="same"

    )(x)

    # Channel reduction

    x = layers.Conv2D(

        64,

        kernel_size=(1, 1),

        padding="same",

        activation="relu"

    )(x)

    x = layers.Conv2D(

        192,

        kernel_size=(3, 3),

        padding="same",

        activation="relu"

    )(x)

    x = layers.MaxPooling2D(

        pool_size=(3, 3),

        strides=2,

        padding="same"

    )(x)

    # Inception 3a

    x = inception_module(

        x,

        64,

        96, 128,

        16, 32,

        32,

        name="inception_3a"

    )

    # Inception 3b

    x = inception_module(

        x,

        128,

        128, 192,

        32, 96,

        64,

        name="inception_3b"

    )

    x = layers.MaxPooling2D(

        pool_size=(3, 3),

        strides=2,

        padding="same"

    )(x)

    # Inception 4a

    x = inception_module(

        x,

        192,

        96, 208,

        16, 48,

        64,

        name="inception_4a"

    )

    # Inception 4b

    x = inception_module(

        x,

        160,

        112, 224,

        24, 64,

        64,

        name="inception_4b"

    )

    # Inception 4c

    x = inception_module(

        x,

        128,

        128, 256,

        24, 64,

        64,

        name="inception_4c"

    )

    # Inception 4d

    x = inception_module(

        x,

        112,

        144, 288,

        32, 64,

        64,

        name="inception_4d"

    )

    # Inception 4e

    x = inception_module(

        x,

        256,

        160, 320,

        32, 128,

        128,

        name="inception_4e"

    )

    x = layers.MaxPooling2D(

        pool_size=(3, 3),

        strides=2,

        padding="same"

    )(x)

    # Inception 5a

    x = inception_module(

        x,

        256,

        160, 320,

        32, 128,

        128,

        name="inception_5a"

    )

    # Inception 5b

    x = inception_module(

        x,

        384,

        192, 384,

        48, 128,

        128,

        name="inception_5b"

    )

    # Global average pooling

    x = layers.GlobalAveragePooling2D()(x)

    # Dropout regularization

    x = layers.Dropout(0.4)(x)

    # Classification output

    outputs = layers.Dense(

        NUM_CLASSES,

        activation="softmax"

    )(x)

    model = models.Model(

        inputs=inputs,

        outputs=outputs,

        name="GoogLeNet_CIFAR10"

    )

    return model


# Main program

def main():

    parser = argparse.ArgumentParser(
        description="Train GoogLeNet on CIFAR-10"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:

        parser.error(
            "Epochs and batch size must be positive."
        )

    run_experiment(

        build_model=build_googlenet,

        model_name="GoogLeNet",

        epochs=args.epochs,

        batch_size=args.batch_size

    )


if __name__ == "__main__":

    main()
