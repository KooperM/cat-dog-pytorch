# Cat and dog classifier

A PyTorch convolutional neural network for classifying a photo as a cat or dog.
The network uses three convolution and pooling stages followed by two fully connected layers.

## Try a photo

From the repository folder, install the dependencies and run a prediction.

```sh
python -m pip install -r requirements.txt
python predict.py cat_predict.jpg
```

Replace the image name with a path to your own photo. The script uses
`models/classifier.pth` after training and falls back to `cat_dog_model_1.pth`
if you have not trained a new model. To select a checkpoint explicitly, run
`python predict.py cat_predict2.jpg --model cat_dog_model.pth`.
The original weight files assume 128 × 128 images and class order Cat, Dog.

## Train locally

If you already have [Dog Cat Full Dataset](https://github.com/laxmimerit/dog-cat-full-dataset),
skip the download. Otherwise install Git and run the first command to get a local copy.

```sh
python download_data.py
python main.py
```

By default, the script looks in `dog-cat-full-dataset/data/` beside `main.py`.
To use another location, set `DATA_DIR` in `main.py` to the folder containing
`train/` and `test/`. Each split needs the same two class subfolders, one for cats
and one for dogs. Keep test photos separate from training photos.

## Tune a run

Edit the constants at the top of `main.py` and run `python main.py` again.
Each run starts from scratch. CUDA is used when available.

| Constant | Default | What it controls |
| --- | ---: | --- |
| LEARNING_RATE | 0.001 | Adam step size |
| BATCH_SIZE | 32 | Images per update. Lower this if memory runs out. |
| EPOCHS | 10 | Passes through the training set |
| DROPOUT | 0.5 | Fraction of hidden activations randomly zeroed during training |
| WEIGHT_DECAY | 0.0 | Adam weight penalty |
| IMAGE_SIZE | 128 | Square input width and height in pixels, at least 8 |
| HIDDEN_UNITS | 128 | Width of the hidden fully connected layer |

Training prints the mean loss each epoch and test accuracy at the end.
For repeated tuning, reserve a validation split from training data to compare runs
and keep the test set for the final evaluation.

Each run replaces `models/classifier.pth`. Rename the file before the next run
to keep a result. New checkpoints include class names and model settings for prediction.
Git ignores the local dataset and new weights. The two original tracked checkpoints remain available.
