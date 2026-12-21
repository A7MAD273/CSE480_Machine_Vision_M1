## Summary
This report presents Milestone 2 of the CSE480 Machine Vision project on the Oxford-IIIT Pet dataset (37 breeds, 7,349 images, the same
TRAIN / VAL / TEST split as Milestone 1). Three ImageNet-pretrained classifiers were fine-tuned with one shared training loop, the best one was
tuned with a random search, and two segmentation models were trained on the trimaps. All training ran on a CPU.

**ConvNeXt-Tiny** is the best classifier: **93.8 % TEST accuracy** (93.6 % macro-F1), ahead of Swin-Tiny
(93.1 %) and EfficientNet-B0 (92.9 %). All three beat the best Milestone 1 result, K-NN on frozen Swin-T features
(89.5 %), by 3.4 to 4.3 points. A random search of seven hyper-parameters (10 trials) did not improve TEST accuracy
(93.8 %). For segmentation, DeepLabV3 reaches **78.1 % mean IoU** and 92.4 % pixel accuracy
on TEST, and Mask R-CNN reaches **80.5 % mask AP** and 75.2 % box AP (IoU 0.5:0.95).

**Main finding.** Fine-tuning only the last two blocks of a pretrained network is enough to gain about four points over the best
nearest-neighbour result, at a lower inference cost for the CNNs. The choice between a modern CNN and a transformer of the same size
matters less than one point here, and further hyper-parameter tuning gives differences of the size of the VAL noise.

| Task | Model | TEST result |
|---|---|---|
| Classification | EfficientNet-B0 | 92.9 % accuracy, 92.7 % macro-F1 |
| Classification | Swin-Tiny | 93.1 % accuracy, 92.9 % macro-F1 |
| Classification | ConvNeXt-Tiny | 93.8 % accuracy, 93.6 % macro-F1 |
| Classification | ConvNeXt-Tiny, tuned | 93.8 % accuracy, 93.7 % macro-F1 |
| Classification (Milestone 1) | K-NN on frozen Swin-T features | 89.5 % accuracy, 89.2 % macro-F1 |
| Semantic segmentation | DeepLabV3-MobileNetV3 | 78.1 % mean IoU, 92.4 % pixel accuracy |
| Instance segmentation | Mask R-CNN ResNet-50 FPN | 80.5 % mask AP, 75.2 % box AP |

Table: Main results on TEST (every setting chosen on VAL)

### Objectives
- Fine-tune a convolutional network, a transformer and a third network of our choice with the same training rules, and compare them fairly with the best Milestone 1 classifier.
- Tune at least five hyper-parameters of the best classifier with a random search on VAL and test the chosen setting once.
- Train an encoder-decoder network that labels every pixel as pet, background or border.
- Fine-tune Mask R-CNN to detect and segment each pet, and compare its masks with the semantic model.
- Report parameters, size, training and inference time for every model, and compare accuracy with cost across both milestones.

## 1 Data and Splits
The dataset is Oxford-IIIT Pet [1]: 7,349 images of 37 breeds, each with a breed label and a trimap (pet, background, border).
Milestone 2 reuses the index files of Milestone 1 without any change: **TRAIN = 2,944**, **VAL = 736** (stratified by breed from the official
trainval list, seed 42) and **TEST = 3,669** (the official test list). Every network is trained on TRAIN, every choice (learning rate, epoch,
best network, hyper-parameters) is made on VAL, and TEST is evaluated once per final model.

All images are resized once to 256 × 256 with bilinear interpolation and the trimaps to 256 × 256 with nearest-neighbour interpolation, so
a mask keeps only the three values 0 (pet), 1 (background) and 2 (border). Both are cached as `.npy` files (`src/milestone2/step01_prepare_data.py`).
Over the dataset about 30 % of the pixels are pet, 58 % background and 12 % border. Fourteen trimaps (7 in TRAIN, 7 in TEST) contain no
pet pixel at all; they are kept, and for Mask R-CNN they become images with no object.

## 2 Methods
### 2.1 Shared training loop for the classifiers
The training and evaluation loops are our own (`step02_training_loop.py`); only the architectures and their ImageNet weights come from
torchvision. The same rules are used for all three networks:

- **Input and augmentation:** a random crop covering 60 to 100 % of the 256 × 256 image, resized to 224 × 224, and a random horizontal
  flip for TRAIN; a 224 × 224 centre crop for VAL and TEST; ImageNet mean and standard deviation normalisation.
- **Frozen layers:** the three torchvision models store their body as a sequence `features`; all blocks except the last two are frozen
  and keep their BatchNorm statistics. A new head (dropout 0.2 + linear layer to 37 classes) replaces the ImageNet classifier.
- **Loss and optimiser:** cross-entropy with label smoothing 0.1; AdamW with weight decay 0.05; cosine learning-rate decay over the budget.
- **Budget and early stopping:** at most 6 epochs, batch size 32; VAL accuracy is measured after every epoch, the best epoch's weights are
  kept, and training stops after 2 epochs without improvement.
- **Trials:** two learning rates per network (10⁻³ and 3 × 10⁻⁴), out of the 8 allowed; the trial with the higher VAL accuracy is kept.

Accuracy, macro-F1 and confusion matrices are computed with the from-scratch functions of Milestone 1.

### 2.2 The three classifiers
- **EfficientNet-B0** [2] (convolutional): a compact network of inverted-residual (MBConv) blocks with squeeze-and-excitation; chosen because it is
  accurate with only 4 M parameters, which matters when training on a CPU.
- **Swin-Tiny** [3] (transformer): self-attention inside shifted windows, with patch merging between four stages. It is the backbone used frozen
  in Milestone 1, so the gain from fine-tuning can be measured directly.
- **ConvNeXt-Tiny** [4] (our choice): a convolutional network modernised with transformer design choices (7 × 7 depth-wise convolutions,
  LayerNorm, GELU, inverted bottlenecks). It has almost the same size as Swin-Tiny, which makes the CNN-versus-transformer comparison fair.

### 2.3 Random search
The best network on VAL (ConvNeXt-Tiny) is tuned with a random search over **seven** hyper-parameters (`step07_random_search.py`):
learning rate {10⁻⁴, 3 × 10⁻⁴, 10⁻³, 3 × 10⁻³}, weight decay {0, 0.01, 0.05, 0.1}, batch size {16, 32, 64}, dropout {0, 0.2, 0.4},
label smoothing {0, 0.1, 0.2}, augmentation strength (minimum crop scale) {0.3, 0.6, 0.9} and the number of fine-tuned blocks {1, 2, 3}.
Ten distinct settings are drawn with a fixed seed (at most 30 are allowed). To fit the CPU budget each search trial trains for 3 epochs; the
winning setting is then retrained with the full 6-epoch budget (`step08_final_tuned_model.py`) and evaluated once on TEST.

### 2.4 Semantic segmentation
DeepLabV3 [5] with a MobileNetV3-Large encoder [6], pretrained on COCO, predicts the three trimap classes for every pixel at 256 × 256
(`step09_semantic_segmentation.py`). The last 1 × 1 convolution is replaced by a 3-class layer and the auxiliary head is removed; the whole
network is trained. Loss: pixel-wise cross-entropy. Optimiser: AdamW (weight decay 10⁻⁴), batch size 16, random horizontal flip applied to the
image and the mask together. Two learning rates (10⁻³ and 3 × 10⁻⁴) are trained for up to 6 epochs and the learning rate and the epoch with the
highest VAL mean IoU are kept. Metrics: IoU per class, mean IoU over the three classes and pixel accuracy, computed from one pixel confusion
matrix accumulated over the whole split.

### 2.5 Instance segmentation
The COCO-pretrained Mask R-CNN with a ResNet-50 FPN backbone [7] from torchvision is fine-tuned with one class, pet, plus background
(`step10_instance_segmentation.py`). The target of every image is built from its trimap: **the instance mask is pet + border (the border
pixels are merged into the pet)**, because the border is the outline of the animal and leaving it out would cut a band around every mask;
the box is the tightest rectangle around this mask; the label is 1. The box and mask predictors are replaced by 2-class layers, the ResNet-50
body is frozen and the FPN, RPN and heads are trained with the built-in multi-task loss (classification, box regression, mask, objectness and
RPN box losses). To make CPU training possible the images are kept at 256 × 256 (instead of 800 pixels), 500 / 300 RPN proposals are kept
for training / testing, 128 proposals per image train the box head and at most 10 detections are returned. Optimiser: SGD with momentum 0.9
and weight decay 10⁻⁴, batch size 4; two learning rates (0.01 and 0.005) for up to 3 epochs, selecting the learning rate and epoch with the
highest VAL mask AP. Box AP and mask AP at IoU 0.5 and averaged over IoU 0.5:0.95 are computed with the COCO evaluator of torchmetrics.

## 3 Network Architectures
![Block diagrams of the five networks; blue blocks are pretrained and frozen, green blocks are pretrained and fine-tuned (or have no weights), orange blocks are new](../../results/milestone2/figures/fig15_network_diagrams.png)

| Network | Input → output | Parameters (trainable) | Pretrained on | Frozen | Fine-tuned | New head |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 3×224×224 → 37 | 4.1 M (1.2 M) | ImageNet-1k | stem + MBConv stages 1–6 | MBConv stage 7 + 1×1 conv | dropout + linear 1280→37 |
| Swin-Tiny | 3×224×224 → 37 | 27.5 M (15.4 M) | ImageNet-1k | patch embedding + stages 1–3 | last patch merging + stage 4 + final norm | dropout + linear 768→37 |
| ConvNeXt-Tiny | 3×224×224 → 37 | 27.8 M (15.5 M) | ImageNet-1k | stem + stages 1–3 | last downsampling + stage 4 + head norm | dropout + linear 768→37 |
| DeepLabV3-MobileNetV3 | 3×256×256 → 3×256×256 | 11.0 M (all) | COCO (VOC classes) | none | encoder and ASPP | 1×1 conv 256→3 |
| Mask R-CNN R50-FPN | 3×256×256 → boxes, scores, 28×28 masks | 43.9 M (20.5 M) | COCO | ResNet-50 body | FPN, RPN, box and mask heads | 2-class box and mask predictors |
| Swin-Tiny (Milestone 1) | 3×224×224 → 768 | 27.5 M (0) | ImageNet-1k | everything | none | none (K-NN on the embedding) |

Table: Architectures, sizes and which layers are pretrained, frozen, fine-tuned or new

## 4 Protocol
- **What is fitted on which split:** all weights on TRAIN only; learning rates, epochs, the best classifier and the hyper-parameters on VAL only;
  TEST once per final model (the three classifiers, the tuned classifier, the semantic and the instance model). No decision was changed after seeing TEST.
- **Seeds:** 42 for the split (Milestone 1), for `torch.manual_seed` before every training run and for the random search.
- **Hardware:** Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, 15.7 GB RAM, no GPU; PyTorch 2.15.0 on CPU.
- **Time budget:** classifiers 20, 46 and 29 minutes (both trials), random search
  88 minutes, final tuned run 17 minutes, semantic model 52 minutes and Mask R-CNN
  168 minutes, about 7.0 hours of CPU time in total.
  Inference times are measured on the same CPU, per image, over the whole TEST set.

## 5 Results
### 5.1 Classifiers (Table 2.1)
| Model | VAL acc | VAL F1 | TEST acc | TEST F1 | Params (M) | Trainable (M) | Size (MB) | Training (min) | Inference (ms/img) |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (CNN) | 94.2 % | 94.1 % | 92.9 % | 92.7 % | 4.1 | 1.2 | 16 | 20 | 25 |
| Swin-Tiny (transformer) | 94.6 % | 94.6 % | 93.1 % | 92.9 % | 27.5 | 15.4 | 110 | 46 | 67 |
| ConvNeXt-Tiny (our choice) | 95.8 % | 95.8 % | 93.8 % | 93.6 % | 27.8 | 15.5 | 111 | 29 | 41 |
| M1 best: K-NN on transformer features (K=3, cosine) | 91.3 % | 91.2 % | 89.5 % | 89.2 % | 27.5 | 0.0 | 110 | 2 | 44 |

Table: Table 2.1, the three fine-tuned networks and the best Milestone 1 K-NN (training time of the K-NN = extracting the TRAIN features)

All three networks beat the Milestone 1 K-NN by 3.4 to 4.3 points on TEST. The frozen backbone of Milestone 1 describes images in general
ImageNet terms, while the fine-tuned last blocks learn exactly the differences between the 37 breeds. ConvNeXt-Tiny is best on VAL and TEST,
but the three networks are within one point of each other, less than the standard error of VAL (about ±0.8 points with 736 images), so the
CNN-versus-transformer choice is not decisive at this size. EfficientNet-B0 is seven times smaller and about twice as fast as the other two
for a loss of one point; Swin-Tiny is the slowest at inference on a CPU because of its attention layers.

![Training and validation accuracy of the three networks for both learning rates](../../results/milestone2/figures/fig8_classifier_curves.png)

The curves show that every network is already near its best VAL accuracy after one or two epochs, which is the effect of pretraining. TRAIN
accuracy approaches 100 % while VAL stays at 94 to 96 %: there is mild over-fitting, and keeping the best VAL epoch protects against it.
The higher learning rate (10⁻³) won for all three networks.

![TEST confusion matrices of the three networks (rows normalised)](../../results/milestone2/figures/fig9_classifier_confusions.png)

The confusion matrices are strongly diagonal. The remaining errors are concentrated in a few pairs of visually similar breeds of the same species,
not spread over all classes as with the handcrafted features of Milestone 1.

### 5.2 Hyper-parameter tuning (Table 2.4)
| Trial | lr | weight decay | batch | dropout | label smoothing | min crop | blocks | epochs | VAL acc | min | TEST acc / F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0001 | 0 | 64 | 0.2 | 0 | 0.3 | 1 | 3 | 91.4 % | 8.9 | – |
| 2 | 0.0003 | 0.01 | 64 | 0.4 | 0 | 0.9 | 1 | 3 | 94.8 % | 8.6 | – |
| 3 | 0.003 | 0.01 | 32 | 0.4 | 0.1 | 0.3 | 1 | 3 | 95.0 % | 8.5 | – |
| 4 | 0.003 | 0.05 | 32 | 0 | 0 | 0.6 | 1 | 3 | 93.6 % | 8.6 | – |
| 5 | 0.0001 | 0.1 | 16 | 0.2 | 0.1 | 0.9 | 2 | 3 | 95.2 % | 8.4 | – |
| 6 | 0.0001 | 0.1 | 64 | 0 | 0.1 | 0.3 | 3 | 3 | 94.3 % | 12.1 | – |
| 7 | 0.001 | 0.05 | 64 | 0 | 0.2 | 0.3 | 1 | 3 | 94.6 % | 6.6 | – |
| **8** | 0.0003 | 0.05 | 16 | 0 | 0 | 0.6 | 2 | 3 | **96.2 %** | 6.6 | – |
| 9 | 0.003 | 0.05 | 16 | 0.2 | 0.1 | 0.3 | 3 | 3 | 2.7 % | 10.2 | – |
| 10 | 0.001 | 0 | 64 | 0.4 | 0 | 0.9 | 3 | 3 | 92.7 % | 9.9 | – |
| **final** | 0.0003 | 0.05 | 16 | 0 | 0 | 0.6 | 2 | 6 | **95.8 %** | 17.4 | 93.8 % / 93.7 % |

Table: Table 2.4, every random-search trial on ConvNeXt-Tiny (3 epochs each) and the chosen setting retrained with the full budget (bold)

Trial 8 gave the highest VAL accuracy (96.2 %): learning rate 0.0003, weight decay
0.05, batch size 16, no dropout, no label smoothing, crop scale 0.6 and two fine-tuned blocks.
Retrained for 6 epochs it reached 95.8 % on VAL and **93.8 % on TEST (93.7 % macro-F1)**, the same TEST accuracy
as the untuned ConvNeXt-Tiny. Trial 9 diverged (2.7 %): the largest learning rate (0.003) together with three fine-tuned blocks made the updates too large. The learning
rate is therefore the most sensitive hyper-parameter; two fine-tuned blocks were better than one (too little capacity) and than three (slower and
less stable); dropout and label smoothing changed VAL accuracy by less than one point.

![VAL accuracy against each tuned hyper-parameter (the diverged trial is not drawn)](../../results/milestone2/figures/fig10_val_accuracy_vs_hyperparameters.png)

![Training and validation accuracy of the tuned ConvNeXt-Tiny](../../results/milestone2/figures/fig10b_tuned_curve.png)

![TEST images with the true breed and the breed predicted by the tuned network (green correct, red wrong)](../../results/milestone2/figures/fig11_tuned_predictions.png)

### 5.3 Semantic segmentation (Table 2.2)
| Setting | Best epoch | VAL mean IoU | Training (min) |
|---|---|---|---|
| lr = 0.001 | 6 | 76.0 % | 27 |
| lr = 0.0003 | 6 | 77.7 % | 25 |

Table: Settings tried on VAL for DeepLabV3

| Split | Mean IoU | IoU pet | IoU background | IoU border | Pixel accuracy | Inference (ms/img) |
|---|---|---|---|---|---|---|
| VAL | 77.7 % | 87.0 % | 93.4 % | 52.7 % | 92.4 % | 32 |
| TEST | 78.1 % | 86.7 % | 93.1 % | 54.5 % | 92.4 % | 31 |

Table: Table 2.2, DeepLabV3-MobileNetV3 with learning rate 0.0003 and epoch 6; training time 52 minutes for both settings

The smaller learning rate won, and for both settings the best epoch was the last one, so a longer budget would probably still help. Pet and
background are segmented well; the border is the hard class (54.5 % IoU) because it is a thin band in which a one-pixel shift
changes the IoU a lot and whose exact position is ambiguous even for the annotators. This is why the mean IoU is much lower than the pixel
accuracy, which is dominated by the background (58 % of the pixels).

### 5.4 Instance segmentation (Table 2.3)
| Setting | Best epoch | VAL mask AP | VAL box AP | Training (min) |
|---|---|---|---|---|
| lr = 0.01 | 3 | 80.9 % | 70.0 % | 84 |
| lr = 0.005 | 2 | 80.6 % | 71.2 % | 84 |

Table: Settings tried on VAL for Mask R-CNN

| Split | Box AP@0.5 | Box AP@0.5:0.95 | Mask AP@0.5 | Mask AP@0.5:0.95 | Inference (ms/img) |
|---|---|---|---|---|---|
| VAL | 97.8 % | 70.0 % | 99.0 % | 80.9 % | 141 |
| TEST | 98.6 % | 75.2 % | 98.7 % | 80.5 % | 141 |

Table: Table 2.3, Mask R-CNN with learning rate 0.01 and epoch 3; training time 168 minutes for both settings

At IoU 0.5 the model finds almost every pet (box and mask AP near 99 %); the averages over 0.5:0.95 are lower because they also demand tight
boundaries. Mask AP is higher than box AP: the box is derived from the extreme points of the mask (tail, ears, paws), so a small error at the
outline moves the box edge more than it changes the mask. Mask R-CNN is about 4.6 times slower than the semantic model.

![Training loss and VAL metric of the two segmentation models](../../results/milestone2/figures/fig13_segmentation_curves.png)

### 5.5 Semantic versus instance masks on TEST
| Model | Pet IoU (all TEST pixels) | Mean pet IoU per image | Strict pet-class IoU | Images where better |
|---|---|---|---|---|
| Semantic (DeepLabV3) | 90.6 % | 89.7 % | 86.7 % | 2167 |
| Instance (Mask R-CNN) | 89.8 % | 89.4 % | – | 1495 |

Table: Pet IoU of both models on the same 3,669 TEST images (pet = pet + border for both, as Mask R-CNN was trained on merged masks)

Both models reach about 90 % pet IoU. The semantic model is slightly better overall because it predicts every pixel at full resolution, while
Mask R-CNN predicts a 28 × 28 mask inside each box and upsamples it, which blurs thin parts. Mask R-CNN is better when the background resembles
the animal: it first localises one object and then cuts it out. Its failure mode is a missed detection, which gives an IoU of zero.

![TEST examples from the image where Mask R-CNN wins most (top) to the image where the semantic model wins most (bottom)](../../results/milestone2/figures/fig12_segmentation_examples.png)

### 5.6 Accuracy against cost across both milestones
| Milestone | Configuration | TEST accuracy | ms per image |
|---|---|---|---|
| M1 | K-NN on color | 5.4 % | 3.0 |
| M1 | K-NN on lbp | 6.4 % | 1.2 |
| M1 | K-NN on glcm | 5.5 % | 2.0 |
| M1 | K-NN on hog | 9.3 % | 0.5 |
| M1 | K-NN on pooled_hog | 6.0 % | 0.5 |
| M1 | K-NN on handcrafted | 10.3 % | 6.8 |
| M1 | K-NN on transformer | 89.5 % | 44.1 |
| M1 | K-NN on bovw | 9.5 % | 13.0 |
| M1 | K-NN on ALL | 75.3 % | 63.9 |
| M1 | K-NN on mRMR k=20 | 78.7 % | 44.1 |
| M1 | K-NN on mRMR k=50 | 87.2 % | 44.1 |
| M1 | K-NN on mRMR k=100 | 89.3 % | 44.1 |
| M2 | EfficientNet-B0 (CNN) | 92.9 % | 24.7 |
| M2 | Swin-Tiny (transformer) | 93.1 % | 67.3 |
| M2 | ConvNeXt-Tiny (our choice) | 93.8 % | 40.9 |
| M2 | convnext_tiny tuned | 93.8 % | 42.0 |

Table: Accuracy and time to classify one image on our CPU (Milestone 1: feature extraction + K-NN; Milestone 2: network forward pass)

![Accuracy against cost for every configuration of both milestones](../../results/milestone2/figures/fig14_accuracy_vs_cost.png)

The handcrafted features are the cheapest (1 to 7 ms) but reach only 5 to 10 %. The frozen Swin-T with K-NN was the big step (89.5 % at 44 ms).
Fine-tuning adds 3 to 4 points: EfficientNet-B0 is the best trade-off (92.9 % at 25 ms, both faster and more accurate than the Milestone 1 best),
ConvNeXt-Tiny is the most accurate (93.8 % at 41 ms) and Swin-Tiny the most expensive (67 ms) without being more accurate. The price of
fine-tuning is training time: 20 to 46 minutes per network on the CPU, against about two minutes of feature extraction in Milestone 1.

## 6 Discussion
**What worked.** Fine-tuning only the last two blocks gave 93 to 94 % TEST accuracy in 20 to 46 minutes of CPU training per network.
Pretraining did most of the work: every model was close to its best VAL score after one or two epochs. Early stopping on VAL with the best
epoch kept handled the over-fitting visible in the curves. Both segmentation models reach about 90 % IoU for the whole animal.

**What did not work.** The random search did not improve TEST accuracy: the default setting was already good and the differences between
settings are about the size of the VAL noise. A large learning rate with more fine-tuned blocks made training diverge. The border class of
the trimap remains hard (54.5 % IoU).

**Accuracy versus cost.** For a CPU or a phone, EfficientNet-B0 gives the best accuracy per millisecond. For segmentation, the semantic model
is both more accurate overall and about five times faster; Mask R-CNN is worth its cost only when separate instances or boxes are needed.

**Limitations.** Everything ran on a 4-core CPU, so the budgets are small: two trials per classifier, ten 3-epoch search trials, six epochs
for the semantic model (still improving), three epochs and 256-pixel images for Mask R-CNN. With 736 VAL images, differences below about one
point are not significant. Fourteen trimaps contain no pet and were kept. The trimap labels one region for all animals in an image, so
pictures with two pets have a single merged instance.

## 7 Individual Contributions
<div class="contrib" markdown="1">

| Member | ID | Contribution |
|---|---|---|
| Ahmed Khaled Mohamed Abdellfattah | 23P0364 | <ul><li>Notebook 1: steps 01-03</li><li>Image and trimap cache at 256 x 256, PyTorch datasets</li><li>Shared training and evaluation loop (freezing, AdamW, early stopping)</li><li>EfficientNet-B0 fine-tuning</li></ul> |
| Mohamed Ashraf Salem | 23P0377 | <ul><li>Notebook 4: steps 10-12</li><li>Mask R-CNN instance segmentation and Table 2.3</li><li>Semantic versus instance comparison on TEST</li><li>Accuracy versus cost and network diagrams</li></ul> |
| Omar Kashef | 23P0298 | <ul><li>Notebook 2: steps 04-06</li><li>Swin-Tiny fine-tuning</li><li>ConvNeXt-Tiny fine-tuning</li><li>Table 2.1, training curves and confusion matrices</li></ul> |
| Tervina Samir | 23P0363 | <ul><li>Notebook 3: steps 07-09</li><li>Random search of seven hyper-parameters</li><li>Final tuned classifier and Table 2.4</li><li>DeepLabV3 semantic segmentation and Table 2.2</li></ul> |

</div>

Table: Individual contributions to Milestone 2

## References
1. O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, "Cats and dogs," in *Proc. IEEE CVPR*, 2012, pp. 3498–3505.
2. M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. ICML*, 2019, pp. 6105–6114.
3. Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin and B. Guo, "Swin Transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF ICCV*, 2021, pp. 10012–10022.
4. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s," in *Proc. IEEE/CVF CVPR*, 2022, pp. 11976–11986.
5. L.-C. Chen, G. Papandreou, F. Schroff and H. Adam, "Rethinking atrous convolution for semantic image segmentation," arXiv:1706.05587, 2017.
6. A. Howard et al., "Searching for MobileNetV3," in *Proc. IEEE/CVF ICCV*, 2019, pp. 1314–1324.
7. K. He, G. Gkioxari, P. Dollár and R. Girshick, "Mask R-CNN," in *Proc. IEEE ICCV*, 2017, pp. 2961–2969.
8. T.-Y. Lin et al., "Microsoft COCO: Common objects in context," in *Proc. ECCV*, 2014, pp. 740–755.
9. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
10. J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *J. Mach. Learn. Res.*, vol. 13, pp. 281–305, 2012.

## Appendix A: Repository and Reproduction
| Step | File (`src/milestone2/`) | Output |
|---|---|---|
| 01 | `step01_prepare_data.py` | `data/cache/m2_images_256.npy`, `m2_masks_256.npy` |
| 02 | `step02_training_loop.py` | shared training and evaluation functions |
| 03–05 | `step03_cnn_efficientnet.py`, `step04_transformer_swin.py`, `step05_convnext.py` | `results/milestone2/classifiers/` |
| 06 | `step06_compare_classifiers.py` | `table_2_1_classifiers.csv`, figures 8–9 |
| 07–08 | `step07_random_search.py`, `step08_final_tuned_model.py` | `table_2_4_hyperparameter_search.csv`, figures 10–11 |
| 09 | `step09_semantic_segmentation.py` | `table_2_2_semantic_segmentation.csv` |
| 10 | `step10_instance_segmentation.py` | `table_2_3_instance_segmentation.csv` |
| 11 | `step11_compare_segmentation.py` | `table_2_3b_pet_iou_comparison.csv`, figures 12–13 |
| 12 | `step12_accuracy_vs_cost.py` | `table_2_5_accuracy_vs_cost.csv`, figures 14–15 |

Table: The twelve numbered steps of Milestone 2 and their outputs

Each team member runs three steps from one notebook in `notebooks/milestone2/` (`member1` to `member4`). The notebooks read the saved
results in a few seconds; setting `RETRAIN = True` trains again. Trained weights are written to `data/weights/` and are not committed.
This report is rebuilt with `python -m src.milestone2.build_report`.
