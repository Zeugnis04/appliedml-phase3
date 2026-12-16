# Phase 3 presentation: likely questions and short answers

Use these as speaking prompts, not lines to memorize. The numbers refer to the final five-slide deck. Answers are intentionally short enough for a class Q&A.

## Inputs and data

**1. What does the model classify?**  
One complete video clip, not each frame. It predicts one of eight scaffolding assembly or disassembly actions for that clip.

**2. Why did you choose ego, exo, and visual attention?**  
They give complementary cues: ego shows close hand and tool detail, exo shows the whole scaffold and worker, and attention highlights the current work area. Our initial ego + exo + attention design also had the best validation F1 among the initial three-input designs.

**3. Why not use mocap or the Phase 2 text annotations?**  
The assignment asks us to choose three of five modalities, and Phase 2 text was optional. Our initial ego + exo + mocap version scored 0.263 validation macro F1 versus 0.503 with attention. That result applies to our mocap summary, not to every possible mocap model.

**4. Did you choose one frame per second? Why only eight frames?**  
No. The supplied ego, exo, attention, and mocap data are already aligned at 1 FPS. We chose up to eight aligned time points spread across each clip to keep training manageable. Median clip lengths are seven frames in train and eight in test, so many clips lose little or no data, but longer clips can skip important moments. A 16-frame version scored 0.336 validation macro F1 versus 0.503 for eight frames on the initial split; this does not prove eight is always optimal.

**5. How were the data split?**  
The dataset supplied 208 training clips and 89 separate test clips. We used 168 of the 208 to fit the model and 40 to select its checkpoint. We reported the selected model's result on the 89 test clips at the end.

## Architecture and training

**6. Why use a CNN, and why share it across images?**  
Convolutions learn local image patterns such as hands, tools, and scaffold parts. Sharing one CNN across ego, exo, and gaze crops keeps the model at 356,728 parameters. A separate-stream version had about 651,000 parameters and a lower validation macro F1, 0.415 versus 0.503.

**7. Why use an RNN after the CNN?**  
The CNN extracts features from each sampled image. The RNN reads those features in time order, which may show whether a part is being installed or removed. It cannot recover motion missing between samples. We used a plain, 64-unit RNN for a small dataset; we did not compare it with an order-free baseline, so its benefit is not proven.

**8. How do the three inputs enter the model?**  
The shared CNN extracts a feature vector from each ego frame, exo frame, and gaze-centered crop. We combine those vectors with gaze position and validity, then send the fused sequence through the RNN to produce eight action scores.

**9. What is class imbalance, and what do class weights do?**  
Some actions have fewer training examples: 36 install-cross-brace clips versus 11 remove-platform-plank clips. Without weighting, errors on common actions can dominate learning. We give errors on rarer actions more weight in the training loss; the code uses weights proportional to one over the square root of each class count.

**10. What is dropout?**  
During training, dropout temporarily sets some internal features to zero. The model must learn to use several clues instead of depending on one feature that might not appear in a new clip. Dropout is turned off when evaluating the model.

**11. What does AdamW do, and why not just train longer?**  
AdamW is the algorithm that updates the model weights from the loss. We trained up to 40 epochs and selected epoch 32 by validation macro F1. From epoch 32 to 40, training F1 rose from 0.603 to 0.663 while validation F1 fell from 0.503 to 0.448, so more of the same training did not improve validation performance.

**12. Why macro F1 instead of accuracy?**  
Accuracy is the fraction of all clips classified correctly. Macro F1 computes an F1 score for each action and averages the eight scores equally, so the less common actions matter in model selection. Precision asks how many predicted clips were right; recall asks how many true clips were found. For class *c*, F1 is `2 × precision × recall / (precision + recall)`; macro F1 is the mean across classes.

## Comparisons and results

**13. Why did the deeper CNN or 16-frame model not win?**  
On our initial validation split, the deeper CNN scored 0.430 and the 16-frame model 0.336 macro F1, below the selected model's 0.503. More capacity or frames therefore did not help in these runs. The 40-clip validation set is small, so the ranking has uncertainty.

**14. Why not choose exo + attention + mocap when it scored 0.731?**  
That was one later random-split validation result from a different fixed-frame setup. With different participant groups set aside, that combination scored only 0.212 to 0.525, and the rankings changed. We did not treat the one high score as reliable evidence of a better final model; our original model had already been selected before its test evaluation.

**15. Why is the test score much lower than the validation score?**  
The selected model scored 0.503 macro F1 on 40 validation clips and 0.260 on 89 test clips. Small validation size, different people or recording conditions, similar reverse actions, and 1-FPS sampling are plausible contributors. We cannot prove from these experiments which factor caused the gap.

**16. What does the confusion matrix tell you?**  
Rows are actual actions and columns are predictions. Seven of 11 remove-caster clips were called install-caster, and none of six remove-platform-plank clips was correct. The model often confuses actions involving the same parts, especially installation and removal.

**17. Is 33.7% accuracy better than a simple reference?**  
Yes, but it is still too low for dependable use. Uniform guessing across eight classes would average 12.5%. Always predicting the largest test class would get 20.2% on this test set. Those are descriptive references, not separately trained baseline models.

**18. Did you use the test set to choose among models?**  
The original eight-frame checkpoint was selected with validation data before its test evaluation. Some later exploratory ideas were motivated by its observed test mistakes, but we compared those later models only on training and validation clips and did not replace the reported final model. This means the later work should be described as exploratory.

## Limitations and next steps

**19. Could a pretrained ResNet improve the result?**  
Possibly: pretrained image features may help with only 208 training clips. But external pretrained weights may conflict with the instruction to use only the supplied dataset folder. We list it as a possible improvement *if permitted*, not as part of the submitted model.

**20. Would an A100 GPU fix the accuracy?**  
A stronger GPU would make training faster or permit larger experiments. It would not, by itself, make this model generalize better. The current evidence points more toward better motion information and more varied labeled clips.

**21. What is the main take-home message?**  
The compact three-input CNN + RNN learned some action cues, but its 33.7% test accuracy and 0.260 macro F1 show that it is not reliable on new clips. More varied training data and motion-sensitive features are the clearest next experiments.

## Additional training questions

**22. What loss did you minimize?**  
Class-weighted cross-entropy. It penalizes the model when it gives too little probability to the correct action, with a larger penalty for mistakes on less frequent training actions. Macro F1 was used to choose a checkpoint; it was not the loss function.

**23. How were the class weights calculated?**  
From the 168 fitting clips, each class weight was proportional to `1 / sqrt(class count)` and then scaled so the mean weight was one. The square root gives rare actions extra influence without using the more extreme `1 / count` weighting. We did not run an ablation to prove this exact formula is best.

**24. How did you choose the learning rate and optimizer?**  
The original run used AdamW with an initial learning rate of `0.001` and weight decay of `0.0001`. A cosine schedule gradually reduced the learning rate across training. These were practical starting settings, not the result of an exhaustive optimizer search.

**25. What is the difference between the loss, optimizer, and metric?**  
The weighted cross-entropy loss says how wrong a prediction is. AdamW uses the loss gradient to change model weights. Validation macro F1 measures performance across all eight actions and decides which saved epoch to keep.

**26. What did you do to reduce overfitting?**  
We kept the model relatively small, shared its CNN, used dropout and weight decay, applied mild image augmentation, and selected the checkpoint by validation macro F1. These choices help control fitting, but the lower test result shows generalization remains difficult.

**27. What augmentation did you use?**  
During training, we chose one random frame within each of up to eight time bins. We also used a horizontal flip applied consistently to all images and the gaze x-coordinate, plus modest brightness and contrast changes. Validation and test used the middle frame of each bin with no random augmentation.

**28. How did you handle different clip lengths?**  
A clip shorter than eight frames contributes its available frames; a longer clip contributes up to eight sampled time points. Clips are padded only to make a batch, and the RNN uses the true lengths so padding is not treated as real action data.

**29. What happens if gaze is invalid?**  
We use a center crop in place of a gaze-centered crop, set the gaze coordinates supplied to the model to zero, and set a validity flag to zero. This tells the model that the gaze location is missing rather than pretending it is a real measurement.

**30. How did early stopping work?**  
Training could run for at most 40 epochs and stopped after eight epochs without a new best validation macro F1. The best checkpoint was epoch 32, at 0.503 validation macro F1. Epoch 40 was worse at 0.448, so we reported the epoch-32 checkpoint.

**31. What were the batch size and image resolution?**  
The original run used batches of four clips and resized each input image to 128 × 128 pixels. Those settings kept computation manageable; we did not prove they were optimal.

**32. How were training and validation separated?**  
Within the supplied 208 training clips, we randomly reserved about 20% of each action class for validation, giving 168 fitting and 40 validation clips. The random seed was fixed at 42 for reproducibility. The supplied 89 test clips were separate.

**33. Were training and validation scores measured under identical conditions?**  
No. Training scores were recorded with augmentation and dropout active; validation scores used deterministic frames and evaluation mode. Their trend is informative, but the two numbers should not be read as a perfectly controlled side-by-side measurement.

**34. Would a larger GPU or batch size improve accuracy?**  
A larger GPU mainly reduces runtime or enables new experiments. A different batch size could change optimization, but we did not test it systematically. The current evidence does not support claiming a stronger GPU alone would raise accuracy.

**35. Could eight-frame sampling itself be a problem?**  
Yes, especially for long clips: one frame from each time segment gives broad coverage but can miss the brief action that determines the label. Training samples a random frame per segment, while validation and test use the segment's middle frame. The supplied 1-FPS rate is an additional limit. Our 16-frame result only says that one alternative did worse in one validation run; it does not rule out better sampling or using all frames.

## Questions from the final confusion matrix

**36. Did the model ever predict every action class?**  
No. It never predicted `remove_platform_planks` for any of the 89 test clips, and it correctly classified none of the six clips that truly belonged to that class. This is a more specific weakness than the overall accuracy reveals.

**37. Which action did it recognize most consistently?**  
It correctly identified 14 of 17 `install_caster_wheel` clips, an 82.4% recall. But only 14 of its 24 `install_caster_wheel` predictions were right, so its precision for that action was 58.3%. It frequently called removal of a caster installation.

**38. Were installation-versus-removal errors symmetric?**  
No. Seven of 11 actual `remove_caster_wheels` clips were predicted as installation, but only one of 17 actual `install_caster_wheel` clips was predicted as removal. The model was more prone to confusing removal with installation for this pair.

**39. Were all mistakes simply reversals of the same action?**  
No. Seven of 18 `install_cross_braces` clips were called `erect_scaffold_frames`, and seven of 10 `install_platform_planks` clips were called `remove_cross_braces`. The model also confuses different scaffold activities, not just opposite directions of one activity.

**40. Why is macro F1 lower than accuracy?**  
Accuracy counts 30 correct clips out of 89. Macro F1 gives each of the eight classes an equal contribution; the zero F1 for `remove_platform_planks` and low scores for other actions lower the average to 0.260.

**41. Did class weighting solve the rare-action problem?**  
No. Class weighting made rare-action mistakes matter more during training, but the model still never predicted `remove_platform_planks` on the test set. Weighting cannot create missing visual or motion evidence, and this class had only six test examples.

**42. Can the confusion matrix tell us exactly why those errors happened?**  
No. It shows *which* labels were confused, not whether the cause was missed motion, camera view, participant differences, or annotation ambiguity. We would need to inspect the affected clips and run controlled follow-up experiments before claiming a cause.

**43. What experiment would you do next based on these errors?**  
Inspect the misclassified removal clips, then test motion-sensitive features and more varied labeled removal examples using training and validation data. Because we have already seen the current test errors, a future redesigned model would need a fresh independent test set for an unbiased final estimate.
