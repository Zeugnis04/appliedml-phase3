# Phase 3 presentation script — about 5 minutes

Use the five slides in `phase3_final_beamer.pdf`. Time marks are pacing guides. The spoken text is about 680 words, or 136 words per minute.

## Slide 1 — Inputs and protocol (0:00–0:55)

“I would first like to explain our modes of input. The dataset offers five modalities; we chose three that show complementary information. Egocentric video shows hands, tools, and nearby parts. Exocentric video shows the whole scaffold and the worker’s motion. Visual attention shows where the worker looks; the orange box marks the gaze-centered crop. We give the model that crop as well as the full ego and exo frames.

The recordings provide one synchronized frame per second for each input. We chose to sample up to eight aligned frames per clip to show how the action unfolds while keeping the model compact. Of 208 training clips, 168 clips (about 81%) fit the model, and the remaining 40 (about 19%) help select it. We use the separate 89 test clips only for final evaluation.”

## Slide 2 — Model and training (0:55–2:20)

“We start from scratch, with no pretrained weights, so the model must learn visual features from a small dataset. We chose a compact shared CNN to process each ego frame, exo frame, and gaze crop. Its filters learn patterns such as hands and scaffold parts, while sharing them across inputs keeps the model to about 357K parameters. We add gaze coordinates and a flag for whether the gaze measurement is valid. A plain RNN then reads the sampled frames in order; that order may show a part being added or removed, but it cannot recover motion between samples. We also compared this design with other architectures, including a deeper CNN and separate CNNs, which we will show later.”

“Training clips are uneven across actions: we have 36 install-cross-brace clips but only 11 remove-platform-plank clips. We therefore use class weights so errors on rarer actions matter more during training. We use dropout to discourage the model from relying on a single visual clue, and AdamW to update its weights. To choose a checkpoint, we keep the epoch with the highest validation macro F1, rather than the highest training score.

Macro F1 averages the F1 scores of all eight actions equally, so common actions cannot dominate our selection.”

## Slide 3 — Comparisons and choice (2:20–3:30)

“The left table compares our initial designs on validation clips. The shared eight-frame CNN and RNN scored 0.503 macro F1. I tried using more frames - sixteen frames, a deeper CNN, separate CNNs, and substituting mocap for attention did not improve it. Four inputs nearly tied, but as I was not sure if using more than three modes is permissible, I decided to stick to choosing three.

The right table compares later three-modality combinations using a common fixed-frame setup. Exo, attention, and mocap scored 0.731 on one random split, but ranged from 0.212 to 0.525 when we repeated validation with different participants set aside. Rankings changed across these checks, so that result did not establish a dependable new winner. The two tables use different setups, so compare scores within each table.

We retained ego, exo, and attention for their complementary views and because their original model was strongest among the initial three-input designs. We made that choice before examining the test results.”

## Slide 4 — Final model test result (3:30–4:15)

“The selected model correctly classified 30 of 89 test clips: 33.7 percent accuracy and 0.260 macro F1. The lower F1 reflects uneven performance across actions.

In the confusion matrix on the right, rows are actual actions and columns are predictions. Seven of eleven remove-caster clips were called install-caster. Seven install-cross-brace clips were called erect-frames. None of the six remove-platform-plank clips was classified correctly. Similar-looking actions, especially installation and its reverse, remain difficult particularly in this model.”

## Slide 5 — Take-home and possible improvements (4:15–5:00)

“The three-input model found useful patterns on validation, but its final test score was much lower. The dataset is small, and a validation set of 40 clips makes model selection uncertain. At one frame per second, and with at most eight sampled frames, a brief hand movement may be missed, especially in a longer clip.

We also have not tested whether the gaze crop itself helped: removing it while holding everything else fixed is a useful next experiment. Possible improvements are more labeled clips, especially for removal actions, and features that capture motion between frames. Higher-rate video could help if available. If external weights are allowed, we could also fine-tune a pretrained ResNet for stronger image features. Overall, this model shows promise, but reliable action recognition will likely require more data and clearer motion cues.”

## If asked why we did not use text

“Text is one of the five allowed modalities. We chose ego, exo, and attention to study recognition from recorded sensor data. The Phase 2 workbook contains an explicit action-label column, which a text model must exclude, and its human-written descriptions can name the action. In a later text-only validation check, after excluding the label, clip names, and remarks, a simple classifier reached 0.530 macro F1 on the original split, compared with 0.503 for our sensor model. It was stronger on all three participant-separated validation checks. That suggests text carries useful action information, but we did not train a text-plus-sensor model or evaluate one on the test set.”
