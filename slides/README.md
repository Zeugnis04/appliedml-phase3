# Five-slide Beamer presentation

`phase3_final_beamer.tex` compiles to `phase3_final_beamer.pdf` with exactly five content slides and no title slide. It uses the user's existing `beamerthemecolumbia.sty` (Columbia palette on Metropolis) and the Avenir fonts installed on macOS. The presentation follows `final_pre_grading_criteria.pdf`: methodology and rationale, comparison models, results with a table and confusion matrix, a take-home message, limitations, and future directions. It is sized for a five-minute presentation. `presenter_script.md` gives a timed speaking script.

For presenting, open `phase3_final_beamer.pdf` full screen on the projector and keep `presenter_view.pdf` on your laptop, tablet, or phone. Each page of the presenter view has the matching slide and its full script side by side; advance both PDFs when changing slides. On a laptop with an external display, use extended display mode so the audience sees only the slide PDF. The editable script is `presenter_script.md`.

`presentation_qa.md` contains likely class questions with short, evidence-based answers for practice after the five-minute talk.

Compile from this directory:

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error phase3_final_beamer.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error presenter_view.tex
```

Keep `beamerthemecolumbia.sty` and `assets/` beside the `.tex` file. Slide 1 uses a synchronized ego/exo training clip; the gaze point and gaze-centered crop are drawn from that clip's attention CSV (`frame_000004.jpg`, valid gaze at 733.984, 335.712 pixels in a 1600x1200 ego frame). `assets/test_confusion_cells.tex` is generated from the selected model's saved test confusion matrix. The four-modality run is labeled exploratory because the supplied dataset README specifies three modalities.
