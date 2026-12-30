# Build the research record

[Read the PDF](main.pdf) or edit [main.tex](main.tex). The [ICLR 2027 author kit](https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip) supplies the unchanged style, bibliography style, natbib and fancyhdr. Review mode automatically prints a review header. This is an AI-authored technical record with no submission, peer-review outcome or claim of human authorship.

Run the following in this directory. The figures and table rows are already included.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

To regenerate the numeric tables and coverage curve first, use Python with matplotlib 3.11.2 and run `python -B tables.py`. This reads the verified CSVs under `../transfer/`. The three full simulator images in `figures/` are scene 4 of panel 1. LaTeX crops them for display. `python -B example_images.py` checks their decoded pixels against the simulator with the simulation environment and Pillow installed.

The short format uses pages 1–4 for the main text and AI statement. References begin on page 5. Appendices give derivations, scene inference, model provenance, counterexamples, auxiliary results and replay commands. [Build checks](build.txt) record font and layout checks. For the scope of the research and the limits of the evidence see the [project guide](../README.md).
