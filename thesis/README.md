# Thesis template

This LaTeX project contains an updated title page and revised Chapter 1 (Introduction), Chapter 2 (Literature Review), abstract, and bibliography for the thesis **Flow Matching for Noisy Label Detection in Medical Imaging**.

## Main research direction
The methodological foundation is DynaCor (Kim et al., CVPR 2024), which uses controlled label corruption and learned representations of training dynamics to distinguish clean and noisy labels. The proposed contribution is to extend this pipeline by integrating Flow Matching into the modeling of training-dynamics trajectories. The primary comparison is the original DynaCor versus the DynaCor+Flow Matching variant. Cross-entropy, small-loss filtering, Co-teaching, DivideMix, and Symmetric Cross Entropy are complementary baselines where feasible. The experiments measure both detection quality and downstream classification after filtering and retraining. No improvement is assumed in advance; the exact dataset and final baseline set remain subject to feasibility and supervisor approval.

## Compile
The project can be imported into Overleaf or compiled locally with LaTeX. The title page is included from `title.pdf`. References are stored in `ref.bib`.

## Important
Only the Abstract, Chapter 1 (Introduction), and Chapter 2 (Literature Review) are currently included. The placeholder chapters and appendix files from the original template have been removed. The proposal in Chapters 1–2 describes planned work and hypotheses, not experimental results already obtained.
