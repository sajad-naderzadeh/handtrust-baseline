# Limitations and scientific scope

- This is an evaluation baseline, not a new method and not evidence of state-of-the-art performance.
- Synthetic brightness, contrast, blur, noise, JPEG, rotation, and translation perturbations are not equivalent to real camera changes, populations, acquisition protocols, or physiological conditions.
- Results depend on the selected datasets, their collection protocol, ROI preprocessing, number of identities, and sampled verification pairs. Fixed identity-disjoint splits reduce leakage but do not establish broad generalisation.
- Cross-dataset evaluation can expose domain shift, but a single dataset B cannot represent deployment conditions.
- Subgroup analysis (for example, skin tone) is reported only when valid dataset metadata and sufficient samples exist. Absence of analysis supports no subgroup claim.
- Calibration is fit on validation pairs, but calibration can shift under a new acquisition domain. A probability should not be interpreted as a clinical, legal, or universal confidence statement.
- The Laplacian-based quality proxy is a crude blur indicator; rejection trades accessibility and coverage for lower measured error and must be reported with coverage.
- No health or physiological inference is made from hand images. This repository must not be repurposed for health diagnosis.
- Biometric data are sensitive: dataset licences, participant consent, retention, access control, and local law remain the operator's responsibility.
