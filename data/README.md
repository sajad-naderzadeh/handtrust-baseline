# Data

No biometric images are committed to this repository. Obtain each dataset directly
from its owner and comply with its current licence, consent, retention, and access
requirements before use. This project does not provide a downloader because the
candidate datasets have different access procedures and terms.

Access check (reviewed 26 November 2026; confirm again at request time):

- [IIT Delhi Touchless Palmprint v1](https://www4.comp.polyu.edu.hk/~csajaykr/IITD/Database_Palm.htm) is provided to researchers after an online application and email confirmation; commercial use and redistribution are prohibited.
- [PolyU-IITD Contactless Palmprint v3](https://www4.comp.polyu.edu.hk/~csajaykr/palmprint3.htm) requires an application and a licence signed by an authorised institutional representative. Approval is not automatic; commercial use, redistribution, and publishing images have restrictions.
- CASIA and Tongji should be treated as registration/request-access datasets unless their current owner supplies written terms that say otherwise. Do not infer a data licence from a GitHub helper repository or a paper.

The baseline is designed to work with either permitted pair (for example IITD v1
as A and PolyU-IITD v3 as B); this is a deployment choice, not an endorsement
that the datasets share consent scope or that they may be redistributed.

Expected layout (sessions are optional):

```
data/dataset_a/<identity>/<image>
data/dataset_a/<identity>/<session>/<image>
data/dataset_b/<identity>/<image>
```

Images should be pre-cropped palm ROIs. Run `python src/splits.py --root
data/dataset_a --output data/splits/dataset_a_seed2026.json --seed 2026` after
checking the dataset licence and image layout.
