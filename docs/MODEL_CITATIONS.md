# Model citations

Using a predefined NeuroAM model, morphology, electrode definition, montage,
configuration, or sample dataset requires citation of the publications
associated with that item. This requirement is a condition of the NeuroAM
license.

Always check the model's own README and configuration metadata. Those files
are authoritative when they identify additional or more specific references.
If a model's provenance is marked unresolved, do not make a species or source
claim that goes beyond the documented evidence.

## Core Admittance Method

When the Admittance Method or multiresolution AM implementation is material to
the work, cite:

1. Cela CJ. *A Multiresolution Admittance Method for Large-Scale
   Bioelectromagnetic Interactions.* PhD dissertation, North Carolina State
   University; 2010. <http://www.lib.ncsu.edu/resolver/1840.16/6636>
2. Eberdt M, Brown PK, Lazzi G. Two-dimensional SPICE-linked multiresolution
   impedance method for low-frequency electromagnetic interactions. *IEEE
   Transactions on Biomedical Engineering.* 2003;50(7):881-889.
   <https://doi.org/10.1109/TBME.2003.813534>

## RatCC anatomy and laboratory montages

For results produced with the supplied RatCC eye/head anatomy or its
laboratory montage definitions, cite the publication associated with the
model lineage:

1. Kim TE, Iseri E, Peng MG, Medvidovic S, Silliman T, Pahlavan P, et al.
   Electric field stimulation directs target-specific axon regeneration and
   partial restoration of vision after optic nerve crush injury. *PLOS ONE.*
   2025;20(1):e0315562.
   <https://doi.org/10.1371/journal.pone.0315562>

Also cite any more specific reference named in the configuration or model
README used for the analysis. The repository's full-head inputs and some
validation resources have separate laboratory provenance and may require
additional permission beyond citation.

## D1 and A2i retinal ganglion cell models

For use of the supplied D1 or A2i morphology/biophysics directories, cite:

1. Paknahad J, Loizos K, Humayun M, Lazzi G. Targeted stimulation of retinal
   ganglion cells in epiretinal prostheses: a multiscale computational study.
   *IEEE Transactions on Neural Systems and Rehabilitation Engineering.*
   2020;28(11):2548-2556.
   <https://doi.org/10.1109/TNSRE.2020.3027560>
2. Rockhill RL, Daly FJ, MacNeil MA, Brown SP, Masland RH. The diversity of
   ganglion cells in a mammalian retina. *Journal of Neuroscience.*
   2002;22(9):3831-3843.
   <https://doi.org/10.1523/JNEUROSCI.22-09-03831.2002>

The supplied READMEs record an unresolved provenance issue: the D1/A2i naming
is associated with the rabbit classification, while the exact supplied SWC
lineage may derive from mouse material. Cite the papers above for the model
lineage, but do not describe these files as validated rat, rabbit, or mouse
morphologies until that provenance is resolved.

## Literature-derived electrode configurations

Use the references below when using the corresponding predefined
configuration. A configuration may require more than one citation when its
protocol and its electrode dimensions come from different publications.

| Configuration | Required reference publication(s) |
| --- | --- |
| TES-GPS / OkuEl (`ratcc_tes_gps.json`) | Lorenz K, Schuster A, Michel HM, et al. *BMJ Open.* 2026;16:e112879. <https://doi.org/10.1136/bmjopen-2025-112879> |
| VIRON periorbital (`ratcc_viron_periorbital.json`) | Schittkowski M, Pohlner J, Mercieca K, et al. *BMJ Open.* 2025;15:e091705. <https://doi.org/10.1136/bmjopen-2024-091705>; and Gall C, Schmidt S, Schittkowski MP, et al. *PLOS ONE.* 2016;11:e0156134. <https://doi.org/10.1371/journal.pone.0156134> when using the inherited cup/return dimensions. |
| VIRON six-position orbital array (`ratcc_viron_orbital6.json`) | Hunold A, Ortega D, Freitag S, et al. *Life.* 2025;15:820. <https://doi.org/10.3390/life15050820> |

The complete source strings are retained in
`configs/clinical_electrode_parameters.json` and the individual configuration
files. Cite any additional publications named there when their parameters are
used.

## Citing NeuroAM Studio

In addition to model-specific citations, identify NeuroAM Studio by name and
cite the archived software release or NeuroAM software paper once those
identifiers are published. Until then, cite the GitHub repository, including
the release tag or commit hash and access date.
