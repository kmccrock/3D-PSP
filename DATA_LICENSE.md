# Data attribution and terms

## Source dataset

The antibody identifiers, assay measurements, Fv structures and baseline descriptor
panels used by this work come from:

> **GDPa1: Antibody developability dataset**
> Ginkgo Datapoints
> <https://huggingface.co/datasets/ginkgo-datapoints/GDPa1>

The version used here is `GDPa1_v1.2_20250814`. A blinded held-out set, GDPa3, was
obtained from Ginkgo Datapoints on request.

Associated preprint: *PROPHET-Ab: A high-throughput platform for biophysical antibody
developability assessment to enable AI/ML model training*,
<https://www.biorxiv.org/content/10.1101/2025.05.01.651684v1>

## Terms of the source dataset

Ginkgo Datapoints makes the dataset available under the following terms:

> For non-commercial use: licensed under CC BY-NC.
>
> For commercial use (excluding resale, relicensing, or redistribution of the Dataset
> itself): licensed under CC BY.
>
> Use involving the resale, redistribution, or relicensing of the Dataset itself or its
> contents is not permitted under these licenses.

CC BY-NC 4.0: <https://creativecommons.org/licenses/by-nc/4.0/>

The dataset is provided by Ginkgo Datapoints without warranties of any kind, as set out
in section 5 of CC BY-NC 4.0. Nothing in this repository modifies or adds to those
terms. No copyright notice is supplied on the dataset page; none is reproduced here.

## What this repository contains

**Not included, and not redistributed.** The GDPa1 assay table, the MOE and AbLang2
baseline descriptor panels, GDPa3 assay values and sequences, and the ABodyBuilder3 Fv
structures distributed with GDPa1 and GDPa3. These are dataset contents, whose
redistribution the terms above do not permit. Obtain them from Ginkgo Datapoints and
place them as described in `README.md` and in
`generated_output/full_run/input/README.md`.

**Included.** The 3D-PSP surface-property descriptors computed by the code in this
repository, together with that code and the modelling results.

The descriptors are **adapted material** derived from the dataset above: they are
computed surface statistics, not dataset records, and they do not reproduce any
sequence or assay value. They are made available for non-commercial use under
**CC BY-NC 4.0**, matching the terms under which the source dataset is used here, with
attribution to Ginkgo Datapoints as given above. Anyone redistributing them must keep
this attribution and this indication that the material has been modified.

The descriptor matrix covers the GDPa3 antibodies as well as the GDPa1 antibodies, and a
small number of per-structure geometry and timing tables list GDPa3 antibody names. No
GDPa3 assay value, sequence or structure is included.
