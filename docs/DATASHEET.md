# Datasheet: LUMOS lumbar X-ray subset used in this project

Follows the structure of "Datasheets for Datasets" (Gebru et al.). Numbers come from the files prepared by `scripts/prepare_data.py`, not from the paper.

## Motivation

- **Purpose:** the dataset was used to build controlled distribution shifts and to evaluate shift detectors (CS-871 project). It was not collected for this purpose.
- **Created by:** the LUMOS dataset authors. Obtained for coursework.
- **Funding:** not known to us.

## Composition

- **Instances:** 803 patients. 801 have at least one lumbar X-ray. Patients 442 and 600 have empty image folders (see Missing data).
- **Images:** 1,616 DICOM files, covering 801 patients. Views: AP 802, lateral 799, unknown 15 (after the fallback rule below).
- **Per patient:** 792 patients have 2 images, 7 have 4, 1 has 3, 1 has 1.
- **Labels:** WHO class from the DXA T-score. Normal 289, Osteopenia 291, Osteoporosis 223.
- **Demographics:** female 648 (80.7%), male 155. Ethnicity is Asian for all 803 patients. Age 14 to 93 (mean 63.9). BMI 12.4 to 50.6 (mean 23.4).
- **Other fields:** DXA measurements (BMD, BMC, T-score, Z-score, `t_value`, `avgh`, `avgw`). These are kept in `dxa_DO_NOT_USE_AS_INPUT.csv` and must not be used as model inputs (target leakage).

## Collection process

- Taken from the LUMOS release (`lumos_clinical_data.xlsx` and zipped DICOM folders). Downloaded to `~/Downloads` and extracted by `scripts/prepare_data.py`.
- The DICOM file set is 4 images short of the course specification: 1,616 found, 1,620 expected. The zips for patients 741–770 and 781–790 were downloaded later and are now included. Patients 442 and 600 have empty folders on Zenodo as well, so the 4-image gap is not explained by missing zips.

## Preprocessing and labelling

- DICOM values are windowed with the file's VOI LUT, inverted for MONOCHROME1, clipped at the 0.5th and 99.5th percentiles, resized to 224×224 (INTER_AREA), and clipped to [0, 1]. See `src/preprocess.py`.
- View: the DICOM `ViewPosition` tag is present for 207 files. For the other 1,409 files the view comes from the filename suffix (`_1` = AP, `_2` = lateral). On the tagged files, the suffix rule matches about 88%. Each row records `view_source`, so the rule can be audited.
- Label: codes 0, 1, 2 are Normal, Osteopenia, Osteoporosis. Agreement with `t_value` is 99.8%. The T-score minimum rule agrees only 82.4%, so the label was not reproduced exactly from the spec's rule.

## Uses

- **Intended:** coursework on distribution-shift detection. Controlled shifts are built on the held-out patients only.
- **Not intended:** clinical decision making. The classifier reaches about 56% three-class image accuracy on held-out patients (lab notebook run) and must not be used for diagnosis.
- **Risks:** the classifier can learn non-anatomical cues (for example, spinal implants in one patient, or image acquisition differences). The sex, age and BMI correlations of each shift are reported in the verification table.

## Distribution

- Licence: CC BY-NC 4.0 (non-commercial). Data files are not committed to the repository (see `.gitignore`).
- Access to the raw data requires the original LUMOS terms.

## Maintenance

- The data is static. Changes to the file set (for example, receiving the missing zips) must be reflected in `scripts/prepare_data.py` and this datasheet.

## Known limitations

- Small sample: 801 patients with images, about 124 images in the ID test partition.
- The view labels depend on the filename rule for most images (see above).
- Single ethnicity (Asian), single imaging centre (not stated in our files), no follow-up information.
- Sex is imbalanced (81% female). Shifts that change class mix also change sex and age; this is reported, not removed.
