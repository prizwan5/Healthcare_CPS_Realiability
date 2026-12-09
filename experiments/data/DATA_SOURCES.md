# Dataset provenance

**Included and actually used:** scikit-learn `load_digits()` (UCI Optical Recognition of Handwritten Digits derivative, 1,797 grayscale 8x8 images, ten digit classes). Values divided by 16; fixed stratified 60/20/20 split (1,077/360/360, split seed 2026). This is a nonclinical benchmark, not medical data or a substitute for clinical validation. See https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html and https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits . The bundled data are the scikit-learn packaged derivative. Preserve source attribution.

**Not included:** original LIDC-IDRI, CBIS-DDSM, UCSF-PDGM, original processed samples, patient splits and labels, original models. Public repositories cannot reconstruct the specific study subsets without the original manifests and preprocessing. Network download was unavailable in the execution environment. Use authorized local copies:
- LIDC-IDRI: https://www.cancerimagingarchive.net/collection/lidc-idri/ (TCIA Data Retriever, original DICOM).
- CBIS-DDSM: https://www.cancerimagingarchive.net/collection/cbis-ddsm/ (TCIA Data Retriever and curated annotations).
- UCSF-PDGM: https://www.cancerimagingarchive.net/collection/ucsf-pdgm/ (original NIfTI and metadata).

Optional independent medical benchmark: MedMNIST v2, https://zenodo.org/records/10519195 , https://doi.org/10.1038/s41597-022-01721-8 . It is not identical to any original TCIA collection. No MedMNIST samples or results are included. Respect each dataset's terms and original attribution.

The medical loader accepts only author-preprocessed 2D PNG/JPEG/TIFF or normalized .npy images and a true manifest. It does not infer labels, patient IDs, imaging sequences, lesions, DICOM windows or MRI segmentation. The header is intentionally empty because these records are unavailable. Keep identifiers pseudonymous and private; do not redistribute original datasets without reviewing their terms.
