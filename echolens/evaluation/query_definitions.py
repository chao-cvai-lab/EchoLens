"""View descriptions and structure definitions used in the query sets (and in the comparison-model prompts).

One copy for every dataset: the query-set builder (``echolens/evaluation/build_query_set.py``) picks the B-mode or the
Doppler set; internal and external datasets use the same definitions.
"""

BMODE_VIEW_FULL = {
    "A2C": "apical two-chamber",
    "A3C": "apical three-chamber",
    "A4C": "apical four-chamber",
    "PLAX": "parasternal long-axis",
    "PSAX-AV": "parasternal short-axis at the aortic valve level",
    "PSAX-Apex": "parasternal short-axis at the apical level",
    "PSAX-MV": "parasternal short-axis at the mitral valve level",
    "PSAX-Mid-Level": "parasternal short-axis at the mid-ventricular level",
    "Subcostal-4C": "subcostal four-chamber",
    "Subcostal-Aorta": "subcostal abdominal aorta",
    "Subcostal-IVC": "subcostal inferior vena cava",
}

BMODE_STRUCT_DEF = {
    "LV": ("left ventricle", "the left ventricular cavity bounded by the endocardial border, from the mitral annulus to the apex"),
    "LA": ("left atrium", "the left atrial cavity, from the mitral annulus to the atrial roof"),
    "RV": ("right ventricle", "the right ventricular cavity bounded by the endocardial border"),
    "RA": ("right atrium", "the right atrial cavity, from the tricuspid annulus to the atrial roof"),
    "Mitral Valve": ("mitral valve", "the mitral leaflets and annulus between the left atrium and left ventricle"),
    "Tricuspid Valve": ("tricuspid valve", "the tricuspid leaflets and annulus between the right atrium and right ventricle"),
    "TV": ("tricuspid valve", "the tricuspid leaflets and annulus between the right atrium and right ventricle"),
    "Aortic Valve": ("aortic valve", "the aortic valve leaflets at the left ventricular outflow"),
    "Pulmonary Valve": ("pulmonary valve", "the pulmonary valve leaflets at the right ventricular outflow"),
    "IVS": ("interventricular septum", "the muscular wall between the left and right ventricles"),
    "IAS": ("interatrial septum", "the wall between the left and right atria"),
    "LVOT": ("left ventricular outflow tract", "the outflow region below the aortic valve"),
    "RVOT": ("right ventricular outflow tract", "the outflow region below the pulmonary valve"),
    "Aortic Root": ("aortic root", "the proximal aorta at the level of the sinuses"),
    "LV Apex": ("left ventricular apex", "the apical tip of the left ventricle"),
    "Apex": ("left ventricular apex", "the apical tip of the left ventricle"),
    "RV Free Wall": ("right ventricular free wall", "the lateral wall of the right ventricle"),
    "LV Inferior Wall": ("left ventricular inferior wall", "the inferior segment wall of the left ventricle"),
    "LV Anterior Wall": ("left ventricular anterior wall", "the anterior segment wall of the left ventricle"),
    "LV Lateral Wall": ("left ventricular lateral wall", "the lateral segment wall of the left ventricle"),
    "Inferolateral Wall": ("left ventricular inferolateral wall", "the inferolateral (posterior) wall of the left ventricle"),
    "IVC": ("inferior vena cava", "the inferior vena cava entering the right atrium"),
    "Abdominal Aorta": ("abdominal aorta", "the abdominal aorta in the subcostal view"),
}

DOPPLER_VIEW_FULL = {
    "CW-Aortic-Outflow": "continuous-wave Doppler aligned through the aortic valve",
    "CW-Mitral-Regurgitant-Flow": "continuous-wave Doppler aligned through the mitral regurgitant jet",
    "CW-Pulmonary-Forward-Flow": "continuous-wave Doppler aligned through the pulmonary valve",
    "CW-Tricuspid-Regurgitant-Flow": "continuous-wave Doppler aligned through the tricuspid regurgitant jet",
    "PW-Abdominal-Aorta-Flow": "pulsed-wave Doppler with the sample volume in the abdominal aorta",
    "PW-LVOT": "pulsed-wave Doppler with the sample volume in the left ventricular outflow tract",
    "PW-MV-Inflow": "pulsed-wave Doppler with the sample volume at the mitral leaflet tips",
    "TDI-MV-Lateral": "tissue Doppler imaging at the lateral mitral annulus",
    "TDI-MV-Medial": "tissue Doppler imaging at the medial (septal) mitral annulus",
    "TDI-TV-Lateral": "tissue Doppler imaging at the lateral tricuspid annulus",
}

_ONE_BEAT = "the waveform of a single cardiac cycle, not the full sweep"

DOPPLER_STRUCT_DEF = {
    "CW Aortic Outflow": (
        "aortic outflow envelope",
        f"the continuous-wave Doppler envelope of forward flow through the aortic valve -- {_ONE_BEAT}"),
    "CW Aortic Regurgitant Flow": (
        "aortic regurgitant envelope",
        f"the continuous-wave Doppler envelope of aortic regurgitation, directed opposite to forward outflow -- {_ONE_BEAT}"),
    "CW Mitral Regurgitant Flow": (
        "mitral regurgitant envelope",
        f"the continuous-wave Doppler envelope of the systolic mitral regurgitant jet -- {_ONE_BEAT}"),
    "CW Pulmonary Forward Flow": (
        "pulmonary forward-flow envelope",
        f"the continuous-wave Doppler envelope of forward flow through the pulmonary valve -- {_ONE_BEAT}"),
    "CW Pulmonary Regurgitant Flow": (
        "pulmonary regurgitant envelope",
        f"the continuous-wave Doppler envelope of pulmonary regurgitation, directed opposite to forward flow -- {_ONE_BEAT}"),
    "CW Tricuspid Regurgitant Flow": (
        "tricuspid regurgitant envelope",
        f"the continuous-wave Doppler envelope of the systolic tricuspid regurgitant jet -- {_ONE_BEAT}"),
    "PW Abdominal Aorta Flow": (
        "abdominal aortic flow envelope",
        f"the pulsed-wave Doppler envelope of flow in the abdominal aorta -- {_ONE_BEAT}"),
    "PW LVOT": (
        "LVOT flow envelope",
        f"the pulsed-wave Doppler envelope of systolic flow in the left ventricular outflow tract -- {_ONE_BEAT}"),
    "PW MV Inflow": (
        "mitral inflow envelope",
        f"the pulsed-wave Doppler envelope of diastolic mitral inflow, including its E and A waves -- {_ONE_BEAT}"),
    "TDI MV Lateral": (
        "lateral mitral annular tissue velocity",
        f"the tissue Doppler velocity envelope at the lateral mitral annulus -- {_ONE_BEAT}"),
    "TDI MV Medial": (
        "medial mitral annular tissue velocity",
        f"the tissue Doppler velocity envelope at the medial (septal) mitral annulus -- {_ONE_BEAT}"),
    "TDI TV Lateral": (
        "lateral tricuspid annular tissue velocity",
        f"the tissue Doppler velocity envelope at the lateral tricuspid annulus -- {_ONE_BEAT}"),
}

DEFINITIONS = {
    "bmode": (BMODE_VIEW_FULL, BMODE_STRUCT_DEF),
    "doppler": (DOPPLER_VIEW_FULL, DOPPLER_STRUCT_DEF),
}
