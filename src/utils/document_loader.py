# src/utils/document_loader.py
"""
Handles loading and preprocessing disease-related documents
from multiple formats: txt, pdf, json, markdown.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from loguru import logger
from rich.console import Console

console = Console()


@dataclass
class DiseaseDocument:
    """Structured representation of a disease document."""
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    disease_name: Optional[str] = None
    category: Optional[str] = None


class DiseaseDocumentLoader:
    """
    Loads disease information from multiple sources.
    Supports: .txt, .json, .md files and built-in sample data.
    """

    SUPPORTED_EXTENSIONS = {".txt", ".json", ".md", ".pdf"}

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> List[DiseaseDocument]:
        """Load all documents from the data directory."""
        docs: List[DiseaseDocument] = []

        # Load from files
        for ext in self.SUPPORTED_EXTENSIONS:
            for file_path in self.data_dir.glob(f"**/*{ext}"):
                try:
                    loaded = self._load_file(file_path)
                    docs.extend(loaded)
                    logger.info(f"Loaded {len(loaded)} docs from {file_path.name}")
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")

        # Load built-in sample data if directory is empty
        if not docs:
            logger.info("No files found — loading built-in disease knowledge base")
            docs = self._load_builtin_data()

        logger.success(f"Total documents loaded: {len(docs)}")
        return docs

    def _load_file(self, file_path: Path) -> List[DiseaseDocument]:
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            return self._load_json(file_path)
        elif suffix in {".txt", ".md"}:
            return self._load_text(file_path)
        elif suffix == ".pdf":
            return self._load_pdf(file_path)
        return []

    def _load_text(self, file_path: Path) -> List[DiseaseDocument]:
        content = file_path.read_text(encoding="utf-8")
        return [DiseaseDocument(
            doc_id=file_path.stem,
            content=content,
            source=str(file_path),
            metadata={"file": file_path.name, "type": "text"}
        )]

    def _load_json(self, file_path: Path) -> List[DiseaseDocument]:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        docs = []
        items = data if isinstance(data, list) else [data]
        for i, item in enumerate(items):
            content = item.get("content", item.get("text", json.dumps(item)))
            docs.append(DiseaseDocument(
                doc_id=f"{file_path.stem}_{i}",
                content=content,
                source=str(file_path),
                disease_name=item.get("disease"),
                category=item.get("category"),
                metadata={**item, "file": file_path.name}
            ))
        return docs

    def _load_pdf(self, file_path: Path) -> List[DiseaseDocument]:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return [DiseaseDocument(
                doc_id=file_path.stem,
                content=text,
                source=str(file_path),
                metadata={"file": file_path.name, "pages": len(reader.pages), "type": "pdf"}
            )]
        except ImportError:
            logger.warning("pypdf not installed. Skipping PDF loading.")
            return []

    def _load_builtin_data(self) -> List[DiseaseDocument]:
        """Comprehensive built-in disease knowledge base."""
        diseases = [
            {
                "id": "diabetes_t2",
                "disease": "Type 2 Diabetes",
                "category": "Metabolic",
                "content": """Type 2 Diabetes Mellitus

Overview:
Type 2 diabetes is a chronic metabolic disorder characterized by high blood glucose levels due to insulin resistance and relative insulin deficiency. It accounts for 90-95% of all diabetes cases.

Causes & Risk Factors:
- Insulin resistance in muscle, fat, and liver cells
- Genetic predisposition (family history increases risk by 40%)
- Obesity (BMI > 30), especially abdominal adiposity
- Physical inactivity and sedentary lifestyle
- Age over 45 years
- Prediabetes, gestational diabetes history
- Polycystic ovary syndrome (PCOS)
- Hypertension and dyslipidemia

Symptoms:
- Polyuria (frequent urination)
- Polydipsia (excessive thirst)
- Polyphagia (increased hunger)
- Unexplained weight loss
- Fatigue and blurred vision
- Slow-healing sores or frequent infections
- Darkened skin (acanthosis nigricans)

Diagnosis:
- Fasting plasma glucose ≥ 126 mg/dL
- 2-hour plasma glucose ≥ 200 mg/dL (OGTT)
- HbA1c ≥ 6.5%
- Random glucose ≥ 200 mg/dL with symptoms

Treatment:
Lifestyle: Diet modification (low glycemic index), 150 min/week moderate exercise
Medications: Metformin (first-line), SGLT2 inhibitors, GLP-1 agonists, sulfonylureas, DPP-4 inhibitors, insulin

Complications:
- Cardiovascular disease (2-4x higher risk)
- Diabetic nephropathy (kidney disease)
- Diabetic retinopathy (leading cause of blindness)
- Peripheral neuropathy
- Diabetic foot ulcers and amputations

Prevention:
Losing 5-7% body weight and 150 min/week physical activity reduces risk by 58% in high-risk individuals."""
            },
            {
                "id": "hypertension",
                "disease": "Hypertension",
                "category": "Cardiovascular",
                "content": """Hypertension (High Blood Pressure)

Overview:
Hypertension is a chronic condition where blood pressure in the arteries is persistently elevated. It is defined as systolic BP ≥ 130 mmHg or diastolic BP ≥ 80 mmHg (AHA 2017 guidelines). Often called the "silent killer" as it typically has no symptoms.

Classification:
- Normal: < 120/80 mmHg
- Elevated: 120-129 / < 80 mmHg
- Stage 1: 130-139 / 80-89 mmHg
- Stage 2: ≥ 140 / ≥ 90 mmHg
- Hypertensive Crisis: > 180 / > 120 mmHg

Causes:
Primary (essential) hypertension: 90-95% of cases; multifactorial
Secondary hypertension causes: Renal artery stenosis, primary aldosteronism, Cushing's syndrome, obstructive sleep apnea, thyroid disorders, medications (NSAIDs, OCPs)

Risk Factors:
- Age (risk increases after 65)
- Family history
- High sodium diet (> 2,300 mg/day)
- Obesity, physical inactivity
- Excessive alcohol consumption
- Smoking, stress, sleep apnea

Symptoms:
Usually asymptomatic; severe cases may cause headaches, shortness of breath, nosebleeds, visual changes.

Diagnosis:
- Average of 2+ readings on 2+ occasions
- Ambulatory BP monitoring (24-hour)
- Echocardiogram, urinalysis, metabolic panel for organ damage

Treatment:
Lifestyle: DASH diet, sodium restriction, weight loss, exercise, alcohol limitation
Medications: ACE inhibitors, ARBs, calcium channel blockers, thiazide diuretics, beta-blockers

Complications:
- Stroke (4-6x increased risk)
- Myocardial infarction
- Heart failure
- Chronic kidney disease
- Hypertensive retinopathy
- Peripheral artery disease"""
            },
            {
                "id": "covid19",
                "disease": "COVID-19",
                "category": "Infectious",
                "content": """COVID-19 (Coronavirus Disease 2019)

Overview:
COVID-19 is an infectious disease caused by SARS-CoV-2 (Severe Acute Respiratory Syndrome Coronavirus 2). First identified in Wuhan, China, in December 2019, it became a global pandemic in 2020.

Transmission:
- Respiratory droplets and aerosols (primary route)
- Close contact with infected persons
- Less commonly: contaminated surfaces
- Incubation period: 2-14 days (average 5-6 days)

Symptoms:
Mild: Fever, dry cough, fatigue, loss of taste/smell, sore throat, headache, myalgia
Severe: Dyspnea, chest pain, SpO2 < 94%, altered mental status
Critical: Respiratory failure, multi-organ dysfunction, septic shock

Disease Severity:
- Asymptomatic: ~40%
- Mild: ~40%
- Moderate: ~15%
- Severe/Critical: ~5%

High-risk groups: Age > 60, immunocompromised, diabetes, cardiovascular disease, obesity, CKD

Diagnosis:
- RT-PCR (gold standard): Nasopharyngeal swab
- Rapid antigen tests: Lower sensitivity, rapid results
- Antibody tests: For prior infection/immune status
- CT scan: Ground-glass opacities in severe cases

Treatment:
Mild: Supportive care (rest, fluids, OTC medications)
Moderate-Severe: Antiviral (Paxlovid, remdesivir), dexamethasone, anticoagulation
Critical: ICU care, mechanical ventilation, prone positioning

Prevention:
- mRNA vaccines (Pfizer, Moderna), vector vaccines (J&J, AZ)
- Masking in high-risk settings
- Hand hygiene, ventilation
- Testing and isolation

Long COVID:
Persistent symptoms > 4 weeks post-infection including fatigue, brain fog, dyspnea, palpitations — affects ~10-30% of infected individuals."""
            },
            {
                "id": "malaria",
                "disease": "Malaria",
                "category": "Infectious",
                "content": """Malaria

Overview:
Malaria is a life-threatening mosquito-borne disease caused by Plasmodium parasites. Five species infect humans: P. falciparum (most deadly), P. vivax (most widespread), P. malariae, P. ovale, P. knowlesi.

Epidemiology:
- ~249 million cases globally (2022, WHO)
- ~608,000 deaths annually, mostly in sub-Saharan Africa
- Children under 5 account for 80% of deaths
- Endemic in 84 countries

Transmission:
- Bite of infected female Anopheles mosquito
- Rarely: Blood transfusion, organ transplant, needle sharing
- Congenital (mother to fetus)

Life Cycle:
Liver stage (hepatic): Sporozoites → liver cells (exo-erythrocytic)
Blood stage (erythrocytic): Merozoites infect RBCs → symptoms occur
Sexual stage: Gametocytes form → mosquito completes cycle

Symptoms (appear 10-15 days post-bite):
- Classic triad: Fever, chills, sweating (cyclical: every 48 or 72 hrs)
- Headache, nausea, vomiting, myalgia
- Severe P. falciparum: Cerebral malaria, severe anemia, acute kidney injury, respiratory distress, hypoglycemia

Diagnosis:
- Peripheral blood smear (gold standard)
- Rapid diagnostic tests (RDTs): HRP2 antigen
- PCR: High sensitivity, species identification
- CBC: Thrombocytopenia, anemia

Treatment:
Uncomplicated P. falciparum: Artemisinin-based combination therapy (ACT)
P. vivax/ovale: Chloroquine + Primaquine (radical cure)
Severe malaria: IV artesunate (preferred) or IV quinine

Prevention:
- Insecticide-treated bed nets (ITNs)
- Indoor residual spraying (IRS)
- Chemoprophylaxis for travelers
- RTS,S/AS01 vaccine (approved 2021) — 30-50% efficacy against severe malaria"""
            },
            {
                "id": "alzheimers",
                "disease": "Alzheimer's Disease",
                "category": "Neurological",
                "content": """Alzheimer's Disease

Overview:
Alzheimer's disease (AD) is the most common cause of dementia, accounting for 60-80% of cases. It is a progressive neurodegenerative disorder characterized by amyloid-beta plaques, tau neurofibrillary tangles, and neuronal loss.

Epidemiology:
- ~6.9 million Americans over 65 affected (2024)
- Doubles in prevalence every 5 years after age 65
- Women are disproportionately affected (2:1 ratio)
- Leading cause of disability and institutionalization in older adults

Pathophysiology:
Amyloid cascade hypothesis: Aβ42 peptide aggregates → senile plaques
Tau pathology: Hyperphosphorylated tau → neurofibrillary tangles → neuronal death
Neuroinflammation: Microglial activation, astrogliosis
Neurotransmitter deficits: Cholinergic deficit (ACh), glutamatergic changes

Stages & Symptoms:
Early (MCI): Forgetfulness, mild word-finding difficulty, personality changes
Moderate: Significant memory loss, confusion, difficulty with ADLs, behavioral changes (agitation, wandering)
Severe: Inability to communicate, loss of mobility, total dependence, swallowing difficulties

Diagnosis:
- Clinical assessment (MMSE, MoCA)
- Amyloid PET scan, CSF biomarkers (Aβ42, p-tau)
- MRI/CT: Hippocampal atrophy
- Blood-based biomarkers (Aβ42/40, p-tau217) — emerging

Treatment:
Symptomatic: Donepezil, rivastigmine, galantamine (AChE inhibitors); memantine (NMDA antagonist)
Disease-modifying: Lecanemab (Leqembi), donanemab — anti-amyloid monoclonal antibodies (FDA approved 2023/2024)

Risk Factors:
- Age (strongest), APOE ε4 allele, family history
- Cardiovascular risk factors, TBI, depression
- Modifiable: Physical inactivity, smoking, hearing loss, social isolation

Caregiver Impact:
~11 million unpaid caregivers in US; $346 billion in unpaid care annually"""
            },
            {
                "id": "tuberculosis",
                "disease": "Tuberculosis",
                "category": "Infectious",
                "content": """Tuberculosis (TB)

Overview:
Tuberculosis is a bacterial infectious disease caused by Mycobacterium tuberculosis. It primarily affects the lungs (pulmonary TB) but can spread to other organs (extrapulmonary TB). TB is the world's second leading infectious disease killer after COVID-19.

Epidemiology:
- ~10.6 million new cases globally (2022, WHO)
- ~1.3 million deaths annually
- 8 countries account for 66% of burden: India, Indonesia, China, Philippines, Pakistan, Nigeria, Bangladesh, Congo

Transmission:
- Airborne: Droplet nuclei from active pulmonary TB patients
- Not transmitted by: Handshakes, surfaces, sharing utensils
- Latent TB: Infected but non-infectious (1/4 of world population)

Pathogenesis:
Primary infection → macrophage phagocytosis → granuloma formation (containment)
Reactivation: Occurs in 5-10% of latent cases, especially with immunosuppression

Forms:
- Latent TB infection (LTBI): Positive TST/IGRA, no symptoms, non-infectious
- Active pulmonary TB: Symptomatic, infectious
- Extrapulmonary: Lymph node, pleural, meningeal, bone (Pott's disease), renal, miliary

Symptoms:
Pulmonary: Chronic cough (≥2 weeks), hemoptysis, chest pain, night sweats, fever, weight loss, fatigue

Diagnosis:
- Sputum smear microscopy (AFB)
- GeneXpert MTB/RIF: Rapid PCR, detects rifampicin resistance
- Culture: Gold standard but takes 2-8 weeks
- Tuberculin skin test (TST/Mantoux), IGRA (QuantiFERON) for LTBI
- Chest X-ray: Upper lobe infiltrates, cavities

Treatment:
Active TB: HRZE (isoniazid, rifampicin, pyrazinamide, ethambutol) × 2 months → HR × 4 months
LTBI: Isoniazid 6-9 months or 3HP (rifapentine + isoniazid weekly × 12 weeks)
MDR-TB: 18-24 months with second-line agents (bedaquiline, linezolid)

Prevention:
- BCG vaccine (childhood)
- LTBI treatment in high-risk groups
- Infection control (ventilation, masks, UV light)"""
            },
            {
                "id": "breast_cancer",
                "disease": "Breast Cancer",
                "category": "Oncology",
                "content": """Breast Cancer

Overview:
Breast cancer is the most common cancer in women worldwide and the second leading cause of cancer death. It arises from breast epithelial cells, primarily ducts (ductal carcinoma) or lobules (lobular carcinoma).

Epidemiology:
- ~2.3 million new cases globally per year (2022)
- 1 in 8 women in the US will develop breast cancer
- 5-year survival: 99% (localized), 86% (regional), 31% (distant)
- Incidence increasing; mortality declining due to screening and treatment advances

Risk Factors:
Non-modifiable: Age, female sex, family history, BRCA1/BRCA2 mutations, dense breast tissue, prior chest radiation
Modifiable: Alcohol consumption, obesity (post-menopausal), HRT, nulliparity, late first pregnancy

Types:
- Ductal Carcinoma In Situ (DCIS): Non-invasive
- Invasive Ductal Carcinoma (IDC): Most common (70-80%)
- Invasive Lobular Carcinoma (ILC): 10-15%
- Triple-negative breast cancer (TNBC): ER-/PR-/HER2-, aggressive, poor prognosis
- HER2-positive: Overexpresses HER2 receptor
- Hormone receptor-positive (ER+/PR+): Most common, best prognosis

Symptoms:
- Painless lump (most common presentation)
- Nipple discharge, retraction, or inversion
- Skin changes: Peau d'orange, redness, dimpling
- Axillary lymphadenopathy
- Breast pain (uncommon)

Diagnosis:
- Mammography (screening: annually 40-74 years per ACS)
- Ultrasound, MRI for high-risk or dense breasts
- Core needle biopsy (definitive)
- Molecular subtypes: ER, PR, HER2, Ki-67
- Staging: TNM system; genetic testing (Oncotype DX)

Treatment:
Surgery: Lumpectomy + radiation OR mastectomy
Radiation: Adjuvant after breast-conserving surgery
Chemotherapy: Neoadjuvant (before surgery) or adjuvant
Targeted therapy: Trastuzumab (HER2+), CDK4/6 inhibitors (HR+)
Endocrine therapy: Tamoxifen, aromatase inhibitors (ER+)
Immunotherapy: Pembrolizumab (TNBC)

Prevention:
- Screening mammography
- BRCA testing and risk-reduction surgery for high-risk
- Tamoxifen/raloxifene chemoprevention
- Healthy weight, limit alcohol"""
            },
            {
                "id": "asthma",
                "disease": "Asthma",
                "category": "Respiratory",
                "content": """Asthma

Overview:
Asthma is a chronic inflammatory disease of the airways characterized by variable and recurring symptoms, reversible airflow obstruction, and bronchospasm. It affects ~262 million people globally.

Pathophysiology:
- Airway inflammation → bronchial hyperresponsiveness
- Bronchoconstriction (smooth muscle contraction)
- Mucus hypersecretion
- Airway remodeling in chronic disease

Types:
- Allergic (extrinsic): Most common; IgE-mediated; triggers: pollen, dust mites, pet dander
- Non-allergic (intrinsic): Exercise, cold air, infections, stress
- Occupational asthma: Workplace sensitizers
- Severe eosinophilic asthma: Type 2 inflammation
- Aspirin-exacerbated respiratory disease (AERD)

Symptoms:
- Episodic wheezing, coughing (worse at night/morning)
- Chest tightness, dyspnea
- Triggered by allergens, exercise, cold air, infections, smoke

Severity Classification:
Intermittent → Mild persistent → Moderate persistent → Severe persistent

Diagnosis:
- Spirometry: FEV1/FVC < 0.7, reversibility ≥ 12% with bronchodilator
- Peak flow monitoring
- Bronchial provocation testing (methacholine challenge)
- Allergy testing (skin prick, specific IgE)
- FeNO (fractional exhaled NO) for eosinophilic inflammation

Treatment:
Step approach (GINA guidelines):
Step 1: SABA PRN (salbutamol)
Step 2: Low-dose ICS (fluticasone)
Step 3: Low-dose ICS + LABA
Step 4: Medium-dose ICS + LABA
Step 5: High-dose ICS + LABA + biologics (omalizumab, mepolizumab, benralizumab)

Acute exacerbation: SABA nebulization, systemic steroids, O2, IV magnesium sulfate

Trigger avoidance:
- Allergen reduction (HEPA filters, encasements)
- Smoking cessation
- Annual influenza vaccine

Asthma Action Plan:
Patient-specific written plan based on peak flow and symptoms"""
            },
        ]

        docs = []
        for item in diseases:
            docs.append(DiseaseDocument(
                doc_id=item["id"],
                content=item["content"],
                disease_name=item["disease"],
                category=item["category"],
                source="built-in",
                metadata={
                    "disease": item["disease"],
                    "category": item["category"],
                    "source": "built-in"
                }
            ))
        return docs
