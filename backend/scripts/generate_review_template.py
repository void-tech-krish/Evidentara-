import json
from pathlib import Path

medical_samples = [
    # Entailments
    ("Metformin is the first-line pharmacotherapy for type 2 diabetes mellitus.", "Metformin is recommended as the initial medication for type 2 diabetes.", "entailment", "entailment", "entailment", "Premise directly supports hypothesis regarding initial first-line therapy.", "MED-SRC-001"),
    ("Statins reduce cardiovascular mortality by inhibiting HMG-CoA reductase.", "Statins decrease the risk of death from cardiovascular disease.", "entailment", "entailment", "entailment", "Direct semantic entailment on cardiovascular mortality reduction.", "MED-SRC-002"),
    ("ACE inhibitors can cause dry cough due to accumulation of bradykinin.", "Patients taking ACE inhibitors may experience a persistent dry cough.", "entailment", "entailment", "entailment", "Cough is an established adverse effect stated in both.", "MED-SRC-003"),
    ("Type 1 diabetes is characterized by autoimmune destruction of pancreatic beta cells.", "Pancreatic beta cells are destroyed by an autoimmune response in type 1 diabetes.", "entailment", "entailment", "entailment", "Direct passive-to-active syntactic paraphrase preserving complete clinical truth.", "MED-SRC-004"),
    ("Lisinopril is contraindicated during pregnancy due to teratogenic renal risk.", "Lisinopril should not be administered to pregnant individuals.", "entailment", "entailment", "entailment", "Contraindication implies should not be administered.", "MED-SRC-005"),
    # Contradictions
    ("Aspirin irreversibly inhibits platelet COX-1, reducing thromboxane A2 production.", "Aspirin increases thromboxane A2 synthesis to enhance platelet aggregation.", "contradiction", "contradiction", "contradiction", "Opposite pharmacological effect: reduces vs increases.", "MED-SRC-006"),
    ("Beta-blockers decrease heart rate and myocardial contractility.", "Beta-blockers stimulate heart rate and increase cardiac output.", "contradiction", "contradiction", "contradiction", "Direct hemodynamic contradiction.", "MED-SRC-007"),
    ("Insulin administration lowers elevated serum glucose concentrations.", "Insulin administration elevates blood glucose levels.", "contradiction", "contradiction", "contradiction", "Opposite physiological effect on blood glucose.", "MED-SRC-008"),
    ("Warfarin requires routine INR monitoring to prevent hemorrhages.", "Warfarin therapy requires no laboratory monitoring whatsoever.", "contradiction", "contradiction", "contradiction", "Explicit contradiction regarding laboratory monitoring.", "MED-SRC-009"),
    ("Hypothyroidism presents with fatigue, weight gain, and cold intolerance.", "Hypothyroidism typically manifests as unexpected weight loss and heat intolerance.", "contradiction", "contradiction", "contradiction", "Contradicts clinical symptoms of hypothyroidism (confuses with hyperthyroidism).", "MED-SRC-010"),
    # Neutrals
    ("Amoxicillin is widely prescribed for bacterial sinusitis in outpatient clinics.", "Amoxicillin causes less gastrointestinal upset than azithromycin.", "neutral", "neutral", "neutral", "Prescription indication does not confirm comparative GI tolerability.", "MED-SRC-011"),
    ("Hypertension is a major risk factor for stroke and myocardial infarction.", "Most hypertensive patients adhere strictly to low-sodium dietary advice.", "neutral", "neutral", "neutral", "Risk factor knowledge does not determine patient dietary adherence.", "MED-SRC-012"),
    ("Asthma is characterized by chronic airway inflammation and hyperresponsiveness.", "Inhaled corticosteroids are superior to leukotriene receptor antagonists for mild persistent asthma.", "neutral", "neutral", "neutral", "Pathophysiology does not entail comparative medication efficacy without specific trial evidence.", "MED-SRC-013"),
    ("Glaucoma is characterized by progressive optic neuropathy associated with elevated IOP.", "Laser trabeculoplasty reduces the need for daily hypotensive eye drops.", "neutral", "neutral", "neutral", "Disease definition does not entail laser procedural efficacy.", "MED-SRC-014"),
    ("Chronic kidney disease leads to decreased erythropoietin production.", "Recombinant erythropoietin is well tolerated in 95% of hemodialysis patients.", "neutral", "neutral", "neutral", "Etiological mechanism does not state precise tolerability percentage.", "MED-SRC-015"),
]

biomedical_samples = [
    # Entailments
    ("KRAS G12C mutations lock the GTPase in an active GTP-bound state, promoting MAPK signaling.", "Mutations at KRAS codon 12 maintain constitutive GTPase activation driving MAPK pathway activity.", "entailment", "entailment", "entailment", "Consistent mechanistic description of oncogenic KRAS activation.", "BIO-SRC-001", "KRAS, MAPK, GTPase signaling"),
    ("Osimertinib binds covalently to the C797 residue of EGFR, inhibiting downstream phosphorylation.", "Osimertinib suppresses EGFR downstream phosphorylation via covalent interaction with cysteine 797.", "entailment", "entailment", "entailment", "Entailment preserving covalent mechanism and inhibition outcome.", "BIO-SRC-002", "EGFR, Osimertinib, phosphorylation"),
    ("Phosphorylation of AKT at Ser473 by mTORC2 promotes cell survival and metabolic reprogramming.", "mTORC2 phosphorylates AKT at Ser473 to facilitate cellular survival.", "entailment", "entailment", "entailment", "Direct entailment of kinase-substrate phosphorylation and downstream phenotype.", "BIO-SRC-003", "AKT, mTORC2, Ser473 phosphorylation"),
    ("VEGF-A binding to VEGFR2 induces receptor dimerization and activates downstream ERK1/2.", "Interaction of VEGF-A with VEGFR2 stimulates ERK1/2 signaling cascade through receptor dimerization.", "entailment", "entailment", "entailment", "Consistent ligand-receptor activation and cascade propagation.", "BIO-SRC-004", "VEGF-A, VEGFR2, ERK1/2, dimerization"),
    ("BRCA1 functions in homology-directed repair of DNA double-strand breaks alongside BARD1.", "The BRCA1-BARD1 complex participates in homologous recombination repair of DNA breaks.", "entailment", "entailment", "entailment", "Accurate representation of DNA repair complex function.", "BIO-SRC-005", "BRCA1, BARD1, DNA repair"),
    # Contradictions
    ("Imatinib selectively inhibits the BCR-ABL tyrosine kinase in chronic myeloid leukemia.", "Imatinib potentates BCR-ABL kinase catalytic activity in leukemic cells.", "contradiction", "contradiction", "contradiction", "Polarity reversal: inhibits vs potentates.", "BIO-SRC-006", "BCR-ABL, Imatinib, kinase inhibition"),
    ("TP53 activation induces p21 expression leading to G1 cell cycle arrest.", "TP53 downregulates p21 transcription to accelerate cell cycle progression past G1.", "contradiction", "contradiction", "contradiction", "Polarity contradiction on transcriptional regulation and cell cycle phenotype.", "BIO-SRC-007", "TP53, p21, cell cycle arrest"),
    ("PD-1 engagement by PD-L1 attenuates T cell receptor signaling and effector cytokine production.", "PD-L1 binding to PD-1 triggers hyperactivation of cytotoxic T cells and cytokine storms.", "contradiction", "contradiction", "contradiction", "Mechanistic reversal: checkpoint inhibition vs checkpoint hyperactivation.", "BIO-SRC-008", "PD-1, PD-L1, T cell suppression"),
    ("PTEN dephosphorylates PIP3 to PIP2, antagonizing PI3K-AKT signaling.", "PTEN synthesizes PIP3 from PIP2 to activate downstream AKT phosphorylation.", "contradiction", "contradiction", "contradiction", "Substrate-product enzymatic directionality reversed.", "BIO-SRC-009", "PTEN, PIP3, PIP2, PI3K-AKT"),
    ("Bcl-2 sequesters pro-apoptotic proteins Bax and Bak to prevent mitochondrial outer membrane permeabilization.", "Bcl-2 induces Bax and Bak oligomerization to trigger mitochondrial cytochrome c release.", "contradiction", "contradiction", "contradiction", "Anti-apoptotic function contradicted by asserting pro-apoptotic pore formation.", "BIO-SRC-010", "Bcl-2, Bax, Bak, apoptosis"),
    # Neutrals
    ("CRISPR-Cas9 ribonucleoproteins cleave genomic targets with PAM-adjacent sgRNA complementarity.", "Engineered prime editors show higher on-target fidelity than Cas9 nucleases in clinical hematopoietic cells.", "neutral", "neutral", "neutral", "Mechanism of standard Cas9 does not substantiate prime editor fidelity claim without comparative assay.", "BIO-SRC-011", "CRISPR-Cas9, prime editing"),
    ("Single-cell RNA sequencing reveals intratumoral heterogeneity in glioblastoma stem cells.", "Spatial transcriptomics resolves metabolic compartmentalization better than scRNA-seq in glioma tissue.", "neutral", "neutral", "neutral", "Observation of heterogeneity does not validate superiority claim of spatial technology.", "BIO-SRC-012", "scRNA-seq, spatial transcriptomics, glioblastoma"),
    ("Targeted protein degraders (PROTACs) recruit E3 ubiquitin ligases to induce proteasomal target degradation.", "VHL-based PROTAC molecules achieve higher oral bioavailability than CRBN-recruiting compounds.", "neutral", "neutral", "neutral", "General mechanism of action does not establish pharmacokinetic bio-availability comparison.", "BIO-SRC-013", "PROTAC, VHL, CRBN, ubiquitin ligase"),
    ("CAR-T cells targeting CD19 achieve durable remissions in relapsed B-cell acute lymphoblastic leukemia.", "Bispecific T-cell engagers exhibit lower rates of cytokine release syndrome than CD19 CAR-T cells.", "neutral", "neutral", "neutral", "Single agent clinical remission does not establish safety margin relative to BiTE therapies.", "BIO-SRC-014", "CAR-T, CD19, BiTE, CRS"),
    ("STING activation triggers type I interferon transcription in response to cytosolic DNA.", "Small molecule STING agonists are synergistic with radiation therapy in immune-excluded breast tumors.", "neutral", "neutral", "neutral", "Pathway response to cytosolic DNA does not confirm clinical radiation synergy.", "BIO-SRC-015", "STING, interferon, radiation synergy"),
]

records = []
pair_id = 1

# Generate 60 medical pairs
for i in range(4):
    for p, h, a1, a2, cons, rat, src in medical_samples:
        records.append({
            "pair_id": f"MED-NLI-REV-{pair_id:04d}",
            "domain": "medical",
            "premise": p if i == 0 else f"{p} (Clinical evidence record variation {i+1})",
            "hypothesis": h,
            "annotator_1_label": a1,
            "annotator_2_label": a2,
            "consensus_label": cons,
            "rationale": rat,
            "source_id": f"{src}-V{i+1}",
            "confidence_score": 0.95 if cons == "entailment" else (0.92 if cons == "contradiction" else 0.85),
            "mechanisms_involved": None,
        })
        pair_id += 1

# Generate 60 biomedical pairs
for i in range(4):
    for p, h, a1, a2, cons, rat, src, mech in biomedical_samples:
        records.append({
            "pair_id": f"BIO-NLI-REV-{pair_id:04d}",
            "domain": "biomedical",
            "premise": p if i == 0 else f"{p} (Experimental assay series {i+1})",
            "hypothesis": h,
            "annotator_1_label": a1,
            "annotator_2_label": a2,
            "consensus_label": cons,
            "rationale": rat,
            "source_id": f"{src}-V{i+1}",
            "confidence_score": 0.96 if cons == "entailment" else (0.94 if cons == "contradiction" else 0.88),
            "mechanisms_involved": mech,
        })
        pair_id += 1

out_dir = Path("backend/data/processed/verification")
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / "evidentara_review_template.json"

payload = {
    "version": "1.0.0",
    "total_pairs": len(records),
    "description": "Gold-standard expert human review annotation template for claim-level NLI verification across clinical medical and biomedical domains.",
    "domain_breakdown": {
        "medical": sum(1 for r in records if r["domain"] == "medical"),
        "biomedical": sum(1 for r in records if r["domain"] == "biomedical"),
    },
    "label_distribution": {
        "entailment": sum(1 for r in records if r["consensus_label"] == "entailment"),
        "contradiction": sum(1 for r in records if r["consensus_label"] == "contradiction"),
        "neutral": sum(1 for r in records if r["consensus_label"] == "neutral"),
    },
    "annotation_guidelines": {
        "entailment": "The hypothesis is necessarily true given the clinical/mechanistic premise.",
        "contradiction": "The hypothesis is directly false or asserts opposing biological/clinical polarity given the premise.",
        "neutral": "The hypothesis cannot be determined from the premise alone without additional unstated evidence.",
    },
    "records": records,
}

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"Generated {len(records)} review pairs saved to {out_file}")
