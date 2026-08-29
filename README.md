AI Security Alert Analyzer

SOC teams get flooded with alerts, and figuring out which ones actually matter is the hard part. CipherMind is my attempt at fixing that, it detects attacks in network traffic, figures out what kind of attack it is, scores how urgent it is, and explains why it made that call.

Built solo in about 8 hours with AI assistance, as a hackathon project on the UNSW-NB15 dataset.

How it works
Look at network traffic and decide: Normal or Attack
If it's an attack, figure out which kind (Generic, Exploits, DoS, etc)
Score how risky it is based on model confidence + how severe that attack type usually is
Turn that score into a severity label (Critical/High/Medium/Low)
Use SHAP to show which features drove the model's decision
Show all of it in a Streamlit dashboard

This isn't meant to replace an analyst. It's meant to help them not waste time on the alerts that don't matter.

The dataset

UNSW-NB15, a network traffic dataset with normal traffic plus 9 attack categories (Generic, Exploits, Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms). Used the pre-split CSV version.

The models

Stage 1, is this an attack at all?

Tried Logistic Regression, Random Forest, and XGBoost. Compared them on precision/recall/F1/ROC-AUC/PR-AUC, not just accuracy, since attack traffic is a minority class. XGBoost won on every metric (F1 0.9713).

Stage 2, what kind of attack is it?

Only runs on traffic Stage 1 flagged as an attack, no point classifying attack subtypes on traffic that isn't an attack. Tried Random Forest, XGBoost, and a class-weighted XGBoost (since the classes are wildly imbalanced, Worms is 0.11% of attack traffic vs 33.5% for Generic).

Judged everything on Macro-F1, not weighted-F1, because weighted metrics quietly ignore how badly you're doing on the tiny classes. Plain XGBoost won (Macro-F1 0.6257). The weighted version actually did worse (0.5892), kept that result in instead of hiding it, since it's a real finding.

Why risk scoring exists

Knowing something's an attack isn't enough, an analyst still needs to know what to look at first. So there's a scoring layer on top of the models that combines:

how confident the detector is
how severe that attack type typically is
how confident the classifier is, discounted by how reliable that classifier actually is on that class

UNSW-NB15 doesn't come with real severity labels, so the severity table is hand-built, not learned, I'm upfront about that in the code and here. Classes the classifier is bad at (Worms, Backdoor, Shellcode, all under 60% reliability) get their risk score capped, so a shaky guess can't accidentally become a "drop everything" alert.

Scores get bucketed into Critical/High/Medium/Low using percentile cutoffs from the actual score distribution, not arbitrary round numbers. The first version with fixed thresholds dumped 69% of alerts into Critical, which is useless.

Worth noting: even the percentile version has a known quirk, a big chunk of confidently-detected Generic alerts land on the exact same score and pile up right at the High/Medium line. Documented, not hidden, and not fixed yet, it's a real side effect of how confident the model gets on easy traffic, not a bug in the formula.

Explainability

SHAP shows which features actually drove a prediction, why the detector called something an attack, and why the classifier picked one attack type over another.

All of this is precomputed ahead of time rather than run live in the dashboard, since SHAP on a multiclass tree model isn't fast enough to run on every click.

One thing worth being clear about: SHAP explains the model's predictions. It does not explain the risk score, because the risk score isn't a model, it's a formula. Those are two different kinds of "why," and the project keeps them separate on purpose instead of blurring them together.

Dashboard

Two pages:

Overview — total alerts, how many are Normal vs Attack, severity breakdown, attack type breakdown, and the top SHAP features overall.

Threat Queue — the actual alert list, sortable by risk score, filterable by severity/attack type/minimum score. Click into an alert to see its confidence scores, risk score, and SHAP explanation for that specific prediction.

Planned, not built yet

Was originally scoping an LLM layer on top that would take the structured output (attack type, risk score, confidence) and turn it into a plain-language incident summary an analyst could skim — summary, why it matters, what to check next.

Not implemented yet, just planned. Wanted to be upfront that this isn't in the current build rather than let the README imply it exists.

Limitations

This is a prototype, not a production SIEM. A few things worth knowing going in:

The risk score is a hand-built prioritization heuristic, not a ground-truth severity label. UNSW-NB15 doesn't have one to learn from.
The rare attack classes (Worms, Shellcode, Backdoor) just don't have enough training samples to classify reliably. That's handled by capping their risk score, not by pretending the model is more confident than it is.
The dashboard runs on precomputed results, not live traffic.
Running it
pip install -r requirements.txt

streamlit run app/streamlit_app.py