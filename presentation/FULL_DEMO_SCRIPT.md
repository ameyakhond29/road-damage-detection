# Full demo / presentation script (4 speakers)

**Deck:** `DATA255_Week7_Road_Damage_Detection.pptx` (10 slides)  
**App:** `./run_demo.sh` → Streamlit sidebar pages  
**Target:** ~10–12 minutes read-through (slides + short demo). For the graded live talk, cut the demo to ~60–90s if needed to stay near **8 minutes**.

| Role | Person | Focus |
|---|---|---|
| **Speaker 1** | Ameya | Problem, data, protocol |
| **Speaker 2** | Prathmesh | Baselines |
| **Speaker 3** | Tejas | Method, ablations, limitations |
| **Speaker 4** | Vrishin | Final results, errors, demo, close |

**How to use:** Read your lines out loud. Text in `[brackets]` is a stage direction — do not read it aloud.

**Before recording**
```bash
cd road-damage-detection
./run_demo.sh
```
- Open the PowerPoint full screen.
- Keep the Streamlit tab ready (don’t share it until the switch cue).
- Have 1–2 road images ready for upload.

---

## PART A — Slides

### [SLIDE 1 — Title + research question]

**Speaker 1:**  
Hello everyone. We are Ameya, Prathmesh, Tejas, and Vrishin from DATA-255. Our project is road damage detection using lightweight object detectors on the official RDD2022 dataset. We detect four classes: D00 longitudinal cracks, D10 transverse cracks, D20 alligator cracks, and D40 potholes.

Our research question is central to this talk: **From YOLO11n, which single change best improves validation accuracy per added cost — a P2 head, lightweight neck attention, or eight-hundred pixel input?**

We will show the data and protocol, the baselines and proposals, the controlled comparison, the final test result, errors and limits, and then a short live demo.

---

### [SLIDE 2 — Problem]

**Speaker 1:**  
Manual road inspection does not scale across multi-country networks. Thin cracks and potholes are small and easy to miss in images. We also need models that train and run on modest GPUs, like a Kaggle T4, not only large clusters. This is a coursework prototype — we are not claiming a production system.

---

### [SLIDE 3 — Data and protocol]

**Speaker 1:**  
We use official RDD2022: about thirty-six thousand modeling images, fifty-two thousand boxes, six countries, and four supported classes. China_Drone is excluded. We converted VOC to YOLO, built a leakage-safe grouped seventy / fifteen / fifteen split, purged near-duplicates, and passed the leakage check. The dataset hash is a-nine-bad-zero-five-eight… for short, **a9bad058971ade44**.

Train has twenty-five thousand three hundred fifty-five images. Validation has five thousand one hundred sixty-three and is used for selection. Test has five thousand eighteen images and stayed **frozen** until the end. Training used matched settings: fifty epochs, seed zero, AMP on T4. Batch thirty-two, or sixteen when memory required it.

I will hand off to Prathmesh for the baselines.

---

### [SLIDE 4 — Baseline and proposed method]

**Speaker 2:**  
Our matched baselines are YOLOv8n at six-forty, with validation mAP at point five one six, and YOLO11n at six-forty, with validation mAP at point five two four. YOLO11n is slightly stronger and has fewer parameters, so it is our **control**.

**Speaker 3:**  
On top of YOLO11n we tested three single-factor proposals: H1, a P2 detection head for smaller objects; H2, lightweight neck attention; and H3, raising input size to eight hundred pixels. A combined eight-hundred model was started but **cancelled on Kaggle with no artifacts**, so we do not claim a combined score.

Selection rule: highest validation mAP at point five among completed seed-zero runs, also considering accuracy per cost. The test set was **not** used for selection. Confidence was locked on validation only, then we ran a one-shot test.

---

### [SLIDE 5 — Controlled comparison]

**Speaker 3:**  
Here is the controlled validation comparison. YOLOv8n is point five one six. YOLO11n control is point five two four. P2 drops to point five zero three and costs more latency. Attention drops to point five zero one and also costs more. **YOLO11n at eight hundred reaches point five three four** — the only single-factor win — with the same parameter count and about ten point six milliseconds on T4.

So the answer on validation is: **higher resolution helps; the architecture tricks we tried do not.**

I will hand off to Vrishin for the frozen test numbers.

---

### [SLIDE 6 — Main results]

**Speaker 4:**  
Our selected model is YOLO11n at eight hundred. On **validation**, mAP at point five is **zero point five three four**. After locking confidence on validation at **zero point zero five**, we evaluated the held-out **test** set once. Test mAP at point five is **zero point five three zero**.

That is only a four-thousandths drop from validation to test. Precision and recall stay similar. D40 is still the weakest class: about point four three on validation and point four one five on test. On T4 the model is about two point six one million parameters, six point five seven GFLOPs, and roughly nine point nine milliseconds per image.

We did not retune after seeing test.

---

### [SLIDE 7 — Qualitative successes and failures]

**Speaker 4:**  
On the left is ground truth; on the right are predictions from the selected model. Larger and clearer cracks — especially alligator crack D20 — tend to look good. Raising input size helps thinner longitudinal damage.

Failures remain: **D40 potholes are still hard**, and we can get false positives on textured pavement. The demo will show live boxes, but these plots are the quantitative story.

**Speaker 3:**  
In short: successes on clearer cracks; honest failures on small potholes.

---

### [SLIDE 8 — Error analysis and efficiency]

**Speaker 4:**  
The normalized confusion matrix and PR curve for the selected model show the same pattern: D20 is strongest; D40 is weakest. Efficiency is still lightweight — under three million parameters and about ten milliseconds on a T4. A sampled country error scan suggests China MotorBike is easier in our sample, while Czech and India are harder. That country view is a **two-thousand-image sample per split**, not a full census — we state that as a limit next.

---

### [SLIDE 9 — Limitations]

**Speaker 3:**  
Limitations, plainly: we used a shortened fifty-epoch budget versus the original hundred-epoch protocol. We report a single seed. The split is not country held-out. Country and error analysis are sampled. The combined model is incomplete. Validation selection is optimistic by design, but the test set stayed isolated and was evaluated once. We do not claim state-of-the-art beyond this controlled study.

---

### [SLIDE 10 — Conclusion]  
### [Then stay on this slide OR leave it up while switching to demo — see Part B]

**Speaker 1:**  
To close the research question: among completed single-factor changes, **raising input resolution to eight hundred pixels best improves accuracy per cost. P2 and attention did not help.**

**Speaker 2:**  
We built a reproducible official RDD2022 pipeline with matched baselines.

**Speaker 3:**  
We locked YOLO11n at eight hundred on validation at point five three four.

**Speaker 4:**  
We froze confidence and measured **test mAP at point five three zero**. Next we will show a short live demo of the app. The demo **supports** these numbers — it does not replace them.

---

## PART B — Live Streamlit demo

### [SWITCH TO BROWSER — Streamlit app]  
### [Sidebar → Overview]

**Speaker 4:**  
[Click **Overview** in the left sidebar.]  
This is our Streamlit dashboard. Overview shows the project framing: official RDD2022, the four classes, and a snapshot of the pipeline status. Again, the scores that matter are validation point five three four and test point five three zero for YOLO11n at eight hundred.

---

### [Sidebar → Dataset explorer]

**Speaker 1:**  
[Click **Dataset explorer**.]  
Here we can see split sizes and class or country breakdowns. Train, validation, and test match what we showed on the slides. The important protocol point: **selection used validation only; the test split stayed frozen until the final one-shot evaluation.**

---

### [Sidebar → Results]

**Speaker 3:**  
[Click **Results**.]  
This page mirrors our controlled comparison. You can see YOLOv8n, YOLO11n, P2, attention, and the selected eight-hundred run. P2 and attention are worse. Eight hundred is selected. Combined is marked incomplete — we do not invent a score for it.

---

### [Sidebar → Inference demo]

**Speaker 4:**  
[Click **Inference demo**.]  
[Select checkpoint: YOLO11n 800 / `best.pt` if listed.]  
[Set image size to **800**.]  
[Set confidence to **0.05** if you want the locked threshold, or **0.25** if the live image is too noisy — say which you chose.]  
[Upload sample image 1 — wait for boxes.]

Here the selected model runs live. Boxes show class labels and confidences. Latency appears after the first warm-up prediction.

[Optional: upload sample image 2 if the first is weak.]

If detections are sparse, that is consistent with our error analysis — especially for small D40 damage — not a hidden better model.

---

### [Sidebar → Pipeline status]  *(optional, 15 seconds)*

**Speaker 2:**  
[Click **Pipeline status** only if time remains.]  
This page summarizes what is complete on official data: pipeline, baselines, ablations, selection, and frozen evaluation. We are done with modeling for the report; this recording is for the presentation.

---

### [BACK TO SLIDE 10 — or end on Streamlit]

**Speaker 1:**  
That is the system end to end.

**Speaker 4:**  
Thank you. We are happy to take questions.  
[If Q&A is part of the recording, pause here. Otherwise stop.]

---

## Q&A cheat sheet (do not read unless asked)

| Question | Who answers | Line |
|---|---|---|
| Why not test during selection? | 1 or 4 | To avoid leaking the held-out set; selection and conf lock on val only. |
| Why conf 0.05? | 4 | Max F1 on validation among candidates; then frozen for test. |
| Why did P2/attention fail? | 3 | On our matched budget they hurt mAP and raised compute; resolution helped more. |
| Why is D40 weak? | 4 | Rarest class, small objects; still lowest AP on val and test. |
| Did you use fixture data? | 1 | No — claimed metrics are official RDD2022 only. |
| Combined model? | 3 | Cancelled; no artifacts; we do not claim a number. |
| Can this ship in production? | Any | No — coursework prototype with stated limits. |

---

## Timing guide (full recording with demo)

| Block | Approx |
|---|---:|
| Slides 1–5 | 4:30 |
| Slides 6–10 | 3:00 |
| Demo (Overview → Dataset → Results → Inference) | 2:30–3:00 |
| **Total** | **~10–12 min** |

For a strict **~8 min** course presentation: keep slides 1–10 as written, and shrink Part B to **Inference only** (~60–90s) after slide 6 or 7.
