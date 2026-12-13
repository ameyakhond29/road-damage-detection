const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("/Users/sawanttej/.claude/skills/synced/6118ad1d-658b-4450-9cb3-8a6b363b6fd3_8188335c-ca09-4bde-b4b5-e0976b627d4d/pptx/scripts/apply_theme.js");

const FIG = path.join(__dirname, "figures_official");
const OUT = path.join(__dirname, "DATA255_Week7_Road_Damage_Detection.pptx");

const THEME = {
  name: "Asphalt Amber",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A1A1C",
    lt1: "FFFFFF",
    dk2: "3D3D42",
    lt2: "F2F2F0",
    accent1: "E5A00D",
    accent2: "C45C26",
    accent3: "2F6B4F",
    accent4: "5A6A7A",
    accent5: "8B7355",
    accent6: "4A5568",
    hlink: "2F6B4F",
    folHlink: "5A6A7A",
  },
};

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.author = "DATA-255 Team";
  pres.title = "Road Damage Detection Using Lightweight Object Detectors";
  pres.subject = "DATA-255 Week 7 Presentation — Official RDD2022";
  pres.company = "DATA-255";
  pres.theme = {
    headFontFace: THEME.headFontFace,
    bodyFontFace: THEME.bodyFontFace,
  };

  const C = pres.SchemeColor;

  // Layouts
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text1 },
    objects: [
      {
        text: {
          text: "DATA-255  ·  Official RDD2022",
          options: {
            x: 0.5,
            y: 5.15,
            w: 8.5,
            h: 0.28,
            fontSize: 11,
            color: C.accent1,
            margin: 0,
          },
        },
      },
    ],
  });

  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    objects: [
      {
        text: {
          text: "DATA-255 · Official RDD2022 · Validation metrics unless noted",
          options: {
            x: 0.5,
            y: 5.28,
            w: 7.5,
            h: 0.22,
            fontSize: 10,
            color: C.accent4,
            margin: 0,
          },
        },
      },
    ],
    slideNumber: { x: 9.1, y: 5.28, w: 0.5, h: 0.22, fontSize: 10, color: C.accent4 },
  });

  pres.defineSlideMaster({
    title: "SECTION",
    background: { color: C.background2 },
    objects: [],
  });

  const tableOpts = {
    border: [
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
    ],
    fontFace: "Calibri",
    fontSize: 11,
    color: C.text1,
    align: "center",
    valign: "middle",
  };

  // ========== SECTIONS ==========
  pres.addSection({ title: "Opening" });
  pres.addSection({ title: "Problem and Data" });
  pres.addSection({ title: "Method and Results" });
  pres.addSection({ title: "Wrap-up" });

  // ===== SLIDE 1: Title =====
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
    s.addText("Road Damage Detection", {
      x: 0.5,
      y: 1.35,
      w: 9,
      h: 0.7,
      fontSize: 40,
      bold: true,
      color: C.background1,
      margin: 0,
      isTextBox: true,
    });
    s.addText("Using Lightweight Object Detectors", {
      x: 0.5,
      y: 2.05,
      w: 9,
      h: 0.5,
      fontSize: 26,
      color: C.accent1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      "Official RDD2022  ·  Classes D00 / D10 / D20 / D40  ·  Ultralytics YOLO on Kaggle T4",
      {
        x: 0.5,
        y: 2.75,
        w: 9,
        h: 0.35,
        fontSize: 14,
        color: "B8B8B4",
        margin: 0,
        isTextBox: true,
      }
    );
    s.addText(
      [
        { text: "Ameya", options: { bold: true } },
        { text: "  data  ·  " },
        { text: "Prathmesh", options: { bold: true } },
        { text: "  training  ·  " },
        { text: "Tejas", options: { bold: true } },
        { text: "  architectures  ·  " },
        { text: "Vrishin", options: { bold: true } },
        { text: "  eval / efficiency" },
      ],
      {
        x: 0.5,
        y: 3.5,
        w: 9,
        h: 0.35,
        fontSize: 13,
        color: C.background1,
        margin: 0,
        isTextBox: true,
      }
    );
    s.addText("Week 7 presentation  ·  December 2026", {
      x: 0.5,
      y: 4.2,
      w: 9,
      h: 0.3,
      fontSize: 12,
      color: "8A8A86",
      margin: 0,
      isTextBox: true,
    });
    s.addNotes(
      "Introduce team roles. State that all selection metrics are validation-only and the held-out test stays frozen until Week 6 protocol is executed."
    );
  }

  // ===== SLIDE 2: Motivation =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Data" });
    s.addText("Why automated road damage detection?", {
      x: 0.5,
      y: 0.35,
      w: 9,
      h: 0.5,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const cards = [
      {
        title: "Costly inspection",
        body: "Manual surveys do not scale across multi-country roadway networks.",
      },
      {
        title: "Small, hard targets",
        body: "Thin cracks and potholes (esp. D40) are easy to miss at modest resolution.",
      },
      {
        title: "Modest GPUs",
        body: "Need detectors that train and run on T4-class hardware, not only A100s.",
      },
    ];
    cards.forEach((c, i) => {
      const x = 0.5 + i * 3.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x,
        y: 1.15,
        w: 2.9,
        h: 2.4,
        fill: { color: C.background2 },
        rectRadius: 0.08,
        objectName: `motCard${i}`,
      });
      s.addText(String(i + 1).padStart(2, "0"), {
        x: x + 0.2,
        y: 1.35,
        w: 2.5,
        h: 0.4,
        fontSize: 22,
        bold: true,
        color: C.accent1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(c.title, {
        x: x + 0.2,
        y: 1.85,
        w: 2.5,
        h: 0.4,
        fontSize: 16,
        bold: true,
        color: C.text1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(c.body, {
        x: x + 0.2,
        y: 2.35,
        w: 2.5,
        h: 0.95,
        fontSize: 13,
        color: C.text2,
        margin: 0,
        isTextBox: true,
      });
    });

    s.addText(
      "Scope: research / coursework prototype — not a production deployment claim.",
      {
        x: 0.5,
        y: 3.85,
        w: 9,
        h: 0.35,
        fontSize: 13,
        italic: true,
        color: C.accent4,
        margin: 0,
        isTextBox: true,
      }
    );
    s.addNotes(
      "Frame safety and maintenance context. Emphasize small-object difficulty and T4 constraint. No production-readiness claim."
    );
  }

  // ===== SLIDE 3: Research question =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Data" });
    s.addText("Research question", {
      x: 0.5,
      y: 0.35,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5,
      y: 0.95,
      w: 9,
      h: 1.15,
      fill: { color: C.background2 },
      rectRadius: 0.08,
      objectName: "rqBox",
    });
    s.addText(
      "From YOLO11n, which single change best improves validation accuracy per added cost: P2 head, lightweight neck attention (C2PSA@P3), or 800 px input?",
      {
        x: 0.75,
        y: 1.15,
        w: 8.5,
        h: 0.8,
        fontSize: 16,
        color: C.text1,
        margin: 0,
        isTextBox: true,
      }
    );

    const hyps = [
      { tag: "H1", t: "P2 head", d: "Finer features help small cracks / D40" },
      { tag: "H2", t: "Attention", d: "C2PSA@P3 focuses on damage cues" },
      { tag: "H3", t: "imgsz 800", d: "Higher input resolves thin defects" },
      { tag: "H4", t: "Combined", d: "Upper bound — cancelled (no run)" },
    ];
    hyps.forEach((h, i) => {
      const x = 0.5 + (i % 4) * 2.3;
      const y = 2.4;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x,
        y,
        w: 2.15,
        h: 1.7,
        fill: { color: i === 2 ? "EAF4EE" : C.background2 },
        rectRadius: 0.08,
        objectName: `hyp${i}`,
      });
      s.addText(h.tag, {
        x: x + 0.15,
        y: y + 0.2,
        w: 1.85,
        h: 0.3,
        fontSize: 12,
        bold: true,
        color: C.accent1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(h.t, {
        x: x + 0.15,
        y: y + 0.55,
        w: 1.85,
        h: 0.35,
        fontSize: 15,
        bold: true,
        color: C.text1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(h.d, {
        x: x + 0.15,
        y: y + 1.0,
        w: 1.85,
        h: 0.5,
        fontSize: 12,
        color: C.text2,
        margin: 0,
        isTextBox: true,
      });
    });
    s.addNotes(
      "Fair matched settings across ablations. Selection is validation-only. Combined upper-bound run was cancelled on Kaggle with no artifacts."
    );
  }

  // ===== SLIDE 4: Dataset =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Data" });
    s.addText("Official RDD2022 dataset", {
      x: 0.5,
      y: 0.3,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const stats = [
      { n: "35,984", l: "modeling images" },
      { n: "51,938", l: "damage boxes" },
      { n: "6", l: "countries" },
      { n: "39%", l: "negatives kept" },
    ];
    stats.forEach((st, i) => {
      const x = 0.5 + i * 2.35;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x,
        y: 0.9,
        w: 2.2,
        h: 1.15,
        fill: { color: C.background2 },
        rectRadius: 0.08,
        objectName: `dsStat${i}`,
      });
      s.addText(st.n, {
        x,
        y: 1.05,
        w: 2.2,
        h: 0.5,
        fontSize: 26,
        bold: true,
        color: C.accent1,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      s.addText(st.l, {
        x,
        y: 1.55,
        w: 2.2,
        h: 0.35,
        fontSize: 12,
        color: C.text2,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
    });

    s.addText("Class box share (imbalanced)", {
      x: 0.5,
      y: 2.25,
      w: 4.5,
      h: 0.35,
      fontSize: 14,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    s.addChart(pres.charts.BAR, [
      {
        name: "Share %",
        labels: ["D00 longitudinal", "D10 transverse", "D20 alligator", "D40 pothole"],
        values: [47.3, 20.3, 19.9, 12.4],
      },
    ], {
      x: 0.4,
      y: 2.55,
      w: 5.2,
      h: 2.4,
      barGrouping: "clustered",
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelColor: C.text2,
      dataLabelFontSize: 11,
      dataLabelFontFace: "+mn-lt",
      chartColors: [THEME.colors.accent1],
      showLegend: false,
      catAxisLabelColor: THEME.colors.dk2,
      valAxisLabelColor: THEME.colors.dk2,
      catAxisLabelFontSize: 11,
      valAxisLabelFontSize: 10,
      valGridLine: { color: "E4E4E0", size: 0.5 },
      catGridLine: { style: "none" },
      valAxisMaxValue: 55,
      catAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontFace: "+mn-lt",
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.9,
      y: 2.55,
      w: 3.6,
      h: 2.35,
      fill: { color: C.background2 },
      rectRadius: 0.08,
      objectName: "dsNotes",
    });
    s.addText("Notes", {
      x: 6.15,
      y: 2.75,
      w: 3.2,
      h: 0.3,
      fontSize: 14,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      [
        { text: "China_Drone excluded", options: { bullet: true, breakLine: true } },
        { text: "Unsupported labels dropped (D44/D50/…)", options: { bullet: true, breakLine: true } },
        { text: "D40 is the rarest & safety-relevant class", options: { bullet: true, breakLine: true } },
        { text: "Negatives retained for realism", options: { bullet: true } },
      ],
      {
        x: 6.15,
        y: 3.15,
        w: 3.2,
        h: 1.5,
        fontSize: 13,
        color: C.text2,
        margin: 0,
        paraSpaceAfter: 6,
        isTextBox: true,
      }
    );
    s.addNotes(
      "Highlight class imbalance and that D40 (potholes) is both rare and safety-critical. China_Drone excluded; unsupported labels dropped."
    );
  }

  // ===== SLIDE 5: Split =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Data" });
    s.addText("Leakage-safe split & preprocessing", {
      x: 0.5,
      y: 0.3,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const splits = [
      { n: "25,355", l: "Train", sub: "70%" },
      { n: "5,163", l: "Val", sub: "15% · selection" },
      { n: "5,018", l: "Test", sub: "15% · frozen" },
    ];
    splits.forEach((sp, i) => {
      const x = 0.5 + i * 3.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x,
        y: 0.95,
        w: 2.9,
        h: 1.55,
        fill: { color: i === 2 ? "1A1A1C" : C.background2 },
        rectRadius: 0.08,
        objectName: `split${i}`,
      });
      s.addText(sp.n, {
        x,
        y: 1.15,
        w: 2.9,
        h: 0.55,
        fontSize: 28,
        bold: true,
        color: i === 2 ? C.accent1 : C.text1,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      s.addText(sp.l, {
        x,
        y: 1.7,
        w: 2.9,
        h: 0.3,
        fontSize: 16,
        bold: true,
        color: i === 2 ? C.background1 : C.text1,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      s.addText(sp.sub, {
        x,
        y: 2.05,
        w: 2.9,
        h: 0.25,
        fontSize: 12,
        color: i === 2 ? "B8B8B4" : C.text2,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
    });

    const bullets = [
      { t: "VOC → YOLO labels", d: "Standard Ultralytics format" },
      { t: "grouped_70_15_15_seed6845", d: "Country-aware grouped split" },
      { t: "pHash ≤ 4 purge (448)", d: "Near-duplicate removal" },
      { t: "Leakage check PASSED", d: "dataset_hash a9bad058971ade44" },
    ];
    bullets.forEach((b, i) => {
      const y = 2.75 + i * 0.5;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: 0.5,
        y,
        w: 0.12,
        h: 0.38,
        fill: { color: C.accent1 },
        rectRadius: 0.02,
        objectName: `spMark${i}`,
      });
      s.addText(b.t, {
        x: 0.8,
        y,
        w: 4.2,
        h: 0.38,
        fontSize: 14,
        bold: true,
        color: C.text1,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
      s.addText(b.d, {
        x: 5.1,
        y,
        w: 4.4,
        h: 0.38,
        fontSize: 14,
        color: C.text2,
        valign: "middle",
        margin: 0,
        isTextBox: true,
      });
    });
    s.addNotes(
      "Test untouched until Week 6 freeze. Stress leakage PASS and dataset hash for reproducibility."
    );
  }

  // ===== SLIDE 6: Pipeline =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and Results" });
    s.addText("Detection pipeline", {
      x: 0.5,
      y: 0.3,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const steps = [
      { n: "1", t: "Raw RDD", d: "VOC images\n+ labels" },
      { n: "2", t: "YOLO labels", d: "Convert &\nsplit" },
      { n: "3", t: "Train", d: "Ultralytics\nAMP on T4" },
      { n: "4", t: "Val select", d: "best mAP@0.5\ncheckpoint" },
      { n: "5", t: "Frozen test", d: "one-shot\n(Week 6)" },
    ];
    steps.forEach((st, i) => {
      const x = 0.4 + i * 1.9;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x,
        y: 1.0,
        w: 1.7,
        h: 1.85,
        fill: { color: i === 4 ? "1A1A1C" : C.background2 },
        rectRadius: 0.08,
        objectName: `pipe${i}`,
      });
      s.addText(st.n, {
        x,
        y: 1.15,
        w: 1.7,
        h: 0.35,
        fontSize: 18,
        bold: true,
        color: C.accent1,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      s.addText(st.t, {
        x: x + 0.08,
        y: 1.55,
        w: 1.54,
        h: 0.4,
        fontSize: 14,
        bold: true,
        color: i === 4 ? C.background1 : C.text1,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      s.addText(st.d, {
        x: x + 0.08,
        y: 2.05,
        w: 1.54,
        h: 0.6,
        fontSize: 11,
        color: i === 4 ? "B8B8B4" : C.text2,
        align: "center",
        margin: 0,
        isTextBox: true,
      });
      if (i < 4) {
        s.addText("→", {
          x: x + 1.55,
          y: 1.7,
          w: 0.4,
          h: 0.4,
          fontSize: 20,
          color: C.accent1,
          align: "center",
          margin: 0,
          isTextBox: true,
        });
      }
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5,
      y: 3.15,
      w: 9,
      h: 1.7,
      fill: { color: C.background2 },
      rectRadius: 0.08,
      objectName: "recipeBox",
    });
    s.addText("Matched training recipe (fair comparison)", {
      x: 0.75,
      y: 3.35,
      w: 8.5,
      h: 0.35,
      fontSize: 15,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      [
        { text: "50 epochs  ·  batch 32 (ablations @16 when needed)  ·  patience 20  ·  seed 0", options: { breakLine: true } },
        { text: "imgsz 640 (control / P2 / attention) or 800 (selected / combined)", options: { breakLine: true } },
        { text: "Checkpoint = best validation mAP@0.5  ·  AMP on Kaggle T4", options: { breakLine: true } },
        { text: "Protocol note: shortened vs original 100 ep / batch 16 / patience 30", options: {} },
      ],
      {
        x: 0.75,
        y: 3.8,
        w: 8.5,
        h: 0.9,
        fontSize: 13,
        color: C.text2,
        margin: 0,
        paraSpaceAfter: 4,
        isTextBox: true,
      }
    );
    s.addNotes(
      "Emphasize matched settings for fair ablation. Deviations from original protocol are logged and intentional for compute budget."
    );
  }

  // ===== SLIDE 7: Baselines =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and Results" });
    s.addText("Baselines — validation only", {
      x: 0.5,
      y: 0.25,
      w: 6,
      h: 0.4,
      fontSize: 26,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addText("Matched T4 runs · 50 ep · 640 · batch 32 · seed 0", {
      x: 0.5,
      y: 0.7,
      w: 9,
      h: 0.3,
      fontSize: 13,
      color: C.text2,
      margin: 0,
      isTextBox: true,
    });

    const header = [
      { text: "Model", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP@0.5", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP@0.5:0.95", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "P", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "R", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "Params", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "T4 lat", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
    ];
    const rows = [
      ["YOLOv8n (W3)", "0.516", "0.265", "0.592", "0.492", "~3.0M", "—"],
      [
        { text: "YOLO11n (W4)", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.524", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.268", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.601", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.493", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "2.62M", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "9.31 ms", options: { bold: true, fill: { color: "EAF4EE" } } },
      ],
    ];
    s.addTable([header, ...rows], {
      x: 0.5,
      y: 1.15,
      w: 9,
      colW: [2.2, 1.2, 1.5, 0.9, 0.9, 1.1, 1.2],
      rowH: 0.42,
      ...tableOpts,
    });

    s.addImage({
      path: path.join(FIG, "week4_yolo11n/pr_curve.png"),
      x: 0.5,
      y: 2.2,
      w: 4.4,
      h: 2.85,
      objectName: "w4pr",
    });
    s.addImage({
      path: path.join(FIG, "week4_yolo11n/confusion_matrix_normalized.png"),
      x: 5.15,
      y: 2.2,
      w: 4.35,
      h: 2.85,
      objectName: "w4cm",
    });
    s.addNotes(
      "YOLO11n is the stronger baseline with ~13% fewer params. Values are optimistic because the same val split is used for selection."
    );
  }

  // ===== SLIDE 8: Ablations =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and Results" });
    s.addText("Week 5 ablations — validation only", {
      x: 0.5,
      y: 0.22,
      w: 9,
      h: 0.4,
      fontSize: 26,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const header = [
      { text: "Experiment", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP@0.5", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "Params", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "GFLOPs", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "T4 ms", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "D40 AP50", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "Verdict", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
    ];
    const hi = { fill: { color: "EAF4EE" }, bold: true, color: "2F6B4F" };
    const lo = { fill: { color: "F8EDE8" }, color: "C45C26" };
    const rows = [
      ["YOLO11n @640", "0.524", "2.62M", "~6.6", "9.31", "—", "control"],
      [
        { text: "P2 @640", options: lo },
        { text: "0.503", options: lo },
        { text: "2.67M", options: lo },
        { text: "10.46", options: lo },
        { text: "14.18", options: lo },
        { text: "0.395", options: lo },
        { text: "worse", options: lo },
      ],
      [
        { text: "Attention @640", options: lo },
        { text: "0.501", options: lo },
        { text: "2.62M", options: lo },
        { text: "10.72", options: lo },
        { text: "12.03", options: lo },
        { text: "0.393", options: lo },
        { text: "worse", options: lo },
      ],
      [
        { text: "imgsz 800", options: hi },
        { text: "0.534", options: hi },
        { text: "2.62M", options: hi },
        { text: "6.67", options: hi },
        { text: "10.57", options: hi },
        { text: "0.430", options: hi },
        { text: "SELECTED", options: hi },
      ],
      ["Combined @800", "—", "—", "—", "—", "—", "cancelled"],
    ];
    s.addTable([header, ...rows], {
      x: 0.35,
      y: 0.75,
      w: 9.3,
      colW: [2.0, 1.15, 1.1, 1.1, 1.0, 1.2, 1.75],
      rowH: 0.38,
      ...tableOpts,
      fontSize: 11,
    });

    s.addChart(pres.charts.BAR, [
      {
        name: "Val mAP@0.5",
        labels: ["v8n", "11n@640", "P2", "Attn", "11n@800"],
        values: [0.516, 0.524, 0.503, 0.501, 0.534],
      },
    ], {
      x: 0.4,
      y: 3.0,
      w: 5.5,
      h: 2.0,
      barGrouping: "clustered",
      showValue: true,
      dataLabelPosition: "outEnd",
      dataLabelColor: THEME.colors.dk2,
      dataLabelFontSize: 11,
      dataLabelFontFace: "+mn-lt",
      chartColors: [THEME.colors.accent1],
      showLegend: false,
      catAxisLabelColor: THEME.colors.dk2,
      valAxisLabelColor: THEME.colors.dk2,
      catAxisLabelFontSize: 11,
      valAxisLabelFontSize: 10,
      valGridLine: { color: "E4E4E0", size: 0.5 },
      catGridLine: { style: "none" },
      valAxisMinValue: 0.48,
      valAxisMaxValue: 0.55,
      catAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontFace: "+mn-lt",
      showTitle: true,
      title: "Val mAP@0.5",
      titleFontSize: 12,
      titleColor: THEME.colors.dk1,
      titleFontFace: "+mn-lt",
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 6.1,
      y: 3.1,
      w: 3.4,
      h: 1.8,
      fill: { color: "1A1A1C" },
      rectRadius: 0.08,
      objectName: "selCallout",
    });
    s.addText("SELECTED", {
      x: 6.3,
      y: 3.3,
      w: 3.0,
      h: 0.3,
      fontSize: 12,
      bold: true,
      color: C.accent1,
      margin: 0,
      isTextBox: true,
    });
    s.addText("YOLO11n @ 800", {
      x: 6.3,
      y: 3.6,
      w: 3.0,
      h: 0.35,
      fontSize: 18,
      bold: true,
      color: C.background1,
      margin: 0,
      isTextBox: true,
    });
    s.addText("+0.010 mAP@0.5 vs control\nBest D40 AP50 (0.430)\nSame params · ~10.6 ms T4", {
      x: 6.3,
      y: 4.05,
      w: 3.0,
      h: 0.7,
      fontSize: 12,
      color: "B8B8B4",
      margin: 0,
      isTextBox: true,
    });
    s.addNotes(
      "Only completed single-factor change that beats control. P2 and attention hurt accuracy and raise compute. Combined cancelled — no invented numbers."
    );
  }

  // ===== SLIDE 9: Selected model figures =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and Results" });
    s.addText("Selected model — YOLO11n @ 800", {
      x: 0.5,
      y: 0.22,
      w: 9,
      h: 0.4,
      fontSize: 26,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/pr_curve.png"),
      x: 0.35,
      y: 0.65,
      w: 3.1,
      h: 2.0,
      objectName: "selPR",
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/confusion_matrix_normalized.png"),
      x: 3.55,
      y: 0.65,
      w: 3.1,
      h: 2.0,
      objectName: "selCM",
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/training_curves.png"),
      x: 6.75,
      y: 0.65,
      w: 2.9,
      h: 2.0,
      objectName: "selCurves",
    });
    s.addText("PR curve", {
      x: 0.35,
      y: 2.68,
      w: 3.1,
      h: 0.22,
      fontSize: 11,
      color: C.text2,
      align: "center",
      margin: 0,
      isTextBox: true,
    });
    s.addText("Normalized confusion", {
      x: 3.55,
      y: 2.68,
      w: 3.1,
      h: 0.22,
      fontSize: 11,
      color: C.text2,
      align: "center",
      margin: 0,
      isTextBox: true,
    });
    s.addText("Training curves", {
      x: 6.75,
      y: 2.68,
      w: 2.9,
      h: 0.22,
      fontSize: 11,
      color: C.text2,
      align: "center",
      margin: 0,
      isTextBox: true,
    });

    s.addImage({
      path: path.join(FIG, "week5_800_selected/val_gt_example.jpg"),
      x: 0.5,
      y: 3.0,
      w: 4.4,
      h: 1.85,
      objectName: "selGT",
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/val_pred_example.jpg"),
      x: 5.1,
      y: 3.0,
      w: 4.4,
      h: 1.85,
      objectName: "selPred",
    });
    s.addText("Val GT example", {
      x: 0.5,
      y: 4.9,
      w: 4.4,
      h: 0.2,
      fontSize: 10,
      color: C.text2,
      align: "center",
      margin: 0,
      isTextBox: true,
    });
    s.addText("Val prediction example", {
      x: 5.1,
      y: 4.9,
      w: 4.4,
      h: 0.2,
      fontSize: 10,
      color: C.text2,
      align: "center",
      margin: 0,
      isTextBox: true,
    });
    s.addNotes(
      "Walk through PR, confusion, and qualitative GT vs pred. Remind audience these are validation examples."
    );
  }

  // ===== SLIDE 10: Week 6 + errors =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method and Results" });
    s.addText("Test eval status & error analysis", {
      x: 0.5,
      y: 0.28,
      w: 9,
      h: 0.4,
      fontSize: 26,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5,
      y: 0.85,
      w: 4.4,
      h: 2.0,
      fill: { color: "1A1A1C" },
      rectRadius: 0.08,
      objectName: "w6box",
    });
    s.addText("Week 6 official test", {
      x: 0.75,
      y: 1.05,
      w: 3.9,
      h: 0.35,
      fontSize: 16,
      bold: true,
      color: C.accent1,
      margin: 0,
      isTextBox: true,
    });
    s.addText("NOT EXECUTED YET", {
      x: 0.75,
      y: 1.45,
      w: 3.9,
      h: 0.4,
      fontSize: 22,
      bold: true,
      color: C.background1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      "Protocol ready: lock conf on val → one-shot test (5,018). Script: run_final_evaluation_official.py. Never retune after test.",
      {
        x: 0.75,
        y: 1.95,
        w: 3.9,
        h: 0.7,
        fontSize: 12,
        color: "B8B8B4",
        margin: 0,
        isTextBox: true,
      }
    );

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.15,
      y: 0.85,
      w: 4.35,
      h: 2.0,
      fill: { color: C.background2 },
      rectRadius: 0.08,
      objectName: "effBox",
    });
    s.addText("Efficiency (val runs)", {
      x: 5.4,
      y: 1.05,
      w: 3.9,
      h: 0.35,
      fontSize: 16,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      [
        { text: "YOLO11n @640: 9.31 ms · ~6.6 GFLOPs", options: { bullet: true, breakLine: true } },
        { text: "YOLO11n @800: 10.57 ms · 6.67 GFLOPs", options: { bullet: true, breakLine: true } },
        { text: "P2: 14.18 ms · 10.46 GFLOPs", options: { bullet: true, breakLine: true } },
        { text: "Attention: 12.03 ms · 10.72 GFLOPs", options: { bullet: true } },
      ],
      {
        x: 5.4,
        y: 1.5,
        w: 3.9,
        h: 1.15,
        fontSize: 13,
        color: C.text2,
        margin: 0,
        paraSpaceAfter: 4,
        isTextBox: true,
      }
    );

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5,
      y: 3.1,
      w: 9,
      h: 1.75,
      fill: { color: C.background2 },
      rectRadius: 0.08,
      objectName: "errBox",
    });
    s.addText("What we already see on validation", {
      x: 0.75,
      y: 3.3,
      w: 8.5,
      h: 0.3,
      fontSize: 15,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });
    s.addText(
      [
        { text: "D40 remains the weak / safety-relevant class (YOLOv8n val recall 0.364; selected D40 AP50 = 0.430).", options: { bullet: true, breakLine: true } },
        { text: "Architecture tricks (P2, attention) increased cost without lifting mAP — resolution helped more.", options: { bullet: true, breakLine: true } },
        { text: "Country / FP-FN deep dive planned with frozen test outputs (Week 6).", options: { bullet: true } },
      ],
      {
        x: 0.75,
        y: 3.7,
        w: 8.5,
        h: 1.0,
        fontSize: 13,
        color: C.text2,
        margin: 0,
        paraSpaceAfter: 5,
        isTextBox: true,
      }
    );
    s.addNotes(
      "Be explicit: no official test metric yet. D40 is the weak class. Script is ready for one-shot eval when GPU is available."
    );
  }

  // ===== SLIDE 11: Limitations =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Wrap-up" });
    s.addText("Limitations & future work", {
      x: 0.5,
      y: 0.3,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.text1,
      margin: 0,
      isTextBox: true,
    });

    const left = [
      { t: "Shortened training", d: "50 epochs vs protocol 100" },
      { t: "Single seed so far", d: "seed 0 only; seeds 1/2 optional" },
      { t: "No official test metric", d: "Week 6 pending GPU time" },
      { t: "Not country held-out", d: "Grouped split, not OOD-by-country" },
    ];
    const right = [
      { t: "Run frozen test", d: "Lock conf on val → one-shot test" },
      { t: "Multi-seed confirm", d: "Reproduce 800 win on seeds 1–2" },
      { t: "Error taxonomy", d: "FP/FN + country breakdown" },
      { t: "Optional re-run combined", d: "If compute returns" },
    ];

    s.addText("Limitations", {
      x: 0.5,
      y: 0.95,
      w: 4.4,
      h: 0.35,
      fontSize: 16,
      bold: true,
      color: C.accent2,
      margin: 0,
      isTextBox: true,
    });
    s.addText("Next steps", {
      x: 5.2,
      y: 0.95,
      w: 4.4,
      h: 0.35,
      fontSize: 16,
      bold: true,
      color: C.accent3,
      margin: 0,
      isTextBox: true,
    });

    left.forEach((item, i) => {
      const y = 1.45 + i * 0.85;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: 0.5,
        y,
        w: 4.4,
        h: 0.75,
        fill: { color: C.background2 },
        rectRadius: 0.08,
        objectName: `lim${i}`,
      });
      s.addText(item.t, {
        x: 0.7,
        y: y + 0.1,
        w: 4.0,
        h: 0.28,
        fontSize: 14,
        bold: true,
        color: C.text1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(item.d, {
        x: 0.7,
        y: y + 0.38,
        w: 4.0,
        h: 0.25,
        fontSize: 12,
        color: C.text2,
        margin: 0,
        isTextBox: true,
      });
    });
    right.forEach((item, i) => {
      const y = 1.45 + i * 0.85;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: 5.2,
        y,
        w: 4.3,
        h: 0.75,
        fill: { color: C.background2 },
        rectRadius: 0.08,
        objectName: `fut${i}`,
      });
      s.addText(item.t, {
        x: 5.4,
        y: y + 0.1,
        w: 3.9,
        h: 0.28,
        fontSize: 14,
        bold: true,
        color: C.text1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(item.d, {
        x: 5.4,
        y: y + 0.38,
        w: 3.9,
        h: 0.25,
        fontSize: 12,
        color: C.text2,
        margin: 0,
        isTextBox: true,
      });
    });
    s.addNotes(
      "No unsupported SOTA claims. Keep validation vs test language crisp. Combined re-run is optional, not required for the research question."
    );
  }

  // ===== SLIDE 12: Conclusion =====
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Wrap-up" });
    s.addText("Takeaways", {
      x: 0.5,
      y: 0.45,
      w: 9,
      h: 0.45,
      fontSize: 28,
      bold: true,
      color: C.background1,
      margin: 0,
      isTextBox: true,
    });

    const takes = [
      "Selected: YOLO11n @ 800 — val mAP@0.5 = 0.534 (+0.010 vs control)",
      "P2 and attention did not help; higher resolution did",
      "Reproducible official RDD2022 pipeline + Streamlit demo",
      "Held-out test still frozen — Week 6 protocol ready",
    ];
    takes.forEach((t, i) => {
      s.addText(`${i + 1}`, {
        x: 0.5,
        y: 1.15 + i * 0.55,
        w: 0.4,
        h: 0.4,
        fontSize: 18,
        bold: true,
        color: C.accent1,
        margin: 0,
        isTextBox: true,
      });
      s.addText(t, {
        x: 1.0,
        y: 1.15 + i * 0.55,
        w: 8.4,
        h: 0.4,
        fontSize: 15,
        color: C.background1,
        margin: 0,
        isTextBox: true,
      });
    });

    s.addText(
      "Ameya · Prathmesh · Tejas · Vrishin   ·   Demo: ./run_demo.sh   ·   AI tools used for coding assist (disclosed)",
      {
        x: 0.5,
        y: 3.6,
        w: 9,
        h: 0.35,
        fontSize: 12,
        color: "8A8A86",
        margin: 0,
        isTextBox: true,
      }
    );
    s.addText("Thank you — questions?", {
      x: 0.5,
      y: 4.2,
      w: 9,
      h: 0.45,
      fontSize: 24,
      bold: true,
      color: C.accent1,
      margin: 0,
      isTextBox: true,
    });
    s.addNotes(
      "Close with contribution reminder and live demo pointer. Thank instructors. Keep AI disclosure one-liner."
    );
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("Wrote", OUT);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
