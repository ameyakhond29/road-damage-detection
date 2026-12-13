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
  pres.title = "Road Damage Detection — Official RDD2022";
  pres.subject = "DATA-255 Project Presentation (~8–10 min)";
  pres.company = "DATA-255";
  pres.theme = {
    headFontFace: THEME.headFontFace,
    bodyFontFace: THEME.bodyFontFace,
  };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text1 },
    objects: [
      {
        text: {
          text: "DATA-255  ·  Official RDD2022  ·  ~8–10 min",
          options: { x: 0.5, y: 5.2, w: 9, h: 0.25, fontSize: 11, color: C.accent1, margin: 0 },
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
          text: "Official RDD2022 · Label Validation vs Test · Research question stays central",
          options: { x: 0.5, y: 5.28, w: 8.2, h: 0.22, fontSize: 10, color: C.accent4, margin: 0 },
        },
      },
    ],
    slideNumber: { x: 9.1, y: 5.28, w: 0.5, h: 0.22, fontSize: 10, color: C.accent4 },
  });

  const tableOpts = {
    border: [
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
      { pt: 0.5, color: "D0D0CE" },
    ],
    fontFace: "Calibri",
    fontSize: 12,
    color: C.text1,
    align: "center",
    valign: "middle",
  };

  pres.addSection({ title: "Arc" });

  // ===== 1 Title + RQ =====
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Arc" });
    s.addText("Road Damage Detection", {
      x: 0.5, y: 1.0, w: 9, h: 0.6, fontSize: 36, bold: true, color: C.background1, margin: 0, isTextBox: true,
    });
    s.addText("Lightweight YOLO on official RDD2022", {
      x: 0.5, y: 1.65, w: 9, h: 0.4, fontSize: 20, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 2.35, w: 9, h: 1.35, fill: { color: "2A2A2E" }, rectRadius: 0.08, objectName: "rq",
    });
    s.addText("Research question", {
      x: 0.75, y: 2.5, w: 8.5, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(
      "From YOLO11n, which single change best improves validation accuracy per added cost: P2 head, neck attention, or 800 px input?",
      {
        x: 0.75, y: 2.85, w: 8.5, h: 0.65, fontSize: 15, color: C.background1, margin: 0, isTextBox: true,
      }
    );
    s.addText(
      [
        { text: "Ameya", options: { bold: true } },
        { text: "  data  ·  " },
        { text: "Prathmesh", options: { bold: true } },
        { text: "  baselines  ·  " },
        { text: "Tejas", options: { bold: true } },
        { text: "  ablations  ·  " },
        { text: "Vrishin", options: { bold: true } },
        { text: "  eval" },
      ],
      { x: 0.5, y: 4.0, w: 9, h: 0.35, fontSize: 14, color: C.background1, margin: 0, isTextBox: true }
    );
    s.addText("Classes D00 / D10 / D20 / D40  ·  Kaggle T4", {
      x: 0.5, y: 4.45, w: 9, h: 0.3, fontSize: 13, color: "8A8A86", margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Ameya opens (~30s). State the research question and that test stayed frozen until selection was locked. Hand to Ameya for problem/data."
    );
  }

  // ===== 2 Problem =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Problem", {
      x: 0.5, y: 0.3, w: 9, h: 0.45, fontSize: 28, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    const cards = [
      { t: "Manual inspection does not scale", d: "Multi-country road networks need automated detection." },
      { t: "Small, hard targets", d: "Thin cracks and potholes (D40) are easy to miss." },
      { t: "Modest compute", d: "Must train and run on T4-class GPUs, not only large clusters." },
    ];
    cards.forEach((c, i) => {
      const x = 0.5 + i * 3.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 1.05, w: 2.9, h: 2.5, fill: { color: C.background2 }, rectRadius: 0.08, objectName: `p${i}`,
      });
      s.addText(String(i + 1), {
        x: x + 0.2, y: 1.25, w: 2.5, h: 0.4, fontSize: 22, bold: true, color: C.accent1, margin: 0, isTextBox: true,
      });
      s.addText(c.t, {
        x: x + 0.2, y: 1.8, w: 2.5, h: 0.7, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true,
      });
      s.addText(c.d, {
        x: x + 0.2, y: 2.6, w: 2.5, h: 0.7, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
      });
    });
    s.addText("Course prototype — not a production deployment claim.", {
      x: 0.5, y: 3.9, w: 9, h: 0.35, fontSize: 13, italic: true, color: C.accent4, margin: 0, isTextBox: true,
    });
    s.addNotes("Ameya (~45s). Keep short. Hand to Ameya/Prathmesh for data & protocol.");
  }

  // ===== 3 Data + protocol =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Data and protocol", {
      x: 0.5, y: 0.25, w: 9, h: 0.4, fontSize: 28, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });

    const stats = [
      { n: "35,984", l: "images" },
      { n: "51,938", l: "boxes" },
      { n: "6", l: "countries" },
      { n: "4", l: "classes" },
    ];
    stats.forEach((st, i) => {
      const x = 0.5 + i * 2.35;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 0.8, w: 2.2, h: 1.05, fill: { color: C.background2 }, rectRadius: 0.08, objectName: `ds${i}`,
      });
      s.addText(st.n, {
        x, y: 0.9, w: 2.2, h: 0.5, fontSize: 24, bold: true, color: C.accent1, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(st.l, {
        x, y: 1.4, w: 2.2, h: 0.3, fontSize: 13, color: C.text2, align: "center", margin: 0, isTextBox: true,
      });
    });

    const splits = [
      { n: "25,355", l: "Train" },
      { n: "5,163", l: "Val · select" },
      { n: "5,018", l: "Test · frozen" },
    ];
    splits.forEach((sp, i) => {
      const x = 0.5 + i * 3.1;
      const dark = i === 2;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 2.1, w: 2.9, h: 1.25, fill: { color: dark ? "1A1A1C" : C.background2 }, rectRadius: 0.08, objectName: `sp${i}`,
      });
      s.addText(sp.n, {
        x, y: 2.25, w: 2.9, h: 0.5, fontSize: 24, bold: true, color: dark ? C.accent1 : C.text1, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(sp.l, {
        x, y: 2.8, w: 2.9, h: 0.35, fontSize: 14, color: dark ? "B8B8B4" : C.text2, align: "center", margin: 0, isTextBox: true,
      });
    });

    s.addText(
      "Leakage-safe grouped split  ·  pHash purge  ·  hash a9bad058971ade44  ·  select on val only  ·  one-shot test",
      {
        x: 0.5, y: 3.6, w: 9, h: 0.4, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
      }
    );
    s.addText("Matched recipe: 50 epochs · seed 0 · T4 AMP · batch 32 (16 if needed)", {
      x: 0.5, y: 4.1, w: 9, h: 0.35, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Ameya (~60s). Stress test isolation and validation-only selection. Hand to Prathmesh for baseline/method."
    );
  }

  // ===== 4 Baseline + method =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Baseline and proposed method", {
      x: 0.5, y: 0.25, w: 9, h: 0.4, fontSize: 26, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 0.85, w: 4.4, h: 2.0, fill: { color: C.background2 }, rectRadius: 0.08, objectName: "base",
    });
    s.addText("Baselines (matched)", {
      x: 0.75, y: 1.0, w: 3.9, h: 0.35, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    s.addText(
      [
        { text: "YOLOv8n @640 → val mAP@0.5 0.516", options: { breakLine: true } },
        { text: "YOLO11n @640 → val mAP@0.5 0.524", options: { breakLine: true } },
        { text: "YOLO11n is the control (fewer params)", options: {} },
      ],
      { x: 0.75, y: 1.45, w: 3.9, h: 1.15, fontSize: 14, color: C.text2, margin: 0, paraSpaceAfter: 6, isTextBox: true }
    );

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.15, y: 0.85, w: 4.35, h: 2.0, fill: { color: C.background2 }, rectRadius: 0.08, objectName: "prop",
    });
    s.addText("Single-factor proposals", {
      x: 5.4, y: 1.0, w: 3.9, h: 0.35, fontSize: 15, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    s.addText(
      [
        { text: "H1  P2 detection head", options: { breakLine: true } },
        { text: "H2  Lightweight neck attention", options: { breakLine: true } },
        { text: "H3  imgsz 800", options: { breakLine: true } },
        { text: "Combined  cancelled (no result)", options: {} },
      ],
      { x: 5.4, y: 1.45, w: 3.9, h: 1.2, fontSize: 14, color: C.text2, margin: 0, paraSpaceAfter: 4, isTextBox: true }
    );

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 3.1, w: 9, h: 1.55, fill: { color: "1A1A1C" }, rectRadius: 0.08, objectName: "rule",
    });
    s.addText("Selection rule", {
      x: 0.75, y: 3.3, w: 8.5, h: 0.3, fontSize: 13, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText(
      "Highest validation mAP@0.5 among completed seed-0 runs, with accuracy-per-cost considered.\nTest split was not used for selection. Confidence locked on validation only (0.05), then one-shot test.",
      {
        x: 0.75, y: 3.7, w: 8.5, h: 0.75, fontSize: 14, color: C.background1, margin: 0, isTextBox: true,
      }
    );
    s.addNotes(
      "Prathmesh (~60s) baselines; Tejas (~30s) proposals/rule. Emphasize fair matched settings and no test peeking."
    );
  }

  // ===== 5 Controlled comparison =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Controlled comparison — validation", {
      x: 0.5, y: 0.2, w: 9, h: 0.4, fontSize: 26, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });

    const header = [
      { text: "Model", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP@0.5", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "Params", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "T4 ms", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "Verdict", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
    ];
    const hi = { fill: { color: "EAF4EE" }, bold: true, color: "2F6B4F" };
    const lo = { fill: { color: "F8EDE8" }, color: "C45C26" };
    const rows = [
      ["YOLOv8n @640", "0.516", "~3.0M", "—", "baseline"],
      ["YOLO11n @640", "0.524", "2.62M", "9.31", "control"],
      [
        { text: "P2 @640", options: lo },
        { text: "0.503", options: lo },
        { text: "2.67M", options: lo },
        { text: "14.18", options: lo },
        { text: "worse", options: lo },
      ],
      [
        { text: "Attention @640", options: lo },
        { text: "0.501", options: lo },
        { text: "2.62M", options: lo },
        { text: "12.03", options: lo },
        { text: "worse", options: lo },
      ],
      [
        { text: "YOLO11n @800", options: hi },
        { text: "0.534", options: hi },
        { text: "2.62M", options: hi },
        { text: "10.57", options: hi },
        { text: "SELECTED", options: hi },
      ],
    ];
    s.addTable([header, ...rows], {
      x: 0.4, y: 0.7, w: 9.2, colW: [2.4, 1.5, 1.5, 1.5, 2.3], rowH: 0.36, ...tableOpts, fontSize: 12,
    });

    s.addChart(
      pres.charts.BAR,
      [{ name: "Val mAP@0.5", labels: ["v8n", "11n", "P2", "Attn", "800"], values: [0.516, 0.524, 0.503, 0.501, 0.534] }],
      {
        x: 0.4, y: 2.85, w: 5.6, h: 2.1,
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
      }
    );

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 6.2, y: 3.0, w: 3.3, h: 1.85, fill: { color: "1A1A1C" }, rectRadius: 0.08, objectName: "win",
    });
    s.addText("Answer so far", {
      x: 6.4, y: 3.2, w: 2.9, h: 0.3, fontSize: 12, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText("800 px wins.\nArchitecture tricks do not.", {
      x: 6.4, y: 3.55, w: 2.9, h: 0.7, fontSize: 16, bold: true, color: C.background1, margin: 0, isTextBox: true,
    });
    s.addText("+0.010 vs control · same params", {
      x: 6.4, y: 4.35, w: 2.9, h: 0.3, fontSize: 12, color: "B8B8B4", margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Tejas (~90s). Walk the table top to bottom. Do not invent combined numbers. Hand to Vrishin for final test."
    );
  }

  // ===== 6 Main results val vs test =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Main results — selected YOLO11n @ 800", {
      x: 0.5, y: 0.22, w: 9, h: 0.4, fontSize: 24, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });

    // Big numbers
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 0.75, w: 4.4, h: 1.7, fill: { color: C.background2 }, rectRadius: 0.08, objectName: "valBox",
    });
    s.addText("Validation", {
      x: 0.7, y: 0.9, w: 4.0, h: 0.3, fontSize: 14, bold: true, color: C.text2, margin: 0, isTextBox: true,
    });
    s.addText("0.534", {
      x: 0.7, y: 1.25, w: 4.0, h: 0.6, fontSize: 40, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    s.addText("mAP@0.5  ·  used for selection", {
      x: 0.7, y: 1.95, w: 4.0, h: 0.3, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.15, y: 0.75, w: 4.35, h: 1.7, fill: { color: "1A1A1C" }, rectRadius: 0.08, objectName: "testBox",
    });
    s.addText("Test (one-shot)", {
      x: 5.35, y: 0.9, w: 3.95, h: 0.3, fontSize: 14, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addText("0.530", {
      x: 5.35, y: 1.25, w: 3.95, h: 0.6, fontSize: 40, bold: true, color: C.background1, margin: 0, isTextBox: true,
    });
    s.addText("mAP@0.5  ·  never used to tune", {
      x: 5.35, y: 1.95, w: 3.95, h: 0.3, fontSize: 13, color: "B8B8B4", margin: 0, isTextBox: true,
    });

    const header = [
      { text: "Split", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP50", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "mAP50-95", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "P", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "R", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
      { text: "D40", options: { fill: { color: "1A1A1C" }, color: "FFFFFF", bold: true } },
    ];
    const rows = [
      ["Validation", "0.534", "0.273", "0.595", "0.499", "0.430"],
      [
        { text: "Test", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.530", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.269", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.585", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.503", options: { bold: true, fill: { color: "EAF4EE" } } },
        { text: "0.415", options: { bold: true, fill: { color: "EAF4EE" } } },
      ],
    ];
    s.addTable([header, ...rows], {
      x: 0.5, y: 2.7, w: 9, colW: [1.8, 1.4, 1.6, 1.3, 1.3, 1.6], rowH: 0.4, ...tableOpts,
    });

    s.addText("Conf locked on val at 0.05  ·  Δ(val→test) = −0.004  ·  T4 ~9.9 ms · 2.61M params", {
      x: 0.5, y: 3.8, w: 9, h: 0.35, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });
    s.addText("Claims stay proportional: small, consistent gap — not a large generalization failure.", {
      x: 0.5, y: 4.25, w: 9, h: 0.35, fontSize: 13, italic: true, color: C.accent4, margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Vrishin (~70s). Say validation vs test out loud. Conf 0.05 locked before test. Hand stays for qualitative + errors."
    );
  }

  // ===== 7 Qualitative successes/failures =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Qualitative — successes and failures", {
      x: 0.5, y: 0.2, w: 9, h: 0.35, fontSize: 24, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/val_gt_example.jpg"),
      x: 0.4, y: 0.65, w: 4.5, h: 2.55, objectName: "gt",
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/val_pred_example.jpg"),
      x: 5.1, y: 0.65, w: 4.5, h: 2.55, objectName: "pred",
    });
    s.addText("Ground truth", {
      x: 0.4, y: 3.25, w: 4.5, h: 0.25, fontSize: 12, color: C.text2, align: "center", margin: 0, isTextBox: true,
    });
    s.addText("Predictions (selected model)", {
      x: 5.1, y: 3.25, w: 4.5, h: 0.25, fontSize: 12, color: C.text2, align: "center", margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 3.65, w: 4.4, h: 1.15, fill: { color: "EAF4EE" }, rectRadius: 0.08, objectName: "ok",
    });
    s.addText("Works better", {
      x: 0.7, y: 3.8, w: 4.0, h: 0.28, fontSize: 14, bold: true, color: "2F6B4F", margin: 0, isTextBox: true,
    });
    s.addText("Larger / clearer cracks (esp. D20).\nHigher input helps thin longitudinal damage.", {
      x: 0.7, y: 4.15, w: 4.0, h: 0.5, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.15, y: 3.65, w: 4.35, h: 1.15, fill: { color: "F8EDE8" }, rectRadius: 0.08, objectName: "bad",
    });
    s.addText("Still fails", {
      x: 5.35, y: 3.8, w: 3.95, h: 0.28, fontSize: 14, bold: true, color: "C45C26", margin: 0, isTextBox: true,
    });
    s.addText("D40 potholes remain weakest.\nFalse positives on textured pavement.", {
      x: 5.35, y: 4.15, w: 3.95, h: 0.5, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Vrishin or Tejas (~45s). Point at a clear hit and a miss. Do not oversell detections."
    );
  }

  // ===== 8 Error analysis =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Error analysis and efficiency", {
      x: 0.5, y: 0.22, w: 9, h: 0.4, fontSize: 26, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });

    s.addImage({
      path: path.join(FIG, "week5_800_selected/confusion_matrix_normalized.png"),
      x: 0.35, y: 0.7, w: 4.5, h: 3.4, objectName: "cm",
    });
    s.addImage({
      path: path.join(FIG, "week5_800_selected/pr_curve.png"),
      x: 5.0, y: 0.7, w: 4.6, h: 2.2, objectName: "pr",
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 5.0, y: 3.05, w: 4.6, h: 1.55, fill: { color: C.background2 }, rectRadius: 0.08, objectName: "eff",
    });
    s.addText("Efficiency (T4)", {
      x: 5.2, y: 3.2, w: 4.2, h: 0.3, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    s.addText("2.61M params  ·  6.57 GFLOPs  ·  ~9.9 ms\nD40 test AP50 = 0.415 (weakest)\nCountry sample: China easier; Czech/India harder", {
      x: 5.2, y: 3.55, w: 4.2, h: 0.85, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
    });
    s.addNotes(
      "Vrishin (~60s). Confusion + PR. Note country table is a 2k sample, not full census. Hand to Tejas for limitations."
    );
  }

  // ===== 9 Limitations =====
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Arc" });
    s.addText("Limitations", {
      x: 0.5, y: 0.3, w: 9, h: 0.45, fontSize: 28, bold: true, color: C.text1, margin: 0, isTextBox: true,
    });
    const lims = [
      { t: "Shortened training budget", d: "50 epochs vs original 100-epoch protocol" },
      { t: "Single seed", d: "Seed 0 only — no multi-seed confidence intervals" },
      { t: "Not country held-out", d: "Grouped split; countries appear in all splits" },
      { t: "Sampled error/country analysis", d: "2,000 images/split — not a full census" },
      { t: "Combined model incomplete", d: "Kaggle job cancelled; no upper-bound number" },
      { t: "Optimistic selection", d: "Val used for checkpointing; test still held out" },
    ];
    lims.forEach((L, i) => {
      const col = i % 2;
      const row = Math.floor(i / 2);
      const x = 0.5 + col * 4.75;
      const y = 0.95 + row * 1.15;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y, w: 4.5, h: 1.0, fill: { color: C.background2 }, rectRadius: 0.08, objectName: `lim${i}`,
      });
      s.addText(L.t, {
        x: x + 0.2, y: y + 0.15, w: 4.1, h: 0.3, fontSize: 14, bold: true, color: C.text1, margin: 0, isTextBox: true,
      });
      s.addText(L.d, {
        x: x + 0.2, y: y + 0.5, w: 4.1, h: 0.35, fontSize: 13, color: C.text2, margin: 0, isTextBox: true,
      });
    });
    s.addNotes(
      "Tejas (~45s). Be plain and honest — rubric rewards proportional claims. Hand to all for conclusion."
    );
  }

  // ===== 10 Conclusion answers RQ =====
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Arc" });
    s.addText("Conclusion — answering the question", {
      x: 0.5, y: 0.4, w: 9, h: 0.45, fontSize: 24, bold: true, color: C.background1, margin: 0, isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 1.05, w: 9, h: 1.35, fill: { color: "2A2A2E" }, rectRadius: 0.08, objectName: "ans",
    });
    s.addText(
      "Among completed single-factor changes, raising input resolution to 800 px best improves accuracy per cost. P2 and attention did not help.",
      {
        x: 0.75, y: 1.3, w: 8.5, h: 0.9, fontSize: 16, color: C.background1, margin: 0, isTextBox: true,
      }
    );

    const bullets = [
      "Selected YOLO11n @ 800 — val 0.534 / test 0.530 mAP@0.5",
      "Protocol held: val-only selection + conf lock → one-shot test",
      "D40 remains the weak class; claims stay within evidence",
    ];
    bullets.forEach((b, i) => {
      s.addText(`${i + 1}`, {
        x: 0.5, y: 2.7 + i * 0.45, w: 0.35, h: 0.35, fontSize: 16, bold: true, color: C.accent1, margin: 0, isTextBox: true,
      });
      s.addText(b, {
        x: 1.0, y: 2.7 + i * 0.45, w: 8.5, h: 0.35, fontSize: 15, color: C.background1, margin: 0, isTextBox: true,
      });
    });

    s.addText("Ameya · Prathmesh · Tejas · Vrishin   ·   Demo: ./run_demo.sh (supports, does not replace numbers)", {
      x: 0.5, y: 4.3, w: 9, h: 0.3, fontSize: 12, color: "8A8A86", margin: 0, isTextBox: true,
    });
    s.addText("Questions?", {
      x: 0.5, y: 4.7, w: 9, h: 0.35, fontSize: 20, bold: true, color: C.accent1, margin: 0, isTextBox: true,
    });
    s.addNotes(
      "All four briefly (~60s total). Restate RQ answer. For Q&A: each answers own area but show whole-system understanding; admit limits (seed, budget, D40)."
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
