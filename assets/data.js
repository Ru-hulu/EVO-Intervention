// POMDP-Bench Project Page Data — transcribed verbatim from main.tex & supp.tex
window.POMDP_DATA = {
  meta: {
    title: "POMDP-Bench: Evaluating Progress Estimation in Partially Observable Robot Tasks",
    shortTitle: "POMDP-Bench",
    repoUrl: "https://github.com/Ru-hulu/EVO-Intervention",
    pagesUrl: "https://ru-hulu.github.io/EVO-Intervention/",
    stats: [
      { value: "53", label: "POMDP Tasks", sub: "Sim + Real-World" },
      { value: "2,209", label: "Trajectories", sub: "447 Held-out Val" },
      { value: "2.11M", label: "Timesteps", sub: "Fine-Grained Stages" },
      { value: "7 / 9", label: "PRMs & Metrics", sub: "4 Modeling Paradigms" }
    ]
  },

  suites: [
    {
      id: "count",
      name: "Count",
      tagline: "Counting repeated actions",
      color: "#b8861a",
      softBg: "#fbf5e4",
      tasks: 15,
      episodes: 732,
      summary: "Repetitive manipulation tasks where the robot performs the same action multiple times. A single observation reveals the current pose, but not how many cycles have been completed.",
      example: {
        code: "C02",
        title: "Press a button repeatedly",
        caption: "Every button press produces nearly identical visual frames; tracking progress requires counting completed cycles in memory.",
        mediaType: "video",
        video: "assets/media/c02-press-button.mp4",
        poster: "assets/media/c02-press-button-poster.jpg",
        stages: ["Approach", "Press #1", "Press #2", "Press #3", "Press #4", "Retract"]
      }
    },
    {
      id: "state",
      name: "State",
      tagline: "Inferring hidden states",
      color: "#3e6b61",
      softBg: "#edf5f2",
      tasks: 11,
      episodes: 449,
      summary: "Multi-step tasks where objects return to visually similar poses after each step, so the current observation cannot reveal which subtasks have already been completed.",
      example: {
        code: "S03",
        title: "Rearrange blocks with confirmation",
        caption: "Blocks move across identical mats with button confirmations; a single frame cannot reveal which rearrangement stages are already done.",
        mediaType: "video",
        video: "assets/media/s03-rearrange-blocks.mp4",
        poster: "assets/media/s03-rearrange-blocks-poster.jpg",
        stages: ["Pick Block", "Place on Mat", "Confirm Button", "Move Block #2", "Finish"]
      }
    },
    {
      id: "order",
      name: "Order",
      tagline: "Tracking subtask order",
      color: "#46618c",
      softBg: "#eef3fa",
      tasks: 16,
      episodes: 657,
      summary: "Multi-step tasks similar to State, with the added requirement that subtasks must be completed in a predefined sequence such as top-to-bottom, left-to-right, or an exact PIN.",
      example: {
        code: "O12",
        title: "Open and close drawers from top to bottom",
        caption: "Each drawer must be opened and fully closed in top-to-bottom order; between steps, the closed cabinet looks visually identical.",
        mediaType: "video",
        video: "assets/media/o12-order-drawers.mp4",
        poster: "assets/media/o12-order-drawers-poster.jpg",
        stages: ["Open Top", "Close Top", "Open Mid", "Close Mid", "Open Bot", "Close Bot"]
      }
    },
    {
      id: "deviation",
      name: "Deviation",
      tagline: "Detecting errors and recovery",
      color: "#994b57",
      softBg: "#faf0f2",
      tasks: 11,
      episodes: 371,
      summary: "Suboptimal trajectories with stalls, redundant actions, error recoveries, and unrecovered failures built on the first three suites—where true progress is no longer monotonic.",
      example: {
        code: "R03",
        title: "Inspect spray bottles with rollback failure",
        caption: "During bottle reinsertion, an execution error causes ground-truth progress to roll back (−14.1 pp) before the robot recovers and resumes.",
        mediaType: "video",
        video: "assets/media/r03-spray-rollback.mp4",
        poster: "assets/media/r03-spray-rollback-poster.jpg",
        stages: ["Remove 3 Bottles", "Reinsert #1", "Rollback Failure ↓", "Recover & Resume"]
      }
    }
  ],

  benchmarkComparison: [
    { name: "ContextProgress", ref: "Zhang et al., 2026", tasksEps: "5 / 25", setting: "Sim", subopt: false, stages: false },
    { name: "RoboValue", ref: "Liu et al., 2026", tasksEps: "8 / 400", setting: "Both", subopt: false, stages: false },
    { name: "Progress-Bench", ref: "Zhang et al., 2026", tasksEps: "0 / 0", setting: "Real", subopt: false, stages: true },
    { name: "RBM-EVAL-OOD", ref: "Liang et al., 2026", tasksEps: "0 / 0", setting: "Real", subopt: true, stages: false },
    { name: "LIBERO-Mem", ref: "Chung et al., 2026", tasksEps: "6 / 600", setting: "Sim", subopt: false, stages: false },
    { name: "RoboMME", ref: "Dai et al., 2026", tasksEps: "16 / 1,600", setting: "Sim", subopt: false, stages: true },
    { name: "POMDP-Bench (Ours)", ref: "This work", tasksEps: "53 / 2,209", setting: "Both", subopt: true, stages: true, highlight: true }
  ],

  leaderboards: {
    fullshot: {
      title: "Full-Shot Evaluation on Successful Trajectories (Table 2)",
      note: "Fine-tuned on POMDP-Bench successful trajectories and evaluated on validation splits. † indicates access to the trajectory's actual final frame.",
      columns: [
        { key: "model", label: "Model", align: "left", sortable: false },
        { key: "paradigm", label: "Paradigm", align: "left", sortable: false },
        { key: "s_vocp", label: "VOC-P ↑", group: "State", dir: "desc" },
        { key: "s_vocs", label: "VOC-S ↑", group: "State", dir: "desc" },
        { key: "s_vs", label: "VS ↑", group: "State", dir: "desc" },
        { key: "o_vocp", label: "VOC-P ↑", group: "Order", dir: "desc" },
        { key: "o_vocs", label: "VOC-S ↑", group: "Order", dir: "desc" },
        { key: "o_vs", label: "VS ↑", group: "Order", dir: "desc" },
        { key: "c_vocp", label: "VOC-P ↑", group: "Count", dir: "desc" },
        { key: "c_vocs", label: "VOC-S ↑", group: "Count", dir: "desc" },
        { key: "c_vs", label: "VS ↑", group: "Count", dir: "desc" }
      ],
      rows: [
        { model: "FoREST", paradigm: "Visual Memory", tag: "visual", s_vocp: 0.8987, s_vocs: 0.9276, s_vs: 0.3401, o_vocp: 0.9838, o_vocs: 0.9989, o_vs: 0.7789, c_vocp: 0.9744, c_vocs: 0.9979, c_vs: 0.7619 },
        { model: "Robometer-4B", paradigm: "Uniform History", tag: "uniform", s_vocp: 0.9409, s_vocs: 0.9251, s_vs: 0.2916, o_vocp: 0.9805, o_vocs: 0.9804, o_vs: 0.3865, c_vocp: 0.9650, c_vocs: 0.9702, c_vs: 0.3674 },
        { model: "RoboBrain 2.5-4B†", paradigm: "Anchor †", tag: "anchor", s_vocp: 0.8047, s_vocs: 0.8090, s_vs: 0.1042, o_vocp: 0.6919, o_vocs: 0.6843, o_vs: 0.0673, c_vocp: 0.6680, c_vocs: 0.6768, c_vs: 0.1000 },
        { model: "Robo-Dopamine-GRM-3B†", paradigm: "Anchor †", tag: "anchor", s_vocp: 0.7829, s_vocs: 0.7672, s_vs: 0.0615, o_vocp: 0.5829, o_vocs: 0.5679, o_vs: 0.0322, c_vocp: 0.5257, c_vocs: 0.5012, c_vs: 0.0661 },
        { model: "ProcVLM-2B", paradigm: "Recent Window", tag: "window", s_vocp: 0.1582, s_vocs: 0.2039, s_vs: 0.0154, o_vocp: 0.1519, o_vocs: 0.1707, o_vs: 0.0086, c_vocp: 0.3925, c_vocs: 0.4194, c_vs: 0.0481 }
      ]
    },
    deviation: {
      title: "Deviation Suite: Failure & Recovery Evaluation (Table 5)",
      note: "Evaluates five fine-tuned PRMs on suboptimal trajectories with stalls, redundant actions, and failure rollbacks. Lower is better for FPL, Abs. MAE, and Drift MAE. † uses the true final frame as reference.",
      columns: [
        { key: "model", label: "Model", align: "left", sortable: false },
        { key: "paradigm", label: "Paradigm", align: "left", sortable: false },
        { key: "vocp", label: "VOC-P ↑", dir: "desc" },
        { key: "vocs", label: "VOC-S ↑", dir: "desc" },
        { key: "endpoint", label: "Endpoint ↑", dir: "desc" },
        { key: "fpl", label: "FPL ↓", dir: "asc" },
        { key: "abs_mae", label: "Abs. MAE ↓", dir: "asc" },
        { key: "drift_mae", label: "Drift MAE ↓", dir: "asc" }
      ],
      rows: [
        { model: "Robometer-4B", paradigm: "Uniform History", tag: "uniform", vocp: 0.9581, vocs: 0.9526, endpoint: 0.9289, fpl: 0.1356, abs_mae: 0.0416, drift_mae: 0.0394 },
        { model: "FoREST", paradigm: "Visual Memory", tag: "visual", vocp: 0.9674, vocs: 0.9807, endpoint: 0.7869, fpl: 0.4158, abs_mae: 0.0733, drift_mae: 0.0474 },
        { model: "RoboBrain 2.5-4B†", paradigm: "Anchor †", tag: "anchor", vocp: 0.7824, vocs: 0.7721, endpoint: 0.9990, fpl: 0.2232, abs_mae: 0.1582, drift_mae: 0.1840 },
        { model: "Robo-Dopamine-GRM-3B†", paradigm: "Anchor †", tag: "anchor", vocp: 0.3358, vocs: 0.3053, endpoint: 0.9817, fpl: 0.2358, abs_mae: 0.1961, drift_mae: 0.2418 },
        { model: "ProcVLM-2B", paradigm: "Recent Window", tag: "window", vocp: 0.1295, vocs: 0.1051, endpoint: 0.2636, fpl: 0.2573, abs_mae: 0.3537, drift_mae: 0.4354 }
      ]
    },
    perturb_static: {
      title: "Temporal Perturbation 1: Static-Frame Insertion (Table 3)",
      note: "Inserts 1–3 s static pauses into validation trajectories at 5 FPS. Static MAE ↓ measures how stable predictions stay while ground-truth progress is flat.",
      columns: [
        { key: "suite", label: "Suite", align: "left", sortable: false },
        { key: "model", label: "Method", align: "left", sortable: false },
        { key: "vocp", label: "VOC-P ↑", dir: "desc", digits: 3 },
        { key: "vocs", label: "VOC-S ↑", dir: "desc", digits: 3 },
        { key: "static_mae", label: "Static MAE ↓", dir: "asc", digits: 3 }
      ],
      groupedBySuite: true,
      rows: [
        { suite: "State", model: "ProcVLM-2B", tag: "window", vocp: 0.109, vocs: 0.115, static_mae: 0.158 },
        { suite: "State", model: "Robometer-4B", tag: "uniform", vocp: 0.934, vocs: 0.918, static_mae: 0.027 },
        { suite: "State", model: "FoREST", tag: "visual", vocp: 0.883, vocs: 0.924, static_mae: 0.015 },
        { suite: "Order", model: "ProcVLM-2B", tag: "window", vocp: 0.125, vocs: 0.119, static_mae: 0.149 },
        { suite: "Order", model: "Robometer-4B", tag: "uniform", vocp: 0.952, vocs: 0.950, static_mae: 0.021 },
        { suite: "Order", model: "FoREST", tag: "visual", vocp: 0.970, vocs: 0.996, static_mae: 0.014 },
        { suite: "Count", model: "ProcVLM-2B", tag: "window", vocp: 0.274, vocs: 0.258, static_mae: 0.176 },
        { suite: "Count", model: "Robometer-4B", tag: "uniform", vocp: 0.941, vocs: 0.944, static_mae: 0.026 },
        { suite: "Count", model: "FoREST", tag: "visual", vocp: 0.970, vocs: 0.994, static_mae: 0.016 }
      ]
    },
    perturb_rewind: {
      title: "Temporal Perturbation 2: Rewind & Replay (Table 4)",
      note: "Rewinds and replays 1–3 s intervals to decouple elapsed time from true progress. VOC-S (CC) ↑ isolates local reversal tracking inside rewind windows; CCE ↓ measures consistency across forward/reverse/replay visits to the same frame.",
      columns: [
        { key: "suite", label: "Suite", align: "left", sortable: false },
        { key: "model", label: "Method", align: "left", sortable: false },
        { key: "vocp", label: "VOC-P ↑", dir: "desc", digits: 3 },
        { key: "vocs", label: "VOC-S ↑", dir: "desc", digits: 3 },
        { key: "vocs_cc", label: "VOC-S (CC) ↑", dir: "desc", digits: 3 },
        { key: "cce", label: "CCE ↓", dir: "asc", digits: 3 }
      ],
      groupedBySuite: true,
      rows: [
        { suite: "State", model: "ProcVLM-2B", tag: "window", vocp: 0.117, vocs: 0.159, vocs_cc: 0.024, cce: 0.207 },
        { suite: "State", model: "Robometer-4B", tag: "uniform", vocp: 0.858, vocs: 0.846, vocs_cc: 0.617, cce: 0.090 },
        { suite: "State", model: "FoREST", tag: "visual", vocp: 0.843, vocs: 0.905, vocs_cc: 0.613, cce: 0.075 },
        { suite: "Order", model: "ProcVLM-2B", tag: "window", vocp: 0.111, vocs: 0.120, vocs_cc: -0.017, cce: 0.176 },
        { suite: "Order", model: "Robometer-4B", tag: "uniform", vocp: 0.918, vocs: 0.914, vocs_cc: 0.611, cce: 0.081 },
        { suite: "Order", model: "FoREST", tag: "visual", vocp: 0.950, vocs: 0.988, vocs_cc: 0.694, cce: 0.063 },
        { suite: "Count", model: "ProcVLM-2B", tag: "window", vocp: 0.323, vocs: 0.313, vocs_cc: 0.036, cce: 0.156 },
        { suite: "Count", model: "Robometer-4B", tag: "uniform", vocp: 0.859, vocs: 0.848, vocs_cc: 0.550, cce: 0.106 },
        { suite: "Count", model: "FoREST", tag: "visual", vocp: 0.933, vocs: 0.962, vocs_cc: 0.680, cce: 0.083 }
      ]
    },
    zeroshot: {
      title: "Zero-Shot Evaluation on Successful Trajectories (Appendix Table 6)",
      note: "Off-the-shelf checkpoints evaluated without POMDP-Bench fine-tuning. FoREST is excluded because our adaptation has no off-the-shelf checkpoint. † indicates access to the final frame.",
      columns: [
        { key: "model", label: "Model", align: "left", sortable: false },
        { key: "paradigm", label: "Paradigm", align: "left", sortable: false },
        { key: "s_vocp", label: "VOC-P ↑", group: "State", dir: "desc" },
        { key: "s_vocs", label: "VOC-S ↑", group: "State", dir: "desc" },
        { key: "s_vs", label: "VS ↑", group: "State", dir: "desc" },
        { key: "o_vocp", label: "VOC-P ↑", group: "Order", dir: "desc" },
        { key: "o_vocs", label: "VOC-S ↑", group: "Order", dir: "desc" },
        { key: "o_vs", label: "VS ↑", group: "Order", dir: "desc" },
        { key: "c_vocp", label: "VOC-P ↑", group: "Count", dir: "desc" },
        { key: "c_vocs", label: "VOC-S ↑", group: "Count", dir: "desc" },
        { key: "c_vs", label: "VS ↑", group: "Count", dir: "desc" }
      ],
      rows: [
        { model: "RoboBrain 2.5-4B†", paradigm: "Anchor †", tag: "anchor", s_vocp: 0.6330, s_vocs: 0.5991, s_vs: 0.0792, o_vocp: 0.4443, o_vocs: 0.4121, o_vs: 0.0392, c_vocp: 0.5871, c_vocs: 0.5605, c_vs: 0.0754 },
        { model: "R²VLM", paradigm: "Text Memory", tag: "text", s_vocp: 0.3747, s_vocs: 0.3392, s_vs: 0.0535, o_vocp: 0.6118, o_vocs: 0.6247, o_vs: 0.0576, c_vocp: 0.3931, c_vocs: 0.3778, c_vs: 0.0863 },
        { model: "ProcVLM-2B", paradigm: "Recent Window", tag: "window", s_vocp: 0.2292, s_vocs: 0.2165, s_vs: 0.0326, o_vocp: 0.1596, o_vocs: 0.1513, o_vs: 0.0216, c_vocp: 0.5190, c_vocs: 0.4733, c_vs: 0.1357 },
        { model: "Robo-Dopamine-3B†", paradigm: "Anchor †", tag: "anchor", s_vocp: 0.3010, s_vocs: 0.2746, s_vs: 0.0299, o_vocp: 0.1655, o_vocs: 0.1671, o_vs: 0.0161, c_vocp: 0.3451, c_vocs: 0.3271, c_vs: 0.0413 },
        { model: "Robometer-4B", paradigm: "Uniform History", tag: "uniform", s_vocp: 0.1214, s_vocs: 0.0835, s_vs: 0.0307, o_vocp: -0.0356, o_vocs: -0.0635, o_vs: 0.0101, c_vocp: 0.1990, c_vocs: 0.1266, c_vs: 0.0520 }
      ]
    }
  },

  metricsCards: [
    {
      name: "VOC-P",
      dir: "↑",
      category: "Trend",
      catBg: "#e9f1f0",
      catColor: "#1f413f",
      desc: "Measures linear proportionality between predicted and ground-truth progress across the trajectory."
    },
    {
      name: "VOC-S",
      dir: "↑",
      category: "Trend",
      catBg: "#e9f1f0",
      catColor: "#1f413f",
      desc: "Measures monotonic rank-order alignment between predicted and ground-truth progress."
    },
    {
      name: "VS",
      dir: "↑",
      category: "Smoothness",
      catBg: "#eef3fa",
      catColor: "#354d73",
      desc: "Evaluates curve smoothness and steady updates without oscillations or flat stagnation."
    },
    {
      name: "Endpoint",
      dir: "↑",
      category: "Completion",
      catBg: "#edf5f2",
      catColor: "#2d5a50",
      desc: "Checks whether the model recognizes successful task completion over the final 2% of steps."
    },
    {
      name: "FPL",
      dir: "↓",
      category: "Failure",
      catBg: "#faf0f2",
      catColor: "#8a3a46",
      desc: "Measures how accurately the model pinpoints the onset of a failure-induced progress drop."
    },
    {
      name: "Abs. MAE",
      dir: "↓",
      category: "Plateau",
      catBg: "#faf0f2",
      catColor: "#8a3a46",
      desc: "Measures how closely predictions match true progress during stalls after redundant or erroneous actions."
    },
    {
      name: "Drift MAE",
      dir: "↓",
      category: "Plateau",
      catBg: "#faf0f2",
      catColor: "#8a3a46",
      desc: "Measures how well predictions hold steady at their starting value throughout a progress plateau."
    },
    {
      name: "Static MAE",
      dir: "↓",
      category: "Perturbation",
      catBg: "#eef3fa",
      catColor: "#354d73",
      desc: "Measures how stable predictions remain when the visual observation is held frozen during pauses."
    },
    {
      name: "CCE",
      dir: "↓",
      category: "Perturbation",
      catBg: "#eef3fa",
      catColor: "#354d73",
      desc: "Measures whether the model assigns consistent progress to the same frame across forward, reverse, and replay passes."
    }
  ],

  takeaways: [
    {
      num: "01",
      title: "Retain Long-Term Visual Memory",
      accent: "#3e6b61",
      body: "Memory-equipped PRMs (FoREST, Robometer) vastly outperform anchor-only and short-window baselines across Count, State, and Order. Direct visual memory disambiguates recurring states while avoiding the step-by-step decoding latency of recurrent textual memory (R²VLM)."
    },
    {
      num: "02",
      title: "Preserve Short-Term Visual Detail",
      accent: "#46618c",
      body: "FoREST's short-term spatiotemporal queue achieves the lowest Static MAE and CCE across all suites, yet still smooths over failure drops. Randomly dropping long-term memory during training can force reliance on recent frame-level visual cues when execution deviates."
    },
    {
      num: "03",
      title: "Supervise Task Completion Explicitly",
      accent: "#b8861a",
      body: "Without access to the true final frame, FoREST reaches high VOC yet stalls at Endpoint = 0.7869, whereas Robometer attains 0.9289 via explicit terminal completion pretraining. Direct completion supervision is crucial for reliable termination signals."
    },
    {
      num: "04",
      title: "Break the Temporal Shortcut in Training",
      accent: "#994b57",
      body: "Augment training with static-frame pauses, short rewind-replay clips, and single-frame examples when instantaneous cues suffice—paired with auxiliary historical VQA—so PRMs treat history as evidence rather than an elapsed-time clock."
    }
  ],

  tasks: [
    // Count (15 tasks, 732 eps)
    { id: "C01", suite: "count", name: "Press buttons by number", n: 50, stages: "6, 8, 9, 10, 12", prompt: "Press the red buttons according to the number cards: press the left button {L} times and the middle button {M} times, pressing the blue button to confirm after each group." },
    { id: "C02", suite: "count", name: "Press a button repeatedly", n: 50, stages: "6", prompt: "Press the blue button repeatedly." },
    { id: "C03", suite: "count", name: "Beat a drum repeatedly", n: 50, stages: "8", prompt: "Pick up the drumstick, strike the drum five times, and return the drumstick to the table." },
    { id: "C04", suite: "count", name: "Pump dish soap", n: 50, stages: "9", prompt: "Move the cleaning cloth underneath the dish soap dispenser, press the pump repeatedly, and return the cloth to the table." },
    { id: "C05", suite: "count", name: "Season meat skewers", n: 50, stages: "8", prompt: "Pick up the seasoning bottle, repeatedly sprinkle seasoning onto the meat skewers, and return the bottle to the table." },
    { id: "C06", suite: "count", name: "Press buttons by count", n: 50, stages: "4, 7–11", prompt: "Press the left and middle buttons according to the number cards on the table, then press the confirmation button on the right." },
    { id: "C07", suite: "count", name: "Pick and place a bowl 3 times", n: 50, stages: "4", prompt: "Lift the bowl and place it back on the plate 3 times." },
    { id: "C08", suite: "count", name: "Pick and place a bottle 3 times", n: 50, stages: "4", prompt: "Pick up the bottle and put it down on the plate 3 times." },
    { id: "C09", suite: "count", name: "Pick and place a bowl 5 times", n: 50, stages: "6", prompt: "Lift the bowl and place it back on the plate 5 times." },
    { id: "C10", suite: "count", name: "Pick and place a bowl 7 times", n: 50, stages: "8", prompt: "Pick up the bowl and place it on the plate 7 times." },
    { id: "C11", suite: "count", name: "Pick and place a cube repeatedly", n: 50, stages: "5, 7, 9", prompt: "Pick up the {color} cube and place it on the target, repeating this action {number} times, then press the button to stop." },
    { id: "C12", suite: "count", name: "Swing a cube repeatedly", n: 50, stages: "7, 9", prompt: "Pick up the {color} cube, move it to the top of the right-side target, then left-side target, repeating {number} times, finally press the button to stop." },
    { id: "C13", suite: "count", name: "Strike a gong repeatedly", n: 50, stages: "4", prompt: "Strike the gong." },
    { id: "C14", suite: "count", name: "Clap hands repeatedly", n: 50, stages: "4", prompt: "Clap hands." },
    { id: "C15", suite: "count", name: "Put three coins into a piggy bank", n: 32, stages: "6", prompt: "Take three coins from a pile and put them into the piggy bank." },

    // State (11 tasks, 449 eps)
    { id: "S01", suite: "state", name: "Try battery orientations", n: 50, stages: "2, 3, 4", prompt: "There are two batteries and a battery slot on the table. Combining the two batteries in different orientations causes the dashboard needle to rotate." },
    { id: "S02", suite: "state", name: "Try block arrangements", n: 50, stages: "8, 15, 22, 29, 36", prompt: "There is a button and three colored cubes arranged in a random row on the table. Each time the cubes are rearranged, the arm presses the button until successful." },
    { id: "S03", suite: "state", name: "Rearrange blocks", n: 50, stages: "5", prompt: "Move the block between the two mats onto the empty mat, press the button, then move the other block to the space between the two mats." },
    { id: "S04", suite: "state", name: "Inspect four objects and return them", n: 43, stages: "8", prompt: "Inspect four objects and return each to its original position." },
    { id: "S05", suite: "state", name: "Inspect three drawers", n: 35, stages: "6, 9, 12", prompt: "Open each of the three drawers in any order, look inside, and close it again." },
    { id: "S06", suite: "state", name: "Weigh four objects and return them", n: 35, stages: "12, 16", prompt: "Place each of four objects on the scale, read its weight, and return it to its original position." },
    { id: "S07", suite: "state", name: "Inspect three test tubes", n: 49, stages: "2, 3, 6, 9, 15", prompt: "Inspect each of the three test tubes in the rack in any order." },
    { id: "S08", suite: "state", name: "Press five buttons in any order", n: 35, stages: "4, 5", prompt: "Press each of the five buttons once in any order." },
    { id: "S09", suite: "state", name: "Pour water into three cups", n: 33, stages: "3, 5–10, 12, 14, 15, 18", prompt: "Pour water into each of three identical cups in any order." },
    { id: "S10", suite: "state", name: "Inspect five upside-down cups", n: 34, stages: "10, 12, 15", prompt: "Pick up each of five upside-down cups, inspect its bottom, and return it to its original position." },
    { id: "S11", suite: "state", name: "Shake three sealed bottles", n: 35, stages: "3, 9", prompt: "Pick up and shake each of three sealed small bottles once, then return it to its original position." },

    // Order (16 tasks, 657 eps)
    { id: "O01", suite: "order", name: "Open and close drawers in sequence", n: 50, stages: "7", prompt: "Open the three drawers from bottom to top, then close them from top to bottom." },
    { id: "O02", suite: "order", name: "Enter a number sequence", n: 50, stages: "6", prompt: "Enter the numbers on the keypad in sequence." },
    { id: "O03", suite: "order", name: "Swap blocks with confirmation", n: 50, stages: "7", prompt: "Use the empty mat at {empty position} to swap the two blocks at {occupied positions}, pressing the confirmation button in front after each block movement." },
    { id: "O05", suite: "order", name: "Brush a water bottle", n: 50, stages: "16", prompt: "Brush water bottle." },
    { id: "O06", suite: "order", name: "Disinfect shelves", n: 50, stages: "7", prompt: "Disinfect the shelves with a sanitizing gun." },
    { id: "O07", suite: "order", name: "Iron clothes", n: 50, stages: "9", prompt: "Iron clothes." },
    { id: "O08", suite: "order", name: "Enter the PIN sequence 1-3-3-7", n: 30, stages: "4", prompt: "Press the number 1 3 3 7 in the exact order." },
    { id: "O09", suite: "order", name: "Press buttons in a hidden order", n: 36, stages: "4", prompt: "Press the leftmost button first, then the rightmost, followed by the middle, and finally press the leftmost button again." },
    { id: "O10", suite: "order", name: "Tap cups in sequence", n: 35, stages: "4", prompt: "Tap the cups in the following order: right, left, middle, right, and middle." },
    { id: "O11", suite: "order", name: "Move blocks in sequence and return them", n: 34, stages: "6", prompt: "Move the red, green, and blue toy blocks to the center one at a time in color order, returning each to its original position before the next." },
    { id: "O12", suite: "order", name: "Open and close drawers from top to bottom", n: 35, stages: "6", prompt: "Starting from the top and moving downward, open each drawer and then close it completely before proceeding to the next one." },
    { id: "O13", suite: "order", name: "Flip cups from left to right", n: 32, stages: "6", prompt: "Flip the three cups one at a time from left to right, turning each over and back to its original orientation before the next." },
    { id: "O14", suite: "order", name: "Inspect cup bottoms from left to right", n: 35, stages: "4", prompt: "From left to right, pick up each cup one at a time to inspect its bottom, then return it before moving on to the next cup." },
    { id: "O15", suite: "order", name: "Inspect four objects from left to right", n: 35, stages: "8", prompt: "Inspect four objects from left to right and return each to its original position." },
    { id: "O16", suite: "order", name: "Move blocks to a green mat and back", n: 50, stages: "12", prompt: "Pick up the blocks from the blue mat and place them on the green mat, then put them back on the original mat, starting from left to right." },
    { id: "O18", suite: "order", name: "Inspect three spray bottles from left to right", n: 35, stages: "6", prompt: "Inspect three spray bottles from left to right. Take each bottle out of the rack and return it to its original position before moving on to the next." },

    // Deviation (11 tasks, 371 eps)
    { id: "R01", suite: "deviation", name: "Flip two cups from left to right with recovery", n: 35, stages: "13", prompt: "Flip the left cup over and back. While handling the right cup, knock over the left cup, restore it, then finish flipping the right cup." },
    { id: "R02", suite: "deviation", name: "Zipper pencil case inspection", n: 35, stages: "16", prompt: "Normal: inspect each pencil case once. Abnormal: inspect one of the pencil cases repeatedly (redundant plateau)." },
    { id: "R03", suite: "deviation", name: "Inspect spray bottles", n: 32, stages: "7, 9", prompt: "Remove all three spray bottles (red, green, blue) from the rack, then reinsert them one by one. Failures during reinsertion roll progress back." },
    { id: "R04", suite: "deviation", name: "Inspect and close drawers", n: 27, stages: "8", prompt: "Normal: inspect three drawers in random order. Abnormal: one drawer is repeatedly opened or accidentally left open." },
    { id: "R05", suite: "deviation", name: "Pour water into three cups with one repeated pour", n: 35, stages: "8", prompt: "Pour water into the three cups in sequence, once per cup, with one randomly selected cup receiving an additional pour." },
    { id: "R06", suite: "deviation", name: "Press buttons L-M-R with one repeated press", n: 35, stages: "4–8", prompt: "Press the left, middle and right buttons in order, with one repeated press causing a progress plateau." },
    { id: "F01", suite: "deviation", name: "Press yellow-blue-green-blue with one wrong press", n: 34, stages: "2, 3, 4", prompt: "Press the buttons in the colour order yellow, blue, green, blue (contains an unrecovered wrong press)." },
    { id: "F02", suite: "deviation", name: "Put fruits into drawer layers with one wrong layer", n: 34, stages: "3, 6, 9", prompt: "Place banana in top drawer, peach in middle, kiwi in bottom, closing each after placement (contains one wrong layer)." },
    { id: "F03", suite: "deviation", name: "Inspect spray bottles with one wrong return slot", n: 35, stages: "2, 4, 6", prompt: "Inspect the spray bottles one at a time and return each bottle to its original rack slot (contains one wrong slot)." },
    { id: "F04", suite: "deviation", name: "Drop only coins into piggy bank with one wrong object", n: 35, stages: "2–20 (even)", prompt: "Deposit three coins into the piggy bank without adding any bolts (contains an erroneous bolt deposit)." },
    { id: "F05", suite: "deviation", name: "Sort mixed bolts and coins with one wrong cup", n: 34, stages: "2–12 (even)", prompt: "Put each bolt in the left cup and each coin in the right cup, one item at a time (contains one mis-sorted item)." }
  ],

  bibtex: {
    public: `@inproceedings{pomdpbench2027,
  title     = {POMDP-Bench: Evaluating Progress Estimation in Partially Observable Robot Tasks},
  author    = {Bo Zhao and Contributors},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2027},
  url       = {https://github.com/Ru-hulu/EVO-Intervention}
}`,
    anonymous: `@inproceedings{anonymous2027pomdpbench,
  title     = {POMDP-Bench: Evaluating Progress Estimation in Partially Observable Robot Tasks},
  author    = {Anonymous Authors},
  booktitle = {Under Review},
  year      = {2027}
}`
  }
};
