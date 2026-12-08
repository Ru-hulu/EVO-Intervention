"""O18 illustration: annotated stage midpoints and five unchanged model curves.

Run with the existing PRM-O18-figure-20261114 delivery directory as argument.
Writes a separate stage-midpoints edition; never modifies inference or GT files.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_stages(annotation):
    stages = annotation['stages']
    assert annotation['frame_index_base'] == 0
    assert annotation['frame_range_convention'] == '[start_frame, end_frame)'
    assert all(0 <= s['start_frame'] < s['end_frame'] <= annotation['total_frames'] for s in stages)
    assert all(a['end_frame'] <= b['start_frame'] for a, b in zip(stages, stages[1:]))
    if len(stages) > 8:
        stages = [s for s in stages if not s.get('is_idle', False)
                  and not re.search(r'\b(idle|wait|waiting|inactivity)\b|空闲|等待', s['name'], re.I)]
        if len(stages) > 8:
            stages = [stages[round(i * (len(stages)-1) / 7)] for i in range(8)]
    assert stages
    return stages


def render(root):
    root = Path(root).resolve()
    out = root / 'stage-midpoints'
    pdf = out / 'output/pdf'
    frames = out / 'source/frames'
    pdf.mkdir(parents=True, exist_ok=True)
    frames.mkdir(parents=True, exist_ok=True)
    data = root / 'source/results'
    provenance = root / 'source/trajectory-provenance.json'
    video = root / 'O18-validation-episode-000028.mp4'
    protected = [video, provenance, *sorted(data.rglob('*'))]
    protected = {str(p): sha(p) for p in protected if p.is_file()}
    prov = json.loads(provenance.read_text())
    ann = prov['annotation']
    assert ann['sample_id'] == 'evomind_O18_episode_000028'
    assert ann['annotation_status'] == 'reviewed' and ann['label_status'] == 'approved'
    assert sha(video) == prov['selected']['video_sha256']
    assert ann['source_video_sha256']['main_view'] == sha(video)
    selected = select_stages(ann)
    # Midpoint of the half-open time interval, choosing the preceding integer frame.
    indices = [(s['start_frame'] + s['end_frame']) // 2 for s in selected]
    times = [i / ann['fps'] for i in indices]
    count = len(selected)
    assert all(s['start_frame'] <= f < s['end_frame'] for s, f in zip(selected, indices))
    selector = 'select=' + '+'.join(f'eq(n\\,{i})' for i in indices)
    subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error', '-threads', '1', '-i', str(video),
                    '-vf', selector, '-fps_mode', 'vfr', '-frames:v', str(count),
                    str(frames / 'frame-%02d.png')], check=True)
    paths = [frames / f'frame-{i+1:02d}.png' for i in range(count)]
    assert all(Image.open(p).size == (1280, 720) for p in paths)
    short_names = {
        1: 'Left: take out', 2: 'Left: return', 3: 'Middle: take out',
        4: 'Middle: return', 5: 'Right: take out', 6: 'Right: return',
    }
    width = 16.8 * cm
    gap, label_height = 1.5, 22
    panel = (width - gap * (count-1)) / count
    image_height = panel * 720 / 1280
    strip_height = image_height + label_height
    strip_path = pdf / f'O18-episode-000028-stage-{count}-frames.pdf'
    c = canvas.Canvas(str(strip_path), pagesize=(width, strip_height), pageCompression=1)
    c.setTitle('O18 episode 000028: annotated stage midpoint observations')
    for i, (p, stage, seconds) in enumerate(zip(paths, selected, times)):
        x = i * (panel + gap)
        c.drawImage(ImageReader(str(p)), x, label_height, width=panel, height=image_height)
        c.setFillColorRGB(.13, .13, .13)
        c.setFont('Times-Roman', 7.0)
        c.drawCentredString(x+panel/2, 12, f'({chr(97+i)}) {short_names[stage["stage_id"]]}')
        c.setFont('Times-Roman', 6.8)
        c.drawCentredString(x+panel/2, 3, f'{seconds:.1f} s')
    c.showPage()
    c.save()

    models = ['robometer-4b', 'robobrain25-4b', 'dopamine-3b', 'procvlm-2b', 'vlac-2b']
    names = ['Robometer-4B', 'RoboBrain2.5-4B*', 'Robo-Dopamine-3B*', 'ProcVLM-2B', 'VLAC-2B']
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#6F57A5']
    styles = ['solid', (0, (4, 1.8)), 'dashdot', 'solid', (0, (1, 1))]
    manifest = json.loads((data / 'manifest.json').read_text())
    row = manifest['row']
    records = {m: json.loads((data / 'predictions' / f'{m}.json').read_text()) for m in models}
    for m, record in records.items():
        assert record['model'] == m and record['key'] == row['key']
        assert record['manifest_sha256'] == sha(data / 'manifest.json')
        for key in ['target_pt', 'frame_indices', 'timestamps', 'progress_sha256']:
            assert record[key] == row[key]
        assert len(record['predictions']) == len(record['raw_responses']) == 289
    t, truth = np.asarray(row['timestamps']), np.asarray(row['target_pt'])
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 6.7, 'axes.labelsize': 7.2,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
        'pdf.fonttype': 42, 'axes.linewidth': .45, 'xtick.major.width': .45,
        'ytick.major.width': .45, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2})
    fig = plt.figure(figsize=(16.8/2.54, 3.4/2.54), facecolor='white')
    left = panel / 2 / width
    ax = fig.add_axes([left, .31, 1-2*left, .45])
    for m, name, color, style in zip(models, names, colors, styles):
        y = np.array([np.nan if v is None else v for v in records[m]['predictions']])
        ax.plot(t, y, label=name, color=color, linewidth=.9, linestyle=style, alpha=.96, zorder=3)
    ax.plot(t, truth, label='Visual PT (reference)', color='#202020', linewidth=1.35,
            linestyle=(0, (5, 2.2)), zorder=5)
    for i, seconds in enumerate(times):
        ax.axvline(seconds, color='#C8C8C8', linewidth=.4, linestyle=(0, (2, 3)), zorder=0)
    values = [v for r in records.values() for v in r['predictions'] if v is not None]
    assert all(math.isfinite(v) for v in values)
    lo, hi = min(0., min(values)), max(1., max(values))
    ax.set_ylim(lo-.025*(hi-lo), hi+.025*(hi-lo))
    ax.set_xlim(t[0], t[-1])  # Preserve physical time; stage panels are not a warped time axis.
    ticks = np.arange(np.ceil(lo*2)/2, np.floor(hi*2)/2+.25, .5)
    ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
    ax.set_xticks(times, [f'({chr(97+i)}) {v:.1f}' for i, v in enumerate(times)])
    ax.set_xlabel('Time (s)', labelpad=1)
    ax.set_ylabel('Progress', labelpad=4)
    ax.grid(axis='y', color='#E5E5E5', linewidth=.4)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    order = [5, 2, 0, 3, 1, 4]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper center',
        bbox_to_anchor=(.5, 1.015), ncol=3, frameon=False, handlelength=2.7,
        columnspacing=1.2, labelspacing=.3, handletextpad=.5, borderaxespad=0)
    fig.text(.5, .005, '* Uses the true final frame of this trajectory.',
             ha='center', va='bottom', fontsize=5.5, color='#444444')
    curve_path = pdf / 'O18-episode-000028-five-model-curves.pdf'
    fig.savefig(curve_path)
    plt.close(fig)

    strip = PdfReader(strip_path).pages[0]
    curve = PdfReader(curve_path).pages[0]
    assert abs(float(curve.mediabox.width)-width) < .02
    height = float(curve.mediabox.height) + strip_height + 3.4
    combined = PageObject.create_blank_page(width=width, height=height)
    combined.merge_page(curve)
    combined.merge_transformed_page(strip, Transformation().translate(0, float(curve.mediabox.height)+3.4))
    combined_path = pdf / 'O18-episode-000028-stage-midpoints-combined.pdf'
    writer = PdfWriter()
    writer.add_page(combined)
    writer.add_metadata({'/Title': 'O18: six stage midpoints and five official model predictions'})
    with combined_path.open('wb') as f:
        writer.write(f)
    for path in [strip_path, curve_path, combined_path]:
        subprocess.run(['pdftoppm', '-png', '-r', '450', '-singlefile', str(path), str(out/path.stem)], check=True)
        assert len(PdfReader(path).pages) == 1
    assert all(sha(p) == digest for p, digest in protected.items()), 'Source artifact changed'
    with (out/'stage-frame-selection.csv').open('w', newline='') as f:
        table = csv.writer(f)
        table.writerow(['panel', 'stage_id', 'stage_name', 'start_frame_inclusive', 'end_frame_exclusive', 'selected_frame_zero_based', 'time_seconds'])
        for i, (stage, frame, seconds) in enumerate(zip(selected, indices, times)):
            table.writerow([chr(97+i), stage['stage_id'], stage['name'], stage['start_frame'], stage['end_frame'], frame, seconds])
    (out/'figure.tex').write_text(r'''% Requires \usepackage{graphicx}; use figure* for a two-column-wide figure.
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{O18-episode-000028-stage-midpoints-combined.pdf}
  \caption{Qualitative results on a held-out O18 trajectory (episode 000028). Top: one main-camera observation at the midpoint of each of the six annotated action stages, ordered from left to right. Panels (a)--(f) show taking out and returning the left, middle, and right spray bottles. Bottom: progress predictions from five official models at 5 FPS and the visual PT reference. The labeled times correspond to the selected observations; the time axis remains linear. Predictions retain their native scales without clipping or smoothing. RoboBrain2.5 and Robo-Dopamine use the true final frame as a reference. This trajectory is separate from the frozen Group 1 benchmark.}
  \label{fig:o18-stage-midpoints}
\end{figure}
''')
    proof = dict(status='passed', sample_id=ann['sample_id'], annotation_sha256=prov['selected']['annotation_sha256'],
        annotation_source=str(provenance), video_sha256=sha(video), total_stages=len(ann['stages']),
        selected_stage_ids=[s['stage_id'] for s in selected], selected_frame_indices=indices,
        selected_times_seconds=times, midpoint_policy='floor((start_frame + end_frame_exclusive) / 2)',
        displayed_models=models, omitted_from_plot_only=['r2vlm-alfred-rl'], predictions_and_labels_unchanged=True,
        no_clipping=True, no_smoothing=True, no_crop=True, linear_time_axis=True,
        width_cm=16.8, combined_height_cm=height/cm, protected_file_sha256=protected,
        selected_frame_sha256={p.name: sha(p) for p in paths})
    (out/'source/verification.json').write_text(json.dumps(proof, indent=2)+'\n')
    shutil.copy2(__file__, out/'source/render_stage_figure.py')
    print(json.dumps({k:v for k,v in proof.items() if k not in ['protected_file_sha256', 'selected_frame_sha256']}, indent=2))


if __name__ == '__main__':
    render(sys.argv[1])
