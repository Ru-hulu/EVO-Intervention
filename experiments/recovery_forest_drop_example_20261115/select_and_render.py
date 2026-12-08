"""Select an existing FoREST rollback example; preserve every raw prediction."""
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drawdown(values,indices):
    peak=indices[0];best=(0.,peak,peak)
    for i in indices[1:]:
        if values[peak]-values[i]>best[0]:best=(values[peak]-values[i],peak,i)
        if values[i]>values[peak]:peak=i
    return best


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args()
    setup=Path('/cache/cvpzhr/setup/recover-five-validation-20261114')
    results=Path('/cache/cvpzhr/evaluations/recover-five-validation-20261114')
    source=read(setup/'inputs.json');source_sha=sha(setup/'inputs.json');report=read(results/'report.json')
    assert report['status']=='completed' and source['training_validation_disjoint']
    info=source['model_checkpoints']['forest'];assert sha(info['proof'])==info['proof_sha256']
    ranking=[];all_records={};rows={};boundaries={};candidates=[]
    for row in source['records']:
        key=row['key'];path=results/'forest/episodes'/(key.replace('/','__')+'.json');r=read(path)
        assert r['inputs_sha256']==source_sha and r['checkpoint_sha256']==info['checkpoint_sha256']
        assert r['frame_indices']==row['frame_indices'] and r['target_pt']==row['target_pt'] and r['timestamps']==row['timestamps']
        assert r['source_video_sha256']==row['video_hashes'] and sha(row['progress_path'])==row['progress_sha256']
        audit=read(r['initialization_audit']);assert audit['strict_final_state'] and not audit['uses_future_endpoint_reference']
        pred=r['predictions'];gt=r['target_pt'];times=r['timestamps'];n=len(pred)
        assert n==len(gt)==len(times) and all(p is not None and math.isfinite(p) for p in pred)
        events=read(setup/'events'/(key.replace('/','__')+'.json'))
        assert events['key']==key and events['review_status']=='verified' and events['progress_sha256']==row['progress_sha256']
        all_records[key]=r;rows[key]=row;boundaries[key]=events
        def describe(drop):
            magnitude,a,b=drop
            return dict(drop=magnitude,drop_percentage_points=100*magnitude,peak_index=a,trough_index=b,
                peak_time=times[a],trough_time=times[b],peak_value=pred[a],trough_value=pred[b],
                gt_at_peak=gt[a],gt_at_trough=gt[b])
        negative=[i for i in range(1,n) if gt[i]<gt[i-1]-1e-10];groups=[]
        for i in negative:
            if groups and i==groups[-1][-1]+1:groups[-1].append(i)
            else:groups.append([i])
        localized=[]
        for group in groups:
            a,b=group[0]-1,group[-1]
            window=[i for i,t in enumerate(times) if times[a]-1-1e-9<=t<=times[b]+1+1e-9]
            drop=describe(drawdown(pred,window))
            item=dict(key=key,gt_start_index=a,gt_end_index=b,gt_start_time=times[a],gt_end_time=times[b],
                gt_before=gt[a],gt_after=gt[b],gt_drop_percentage_points=100*(gt[a]-gt[b]),
                search_window_seconds=[times[a]-1,times[b]+1],prediction=drop)
            localized.append(item);candidates.append(item)
        ranking.append(dict(key=key,has_gt_regression=bool(groups),result_sha256=sha(path),
            global_drawdown=describe(drawdown(pred,list(range(n)))),localized_events=localized))
    candidates.sort(key=lambda c:c['prediction']['drop'],reverse=True)
    assert len(ranking)==10 and sum(r['has_gt_regression'] for r in ranking)==4
    chosen=candidates[0];key=chosen['key'];r=all_records[key];row=rows[key];events=boundaries[key]
    assert key=='Recover/R03/inspect-spray-bottles_episode_000031'
    global_winner=max((v for v in ranking if v['has_gt_regression']),key=lambda v:v['global_drawdown']['drop'])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    on=events['failure_onset_frame']/row['fps'];peak=chosen['prediction']['peak_index'];trough=chosen['prediction']['trough_index']
    clip_start=max(0,on-2);clip_end=min(r['timestamps'][-1],r['timestamps'][trough]+3)
    payload=dict(selection_rule='Largest raw FoREST peak-to-subsequent-trough decline within each GT-decrease interval expanded by 1 second on both sides.',
        selection_scope='Latest Recover-10 validation: five tasks, two held-out trajectories each; four trajectories have regressive GT.',
        no_smoothing=True,no_rescaling=True,sampling_fps=5,inputs_sha256=source_sha,checkpoint=info['checkpoint'],
        checkpoint_sha256=info['checkpoint_sha256'],chosen=chosen,eligible_trajectories=4,gt_events=len(candidates),
        ranked_events=candidates,all_trajectories=ranking,largest_unrestricted_drop_on_gt_regressive_trajectories=global_winner,
        physical_failure_time=on,main_video=row['videos'][0],source_video_sha256=row['video_hashes'][0],
        clip_start_seconds=clip_start,clip_end_seconds=clip_end,record=r)
    (out/'selection.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    times=r['timestamps'];pred=[100*p for p in r['predictions']];gt=[100*p for p in r['target_pt']]
    fig=plt.figure(figsize=(12.5,6.6))
    grid=fig.add_gridspec(2,1,height_ratios=(1.45,1),top=.86,bottom=.045,left=.06,right=.98,hspace=.38)
    upper=grid[0].subgridspec(1,2,width_ratios=(1.35,1),wspace=.22)
    full=fig.add_subplot(upper[0]);zoom=fig.add_subplot(upper[1])
    xlo=on-1;xhi=times[trough]+1.8
    for ax in (full,zoom):
        ax.step(times,gt,where='post',color='#2467B2',linewidth=2,label='Ground truth')
        ax.step(times,pred,where='post',color='#D55E00',linewidth=2,label='FoREST prediction')
        ax.axvline(on,color='#737A86',linestyle=':',linewidth=1.5,label=f'Annotated physical fall ({on:.1f} s)')
        ax.set_xlabel('Video time (s)');ax.set_ylabel('Progress (%)');ax.grid(alpha=.2)
    full.set_xlim(0,times[-1]);full.set_ylim(-2,102)
    full.axvspan(xlo,xhi,color='#AAB7C5',alpha=.15)
    full.set_title('Full trajectory · raw 5 FPS observations',fontsize=12)
    zoom.set_xlim(xlo,xhi)
    iy=[i for i,t in enumerate(times) if xlo<=t<=xhi]
    lo=min(min(pred[i] for i in iy),min(gt[i] for i in iy))-3
    hi=max(max(pred[i] for i in iy),max(gt[i] for i in iy))+4
    zoom.set_ylim(lo,hi);zoom.set_title('Rollback detail (enlarged axes)',fontsize=12)
    zoom.scatter([times[peak],times[trough]],[pred[peak],pred[trough]],color='#D55E00',s=35,zorder=5)
    zoom.annotate(f'{pred[peak]:.2f}%',(times[peak],pred[peak]),xytext=(-6,12),textcoords='offset points',ha='right',color='#A44700',fontsize=9)
    zoom.annotate(f'{pred[trough]:.2f}%',(times[trough],pred[trough]),xytext=(8,-19),textcoords='offset points',color='#A44700',fontsize=9)
    a,b=chosen['gt_start_index'],chosen['gt_end_index']
    zoom.annotate(f"GT: −{chosen['gt_drop_percentage_points']:.2f} pp",(times[b],(gt[a]+gt[b])/2),
        xytext=(times[b]+.6,gt[a]+1.5),arrowprops=dict(arrowstyle='->',color='#2467B2'),color='#2467B2',fontsize=10)
    zoom.text(.97,.05,f"FoREST: −{chosen['prediction']['drop_percentage_points']:.2f} pp",transform=zoom.transAxes,ha='right',color='#A44700',fontsize=11,fontweight='bold')
    handles,labels=full.get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.52,.96),frameon=False)
    image_root=Path('/cache/cvpzhr/datasets/recover-five-validation-images-20261114')/row['task_id']/row['sample_id']
    receipt=read(image_root/'verification.json');assert sha(image_root/'verification.json')==row['image_receipt_sha256']
    shots=[(events['failure_onset_frame']-6,'Before fall'),(events['failure_onset_frame']+6,'Falling'),
        (r['frame_indices'][peak],'Prediction peak'),(r['frame_indices'][trough],'Prediction trough')]
    lower=grid[1].subgridspec(1,4,wspace=.06)
    for i,(frame,title) in enumerate(shots):
        path=image_root/f'{frame:08d}-0.png';assert sha(path)==receipt['png_sha256'][path.name]
        ax=fig.add_subplot(lower[i]);ax.imshow(Image.open(path));ax.axis('off');ax.set_title(f'{frame/row["fps"]:.1f} s · {title}',fontsize=10)
    fig.savefig(out/'forest_strongest_aligned_drop.png',dpi=190,bbox_inches='tight',pad_inches=.08)
    fig.savefig(out/'forest_strongest_aligned_drop.pdf',bbox_inches='tight',pad_inches=.08)
    assert sha(row['videos'][0])==row['video_hashes'][0]
    subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-ss',str(clip_start),'-i',row['videos'][0],
        '-t',str(clip_end-clip_start),'-map','0:v:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
        '-threads','2','-movflags','+faststart',str(out/'spray_bottle_000031_rollback_clip.mp4')],check=True)
    print(json.dumps(dict(status='completed',selected=chosen,physical_failure_time=on,clip=[clip_start,clip_end],
        global_winner=global_winner['key'],global_drop=global_winner['global_drawdown']),ensure_ascii=False))


if __name__=='__main__':main()
