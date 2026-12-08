import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--metrics',required=True)
    parser.add_argument('--episodes',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--clean',action='store_true',help='Export without the global title or footer.')
    parser.add_argument('--mae',help='Verified per-trajectory MAE supplement; adds the fourth panel.')
    args=parser.parse_args()
    report=json.loads(Path(args.metrics).read_text())
    detail=json.loads(Path(args.episodes).read_text())
    assert report['status']=='completed' and report['curves']==900 and report['predictions']==585684
    assert report['inputs_sha256']==detail['inputs_sha256']
    rows=detail['episodes'];assert len(rows)==900
    models=('forest','robometer-4b','procvlm-2b')
    names={'forest':'FoREST','robometer-4b':'Robometer','procvlm-2b':'ProcVLM'}
    colors={'forest':'#2467B2','robometer-4b':'#D55E00','procvlm-2b':'#00856A'}
    rates=(6,12,18,24,30);metrics=('pearson','spearman','VS','ER','C')
    overall=[];paired=[]
    for model in models:
        for fps in rates:
            subset=[r for r in rows if r['model']==model and r['input_fps']==fps]
            assert len(subset)==60 and len({r['key'] for r in subset})==60
            assert all(r['metrics']['full_rate']['invalid_predictions']==0 for r in subset)
            for scope in ('common_6fps','full_rate'):
                values={k:mean(r['metrics'][scope][k] for r in subset) for k in metrics}
                compare=[r for r in report['comparison'] if r['model']==model and r['input_fps']==fps and r['scoring']==scope]
                for k in metrics:
                    assert sum(r[k+'_defined_episodes'] for r in compare)==60
                    weighted=math.fsum(r[k]*r[k+'_defined_episodes'] for r in compare)/60
                    assert abs(values[k]-weighted)<1e-12
                overall.append(dict(model=model,input_fps=fps,scoring=scope,episodes=60,**values))
        low={r['key']:r['metrics']['common_6fps'] for r in rows if r['model']==model and r['input_fps']==6}
        high={r['key']:r['metrics']['common_6fps'] for r in rows if r['model']==model and r['input_fps']==30}
        for metric in metrics:
            delta=[high[k][metric]-low[k][metric] for k in low]
            paired.append(dict(model=model,metric=metric,mean_delta_30_minus_6=mean(delta),
                decreased_episodes=sum(x<0 for x in delta),increased_episodes=sum(x>0 for x in delta),
                unchanged_episodes=sum(x==0 for x in delta)))
    mae=None
    by_suite=[dict(r) for r in report['comparison']]
    if args.mae:
        mae=json.loads(Path(args.mae).read_text())
        assert mae['status']=='completed' and mae['inputs_sha256']==report['inputs_sha256']
        assert mae['source_metrics_sha256']==hashlib.sha256(Path(args.metrics).read_bytes()).hexdigest()
        assert mae['curves']==900 and mae['predictions']==585684 and mae['invalid_predictions']==0
        assert mae['same_common_frames_and_targets_across_fps']
        lookup={(r['model'],r['input_fps'],r['scoring']):r for r in mae['overall']}
        assert len(lookup)==30
        for r in overall:
            value=lookup[(r['model'],r['input_fps'],r['scoring'])]
            assert value['episodes']==value['MAE_defined_episodes']==60
            r['MAE']=value['MAE']
        lookup={(r['model'],r['suite'],r['input_fps'],r['scoring']):r for r in mae['by_suite']}
        for r in by_suite:
            value=lookup[(r['model'],r['suite'],r['input_fps'],r['scoring'])]
            assert r['episodes']==value['episodes']
            r.update(MAE=value['MAE'],MAE_defined_episodes=value['MAE_defined_episodes'])
        paired.extend(mae['paired_6_to_30'])
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    summary=dict(inputs_sha256=report['inputs_sha256'],finished=report['finished'],curves=900,predictions=585684,
        invalid_predictions=0,aggregation='equal weight per trajectory across all 60 trajectories (30 tasks); suites are not equally weighted',
        primary_scoring='common_6fps: identical native frame indices across all input-FPS settings',
        overall=overall,paired_6_to_30=paired,by_suite=by_suite,protocol=dict(report['protocol']),
        source_metrics_sha256=hashlib.sha256(Path(args.metrics).read_bytes()).hexdigest())
    if mae:
        summary['protocol']['metrics']=[*summary['protocol']['metrics'],'MAE']
        summary.update(MAE_units=mae['units'],MAE_definition=mae['definition'],source_mae_sha256=hashlib.sha256(Path(args.mae).read_bytes()).hexdigest())
    summary_name='overall_summary_with_mae.json' if mae else 'overall_summary.json'
    (out/summary_name).write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    panels=[('pearson','Pearson VOC','↑'),('spearman','Spearman VOC','↑'),('VS','Value stability (VS)','↑')]
    if mae:panels.append(('MAE','MAE','↓'))
    fig,axes=plt.subplots(1,len(panels),figsize=(16.27 if mae else 12.2,4.0))
    for ax,(metric,title,direction) in zip(axes,panels):
        for model in models:
            data=[next(r[metric] for r in overall if r['model']==model and r['input_fps']==fps and r['scoring']=='common_6fps') for fps in rates]
            ax.plot(rates,data,marker='o',markersize=5,linewidth=2,color=colors[model],label=names[model])
        ax.set_title(title+'  '+direction,fontsize=12,pad=12)
        ax.set_xlabel('Input FPS');ax.set_xticks(rates);ax.set_xlim(4.8,31.2)
        if metric=='MAE':
            maximum=max(r['MAE'] for r in overall if r['scoring']=='common_6fps')
            ax.set_ylim(-.02,math.ceil(maximum*10)/10+.02)
        else:ax.set_ylim((-.025,1.035) if metric!='VS' else (-.02,.66))
        ax.grid(axis='y',color='#E2E7ED',linewidth=.7)
        ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    if not args.clean:
        fig.suptitle('Group 5: Input frame rate with native memory',fontsize=15,y=.99)
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
    if not args.clean:
        direction_note='↑ higher, ↓ lower is better' if mae else 'higher is better'
        fig.text(.5,.025,'Same 6 FPS scoring timestamps · 60 trajectories / 30 tasks · trajectory macro mean · '+direction_note,ha='center',fontsize=10,color='#46536A')
    fig.subplots_adjust(left=.04125 if mae else .055,right=.9925 if mae else .99,top=.74,bottom=.18,wspace=.24)
    stem='overview_common6'+('_mae' if mae else '')+('_clean' if args.clean else '')
    options=dict(bbox_inches='tight',pad_inches=.08) if args.clean else {}
    fig.savefig(out/(stem+'.png'),dpi=180,facecolor='white',**options)
    fig.savefig(out/(stem+'.pdf'),facecolor='white',**options)
    print(json.dumps(dict(status='passed',overall_rows=len(overall),plot=str(out/(stem+'.png')))))


if __name__=='__main__':main()
