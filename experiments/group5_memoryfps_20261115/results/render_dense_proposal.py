"""A compact, exact-value figure for the completed Group 5 experiment."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    summary=json.loads(Path(args.input).read_text())
    rows=[r for r in summary['by_suite'] if r['scoring']=='common_6fps']
    assert len(rows)==45
    suites=('State','Order','Count');models=('forest','robometer-4b','procvlm-2b');fps=(6,12,18,24,30)
    model_names={'forest':'FoREST','robometer-4b':'Robometer','procvlm-2b':'ProcVLM'}
    metrics=('pearson','spearman','VS')
    titles=('Pearson VOC ↑','Spearman VOC ↑','Value stability (VS) ↑')
    index={(r['suite'],r['model'],r['input_fps']):r for r in rows}
    assert len(index)==45
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(13.8,5.95),facecolor='white')
    outer=fig.add_gridspec(1,4,width_ratios=(3.05,6.4,6.4,6.4),left=.018,right=.985,bottom=.258,top=.775,wspace=.12)
    label=fig.add_subplot(outer[0]);label.set_xlim(0,1);label.set_ylim(8.5,-.5);label.axis('off')
    label.text(.02,1.055,'Suite',transform=label.transAxes,fontsize=11.5,color='#536173')
    label.text(.43,1.055,'Model',transform=label.transAxes,fontsize=11.5,color='#536173')
    for si,suite in enumerate(suites):
        y=si*3+1
        label.text(.02,y-.16,suite,fontsize=13,fontweight='bold',va='center')
        label.text(.02,y+.48,f"n={index[(suite,models[0],6)]['episodes']}",fontsize=10.5,color='#657184',va='center')
        for mi,model in enumerate(models):label.text(.43,si*3+mi,model_names[model],fontsize=12.1,va='center')
    score_cmap=plt.get_cmap('Blues');delta_cmap=plt.get_cmap('RdBu')
    score_norm=Normalize(0,1);delta_norm=Normalize(-.35,.35)
    cells=[]
    def text_color(cmap,norm,value):
        rgb=cmap(norm(value))[:3]
        return 'white' if sum(w*c for w,c in zip((.2126,.7152,.0722),rgb))<.53 else '#172D40'
    for col,(metric,title) in enumerate(zip(metrics,titles)):
        inner=outer[col+1].subgridspec(1,2,width_ratios=(5,1.35),wspace=.08)
        ax=fig.add_subplot(inner[0]);dx=fig.add_subplot(inner[1])
        values=np.array([[index[(s,m,f)][metric] for f in fps] for s in suites for m in models])
        delta=values[:,-1]-values[:,0]
        assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
        im=ax.imshow(values,cmap=score_cmap,norm=score_norm,aspect='auto')
        dm=dx.imshow(delta[:,None],cmap=delta_cmap,norm=delta_norm,aspect='auto')
        ax.set_xticks(range(5),[str(f) for f in fps]);dx.set_xticks([0],['Δ30−6'])
        for a in (ax,dx):
            a.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=8,labelsize=11.7)
            a.set_yticks([])
            for spine in a.spines.values():spine.set_visible(False)
            a.set_yticks(np.arange(-.5,9,1),minor=True)
            a.tick_params(which='minor',length=0)
            a.grid(which='minor',axis='y',color='white',linewidth=.8)
            for y in (2.5,5.5):a.axhline(y,color='white',linewidth=3.8)
        ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',axis='x',color='white',linewidth=.8)
        for i in range(9):
            for j in range(5):
                value=float(values[i,j]);display='<.001' if 0<value<.001 else f'{value:.3f}'
                ax.text(j,i,display,ha='center',va='center',fontsize=11.7,color=text_color(score_cmap,score_norm,value))
                cells.append(dict(suite=suites[i//3],model=models[i%3],metric=metric,fps=fps[j],value=value,display=display))
            value=float(delta[i]);display='≈0.000' if abs(value)<.0005 else f'{value:+.3f}'.replace('-','−')
            dx.text(0,i,display,ha='center',va='center',fontsize=11.1,fontweight='bold',color=text_color(delta_cmap,delta_norm,value))
        box=ax.get_position();right=dx.get_position()
        fig.text((box.x0+right.x1)/2,.858,title,ha='center',fontsize=14.5,fontweight='semibold')
    fig.suptitle('Frame-rate robustness of progress prediction',fontsize=18,y=.987)
    fig.text(.5,.916,'Suite-specific 1-epoch models · native memory · columns show input FPS',ha='center',fontsize=11.7,color='#566275')
    cax=fig.add_axes((.215,.157,.26,.024));cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=(0,.25,.5,.75,1))
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=9.8,length=2)
    fig.text(.345,.198,'Absolute score ↑  (darker blue = higher)',ha='center',fontsize=10.8)
    dax=fig.add_axes((.66,.157,.26,.024));db=fig.colorbar(dm,cax=dax,orientation='horizontal',ticks=(-.3,-.15,0,.15,.3))
    db.outline.set_visible(False);db.ax.tick_params(labelsize=9.8,length=2)
    fig.text(.79,.198,'Δ30−6: red = decrease; blue = increase',ha='center',fontsize=10.8)
    fig.text(.5,.074,'All rates scored at identical 6 FPS native-frame timestamps; trajectory means within each suite.',ha='center',fontsize=10.4,color='#536173')
    fig.text(.5,.041,'135 scores + 27 changes. Values rounded to 3 decimals; Δ is an absolute score difference, not a percentage.',ha='center',fontsize=10.4,color='#536173')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'dense_results_proposal.png',dpi=200,facecolor='white')
    fig.savefig(out/'dense_results_proposal.pdf',facecolor='white')
    (out/'dense_results_proposal_values.json').write_text(json.dumps(dict(source_inputs_sha256=summary['inputs_sha256'],
        scoring='common_6fps',scores=135,deltas=27,cells=cells),indent=2)+'\n')
    print(json.dumps(dict(status='passed',scores=len(cells),png=str(out/'dense_results_proposal.png'))))


if __name__=='__main__':main()
