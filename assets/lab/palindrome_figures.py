"""Render the discrete chapter's two explanatory diagrams with matplotlib."""
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import matplotlib as mpl
mpl.rcParams.update({'font.size':13,'text.color':'#18344d','axes.labelcolor':'#18344d','xtick.color':'#18344d','ytick.color':'#18344d','figure.facecolor':'#f8fbfd','axes.facecolor':'#f8fbfd','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','font.family':'DejaVu Sans'})
colors=['#086e6a','#6247aa','#ba4623','#1d548a']
fig,ax=plt.subplots(figsize=(9,4))
ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
for j,(label,seq) in enumerate([('t = 0','ABCCBA'),('t = 3','A·CCB·'),('t = 8','A···B·'),('t = 12','······')]):
    ax.text(.45,4.3-1.2*j,label,va='center',fontsize=14)
    for i,c in enumerate(seq):
        x,y=2.5+1.25*i,4.3-1.2*j
        ax.add_patch(FancyBboxPatch((x-.5,y-.445),1,.89,boxstyle='round,pad=0.012,rounding_size=0.13',facecolor='#dbe5ee' if c=='·' else colors[ord(c)-65],edgecolor='none'))
        ax.text(x,y,'[M]' if c=='·' else c,ha='center',va='center',color='#445d72' if c=='·' else 'white',fontweight='bold',fontsize=15)
fig.savefig('mask-chain.svg',bbox_inches='tight')
fig,ax=plt.subplots(figsize=(9,4.5))
n=np.arange(1,33)
ax.plot(n,100*(1-.75/n)**3,color=colors[0],lw=3)
ax.scatter([1,12],[1.50146,81.73828],s=80,c=colors[2],zorder=4)
ax.set(xlabel='T',ylabel='P(valid)  %',ylim=(-4,106),xlim=(0,33),xticks=[1,4,8,12,16,20,24,28,32])
ax.grid(alpha=.2);ax.annotate('T = 12    81.74%',(12,81.738),xytext=(15,57),arrowprops=dict(arrowstyle='->',color=colors[2]),color=colors[2])
ax.annotate('T = 1    1.50%',(1,1.5),xytext=(5,13),arrowprops=dict(arrowstyle='->',color=colors[2]),color=colors[2])
ax.text(16,96,'(1 − 3 / 4T)³',color=colors[0],fontsize=14)
fig.savefig('sampling-collisions.svg',bbox_inches='tight')
